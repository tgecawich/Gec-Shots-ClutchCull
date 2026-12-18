// Postgres access for usage counters and cull decisions.
//
// Replaces a public Google Form writing to a publicly readable sheet. That
// pipeline had three faults, all of which this fixes:
//   1. The form entry ids ship in the client bundle, so ANYONE could write
//      rows. Counters and training data could both be poisoned.
//   2. The published sheet is readable by anyone with the link and contains
//      real email addresses.
//   3. Google serves that CSV truncated once it gets large, which silently
//      under-reported the dashboard by about 60%.
//
// Provider-agnostic on purpose: anything that speaks Postgres works (Neon,
// Supabase, Vercel Postgres, Railway). Set DATABASE_URL and it switches on.
// Leave it unset and every call here no-ops, so the site keeps running exactly
// as it does today. That is deliberate: this must be riskless to deploy before
// the database exists.

import postgres from "postgres";

let _sql: ReturnType<typeof postgres> | null = null;
let _init: Promise<void> | null = null;

// Circuit breaker. Without this, an outage means every single request pays the
// connect timeout before failing, turning a logging problem into a site-wide
// slowdown. After a failure we skip the database entirely for a cooldown and
// serve from the fallback instead.
const BREAKER_MS = 30_000;
let _openUntil = 0;

function breakerOpen(): boolean {
  return Date.now() < _openUntil;
}
function tripBreaker(): void {
  _openUntil = Date.now() + BREAKER_MS;
  _init = null;
}

export function dbEnabled(): boolean {
  return Boolean(process.env.DATABASE_URL) && !breakerOpen();
}

// Usage counting has its own switch, separate from "a database exists".
// The database was first connected for the keep-or-cut votes, while the app
// still logs usage to the old form. Without this, /api/track would accept a
// hand-made request the moment DATABASE_URL was set, and one stray event with
// photos > 0 would flip the homepage counter from the real log to a nearly
// empty table. The counter moves only when the app itself has been switched
// over (NEXT_PUBLIC_TRACK_DB=1), which is the same flag lib/tracking.ts reads.
export function usageDbEnabled(): boolean {
  return dbEnabled() && process.env.NEXT_PUBLIC_TRACK_DB === "1";
}

function client() {
  if (!process.env.DATABASE_URL) return null;
  if (!_sql) {
    _sql = postgres(process.env.DATABASE_URL, {
      // Serverless: every invocation is a short-lived process, so a big pool
      // just exhausts the database's connection limit. Use the provider's
      // pooled connection string and keep this tiny.
      max: 1,
      idle_timeout: 20,
      // 3s, not 10. Measured: with an unreachable database every request
      // stalled for the full connect timeout, so the dashboard took >10s to
      // render and the API effectively hung. A page must not be slow because
      // logging is broken.
      connect_timeout: 3,
      prepare: false, // pgbouncer in transaction mode rejects prepared statements
    });
  }
  return _sql;
}

/**
 * Create tables on first use. Cheap (IF NOT EXISTS) and runs once per process,
 * which avoids needing a separate migration step during setup.
 */
export async function ensureSchema(): Promise<void> {
  const sql = client();
  if (!sql) return;
  if (!_init) {
    _init = (async () => {
      await sql`
        CREATE TABLE IF NOT EXISTS events (
          id          BIGSERIAL PRIMARY KEY,
          ts          TIMESTAMPTZ  NOT NULL DEFAULT now(),
          session_id  TEXT         NOT NULL,
          event_type  TEXT         NOT NULL,
          photos      INTEGER      NOT NULL DEFAULT 0,
          exports     INTEGER      NOT NULL DEFAULT 0,
          minutes     NUMERIC(10,2) NOT NULL DEFAULT 0,
          source      TEXT         NOT NULL DEFAULT 'web'
        )`;
      await sql`CREATE INDEX IF NOT EXISTS events_ts_idx ON events (ts)`;
      await sql`CREATE INDEX IF NOT EXISTS events_session_idx ON events (session_id)`;
      // One row per photo per cull: the engine's features and verdict, then the
      // photographer's. No filename, no EXIF, no image data - the label is the
      // only thing worth keeping and the rest is somebody's private shoot.
      await sql`
        CREATE TABLE IF NOT EXISTS decisions (
          id               BIGSERIAL PRIMARY KEY,
          ts               TIMESTAMPTZ NOT NULL DEFAULT now(),
          session_id       TEXT    NOT NULL,
          cull_id          TEXT    NOT NULL,
          engine_rank      INTEGER,
          engine_score     REAL,
          engine_kept      BOOLEAN NOT NULL,
          user_selected    BOOLEAN NOT NULL,
          verdict          TEXT    NOT NULL,
          preset           TEXT,
          top_n            INTEGER,
          blur             REAL,
          dupes            INTEGER,
          sharpness        REAL, subject_sharpness REAL, frame_tiled    REAL,
          detail_ratio     REAL, contrast          REAL, brightness_mean REAL,
          exposure_balance REAL, face_score        REAL, ball_score     REAL,
          eye_sharpness    REAL
        )`;
      await sql`CREATE INDEX IF NOT EXISTS decisions_cull_idx ON decisions (cull_id)`;
      await sql`CREATE INDEX IF NOT EXISTS decisions_verdict_idx ON decisions (verdict)`;
      // Keep-or-cut experiment: one row per answer. Nothing here identifies a
      // person. session_id is a random id made in the browser and exists only
      // so one participant's answers can be grouped (to measure whether they
      // agree with THEMSELVES on a repeated pair) and so a refresh cannot
      // record the same trial twice, which the UNIQUE constraint enforces.
      // No IP address, no user agent, no free text.
      await sql`
        CREATE TABLE IF NOT EXISTS votes (
          id          BIGSERIAL PRIMARY KEY,
          ts          TIMESTAMPTZ NOT NULL DEFAULT now(),
          session_id  TEXT     NOT NULL,
          trial       SMALLINT NOT NULL,
          pair_id     TEXT     NOT NULL,
          left_id     TEXT     NOT NULL,
          choice      TEXT     NOT NULL,
          is_repeat   BOOLEAN  NOT NULL DEFAULT false,
          rt_ms       INTEGER,
          role        TEXT,
          device      TEXT,
          pool_version SMALLINT NOT NULL DEFAULT 1,
          UNIQUE (session_id, trial)
        )`;
      await sql`CREATE INDEX IF NOT EXISTS votes_pair_idx ON votes (pair_id)`;
    })().catch((e) => {
      _init = null; // let a later request retry rather than wedging forever
      throw e;
    });
  }
  return _init;
}

export type EventRow = {
  session_id: string;
  event_type: string;
  photos?: number;
  exports?: number;
  minutes?: number;
};

export async function insertEvent(e: EventRow): Promise<void> {
  const sql = client();
  if (!sql) return;
  try {
    await ensureSchema();
    await sql`
      INSERT INTO events (session_id, event_type, photos, exports, minutes)
      VALUES (${e.session_id}, ${e.event_type}, ${e.photos ?? 0}, ${e.exports ?? 0}, ${e.minutes ?? 0})`;
  } catch (err) {
    tripBreaker();
    throw err;
  }
}

export type DecisionRow = Record<string, unknown> & {
  engine_kept: boolean;
  user_selected: boolean;
  verdict: string;
};

const DECISION_NUMERIC = [
  "engine_rank", "engine_score", "top_n", "blur", "dupes",
  "sharpness", "subject_sharpness", "frame_tiled", "detail_ratio", "contrast",
  "brightness_mean", "exposure_balance", "face_score", "ball_score", "eye_sharpness",
] as const;

export async function insertDecisions(
  sessionId: string, cullId: string, preset: string, rows: DecisionRow[]
): Promise<number> {
  const sql = client();
  if (!sql || !rows.length) return 0;
  const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
  const payload = rows.map((r) => {
    const o: Record<string, unknown> = {
      session_id: sessionId, cull_id: cullId, preset,
      engine_kept: Boolean(r.engine_kept),
      user_selected: Boolean(r.user_selected),
      verdict: String(r.verdict).slice(0, 24),
    };
    for (const k of DECISION_NUMERIC) o[k] = num(r[k]);
    return o;
  });
  // One multi-row INSERT: a 500 photo cull is 500 rows, and 500 round trips
  // would blow the serverless function's time budget.
  try {
    await ensureSchema();
    await sql`INSERT INTO decisions ${sql(payload,
      "session_id", "cull_id", "preset", "engine_kept", "user_selected", "verdict",
      ...DECISION_NUMERIC)}`;
  } catch (err) {
    tripBreaker();
    throw err;
  }
  return payload.length;
}

export type Totals = {
  people: number; photos: number; exports: number; minutes: number;
  recentPeople: number; recentPhotos: number;
};

/**
 * Dashboard aggregate. Computed in the database rather than by shipping rows
 * to the client, so raw usage never leaves the server and the result cannot be
 * truncated the way the published CSV was.
 */
export async function getTotals(recentDays: number): Promise<Totals | null> {
  const sql = client();
  if (!sql) return null;
  try {
    await ensureSchema();
  } catch (err) {
    tripBreaker();
    throw err;
  }
  const [t] = await sql<[Totals]>`
    SELECT
      (SELECT COUNT(DISTINCT session_id) FROM events)::int AS people,
      COALESCE((SELECT SUM(photos)  FROM events), 0)::int  AS photos,
      COALESCE((SELECT SUM(exports) FROM events), 0)::int  AS exports,
      COALESCE((SELECT SUM(minutes) FROM events), 0)::float AS minutes,
      (SELECT COUNT(DISTINCT session_id) FROM events
        WHERE session_id IN (
          SELECT session_id FROM events GROUP BY session_id
          HAVING MIN(ts) >= now() - ${recentDays} * INTERVAL '1 day'))::int AS "recentPeople",
      COALESCE((SELECT SUM(photos) FROM events
        WHERE ts >= now() - ${recentDays} * INTERVAL '1 day'), 0)::int AS "recentPhotos"`
    .catch((err) => { tripBreaker(); throw err; });
  return t ?? null;
}

// ── keep-or-cut experiment ──────────────────────────────────────────────────

export type VoteRow = {
  session_id: string; trial: number; pair_id: string; left_id: string;
  choice: string; is_repeat: boolean; rt_ms: number | null;
  role: string | null; device: string | null; pool_version: number;
};

/**
 * Is the experiment actually able to record right now?
 *
 * The voting page asks this before it lets anyone start. Usage tracking is
 * allowed to fail silently, because a lost page-view costs nothing. A vote is
 * different: a participant who spends two minutes answering into a database
 * that is not there has been wasted, and the study would never know. So this
 * checks the real thing (the table exists and the server answers) rather than
 * only whether a connection string is set.
 */
export async function votesReady(): Promise<boolean> {
  const sql = client();
  if (!sql || breakerOpen()) return false;
  try {
    await ensureSchema();
    await sql`SELECT 1 FROM votes LIMIT 1`;
    return true;
  } catch {
    tripBreaker();
    return false;
  }
}

/**
 * Record one answer. Returns false if it was a duplicate of a trial already
 * stored for that session (a refresh or a retried request), which is not an
 * error: the first answer stands, so nobody can change a vote by resending it.
 */
export async function insertVote(v: VoteRow): Promise<boolean> {
  const sql = client();
  if (!sql) throw new Error("database not configured");
  try {
    await ensureSchema();
    const rows = await sql`
      INSERT INTO votes (session_id, trial, pair_id, left_id, choice, is_repeat, rt_ms, role, device, pool_version)
      VALUES (${v.session_id}, ${v.trial}, ${v.pair_id}, ${v.left_id}, ${v.choice}, ${v.is_repeat},
              ${v.rt_ms}, ${v.role}, ${v.device}, ${v.pool_version})
      ON CONFLICT (session_id, trial) DO NOTHING
      RETURNING id`;
    return rows.length > 0;
  } catch (err) {
    tripBreaker();
    throw err;
  }
}

/** Every vote, oldest first, for the analysis script. Server-side use only. */
export async function allVotes(): Promise<Record<string, unknown>[]> {
  const sql = client();
  if (!sql) throw new Error("database not configured");
  await ensureSchema();
  return sql`
    SELECT ts, session_id, trial, pair_id, left_id, choice, is_repeat, rt_ms, role, device, pool_version
    FROM votes ORDER BY ts, id`;
}
