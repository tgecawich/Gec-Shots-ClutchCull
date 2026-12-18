// Keep-or-cut experiment: vote intake.
//
// GET  -> { recording, closed }   the page asks this before letting anyone start
// POST -> one answer
//
// Public on purpose (there are no accounts), so the aim is the same as
// /api/track: make abuse bounded and visible rather than pretend it is
// impossible.
//   - every field is checked against the fixed pool, so a request cannot
//     invent a pair, vote for a frame that is not in the pair, or add a 21st
//     trial
//   - one answer per session per trial, enforced by the database, so resending
//     a request cannot change or multiply a vote
//   - a rate limit per address
//   - nothing identifying is stored: no IP, no user agent, no free text
// A script can still mint fresh session ids and stuff the box. That cannot be
// prevented without accounts; the analysis handles it by reporting how many
// sessions were excluded and why, under rules fixed before launch.

import { NextRequest, NextResponse } from "next/server";
import { insertVote, votesReady } from "@/lib/db";
import pool from "@/lib/kc-pool.json";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const PAIRS = new Map(pool.pairs.map((p) => [p.id, p]));
const TRIALS = 20;
const ROLES = new Set(["regular", "sometimes", "no"]);
const DEVICES = new Set(["mobile", "desktop"]);

// Set KEEP_OR_CUT_CLOSED=1 in Vercel to stop accepting votes when the study
// ends, so late answers cannot drift into a result that has been published.
const closed = () => process.env.KEEP_OR_CUT_CLOSED === "1";

// Generous on purpose. The audience is high-school students, and a whole
// classroom on school wifi shares ONE public address: thirty people answering
// twenty pairs each is 600 requests in a few minutes from a single IP. A limit
// tuned for one household would silently drop real participants. In-memory, so
// it is per serverless instance, which is enough to stop a tight loop.
const WINDOW_MS = 60_000;
const MAX_REQ = 900;
const hits = new Map<string, { n: number; reset: number }>();
function limited(ip: string): boolean {
  const now = Date.now();
  const h = hits.get(ip);
  if (!h || now > h.reset) {
    hits.set(ip, { n: 1, reset: now + WINDOW_MS });
    if (hits.size > 5000) for (const [k, v] of hits) if (now > v.reset) hits.delete(k);
    return false;
  }
  h.n += 1;
  return h.n > MAX_REQ;
}

export async function GET() {
  if (closed()) return NextResponse.json({ recording: false, closed: true });
  return NextResponse.json({ recording: await votesReady(), closed: false });
}

export async function POST(req: NextRequest) {
  if (closed()) return NextResponse.json({ ok: false, reason: "closed" }, { status: 403 });

  const ip = req.headers.get("x-forwarded-for")?.split(",")[0].trim() || "unknown";
  if (limited(ip)) return NextResponse.json({ ok: false, reason: "rate" }, { status: 429 });

  let b: Record<string, unknown>;
  try {
    b = await req.json();
  } catch {
    return NextResponse.json({ ok: false, reason: "json" }, { status: 400 });
  }

  const session = String(b.session_id ?? "");
  const trial = Number(b.trial);
  const pair = PAIRS.get(String(b.pair_id ?? ""));
  const left = String(b.left_id ?? "");
  const choice = String(b.choice ?? "");
  const frames = pair ? [pair.a, pair.b] : [];
  const valid =
    /^[A-Za-z0-9_-]{8,64}$/.test(session) &&
    Number.isInteger(trial) && trial >= 1 && trial <= TRIALS &&
    !!pair && frames.includes(left) && frames.includes(choice);
  if (!valid) return NextResponse.json({ ok: false, reason: "invalid" }, { status: 400 });

  const rt = Number(b.rt_ms);
  try {
    const stored = await insertVote({
      session_id: session,
      trial,
      pair_id: pair!.id,
      left_id: left,
      choice,
      // The page decides which trials are repeats, but a repeat is only real if
      // it sits in the last four positions, so that is what gets recorded.
      is_repeat: Boolean(b.is_repeat) && trial > TRIALS - 4,
      rt_ms: Number.isFinite(rt) ? Math.max(0, Math.min(600_000, Math.round(rt))) : null,
      role: ROLES.has(String(b.role)) ? String(b.role) : null,
      device: DEVICES.has(String(b.device)) ? String(b.device) : null,
      pool_version: pool.version,
    });
    return NextResponse.json({ ok: true, stored });
  } catch {
    // Unlike usage tracking, a vote that was not saved must not look saved.
    // The page keeps the answer and retries it.
    return NextResponse.json({ ok: false, reason: "storage" }, { status: 503 });
  }
}
