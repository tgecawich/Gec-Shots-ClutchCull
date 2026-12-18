"use client";

// Keep or cut: a public experiment.
//
// Everyone is shown pairs of frames from the same fixed pool of 40 and taps the
// one they would keep. The pool, and the rule that produced it, are fixed before
// launch (api/tools/kc_build_pool.py). What this page controls is the part that
// has to be random per person, and it is all done here, in the open:
//
//   - which 16 of the 40 pairs a person sees, and in what order
//   - which photo is on the left, so a habit of tapping one side cannot favour
//     either frame across the crowd
//   - four REPEATS: four of the first eight pairs come back as the last four
//     trials with the sides swapped. Without them there is no way to tell
//     disagreement between people from one person simply being inconsistent,
//     and the photographer's own self-agreement was only 77%.
//
// Nothing identifying is collected: a random id made in this browser, the
// answers, how long each took, and one optional question.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import pool from "@/lib/kc-pool.json";
import s from "./keep.module.css";

type Pair = { id: string; a: string; b: string; o: string; t: string; e: string };
type Trial = { pair: string; left: string; repeat: boolean };
type Vote = { trial: number; pair: string; left: string; choice: string; repeat: boolean; rt: number };
type Phase = "loading" | "intro" | "notopen" | "closed" | "run" | "done";

const PAIRS: Record<string, Pair> = Object.fromEntries((pool.pairs as Pair[]).map((p) => [p.id, p]));
const FRESH = 16;
const REPEATS = 4;
const TOTAL = FRESH + REPEATS;
// Versioned keys: if the pool ever changes, an old half-finished session must
// not resume into a different set of pairs.
const K = {
  sid: "kc_sid",
  plan: `kc_plan_v${pool.version}`,
  votes: `kc_votes_v${pool.version}`,
  role: "kc_role",
  unsent: `kc_unsent_v${pool.version}`,
};
const ROLES = [
  { v: "regular", label: "Yes, sports or events" },
  { v: "sometimes", label: "Sometimes" },
  { v: "no", label: "Not really" },
];

function shuffle<T>(xs: T[]): T[] {
  const a = [...xs];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function makePlan(): Trial[] {
  const fresh: Trial[] = shuffle(pool.pairs as Pair[]).slice(0, FRESH).map((p) => ({
    pair: p.id, left: Math.random() < 0.5 ? p.a : p.b, repeat: false,
  }));
  // Drawn from the first eight and placed last, so every repeat is at least
  // nine trials after its original: far enough to be a fresh opinion.
  const again: Trial[] = shuffle(fresh.slice(0, 8)).slice(0, REPEATS).map((t) => {
    const p = PAIRS[t.pair];
    return { pair: t.pair, left: t.left === p.a ? p.b : p.a, repeat: true };
  });
  return [...fresh, ...again];
}

// Storage can throw (private windows, blocked site data). The experiment still
// runs without it; it just cannot resume after a refresh.
const store = {
  get<T>(k: string, fallback: T): T {
    try { const v = localStorage.getItem(k); return v ? (JSON.parse(v) as T) : fallback; } catch { return fallback; }
  },
  set(k: string, v: unknown) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* run without it */ } },
};

function sessionId(): string {
  let id = store.get<string>(K.sid, "");
  if (!id) {
    id = (globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}`).replace(/[^A-Za-z0-9_-]/g, "");
    store.set(K.sid, id);
  }
  return id;
}

export default function KeepOrCut() {
  const [phase, setPhase] = useState<Phase>("loading");
  const [practice, setPractice] = useState(false);
  const [plan, setPlan] = useState<Trial[]>([]);
  const [votes, setVotes] = useState<Vote[]>([]);
  const [role, setRole] = useState<string>("");
  const [ready, setReady] = useState(false);       // both photos decoded
  const [picked, setPicked] = useState<string>(""); // brief highlight after a tap
  const [unsent, setUnsent] = useState(0);
  const [copied, setCopied] = useState(false);
  const shownAt = useRef(0);
  const loaded = useRef(0);
  const flushing = useRef(false);

  // ── sending ───────────────────────────────────────────────────────────────
  // Answers are queued and the queue is kept in storage, so a dropped
  // connection or a server hiccup loses nothing: whatever is still queued is
  // retried on the next answer and again on the final screen.
  const flush = useCallback(async () => {
    if (flushing.current) return;
    flushing.current = true;
    try {
      let queue = store.get<Record<string, unknown>[]>(K.unsent, []);
      while (queue.length) {
        let res: Response;
        try {
          res = await fetch("/api/vote", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify(queue[0]), keepalive: true,
          });
        } catch { break; }
        // 400 and 403 will never succeed on a retry (invalid, or voting has
        // closed), so they are dropped. Anything else is kept for later.
        if (!res.ok && res.status !== 400 && res.status !== 403) break;
        queue = queue.slice(1);
        store.set(K.unsent, queue);
      }
      setUnsent(queue.length);
    } finally {
      flushing.current = false;
    }
  }, []);

  // ── start-up ──────────────────────────────────────────────────────────────
  useEffect(() => {
    const isPractice = new URLSearchParams(window.location.search).get("practice") === "1";
    setPractice(isPractice);
    setRole(store.get<string>(K.role, ""));
    const savedPlan = isPractice ? [] : store.get<Trial[]>(K.plan, []);
    const savedVotes = isPractice ? [] : store.get<Vote[]>(K.votes, []);
    const planOk = savedPlan.length === TOTAL && savedPlan.every((t) => PAIRS[t.pair]);
    if (planOk) { setPlan(savedPlan); setVotes(savedVotes); }
    if (planOk && savedVotes.length >= TOTAL) { setPhase("done"); void flush(); return; }
    if (isPractice) { setPhase("intro"); return; }
    fetch("/api/vote")
      .then((r) => r.json())
      .then((j) => setPhase(j.closed ? "closed" : j.recording ? "intro" : "notopen"))
      .catch(() => setPhase("notopen"));
  }, [flush]);

  const index = votes.length;
  const trial = plan[index];
  const pair = trial ? PAIRS[trial.pair] : null;
  const right = pair && trial ? (trial.left === pair.a ? pair.b : pair.a) : "";

  // A new pair is on screen: wait for both photos, and warm up the next pair.
  useEffect(() => {
    if (phase !== "run" || !trial) return;
    loaded.current = 0;
    setReady(false);
    setPicked("");
    const next = plan[index + 1];
    if (next) {
      const np = PAIRS[next.pair];
      [np.a, np.b].forEach((f) => { const im = new Image(); im.src = `/kc/${f}.jpg`; });
    }
  }, [phase, index, trial, plan]);

  const onLoad = () => {
    loaded.current += 1;
    if (loaded.current >= 2) {
      // The clock starts when both photos are actually visible, not when the
      // previous answer was tapped, so slow connections do not look like slow
      // deciders.
      shownAt.current = performance.now();
      setReady(true);
    }
  };

  function start() {
    const p = plan.length === TOTAL && votes.length < TOTAL ? plan : makePlan();
    if (p !== plan) { setPlan(p); setVotes([]); if (!practice) { store.set(K.plan, p); store.set(K.votes, []); } }
    if (role) store.set(K.role, role);
    setPhase("run");
  }

  const answer = useCallback((choice: string) => {
    if (phase !== "run" || !trial || !pair || !ready || picked) return;
    const v: Vote = {
      trial: index + 1, pair: trial.pair, left: trial.left, choice, repeat: trial.repeat,
      rt: Math.round(performance.now() - shownAt.current),
    };
    setPicked(choice);
    if (!practice) {
      const queue = store.get<Record<string, unknown>[]>(K.unsent, []);
      queue.push({
        session_id: sessionId(), trial: v.trial, pair_id: v.pair, left_id: v.left, choice: v.choice,
        is_repeat: v.repeat, rt_ms: v.rt, role: role || null,
        device: window.matchMedia("(max-width: 700px)").matches ? "mobile" : "desktop",
      });
      store.set(K.unsent, queue);
      void flush();
    }
    // The short pause shows which photo was tapped and swallows a double tap,
    // which would otherwise answer the NEXT pair without it being looked at.
    window.setTimeout(() => {
      setVotes((prev) => {
        const nextVotes = [...prev, v];
        if (!practice) store.set(K.votes, nextVotes);
        if (nextVotes.length >= TOTAL) setPhase("done");
        return nextVotes;
      });
    }, 220);
  }, [phase, trial, pair, ready, picked, index, practice, role, flush]);

  useEffect(() => {
    if (phase !== "run" || !trial) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowLeft") answer(trial.left);
      if (e.key === "ArrowRight") answer(right);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [phase, trial, right, answer]);

  // On the final screen, keep trying until everything is saved.
  useEffect(() => {
    if (phase !== "done" || practice) return;
    void flush();
    const t = window.setInterval(() => { void flush(); }, 4000);
    return () => window.clearInterval(t);
  }, [phase, practice, flush]);

  const summary = useMemo(() => {
    if (votes.length < TOTAL) return null;
    const first = new Map(votes.filter((v) => !v.repeat).map((v) => [v.pair, v.choice]));
    const fresh = votes.filter((v) => !v.repeat);
    return {
      self: votes.filter((v) => v.repeat && first.get(v.pair) === v.choice).length,
      photographer: fresh.filter((v) => v.choice === PAIRS[v.pair][PAIRS[v.pair].t as "a" | "b"]).length,
      engine: fresh.filter((v) => v.choice === PAIRS[v.pair][PAIRS[v.pair].e as "a" | "b"]).length,
    };
  }, [votes]);

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(`${window.location.origin}/keep-or-cut`);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch { /* clipboard unavailable: the address bar still works */ }
  }

  // ── screens ───────────────────────────────────────────────────────────────
  return (
    <div className={s.page}>
      <header className={s.top}>
        <a className={s.brand} href="/">
          <span className={s.mark}>C</span>
          <span className={s.brandName}>ClutchCull</span>
        </a>
        {phase === "run" && <span className={s.count}>{Math.min(index + 1, TOTAL)} / {TOTAL}</span>}
      </header>
      {phase === "run" && <div className={s.bar}><div className={s.fill} style={{ width: `${(index / TOTAL) * 100}%` }} /></div>}

      {practice && phase !== "loading" && (
        <div className={s.notice}>Practice run. Nothing is being saved.</div>
      )}

      {phase === "loading" && <main className={s.center}><p className={s.muted}>Loading…</p></main>}

      {(phase === "intro" || phase === "notopen" || phase === "closed") && (
        <main className={s.center}>
          <div className={s.card}>
            <div className={s.eyebrow}><i />A photo experiment</div>
            <h1 className={s.h1}>Keep or <span className={s.grad}>cut?</span></h1>
            <p className={s.lead}>
              You will see {TOTAL} pairs of photos from real high school games, straight off the camera.
              Tap the one you would keep. It takes about two minutes.
            </p>
            <p className={s.body}>
              I shot all of them, and I already know which ones I would keep. I want to find out
              whether anyone agrees with me.
            </p>

            {phase === "intro" && (
              <>
                <div className={s.q}>Do you take photos yourself? <span>Optional</span></div>
                <div className={s.chips} role="group" aria-label="Do you take photos yourself?">
                  {ROLES.map((r) => (
                    <button key={r.v} type="button" aria-pressed={role === r.v}
                      className={`${s.chip} ${role === r.v ? s.chipOn : ""}`}
                      onClick={() => setRole(role === r.v ? "" : r.v)}>{r.label}</button>
                  ))}
                </div>
                <button type="button" className={s.btn} onClick={start}>
                  {plan.length === TOTAL && votes.length > 0 && votes.length < TOTAL ? `Continue at ${votes.length + 1} of ${TOTAL}` : "Start"} →
                </button>
                <p className={s.fine}>
                  Anonymous. No name, no email, no account. Your taps are saved for a study of how
                  much people agree about photos, and the results will be posted on this page.
                </p>
              </>
            )}
            {phase === "notopen" && (
              <>
                <p className={s.state}>This experiment is not open yet.</p>
                <a className={`${s.btn} ${s.btnGhost}`} href="/keep-or-cut?practice=1">Try a practice run →</a>
                <p className={s.fine}>A practice run shows you the photos but saves nothing.</p>
              </>
            )}
            {phase === "closed" && (
              <p className={s.state}>Voting has closed. Thank you to everyone who took part. Results will be posted here.</p>
            )}
          </div>
        </main>
      )}

      {phase === "run" && trial && pair && (
        <main className={s.run}>
          <h2 className={s.prompt}>Which one would you keep?</h2>
          <div className={`${s.pair} ${pair.o === "l" ? s.land : s.port}`} key={`${index}`}>
            {[trial.left, right].map((f, i) => (
              <button key={f} type="button" disabled={!ready || !!picked}
                aria-label={i === 0 ? "Keep the first photo" : "Keep the second photo"}
                className={`${s.choice} ${picked === f ? s.chosen : ""} ${picked && picked !== f ? s.dim : ""}`}
                onClick={() => answer(f)}>
                <img src={`/kc/${f}.jpg`} alt="" draggable={false} onLoad={onLoad} onError={onLoad} />
              </button>
            ))}
          </div>
          <p className={s.hint}>
            {ready ? <>Tap a photo.<span className={s.kbd}> On a keyboard, use the left and right arrows.</span></> : "Loading photos…"}
          </p>
        </main>
      )}

      {phase === "done" && summary && (
        <main className={s.center}>
          <div className={s.card}>
            <div className={s.eyebrow}><i />{practice ? "Practice run" : "Your answers are in"}</div>
            <h1 className={s.h1}>Done. <span className={s.grad}>Thank you.</span></h1>
            <div className={s.stats}>
              <div className={s.stat}>
                <div className={s.n}>{summary.self}<small> of {REPEATS}</small></div>
                <div className={s.l}>times you picked the same photo when a pair came back</div>
              </div>
              <div className={s.stat}>
                <div className={s.n}>{summary.photographer}<small> of {FRESH}</small></div>
                <div className={s.l}>times you agreed with me, the photographer</div>
              </div>
              <div className={s.stat}>
                <div className={s.n}>{summary.engine}<small> of {FRESH}</small></div>
                <div className={s.l}>times you agreed with ClutchCull, my culling software</div>
              </div>
            </div>
            <p className={s.body}>
              Four of those pairs were repeats with the sides swapped. When I tested myself the same
              way, I picked the same photo about three times out of four.
            </p>
            {!practice && (
              <p className={s.saved} aria-live="polite">
                {unsent > 0 ? `Saving your answers… ${unsent} left. Keep this page open.` : "All 20 answers saved."}
              </p>
            )}
            <div className={s.actions}>
              <button type="button" className={s.btn} onClick={copyLink}>{copied ? "Link copied" : "Copy the link to share"}</button>
              <a className={`${s.btn} ${s.btnGhost}`} href="/">See ClutchCull →</a>
            </div>
            <p className={s.fine}>Results will be posted on this page once voting closes.</p>
          </div>
        </main>
      )}
    </div>
  );
}
