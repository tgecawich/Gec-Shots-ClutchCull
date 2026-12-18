"""Analyse the keep-or-cut experiment.

Written, with its exclusion rules, BEFORE any vote exists. That ordering is the
point: rules chosen after looking at the answers can always be chosen to make
the result come out a particular way, even by someone trying to be fair.

WHO COUNTS (fixed in advance; every step's count is printed)

  0. Only answers given after launch. The page has to be live before launch so
     it can be tested, and those test answers (mine, and the friends who try it
     first) are not data. The launch moment is written to tools/kc_launch.json
     when the link is posted; everything earlier is dropped and counted.
  1. Complete sessions only: all 20 answers. A person who left halfway is not
     comparable to one who finished, and half a session has no repeats.
  2. Not speed-clicking: median time per answer at least 400 ms. Nobody
     compares two photographs faster than that.
  3. Not straight-lining: did not pick the same SIDE on all 16 first-time
     pairs. Sides are randomised, so that pattern is a person not looking.

  A session is one browser. It is not proof of one person, and a determined
  script could mint many. That is why the excluded counts are reported rather
  than hidden, and why no claim below depends on a handful of sessions.

WHAT IS MEASURED

  A. Do people agree with THEMSELVES?  Four pairs come back with the sides
     swapped. Share of repeats answered the same way. Chance is 50%.
  B. Do people agree with EACH OTHER?  For each pair, the chance that two
     different people picked the same frame. Chance is 50%.
     A and B belong together. If everyone shared one taste and merely wobbled,
     B would equal A. B falling below A is the measure of real differences in
     taste, as opposed to noise.
  C. Do people agree with the PHOTOGRAPHER?  Share of first-time answers that
     match the frame he chose when he judged the same pair.
  D. Does the ENGINE agree with the crowd?  On pairs where the crowd has a
     clear majority, does the ranker pick the majority's frame, and how does
     that compare with the photographer himself on the same pairs.

Intervals for C and D resample whole SESSIONS, not single answers. One person's
sixteen answers are not sixteen independent facts, and treating them as if they
were would make every interval look tighter than it is.

    python tools/kc_analyze.py votes.csv
    python tools/kc_analyze.py --simulate        # check the maths on fake data
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

KEY = Path(__file__).resolve().parent / "kc_key.json"
LAUNCH = Path(__file__).resolve().parent / "kc_launch.json"
TOTAL, FRESH, REPEATS = 20, 16, 4
MIN_MEDIAN_RT_MS = 400
MIN_VOTES_PER_PAIR = 10     # below this a pair's majority is not worth naming
CLEAR_MAJORITY = 0.60
HIS_SELF_AGREEMENT = 0.77   # the photographer's own, measured on 11 repeats


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(x: float) -> str:
    return "  n/a" if x != x else f"{100 * x:5.1f}%"


def parse_ts(text: str) -> datetime:
    """ISO 8601 as the export writes it, always compared in UTC."""
    t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def load_votes(path: Path, since: datetime | None = None):
    truthy = {"true", "t", "1", "yes"}
    rows, early = [], 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if since is not None and parse_ts(r["ts"]) < since:
                early += 1
                continue
            rows.append({
                "session": r["session_id"], "trial": int(r["trial"]), "pair": r["pair_id"],
                "left": r["left_id"], "choice": r["choice"],
                "repeat": str(r["is_repeat"]).strip().lower() in truthy,
                "rt": float(r["rt_ms"]) if r.get("rt_ms") not in (None, "", "null") else float("nan"),
                "role": (r.get("role") or "").strip() or "not given",
                "device": (r.get("device") or "").strip() or "unknown",
            })
    return rows, early


def analyse(rows, key, out=print, seed: int = 7):
    pairs = key["pairs"]
    side = {}          # frame id -> (pair id, "a" | "b")
    for pid, k in pairs.items():
        side[k["a_id"]] = (pid, "a")
        side[k["b_id"]] = (pid, "b")

    by_session = defaultdict(list)
    for r in rows:
        if r["pair"] in pairs and r["choice"] in side and side[r["choice"]][0] == r["pair"]:
            by_session[r["session"]].append(r)

    # ── who counts ─────────────────────────────────────────────────────────
    out(f"sessions that answered at least once   {len(by_session):>6}")
    complete = {s: sorted(v, key=lambda r: r["trial"]) for s, v in by_session.items()
                if len({r["trial"] for r in v}) == TOTAL}
    out(f"  finished all {TOTAL}                      {len(complete):>6}")
    kept, too_fast, one_side = {}, 0, 0
    for s, v in complete.items():
        rts = [r["rt"] for r in v if r["rt"] == r["rt"]]
        if rts and float(np.median(rts)) < MIN_MEDIAN_RT_MS:
            too_fast += 1
            continue
        fresh = [r for r in v if not r["repeat"]]
        if len({r["choice"] == r["left"] for r in fresh}) == 1:
            one_side += 1
            continue
        kept[s] = v
    out(f"  excluded: median answer under {MIN_MEDIAN_RT_MS} ms  {too_fast:>6}")
    out(f"  excluded: same side every time       {one_side:>6}")
    out(f"INCLUDED IN EVERYTHING BELOW           {len(kept):>6}")
    if len(kept) < 2:
        out("\nnot enough sessions to analyse")
        return {"included": len(kept)}
    roles = Counter(v[0]["role"] for v in kept.values())
    out("  by answer to 'do you take photos':  " + ", ".join(f"{k} {n}" for k, n in roles.most_common()))

    def ab(r):
        return side[r["choice"]][1]

    # ── A. self-agreement ──────────────────────────────────────────────────
    def self_agreement(sessions):
        same = total = 0
        per_person = []
        for v in sessions:
            first = {r["pair"]: ab(r) for r in v if not r["repeat"]}
            reps = [r for r in v if r["repeat"] and r["pair"] in first]
            hit = sum(1 for r in reps if first[r["pair"]] == ab(r))
            same += hit; total += len(reps); per_person.append(hit)
        return same, total, per_person

    sa, sn, per = self_agreement(kept.values())
    lo, hi = wilson(sa, sn)
    out("\nA. DO PEOPLE AGREE WITH THEMSELVES?   (chance is 50%)")
    out(f"   same answer on a repeated pair     {pct(sa / sn)}   [{pct(lo)} to {pct(hi)}]   {sa} of {sn} repeats")
    dist = Counter(per)
    out("   per person, out of 4:  " + "   ".join(f"{k}/4: {dist.get(k, 0)}" for k in range(REPEATS + 1)))
    out(f"   the photographer's own, for comparison: {pct(HIS_SELF_AGREEMENT)} (on 11 repeats)")

    # ── B. agreement with each other ───────────────────────────────────────
    tally = defaultdict(lambda: Counter())
    for v in kept.values():
        for r in v:
            if not r["repeat"]:
                tally[r["pair"]][ab(r)] += 1

    def between(t):
        vals = []
        for pid, c in t.items():
            n = c["a"] + c["b"]
            if n >= 2:
                vals.append((c["a"] * (c["a"] - 1) + c["b"] * (c["b"] - 1)) / (n * (n - 1)))
        return float(np.mean(vals)) if vals else float("nan"), len(vals)

    b, npairs = between(tally)
    out("\nB. DO PEOPLE AGREE WITH EACH OTHER?   (chance is 50%)")
    out(f"   two different people pick the same frame   {pct(b)}   across {npairs} pairs")
    out(f"   gap between A and B                        {100 * (sa / sn - b):+5.1f} points")
    out("   (if everyone shared one taste and only wobbled, B would equal A)")

    # ── C and D: session bootstrap ─────────────────────────────────────────
    sessions = list(kept.values())
    rng = np.random.default_rng(seed)

    def match_rate(sample, field):
        hit = tot = 0
        for v in sample:
            for r in v:
                if not r["repeat"]:
                    tot += 1; hit += ab(r) == pairs[r["pair"]][field]
        return hit / tot if tot else float("nan")

    def boot(fn, n=2000):
        vals = []
        for _ in range(n):
            idx = rng.integers(0, len(sessions), len(sessions))
            vals.append(fn([sessions[i] for i in idx]))
        return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

    c = match_rate(sessions, "his_pick")
    clo, chi = boot(lambda smp: match_rate(smp, "his_pick"))
    e = match_rate(sessions, "engine_pick")
    elo, ehi = boot(lambda smp: match_rate(smp, "engine_pick"))
    out("\nC. DO PEOPLE AGREE WITH THE PHOTOGRAPHER?   (chance is 50%)")
    out(f"   answers matching his pick          {pct(c)}   [{pct(clo)} to {pct(chi)}]")
    for role, _n in roles.most_common():
        sub = [v for v in sessions if v[0]["role"] == role]
        if len(sub) >= 5:
            out(f"     {role:<12} ({len(sub):>4} people)   {pct(match_rate(sub, 'his_pick'))}")

    out("\nD. DOES THE ENGINE AGREE WITH THE CROWD?")
    out(f"   answers matching the engine's pick {pct(e)}   [{pct(elo)} to {pct(ehi)}]")
    clear = {pid: ("a" if t["a"] > t["b"] else "b") for pid, t in tally.items()
             if t["a"] + t["b"] >= MIN_VOTES_PER_PAIR
             and max(t["a"], t["b"]) / (t["a"] + t["b"]) >= CLEAR_MAJORITY}
    if clear:
        eng = sum(1 for pid, m in clear.items() if pairs[pid]["engine_pick"] == m)
        his = sum(1 for pid, m in clear.items() if pairs[pid]["his_pick"] == m)
        out(f"   pairs with a clear majority (at least {int(100 * CLEAR_MAJORITY)}%, at least {MIN_VOTES_PER_PAIR} votes): {len(clear)} of {len(pairs)}")
        out(f"     engine picked the majority's frame        {eng:>2} of {len(clear)}   {pct(eng / len(clear))}")
        out(f"     photographer picked the majority's frame  {his:>2} of {len(clear)}   {pct(his / len(clear))}")
    else:
        out("   no pair has a clear majority yet")

    out("\nPER PAIR  (votes for frame a | b, the majority share, and who sided with it)")
    for pid in sorted(tally):
        t = tally[pid]; n = t["a"] + t["b"]
        if not n:
            continue
        maj = "a" if t["a"] >= t["b"] else "b"
        k = pairs[pid]
        out(f"   {pid}  {k['shoot']:<11} {t['a']:>4} | {t['b']:<4} {pct(max(t['a'], t['b']) / n)}"
            f"   him: {'yes' if k['his_pick'] == maj else 'no ':<3}  engine: {'yes' if k['engine_pick'] == maj else 'no'}")

    return {"included": len(kept), "self_agreement": sa / sn, "between_people": b,
            "with_photographer": c, "with_engine": e, "clear_pairs": len(clear)}


def simulate(key, people=400, noise=0.15, seed=3):
    """Fake votes from a model with KNOWN answers, to check the arithmetic.

    Every pair has a share q of people whose true preference is frame a (taste
    genuinely differs). Each answer reports the true preference with
    probability 1 - noise (people wobble). Then, by construction:

        self-agreement   = (1-noise)^2 + noise^2
        between people   = lower than that whenever q is not 0 or 1

    If the script does not print those numbers back, the script is wrong.
    """
    rnd = random.Random(seed)
    pids = sorted(key["pairs"])
    q = {pid: rnd.choice([0.5, 0.65, 0.8, 0.9, 0.95]) for pid in pids}
    rows = []
    for i in range(people):
        sid = f"sim{i:05d}"
        order = rnd.sample(pids, FRESH)
        true = {pid: ("a" if rnd.random() < q[pid] else "b") for pid in order}
        plan = [(pid, False) for pid in order] + [(pid, True) for pid in rnd.sample(order[:8], REPEATS)]
        for t, (pid, rep) in enumerate(plan, 1):
            k = key["pairs"][pid]
            pick = true[pid] if rnd.random() > noise else ("b" if true[pid] == "a" else "a")
            left = k["a_id"] if rnd.random() < 0.5 else k["b_id"]
            rows.append({"session": sid, "trial": t, "pair": pid, "left": left,
                         "choice": k[f"{pick}_id"], "repeat": rep, "rt": rnd.uniform(900, 4000),
                         "role": rnd.choice(["regular", "sometimes", "no", "not given"]), "device": "mobile"})
    # 30 junk sessions the rules must remove: 15 speed-clickers, 15 always-left
    for i in range(30):
        sid = f"junk{i:03d}"
        order = rnd.sample(pids, FRESH)
        plan = [(pid, False) for pid in order] + [(pid, True) for pid in rnd.sample(order[:8], REPEATS)]
        for t, (pid, rep) in enumerate(plan, 1):
            k = key["pairs"][pid]
            left = k["a_id"] if rnd.random() < 0.5 else k["b_id"]
            fast = i < 15
            rows.append({"session": sid, "trial": t, "pair": pid, "left": left,
                         "choice": rnd.choice([k["a_id"], k["b_id"]]) if fast else left,
                         "repeat": rep, "rt": 150.0 if fast else 2000.0, "role": "not given", "device": "desktop"})
    expect_self = (1 - noise) ** 2 + noise ** 2
    agree = []
    for pid in pids:
        pa = q[pid] * (1 - noise) + (1 - q[pid]) * noise      # chance a random answer is "a"
        agree.append(pa * pa + (1 - pa) * (1 - pa))
    return rows, expect_self, float(np.mean(agree))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("votes", nargs="?", type=Path)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--since", help="count only answers at or after this UTC time (ISO 8601); "
                                    "defaults to the launch time in tools/kc_launch.json")
    ap.add_argument("--json", type=Path, help="also write the headline numbers here")
    a = ap.parse_args()
    key = json.loads(KEY.read_text())

    if a.simulate:
        rows, exp_self, exp_between = simulate(key)
        print("SIMULATED DATA: 400 modelled people + 30 junk sessions. Not real votes.\n")
        res = analyse(rows, key)
        print("\nCHECK AGAINST THE KNOWN ANSWERS")
        ok = True
        for label, got, want, tol in (("included sessions", res["included"], 400, 0),
                                      ("self-agreement", res["self_agreement"], exp_self, 0.03),
                                      ("between people", res["between_people"], exp_between, 0.02)):
            good = abs(got - want) <= tol
            ok &= good
            fmt = (lambda x: f"{x:.0f}") if tol == 0 else (lambda x: f"{100 * x:.1f}%")
            print(f"  {label:<20} got {fmt(got):>7}   expected {fmt(want):>7}   {'ok' if good else 'WRONG'}")
        sys.exit(0 if ok else 1)

    if not a.votes or not a.votes.exists():
        sys.exit("give the exported votes CSV, or --simulate")
    since_text = a.since or (json.loads(LAUNCH.read_text())["launch_utc"] if LAUNCH.exists() else None)
    since = parse_ts(since_text) if since_text else None
    rows, early = load_votes(a.votes, since)
    if since:
        print(f"counting answers from {since.isoformat()} onward")
        print(f"answers before launch, dropped as tests   {early:>6}")
    else:
        print("NO LAUNCH TIME SET: every answer is being counted, tests included.")
        print("Write tools/kc_launch.json at launch, or pass --since.\n")
    res = analyse(rows, key)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
