"""Build the fixed pair pool for the public "keep or cut" experiment.

The experiment shows the public pairs of frames and asks which one they would
keep. Its headline numbers (how often people agree with each other, with the
photographer, and with the engine) depend almost entirely on WHICH pairs are
shown. Hand-picking them, or swapping pairs after votes arrive, would let the
result be steered without anyone intending to. So the pool is produced by a
rule, from a seed, by this script, and the script is committed before launch.

THE RULE

  1. Source: the four straight-from-camera shoots the photographer already
     judged pair by pair (three baseball, one soccer). Edited sets and the
     excluded gymnastics shoot are not used.
  2. Eligible pairs: pairs he judged himself, so his own pick is on record.
     Dropped: ties, and any pair he was shown twice and answered both ways,
     because there is no single "his pick" for those.
  3. Both frames must have the same orientation, so the layout cannot favour
     one side.
  4. Shuffle each shoot's eligible pairs with a fixed seed and take them in
     order, skipping a pair if either frame is already in the pool. Every frame
     appears in at most one pair, so no vote is informed by having seen a frame
     before.
  5. Ten pairs per shoot, forty in all.

  Frames can be removed for privacy before launch (tools/kc_excluded.json, each
  with a reason). Removal happens BEFORE selection, so the replacement is simply
  the next pair in the same seeded order, not a choice.

WHAT IS RECORDED PER PAIR

  his pick     the frame he chose when he judged it
  engine pick  the frame the live two-stage ranker scores higher, with each
               shoot scored as one batch exactly as it was when the ranker was
               validated
  gap          how decisive his preference was (difference in fitted
               Bradley-Terry strength). NOT used for selection; kept so the
               analysis can ask whether the crowd agrees more on the pairs he
               found easy.

Published images are resized and re-encoded without metadata, so no EXIF
(camera serial, timestamps, any location) leaves the machine, and they get
opaque ids so a filename cannot be traced to a game.

    python tools/kc_build_pool.py            # build pool, images, review sheet
    python tools/kc_build_pool.py --check    # report only, write nothing
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

import engine  # noqa: E402
from eval_cull import _bradley_terry, load, order_of  # noqa: E402

HOME = Path.home()
REPO = Path(__file__).resolve().parent.parent.parent
SEED = 20261222          # the planned launch date; fixed before any vote exists
PER_SHOOT = 10
LONG_EDGE, QUALITY = 1100, 80

SHOOTS = [
    ("baseball-1", HOME / "Desktop/JUDGE-baseball", HOME / "Downloads/comparisons.csv"),
    ("soccer", HOME / "Desktop/JUDGE-soccer", HOME / "Downloads/comparisons-soccer.csv"),
    ("baseball-2", HOME / "Desktop/JUDGE-04-15", HOME / "Downloads/comparisons-04-15.csv"),
    ("baseball-3", HOME / "Desktop/JUDGE-06-26", HOME / "Downloads/comparisons-06-26.csv"),
]
EXCLUDED = Path(__file__).resolve().parent / "kc_excluded.json"
KEY_OUT = Path(__file__).resolve().parent / "kc_key.json"
POOL_OUT = REPO / "web/lib/kc-pool.json"
IMG_OUT = REPO / "web/public/kc"


def read_comps(path: Path, have: set[str]):
    rows = []
    with open(path, newline="") as f:
        for r in list(csv.reader(f))[1:]:
            if len(r) >= 3 and r[0] in have and r[1] in have and r[0] != r[1]:
                rows.append((r[0], r[1], r[2].strip()))
    return rows


def eligible_pairs(comps):
    """Unordered pairs with exactly one unambiguous pick by the photographer."""
    seen: dict[tuple[str, str], set[str]] = {}
    for a, b, w in comps:
        key = tuple(sorted((a, b)))
        seen.setdefault(key, set()).add("tie" if w == "tie" else (a if w == "left" else b))
    out = {}
    for key, picks in seen.items():
        if len(picks) == 1 and "tie" not in picks:
            out[key] = next(iter(picks))
    return out, len(seen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report only, write nothing")
    ap.add_argument("--sheet", type=Path, help="where to write the review contact sheet")
    a = ap.parse_args()

    excluded = json.loads(EXCLUDED.read_text()) if EXCLUDED.exists() else {}
    saved_ranker = engine.RANKER
    engine.RANKER = "v2"
    pool, key, fnum = [], {}, 0
    try:
        for shoot, folder, comps_file in SHOOTS:
            by = load(folder)
            comps = read_comps(comps_file, set(by))
            elig, n_distinct = eligible_pairs(comps)
            items = sorted({x for c in comps for x in c[:2]})
            strength = _bradley_terry(items, comps)
            order, _ = order_of(by, list(by), "Balanced", blur=0.0, dupes=0)
            rank = {n: i for i, n in enumerate(order)}

            sizes = {n: Image.open(folder / n).size for n in items}
            portrait = {n: sizes[n][1] >= sizes[n][0] for n in items}

            cands = sorted(elig)                       # stable order before the shuffle
            random.Random(f"{SEED}:{shoot}").shuffle(cands)
            used: set[str] = set()
            taken, skipped = 0, {"excluded": 0, "orientation": 0, "frame reused": 0, "no engine rank": 0}
            for x, y in cands:
                if taken == PER_SHOOT:
                    break
                if x in excluded.get(shoot, {}) or y in excluded.get(shoot, {}):
                    skipped["excluded"] += 1; continue
                if portrait[x] != portrait[y]:
                    skipped["orientation"] += 1; continue
                if x in used or y in used:
                    skipped["frame reused"] += 1; continue
                if x not in rank or y not in rank:
                    skipped["no engine rank"] += 1; continue
                used.update((x, y))
                # Which frame is called "a" is randomised too, so "a" never
                # quietly means "the one he preferred" or "the earlier frame".
                first, second = (x, y) if random.Random(f"{SEED}:{x}:{y}").random() < 0.5 else (y, x)
                pid = f"p{len(pool) + 1:02d}"
                ids = {}
                for n in (first, second):
                    fnum += 1
                    ids[n] = f"f{fnum:03d}"
                his = elig[(x, y)]
                eng = first if rank[first] < rank[second] else second
                gap = abs(float(np.log(strength[x]) - np.log(strength[y])))
                # "o" is the pair's orientation (rule 3 guarantees both frames
                # share it); the page needs it to lay the two photos out.
                pool.append({"id": pid, "a": ids[first], "b": ids[second],
                             "o": "p" if portrait[x] else "l",
                             "t": "a" if his == first else "b",
                             "e": "a" if eng == first else "b"})
                key[pid] = {"shoot": shoot, "a_file": first, "b_file": second,
                            "a_id": ids[first], "b_id": ids[second],
                            "his_pick": "a" if his == first else "b",
                            "engine_pick": "a" if eng == first else "b",
                            "engine_rank": {"a": rank[first] + 1, "b": rank[second] + 1, "of": len(order)},
                            "his_gap": round(gap, 3), "folder": str(folder)}
                taken += 1
            print(f"{shoot:<11} judged pairs {n_distinct:>4}  eligible {len(elig):>4}  taken {taken:>2}  skipped {skipped}")
            if taken < PER_SHOOT:
                sys.exit(f"only {taken} pairs available in {shoot}; cannot fill the pool")
    finally:
        engine.RANKER = saved_ranker

    agree = sum(1 for p in pool if p["t"] == p["e"])
    print(f"\npool: {len(pool)} pairs, {fnum} distinct frames")
    print(f"engine pick equals his pick on {agree}/{len(pool)} of these pairs")
    if a.check:
        return

    IMG_OUT.mkdir(parents=True, exist_ok=True)
    for old in IMG_OUT.glob("f*.jpg"):
        old.unlink()
    total = 0
    for pid, k in key.items():
        for side in ("a", "b"):
            src = Path(k["folder"]) / k[f"{side}_file"]
            # exif_transpose bakes the rotation in, then the pixels are copied
            # into a NEW image: saving that carries no metadata at all.
            im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
            im.thumbnail((LONG_EDGE, LONG_EDGE), Image.LANCZOS)
            clean = Image.new("RGB", im.size); clean.paste(im)
            dest = IMG_OUT / f"{k[f'{side}_id']}.jpg"
            clean.save(dest, "JPEG", quality=QUALITY, optimize=True)
            total += dest.stat().st_size
    POOL_OUT.write_text(json.dumps({"version": 1, "seed": SEED, "pairs": pool}, indent=1) + "\n")
    for k in key.values():
        k.pop("folder")
    KEY_OUT.write_text(json.dumps({"version": 1, "seed": SEED, "per_shoot": PER_SHOOT,
                                   "engine_ranker": "v2", "pairs": key}, indent=1) + "\n")
    print(f"wrote {fnum} images ({total / 1e6:.1f} MB) -> {IMG_OUT}")
    print(f"wrote {POOL_OUT.relative_to(REPO)} and {KEY_OUT.relative_to(REPO)}")

    if a.sheet:
        tw, th, pad = 250, 250, 10
        cols = 4                                      # 4 pairs per row
        rows = -(-len(pool) // cols)
        sheet = Image.new("RGB", (cols * (2 * tw + 3 * pad) + pad, rows * (th + 34) + pad), (20, 20, 24))
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(pool):
            x0 = pad + (i % cols) * (2 * tw + 3 * pad)
            y0 = pad + (i // cols) * (th + 34)
            for j, side in enumerate(("a", "b")):
                im = Image.open(IMG_OUT / f"{p[side]}.jpg"); im.thumbnail((tw, th))
                sheet.paste(im, (x0 + j * (tw + pad) + (tw - im.width) // 2, y0 + (th - im.height) // 2))
            k = key[p["id"]]
            d.text((x0 + 2, y0 + th + 6), f"{p['id']}  {k['shoot']}  {k['a_file'][4:8]} | {k['b_file'][4:8]}", fill=(235, 235, 235))
        sheet.save(a.sheet, quality=85)
        print("review sheet ->", a.sheet)


if __name__ == "__main__":
    main()
