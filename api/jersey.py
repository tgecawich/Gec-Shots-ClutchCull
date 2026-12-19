"""Find jersey numbers in a photo, constrained to a roster the user supplies.

Used by the Player albums tool (POST /numbers-upload): the photographer drops in
finished photos and a list of numbers, and each photo is filed under the players
whose numbers can be read on its main subjects.

How it reads (second version, December 2026):
  person detection (shared with culling) -> torso crop of the main subjects ->
  text finder at several sizes -> text reader -> keep only readings that are a
  whole number on the roster -> "sure" or "likely".

The finder and reader are the PP-OCRv6 small models (Apache-2.0, Baidu /
PaddleOCR, ONNX conversions distributed with RapidOCR), run with onnxruntime.

Measured, against numbers read by eye:
  150 torso crops from five shoots, 57 with a clearly readable number:
      first version (2021 CRNN reader), any number   29 right, 6 wrong
      this version, 18-player rosters, sure          45 right, 0 wrong
      this version, 18-player rosters, likely         2 right, 0 wrong,
                                                      1 placed with no number there
  33 finished soccer photos, 15 readable, roster of five:
      first version                                   5 right, 1 wrong
      this version                                   12 right, 0 wrong; also right on
          2 photos marked "partly visible" by eye, and 1 "likely" filed under a
          teammate who was only in the background
What it still misses: dark numerals on a dark jersey (the finder does not see
them), and small front numbers half-covered by an arm. What it cannot know: which
team a player is on. An opponent wearing a roster number is filed under it.

Things that were tried and measured worse, so they are not here:
  - padding the torso onto a plain canvas before finding text: the finder then
    takes the whole pasted picture for one block of text (2% of its map lit up
    without a border, 22-45% with one);
  - reading dozens of fixed chest windows without the finder: about 2.6 s per
    torso and it added false numbers;
  - contrast-boosted copies (CLAHE, local contrast): one or two more right,
    one more false;
  - reading a large torso as overlapping strips to save memory: pieces of big
    numerals came back as other numbers (0 wrong albums in 150 crops became 2).

Why constrained to a roster: a reading the roster cannot explain is dropped, so
the common failure is "left unsorted", not "filed under the wrong player".
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import engine

_MODELS = Path(__file__).parent / "models"
DET_PATH = _MODELS / "PP-OCRv6_det_small.onnx"
REC_PATH = _MODELS / "PP-OCRv6_rec_small.onnx"
# Baked into the Docker image from the pinned rapidocr wheel on PyPI. This is
# only the fallback for a machine that has neither, checked against the hashes
# published in that package's model registry.
_SRC = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/"
_FILES = (
    (DET_PATH, _SRC + "det/PP-OCRv6_det_small.onnx",
     "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f"),
    (REC_PATH, _SRC + "rec/PP-OCRv6_rec_small.onnx",
     "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"),
)

# Loaded lazily, and only when someone uses the albums tool: culling never pays
# for these.
_det = None
_rec = None
_chars: list[str] = []
_lock = threading.Lock()
_attempted = False
# One photo at a time through the text models. The API handles requests on a
# thread pool, and two of these overlapping would double the working memory on
# a small box.
_read_lock = threading.Lock()

MAX_ROSTER = 60

# Whose number counts. Measured on 33 finished soccer photos: of nine photos
# the first reader placed, two were filed under a player who was only in the
# background (a correct reading of the wrong person). An album is for photos OF
# a player, so only the largest person and anyone nearly as large are read.
MAX_SUBJECTS = int(os.getenv("CLUTCHCULL_JERSEY_MAX_SUBJECTS", "3"))
MIN_REL_AREA = float(os.getenv("CLUTCHCULL_JERSEY_REL_AREA", "0.45"))

# The torso is shown to the text finder at each of these short-side lengths, in
# this order. One size is not enough: the finder skips numerals that are very
# large in the frame and ones that are very small, so each size catches numbers
# the others miss (alone, each found 24 to 41 of 57; together 47).
#
# A fifth size, 736, was measured and left out. It found about 1 to 3 more in
# 57, but took as long as the others together and, on a tall torso, raised the
# reader's working memory from about 260 MB to about 430 MB.
SIZES = tuple(int(s) for s in os.getenv("CLUTCHCULL_JERSEY_SIZES", "448,256,160,96").split(",") if s.strip())
# Most pixels the finder is shown in one go: a 448-wide torso up to 800 tall.
MAX_PIXELS = int(os.getenv("CLUTCHCULL_JERSEY_MAX_PIXELS", "360000"))

MIN_CONF = float(os.getenv("CLUTCHCULL_JERSEY_MIN_CONF", "0.6"))      # below this a reading is ignored
SURE_CONF = float(os.getenv("CLUTCHCULL_JERSEY_SURE_CONF", "0.95"))   # one reading this confident is enough
# A real number is at least this tall relative to the torso crop. The false
# numbers measured (logos, strap labels, button rows) were almost all smaller.
MIN_H_FRAC = float(os.getenv("CLUTCHCULL_JERSEY_MIN_H", "0.10"))
MAX_H_FRAC = 0.85


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ensure_models() -> bool:
    global _attempted
    if DET_PATH.exists() and REC_PATH.exists():
        return True
    with _lock:
        if DET_PATH.exists() and REC_PATH.exists():
            return True
        if _attempted:
            return False
        _attempted = True
        try:
            import requests

            _MODELS.mkdir(parents=True, exist_ok=True)
            for path, url, want in _FILES:
                if path.exists():
                    continue
                r = requests.get(url, timeout=180)
                r.raise_for_status()
                tmp = path.with_suffix(".part")
                tmp.write_bytes(r.content)
                if _sha256(tmp) != want:
                    tmp.unlink(missing_ok=True)
                    return False
                tmp.replace(path)
            return True
        except Exception:
            return False


def _session(path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1))
    so.inter_op_num_threads = 1
    # No arena and no memory pattern: slower by a little, but memory is handed
    # back between photos instead of being held at the high-water mark.
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def _models():
    global _det, _rec, _chars
    if _det is None or _rec is None:
        if not _ensure_models():      # takes the lock itself
            return None, None
        with _lock:
            if _det is None or _rec is None:
                try:
                    d, r = _session(DET_PATH), _session(REC_PATH)
                    # The reader's alphabet travels inside the model file.
                    chars = r.get_modelmeta().custom_metadata_map["character"].splitlines()
                    _chars = ["<blank>"] + chars + [" "]
                    _det, _rec = d, r
                except Exception:
                    _det, _rec = False, False
    return (_det or None), (_rec or None)


def available() -> bool:
    d, r = _models()
    return d is not None and r is not None


def release() -> None:
    """Let go of the text models, so their memory is not held between uses.

    Measured on the 512MB server: after an ordinary culling load the process sat
    at 396MB, and reading a single photo with the models left loaded took its
    peak to 469MB and left it resting at 434MB, where the next cull starts 70MB
    worse off. Loading them again costs a fraction of a second per request,
    which is nothing next to reading four photos."""
    global _det, _rec
    with _read_lock:            # never while a photo is being read
        with _lock:
            _det = _rec = None
    import gc

    gc.collect()


def parse_roster(text: str) -> list[str]:
    """Turn whatever the photographer typed into a clean list of numbers.

    "2, 5 12 #17" -> ["2", "5", "12", "17"]. Leading zeros are dropped ("07" is
    the same shirt as "7"), except that "00" is kept apart from "0", because
    both are real numbers in some sports. Anything longer than two digits is
    ignored rather than guessed at.
    """
    import re

    out: list[str] = []
    for tok in re.findall(r"\d+", text or ""):
        if len(tok) > 2:
            continue
        n = tok if set(tok) == {"0"} else tok.lstrip("0")
        if n not in out:
            out.append(n)
        if len(out) >= MAX_ROSTER:
            break
    return out


def subjects(people: list) -> list:
    """The people a photo is of: the largest, plus anyone at least MIN_REL_AREA
    of that size, capped at MAX_SUBJECTS. `people` is [(x, y, w, h, conf)]."""
    ranked = sorted(people, key=lambda p: -p[2] * p[3])
    if not ranked:
        return []
    biggest = ranked[0][2] * ranked[0][3]
    return [p for p in ranked[:MAX_SUBJECTS] if p[2] * p[3] >= biggest * MIN_REL_AREA]


def match_roster(reading: str, roster: list[str]) -> str | None:
    """Only accept a reading the roster can account for. Partial readings are
    matched when exactly one roster number fits.

    Kept for tools that read loosely. The albums reader itself does not use the
    partial rule: measured on finished photos, a lone "0" was as often a
    half-hidden 9 as it was the end of a 10."""
    if not reading:
        return None
    if not roster:
        return reading
    if reading in roster:
        return reading
    cands = [n for n in roster if n.startswith(reading) or reading.startswith(n)]
    return cands[0] if len(cands) == 1 else None


# ------------------------------------------------------------------ text finder
def _order(pts: np.ndarray) -> np.ndarray:
    """4 corner points -> top-left, top-right, bottom-right, bottom-left."""
    pts = pts[np.argsort(pts[:, 0])]
    left, right = pts[:2], pts[2:]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _find_text(det, bgr: np.ndarray, scale: float, thresh: float = 0.3,
               box_thresh: float = 0.3, unclip: float = 1.6) -> list:
    """Boxes of text in `bgr`, found on a copy resized by `scale`.
    Returns [(4x2 corners in bgr pixels, score)].

    The copy is resized and nothing else. In particular it is not padded: see
    the note at the top of this file."""
    h, w = bgr.shape[:2]
    rw = max(64, int(round(w * scale / 32)) * 32)
    rh = max(64, int(round(h * scale / 32)) * 32)
    img = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x = ((img.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    prob = det.run(None, {det.get_inputs()[0].name: x})[0][0, 0]
    mask = cv2.dilate((prob > thresh).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    fx, fy = w / rw, h / rh
    out = []
    for c in contours[:200]:
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
        if min(bw, bh) < 3:
            continue
        pts = cv2.boxPoints(((cx, cy), (bw, bh), ang))
        x0, y0 = np.clip(np.floor(pts.min(0)).astype(int), 0, [rw - 1, rh - 1])
        x1, y1 = np.clip(np.ceil(pts.max(0)).astype(int), 0, [rw - 1, rh - 1])
        m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(m, [(pts - [x0, y0]).astype(np.int32)], 1)
        score = float(cv2.mean(prob[y0:y1 + 1, x0:x1 + 1], m)[0])
        if score < box_thresh:
            continue
        # The map marks the core of each character; grow the box back out to
        # the whole glyph, by area * ratio / perimeter as the model's authors do.
        d = (bw * bh) * unclip / max(2 * (bw + bh), 1e-6)
        quad = cv2.boxPoints(((cx, cy), (bw + 2 * d, bh + 2 * d), ang))
        quad[:, 0] = np.clip(quad[:, 0] * fx, 0, w)
        quad[:, 1] = np.clip(quad[:, 1] * fy, 0, h)
        q = _order(quad)
        if np.linalg.norm(q[0] - q[1]) <= 3 or np.linalg.norm(q[0] - q[3]) <= 3:
            continue
        out.append((q, score))
    return out


def _find_text_at(det, bgr: np.ndarray, short_side: int) -> list:
    """_find_text with the torso's short side brought to `short_side`, or a
    little less if that would show the finder more than MAX_PIXELS at once.
    Its memory grows with the picture it is given; this is the bound."""
    h, w = bgr.shape[:2]
    scale = short_side / float(min(h, w))
    area = (h * scale) * (w * scale)
    if area > MAX_PIXELS:
        scale *= (MAX_PIXELS / area) ** 0.5
    return _find_text(det, bgr, scale)


def _cut(bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Upright patch for a (possibly tilted) box; a tall patch is turned on its
    side, as the reader expects a line of text."""
    w = int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3])))
    h = int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    if w < 2 or h < 2:
        return np.zeros((0, 0, 3), np.uint8)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    patch = cv2.warpPerspective(bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if h >= 1.5 * w:
        patch = np.ascontiguousarray(np.rot90(patch))
    return patch


# ------------------------------------------------------------------ text reader
def _read(rec, patches: list) -> list:
    """[(text, confidence)] for each patch."""
    out = []
    for i in range(0, len(patches), 6):
        batch = patches[i:i + 6]
        ratio = max(p.shape[1] / max(p.shape[0], 1) for p in batch)
        # The reader was trained on lines padded out to at least 320 wide. Given
        # a tight 60-pixel strip it has too few steps to read from: with tight
        # strips this pipeline found 22 of 56 numbers, with padded ones 41.
        width = int(min(960, max(320, np.ceil(48 * ratio / 8) * 8)))
        x = np.zeros((len(batch), 3, 48, width), np.float32)
        for k, p in enumerate(batch):
            ph, pw = p.shape[:2]
            rw = min(width, max(8, int(np.ceil(48 * pw / max(ph, 1)))))
            r = (cv2.resize(p, (rw, 48)).astype(np.float32) / 255.0 - 0.5) / 0.5
            x[k, :, :, :rw] = r.transpose(2, 0, 1)
        probs = rec.run(None, {rec.get_inputs()[0].name: x})[0]
        for pr in probs:
            idx = pr.argmax(1)
            keep = np.ones(len(idx), bool)
            keep[1:] = idx[1:] != idx[:-1]      # CTC: collapse repeats,
            keep &= idx != 0                    # then drop blanks
            text = "".join(_chars[j] for j in idx[keep])
            conf = float(pr[keep, idx[keep]].mean()) if keep.any() else 0.0
            out.append((text, conf))
    return out


def _as_number(text: str) -> str | None:
    """A reading counts only if it is one or two digits and nothing else."""
    t = text.replace(" ", "")
    if not t.isdigit() or not (1 <= len(t) <= 2):
        return None
    return t if set(t) == {"0"} else t.lstrip("0")


def _settle(readings: list) -> tuple | None:
    """Pick the torso's number from [(number, confidence, size)].

    -> (number, sure, confidence) or None. "Sure" needs one very confident
    reading or the same number at two sizes; a single middling reading is
    "likely". Two different numbers nearly level on one torso is nobody's
    number: nothing is returned rather than a guess."""
    if not readings:
        return None
    per: dict[tuple, float] = {}
    for num, conf, size in readings:           # one vote per number per size
        per[(num, size)] = max(per.get((num, size), 0.0), conf)
    weight: dict[str, float] = {}
    best: dict[str, float] = {}
    sizes: dict[str, set] = {}
    for (num, size), conf in per.items():
        weight[num] = weight.get(num, 0.0) + conf
        best[num] = max(best.get(num, 0.0), conf)
        sizes.setdefault(num, set()).add(size)
    nums = list(weight)
    # A box around half of "10" reads "1" or "0". The whole number wins unless
    # the single digit is far better supported.
    for two in [n for n in nums if len(n) == 2]:
        nums = [n for n in nums if n == two or len(n) == 2 or n not in two or weight[n] > 2.5 * weight[two]]
    top = max(nums, key=lambda n: weight[n])
    if any(weight[n] > 0.6 * weight[top] for n in nums if n != top):
        return None
    sure = best[top] >= SURE_CONF or len(sizes[top]) >= 2
    return top, sure, best[top]


def _read_torso(det, rec, bgr: np.ndarray, roster: list[str], trace: list | None = None) -> tuple | None:
    """-> (number, sure, confidence) for one torso crop, or None."""
    th = bgr.shape[0]
    readings: list = []
    for n, size in enumerate(SIZES):
        patches, heights = [], []
        for quad, _score in _find_text_at(det, bgr, size):
            hf = (quad[:, 1].max() - quad[:, 1].min()) / max(th, 1)
            if not (MIN_H_FRAC <= hf <= MAX_H_FRAC):
                continue
            p = _cut(bgr, quad)
            if p.size:
                patches.append(p); heights.append(hf)
        for (text, conf), hf in zip(_read(rec, patches) if patches else [], heights):
            num = _as_number(text)
            if trace is not None:
                trace.append({"size": size, "raw": text, "conf": round(conf, 3), "h_frac": round(float(hf), 3)})
            if num is None or conf < MIN_CONF:
                continue
            if roster and num not in roster:
                continue
            readings.append((num, conf, size))
        # Stop early on the easy ones: after two sizes, one number, read with
        # high confidence at both.
        if n >= 1 and readings and len({r[0] for r in readings}) == 1 \
                and len({r[2] for r in readings}) >= 2 and min(r[1] for r in readings) >= SURE_CONF:
            break
    return _settle(readings)


def find_torsos(path: Path) -> list:
    """The torso of each main subject in a photo, cut out and ready to read.

    This half needs only the person detector, not the text models, so a server
    short of memory can do it for a whole request, let the person detector go,
    and only then load the reader."""
    try:
        im = Image.open(path)
        im = engine.ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return []

    W, H = im.size
    small = im.copy()
    small.thumbnail((1600, 1600))
    sc = W / small.size[0]
    people = engine.detect_persons(cv2.cvtColor(np.array(small), cv2.COLOR_RGB2BGR))

    torsos = []
    for (x, y, w, h, _c) in subjects(people):
        # Shoulders to hips, sides trimmed: where a number is, front or back.
        x0 = max(0, int((x + w * 0.06) * sc)); y0 = max(0, int((y + h * 0.12) * sc))
        x1 = min(W, int((x + w * 0.94) * sc)); y1 = min(H, int((y + h * 0.66) * sc))
        if x1 - x0 < 40 or y1 - y0 < 40:
            continue
        torsos.append(cv2.cvtColor(np.array(im.crop((x0, y0, x1, y1))), cv2.COLOR_RGB2BGR))
    return torsos


def read_torsos(torsos: list, roster: list[str], debug: bool = False):
    """Every roster number readable on these torsos (one photo's worth).

    -> [{"number": "10", "sure": True, "confidence": 0.99}], best first. With no
    roster, any one- or two-digit number is accepted. With debug=True also
    returns every raw reading."""
    if not torsos:                  # nobody in the photo: nothing to load
        return [] if not debug else ([], [])
    with _read_lock:                # release() waits for this, so the models stay put
        det, rec = _models()
        if det is None:
            return [] if not debug else ([], [])
        return _read_torsos(det, rec, torsos, roster, debug)


def _read_torsos(det, rec, torsos: list, roster: list[str], debug: bool):
    found: dict[str, dict] = {}
    trace: list = []
    for bgr in torsos:
        try:
            got = _read_torso(det, rec, bgr, roster, trace if debug else None)
        except Exception:
            got = None      # one unreadable torso must not sink the photo
        if not got:
            continue
        num, sure, conf = got
        prev = found.get(num)
        if prev is None or (sure, conf) > (prev["sure"], prev["confidence"]):
            found[num] = {"number": num, "sure": bool(sure), "confidence": round(float(conf), 3)}

    out = sorted(found.values(), key=lambda r: (not r["sure"], -r["confidence"]))
    return (out, trace) if debug else out


def read_photo(path: Path, roster: list[str], debug: bool = False):
    """find_torsos then read_torsos, for one photo."""
    return read_torsos(find_torsos(path), roster, debug)


def find_numbers(path: Path, roster: list[str], debug: bool = False):
    """Return the roster numbers visible in one frame, sure and likely alike."""
    if debug:
        reads, trace = read_photo(path, roster, debug=True)
        return sorted({r["number"] for r in reads}), trace
    return sorted({r["number"] for r in read_photo(path, roster)})
