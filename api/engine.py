"""ClutchCull culling engine, Streamlit-free, stateless, API-ready.

Faithful port of the proven logic from the Streamlit app: subject-aware
sharpness (YuNet face detection), near-duplicate removal (perceptual hash),
weighted quality scoring, and white-canvas export. No global state, every
function takes its inputs explicitly so it's safe behind a web API.
"""
from __future__ import annotations

import os
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

# OpenCV allocates scratch buffers per internal thread. We parallelize across
# images ourselves, so internal threading only adds memory (and contention) on a
# small box. Keep it at 1 unless explicitly overridden.
try:
    cv2.setNumThreads(int(os.getenv("CLUTCHCULL_CV_THREADS", "1")))
except Exception:
    pass

RESAMPLING = getattr(Image, "Resampling", Image)
# Blur detection is extremely resolution-sensitive: measured on the same photo,
# sharp-vs-soft separation is only ~4x at 1200px but ~28x at 2400px (downscaling
# is itself a blur filter, so it hides the very thing we're testing for).
# Dropped from 1800 to 1400 after the service crash-looped and Render suspended
# it. Measured peak at 1800 was 499MB against a 512MB limit: no leak, it
# plateaus, but 13MB of headroom is not survivable once a second request
# overlaps. 1400 measures ~423MB, leaving real room. Blur separation drops from
# ~11x to ~8x, still far above the ~4x that caused the original ranking bug.
METRICS_MAX_WIDTH = int(os.getenv("CLUTCHCULL_METRICS_WIDTH", "1400"))
# Focus-miss guard: if the subject region is much softer than the overall
# frame, focus probably landed on the background, demote it. Tunable at runtime.
FOCUS_MIN = float(os.getenv("CLUTCHCULL_FOCUS_MIN", "0.6"))   # subject/frame sharpness at/above this = fine
FOCUS_FLOOR = float(os.getenv("CLUTCHCULL_FOCUS_FLOOR", "0.25"))  # worst-case multiplier for a clear miss
NOFACE_TRUST = float(os.getenv("CLUTCHCULL_NOFACE_TRUST", "0.85"))  # discount unverified (no-face) subjects
# Sharpness GATE: for sports, a soft subject is a delete no matter how well
# exposed/composed. So sharpness multiplies the whole score instead of merely
# adding to it: a soft shot can't buy its way to the top with light + detail.
# Judged in ABSOLUTE terms (subject sharpness vs the blur floor) so a batch of
# genuinely sharp keepers isn't penalized just for having a "least sharp" one.
SHARP_GATE_SPAN = float(os.getenv("CLUTCHCULL_SHARP_GATE_SPAN", "6.0"))    # full credit at blur_floor * this
SHARP_GATE_FLOOR = float(os.getenv("CLUTCHCULL_SHARP_GATE_FLOOR", "0.3"))  # worst-case score multiplier
SHARP_SOFT_MARK = float(os.getenv("CLUTCHCULL_SOFT_MARK", "1.8"))     # subject sharpness below blur_floor*this -> 'soft'
SUBJECT_REJECT = float(os.getenv("CLUTCHCULL_SUBJECT_REJECT", "0.9"))  # reject when subject sharpness < blur_floor*this
# Sharp eyes VETO a subject-blur rejection.
#
# Measured on a raw 86 frame baseball roll judged by the photographer: the gate
# deleted his 4th and 6th favourite frames. Both were swings. The bat and arms
# are motion blurred, so sharpness averaged over the whole body read 28 and 29
# against a floor of 36, but eye sharpness was 3,523 and 6,093, the highest in
# the entire roll. Panning a long lens produces exactly this: a sharp face and a
# moving body. That is not a soft photo, it is the photo.
#
# So if the eyes are clearly sharp, the frame cannot be rejected for a soft
# body. The floor is deliberately well above the blur threshold: this rescues
# frames with genuinely crisp eyes, not ones that merely squeak past.
EYE_RESCUE = float(os.getenv("CLUTCHCULL_EYE_RESCUE", "8.0"))  # eyes sharper than blur_floor*this -> never reject
# Faces are large features, so detection stays accurate on a downscaled copy,
# and YuNet cost grows fast with resolution (~3x from 800px to 1200px). We
# detect small, then scale boxes back up; sharpness still uses full metrics res.
FACE_DETECT_WIDTH = int(os.getenv("CLUTCHCULL_FACE_WIDTH", "800"))
# Face width (as a fraction of frame width) that counts as a fully clear
# subject. 0.22 demanded an extreme close-up, so real sports faces (3-8% of
# frame) scored ~0.2 and were always beaten by person size, making face
# detection effectively invisible in the ranking.
FACE_FULL_W = float(os.getenv("CLUTCHCULL_FACE_FULL_W", "0.12"))
# --- signals read from detectors we already run, DEFAULT OFF ----------------
# Both are computed on every frame and stored, but contribute nothing to the
# score until switched on. The last scoring change made without measurement
# rejected entire shoots in production, so these stay dark until a labelled
# shoot proves they help. tools/eval_cull.py can A/B them.
#
# EYE_WEIGHT: how much of the sharpness term comes from the eyes rather than
# the whole subject box, for frames where eye landmarks exist (29 of 33 on a
# measured shoot). A tack-sharp jersey with a soft face currently scores well.
EYE_WEIGHT = float(os.getenv("CLUTCHCULL_EYE_WEIGHT", "0.0"))
# BALL_BONUS: additive score bonus when a sport object sits near the subject.
# Deliberately a small bonus, not a scoring dimension: measured coverage is
# only 4 of 33 frames, because a ball is a handful of pixels at YOLOX 256.
# Worth revisiting at detector size 416+, which needs more than a 512MB box.
BALL_BONUS = float(os.getenv("CLUTCHCULL_BALL_BONUS", "0.0"))
# BOKEH_WEIGHT: reward a clean, out-of-focus background behind a located
# subject. _focus_factor can only PENALISE a soft subject (it caps at 1.0), so
# the engine had no way to reward separation, which is the single thing a sports
# photographer is buying when they shoot wide open.
#
# Measured against 166 pairwise judgements on a real 123 frame shoot: scoring on
# face presence + ball proximity + background blur agreed with the photographer
# on 69.3% of head-to-head choices, against 49.4% for the shipping weights (a
# coin flip is 50%). Repeated split-half validation, choosing the model on one
# half of the comparisons and scoring it on the unseen half, held at 67.3%
# (5th-95th 60.2% to 73.5%).
#
# Still default 0.0: that is ONE photographer, ONE sport, and every frame in it
# had already passed the blur gate, so it says nothing about the first cut.
BOKEH_WEIGHT = float(os.getenv("CLUTCHCULL_BOKEH_WEIGHT", "0.0"))
# Background sharpness at or below this reads as fully separated; at
# BOKEH_FULL * BOKEH_SPAN and above it reads as a busy, in-focus background.
BOKEH_SPAN = float(os.getenv("CLUTCHCULL_BOKEH_SPAN", "400.0"))

# --- two-stage ranking ----------------------------------------------------
# RANKER: "v2" uses weights FITTED to pairwise judgements; "legacy" is the
# hand-tuned preset arithmetic. Set CLUTCHCULL_RANKER=legacy to revert
# instantly without a deploy.
#
# Why two stages at all. Throwing out unusable frames and ranking the ones that
# survive are different problems, and one formula was doing both. Sharpness
# decides the first. Among frames that already passed the gate it decides almost
# nothing, because everything left is already sharp. Measured on three judged
# shoots, whole-frame `sharpness` correlates -0.25 and `detail_ratio` -0.32 with
# what the photographer preferred, yet the shipping preset ADDS both, weighting
# sharpness at 0.45. They are not mis-weighted, they are scored backwards: a
# sharp and detailed frame usually means a cluttered in-focus background.
#
# So stage one (the gate, below in add_scores, unchanged) still uses absolute
# sharpness. Stage two replaces the preset arithmetic for survivors.
#
# Fitted by pairwise logistic regression on 891 comparisons across four shoots
# (three baseball, one soccer), validated leave-one-SHOOT-out: trained on three
# shoots, scored on a shoot it had never seen. Not split-half on one shoot,
# which is the mistake the earlier 67.3% figure above made: both halves were the
# same game, the same light and the same twenty minutes of taste.
#
#   agreement with the photographer, on shoots held out entirely
#     shipping preset          51.5%   (a coin flip is 50%)
#     these weights            64.0%   all pairs, including near-ties
#     these weights            65.9%   mean over folds for this feature set
#
# Chosen on worst-fold accuracy rather than average, and because all six keep
# the same sign across every fold. Larger sets flip signs between folds, which
# means those weights fit the shoot rather than the photographer: at 13 features
# `subject_sharpness`, `sharpness` and `bg_sharpness` all change direction
# depending on which shoot is held out.
#
# `edge_contact` is measured, stable (fold spread 0.07) and carries a real
# weight, but does not improve the mean yet; worth re-testing as shoots
# accumulate. `off_center` is noise and should stay out: weight -0.004 with a
# fold spread of 6.9, which is a coefficient with no determinate sign.
#
# A fourth shoot moved the honest leave-one-out number from 59.4% to 64.0%,
# while a fifth (indoor gymnastics, almost nothing usable before editing) moved
# it DOWN to 57.3% and was excluded. More data helps only when the labels answer
# the same question; see the note in tools/cross_shoot.py.
# DEFAULT IS "legacy", deliberately, despite v2 being the better-validated
# ranker on every metric measured here. The reason is that those metrics all
# measure ORDERING, and the only real-world evidence available measures
# SELECTION, which is what a user actually experiences.
#
# The photographer ran a real cull on 99 frames with the legacy ranker and
# would have kept 34 of the 35 it returned, against a base rate of roughly 40
# keepers in 99. So legacy's selection is close to perfect on that shoot.
#
# v2 keeps only 8 of those same 35. Every one of its picks clears the gate, so
# nobody gets a blurry frame, but 27 of 35 frames change and there is no
# measurement of whether its 35 are as keepable as legacy's. Ordering better
# and selecting better are not the same claim, and shipping the second on
# evidence for the first would be guessing with 2,000 people's shoots.
#
# RESOLVED, and v2 is now the default. The blind A/B was run: both ranker's
# disagreement sets (28 frames each) were exported to folders labelled A and B
# by a coin flip the photographer could not see, and he was asked how many of
# each he would post rather than merely keep.
#
# His answer: "I'd save almost all of them from both, but A had stronger photos
# and more overall that I would actually post rather than just keep." A was v2.
#
# That phrasing is the result, more than a count would have been. "Almost all
# from both" is the GATE working, which is why the legacy ranker returned 34
# keepers out of 35. "More I would actually post" is the RANKING working, and
# that was a coin flip before today. The specific worry that held this back,
# that v2 might order better while selecting worse, is the thing the test
# contradicted.
#
# Set CLUTCHCULL_RANKER=legacy on the host to revert, no deploy required.
RANKER = os.getenv("CLUTCHCULL_RANKER", "v2").strip().lower()
# Signs are the content here. separation POSITIVE (melted background behind a
# clear subject) and subject_area NEGATIVE are the whole finding: size only
# counts as a correction to face visibility, not as a good thing by itself.
LEARNED_WEIGHTS = {
    # `detail_ratio` is the LARGEST weight and it is negative, which is the
    # whole two-stage finding in one line: whole-frame edge density is a direct
    # measure of background clutter, and the shipping preset ADDED it at +0.18.
    # Very stable too, fold spread 0.09.
    #
    # It also largely absorbs `separation`, which fell from +0.29 to +0.08 once
    # detail was in the model. Separation was added to express "melted
    # background behind a clear subject"; detail_ratio turns out to measure the
    # same thing better. Separation is kept because it still carries weight and
    # is the version that survives a busy subject, but the credit belongs to
    # detail.
    "detail_ratio":      -0.4106,
    "face_score":        +0.3880,
    "subject_area":      -0.2949,
    "subject_sharpness": +0.1703,
    "separation":        +0.0831,
    # Near-noise: weight 0.06 with a fold spread of 0.76. Retained only because
    # it never changes sign, and dropping it did not improve any fold.
    "exposure_balance":  +0.0600,
    # Both NEGATIVE: a second player overlapping the subject, and a frame full
    # of people, are each reasons to pass. Nothing else here can see that. The
    # subject stays sharp and separated with a defender crossing in front, so
    # sharpness and separation both rate the frame highly.
    #
    # Added after pose estimation failed. Pose asked what the body was doing;
    # this asks whether the photograph is intact.
    #
}

# Which features are log1p'd before standardising. MUST match the list in
# tools/cross_shoot.py zscore(), because these weights were fitted against that
# transform; applying a different one here would silently mis-scale the inputs
# and the ranking would be wrong in a way nothing would report. Laplacian
# variance spans orders of magnitude, so without the log a single tack-sharp
# frame drags the batch mean past every other frame and z-scoring cannot undo
# it. Ratios already bounded near 0-1 (detail_ratio, face_score, subject_area,
# exposure_balance) are left alone.
LEARNED_LOG = {"sharpness", "subject_sharpness", "frame_tiled", "eye_sharpness",
               "bg_sharpness", "separation"}

# `crowding` and `person_count` were shipped at four shoots and are now OUT.
# They were not wrong: on those four they added 1.5 points and soccer gained
# 5.5 (p=0.004). But the fifth shoot disagreed with them specifically, and the
# split is clean enough to act on. Adding that shoot changed the other folds by
#   with crowding/person_count   -1.2 on average
#   with detail/subject_sharp    +1.1 on average
# so the shoot was fine and the feature set was the problem. At five shoots
# core+detail wins on worst fold (61.1% vs 60.2%), mean (65.0% vs 64.4%) and
# stability (0/6 sign flips vs 0/6, but no fold-level conflict), which is three
# independent criteria agreeing rather than one number moving.
#
# Both are still COMPUTED and recorded, so they cost nothing to re-test. The
# honest position is that crowding helps on crowded sports and that five shoots
# is not enough to tell whether it generalises; a per-sport or per-preset model
# is the obvious thing to try once there are more.

# Below this many frames, batch statistics are meaningless and the learned
# ranker falls back to the legacy score. Mirrors _normalize's own threshold:
# percentiles and standard deviations both need samples.
LEARNED_MIN_BATCH = int(os.getenv("CLUTCHCULL_RANKER_MIN_BATCH", "8"))

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CANVAS_MAX_LONG_EDGE = 2880

SCORING_PRESETS = {
    "Sports Action": {"sharpness": 0.50, "faces": 0.17, "detail": 0.20, "contrast": 0.08, "exposure": 0.05},
    "Portraits": {"sharpness": 0.25, "faces": 0.30, "detail": 0.10, "contrast": 0.15, "exposure": 0.20},
    "Events": {"sharpness": 0.35, "faces": 0.22, "detail": 0.15, "contrast": 0.13, "exposure": 0.15},
    "Balanced": {"sharpness": 0.45, "faces": 0.17, "detail": 0.18, "contrast": 0.10, "exposure": 0.10},
}

CANVAS_RATIOS = {"3:4": (1080, 1440), "4:5": (1080, 1350), "1:1": (1080, 1080)}

# Person detector (COCO YOLOX-tiny). Sports subjects wear helmets and turn away,
# so face detection alone can't find them, this locates the ATHLETE'S BODY, which
# is what we must measure sharpness on.
YOLOX_MODEL_PATH = Path(__file__).parent / "models" / "object_detection_yolox_2022nov.onnx"
YOLOX_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "object_detection_yolox/object_detection_yolox_2022nov.onnx"
)
# The detector's activations are the single biggest memory consumer on a 512MB
# box (640 -> 349MB peak, 416 -> 282MB). Measured 320 vs 256 vs 224 on real
# frames: 256 saves ~11MB over 320 and finds exactly the same people, while 224
# starts missing them. So 256 is the floor worth taking. Env-tunable if you move
# to a bigger instance.
YOLOX_SIZE = int(os.getenv("CLUTCHCULL_YOLOX_SIZE", "256"))
PERSON_CONF = float(os.getenv("CLUTCHCULL_PERSON_CONF", "0.35"))
# ONE shared detector, not thread-local: a per-thread copy would load the whole
# network per concurrent request and blow a 512MB box instantly. cv2 DNN forward
# isn't thread-safe, so calls are serialized with _infer_lock, which is fine
# because we deliberately process one image at a time on a small instance.
_person_net = None
_yolox_lock = threading.Lock()
_infer_lock = threading.Lock()
_yolox_attempted = False

YUNET_MODEL_PATH = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


class _FaceHolder:
    """One thread's face detector. The detector is not safe to share between
    threads, so each thread has its own; it sits in a holder so that
    release_models() can let go of every thread's detector, not just its own."""
    __slots__ = ("detector", "failed", "__weakref__")

    def __init__(self):
        self.detector = None
        self.failed = False


_face_detector_local = threading.local()
_face_holders: "weakref.WeakSet[_FaceHolder]" = weakref.WeakSet()
_face_holders_lock = threading.Lock()
_yunet_lock = threading.Lock()
_yunet_attempted = False


@dataclass
class PhotoCandidate:
    path: Path
    sharpness: float = 0.0
    detail_ratio: float = 0.0
    contrast: float = 0.0
    brightness_mean: float = 0.0
    exposure_balance: float = 0.0
    subject_sharpness: float = 0.0
    frame_tiled: float = 0.0   # tiled frame sharpness, for the focus RATIO only
    face_score: float = 0.0
    has_face: bool = False     # True only if the subject was really LOCATED
    # --- signals the detectors already produced and we used to discard ---
    ball_score: float = 0.0    # sports object present, weighted by nearness to subject
    eye_sharpness: float = 0.0 # absolute sharpness measured at the EYES
    bg_sharpness: float = 0.0  # sharpness of the frame EXCLUDING the subject
    # The subject box was already being computed and then discarded. Both of
    # these are free (no extra image work) and both describe the thing the
    # photographer actually asked for: "a blurry background, clear subject, and
    # a large subject taking up a lot of it."
    subject_area: float = 0.0  # subject box as a FRACTION of the frame, 0-1
    separation: float = 0.0    # subject sharpness / background sharpness
    # Composition, all free: these come from detections already computed.
    # Motivated by what actually gets a sports frame deleted, which pose
    # estimation turned out not to capture.
    edge_contact: float = 0.0  # share of the subject box on the frame edge (cut off)
    person_count: float = 0.0  # people detected; a crowd is a different photo
    crowding: float = 0.0      # how much another person overlaps the subject
    off_center: float = 0.0    # subject centre distance from frame centre, 0-1
    perceptual_hash: imagehash.ImageHash | None = None
    score: float = 0.0
    score_breakdown: dict = field(default_factory=dict)
    selection_reason: str = ""
    soft: bool = False


# --- face model (downloaded once at runtime) ------------------------------
def ensure_yunet_model() -> bool:
    global _yunet_attempted
    if YUNET_MODEL_PATH.exists():
        return True
    with _yunet_lock:
        if YUNET_MODEL_PATH.exists():
            return True
        if _yunet_attempted:
            return False
        _yunet_attempted = True
        try:
            import requests

            YUNET_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            resp = requests.get(YUNET_MODEL_URL, timeout=20)
            resp.raise_for_status()
            YUNET_MODEL_PATH.write_bytes(resp.content)
            return True
        except Exception:
            return False


def _get_face_detector():
    holder = getattr(_face_detector_local, "holder", None)
    if holder is None:
        holder = _face_detector_local.holder = _FaceHolder()
        with _face_holders_lock:
            _face_holders.add(holder)
    if holder.failed:
        return None
    det = holder.detector
    if det is None:
        if not ensure_yunet_model() or not hasattr(cv2, "FaceDetectorYN"):
            holder.failed = True
            return None
        try:
            det = holder.detector = cv2.FaceDetectorYN.create(
                str(YUNET_MODEL_PATH), "", (320, 320), 0.6, 0.3, 5000
            )
        except Exception:
            holder.failed = True
            return None
    return det


def detect_faces(bgr):
    det = _get_face_detector()
    if det is None:
        return []
    try:
        h, w = bgr.shape[:2]
        det.setInputSize((w, h))
        _, faces = det.detect(bgr)
        if faces is None:
            return []
        # YuNet returns 15 values per face: box(4), five landmarks(10), conf(1).
        # The landmarks were being thrown away. They are the cheapest route to
        # the thing that actually decides a portrait, which is whether the EYES
        # are sharp, not whether the torso is. Returned as a 6th element so the
        # existing 5-tuple unpacking in callers keeps working.
        out = []
        for f in faces:
            lm = [(float(f[4 + 2 * i]), float(f[5 + 2 * i])) for i in range(5)] if len(f) >= 15 else []
            out.append((float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1]), lm))
        return out
    except Exception:
        return []


def detect_faces_scaled(rgb):
    """Detect on a downscaled copy for speed, then scale boxes back to full res.
    ~2x faster than detecting at metrics resolution, with no meaningful accuracy
    loss for the primary (foreground) subject."""
    h, w = rgb.shape[:2]
    if w > FACE_DETECT_WIDTH:
        sh = max(1, int(h * FACE_DETECT_WIDTH / w))
        small = cv2.resize(rgb, (FACE_DETECT_WIDTH, sh), interpolation=cv2.INTER_AREA)
        inv = w / FACE_DETECT_WIDTH
    else:
        small, inv = rgb, 1.0
    faces = detect_faces(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if inv != 1.0:
        faces = [(x * inv, y * inv, fw * inv, fh * inv, conf,
                  [(px * inv, py * inv) for px, py in lm])
                 for (x, y, fw, fh, conf, lm) in faces]
    return faces


def ensure_yolox_model() -> bool:
    global _yolox_attempted
    if YOLOX_MODEL_PATH.exists():
        return True
    with _yolox_lock:
        if YOLOX_MODEL_PATH.exists():
            return True
        if _yolox_attempted:
            return False
        _yolox_attempted = True
        try:
            import requests

            YOLOX_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            resp = requests.get(YOLOX_MODEL_URL, timeout=120)
            resp.raise_for_status()
            YOLOX_MODEL_PATH.write_bytes(resp.content)
            return True
        except Exception:
            return False


def person_detection_enabled() -> bool:
    """Kill switch: set CLUTCHCULL_PERSON=0 to disable person detection if the
    instance is memory-starved. Culling still works (face -> center fallback) and
    still benefits from the higher analysis resolution."""
    return os.getenv("CLUTCHCULL_PERSON", "1").strip().lower() not in ("0", "false", "no")


def _get_person_net():
    global _person_net
    if _person_net is None:
        with _yolox_lock:
            if _person_net is None:
                if not person_detection_enabled():
                    _person_net = False
                elif not ensure_yolox_model():
                    _person_net = False
                else:
                    try:
                        _person_net = cv2.dnn.readNet(str(YOLOX_MODEL_PATH))
                    except Exception:
                        _person_net = False
    return _person_net or None


def release_models() -> None:
    """Let go of the person detector and every thread's face detector. Each
    loads again the next time it is needed.

    For the one caller that needs the room: the number reader, which only runs
    while no cull is running (gate.py). A cull that is somehow mid-photo keeps
    working, because it holds its own reference until it is done."""
    global _person_net
    with _yolox_lock:
        if _person_net is not None and _person_net is not False:   # keep a recorded failure
            _person_net = None
    with _face_holders_lock:
        holders = list(_face_holders)
    for h in holders:
        h.detector = None
    import gc

    gc.collect()


_YOLOX_GRID = None


def _yolox_grid():
    """Grid + stride tensors for decoding YOLOX output (built once)."""
    global _YOLOX_GRID
    if _YOLOX_GRID is None:
        grids, strides = [], []
        for s in (8, 16, 32):
            g = YOLOX_SIZE // s
            xv, yv = np.meshgrid(np.arange(g), np.arange(g))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((g * g, 1), s))
        _YOLOX_GRID = (np.concatenate(grids), np.concatenate(strides))
    return _YOLOX_GRID


# COCO classes worth keeping for a sports cull. The detector is a full 80-class
# COCO model and we were discarding 79 of them: the tensor is already computed,
# so reading these costs one argmax and nothing else. Measured on a real soccer
# shoot, "sports ball" fires on 21 of 33 frames at up to 0.83 confidence.
BALL_CLASS = 32          # sports ball
EQUIPMENT_CLASSES = {32, 34, 35, 38, 36, 30, 31, 37, 29}  # ball, bat, glove, racket, board, skis...


def detect_objects(bgr, conf=None):
    """Return {class_id: [(x, y, w, h, conf)]} in `bgr` pixel coords.

    One forward pass serves every class. detect_persons() is a thin wrapper so
    existing callers are unaffected.
    """
    net = _get_person_net()
    if net is None:
        return {}
    thr = PERSON_CONF if conf is None else conf
    try:
        h, w = bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(bgr, (YOLOX_SIZE, YOLOX_SIZE)), 1.0, (YOLOX_SIZE, YOLOX_SIZE), swapRB=True
        )
        with _infer_lock:  # shared net: one inference at a time
            net.setInput(blob)
            out = net.forward()[0]
        grids, strides = _yolox_grid()
        xy = (out[:, 0:2] + grids) * strides
        wh = np.exp(out[:, 2:4]) * strides
        cls_scores = out[:, 5:]
        scores = out[:, 4] * cls_scores.max(1)
        labels = cls_scores.argmax(1)
        sx, sy = w / float(YOLOX_SIZE), h / float(YOLOX_SIZE)
        found: dict[int, list] = {}
        for cls in np.unique(labels[scores > thr]):
            keep = (labels == cls) & (scores > thr)
            bxy, bwh, sc = xy[keep], wh[keep], scores[keep]
            boxes = np.stack([bxy[:, 0] - bwh[:, 0] / 2, bxy[:, 1] - bwh[:, 1] / 2,
                              bwh[:, 0], bwh[:, 1]], 1)
            idx = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), thr, 0.45)
            if len(idx) == 0:
                continue
            found[int(cls)] = [
                (float(boxes[i][0] * sx), float(boxes[i][1] * sy),
                 float(boxes[i][2] * sx), float(boxes[i][3] * sy), float(sc[i]))
                for i in np.array(idx).flatten()
            ]
        return found
    except Exception:
        return {}


def detect_persons(bgr):
    """Return [(x, y, w, h, conf)] for people, in `bgr` pixel coords."""
    return detect_objects(bgr).get(0, [])


def _region_sharpness(gray, x0, y0, x1, y1, tiles=4):
    """Sharpness of a region, robust to a few crisp background edges sneaking into
    the box. Plain variance is dominated by the single sharpest thing present, so
    we tile the region and take a high percentile, 'is most of the subject sharp?'
    rather than 'is anything in this box sharp?'."""
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(gray.shape[1], int(x1)), min(gray.shape[0], int(y1))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    crop = gray[y0:y1, x0:x1]
    lap = cv2.Laplacian(crop, cv2.CV_32F)  # 32F not 64F: half the memory, same ranking
    h, w = lap.shape
    th, tw = max(1, h // tiles), max(1, w // tiles)
    vals = []
    for ty in range(0, h - th + 1, th):
        for tx in range(0, w - tw + 1, tw):
            vals.append(lap[ty:ty + th, tx:tx + tw].var())
    if not vals:
        return float(lap.var())
    # 75th percentile: the subject's detailed areas, ignoring flat jersey/sky and
    # without letting one sharp background sliver carry the whole frame.
    return float(np.percentile(vals, 75))


def _face_presence(faces, img_w) -> float:
    """How prominent and confident the clearest face is (0-1)."""
    if not faces or not img_w:
        return 0.0
    x, y, fw, fh, conf = max(faces, key=lambda f: f[2] * f[3])[:5]
    return min(1.0, fw / (FACE_FULL_W * img_w)) * conf


def _pick_subject(persons, faces, img_w, img_h):
    """Choose the subject box: prefer a detected PERSON (works with helmets and
    backs turned), then a face, then fall back to a center crop."""
    cx, cy = img_w / 2.0, img_h / 2.0
    maxd = (cx ** 2 + cy ** 2) ** 0.5 or 1.0

    def score_box(x, y, bw, bh, conf):
        bcx, bcy = x + bw / 2.0, y + bh / 2.0
        centrality = 1.0 - min(1.0, ((bcx - cx) ** 2 + (bcy - cy) ** 2) ** 0.5 / maxd)
        return (bw * bh) * (0.55 + 0.45 * centrality) * conf

    if persons:
        x, y, bw, bh, conf = max(persons, key=lambda p: score_box(*p))
        pad_x, pad_y = bw * 0.05, bh * 0.05
        subj = (x - pad_x, y - pad_y, x + bw + pad_x, y + bh + pad_y)
        # Confidence that there's a clear subject: bigger + surer = better.
        # A visible face is the strongest "clear subject" signal there is, so it
        # still counts even when a person box was what located the subject.
        # Previously face detection was discarded entirely whenever a person was
        # found, which made the 'faces' factor useless on portrait-style shots.
        presence = max(
            min(1.0, (bw * bh) / (0.16 * img_w * img_h)) * conf,
            _face_presence(faces, img_w),
        )
        return subj, presence, "person"
    if faces:
        x, y, fw, fh, conf = max(faces, key=lambda f: score_box(*f[:5]))[:5]
        subj = (x - fw * 0.6, y - fh * 0.5, x + fw * 1.6, y + fh + fh * 1.4)
        return subj, _face_presence(faces, img_w), "face"
    mw, mh = img_w * 0.225, img_h * 0.225
    return (mw, mh, img_w - mw, img_h - mh), 0.0, "center"


def _subject_metrics(gray, faces, img_w, img_h):
    if faces:
        cx, cy = img_w / 2.0, img_h / 2.0
        maxd = (cx ** 2 + cy ** 2) ** 0.5 or 1.0

        def priority(f):
            x, y, fw, fh, conf = f[:5]
            fcx, fcy = x + fw / 2.0, y + fh / 2.0
            centrality = 1.0 - min(1.0, ((fcx - cx) ** 2 + (fcy - cy) ** 2) ** 0.5 / maxd)
            return (fw * fh) * (0.5 + 0.5 * centrality) * conf

        x, y, fw, fh, conf = max(faces, key=priority)[:5]
        x0, y0 = int(max(0, x - fw * 0.6)), int(max(0, y - fh * 0.5))
        x1, y1 = int(min(img_w, x + fw * 1.6)), int(min(img_h, y + fh + fh * 1.4))
        face_score = min(1.0, (fw / (0.22 * img_w)) if img_w else 0.0) * conf
    else:
        mw, mh = int(img_w * 0.225), int(img_h * 0.225)
        x0, y0, x1, y1 = mw, mh, img_w - mw, img_h - mh
        face_score = 0.0
    crop = gray[y0:y1, x0:x1]
    src = crop if crop.size else gray
    return float(cv2.Laplacian(src, cv2.CV_64F).var()), face_score


def _load_metrics_image(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as img:
            ow, oh = img.size
            if ow > METRICS_MAX_WIDTH:
                img.draft("RGB", (METRICS_MAX_WIDTH, max(1, int(oh * METRICS_MAX_WIDTH / ow))))
            # Apply the camera's rotation BEFORE detection. Vertically shot frames
            # carry Orientation=6/8 and were previously analysed lying on their
            # side, which badly hurts face and person detection, both models are
            # trained on upright images.
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            # Cap the LONG edge, not the width, so portrait and landscape frames
            # get the same pixel budget (and the same memory cost) after rotation.
            long_edge = max(img.width, img.height)
            if long_edge > METRICS_MAX_WIDTH:
                scale = METRICS_MAX_WIDTH / long_edge
                img = img.resize(
                    (max(1, int(img.width * scale)), max(1, int(img.height * scale))),
                    RESAMPLING.BILINEAR,
                )
            else:
                img = img.copy()
            return img
    except Exception:
        return None


def _composition(persons, subj, img_w: int, img_h: int) -> tuple:
    """Composition readings from boxes that were already computed.

    Each one is here because it is a reason a sports frame gets deleted that no
    existing feature can express:

    edge_contact - a player clipped by the frame edge. Half an arm missing ruins
        an otherwise perfect frame, and every current feature would rate it
        highly: still sharp, still separated, still well lit. Measured as the
        share of the subject box perimeter sitting on the frame boundary, which
        catches the cut-off case without punishing a subject merely near the
        edge.

    person_count / crowding - a defender crossing in front of the subject. The
        subject box stays sharp, so sharpness and separation both miss it;
        crowding is the overlap of the next-largest person with the subject.

    off_center - dead-centre subjects read as snapshots. Deliberately NOT
        rule-of-thirds scoring: that assumes a composition convention the
        photographer may not share, and the whole point of the learned ranker is
        to stop assuming. This just reports the distance so the fit can decide
        whether it means anything.
    """
    x0, y0, x1, y1 = (float(v) for v in subj)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    tol = 2.0                                  # a box within 2px of the edge is on it
    touching = 0.0
    if x0 <= tol:
        touching += h
    if y0 <= tol:
        touching += w
    if x1 >= img_w - tol:
        touching += h
    if y1 >= img_h - tol:
        touching += w
    edge_contact = min(1.0, touching / (2.0 * (w + h)))

    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    # Normalised by the half-diagonal so the result is 0 at centre and 1 at a
    # corner regardless of aspect ratio.
    half_diag = max(1.0, float(np.hypot(img_w, img_h)) / 2.0)
    off_center = min(1.0, float(np.hypot(cx - img_w / 2.0, cy - img_h / 2.0)) / half_diag)

    crowding = 0.0
    subj_area = w * h
    for (px, py, pw, ph, _conf) in (p[:5] for p in persons):
        px, py, pw, ph = float(px), float(py), float(pw), float(ph)
        # Skip the subject itself: whichever box IS the subject overlaps it
        # completely and would make every frame look crowded.
        ix = max(0.0, min(x1, px + pw) - max(x0, px))
        iy = max(0.0, min(y1, py + ph) - max(y0, py))
        inter = ix * iy
        if inter > 0.9 * min(subj_area, pw * ph):
            continue
        crowding = max(crowding, inter / max(subj_area, 1.0))
    return edge_contact, float(len(persons)), min(1.0, crowding), off_center


def _background_sharpness(gray, subj) -> float:
    """Sharpness of everything EXCEPT the subject.

    This is the metric a sports photographer is actually optimising when they
    shoot wide open: a clean, melted background behind a clear subject. The
    engine could previously only PENALISE a soft subject (_focus_factor caps at
    1.0), so a frame with beautiful separation scored exactly the same as one
    where the whole scene was equally sharp.

    Measured against 166 pairwise judgements on a real shoot, background
    sharpness correlates -0.24 with what the photographer preferred, stronger
    than detail (-0.28 but also a proxy for this) and far stronger than subject
    sharpness itself (-0.05) among frames that already passed the blur gate.

    The subject box is blanked rather than cropped around, so the subject's own
    sharpness cannot inflate the number meant to describe what is behind it.
    """
    x0, y0, x1, y1 = (int(max(0, v)) for v in subj)
    bg = gray.copy()
    bg[y0:y1, x0:x1] = 0
    if int((bg > 0).sum()) < 100:        # subject fills the frame; nothing behind it
        return 0.0
    return float(cv2.Laplacian(bg, cv2.CV_32F).var())


def _ball_score(objects, subj, img_w, img_h) -> float:
    """Is the ball (or sport equipment) in frame, and is it near the subject?

    Free signal: the detector is an 80-class COCO model and this reads classes
    it already produced. For a sports photographer the ball is most of the
    difference between a moment and a man standing on grass, and no
    general-purpose culler has it.

    Returns 0 when nothing is found, rising toward 1 as the object sits closer
    to the subject box. Nearness matters: a ball 40 metres upfield behind a
    portrait is not what makes that frame worth keeping.
    """
    boxes = [b for cls in EQUIPMENT_CLASSES for b in objects.get(cls, [])]
    if not boxes:
        return 0.0
    sx0, sy0, sx1, sy1 = subj
    scx, scy = (sx0 + sx1) / 2.0, (sy0 + sy1) / 2.0
    diag = (img_w ** 2 + img_h ** 2) ** 0.5 or 1.0
    best = 0.0
    for (x, y, w, h, conf) in boxes:
        bcx, bcy = x + w / 2.0, y + h / 2.0
        d = ((bcx - scx) ** 2 + (bcy - scy) ** 2) ** 0.5 / diag
        best = max(best, conf * max(0.0, 1.0 - d / 0.5))   # fades out by half a diagonal
    return min(1.0, best)


def _eye_sharpness(gray, faces) -> float:
    """Sharpness measured at the EYES, not across the whole torso.

    Subject sharpness currently averages a person-sized box, so a tack-sharp
    jersey with a soft face scores well. For any frame with a visible face the
    eyes are what a photographer actually judges. YuNet already returns the eye
    landmarks; this just stops throwing them away.

    Returns 0.0 when no usable landmarks exist, in which case callers should
    fall back to subject sharpness rather than treating it as a failure.
    """
    if not faces:
        return 0.0
    f = max(faces, key=lambda q: q[2] * q[3])
    if len(f) < 6 or not f[5]:
        return 0.0
    fw = f[2]
    h, w = gray.shape[:2]
    vals = []
    for (px, py) in f[5][:2]:                      # right eye, left eye
        r = max(6, int(fw * 0.28))                 # window scales with face size
        x0, y0 = int(max(0, px - r)), int(max(0, py - r))
        x1, y1 = int(min(w, px + r)), int(min(h, py + r))
        patch = gray[y0:y1, x0:x1]
        if patch.size >= 36:
            vals.append(float(cv2.Laplacian(patch, cv2.CV_32F).var()))
    return max(vals) if vals else 0.0


def compute_metrics(path: Path) -> PhotoCandidate | None:
    preview = _load_metrics_image(path)
    if preview is None:
        return None
    rgb = np.array(preview)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contrast = float(gray.std())
    brightness = float(gray.mean())
    edges = cv2.Canny(gray, 100, 200)
    detail = float(np.count_nonzero(edges) / edges.size)
    exposure = max(0.0, 1.0 - abs(brightness - 127.5) / 127.5)
    h, w = gray.shape[:2]
    # Whole-frame sharpness, measured the same robust (tiled) way as the subject
    # so the two are directly comparable for the focus-miss check.
    # NOTE: `sharpness` MUST stay the raw global Laplacian variance: the # blur_threshold slider (default 40) is calibrated against this scale. Using
    # a tiled percentile here silently shifted the scale and rejected entire
    # shoots. The tiled value is kept separately, for the focus RATIO only.
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    frame_tiled = _region_sharpness(gray, 0, 0, w, h, tiles=6)
    faces = detect_faces_scaled(rgb)
    objects = detect_objects(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    persons = objects.get(0, [])
    (sx0, sy0, sx1, sy1), presence, src = _pick_subject(persons, faces, w, h)
    subject_sharp = _region_sharpness(gray, sx0, sy0, sx1, sy1)
    ball = _ball_score(objects, (sx0, sy0, sx1, sy1), w, h)
    eyes = _eye_sharpness(gray, faces)
    bg = _background_sharpness(gray, (sx0, sy0, sx1, sy1))
    # Subject box as a fraction of the frame. `presence`/face_score is NOT this:
    # it is a confidence that a subject was found, so a tightly-cropped player
    # and a distant one both score high. Clamped because _pick_subject can
    # return a box slightly outside the frame.
    area = max(0.0, min(1.0, ((sx1 - sx0) * (sy1 - sy0)) / float(max(w * h, 1))))
    # Separation, as a ratio rather than two separate numbers, because what
    # matters is the CONTRAST between subject and background, not either alone.
    # A ratio also survives the per-shoot normalisation that absolute Laplacian
    # values do not: it is already scale-free across lighting and lenses.
    separation = subject_sharp / (bg + 1.0)
    edge_c, n_people, crowd, off_c = _composition(persons, (sx0, sy0, sx1, sy1), w, h)
    return PhotoCandidate(
        path=path, sharpness=sharpness, frame_tiled=frame_tiled, detail_ratio=detail,
        contrast=contrast, brightness_mean=brightness, exposure_balance=exposure,
        subject_sharpness=subject_sharp, face_score=presence,
        ball_score=ball, eye_sharpness=eyes, bg_sharpness=bg,
        subject_area=area, separation=separation,
        edge_contact=edge_c, person_count=n_people, crowding=crowd,
        off_center=off_c,
        has_face=(src != "center"),  # subject was actually located, not guessed
        perceptual_hash=imagehash.phash(preview),
    )


def _normalize(values):
    """Robust 0-1 scaling, clipped to the 5th-95th percentile.

    Plain min-max is destroyed by a single outlier: in a 500-photo shoot one
    frame of chain-link fence or crowd texture has enormous edge variance, which
    sets the max and collapses every other photo toward 0, leaving only the
    un-normalized exposure term and capping the whole shoot around 9/100.
    Clipping to percentiles keeps real magnitude differences while ignoring
    extremes. Small batches fall back to min-max (percentiles need samples)."""
    if not values:
        return []
    arr = np.asarray(values, dtype=float)
    if arr.size >= 8:
        lo, hi = float(np.percentile(arr, 5)), float(np.percentile(arr, 95))
    else:
        lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return [0.5] * len(values)
    return [float(v) for v in np.clip((arr - lo) / (hi - lo), 0.0, 1.0)]


_BADGE = {"sharpness": "Sharp subject", "faces": "Clear subject", "detail": "Rich detail",
          "contrast": "Clean contrast", "exposure": "Well-exposed",
          "separation": "Clean background", "framing": "Well framed",
          "light": "Good light"}

# Learned feature name -> the key used in score_breakdown, which _BADGE then
# turns into words. Two layers because a photographer should read "Clean
# background", not "detail_ratio". A feature missing from here falls through to
# its own name rather than disappearing, so adding a weight cannot silently
# drop a component from the breakdown.
_LEARNED_BADGE = {
    # Negative weight, so a HIGH contribution means LOW whole-frame detail,
    # which is a clean uncluttered background. The badge describes what the
    # photographer sees, not the sign of the coefficient.
    "detail_ratio": "separation",
    "separation": "separation",
    "face_score": "faces",
    "subject_area": "framing",
    "subject_sharpness": "sharpness",
    "exposure_balance": "exposure",
    "brightness_mean": "light",
    "crowding": "framing",
    "person_count": "framing",
    "edge_contact": "framing",
}


def _unit(contribution: float) -> float:
    """A weighted contribution (z-units, signed) onto 0-1 for display.

    Only used for the badge and the breakdown bars. Monotonic, so the LARGEST
    contribution is still the largest after mapping, which is all the badge
    selection depends on.
    """
    return max(0.0, min(1.0, 0.5 + contribution / 2.0))


def _learned_scores(cands):
    """Stage-two score per candidate, or (None, None) if the batch is too small.

    Standardises each feature WITHIN the batch, the same way the weights were
    fitted. That is deliberate rather than convenient: raw Laplacian variance
    depends on light, lens and ISO, so an absolute threshold tuned on an
    afternoon game means nothing at dusk. It also matches what the rest of the
    engine already does with percentile normalisation, so a photo's rank stays a
    statement about this shoot.

    Returns (totals, parts). Totals are raw linear scores in z-units (roughly
    -2..+2), not percentages; callers map them for display, and the ORDER is the
    real output. Parts is the per-feature weighted contribution for each frame,
    which is what the badge is chosen from: the feature that most helped THIS
    photo, rather than a caption picked from a formula no longer in use.
    """
    if RANKER != "v2" or len(cands) < LEARNED_MIN_BATCH:
        return None, None
    cols = {}
    for f in LEARNED_WEIGHTS:
        vals = np.array([float(getattr(c, f, 0.0) or 0.0) for c in cands])
        if f in LEARNED_LOG:
            vals = np.log1p(np.maximum(vals, 0.0))
        sd = float(vals.std())
        # A feature that is constant across the batch contributes nothing rather
        # than dividing by ~0. Happens for real: a detector can fire identically
        # on every frame of a shoot.
        cols[f] = (vals - vals.mean()) / sd if sd > 1e-9 else np.zeros(len(vals))
    out = np.zeros(len(cands))
    for f, w in LEARNED_WEIGHTS.items():
        out += w * cols[f]
    parts = [{f: float(LEARNED_WEIGHTS[f] * cols[f][i]) for f in LEARNED_WEIGHTS}
             for i in range(len(cands))]
    return [float(v) for v in out], parts


def _effective_subject_sharpness(c: PhotoCandidate) -> float:
    """Absolute subject sharpness, discounted when focus missed to background."""
    return c.subject_sharpness * _focus_factor(c)


def add_scores(cands, weights, blur_threshold=40.0):
    if not cands:
        return []
    total = sum(weights.values()) or 1.0
    w = {k: v / total for k, v in weights.items()}
    subj = _normalize([c.subject_sharpness for c in cands])
    det = _normalize([c.detail_ratio for c in cands])
    con = _normalize([c.contrast for c in cands])
    exp = [c.exposure_balance for c in cands]
    fac = [min(1.0, max(0.0, c.face_score)) for c in cands]
    learned, learned_parts = _learned_scores(cands)
    for i, c in enumerate(cands):
        # Focus-miss guard: how sharp is the SUBJECT vs the whole frame? A shot
        # where focus fell on the background (soft subject, crisp background) has
        # a low ratio and gets its sharpness credit cut. Detail (whole-frame edge
        # richness) is cut the same way so a crisp background can't carry a soft
        # subject to the top.
        focus = _focus_factor(c)
        sharp_i = subj[i] * focus
        # Eyes, when we have them. Compared against the same absolute blur
        # floor the gate uses, so this does not reintroduce batch dependence.
        if EYE_WEIGHT > 0.0 and c.eye_sharpness > 0.0:
            eye_q = max(0.0, min(1.0, (c.eye_sharpness - blur_threshold)
                                 / max(1e-6, blur_threshold * SHARP_GATE_SPAN - blur_threshold)))
            sharp_i = (1.0 - EYE_WEIGHT) * sharp_i + EYE_WEIGHT * eye_q
        detail_i = det[i] * (0.5 + 0.5 * focus)  # background detail counts less on a focus miss
        c.score_breakdown = {"sharpness": sharp_i, "faces": fac[i], "detail": detail_i,
                             "contrast": con[i], "exposure": exp[i]}
        base = 100 * (w.get("sharpness", 0) * sharp_i + w.get("faces", 0) * fac[i]
                      + w.get("detail", 0) * detail_i + w.get("contrast", 0) * con[i]
                      + w.get("exposure", 0) * exp[i])
        # Sharpness GATE (multiplicative, ABSOLUTE): a soft subject caps the whole
        # score, so good light/contrast/background-detail can't rescue an out-of-
        # focus shot. Measured against the blur floor, not the batch, so a set of
        # genuinely sharp keepers isn't dinged for having a relatively-softer one.
        eff = _effective_subject_sharpness(c)
        lo, hi = blur_threshold, blur_threshold * SHARP_GATE_SPAN
        q = 0.0 if hi <= lo else max(0.0, min(1.0, (eff - lo) / (hi - lo)))
        gate = SHARP_GATE_FLOOR + (1.0 - SHARP_GATE_FLOOR) * q
        # Subject separation: a melted background behind a located subject.
        # Only applied when the subject was actually FOUND; on a centre-crop
        # guess a low background reading usually means the whole frame is soft,
        # which is the opposite of what this is meant to reward.
        if BOKEH_WEIGHT > 0.0 and c.has_face:
            sep = max(0.0, min(1.0, 1.0 - (c.bg_sharpness / max(BOKEH_SPAN, 1e-6))))
            base = base * (1.0 - BOKEH_WEIGHT) + base * BOKEH_WEIGHT * (0.5 + sep)
        if learned is not None:
            # STAGE TWO. Replaces the preset arithmetic, keeps the gate.
            #
            # A logistic maps z-units onto 0-100 because the weights were fitted
            # by logistic regression, so this is the model's own probability
            # scale: 50 is an average frame for this shoot, and a score reads as
            # "how often would he pick this over a typical frame here". It is
            # monotonic, so ordering is untouched by the mapping.
            base = 100.0 / (1.0 + float(np.exp(-max(-50.0, min(50.0, learned[i])))))
            # Breakdown drives the badge, so it has to describe what actually
            # won. Reporting the legacy components here would caption a photo
            # with a reason that no longer had anything to do with its rank.
            #
            # Built from LEARNED_WEIGHTS rather than a fixed list of keys. The
            # fixed version raised KeyError the first time the feature set
            # changed, which means every future change to the weights would
            # have been a crash waiting in production.
            c.score_breakdown = {
                _LEARNED_BADGE.get(f, f): _unit(v)
                for f, v in learned_parts[i].items()
            }
        c.score = base * gate
        if BALL_BONUS > 0.0 and c.ball_score > 0.0:
            # A bonus, never a penalty: most frames legitimately have no ball
            # in them, so absence must not be evidence of a bad photograph.
            c.score = min(100.0, c.score + BALL_BONUS * c.ball_score)
        # Only flag 'soft' when we actually located the subject: a guessed
        # center crop isn't trustworthy enough to warn on.
        c.soft = bool(c.has_face) and SHARP_SOFT_MARK > 0 and eff < blur_threshold * SHARP_SOFT_MARK
        if c.soft:
            c.selection_reason = "Soft focus" if focus >= 0.55 else "Soft subject"
        else:
            top = max(c.score_breakdown.items(), key=lambda kv: kv[1])
            c.selection_reason = _BADGE.get(top[0], "Strong pick")
    return cands


def _focus_factor(c: PhotoCandidate) -> float:
    """1.0 when the subject is as sharp as (or sharper than) the frame; drops
    toward FOCUS_FLOOR as the subject gets softer than the background. No-face
    shots (subject is only a center guess) are trusted a little less."""
    # Compare like with like: both sides are tiled measures. (Comparing the
    # tiled subject against the raw global variance mixes scales and skews low.)
    ratio = c.subject_sharpness / (c.frame_tiled + 1e-6)
    factor = FOCUS_FLOOR + (1.0 - FOCUS_FLOOR) * min(1.0, ratio / FOCUS_MIN)
    if not c.has_face:
        factor *= NOFACE_TRUST
    return max(FOCUS_FLOOR * (NOFACE_TRUST if not c.has_face else 1.0), min(1.0, factor))


def remove_duplicates(cands, threshold):
    """Return (kept, dup_map) where dup_map[keeper_name] = [near-dup candidates]."""
    kept = []
    dup_map: dict = {}
    for c in sorted(cands, key=lambda x: -x.score):
        dup_of = None
        for k in kept:
            if c.perceptual_hash is not None and k.perceptual_hash is not None:
                if (c.perceptual_hash - k.perceptual_hash) <= threshold:
                    dup_of = k
                    break
        if dup_of is not None:
            dup_map.setdefault(dup_of.path.name, []).append(c)
        else:
            kept.append(c)
    return kept, dup_map


# --- metrics <-> JSON (so the browser can cache them and re-rank instantly) --
def _metrics_to_dict(c: PhotoCandidate) -> dict:
    return {
        "filename": c.path.name,
        "sharpness": c.sharpness,
        "detail_ratio": c.detail_ratio,
        "contrast": c.contrast,
        "brightness_mean": c.brightness_mean,
        "exposure_balance": c.exposure_balance,
        "subject_sharpness": c.subject_sharpness,
        "frame_tiled": c.frame_tiled,
        "face_score": c.face_score,
        "has_face": c.has_face,
        "ball_score": c.ball_score,
        "eye_sharpness": c.eye_sharpness,
        "bg_sharpness": c.bg_sharpness,
        "subject_area": c.subject_area,
        "separation": c.separation,
        "edge_contact": c.edge_contact,
        "person_count": c.person_count,
        "crowding": c.crowding,
        "off_center": c.off_center,
        "phash": str(c.perceptual_hash) if c.perceptual_hash is not None else None,
    }


def _dict_to_candidate(d: dict) -> PhotoCandidate:
    ph = d.get("phash")
    return PhotoCandidate(
        path=Path(d.get("filename", "")),
        sharpness=float(d.get("sharpness", 0.0)),
        detail_ratio=float(d.get("detail_ratio", 0.0)),
        contrast=float(d.get("contrast", 0.0)),
        brightness_mean=float(d.get("brightness_mean", 0.0)),
        exposure_balance=float(d.get("exposure_balance", 0.0)),
        subject_sharpness=float(d.get("subject_sharpness", 0.0)),
        frame_tiled=float(d.get("frame_tiled", d.get("sharpness", 0.0))),
        face_score=float(d.get("face_score", 0.0)),
        has_face=bool(d.get("has_face", False)),
        # Default 0.0 so metrics cached by a browser BEFORE these existed still
        # rank: the /rank endpoint replays whatever the client stored, and a
        # KeyError there would break re-ranking for anyone mid-session.
        ball_score=float(d.get("ball_score", 0.0)),
        eye_sharpness=float(d.get("eye_sharpness", 0.0)),
        bg_sharpness=float(d.get("bg_sharpness", 0.0)),
        subject_area=float(d.get("subject_area", 0.0)),
        separation=float(d.get("separation", 0.0)),
        edge_contact=float(d.get("edge_contact", 0.0)),
        person_count=float(d.get("person_count", 0.0)),
        crowding=float(d.get("crowding", 0.0)),
        off_center=float(d.get("off_center", 0.0)),
        perceptual_hash=imagehash.hex_to_hash(ph) if ph else None,
    )


def _cpu_workers(n_items: int) -> int:
    # Metrics ops (OpenCV, PIL, numpy, YuNet) release the GIL, so threads give
    # real parallelism. Capped low (and overridable) to stay within the tight
    # free-tier memory budget, each worker holds a decoded image + detector.
    # 1 by default: Render Starter is 0.5 CPU / 512MB, so extra threads buy no
    # throughput and only add memory pressure. Raise via env on a bigger box.
    cap = int(os.getenv("CLUTCHCULL_WORKERS", "1"))
    return max(1, min(cap, os.cpu_count() or 2, n_items))


def _release_memory() -> None:
    """Hand freed pages back to the OS.

    Python releases the image arrays promptly, but glibc holds the arena, so
    RSS stays pinned at peak and the next request pushes the container over its
    limit. malloc_trim returns it. Best-effort: absent on macOS and musl.
    """
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def compute_metrics_batch(image_paths) -> list[dict]:
    """Compute per-image metrics in PARALLEL. Each dict is JSON-serializable and
    self-contained, so the browser can cache it and re-rank (change sliders)
    without re-uploading or recomputing. Unreadable images -> {'unreadable': True}."""
    paths = list(image_paths)
    if not paths:
        return []

    def work(p):
        m = compute_metrics(p)
        if m is None:
            return {"filename": Path(p).name, "unreadable": True}
        return _metrics_to_dict(m)

    workers = _cpu_workers(len(paths))
    if workers == 1:
        out = [work(p) for p in paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(work, paths))
    _release_memory()
    return out


def _assemble_result(total, blurry, unreadable, selected, dup_map):
    dup_count = sum(len(v) for v in dup_map.values())

    def cand_dict(c, with_dupes=False):
        d = {"filename": c.path.name, "score": round(c.score, 2), "badge": c.selection_reason,
             "soft": bool(c.soft),
             "breakdown": {k: round(v, 3) for k, v in c.score_breakdown.items()}}
        if with_dupes:
            d["duplicates"] = [cand_dict(a) for a in dup_map.get(c.path.name, [])]
        return d

    return {
        "total": total,
        "blurry_removed": len(blurry),
        "duplicates_removed": dup_count,
        "unreadable_skipped": unreadable,
        "keepers": [cand_dict(c, with_dupes=True) for c in selected],
        "rejected": [c.path.name for c in sorted(blurry, key=lambda c: -c.sharpness)],
    }


def rank_metrics(metrics, blur_threshold=40.0, duplicate_threshold=2, top_n=35, preset="Balanced"):
    """Turn pre-computed metrics into keepers. Cheap + fast (no image work), this
    is what runs when the user tweaks the keeper/blur/duplicate/preset controls."""
    weights = SCORING_PRESETS.get(preset, SCORING_PRESETS["Balanced"])
    total = len(metrics)
    unreadable = sum(1 for m in metrics if m.get("unreadable"))
    candidates, blurry = [], []
    for m in metrics:
        if m.get("unreadable"):
            continue
        c = _dict_to_candidate(m)
        # Reject if the whole frame is blurry (original gate) OR the SUBJECT
        # itself is below the sharpness floor: a soft subject is a delete even
        # when the background is crisp.
        # Subject-based rejection ONLY when the subject was actually located.
        # If we merely guessed (center fallback, which is also what happens if
        # the detector fails under memory pressure), fall back to the plain
        # frame blur gate. Never let a detector failure delete a whole shoot.
        subject_bad = (
            c.has_face
            and SUBJECT_REJECT > 0
            and _effective_subject_sharpness(c) < blur_threshold * SUBJECT_REJECT
            # ...unless the eyes are sharp, which means we measured motion in the
            # body rather than a missed focus.
            and not (EYE_RESCUE > 0 and c.eye_sharpness > blur_threshold * EYE_RESCUE)
        )
        if c.sharpness < blur_threshold or subject_bad:
            blurry.append(c)
        else:
            candidates.append(c)
    scored = add_scores(candidates, weights, blur_threshold)
    unique, dup_map = remove_duplicates(scored, duplicate_threshold)
    unique.sort(key=lambda c: -c.score)
    selected = unique[:top_n]
    return _assemble_result(total, blurry, unreadable, selected, dup_map)


def cull(image_paths, blur_threshold=40.0, duplicate_threshold=2, top_n=35, preset="Balanced"):
    """One-shot cull (compute + rank). Kept for the legacy /cull-upload path."""
    metrics = compute_metrics_batch(image_paths)
    return rank_metrics(metrics, blur_threshold, duplicate_threshold, top_n, preset)


def create_white_canvas(src: Path, out: Path, canvas_w: int, canvas_h: int, padding: int):
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        sw, sh = img.size
        aw, ah = max(1, canvas_w - 2 * padding), max(1, canvas_h - 2 * padding)
        base_fit = min(aw / sw, ah / sh)
        scale = 1.0 / base_fit if base_fit < 1 else 1.0
        long_edge = max(canvas_w, canvas_h) * scale
        if long_edge > CANVAS_MAX_LONG_EDGE:
            scale *= CANVAS_MAX_LONG_EDGE / long_edge
        scale = max(scale, 1.0)
        ow, oh, op = round(canvas_w * scale), round(canvas_h * scale), round(padding * scale)
        img.thumbnail((max(1, ow - 2 * op), max(1, oh - 2 * op)), RESAMPLING.LANCZOS)
        canvas = Image.new("RGB", (ow, oh), "white")
        canvas.paste(img, ((ow - img.width) // 2, (oh - img.height) // 2))
        canvas.save(out, quality=98, subsampling=0, optimize=True)
