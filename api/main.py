"""ClutchCull API, FastAPI backend for the Next.js front-end.

Exposes the culling engine + canvas export over HTTP. Browsers upload photos
directly to Cloudflare R2 via presigned URLs; this service pulls them, runs
the engine, and returns results. Deployed as a Hugging Face Docker Space.
"""
from __future__ import annotations

import os
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import engine
import gate
import jersey

app = FastAPI(title="ClutchCull API", version="2.0.0")

# Frontend origins allowed to call the API. Override with CLUTCHCULL_ORIGINS
# (comma-separated) in the Space secrets once the Vercel domain is known.
_origins = os.getenv("CLUTCHCULL_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Cloudflare R2 ---------------------------------------------------------
def _r2():
    account = os.getenv("R2_ACCOUNT_ID", "").strip()
    if not account:
        return None
    try:
        return boto3.client(
            "s3",
            endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
            aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY"),
            region_name="auto",
            config=Config(signature_version="s3v4"),
        )
    except Exception:
        return None


def _bucket() -> str:
    return os.getenv("R2_BUCKET_NAME", "").strip()


# --- request models --------------------------------------------------------
class PresignRequest(BaseModel):
    files: list[str]
    prefix: str | None = None


class CullRequest(BaseModel):
    prefix: str
    files: list[str]
    blur_threshold: float = 40.0
    duplicate_threshold: int = 2
    top_n: int = 35
    preset: str = "Balanced"


class CanvasRequest(BaseModel):
    prefix: str
    files: list[str]
    ratio: str = "3:4"
    padding: int = 20


class RankRequest(BaseModel):
    metrics: list[dict]
    blur_threshold: float = 40.0
    duplicate_threshold: int = 2
    top_n: int = 35
    preset: str = "Balanced"


# --- endpoints -------------------------------------------------------------
# A number read lets the culling models go while it runs, and drops its own
# models when it is done, unless this is set. Worth setting only on a box with
# memory to spare, where it saves the reloads.
KEEP_READER_LOADED = os.getenv("CLUTCHCULL_JERSEY_KEEP_LOADED", "0") == "1"

# Culling and number reading never run at the same moment: see gate.py.
_gate = gate.Gate()


_MB = 1024 * 1024
_last_memory: dict = {}     # memory by step through the last cull and the last read


def _now_mb() -> float | None:
    """What this process holds right now, in MB. Linux only."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / _MB
    except Exception:
        return None


def _heap_mb() -> dict | None:
    """How the C allocator's memory splits into "in use" and "freed but kept".
    That split says whether memory is held by something still loaded or only by
    the allocator not handing it back. glibc 2.33 or newer; None elsewhere."""
    try:
        import ctypes

        class Info(ctypes.Structure):
            _fields_ = [(n, ctypes.c_size_t) for n in (
                "arena", "ordblks", "smblks", "hblks", "hblkhd",
                "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

        fn = ctypes.CDLL("libc.so.6").mallinfo2
        fn.restype = Info
        m = fn()
        return {"in_use_mb": round((m.uordblks + m.hblkhd) / _MB),
                "freed_but_kept_mb": round(m.fordblks / _MB)}
    except Exception:
        return None


def _memory_mb() -> dict:
    """This process's memory, so a deploy can be checked against the box's
    512MB from outside. "peak" is the most it has ever held since it started;
    Linux reports that in KB, macOS in bytes. Everything is in the same unit,
    MB of 1024 x 1024 bytes."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (_MB if sys.platform == "darwin" else 1024)
    now = _now_mb()
    return {"peak_mb": round(peak), "now_mb": round(now) if now is not None else None,
            "heap": _heap_mb(), "last": _last_memory}


class _Watch:
    """Memory step by step through one heavy request, kept for /health.

    The lifetime peak cannot say which step caused it, and this server's memory
    cannot be reproduced on a development machine, so each request records what
    it held at each step and the most it held in between."""

    def __init__(self, kind: str):
        self.kind, self.steps = kind, []
        self._top = 0.0
        self._stop = threading.Event()
        if _now_mb() is not None:       # nothing to watch off Linux
            threading.Thread(target=self._sample, daemon=True).start()
        self.mark("start")

    def _sample(self):
        while not self._stop.wait(0.02):
            self._top = max(self._top, _now_mb() or 0.0)

    def mark(self, step: str) -> None:
        now = _now_mb()
        top, self._top = max(self._top, now or 0.0), 0.0
        heap = _heap_mb() or {}
        self.steps.append({"step": step,
                           "now_mb": round(now) if now is not None else None,
                           "most_since_last_step_mb": round(top) if now is not None else None,
                           **heap})

    def done(self) -> None:
        self.mark("end")
        self._stop.set()
        _last_memory[self.kind] = self.steps


def _watched_cull(work):
    """Run one piece of culling behind the gate, recording its memory."""
    with _gate.cull():
        watch = _Watch("cull")
        try:
            return work()
        finally:
            watch.done()


def _give_back_memory() -> None:
    """Ask the C allocator to hand freed memory back to the system.

    Python frees what it used for a request, but glibc keeps the pages for next
    time, so the process rests far above what it is using (measured: 367MB
    resting after a cull that needed 396MB at its peak). On a 512MB box that
    idle slack is exactly the room the number reader needs. glibc only; a no-op
    anywhere else."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _number_reading_installed() -> bool:
    """Whether the Player albums reader could load, without loading it: the
    models are only read into memory when someone uses the tool."""
    import importlib.util

    return (jersey.DET_PATH.exists() and jersey.REC_PATH.exists()
            and importlib.util.find_spec("onnxruntime") is not None)


@app.get("/health")
def health():
    """Also reports the culling config so you can confirm person detection
    actually loaded on the deployed box (it's the memory-hungry part)."""
    return {
        "ok": True,
        "memory": _memory_mb(),
        "number_reading": _number_reading_installed(),
        "r2": _r2() is not None and bool(_bucket()),
        "presets": list(engine.SCORING_PRESETS),
        # Not while numbers are being read: the reader has just let the person
        # detector go to make room, and asking here would load it straight back.
        "person_detection": engine.person_detection_enabled()
        and (_gate.reading or engine._get_person_net() is not None),
        "metrics_width": engine.METRICS_MAX_WIDTH,
        "yolox_size": engine.YOLOX_SIZE,
        "workers": engine._cpu_workers(100),
    }


@app.post("/presign")
def presign(req: PresignRequest):
    client, bucket = _r2(), _bucket()
    if client is None or not bucket:
        raise HTTPException(503, "R2 storage not configured")
    prefix = req.prefix or f"uploads/{uuid.uuid4().hex[:12]}/"
    urls = {}
    for name in req.files:
        safe = Path(name).name
        try:
            urls[name] = client.generate_presigned_url(
                "put_object", Params={"Bucket": bucket, "Key": f"{prefix}{safe}"}, ExpiresIn=3600
            )
        except Exception:
            continue
    return {"prefix": prefix, "urls": urls}


def _download(prefix: str, names: list[str], dest: Path) -> list[Path]:
    client, bucket = _r2(), _bucket()
    if client is None or not bucket:
        raise HTTPException(503, "R2 storage not configured")
    dest.mkdir(parents=True, exist_ok=True)

    def one(name: str) -> Path | None:
        safe = Path(name).name
        local = dest / safe
        try:
            client.download_file(bucket, f"{prefix}{safe}", str(local))
            return local
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        return [p for p in pool.map(one, names) if p is not None]


@app.post("/cull")
def cull(req: CullRequest):
    with tempfile.TemporaryDirectory() as tmp:
        paths = _download(req.prefix, req.files, Path(tmp))
        if not paths:
            raise HTTPException(400, "No photos could be retrieved")
        return _watched_cull(lambda: engine.cull(
            paths,
            blur_threshold=req.blur_threshold,
            duplicate_threshold=req.duplicate_threshold,
            top_n=req.top_n,
            preset=req.preset,
        ))


@app.post("/cull-upload")
async def cull_upload(
    files: list[UploadFile] = File(...),
    blur_threshold: float = Form(40.0),
    duplicate_threshold: int = Form(2),
    top_n: int = Form(35),
    preset: str = Form("Balanced"),
):
    """Direct multipart cull, browser posts resized previews, no R2 needed.

    Used for dev and as a simple fallback; production uses presign + /cull for
    direct-to-R2 uploads.
    """
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            dest = Path(tmp) / Path(f.filename or "photo.jpg").name
            dest.write_bytes(await f.read())
            paths.append(dest)
        if not paths:
            raise HTTPException(400, "No files uploaded")
        return _watched_cull(lambda: engine.cull(paths, blur_threshold, duplicate_threshold, top_n, preset))


# Sync def on purpose: FastAPI runs it in a worker thread, so concurrent chunk
# uploads from the browser overlap instead of blocking the event loop.
@app.post("/score-upload")
def score_upload(files: list[UploadFile] = File(...)):
    """Compute + return raw per-image metrics (parallel). The browser caches
    these and calls /rank to (re)build keepers instantly when sliders change, no re-upload, no recompute."""
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            dest = Path(tmp) / Path(f.filename or "photo.jpg").name
            dest.write_bytes(f.file.read())
            paths.append(dest)
        if not paths:
            raise HTTPException(400, "No files uploaded")
        return {"metrics": _watched_cull(lambda: engine.compute_metrics_batch(paths))}


# Sync def for the same reason as /score-upload. Only one read runs at a time,
# and never while a cull is running (gate.py), so their memory never stacks.
@app.post("/numbers-upload")
def numbers_upload(files: list[UploadFile] = File(...), roster: str = Form("")):
    """Which roster numbers are visible in each photo.

    The browser sends small copies, exactly as it does for culling, and keeps
    the originals. Only numbers on the roster can come back: a reading the
    roster cannot explain is dropped, so the failure is "left unsorted", not
    "filed under the wrong player".

    Per photo: "numbers" is every roster number read, and "unsure" is the part
    of that list read only once and without high confidence. The screen files a
    photo under all of them and marks the unsure ones to be checked.
    """
    wanted = jersey.parse_roster(roster)
    if not wanted:
        raise HTTPException(400, "Give at least one player number")
    if not _number_reading_installed():      # checked without loading the reader
        raise HTTPException(503, "Number reading is not available on this server")
    # Wait for any cull to finish, and hold new ones back until this is done.
    try:
        with _gate.read():
            return _read_numbers(files, wanted)
    except gate.Busy:
        # 429 on purpose: the screen treats it as "try again", not as a failure.
        raise HTTPException(429, "The server is busy culling. Trying again.")


def _read_numbers(files: list[UploadFile], wanted: list[str]) -> dict:
    """In an order that keeps the least in memory at once: find the people in
    every photo, let the culling models go, and only then load the reader."""
    lean = not KEEP_READER_LOADED
    _give_back_memory()
    watch = _Watch("read")
    try:
        names, torsos = [], []
        with tempfile.TemporaryDirectory() as tmp:
            for i, f in enumerate(files):
                # Index-prefixed on disk: two photos can share a filename when they
                # come from different folders, and one must not overwrite the other.
                name = Path(f.filename or "photo.jpg").name
                dest = Path(tmp) / f"{i:04d}_{name}"
                dest.write_bytes(f.file.read())
                names.append(name)
                torsos.append(jersey.find_torsos(dest))
        if not names:
            raise HTTPException(400, "No files uploaded")
        watch.mark("people found")
        if lean:
            engine.release_models()
            _give_back_memory()
        watch.mark("culling models let go")
        out = []
        for name, cut in zip(names, torsos):
            reads = jersey.read_torsos(cut, wanted)
            out.append({"filename": name,
                        "numbers": [r["number"] for r in reads],
                        "unsure": [r["number"] for r in reads if not r["sure"]]})
        watch.mark("numbers read")
        return {"roster": wanted, "results": out}
    finally:
        if lean:
            jersey.release()
        _give_back_memory()
        watch.done()


@app.post("/rank")
def rank(req: RankRequest):
    """Rank pre-computed metrics into keepers. Tiny payload, near-instant."""
    return engine.rank_metrics(
        req.metrics,
        blur_threshold=req.blur_threshold,
        duplicate_threshold=req.duplicate_threshold,
        top_n=req.top_n,
        preset=req.preset,
    )


@app.post("/canvas")
def canvas(req: CanvasRequest):
    if req.ratio not in engine.CANVAS_RATIOS:
        raise HTTPException(400, f"Unknown ratio {req.ratio}")
    w, h = engine.CANVAS_RATIOS[req.ratio]
    client, bucket = _r2(), _bucket()
    out_prefix = f"{req.prefix}canvas/"
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        paths = _download(req.prefix, req.files, tmp_path)
        for src in paths:
            out = tmp_path / f"canvas_{src.name}"
            try:
                engine.create_white_canvas(src, out, w, h, req.padding)
                key = f"{out_prefix}{src.name}"
                client.upload_file(str(out), bucket, key)
                url = client.generate_presigned_url(
                    "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=3600
                )
                results.append({"filename": src.name, "url": url})
            except Exception:
                continue
    return {"prefix": out_prefix, "canvases": results}
