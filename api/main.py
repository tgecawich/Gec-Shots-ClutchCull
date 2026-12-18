"""ClutchCull API, FastAPI backend for the Next.js front-end.

Exposes the culling engine + canvas export over HTTP. Browsers upload photos
directly to Cloudflare R2 via presigned URLs; this service pulls them, runs
the engine, and returns results. Deployed as a Hugging Face Docker Space.
"""
from __future__ import annotations

import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.config import Config
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import engine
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
def _memory_mb() -> dict:
    """This process's memory, so a deploy can be checked against the box's
    512MB from outside. "peak" is the most it has ever held since it started;
    Linux reports that in KB, macOS in bytes."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1024)
    now = None
    try:
        with open("/proc/self/statm") as f:
            now = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        pass
    return {"peak_mb": round(peak), "now_mb": round(now) if now is not None else None}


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
        "person_detection": engine.person_detection_enabled() and engine._get_person_net() is not None,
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
        return engine.cull(
            paths,
            blur_threshold=req.blur_threshold,
            duplicate_threshold=req.duplicate_threshold,
            top_n=req.top_n,
            preset=req.preset,
        )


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
        return engine.cull(paths, blur_threshold, duplicate_threshold, top_n, preset)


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
        return {"metrics": engine.compute_metrics_batch(paths)}


# Sync def for the same reason as /score-upload. The reading itself is
# serialised inside jersey.py, so overlapping requests queue instead of
# stacking their memory.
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
    if not jersey.available():
        raise HTTPException(503, "Number reading is not available on this server")
    with tempfile.TemporaryDirectory() as tmp:
        out = []
        for i, f in enumerate(files):
            # Index-prefixed on disk: two photos can share a filename when they
            # come from different folders, and one must not overwrite the other.
            name = Path(f.filename or "photo.jpg").name
            dest = Path(tmp) / f"{i:04d}_{name}"
            dest.write_bytes(f.file.read())
            reads = jersey.read_photo(dest, wanted)
            out.append({"filename": name,
                        "numbers": [r["number"] for r in reads],
                        "unsure": [r["number"] for r in reads if not r["sure"]]})
        if not out:
            raise HTTPException(400, "No files uploaded")
        return {"roster": wanted, "results": out}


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
