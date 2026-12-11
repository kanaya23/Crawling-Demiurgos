#!/usr/bin/env python3
"""IMGenhancePOP Studio backend.

One background restoration worker, asynchronous jobs, SSE progress, safe file
routes and batch results. The page lives in web_ui.html; the server no longer
carries a 500-line HTML string.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
import uvicorn

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR.parent))
sys.path.insert(0, str(CURRENT_DIR))
sys.path.insert(0, str(CURRENT_DIR.parent.parent))

from IMGenhancePOP.inspector import compute_forensic_metrics, generate_comparison_canvas  # noqa: E402

try:
    from demiurgos.lease_client import hub_gpu_lease_sync  # noqa: E402
except Exception:  # pragma: no cover - standalone fallback
    @contextlib.contextmanager
    def hub_gpu_lease_sync(*_args, **_kwargs):
        yield None

def _is_lite() -> bool:
    return os.environ.get("DEMIURGOS_LITE", "").strip().lower() in ("1", "true", "yes", "on")


def _default_workspace() -> Path:
    explicit = os.environ.get("DEMIURGOS_WORKSPACE") or os.environ.get("KAGGLE_WORKING")
    if explicit:
        return Path(explicit)
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working")
    if Path("/content").exists():
        return Path("/content/demiurgos_workspace")
    return CURRENT_DIR / "workspace"


def _default_workfolder() -> Path:
    explicit = os.environ.get("DEMIURGOS_WORKFOLDER")
    if explicit:
        return Path(explicit)
    if Path("/content").exists() and not Path("/kaggle/working").exists():
        return Path("/content/Workfolder")
    return Path.home() / "tmp" / "Workfolder"


WORKSPACE_DIR = _default_workspace()
WORKFOLDER = _default_workfolder()
TOOL_WORKFOLDER = WORKFOLDER / "imgenhancepop"
UPLOAD_DIR = WORKSPACE_DIR / "imgenhancepop" / "uploads"
OUTPUT_DIR = TOOL_WORKFOLDER
for directory in (UPLOAD_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="IMGenhancePOP Studio", version="2.0.0")
ASSETS_DIR = CURRENT_DIR / "assets"
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
SHARED_STATIC = CURRENT_DIR.parents[1] / "static"
if SHARED_STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(SHARED_STATIC)), name="static")

JOBS: Dict[str, Dict[str, Any]] = {}
JOB_LOCK = threading.RLock()
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imgenhance")
CURRENT_JOB: Optional[str] = None
ENGINE: Any = None
ENGINE_ERROR: Optional[str] = None
ENGINE_LOADING: bool = True
ENGINE_LOCK = threading.Lock()
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._ -]")
MAX_FILES = 20
MAX_FILE_BYTES = 80 * 1024 * 1024


def _now() -> float:
    return time.time()


def _safe_name(name: str) -> str:
    base = Path(str(name or "image.png")).name
    cleaned = SAFE_FILE_RE.sub("_", base).strip(" ._")
    return cleaned or "image.png"


def _safe_session(value: str) -> str:
    if not SAFE_ID_RE.match(value):
        raise HTTPException(status_code=400, detail="Invalid session id.")
    return value


def _update(job: Dict[str, Any], **fields: Any) -> None:
    with JOB_LOCK:
        job.update(fields)
        job["seq"] = job.get("seq", 0) + 1


def _log(job: Dict[str, Any], line: str) -> None:
    clean = str(line or "").rstrip()
    with JOB_LOCK:
        job.setdefault("logs", []).append(clean)
        if len(job["logs"]) > 1500:
            del job["logs"][:300]
        if job.get("status") == "running" and clean:
            job["progress"] = clean[:140]
            cur = int(job.get("percent") or 0)
            if cur < 95:
                job["percent"] = cur + 1
        job["seq"] = job.get("seq", 0) + 1


def _progress(job: Dict[str, Any], percent: float, message: Optional[str] = None) -> None:
    with JOB_LOCK:
        job["percent"] = max(0, min(100, int(percent)))
        if message:
            job["progress"] = str(message)
        job["seq"] = job.get("seq", 0) + 1


def _public_job(job: Dict[str, Any], logs: int = 120) -> Dict[str, Any]:
    with JOB_LOCK:
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "percent": job["percent"],
            "progress": job.get("progress", ""),
            "progress_text": job.get("progress", ""),
            "error": job.get("error"),
            "results": job.get("results", []),
            "logs": list(job.get("logs", []))[-logs:] if logs else [],
            "created_at": job["created_at"],
            "finished_at": job.get("finished_at"),
            "engine": job.get("engine"),
            "engine_error": job.get("engine_error"),
            "seq": job.get("seq", 0),
        }


def get_engine() -> Any:
    global ENGINE, ENGINE_ERROR, ENGINE_LOADING
    with ENGINE_LOCK:
        if ENGINE is not None:
            ENGINE_LOADING = False
            return ENGINE
        ENGINE_LOADING = True
        try:
            from IMGenhancePOP.hypir_engine import (
                DualGPUHYPIREngine,
                _ensure_torchao_compatibility,
                _patch_hypir_fp16_underflow,
            )

            _ensure_torchao_compatibility()
            _patch_hypir_fp16_underflow()

            weight_path = WORKSPACE_DIR / "weights" / "HYPIR_sd2.pth"
            if not weight_path.exists():
                for alt in (Path("/content/demiurgos_workspace/weights/HYPIR_sd2.pth"), Path("/kaggle/working/weights/HYPIR_sd2.pth")):
                    if alt.exists():
                        weight_path = alt
                        break
            if not weight_path.exists():
                raise FileNotFoundError(f"HYPIR weights not found at {weight_path}")

            print("[IMGenhancePOP] Initializing HYPIR Engine...")
            engine = DualGPUHYPIREngine(
                base_model_path="LanguageMachines/stable-diffusion-2-1-base",
                weight_path=str(weight_path),
            )
            engine.load()
            ENGINE = engine
            ENGINE_ERROR = None
            print(f"[IMGenhancePOP] HYPIR Engine ready on {engine.devices}.")
            return ENGINE
        except Exception as exc:
            import traceback
            ENGINE_ERROR = str(exc)
            print(f"[IMGenhancePOP] HYPIR unavailable; Lanczos fallback: {exc}")
            traceback.print_exc()
            return None
        finally:
            ENGINE_LOADING = False


def _thumbnail(source: Path, target: Path, max_side: int = 640) -> bool:
    try:
        from PIL import Image

        image = Image.open(source).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        image.save(target, "PNG", optimize=True)
        return True
    except Exception:
        return False


def process_restoration_job(
    job_id: str,
    saved_files: List[tuple],
    upscale: int,
    patch_size: int,
    stride: int,
    prompt: str,
) -> None:
    global CURRENT_JOB
    with JOB_LOCK:
        job = JOBS[job_id]
        job["status"] = "running"
        CURRENT_JOB = job_id
    job.setdefault("cancel_event", threading.Event())
    session_out = OUTPUT_DIR / job_id
    session_out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    results: List[Dict[str, Any]] = []
    try:
        total = len(saved_files)
        enhanced_items: List[tuple] = []
        _progress(job, 4, "Acquiring GPU lease (evicting idle engine)...")
        with hub_gpu_lease_sync(f"imgenhancepop:{job_id}", tool_id="imgenhancepop"):
            _progress(job, 6, "Initializing HYPIR restoration pipeline...")
            engine = get_engine()
            job["engine"] = "HYPIR" if engine is not None else "LANCZOS_FALLBACK"
            job["engine_error"] = ENGINE_ERROR
            _progress(job, 10, f"Engine ready: {job['engine']}")
            _log(job, f"Engine: {job['engine']}" + (f" ({ENGINE_ERROR})" if ENGINE_ERROR else ""))
            if engine is not None:
                max_side = int(os.environ.get("HYPIR_MAX_LONG_SIDE") or ("3072" if _is_lite() else "4096"))
                for index, (original_name, saved_path) in enumerate(saved_files):
                    if job["cancel_event"].is_set():
                        raise RuntimeError("Job cancelled.")
                    _progress(job, 12 + (index / max(1, total)) * 68, f"Restoring {index + 1}/{total}: {original_name}")
                    _log(job, f"Processing {original_name}")
                    stem = Path(original_name).stem or f"image_{index + 1}"
                    enhanced_name = f"{stem}_enhanced_{upscale}x.png"
                    enhanced_path = session_out / enhanced_name
                    result_image = engine.enhance(
                        saved_path,
                        target_longest_side=max_side,
                        upscale_factor=float(upscale),
                        patch_size=patch_size,
                        stride=stride,
                        timeout_sec=float(os.environ.get("HYPIR_TIMEOUT_SEC", "90" if _is_lite() else "60")),
                        prompt=prompt or "",
                    )
                    result_image.save(enhanced_path)
                    gc.collect()
                    enhanced_items.append((original_name, saved_path, stem, enhanced_name, enhanced_path))

        # GPU lease released immediately; CPU fallback, metrics, comparison canvas & thumbnails run on CPU.
        if not enhanced_items:
            from PIL import Image

            for index, (original_name, saved_path) in enumerate(saved_files):
                if job["cancel_event"].is_set():
                    raise RuntimeError("Job cancelled.")
                _progress(job, 12 + (index / max(1, total)) * 68, f"Upscaling (CPU fallback) {index + 1}/{total}: {original_name}")
                _log(job, f"Processing {original_name}")
                stem = Path(original_name).stem or f"image_{index + 1}"
                enhanced_name = f"{stem}_enhanced_{upscale}x.png"
                enhanced_path = session_out / enhanced_name
                source_image = Image.open(saved_path).convert("RGB")
                width, height = source_image.size
                source_image.resize((width * upscale, height * upscale), Image.Resampling.LANCZOS).save(enhanced_path)
                enhanced_items.append((original_name, saved_path, stem, enhanced_name, enhanced_path))

        for index, (original_name, saved_path, stem, enhanced_name, enhanced_path) in enumerate(enhanced_items):
            if job["cancel_event"].is_set():
                raise RuntimeError("Job cancelled.")
            _progress(job, 82 + (index / max(1, total)) * 16, f"Building inspection canvas {index + 1}/{total}: {original_name}")
            metrics = compute_forensic_metrics(saved_path, enhanced_path)
            comparison_name = f"{stem}_comparison_inspection.png"
            comparison_path = session_out / comparison_name
            generate_comparison_canvas(saved_path, enhanced_path, comparison_path, metrics)

            thumb_name = f"{stem}_thumb.png"
            preview_name = f"{stem}_original_thumb.png"
            _thumbnail(enhanced_path, session_out / thumb_name)
            _thumbnail(saved_path, session_out / preview_name)

            results.append(
                {
                    "original_filename": original_name,
                    "enhanced_filename": enhanced_name,
                    "comparison_filename": comparison_name,
                    "original_url": f"/api/files/{job_id}/uploads/{original_name}",
                    "enhanced_url": f"/api/files/{job_id}/outputs/{enhanced_name}",
                    "comparison_url": f"/api/files/{job_id}/outputs/{comparison_name}",
                    "thumb_url": f"/api/files/{job_id}/outputs/{thumb_name}",
                    "original_thumb_url": f"/api/files/{job_id}/outputs/{preview_name}",
                    "enhanced_download_url": f"/api/download/{job_id}/{enhanced_name}",
                    "metrics": metrics,
                    "engine": job["engine"],
                }
            )
            _log(job, f"Finished {original_name} in {time.time() - started:.2f}s")
        _update(job, status="completed", percent=100, progress="Complete", results=results, finished_at=_now())
        _log(job, f"Job complete: {len(results)} image(s) in {time.time() - started:.2f}s")
    except Exception as exc:
        if job.get("cancel_event") and job["cancel_event"].is_set():
            _update(job, status="cancelled", error="Job cancelled.", progress="Cancelled", finished_at=_now())
            _log(job, "Job cancelled.")
        else:
            _update(job, status="failed", error=str(exc), progress="Failed", finished_at=_now())
            _log(job, f"ERROR: {exc}")
    finally:
        with JOB_LOCK:
            if CURRENT_JOB == job_id:
                CURRENT_JOB = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    ui = CURRENT_DIR / "web_ui.html"
    if not ui.is_file():
        raise HTTPException(status_code=500, detail="web_ui.html is missing")
    return HTMLResponse(ui.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/health")
async def health():
    with JOB_LOCK:
        active = CURRENT_JOB
        latest = next(reversed(list(JOBS.keys())), None)
    engine_state = "ready" if ENGINE is not None else ("loading" if ENGINE_LOADING else "fallback")
    return {
        "status": "online",
        "version": "2.0.0",
        "engine": "HYPIR" if ENGINE is not None else "LANCZOS_FALLBACK",
        "engine_state": engine_state,
        "engine_loaded": ENGINE is not None,
        "engine_error": ENGINE_ERROR,
        "active_job": active,
        "latest_job": latest,
        "timestamp": time.time(),
    }


@app.post("/api/restore")
async def restore_images(
    files: List[UploadFile] = File(...),
    upscale: int = Form(4),
    patch_size: int = Form(512),
    stride: int = Form(256),
    prompt: str = Form(""),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"At most {MAX_FILES} images per job.")
    if upscale not in (2, 4):
        upscale = 4
    patch_size = 512 if patch_size not in (512, 768) else patch_size
    stride = 256 if stride not in (128, 256) else stride

    with JOB_LOCK:
        if CURRENT_JOB:
            raise HTTPException(status_code=429, detail="A restoration job already owns the GPUs.")
        job_id = uuid.uuid4().hex[:8]
        session_upload = UPLOAD_DIR / job_id
        session_upload.mkdir(parents=True, exist_ok=True)
        job = {
            "job_id": job_id,
            "status": "queued",
            "percent": 0,
            "progress": "Queued",
            "error": None,
            "results": [],
            "logs": [],
            "seq": 0,
            "created_at": _now(),
            "finished_at": None,
            "engine": None,
            "engine_error": None,
            "cancel_event": threading.Event(),
        }
        JOBS[job_id] = job
    saved: List[tuple] = []
    try:
        for index, upload in enumerate(files):
            name = _safe_name(upload.filename or f"image_{index + 1}.png")
            target = session_upload / name
            if target.exists():
                target = session_upload / f"{target.stem}_{index}{target.suffix}"
            size = 0
            with open(target, "wb") as handle:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_FILE_BYTES:
                        target.unlink(missing_ok=True)
                        raise HTTPException(status_code=413, detail=f"{name} exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB.")
                    handle.write(chunk)
            saved.append((target.name, target))
    except Exception:
        with JOB_LOCK:
            JOBS.pop(job_id, None)
        shutil.rmtree(session_upload, ignore_errors=True)
        raise
    _log(job, f"Queued {len(saved)} image(s) at {upscale}x.")
    EXECUTOR.submit(process_restoration_job, job_id, saved, upscale, patch_size, stride, prompt)
    return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202)


@app.get("/api/job/{job_id}")
async def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _public_job(job)


@app.get("/api/restore/{job_id}/events")
async def job_events(job_id: str, after: int = 0):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def generator():
        last_index = max(0, int(after))
        while True:
            job = JOBS.get(job_id)
            if not job:
                break
            with JOB_LOCK:
                logs = list(job.get("logs", []))
                status = job["status"]
                percent = job["percent"]
                progress = job.get("progress", "")
                error = job.get("error")
            if last_index < len(logs):
                for line in logs[last_index:]:
                    yield f"data: {json.dumps({'job_id': job_id, 'log': line, 'percent': percent})}\n\n"
                last_index = len(logs)
            yield f"data: {json.dumps({'job_id': job_id, 'status': status, 'percent': percent, 'progress': progress, 'error': error, 'done': status in ('completed', 'failed', 'cancelled')})}\n\n"
            if status in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.7)
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/restore/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.get("cancel_event"):
        job["cancel_event"].set()
    return {"ok": True, "job_id": job_id}


@app.get("/api/restore/{job_id}/results")
async def results(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {"job_id": job_id, "status": job["status"], "results": job.get("results", [])}


@app.get("/api/files/{session_id}/{folder}/{filename}")
async def get_file(session_id: str, folder: str, filename: str):
    _safe_session(session_id)
    if folder not in ("uploads", "outputs"):
        raise HTTPException(status_code=400, detail="Invalid folder.")
    base = (UPLOAD_DIR if folder == "uploads" else OUTPUT_DIR) / session_id
    target = (base / _safe_name(filename)).resolve()
    if base.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target)


@app.get("/api/download/{session_id}/{filename}")
async def download_file(session_id: str, filename: str):
    _safe_session(session_id)
    target = (OUTPUT_DIR / session_id / _safe_name(filename)).resolve()
    if (OUTPUT_DIR / session_id).resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target, filename=target.name, media_type="application/octet-stream")


@app.get("/api/download-zip/{session_id}")
async def download_zip(session_id: str):
    _safe_session(session_id)
    session_out = OUTPUT_DIR / session_id
    if not session_out.is_dir():
        raise HTTPException(status_code=404, detail="Session not found.")
    temp = session_out / f"restoration_{session_id}.zip"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in session_out.iterdir():
            if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                archive.write(path, arcname=path.name)
    return FileResponse(
        temp,
        filename=f"IMGenhancePOP_{session_id}.zip",
        media_type="application/zip",
        background=BackgroundTask(lambda: temp.unlink(missing_ok=True)),
    )


@app.on_event("startup")
def startup_event():
    threading.Thread(target=get_engine, daemon=True, name="hypir-preload").start()


@app.on_event("shutdown")
async def shutdown_event():
    with JOB_LOCK:
        for job in JOBS.values():
            if job.get("cancel_event"):
                job["cancel_event"].set()
    EXECUTOR.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="IMGenhancePOP Studio")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8102)))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()
    print(f"Starting IMGenhancePOP Studio on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=75)
