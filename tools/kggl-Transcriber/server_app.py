"""kggl-Transcriber FastAPI server.

The old server blocked a single HTTP request for the entire transcription,
which Cloudflare closes long before a lecture finishes. This server runs one
GPU job in a worker thread, exposes polling + SSE, and serves result files on
demand.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parents[1]
sys.path.insert(0, str(CURRENT_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import dual_gpu_engine as engine  # noqa: E402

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


WORKSPACE = _default_workspace()
WORKFOLDER = _default_workfolder()
TOOL_WORKFOLDER = WORKFOLDER / "kggl-transcriber"
DATA_DIR = WORKSPACE / "transcriber"
UPLOAD_DIR = DATA_DIR / "uploads"
CHUNK_DIR = DATA_DIR / "chunks"
OUTPUT_DIR = TOOL_WORKFOLDER
WORK_DIR = DATA_DIR / "work"
for directory in (UPLOAD_DIR, CHUNK_DIR, OUTPUT_DIR, WORK_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="kggl-Transcriber", version="2.0.0")

ASSETS_DIR = CURRENT_DIR / "assets"
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
SHARED_STATIC = CURRENT_DIR.parents[1] / "static"
if SHARED_STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=str(SHARED_STATIC)), name="static")

# ---------------------------------------------------------------------------
# Job registry
# ---------------------------------------------------------------------------
JOBS: Dict[str, Dict[str, Any]] = {}
UPLOADS: Dict[str, Dict[str, Any]] = {}
JOB_LOCK = threading.RLock()
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcriber")
CURRENT_JOB: Optional[str] = None
ENGINE: Optional[engine.DualGPUTranscriber] = None
ENGINE_LOCK = threading.Lock()
JOB_TTL_SEC = 6 * 3600
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
SAFE_FILE_RE = re.compile(r"[^A-Za-z0-9._ -]")


class JobCancelled(Exception):
    pass


class AssembleRequest(BaseModel):
    uploadId: str
    fileName: str


class JobRequest(BaseModel):
    uploadToken: Optional[str] = None
    url: Optional[str] = None
    mode: str = "split"
    language: str = "id"
    topic: str = "umum"
    customTopic: Optional[str] = None
    initialPrompt: Optional[str] = None


def _now() -> float:
    return time.time()


def _safe_name(name: str) -> str:
    base = Path(str(name or "upload")).name
    cleaned = SAFE_FILE_RE.sub("_", base).strip(" ._")
    return cleaned or "upload"


def _public_job(job: Dict[str, Any], include_logs: int = 120) -> Dict[str, Any]:
    with JOB_LOCK:
        logs = job.get("logs", [])[-include_logs:] if include_logs else []
        result = job.get("result")
        if result:
            result = {key: value for key, value in result.items() if key != "files"}
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "phase": job["phase"],
            "percent": job["percent"],
            "message": job.get("message", ""),
            "error": job.get("error"),
            "created_at": job["created_at"],
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "logs": list(logs),
            "seq": job.get("seq", 0),
            "result": result,
            "source_name": job.get("source_name"),
            "mode": job.get("mode"),
            "language": job.get("language"),
            "topic": job.get("topic"),
        }


def _update(job: Dict[str, Any], **fields: Any) -> None:
    with JOB_LOCK:
        job.update(fields)
        job["seq"] = job.get("seq", 0) + 1


def _log(job: Dict[str, Any], line: str) -> None:
    if not line:
        return
    clean = str(line).rstrip()
    with JOB_LOCK:
        job.setdefault("logs", []).append(clean)
        if len(job["logs"]) > 2000:
            del job["logs"][:500]
        if job.get("status") == "running" and clean:
            job["message"] = clean[:140]
            phase = job.get("phase")
            cur = float(job.get("percent") or 0)
            if phase == "loading" and cur < 21:
                job["percent"] = min(21, int(cur) + 1)
            elif phase == "transcribing" and cur < 90:
                job["percent"] = min(90, int(cur) + 1)
        job["seq"] = job.get("seq", 0) + 1


def _progress(job: Dict[str, Any], percent: float, phase: Optional[str] = None, message: Optional[str] = None) -> None:
    with JOB_LOCK:
        job["percent"] = max(0, min(100, int(percent)))
        if phase:
            job["phase"] = str(phase)
        if message:
            job["message"] = str(message)
        job["seq"] = job.get("seq", 0) + 1


def _cancel_check(job: Dict[str, Any]) -> None:
    if job.get("cancel_event") and job["cancel_event"].is_set():
        raise JobCancelled("Job cancelled.")


def _cleanup_old_jobs() -> None:
    cutoff = _now() - JOB_TTL_SEC
    with JOB_LOCK:
        for job_id, job in list(JOBS.items()):
            if job["status"] in ("completed", "failed", "cancelled") and job.get("finished_at", 0) < cutoff:
                JOBS.pop(job_id, None)


def _get_transcriber() -> engine.DualGPUTranscriber:
    global ENGINE
    with ENGINE_LOCK:
        if ENGINE is None:
            lite = _is_lite()
            default_model = "large-v3-turbo" if lite else "large-v3"
            model_size = os.environ.get("WHISPER_MODEL_SIZE", "").strip() or default_model
            gpu_count = engine._detect_cuda_device_count()
            gpu_indices = (0,) if (lite or gpu_count < 2) else (0, 1)
            ENGINE = engine.DualGPUTranscriber(
                model_size=model_size,
                compute_type="float16",
                device="cuda",
                gpu_indices=gpu_indices,
                use_batched=True,
            )
        return ENGINE


def _query_gpus() -> Dict[str, Any]:
    binary = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    if not binary:
        return {"source": "unavailable", "available": False, "devices": [], "error": "nvidia-smi not found"}
    try:
        result = subprocess.run(
            [binary, "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=True,
        )
        devices = []
        for line in result.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 6:
                devices.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "vram_used_mb": float(parts[2]),
                        "vram_total_mb": float(parts[3]),
                        "gpu_util_pct": int(float(parts[4])),
                        "temp_c": int(float(parts[5])),
                    }
                )
        return {"source": "nvidia-smi", "available": True, "devices": devices, "error": None}
    except Exception as exc:
        return {"source": "error", "available": False, "devices": [], "error": str(exc)}


# ---------------------------------------------------------------------------
# Source acquisition
# ---------------------------------------------------------------------------
def _download_url(job: Dict[str, Any], url: str) -> Path:
    _progress(job, 3, "download", "Fetching source URL...")
    _log(job, f"Source URL: {url}")
    _cancel_check(job)
    if not re.match(r"^https?://", url, re.IGNORECASE):
        raise RuntimeError("Only http(s) URLs are accepted.")
    dest_dir = WORK_DIR / job["job_id"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    if "drive.google.com" in url:
        try:
            import gdown

            target = dest_dir / "source"
            _log(job, "Google Drive URL: using gdown.")
            result = gdown.download(url, str(target), quiet=True, fuzzy=True)
            if result:
                path = Path(result)
                if path.exists():
                    return path
        except Exception as exc:
            _log(job, f"gdown failed: {exc}; falling back to yt-dlp.")

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed; run the build plan first.") from exc

    last_percent = [0]

    def hook(data: Dict[str, Any]) -> None:
        _cancel_check(job)
        if data.get("status") != "downloading":
            return
        downloaded = data.get("downloaded_bytes") or 0
        total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
        if total:
            percent = 3 + min(9, (downloaded / total) * 9)
            if int(percent) > last_percent[0]:
                last_percent[0] = int(percent)
                _progress(job, percent, "download", f"Downloading source ({int(downloaded / total * 100)}%)")

    options = {
        "format": "bestaudio/best",
        "outtmpl": str(dest_dir / "source.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "progress_hooks": [hook],
        "retries": 2,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.exists():
        candidates = [p for p in dest_dir.glob("source.*") if p.is_file()]
        if not candidates:
            raise RuntimeError("Source download produced no file.")
        path = candidates[0]
    _log(job, f"Source acquired: {path.name} ({path.stat().st_size / (1024 * 1024):.1f} MB)")
    return path


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------
def _run_job(job_id: str) -> None:
    global CURRENT_JOB
    with JOB_LOCK:
        job = JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = _now()
        CURRENT_JOB = job_id
    job.setdefault("cancel_event", threading.Event())
    try:
        _cancel_check(job)
        source_path = job.get("source_path")
        if not source_path and job.get("url"):
            source_path = _download_url(job, job["url"])
        source_path = Path(source_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Source file not found: {source_path}")
        job["source_name"] = source_path.name
        _log(job, f"Job {job_id} source: {source_path}")
        _progress(job, 12, "loading", "Acquiring GPU lease (evicting idle engine)...")
        with hub_gpu_lease_sync(f"transcriber:{job_id}", tool_id="kggl-transcriber"):
            transcriber = _get_transcriber()
            gpu_label = f"GPU {transcriber.gpu_indices[0]}" if len(transcriber.gpu_indices) == 1 else "both T4s"
            _progress(job, 14, "loading", f"Loading Whisper {transcriber.model_size} on {gpu_label}...")
            transcriber.load_models(lambda message: _log(job, message))
            _cancel_check(job)
            _progress(job, 22, "transcribing", "Starting single-GPU FP16 transcription..." if len(transcriber.gpu_indices) == 1 else "Starting dual-GPU transcription...")

            def on_progress(fraction: float) -> None:
                _cancel_check(job)
                _progress(job, 22 + float(fraction) * 66.0, "transcribing", "Transcribing...")

            def on_log(message: str) -> None:
                _log(job, message)

            work_dir = WORK_DIR / job_id / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            mode = job.get("mode") or "split"
            if mode == "single":
                result = transcriber.transcribe_single(
                    video_or_audio_path=str(source_path),
                    work_dir=str(work_dir),
                    language=job.get("language") or "id",
                    topic=job.get("topic") or "umum",
                    initial_prompt=job.get("initial_prompt"),
                    progress_callback=on_log,
                    on_progress=on_progress,
                )
            else:
                result = transcriber.transcribe_single_split(
                    video_or_audio_path=str(source_path),
                    work_dir=str(work_dir),
                    language=job.get("language") or "id",
                    topic=job.get("topic") or "umum",
                    initial_prompt=job.get("initial_prompt"),
                    progress_callback=on_log,
                    on_progress=on_progress,
                )
        _cancel_check(job)
        _progress(job, 92, "exporting", "Writing transcript, subtitles and briefing...")

        out_dir = OUTPUT_DIR / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = source_path.stem or "transcript"
        paths = engine.export_all_formats(result, str(out_dir / base_name))
        tasks = engine.scan_academic_tasks(result["segments"])
        _progress(job, 98, "finalizing", "Packaging result metadata...")

        result_payload = {
            "base_name": base_name,
            "duration_sec": result["duration"],
            "duration_fmt": engine.format_timestamp(result["duration"]),
            "elapsed_sec": result["elapsed_seconds"],
            "speedup_factor": result["speedup_factor"],
            "segments_count": len(result["segments"]),
            "tasks": tasks,
            "files": {
                "txt": str(paths["txt"]),
                "srt": str(paths["srt"]),
                "briefing": str(paths["briefing"]),
            },
            "urls": {
                "txt": f"/api/jobs/{job_id}/result/txt",
                "srt": f"/api/jobs/{job_id}/result/srt",
                "briefing": f"/api/jobs/{job_id}/result/briefing",
                "json": f"/api/jobs/{job_id}/result/json",
                "download_txt": f"/api/jobs/{job_id}/download/txt",
                "download_srt": f"/api/jobs/{job_id}/download/srt",
                "download_briefing": f"/api/jobs/{job_id}/download/briefing",
            },
        }
        _update(job, status="completed", phase="done", percent=100, result=result_payload, finished_at=_now())
        _log(job, f"Finished in {result['elapsed_seconds']:.2f}s ({result['speedup_factor']:.1f}x realtime).")
    except JobCancelled:
        _update(job, status="cancelled", phase="cancelled", percent=0, error="Job cancelled.", finished_at=_now())
        _log(job, "Job cancelled.")
    except Exception as exc:
        _update(job, status="failed", phase="error", error=str(exc), finished_at=_now())
        _log(job, f"ERROR: {exc}")
    finally:
        with JOB_LOCK:
            if CURRENT_JOB == job_id:
                CURRENT_JOB = None
        _cleanup_old_jobs()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    ui = CURRENT_DIR / "web_ui.html"
    if not ui.exists():
        raise HTTPException(status_code=500, detail="web_ui.html is missing")
    return HTMLResponse(ui.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@app.get("/api/status")
async def status():
    with JOB_LOCK:
        active = CURRENT_JOB
        latest = next(reversed(list(JOBS.keys())), None)
        job = JOBS.get(active) if active else None
        queue = [job_id for job_id, item in JOBS.items() if item["status"] == "queued"]
    gpu_info = await asyncio.to_thread(_query_gpus)
    lite = _is_lite()
    model_size = os.environ.get("WHISPER_MODEL_SIZE", "").strip() or ("large-v3-turbo" if lite else "large-v3")
    return {
        "status": "online",
        "version": "2.0.0-lite" if lite else "2.0.0",
        "lite": lite,
        "model_size": model_size,
        "gpu_count": len(gpu_info.get("devices") or []),
        "engine_loaded": ENGINE is not None,
        "active_job": active,
        "latest_job": latest,
        "active_phase": job["phase"] if job else None,
        "active_percent": job["percent"] if job else None,
        "queue": queue,
        "gpu": gpu_info,
        "timestamp": time.time(),
    }


def _write_chunk_sync(dest: Path, file_obj: Any) -> None:
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "wb") as handle:
        shutil.copyfileobj(file_obj, handle)
    os.replace(tmp, dest)


def _assemble_chunks_sync(chunks: List[Path], target: Path, session: Path) -> int:
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "wb") as output:
        for chunk_path in chunks:
            with open(chunk_path, "rb") as source:
                shutil.copyfileobj(source, output)
    os.replace(tmp, target)
    shutil.rmtree(session, ignore_errors=True)
    return target.stat().st_size


@app.post("/api/upload-chunk")
async def upload_chunk(
    chunk: UploadFile = File(...),
    chunkIndex: int = Form(...),
    totalChunks: int = Form(...),
    fileName: str = Form(...),
    uploadId: str = Form(...),
):
    if not SAFE_ID_RE.match(uploadId):
        raise HTTPException(status_code=400, detail="Invalid upload id.")
    if totalChunks < 1 or totalChunks > 100000 or chunkIndex < 0 or chunkIndex >= totalChunks:
        raise HTTPException(status_code=400, detail="Invalid chunk index.")
    session = CHUNK_DIR / uploadId
    session.mkdir(parents=True, exist_ok=True)
    chunk_path = session / f"chunk_{chunkIndex:06d}"
    await asyncio.to_thread(_write_chunk_sync, chunk_path, chunk.file)
    return {"status": "ok", "chunk": chunkIndex, "total": totalChunks, "fileName": _safe_name(fileName)}


@app.post("/api/assemble-upload")
async def assemble_upload(request: AssembleRequest):
    if not SAFE_ID_RE.match(request.uploadId):
        raise HTTPException(status_code=400, detail="Invalid upload id.")
    session = CHUNK_DIR / request.uploadId
    if not session.is_dir():
        raise HTTPException(status_code=400, detail="Unknown upload session.")
    chunks = sorted(session.glob("chunk_*"))
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks received.")
    name = _safe_name(request.fileName)
    token = uuid.uuid4().hex
    target = UPLOAD_DIR / f"{token}_{name}"
    size_bytes = await asyncio.to_thread(_assemble_chunks_sync, chunks, target, session)
    UPLOADS[token] = {"path": str(target), "name": name, "size": size_bytes, "created_at": _now()}
    return {
        "status": "assembled",
        "uploadToken": token,
        "fileName": name,
        "filePath": str(target),
        "size_bytes": size_bytes,
    }


@app.post("/api/jobs")
async def create_job(request: JobRequest):
    _cleanup_old_jobs()
    mode = "single" if request.mode == "single" else "split"
    language = request.language if request.language in ("id", "en", "auto") else "id"
    topic = (request.customTopic or request.topic or "umum").strip()[:120] or "umum"
    source_path = None
    source_name = None
    if request.uploadToken:
        upload = UPLOADS.get(request.uploadToken)
        if not upload:
            raise HTTPException(status_code=404, detail="Upload token not found or expired.")
        source_path = upload["path"]
        source_name = upload["name"]
    elif request.url:
        if not re.match(r"^https?://", request.url.strip(), re.IGNORECASE):
            raise HTTPException(status_code=400, detail="Only http(s) source URLs are accepted.")
    else:
        raise HTTPException(status_code=400, detail="Provide uploadToken or url.")

    with JOB_LOCK:
        if CURRENT_JOB:
            active = JOBS.get(CURRENT_JOB)
            raise HTTPException(
                status_code=429,
                detail=f"One transcription already owns the GPUs ({active.get('phase') if active else 'running'}).",
            )
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id,
            "status": "queued",
            "phase": "queued",
            "percent": 0,
            "message": "Queued.",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "logs": [],
            "seq": 0,
            "result": None,
            "error": None,
            "source_path": source_path,
            "source_name": source_name,
            "url": request.url.strip() if request.url else None,
            "mode": mode,
            "language": language,
            "topic": topic,
            "initial_prompt": (request.initialPrompt or "").strip() or None,
            "cancel_event": threading.Event(),
        }
        JOBS[job_id] = job
        _log(job, f"Queued {mode} transcription ({language}/{topic}).")
    EXECUTOR.submit(_run_job, job_id)
    return JSONResponse({"job_id": job_id, "status": "queued"}, status_code=202)


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _public_job(job)


@app.get("/api/jobs/{job_id}/events")
async def job_events(job_id: str, after: int = 0):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")

    async def generator():
        last_index = max(0, int(after))
        heartbeat = time.monotonic()
        while True:
            job = JOBS.get(job_id)
            if not job:
                yield f"data: {json.dumps({'job_id': job_id, 'status': 'failed', 'error': 'Job disappeared'})}\n\n"
                break
            with JOB_LOCK:
                logs = list(job.get("logs", []))
                status = job["status"]
                phase = job["phase"]
                percent = job["percent"]
                message = job.get("message", "")
                error = job.get("error")
            if last_index < len(logs):
                new_lines = logs[last_index:]
                last_index = len(logs)
                for line in new_lines:
                    yield f"data: {json.dumps({'job_id': job_id, 'log': line, 'phase': phase, 'percent': percent, 'message': line[:140]})}\n\n"
            yield f"data: {json.dumps({'job_id': job_id, 'status': status, 'phase': phase, 'percent': percent, 'message': message, 'error': error, 'done': status in ('completed', 'failed', 'cancelled')})}\n\n"
            if status in ("completed", "failed", "cancelled"):
                break
            if time.monotonic() - heartbeat > 5:
                heartbeat = time.monotonic()
                yield ": ping\n\n"
            await asyncio.sleep(0.8)
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    event = job.get("cancel_event")
    if event:
        event.set()
    if job["status"] in ("queued", "running"):
        _update(job, phase="cancelling", message="Cancellation requested.")
    return {"ok": True, "job_id": job_id}


def _result_file(job_id: str, fmt: str) -> Path:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "completed" or not job.get("result"):
        raise HTTPException(status_code=409, detail="Job has not completed.")
    files = job["result"].get("files") or {}
    path = files.get(fmt)
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=404, detail=f"Result '{fmt}' is not available.")
    return Path(path)


@app.get("/api/jobs/{job_id}/result/{fmt}")
async def get_result(job_id: str, fmt: str):
    if fmt == "json":
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return _public_job(job)
    path = _result_file(job_id, fmt)
    if fmt == "srt":
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="application/x-subrip")
    if fmt == "briefing":
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/plain")


@app.get("/api/jobs/{job_id}/download/{fmt}")
async def download_result(job_id: str, fmt: str):
    path = _result_file(job_id, fmt)
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@app.get("/api/jobs")
async def list_jobs():
    with JOB_LOCK:
        return {"jobs": [_public_job(job, include_logs=0) for job in JOBS.values()]}


@app.on_event("shutdown")
async def shutdown_event():
    with JOB_LOCK:
        for job in JOBS.values():
            event = job.get("cancel_event")
            if event:
                event.set()
    EXECUTOR.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="kggl-Transcriber server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8101)))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=75)
