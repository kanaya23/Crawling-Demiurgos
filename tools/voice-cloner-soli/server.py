"""FastAPI backend for the Voice Studio (Separation, TTS Cloning, Voice Conversion, Video Remix)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
WORKERS_DIR = BASE_DIR / "workers"
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(WORKERS_DIR))
from common import extract_audio_from_media, mix_and_mux  # noqa: E402
from engine_setup import ensure_engine_venv, venv_python_path  # noqa: E402
from gpu_slot import GpuSlotManager  # noqa: E402

_WORKFOLDER_DATA = (
    str(Path(os.environ["DEMIURGOS_WORKFOLDER"]).expanduser() / "voice-cloner-soli")
    if os.environ.get("DEMIURGOS_WORKFOLDER")
    else None
)
DEFAULT_DATA_DIR = (
    _WORKFOLDER_DATA
    or ("/content/studio_data" if Path("/content").exists() else str(BASE_DIR / "studio_data"))
)
DATA_DIR = Path(os.environ.get("STUDIO_DATA_DIR", DEFAULT_DATA_DIR)).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
WORK_DIR = DATA_DIR / "jobs"
ASSETS_INDEX = DATA_DIR / "assets.json"

VENV_BASE = Path(
    os.environ.get(
        "STUDIO_VENV_BASE",
        "/content/studio_venvs" if Path("/content").exists() else str(DATA_DIR / "venvs"),
    )
)
SEEDVC_REPO = os.environ.get(
    "STUDIO_SEEDVC_REPO",
    "/content/studio_repos/seed-vc" if Path("/content").exists() else str(DATA_DIR / "repos" / "seed-vc"),
)

for d in (DATA_DIR, UPLOAD_DIR, WORK_DIR):
    d.mkdir(parents=True, exist_ok=True)

GPU_SLOT = GpuSlotManager(
    worker_script=WORKERS_DIR / "worker_gpu_idle.py",
    venv_base=VENV_BASE,
    enabled=os.environ.get("STUDIO_GPU_SLOT", "1") != "0",
    workload=os.environ.get("STUDIO_GPU_IDLE_WORKLOAD", "auto"),
    duty=float(os.environ.get("STUDIO_GPU_IDLE_DUTY", "0.45")),
    max_vram_mb=int(os.environ.get("STUDIO_GPU_IDLE_MAX_VRAM_MB", "96")),
    allow_cpu_sim=os.environ.get("STUDIO_GPU_SLOT_SIM", "0") == "1",
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    await GPU_SLOT.start()
    try:
        yield
    finally:
        await GPU_SLOT.stop()


app = FastAPI(title="Voice Studio API", version="1.0.0", lifespan=_lifespan)
ASSETS: dict[str, dict[str, Any]] = {}
JOBS: dict[str, dict[str, Any]] = {}
UPLOADS: dict[str, dict[str, Any]] = {}
CHUNK_SIZE = 8 * 1024 * 1024

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
MIME_MAP = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}


def _save_assets_index() -> None:
    ASSETS_INDEX.write_text(json.dumps(list(ASSETS.values()), indent=2), encoding="utf-8")


def _load_assets_index() -> None:
    if not ASSETS_INDEX.exists():
        return
    try:
        items = json.loads(ASSETS_INDEX.read_text(encoding="utf-8"))
        for item in items:
            p = Path(item["path"])
            if p.exists():
                if not item.get("size_bytes"):
                    item["size_bytes"] = int(p.stat().st_size)
                ASSETS[item["id"]] = item
    except Exception:
        pass


_load_assets_index()


def _venv_python(name: str) -> str:
    return str(venv_python_path(VENV_BASE, name))


async def _ensure_venv(name: str, job: Optional[dict[str, Any]] = None) -> str:
    def _progress(pct: int, msg: str) -> None:
        if job is not None:
            job["progress"] = pct
            job["stage"] = msg

    return await ensure_engine_venv(
        VENV_BASE,
        name,
        seedvc_repo=SEEDVC_REPO,
        progress_cb=_progress if job is not None else None,
    )


def _register_asset(
    path: Path,
    name: str,
    kind: str,
    duration_s: float = 0.0,
    is_video: bool = False,
    video_asset_id: Optional[str] = None,
) -> dict[str, Any]:
    aid = uuid.uuid4().hex[:12]
    size_bytes = int(path.stat().st_size) if path.exists() else 0
    item = {
        "id": aid,
        "name": name,
        "kind": kind,
        "path": str(path.resolve()),
        "duration_s": round(float(duration_s), 3),
        "size_bytes": size_bytes,
        "is_video": is_video,
        "video_asset_id": video_asset_id,
        "url": f"/api/files/{aid}",
        "created_at": time.time(),
    }
    ASSETS[aid] = item
    _save_assets_index()
    return item


def _probe_wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return round(float(frames / rate), 3) if rate > 0 else 0.0
    except Exception:
        try:
            import soundfile as sf
            info = sf.info(str(path))
            return round(float(info.duration), 3)
        except Exception:
            return 0.0


def _probe_media_duration(path: Path) -> float:
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if p.returncode == 0 and p.stdout.strip():
            val = float(p.stdout.strip())
            if val > 0:
                return round(val, 3)
    except Exception:
        pass
    return _probe_wav_duration(path)


def _fmt_dur(secs: float) -> str:
    tot = max(0, int(secs))
    h, rem = divmod(tot, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


def _detect_gpu() -> str:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return "CPU"


class TranscribeRequest(BaseModel):
    asset_id: str


class UploadInitRequest(BaseModel):
    filename: str
    size_bytes: int = Field(ge=0)
    target_key: str = "sep"


class SeparateRequest(BaseModel):
    asset_id: str
    mode: str = Field(
        default="cinematic_3stem",
        pattern="^(vocals_music|cinematic_3stem|clean_room|music_6stem|crowd_clean|speakers_2)$",
    )
    upscale: bool = True
    start_s: Optional[float] = None
    end_s: Optional[float] = None


class ScanSpeechRequest(BaseModel):
    asset_id: str
    start_s: float = Field(default=0.0, ge=0.0)
    end_s: Optional[float] = 300.0


class CropSegment(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    text: str = ""


class CropVoiceRequest(BaseModel):
    asset_id: str
    segments: list[CropSegment]
    isolate_voice: bool = True
    name: str = ""


class TTSRequest(BaseModel):
    ref_asset_id: str
    ref_text: str = ""
    text: str
    steps: int = Field(default=16, ge=4, le=64)
    language: Optional[str] = None
    duration: Optional[float] = None
    speed: Optional[float] = None


class VCRequest(BaseModel):
    src_asset_id: str
    ref_asset_id: str
    mode: str = Field(default="identity", pattern="^(identity|max_disguise|natural)$")


class RemixTrack(BaseModel):
    asset_id: str
    gain: float = Field(default=1.0, ge=0.0, le=2.5)


class RemixRequest(BaseModel):
    tracks: list[RemixTrack]
    video_asset_id: Optional[str] = None
    name: str = "Final Mix"


class GpuSlotConfigRequest(BaseModel):
    paused: Optional[bool] = None
    workload: Optional[str] = Field(default=None, pattern="^(auto|ml_spectral|math_pde|monte_carlo)$")
    duty: Optional[float] = Field(default=None, ge=0.15, le=0.85)


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    html_path = BASE_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    envs = {k: (VENV_BASE / k / "bin" / "python").exists() for k in ("sep", "speechsep", "omnivoice", "seedvc", "chatterbox")}
    return {"ok": True, "gpu": _detect_gpu(), "envs": envs, "gpu_slot": GPU_SLOT.snapshot()}


@app.get("/api/gpu-slot")
async def get_gpu_slot_status() -> dict[str, Any]:
    return await GPU_SLOT.status()


@app.post("/api/gpu-slot/config")
async def update_gpu_slot_config(req: GpuSlotConfigRequest) -> dict[str, Any]:
    return await GPU_SLOT.configure(paused=req.paused, workload=req.workload, duty=req.duty)


@app.get("/api/assets")
async def list_assets() -> dict[str, Any]:
    items = sorted(ASSETS.values(), key=lambda x: x["created_at"], reverse=True)
    return {"assets": items}


@app.delete("/api/assets/{asset_id}")
async def delete_asset(asset_id: str) -> dict[str, Any]:
    item = ASSETS.pop(asset_id, None)
    if not item:
        raise HTTPException(status_code=404, detail="Asset not found")
    _save_assets_index()
    try:
        Path(item["path"]).unlink(missing_ok=True)
    except Exception:
        pass
    return {"deleted": asset_id}


@app.get("/api/files/{asset_id}")
async def get_file(asset_id: str) -> FileResponse:
    item = ASSETS.get(asset_id)
    if not item:
        raise HTTPException(status_code=404, detail="Asset not found")
    fpath = Path(item["path"])
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="File missing on disk")
    media_type = MIME_MAP.get(fpath.suffix.lower(), "application/octet-stream")
    return FileResponse(path=str(fpath), media_type=media_type, filename=fpath.name)


@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...)) -> dict[str, Any]:
    orig_name = Path(file.filename or "recording.wav").name
    ext = Path(orig_name).suffix.lower() or ".wav"
    uid = uuid.uuid4().hex[:10]
    raw_path = UPLOAD_DIR / f"{uid}_raw{ext}"
    with raw_path.open("wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    if ext in VIDEO_EXTS:
        vid_asset = _register_asset(raw_path, orig_name, kind="video", duration_s=0.0, is_video=True)
        wav_path = UPLOAD_DIR / f"{uid}_audio.wav"
        try:
            extract_audio_from_media(str(raw_path), str(wav_path), sr=44100)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not extract audio from video: {exc}")
        dur = _probe_wav_duration(wav_path)
        audio_asset = _register_asset(
            wav_path,
            f"{Path(orig_name).stem} (Audio)",
            kind="upload",
            duration_s=dur,
            is_video=False,
            video_asset_id=vid_asset["id"],
        )
        vid_asset["duration_s"] = dur
        _save_assets_index()
        return {"asset": audio_asset, "video_asset": vid_asset}

    if ext != ".wav":
        wav_path = UPLOAD_DIR / f"{uid}_audio.wav"
        try:
            extract_audio_from_media(str(raw_path), str(wav_path), sr=44100)
            raw_path.unlink(missing_ok=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Audio decode failed: {exc}")
    else:
        wav_path = raw_path

    dur = _probe_wav_duration(wav_path)
    if dur <= 0.0:
        raise HTTPException(status_code=400, detail="Uploaded audio appears empty or unreadable.")
    asset = _register_asset(wav_path, orig_name, kind="upload", duration_s=dur)
    return {"asset": asset, "video_asset": None}


async def _ffmpeg_extract_with_progress(job: dict[str, Any], raw_path: Path, wav_path: Path, total_dur: float) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-progress",
        "pipe:1",
        "-nostats",
        str(wav_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None

    async def read_prog() -> None:
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode(errors="ignore").strip()
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                try:
                    us = int(line.split("=", 1)[1])
                    out_s = max(0.0, us / 1_000_000.0)
                    if total_dur > 0:
                        job["progress"] = min(98, max(8, int((out_s / total_dur) * 95)))
                        job["stage"] = f"Extracting studio WAV audio ({_fmt_dur(out_s)} / {_fmt_dur(total_dur)})..."
                    else:
                        job["progress"] = min(95, job.get("progress", 10) + 1)
                        job["stage"] = f"Extracting studio WAV audio ({_fmt_dur(out_s)})..."
                except ValueError:
                    pass

    _, stderr_bytes = await asyncio.gather(read_prog(), proc.stderr.read())
    rc = await proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {stderr_bytes.decode(errors='ignore')[-500:]}")


async def _run_ingest_job(job_id: str, raw_path: Path, orig_name: str, ext: str) -> None:
    job = JOBS[job_id]
    try:
        job["status"] = "running"
        job["progress"] = 8
        job["stage"] = "Inspecting media duration & streams..."
        total_dur = await asyncio.to_thread(_probe_media_duration, raw_path)

        if ext in VIDEO_EXTS:
            vid_asset = _register_asset(raw_path, orig_name, kind="video", duration_s=total_dur, is_video=True)
            wav_path = UPLOAD_DIR / f"{job_id}_audio.wav"
            job["stage"] = "Extracting studio WAV audio..."
            await _ffmpeg_extract_with_progress(job, raw_path, wav_path, total_dur)
            dur = await asyncio.to_thread(_probe_wav_duration, wav_path)
            if dur <= 0.0:
                raise ValueError("Extracted video audio track appears empty.")
            vid_asset["duration_s"] = dur
            audio_asset = _register_asset(
                wav_path,
                f"{Path(orig_name).stem} (Audio)",
                kind="upload",
                duration_s=dur,
                is_video=False,
                video_asset_id=vid_asset["id"],
            )
            _save_assets_index()
            job["outputs"] = [audio_asset]
            job["video_asset"] = vid_asset
        elif ext != ".wav":
            wav_path = UPLOAD_DIR / f"{job_id}_audio.wav"
            job["stage"] = "Converting audio to studio WAV..."
            await _ffmpeg_extract_with_progress(job, raw_path, wav_path, total_dur)
            raw_path.unlink(missing_ok=True)
            dur = await asyncio.to_thread(_probe_wav_duration, wav_path)
            if dur <= 0.0:
                raise ValueError("Uploaded audio appears empty or unreadable.")
            audio_asset = _register_asset(wav_path, orig_name, kind="upload", duration_s=dur)
            job["outputs"] = [audio_asset]
        else:
            dur = await asyncio.to_thread(_probe_wav_duration, raw_path)
            if dur <= 0.0:
                raise ValueError("Uploaded audio appears empty or unreadable.")
            audio_asset = _register_asset(raw_path, orig_name, kind="upload", duration_s=dur)
            job["outputs"] = [audio_asset]

        job["progress"] = 100
        job["status"] = "done"
        job["stage"] = "Ready"
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = str(exc)


@app.post("/api/upload/init")
async def init_chunked_upload(req: UploadInitRequest) -> dict[str, Any]:
    orig_name = Path(req.filename or "recording.wav").name
    ext = Path(orig_name).suffix.lower() or ".wav"
    upload_id = uuid.uuid4().hex[:10]
    raw_path = UPLOAD_DIR / f"{upload_id}_raw{ext}"
    raw_path.touch()
    UPLOADS[upload_id] = {
        "id": upload_id,
        "filename": orig_name,
        "ext": ext,
        "path": str(raw_path),
        "size_bytes": int(req.size_bytes),
        "received_bytes": 0,
        "target_key": req.target_key,
        "status": "uploading",
        "created_at": time.time(),
    }
    return {"upload_id": upload_id, "chunk_size": CHUNK_SIZE}


@app.post("/api/upload/{upload_id}/chunk")
async def upload_chunk(upload_id: str, request: Request, offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
    up = UPLOADS.get(upload_id)
    if not up:
        raise HTTPException(status_code=404, detail="Upload session not found or cancelled")
    raw = await request.body()
    fpath = Path(up["path"])
    mode = "r+b" if fpath.exists() else "wb"
    with fpath.open(mode) as f:
        f.seek(offset)
        f.write(raw)
    up["received_bytes"] = max(int(up.get("received_bytes", 0)), offset + len(raw))
    return {
        "upload_id": upload_id,
        "received_bytes": up["received_bytes"],
        "size_bytes": up["size_bytes"],
    }


@app.delete("/api/upload/{upload_id}")
async def cancel_chunked_upload(upload_id: str) -> dict[str, Any]:
    up = UPLOADS.pop(upload_id, None)
    if up:
        try:
            Path(up["path"]).unlink(missing_ok=True)
        except Exception:
            pass
    return {"cancelled": upload_id}


@app.post("/api/upload/{upload_id}/complete")
async def complete_chunked_upload(upload_id: str) -> dict[str, Any]:
    up = UPLOADS.pop(upload_id, None)
    if not up:
        raise HTTPException(status_code=404, detail="Upload session not found")
    raw_path = Path(up["path"])
    if not raw_path.exists():
        raise HTTPException(status_code=400, detail="Uploaded file missing on disk")
    job_id = uuid.uuid4().hex[:10]
    orig_name = up["filename"]
    JOBS[job_id] = {
        "id": job_id,
        "type": "ingest",
        "label": orig_name,
        "target_key": up.get("target_key", "sep"),
        "status": "queued",
        "progress": 5,
        "stage": "Inspecting uploaded file...",
        "outputs": [],
        "video_asset": None,
        "error": None,
        "created_at": time.time(),
    }
    asyncio.create_task(_run_ingest_job(job_id, raw_path, orig_name, up["ext"]))
    return {"job_id": job_id}


@app.post("/api/transcribe")
async def transcribe_asset(req: TranscribeRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")

    res_json = WORK_DIR / f"asr_{uuid.uuid4().hex[:8]}.json"
    py = await _ensure_venv("speechsep")
    cmd = [py, str(WORKERS_DIR / "worker_speechsep.py"), "--task", "transcribe", "--input", item["path"], "--result-json", str(res_json)]
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out_bytes, _ = await proc.communicate()
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {out_bytes.decode(errors='ignore')[-500:]}")
    return json.loads(res_json.read_text(encoding="utf-8"))


def _record_job_log(
    job: dict[str, Any],
    line: str,
    *,
    bump_progress: bool = True,
    max_auto_pct: int = 92,
) -> None:
    clean = str(line or "").strip()
    if not clean:
        return
    logs = job.setdefault("logs", [])
    logs.append(clean)
    if len(logs) > 80:
        del logs[:20]
    noisy = clean.startswith(("Traceback ", 'File "', "~~~", "^^^"))
    if not noisy:
        job["stage"] = clean[:115]
    if bump_progress:
        cur = int(job.get("progress") or 0)
        if cur < max_auto_pct:
            job["progress"] = cur + 1


async def _prepare_cmd_venv(cmd: list[str], job: dict[str, Any]) -> list[str]:
    if not cmd:
        return cmd
    exe_path = Path(cmd[0])
    if exe_path.is_relative_to(VENV_BASE):
        venv_name = exe_path.parent.parent.name
        return [await _ensure_venv(venv_name, job), *cmd[1:]]
    return cmd


async def _stream_worker_process(job: dict[str, Any], cmd: list[str], pct_scale: tuple[int, int] | None = None) -> tuple[int, list[str]]:
    if cmd:
        try:
            cmd = await _prepare_cmd_venv(cmd, job)
        except Exception as exc:
            return 1, [str(exc)]
    proc_env = os.environ.copy()
    proc_env["PYTHONUNBUFFERED"] = "1"
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=proc_env,
    )
    tail_lines: list[str] = []
    assert proc.stdout is not None
    buf = ""
    while True:
        chunk = await proc.stdout.read(2048)
        if not chunk:
            break
        buf += chunk.decode(errors="ignore")
        parts = re.split(r"[\r\n]+", buf)
        buf = parts.pop() if parts else ""
        for raw_line in parts:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("PROGRESS:"):
                p = line.split(":", 2)
                if len(p) == 3:
                    try:
                        val = int(p[1])
                        if pct_scale is not None:
                            lo, hi = pct_scale
                            val = int(lo + (val / 100.0) * (hi - lo))
                        job["progress"] = val
                        job["stage"] = p[2]
                        _record_job_log(job, p[2], bump_progress=False)
                    except ValueError:
                        pass
            elif "%|" in line and ("iB/s" in line or "B/s" in line or "it/s" in line):
                m = re.search(r"(\d{1,3})%\|", line)
                if m:
                    pct_val = max(0, min(100, int(m.group(1))))
                    tail = line.split("|")[-1].strip()
                    job["stage"] = f"Streaming {pct_val}% ({tail[:64]})"
                continue
            else:
                _record_job_log(job, line, bump_progress=True, max_auto_pct=90)
                tail_lines.append(line)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)
    if buf.strip() and "%|" not in buf:
        _record_job_log(job, buf.strip(), bump_progress=False)
        tail_lines.append(buf.strip())
    rc = await proc.wait()
    return rc, tail_lines


def _format_worker_error(rc: int, tail_lines: list[str]) -> str:
    if rc in (-9, 137):
        return (
            "Process stopped by system memory guard (Out of 12 GB Colab RAM). "
            "Try the Start/End time trim or use Transcript Voice Extractor for long files."
        )
    if not tail_lines:
        return f"Worker exited with code {rc}"
    # Put the root exception line(s) first so UI error boxes never truncate the actual cause.
    last_lines = tail_lines[-6:]
    return "\n".join(reversed(last_lines)) if last_lines[-1].startswith(("ModuleNotFoundError", "ImportError", "RuntimeError", "ValueError", "FileNotFoundError", "OSError")) else "\n".join(last_lines)


def _cmd_uses_gpu(cmd: list[str]) -> bool:
    """Detect whether a worker subprocess actually uses CUDA (vs CPU-only Whisper int8)."""
    if any(arg in ("transcribe", "scan_segments") for arg in cmd):
        return False
    return True


async def _run_job_subprocess(job_id: str, cmd: list[str], on_done) -> None:
    job = JOBS[job_id]
    job["status"] = "running"
    try:
        cmd = await _prepare_cmd_venv(cmd, job)
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = str(exc)
        return

    if _cmd_uses_gpu(cmd):
        job["progress"] = max(int(job.get("progress") or 5), 6)
        job["stage"] = "Acquiring GPU lease (evicting idle engine)..."
        async with GPU_SLOT.acquire(job.get("label", job_id)):
            job["progress"] = max(int(job.get("progress") or 6), 8)
            job["stage"] = "Starting GPU engine"
            rc, tail_lines = await _stream_worker_process(job, cmd)
    else:
        job["progress"] = max(int(job.get("progress") or 5), 8)
        job["stage"] = "Starting CPU speech engine (GPU idle guard stays active)"
        rc, tail_lines = await _stream_worker_process(job, cmd)

    if rc != 0:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = _format_worker_error(rc, tail_lines)
        return
    try:
        on_done(job)
        job["progress"] = 100
        job["status"] = "done"
        job["stage"] = "Complete"
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = str(exc)


@app.post("/api/separate")
async def start_separation(req: SeparateRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")

    job_id = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "result.json"

    if req.mode == "speakers_2":
        py = _venv_python("speechsep")
        cmd = [
            py,
            str(WORKERS_DIR / "worker_speechsep.py"),
            "--task",
            "speakers_2",
            "--input",
            item["path"],
            "--out-dir",
            str(out_dir),
            "--upscale",
            "1" if req.upscale else "0",
            "--result-json",
            str(res_json),
        ]
    else:
        py = _venv_python("sep")
        cmd = [
            py,
            str(WORKERS_DIR / "worker_separate.py"),
            "--input",
            item["path"],
            "--mode",
            req.mode,
            "--out-dir",
            str(out_dir),
            "--result-json",
            str(res_json),
        ]
    if req.start_s is not None and req.start_s >= 0:
        cmd.extend(["--start", str(req.start_s)])
    if req.end_s is not None and req.end_s > 0:
        cmd.extend(["--end", str(req.end_s)])

    JOBS[job_id] = {
        "id": job_id,
        "type": "separate",
        "label": f"{Path(item['name']).stem} ({req.mode})",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "error": None,
        "created_at": time.time(),
    }
    src_stem = Path(item["name"]).stem
    src_vid = item.get("video_asset_id")

    def finalize(job: dict[str, Any]) -> None:
        data = json.loads(res_json.read_text(encoding="utf-8"))
        created = []
        for s in data["stems"]:
            a = _register_asset(
                Path(s["path"]),
                f"{src_stem} · {s['label']}",
                kind="stem",
                duration_s=s["duration_s"],
                video_asset_id=src_vid,
            )
            a["stem_label"] = s["label"]
            created.append(a)
        job["outputs"] = created

    asyncio.create_task(_run_job_subprocess(job_id, cmd, finalize))
    return {"job_id": job_id}


@app.post("/api/scan-speech")
async def start_speech_scan(req: ScanSpeechRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")

    job_id = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "scan_result.json"

    end_arg = str(req.end_s) if req.end_s is not None else "0"
    cmd = [
        _venv_python("speechsep"),
        str(WORKERS_DIR / "worker_speechsep.py"),
        "--task",
        "scan_segments",
        "--input",
        item["path"],
        "--start",
        str(req.start_s),
        "--end",
        end_arg,
        "--result-json",
        str(res_json),
    ]
    JOBS[job_id] = {
        "id": job_id,
        "type": "scan",
        "label": f"Scan · {Path(item['name']).stem}",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "segments": [],
        "recommended_ids": [],
        "error": None,
        "created_at": time.time(),
    }

    def finalize(job: dict[str, Any]) -> None:
        data = json.loads(res_json.read_text(encoding="utf-8"))
        job["segments"] = data.get("segments", [])
        job["recommended_ids"] = data.get("recommended_ids", [])
        job["language"] = data.get("language", "en")
        job["scanned_range"] = [data.get("scanned_start_s", 0.0), data.get("scanned_end_s", 0.0)]

    asyncio.create_task(_run_job_subprocess(job_id, cmd, finalize))
    return {"job_id": job_id}


async def _run_crop_voice_job(job_id: str, item: dict[str, Any], req: CropVoiceRequest) -> None:
    job = JOBS[job_id]
    out_dir = WORK_DIR / job_id
    raw_crop = out_dir / "cropped_raw.wav"
    try:
        segs = sorted([s for s in req.segments if s.end_s > s.start_s], key=lambda s: s.start_s)
        if not segs:
            raise ValueError("Select at least one valid spoken segment")

        job["status"] = "running"
        job["progress"] = 12
        job["stage"] = f"Cropping {len(segs)} selected spoken segment(s)..."

        filters = []
        labels = []
        for idx, seg in enumerate(segs):
            dur = max(0.05, seg.end_s - seg.start_s)
            fade_out_st = max(0.0, dur - 0.04)
            tag = f"s{idx}"
            filters.append(
                f"[0:a]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d=0.04,afade=t=out:st={fade_out_st:.3f}:d=0.04[{tag}]"
            )
            labels.append(f"[{tag}]")
        if len(segs) == 1:
            filters.append(f"{labels[0]}aresample=44100,aformat=channel_layouts=stereo[outa]")
        else:
            filters.append(f"{''.join(labels)}concat=n={len(segs)}:v=0:a=1,aresample=44100,aformat=channel_layouts=stereo[outa]")

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            item["path"],
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outa]",
            "-acodec",
            "pcm_s16le",
            str(raw_crop),
        ]
        ff_proc = await asyncio.create_subprocess_exec(
            *ff_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, stderr_bytes = await ff_proc.communicate()
        if ff_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg crop failed: {stderr_bytes.decode(errors='ignore')[-400:]}")

        final_wav = raw_crop
        if req.isolate_voice:
            iso_dir = out_dir / "iso"
            iso_json = out_dir / "iso.json"
            iso_cmd = [
                _venv_python("sep"),
                str(WORKERS_DIR / "worker_separate.py"),
                "--input",
                str(raw_crop),
                "--mode",
                "vocals_music",
                "--out-dir",
                str(iso_dir),
                "--result-json",
                str(iso_json),
            ]
            iso_cmd = await _prepare_cmd_venv(iso_cmd, job)
            async with GPU_SLOT.acquire(job.get("label", job_id)):
                job["progress"] = 35
                job["stage"] = "Removing music & background from cropped sample..."
                rc, tail_lines = await _stream_worker_process(job, iso_cmd, pct_scale=(35, 95))
            if rc != 0:
                raise RuntimeError(_format_worker_error(rc, tail_lines))
            iso_data = json.loads(iso_json.read_text(encoding="utf-8"))
            voice_stem = next(
                (s for s in iso_data["stems"] if s.get("slug") == "voice_dialogue" or "Voice" in s.get("label", "")),
                iso_data["stems"][0],
            )
            final_wav = Path(voice_stem["path"])

        dur_s = await asyncio.to_thread(_probe_wav_duration, final_wav)
        clip_name = req.name.strip() or f"{Path(item['name']).stem} · Clean Voice ({_fmt_dur(dur_s)})"
        asset = _register_asset(
            final_wav,
            clip_name,
            kind="ref_clip",
            duration_s=dur_s,
            video_asset_id=item.get("video_asset_id"),
        )
        transcript = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        job["outputs"] = [asset]
        job["transcript"] = transcript
        job["progress"] = 100
        job["status"] = "done"
        job["stage"] = "Ready"
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = str(exc)


@app.post("/api/crop-voice")
async def start_crop_voice(req: CropVoiceRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")
    if not req.segments:
        raise HTTPException(status_code=400, detail="Select at least one segment to crop")

    job_id = uuid.uuid4().hex[:10]
    (WORK_DIR / job_id).mkdir(parents=True, exist_ok=True)
    JOBS[job_id] = {
        "id": job_id,
        "type": "crop_voice",
        "label": f"Crop · {Path(item['name']).stem}",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "transcript": "",
        "error": None,
        "created_at": time.time(),
    }
    asyncio.create_task(_run_crop_voice_job(job_id, item, req))
    return {"job_id": job_id}


@app.post("/api/tts")
async def start_tts(req: TTSRequest) -> dict[str, Any]:
    ref_item = ASSETS.get(req.ref_asset_id)
    if not ref_item or ref_item.get("is_video"):
        raise HTTPException(status_code=404, detail="Reference audio asset not found")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    job_id = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "cloned_tts.wav"
    res_json = out_dir / "result.json"

    cmd = [
        _venv_python("omnivoice"),
        str(WORKERS_DIR / "worker_tts.py"),
        "--ref",
        ref_item["path"],
        "--ref-text",
        req.ref_text.strip(),
        "--text",
        req.text.strip(),
        "--out",
        str(out_wav),
        "--steps",
        str(req.steps),
        "--result-json",
        str(res_json),
    ]
    if req.language:
        cmd.extend(["--lang", req.language])
    if req.duration is not None and req.duration > 0:
        cmd.extend(["--duration", str(req.duration)])
    if req.speed is not None and req.speed > 0:
        cmd.extend(["--speed", str(req.speed)])

    JOBS[job_id] = {
        "id": job_id,
        "type": "tts",
        "label": f"Clone Speech ({req.steps}s)",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "error": None,
        "created_at": time.time(),
    }

    def finalize(job: dict[str, Any]) -> None:
        data = json.loads(res_json.read_text(encoding="utf-8"))
        a = _register_asset(
            Path(data["path"]),
            f"Cloned Speech ({req.steps}s)",
            kind="tts",
            duration_s=data["duration_s"],
            video_asset_id=ref_item.get("video_asset_id"),
        )
        job["outputs"] = [a]

    asyncio.create_task(_run_job_subprocess(job_id, cmd, finalize))
    return {"job_id": job_id}


@app.post("/api/scan-speech")
async def start_speech_scan(req: ScanSpeechRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")

    job_id = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "scan_result.json"

    end_arg = str(req.end_s) if req.end_s is not None else "0"
    cmd = [
        _venv_python("speechsep"),
        str(WORKERS_DIR / "worker_speechsep.py"),
        "--task",
        "scan_segments",
        "--input",
        item["path"],
        "--start",
        str(req.start_s),
        "--end",
        end_arg,
        "--result-json",
        str(res_json),
    ]
    JOBS[job_id] = {
        "id": job_id,
        "type": "scan",
        "label": f"Scan · {Path(item['name']).stem}",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "segments": [],
        "recommended_ids": [],
        "error": None,
        "created_at": time.time(),
    }

    def finalize(job: dict[str, Any]) -> None:
        data = json.loads(res_json.read_text(encoding="utf-8"))
        job["segments"] = data.get("segments", [])
        job["recommended_ids"] = data.get("recommended_ids", [])
        job["language"] = data.get("language", "en")
        job["scanned_range"] = [data.get("scanned_start_s", 0.0), data.get("scanned_end_s", 0.0)]

    asyncio.create_task(_run_job_subprocess(job_id, cmd, finalize))
    return {"job_id": job_id}


async def _run_crop_voice_job(job_id: str, item: dict[str, Any], req: CropVoiceRequest) -> None:
    job = JOBS[job_id]
    out_dir = WORK_DIR / job_id
    raw_crop = out_dir / "cropped_raw.wav"
    try:
        segs = sorted([s for s in req.segments if s.end_s > s.start_s], key=lambda s: s.start_s)
        if not segs:
            raise ValueError("Select at least one valid spoken segment")

        job["status"] = "running"
        job["progress"] = 12
        job["stage"] = f"Cropping {len(segs)} selected spoken segment(s)..."

        filters = []
        labels = []
        for idx, seg in enumerate(segs):
            dur = max(0.05, seg.end_s - seg.start_s)
            fade_out_st = max(0.0, dur - 0.04)
            tag = f"s{idx}"
            filters.append(
                f"[0:a]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d=0.04,afade=t=out:st={fade_out_st:.3f}:d=0.04[{tag}]"
            )
            labels.append(f"[{tag}]")
        if len(segs) == 1:
            filters.append(f"{labels[0]}aresample=44100,aformat=channel_layouts=stereo[outa]")
        else:
            filters.append(f"{''.join(labels)}concat=n={len(segs)}:v=0:a=1,aresample=44100,aformat=channel_layouts=stereo[outa]")

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            item["path"],
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outa]",
            "-acodec",
            "pcm_s16le",
            str(raw_crop),
        ]
        ff_proc = await asyncio.create_subprocess_exec(
            *ff_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, stderr_bytes = await ff_proc.communicate()
        if ff_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg crop failed: {stderr_bytes.decode(errors='ignore')[-400:]}")

        final_wav = raw_crop
        if req.isolate_voice:
            iso_dir = out_dir / "iso"
            iso_json = out_dir / "iso.json"
            iso_cmd = [
                _venv_python("sep"),
                str(WORKERS_DIR / "worker_separate.py"),
                "--input",
                str(raw_crop),
                "--mode",
                "vocals_music",
                "--out-dir",
                str(iso_dir),
                "--result-json",
                str(iso_json),
            ]
            iso_cmd = await _prepare_cmd_venv(iso_cmd, job)
            async with GPU_SLOT.acquire(job.get("label", job_id)):
                job["progress"] = 35
                job["stage"] = "Removing music & background from cropped sample..."
                rc, tail_lines = await _stream_worker_process(job, iso_cmd, pct_scale=(35, 95))
            if rc != 0:
                raise RuntimeError(_format_worker_error(rc, tail_lines))
            iso_data = json.loads(iso_json.read_text(encoding="utf-8"))
            voice_stem = next(
                (s for s in iso_data["stems"] if s.get("slug") == "voice_dialogue" or "Voice" in s.get("label", "")),
                iso_data["stems"][0],
            )
            final_wav = Path(voice_stem["path"])

        dur_s = await asyncio.to_thread(_probe_wav_duration, final_wav)
        clip_name = req.name.strip() or f"{Path(item['name']).stem} · Clean Voice ({_fmt_dur(dur_s)})"
        asset = _register_asset(
            final_wav,
            clip_name,
            kind="ref_clip",
            duration_s=dur_s,
            video_asset_id=item.get("video_asset_id"),
        )
        transcript = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        job["outputs"] = [asset]
        job["transcript"] = transcript
        job["progress"] = 100
        job["status"] = "done"
        job["stage"] = "Ready"
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = str(exc)


@app.post("/api/crop-voice")
async def start_crop_voice(req: CropVoiceRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")
    if not req.segments:
        raise HTTPException(status_code=400, detail="Select at least one segment to crop")

    job_id = uuid.uuid4().hex[:10]
    (WORK_DIR / job_id).mkdir(parents=True, exist_ok=True)
    JOBS[job_id] = {
        "id": job_id,
        "type": "crop_voice",
        "label": f"Crop · {Path(item['name']).stem}",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "transcript": "",
        "error": None,
        "created_at": time.time(),
    }
    asyncio.create_task(_run_crop_voice_job(job_id, item, req))
    return {"job_id": job_id}


@app.post("/api/vc")
async def start_vc(req: VCRequest) -> dict[str, Any]:
    src_item = ASSETS.get(req.src_asset_id)
    ref_item = ASSETS.get(req.ref_asset_id)
    if not src_item or not ref_item:
        raise HTTPException(status_code=404, detail="Source or target asset not found")

    engine = "chatterbox" if req.mode == "natural" else "seedvc2"
    venv_name = "chatterbox" if engine == "chatterbox" else "seedvc"
    job_id = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "converted_vc.wav"
    res_json = out_dir / "result.json"

    cmd = [
        _venv_python(venv_name),
        str(WORKERS_DIR / "worker_vc.py"),
        "--engine",
        engine,
        "--mode",
        req.mode,
        "--src",
        src_item["path"],
        "--ref",
        ref_item["path"],
        "--out",
        str(out_wav),
        "--seedvc-repo",
        SEEDVC_REPO,
        "--result-json",
        str(res_json),
    ]

    JOBS[job_id] = {
        "id": job_id,
        "type": "vc",
        "label": f"Transform ({req.mode})",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "error": None,
        "created_at": time.time(),
    }

    def finalize(job: dict[str, Any]) -> None:
        data = json.loads(res_json.read_text(encoding="utf-8"))
        a = _register_asset(
            Path(data["path"]),
            f"Transformed ({req.mode})",
            kind="vc",
            duration_s=data["duration_s"],
            video_asset_id=src_item.get("video_asset_id") or ref_item.get("video_asset_id"),
        )
        job["outputs"] = [a]

    asyncio.create_task(_run_job_subprocess(job_id, cmd, finalize))
    return {"job_id": job_id}


@app.post("/api/scan-speech")
async def start_speech_scan(req: ScanSpeechRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")

    job_id = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    res_json = out_dir / "scan_result.json"

    end_arg = str(req.end_s) if req.end_s is not None else "0"
    cmd = [
        _venv_python("speechsep"),
        str(WORKERS_DIR / "worker_speechsep.py"),
        "--task",
        "scan_segments",
        "--input",
        item["path"],
        "--start",
        str(req.start_s),
        "--end",
        end_arg,
        "--result-json",
        str(res_json),
    ]
    JOBS[job_id] = {
        "id": job_id,
        "type": "scan",
        "label": f"Scan · {Path(item['name']).stem}",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "segments": [],
        "recommended_ids": [],
        "error": None,
        "created_at": time.time(),
    }

    def finalize(job: dict[str, Any]) -> None:
        data = json.loads(res_json.read_text(encoding="utf-8"))
        job["segments"] = data.get("segments", [])
        job["recommended_ids"] = data.get("recommended_ids", [])
        job["language"] = data.get("language", "en")
        job["scanned_range"] = [data.get("scanned_start_s", 0.0), data.get("scanned_end_s", 0.0)]

    asyncio.create_task(_run_job_subprocess(job_id, cmd, finalize))
    return {"job_id": job_id}


async def _run_crop_voice_job(job_id: str, item: dict[str, Any], req: CropVoiceRequest) -> None:
    job = JOBS[job_id]
    out_dir = WORK_DIR / job_id
    raw_crop = out_dir / "cropped_raw.wav"
    try:
        segs = sorted([s for s in req.segments if s.end_s > s.start_s], key=lambda s: s.start_s)
        if not segs:
            raise ValueError("Select at least one valid spoken segment")

        job["status"] = "running"
        job["progress"] = 12
        job["stage"] = f"Cropping {len(segs)} selected spoken segment(s)..."

        filters = []
        labels = []
        for idx, seg in enumerate(segs):
            dur = max(0.05, seg.end_s - seg.start_s)
            fade_out_st = max(0.0, dur - 0.04)
            tag = f"s{idx}"
            filters.append(
                f"[0:a]atrim=start={seg.start_s:.3f}:end={seg.end_s:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d=0.04,afade=t=out:st={fade_out_st:.3f}:d=0.04[{tag}]"
            )
            labels.append(f"[{tag}]")
        if len(segs) == 1:
            filters.append(f"{labels[0]}aresample=44100,aformat=channel_layouts=stereo[outa]")
        else:
            filters.append(f"{''.join(labels)}concat=n={len(segs)}:v=0:a=1,aresample=44100,aformat=channel_layouts=stereo[outa]")

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            item["path"],
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[outa]",
            "-acodec",
            "pcm_s16le",
            str(raw_crop),
        ]
        ff_proc = await asyncio.create_subprocess_exec(
            *ff_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, stderr_bytes = await ff_proc.communicate()
        if ff_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg crop failed: {stderr_bytes.decode(errors='ignore')[-400:]}")

        final_wav = raw_crop
        if req.isolate_voice:
            iso_dir = out_dir / "iso"
            iso_json = out_dir / "iso.json"
            iso_cmd = [
                _venv_python("sep"),
                str(WORKERS_DIR / "worker_separate.py"),
                "--input",
                str(raw_crop),
                "--mode",
                "vocals_music",
                "--out-dir",
                str(iso_dir),
                "--result-json",
                str(iso_json),
            ]
            iso_cmd = await _prepare_cmd_venv(iso_cmd, job)
            async with GPU_SLOT.acquire(job.get("label", job_id)):
                job["progress"] = 35
                job["stage"] = "Removing music & background from cropped sample..."
                rc, tail_lines = await _stream_worker_process(job, iso_cmd, pct_scale=(35, 95))
            if rc != 0:
                raise RuntimeError(_format_worker_error(rc, tail_lines))
            iso_data = json.loads(iso_json.read_text(encoding="utf-8"))
            voice_stem = next(
                (s for s in iso_data["stems"] if s.get("slug") == "voice_dialogue" or "Voice" in s.get("label", "")),
                iso_data["stems"][0],
            )
            final_wav = Path(voice_stem["path"])

        dur_s = await asyncio.to_thread(_probe_wav_duration, final_wav)
        clip_name = req.name.strip() or f"{Path(item['name']).stem} · Clean Voice ({_fmt_dur(dur_s)})"
        asset = _register_asset(
            final_wav,
            clip_name,
            kind="ref_clip",
            duration_s=dur_s,
            video_asset_id=item.get("video_asset_id"),
        )
        transcript = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        job["outputs"] = [asset]
        job["transcript"] = transcript
        job["progress"] = 100
        job["status"] = "done"
        job["stage"] = "Ready"
    except Exception as exc:
        job["status"] = "error"
        job["stage"] = "Failed"
        job["error"] = str(exc)


@app.post("/api/crop-voice")
async def start_crop_voice(req: CropVoiceRequest) -> dict[str, Any]:
    item = ASSETS.get(req.asset_id)
    if not item or item.get("is_video"):
        raise HTTPException(status_code=404, detail="Audio asset not found")
    if not req.segments:
        raise HTTPException(status_code=400, detail="Select at least one segment to crop")

    job_id = uuid.uuid4().hex[:10]
    (WORK_DIR / job_id).mkdir(parents=True, exist_ok=True)
    JOBS[job_id] = {
        "id": job_id,
        "type": "crop_voice",
        "label": f"Crop · {Path(item['name']).stem}",
        "status": "queued",
        "progress": 5,
        "stage": "Queued",
        "outputs": [],
        "transcript": "",
        "error": None,
        "created_at": time.time(),
    }
    asyncio.create_task(_run_crop_voice_job(job_id, item, req))
    return {"job_id": job_id}


@app.post("/api/remix")
async def export_remix(req: RemixRequest) -> dict[str, Any]:
    if not req.tracks:
        raise HTTPException(status_code=400, detail="Select at least one track to mix")

    resolved_tracks = []
    for t in req.tracks:
        item = ASSETS.get(t.asset_id)
        if not item or item.get("is_video"):
            raise HTTPException(status_code=404, detail=f"Track asset {t.asset_id} not found")
        resolved_tracks.append({"path": item["path"], "gain": t.gain})

    video_path = None
    if req.video_asset_id:
        v_item = ASSETS.get(req.video_asset_id)
        if not v_item or not v_item.get("is_video"):
            raise HTTPException(status_code=404, detail="Video asset not found")
        video_path = v_item["path"]

    uid = uuid.uuid4().hex[:10]
    out_dir = WORK_DIR / f"remix_{uid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".mp4" if video_path else ".wav"
    out_path = out_dir / f"export{ext}"

    try:
        mix_and_mux(resolved_tracks, str(out_path), video_path=video_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    dur = _probe_wav_duration(out_path) if not video_path else 0.0
    asset = _register_asset(
        out_path,
        f"{req.name.strip() or 'Final Mix'}{ext}",
        kind="video" if video_path else "remix",
        duration_s=dur,
        is_video=bool(video_path),
    )
    return {"asset": asset}


@app.get("/api/jobs")
async def list_jobs() -> dict[str, Any]:
    recent = sorted(JOBS.values(), key=lambda j: j.get("created_at", 0), reverse=True)[:20]
    return {"jobs": recent, "uploads": list(UPLOADS.values())}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_gen():
        last_snapshot = ""
        last_ping = time.monotonic()
        while True:
            job = JOBS.get(job_id)
            if not job:
                break
            payload = json.dumps(job)
            if payload != last_snapshot:
                yield f"data: {payload}\n\n"
                last_snapshot = payload
                last_ping = time.monotonic()
            elif time.monotonic() - last_ping >= 5.0:
                yield ": ping\n\n"
                last_ping = time.monotonic()
            if job["status"] in ("done", "error"):
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Voice Studio (SoLi) Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8103")))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, timeout_keep_alive=75)
