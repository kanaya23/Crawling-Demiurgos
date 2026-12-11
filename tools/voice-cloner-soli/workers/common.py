"""Shared audio I/O, progress emission, and FFmpeg mixing utilities for studio workers."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any, Optional


def emit_progress(pct: int, stage: str) -> None:
    """Emit flushed progress marker consumed by the FastAPI SSE runner."""
    clamped = max(0, min(100, int(pct)))
    sys.stdout.write(f"PROGRESS:{clamped}:{stage}\n")
    sys.stdout.flush()


def save_wav(path: str, audio: Any, sr: int) -> dict:
    """Validate audio finiteness, write float32 WAV cleanly, and return metadata."""
    import numpy as np
    import soundfile as sf

    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    arr = np.asarray(audio, dtype=np.float32).squeeze()
    if arr.ndim == 2 and arr.shape[0] in (1, 2) and arr.shape[1] > arr.shape[0]:
        # Convert channel-first (C, frames) to frame-first (frames, C) for soundfile
        arr = arr.T
    if arr.size == 0:
        raise ValueError("Generated audio buffer is empty.")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Generated audio contains NaN or Inf values.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, arr, int(sr))
    frames = arr.shape[0]
    return {"path": os.path.abspath(path), "duration_s": round(float(frames / sr), 3), "sr": int(sr)}


def extract_audio_from_media(input_path: str, out_wav: str, sr: int = 44100) -> str:
    """Extract 16-bit stereo WAV from any audio or video container via FFmpeg."""
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sr),
        "-ac",
        "2",
        out_wav,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr[-600:]}")
    return out_wav


def mix_and_mux(tracks: list[dict], out_path: str, video_path: Optional[str] = None) -> str:
    """Mix N audio tracks with per-track linear gains and optionally mux into video MP4."""
    if not tracks:
        raise ValueError("At least one audio track is required for mixing.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    cmd = ["ffmpeg", "-y"]
    if video_path:
        cmd.extend(["-i", video_path])
        offset = 1
    else:
        offset = 0

    filters = []
    amix_inputs = []
    for idx, trk in enumerate(tracks):
        cmd.extend(["-i", trk["path"]])
        gain = float(trk.get("gain", 1.0))
        in_idx = idx + offset
        tag = f"a{idx}"
        # Normalize to stereo 44.1 kHz before mixing so heterogeneous stems align cleanly
        filters.append(f"[{in_idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume={gain:.4f}[{tag}]")
        amix_inputs.append(f"[{tag}]")

    n = len(tracks)
    if n == 1:
        filters.append(f"{amix_inputs[0]}alimiter=limit=0.98[mixout]")
    else:
        filters.append(
            f"{''.join(amix_inputs)}amix=inputs={n}:duration=longest:normalize=0:dropout_transition=0,alimiter=limit=0.98[mixout]"
        )

    cmd.extend(["-filter_complex", ";".join(filters)])
    if video_path:
        cmd.extend(["-map", "0:v:0", "-map", "[mixout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_path])
    else:
        cmd.extend(["-map", "[mixout]", "-acodec", "pcm_s16le", out_path])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mix/mux failed: {proc.stderr[-800:]}")
    return out_path
