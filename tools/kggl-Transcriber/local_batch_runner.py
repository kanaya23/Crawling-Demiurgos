"""
Local Batch Runner for kggl-Transcriber
---------------------------------------
Extract lightweight 16 kHz mono audio locally, upload it in chunks, queue an
asynchronous GPU job on the DemiUrgos host, then download the results.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests


def get_ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def extract_lightweight_audio(video_path: str, output_wav: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
    subprocess.run(
        [get_ffmpeg(), "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", output_wav],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return output_wav


def upload_chunked(server_url: str, file_path: str) -> str:
    """Upload in 15 MB chunks and return the opaque upload token."""
    path = Path(file_path)
    size = path.stat().st_size
    chunk_size = 15 * 1024 * 1024
    total = max(1, (size + chunk_size - 1) // chunk_size)
    upload_id = f"up_local_{int(time.time())}_{os.getpid()}"
    print(f"Uploading {path.name} ({size / 1024 / 1024:.2f} MB in {total} chunks)...")
    with open(path, "rb") as handle:
        for index in range(total):
            data = handle.read(chunk_size)
            response = requests.post(
                f"{server_url}/api/upload-chunk",
                files={"chunk": (f"chunk_{index}", data, "application/octet-stream")},
                data={
                    "chunkIndex": index,
                    "totalChunks": total,
                    "fileName": path.name,
                    "uploadId": upload_id,
                },
                timeout=120,
            )
            response.raise_for_status()
            sys.stdout.write(f"\r  chunk {index + 1}/{total} ({(index + 1) / total * 100:.0f}%)")
            sys.stdout.flush()
    print()
    assembled = requests.post(
        f"{server_url}/api/assemble-upload",
        json={"uploadId": upload_id, "fileName": path.name},
        timeout=120,
    )
    assembled.raise_for_status()
    payload = assembled.json()
    if not payload.get("uploadToken"):
        raise RuntimeError("Server did not return an upload token.")
    return payload["uploadToken"]


def wait_for_job(server_url: str, job_id: str, timeout: float = 3600) -> dict:
    deadline = time.time() + timeout
    last_phase = None
    while time.time() < deadline:
        response = requests.get(f"{server_url}/api/jobs/{job_id}", timeout=30)
        response.raise_for_status()
        job = response.json()
        phase = job.get("phase")
        if phase != last_phase:
            print(f"  [{job.get('percent', 0):3d}%] {phase}")
            last_phase = phase
        if job.get("status") == "completed":
            return job
        if job.get("status") in ("failed", "cancelled"):
            raise RuntimeError(job.get("error") or f"Job {job_id} {job.get('status')}")
        time.sleep(2)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout:.0f}s")


def fetch_text(server_url: str, job_id: str, fmt: str) -> str:
    response = requests.get(f"{server_url}/api/jobs/{job_id}/result/{fmt}", timeout=60)
    response.raise_for_status()
    return response.text


def transcribe_remote(server_url: str, upload_token: str, lang: str = "id", topic: str = "umum", mode: str = "split") -> dict:
    response = requests.post(
        f"{server_url}/api/jobs",
        json={"uploadToken": upload_token, "mode": mode, "language": lang, "topic": topic},
        timeout=30,
    )
    if response.status_code == 429:
        raise RuntimeError("The GPU slot is already transcribing another job.")
    response.raise_for_status()
    job_id = response.json()["job_id"]
    print(f"Queued GPU job {job_id}; waiting for completion...")
    job = wait_for_job(server_url, job_id)
    result = job.get("result") or {}
    return {
        "job_id": job_id,
        "base_name": result.get("base_name", "transcript"),
        "txt_content": fetch_text(server_url, job_id, "txt"),
        "srt_content": fetch_text(server_url, job_id, "srt"),
        "briefing_md": fetch_text(server_url, job_id, "briefing"),
        "duration_fmt": result.get("duration_fmt"),
        "speedup_factor": result.get("speedup_factor", 0),
    }


def run_batch(server_url: str, video_paths: list, output_dir: str, lang: str = "id", topic: str = "umum", mode: str = "split") -> None:
    server_url = server_url.rstrip("/")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("TEMP", ".")) / "kggl_cache"
    cache.mkdir(parents=True, exist_ok=True)

    print(f"=== kggl-Transcriber batch / {len(video_paths)} file(s) ===")
    print(f"Remote: {server_url}")
    print(f"Mode: {mode} / {lang} / {topic}\n")

    for index, video in enumerate(video_paths, start=1):
        source = Path(video)
        if not source.exists():
            print(f"[{index}] Missing: {source}")
            continue
        print(f"[{index}] {source.name}")
        wav = cache / f"{source.stem}_mono16k.wav"
        print("  extracting 16 kHz mono audio...")
        extract_lightweight_audio(str(source), str(wav))
        token = upload_chunked(server_url, str(wav))
        result = transcribe_remote(server_url, token, lang=lang, topic=topic, mode=mode)
        base = source.stem
        (out_path / f"{base}.txt").write_text(result["txt_content"], encoding="utf-8")
        (out_path / f"{base}.srt").write_text(result["srt_content"], encoding="utf-8")
        (out_path / f"{base}_academic_briefing.md").write_text(result["briefing_md"], encoding="utf-8")
        print(f"  saved {base}.txt / .srt / _academic_briefing.md")
        try:
            wav.unlink()
        except OSError:
            pass
        print()
    print("Batch complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="kggl-Transcriber local batch runner")
    parser.add_argument("--url", required=True, help="DemiUrgos/Cloudflare base URL")
    parser.add_argument("--files", nargs="+", required=True, help="Audio/video files")
    parser.add_argument("--out", default=str(Path.home() / "Videos" / "Transkripsi"))
    parser.add_argument("--lang", default="id", choices=["id", "en", "auto"])
    parser.add_argument("--topic", default="umum")
    parser.add_argument("--mode", default="split", choices=["split", "single"])
    args = parser.parse_args()
    run_batch(args.url, args.files, args.out, lang=args.lang, topic=args.topic, mode=args.mode)
