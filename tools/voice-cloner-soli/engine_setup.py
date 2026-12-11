"""On-demand isolated ML engine venv installer for Voice Studio (SoLi)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Awaitable, Callable, Optional

_LOCKS: dict[str, asyncio.Lock] = {}

ENGINE_PACKAGES: dict[str, list[str]] = {
    "omnivoice": ["omnivoice", "soundfile"],
    "sep": ["audio-separator[gpu]", "onnxruntime-gpu", "soundfile", "torchaudio"],
    "speechsep": [
        "einops",
        "gdown",
        "huggingface-hub",
        "joblib",
        "librosa",
        "opencv-python",
        "packaging",
        "pydub",
        "python_speech_features",
        "rotary_embedding_torch",
        "scenedetect",
        "scikit-learn",
        "scipy",
        "soundfile",
        "torchaudio",
        "torchinfo",
        "tqdm",
        "yamlargparse",
        "faster-whisper",
    ],
    "seedvc": [
        "munch",
        "pydub",
        "pyyaml",
        "librosa",
        "soundfile",
        "einops",
        "descript-audio-codec",
        "hydra-core",
        "omegaconf",
        "huggingface_hub",
        "transformers",
        "torchaudio",
    ],
    "chatterbox": ["chatterbox-tts", "torchvision==0.21.0", "setuptools<81", "soundfile"],
}


def venv_python_path(venv_base: Path, name: str) -> Path:
    sub = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    return venv_base / name / sub


def _patch_seedvc_repo(seedvc_dir: Path) -> None:
    bv = seedvc_dir / "modules" / "bigvgan" / "bigvgan.py"
    if not bv.exists():
        return
    src = bv.read_text(encoding="utf-8", errors="replace")
    old_sig = """            model_id: str,
            revision: str,
            cache_dir: str,
            force_download: bool,
            proxies: Optional[Dict],
            resume_download: bool,
            local_files_only: bool,
            token: Union[str, bool, None],"""
    new_sig = """            model_id: str,
            revision: Optional[str] = None,
            cache_dir: Optional[str] = None,
            force_download: bool = False,
            proxies: Optional[Dict] = None,
            resume_download: bool = False,
            local_files_only: bool = False,
            token: Union[str, bool, None] = None,"""
    if old_sig in src:
        src = src.replace(old_sig, new_sig, 1)
        src = src.replace("proxies=proxies,\n                resume_download=resume_download,\n", "")
        bv.write_text(src, encoding="utf-8")


async def _run_cmd(
    cmd: list[str],
    on_line: Optional[Callable[[str], Awaitable[None] | None]] = None,
) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    out_lines: list[str] = []
    buf = ""
    while True:
        chunk = await proc.stdout.read(1024)
        if not chunk:
            break
        buf += chunk.decode(errors="ignore")
        parts = buf.replace("\r", "\n").split("\n")
        buf = parts.pop()
        for raw in parts:
            line = raw.strip()
            if not line:
                continue
            out_lines.append(line)
            if len(out_lines) > 120:
                out_lines.pop(0)
            if on_line is not None:
                res = on_line(line)
                if asyncio.iscoroutine(res):
                    await res
    if buf.strip():
        line = buf.strip()
        out_lines.append(line)
        if on_line is not None:
            res = on_line(line)
            if asyncio.iscoroutine(res):
                await res
    rc = await proc.wait()
    return int(rc or 0), "\n".join(out_lines)


async def ensure_engine_venv(
    venv_base: Path,
    name: str,
    *,
    seedvc_repo: str = "/content/studio_repos/seed-vc",
    progress_cb: Optional[Callable[[int, str], Awaitable[None] | None]] = None,
) -> str:
    """Ensure the isolated engine venv exists and return its python executable path."""
    py_path = venv_python_path(venv_base, name)
    if py_path.exists() and (name != "seedvc" or Path(seedvc_repo).exists()):
        return str(py_path)

    lock = _LOCKS.setdefault(name, asyncio.Lock())
    async with lock:
        if py_path.exists() and (name != "seedvc" or Path(seedvc_repo).exists()):
            return str(py_path)

        async def report(pct: int, msg: str) -> None:
            if progress_cb is None:
                return
            res = progress_cb(pct, msg)
            if asyncio.iscoroutine(res):
                await res

        def _make_line_reporter(lo: int, hi: int, prefix: str) -> Callable[[str], Awaitable[None]]:
            state = {"pct": lo}

            async def _on_line(line: str) -> None:
                if state["pct"] < hi:
                    state["pct"] += 1
                clean = line[:96]
                await report(state["pct"], f"{prefix}: {clean}")

            return _on_line

        venv_base.mkdir(parents=True, exist_ok=True)
        venv_dir = venv_base / name

        if (
            name in ("omnivoice", "chatterbox")
            and sys.platform.startswith("linux")
            and shutil.which("sox") is None
            and shutil.which("apt-get") is not None
        ):
            await report(6, "Installing system sox dependency (first run)...")
            await _run_cmd(["apt-get", "update", "-qq"], on_line=_make_line_reporter(6, 8, "sox"))
            await _run_cmd(["apt-get", "install", "-y", "-qq", "sox", "libsox-fmt-all"], on_line=_make_line_reporter(8, 10, "sox"))

        if not shutil.which("uv"):
            await report(8, "Installing uv package manager (first run)...")
            rc, out = await _run_cmd([sys.executable, "-m", "pip", "install", "--quiet", "uv"], on_line=_make_line_reporter(8, 11, "uv"))
            if rc != 0:
                raise RuntimeError(f"Failed to install uv: {out[-400:]}")

        if name == "seedvc":
            repo_path = Path(seedvc_repo)
            if not repo_path.exists():
                await report(10, "Cloning Seed-VC v2 repository...")
                repo_path.parent.mkdir(parents=True, exist_ok=True)
                rc, out = await _run_cmd(["git", "clone", "--depth", "1", "https://github.com/Plachtaa/seed-vc.git", str(repo_path)], on_line=_make_line_reporter(10, 14, "git"))
                if rc != 0:
                    raise RuntimeError(f"Failed to clone seed-vc: {out[-400:]}")
            _patch_seedvc_repo(repo_path)

        if not py_path.exists():
            await report(12, f"Creating {name} environment (first run)...")
            uv_bin = shutil.which("uv")
            if uv_bin:
                rc, out = await _run_cmd([uv_bin, "venv", str(venv_dir), "--system-site-packages"], on_line=_make_line_reporter(12, 15, f"{name} venv"))
            else:
                rc, out = await _run_cmd([sys.executable, "-m", "venv", str(venv_dir), "--system-site-packages"], on_line=_make_line_reporter(12, 15, f"{name} venv"))
            if rc != 0:
                raise RuntimeError(f"Failed to create {name} venv: {out[-400:]}")

        pkgs = ENGINE_PACKAGES.get(name, [])
        if pkgs:
            await report(15, f"Installing {name} engine dependencies (first run)...")
            uv_bin = shutil.which("uv")
            if uv_bin:
                rc, out = await _run_cmd([uv_bin, "pip", "install", "--python", str(py_path), *pkgs], on_line=_make_line_reporter(15, 32, f"{name} pip"))
            else:
                rc, out = await _run_cmd([str(py_path), "-m", "pip", "install", *pkgs], on_line=_make_line_reporter(15, 32, f"{name} pip"))
            if rc != 0:
                raise RuntimeError(f"Failed to install {name} packages: {out[-500:]}")

            if name == "speechsep":
                if uv_bin:
                    rc, out = await _run_cmd([uv_bin, "pip", "install", "--python", str(py_path), "--no-deps", "clearvoice"], on_line=_make_line_reporter(32, 35, "clearvoice"))
                else:
                    rc, out = await _run_cmd([str(py_path), "-m", "pip", "install", "--no-deps", "clearvoice"], on_line=_make_line_reporter(32, 35, "clearvoice"))
                if rc != 0:
                    raise RuntimeError(f"Failed to install clearvoice: {out[-400:]}")

        return str(py_path)
