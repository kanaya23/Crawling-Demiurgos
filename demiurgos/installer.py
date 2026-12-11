"""Idempotent tool installation with a replayable event stream."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

from .config import Settings
from .manifests import ManifestLoader
from .models import Manifest
from .processes import creation_kwargs, terminate_process_tree

MODULE_FOR_PACKAGE = {
    "pillow": "PIL",
    "scikit-image": "skimage",
    "python-multipart": "python_multipart",
    "faster-whisper": "faster_whisper",
    "yt-dlp": "yt_dlp",
    "huggingface-hub": "huggingface_hub",
    "opencv-python": "cv2",
    "beautifulsoup4": "bs4",
}


def _package_base(package: str) -> str:
    return re.split(r"[<>=!~;\[\] ]", package.strip(), maxsplit=1)[0].strip()


def package_module(package: str) -> str:
    base = _package_base(package).lower()
    return MODULE_FOR_PACKAGE.get(base, base.replace("-", "_"))


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


@dataclass
class InstallJob:
    tool_id: str
    job_id: str
    log_path: Path
    status: str = "running"
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    process: Optional[asyncio.subprocess.Process] = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "job_id": self.job_id,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "events": len(self.events),
        }


class InstallManager:
    def __init__(self, loader: ManifestLoader, settings: Settings):
        self.loader = loader
        self.settings = settings
        self._jobs: Dict[str, InstallJob] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._probe_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Probing
    # ------------------------------------------------------------------
    async def probe(self, tool_id: str, force: bool = False) -> Dict[str, Any]:
        manifest = self.loader.get(tool_id)
        if manifest is None:
            return {
                "ready": False,
                "tool_id": tool_id,
                "missing_modules": [],
                "missing_packages": [],
                "steps": [],
                "errors": [f"Unknown tool '{tool_id}'"],
                "checked_at": time.time(),
            }
        now = time.monotonic()
        cached = self._probe_cache.get(tool_id)
        if not force and cached and (now - cached[0]) < 2.0:
            return cached[1]
        data = await asyncio.to_thread(self._probe_sync, manifest)
        self._probe_cache[tool_id] = (now, data)
        return data

    def _probe_sync(self, manifest: Manifest) -> Dict[str, Any]:
        install = manifest.install
        missing_modules: List[str] = []
        for module in install.get("python_modules") or []:
            if not _module_available(str(module)):
                missing_modules.append(str(module))

        missing_packages: List[str] = []
        for package in install.get("pip_packages") or []:
            module = package_module(str(package))
            if not _module_available(module):
                missing_packages.append(str(package))

        git_steps = []
        git_ok = True
        for item in install.get("git") or []:
            dest = self.settings.workspace / item["dest"]
            done = dest.exists() and (not dest.is_dir() or any(dest.iterdir()))
            git_ok = git_ok and done
            git_steps.append({"url": item["url"], "dest": item["dest"], "done": done})

        weight_steps = []
        weights_ok = True
        for item in install.get("weights") or []:
            dest = self.settings.workspace / item["dest"]
            exists = dest.is_file()
            actual_size = dest.stat().st_size if exists else 0
            done = exists and actual_size > 1024
            size_mb = item.get("size_mb")
            expected_size = None
            if size_mb:
                try:
                    expected_size = float(size_mb) * 1024 * 1024
                    if done:
                        done = actual_size >= expected_size * 0.8
                except (TypeError, ValueError):
                    pass
            weights_ok = weights_ok and done
            weight_steps.append({
                "filename": item["filename"],
                "dest": item["dest"],
                "done": done,
                "exists": exists,
                "actual_bytes": actual_size,
                "expected_bytes": int(expected_size) if expected_size is not None else None,
                "size_mb": size_mb,
            })

        python_ok = not missing_modules
        ready = bool(manifest.valid and python_ok and git_ok and weights_ok)
        steps = [
            {
                "id": "python",
                "label": "Python modules",
                "done": python_ok,
                "detail": "all present" if python_ok else f"{len(missing_modules)} missing",
            },
            {
                "id": "git",
                "label": "Repositories",
                "done": git_ok,
                "detail": "present" if git_ok else f"{sum(1 for s in git_steps if not s['done'])} missing",
            },
            {
                "id": "weights",
                "label": "Model weights",
                "done": weights_ok,
                "detail": "present" if weights_ok else f"{sum(1 for s in weight_steps if not s['done'])} missing",
            },
        ]
        return {
            "ready": ready,
            "tool_id": manifest.tool_id,
            "missing_modules": missing_modules,
            "missing_packages": missing_packages,
            "git": git_steps,
            "weights": weight_steps,
            "steps": steps,
            "errors": list(manifest.errors),
            "checked_at": time.time(),
        }

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def job(self, tool_id: str) -> Optional[InstallJob]:
        return self._jobs.get(tool_id)

    async def start(self, tool_id: str) -> InstallJob:
        manifest = self.loader.get(tool_id)
        if manifest is None:
            raise ValueError(f"Unknown tool '{tool_id}'")
        async with self._lock:
            existing = self._jobs.get(tool_id)
            if existing and existing.status == "running":
                return existing
            job = InstallJob(
                tool_id=tool_id,
                job_id=f"install_{tool_id}_{int(time.time())}",
                log_path=self.settings.install_log_path(tool_id),
            )
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            job.log_path.write_text("", encoding="utf-8")
            self._jobs[tool_id] = job
            probe = await self.probe(tool_id, force=True)
            if probe["ready"]:
                self._emit(job, "done", 100, "Environment already satisfied.", done=True)
                job.status = "done"
                job.finished_at = time.time()
                return job
            self._emit(
                job,
                "init",
                3,
                f"Preparing {manifest.name}...",
                log=f"--- {manifest.name} install plan ---",
            )
            self._tasks[tool_id] = asyncio.create_task(self._run(job, manifest, probe))
            return job

    async def cancel(self, tool_id: str) -> bool:
        job = self._jobs.get(tool_id)
        if not job or job.status != "running":
            return False
        job.cancel_event.set()
        if job.process and job.process.returncode is None:
            await terminate_process_tree(job.process, timeout=3)
        return True

    async def _run(self, job: InstallJob, manifest: Manifest, probe: Dict[str, Any]) -> None:
        try:
            await self._install_python(job, manifest, probe)
            if job.cancel_event.is_set():
                raise asyncio.CancelledError()
            await self._install_git(job, manifest)
            if job.cancel_event.is_set():
                raise asyncio.CancelledError()
            await self._install_weights(job, manifest)
            if job.cancel_event.is_set():
                raise asyncio.CancelledError()

            verified = await self.probe(manifest.tool_id, force=True)
            if not verified["ready"]:
                reasons: List[str] = []
                missing_mods = verified.get("missing_modules") or []
                if missing_mods:
                    reasons.append("modules: " + ", ".join(missing_mods))

                missing_git = [
                    g.get("dest") or g.get("url") or "repo"
                    for g in verified.get("git", [])
                    if not g.get("done")
                ]
                if missing_git:
                    reasons.append("git repos: " + ", ".join(missing_git))

                missing_w = []
                for w in verified.get("weights", []):
                    if not w.get("done"):
                        fname = w.get("filename") or w.get("dest") or "unknown"
                        actual_bytes = w.get("actual_bytes", 0)
                        actual_mb = actual_bytes / (1024 * 1024)
                        size_mb = w.get("size_mb")
                        if not w.get("exists"):
                            missing_w.append(f"{fname} (not found)")
                        elif size_mb is not None:
                            missing_w.append(f"{fname} ({actual_mb:.1f} MB / expected ~{size_mb} MB)")
                        else:
                            missing_w.append(f"{fname} ({actual_mb:.1f} MB)")
                if missing_w:
                    reasons.append("weights: " + ", ".join(missing_w))

                details = "; ".join(reasons) if reasons else "install steps"
                raise RuntimeError(f"Verification failed; still missing: {details}")
            self._emit(job, "done", 100, "Environment verified.", done=True)
            job.status = "done"
            job.finished_at = time.time()
            self._save_state(manifest.tool_id, verified)
        except asyncio.CancelledError:
            self._emit(job, "error", 0, "Installation cancelled.", done=True, error="cancelled")
            job.status = "cancelled"
            job.finished_at = time.time()
        except Exception as exc:
            self._emit(job, "error", 0, str(exc), done=True, error=str(exc))
            job.status = "error"
            job.error = str(exc)
            job.finished_at = time.time()
        finally:
            self._probe_cache.pop(manifest.tool_id, None)

    async def _install_python(self, job: InstallJob, manifest: Manifest, probe: Dict[str, Any]) -> None:
        packages = probe.get("missing_packages") or []
        if not packages:
            self._emit(job, "packages", 20, "Python modules already present.")
            return
        self._emit(
            job,
            "packages",
            10,
            f"Installing {len(packages)} missing package(s)...",
            log="pip install " + " ".join(packages),
        )
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--progress-bar",
            "off",
        ] + packages
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            **creation_kwargs(),
        )
        job.process = process
        line_count = 0
        assert process.stdout is not None
        while True:
            raw = await process.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip()
            if not line:
                continue
            line_count += 1
            percent = min(55, 10 + line_count // 8)
            self._emit(job, "packages", percent, log=line)
        code = await process.wait()
        job.process = None
        if code != 0:
            raise RuntimeError(f"pip install failed with exit code {code}")
        self._emit(job, "packages", 55, "Python modules installed.")

    async def _install_git(self, job: InstallJob, manifest: Manifest) -> None:
        import shutil

        repos = manifest.install.get("git") or []
        if not repos:
            self._emit(job, "git", 58, "No repositories required.")
            return
        for index, item in enumerate(repos):
            dest = self.settings.workspace / item["dest"]
            percent = 58 + int((index / max(1, len(repos))) * 10)
            if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
                self._emit(job, "git", percent, f"{dest.name} already present.")
                continue
            if dest.is_dir():
                shutil.rmtree(dest, ignore_errors=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._emit(job, "git", percent, f"Cloning {item['url']}...", log=f"git clone {item['url']} {dest}")
            process = await asyncio.create_subprocess_exec(
                "git",
                "clone",
                "--depth",
                "1",
                item["url"],
                str(dest),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                **creation_kwargs(),
            )
            job.process = process
            assert process.stdout is not None
            while True:
                raw = await process.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._emit(job, "git", percent, log=line)
            code = await process.wait()
            job.process = None
            if job.cancel_event.is_set() or code != 0:
                shutil.rmtree(dest, ignore_errors=True)
            if code != 0:
                raise RuntimeError(f"git clone failed with exit code {code}")
            self._emit(job, "git", percent + 2, f"{dest.name} ready.")
        self._emit(job, "git", 68, "Repositories verified.")

    @staticmethod
    def _weight_size_ok(dest: Path, size_mb: Any) -> bool:
        if not dest.is_file():
            return False
        actual = dest.stat().st_size
        if actual <= 1024:
            return False
        if size_mb:
            try:
                expected = float(size_mb) * 1024 * 1024
                return actual >= expected * 0.8
            except (TypeError, ValueError):
                pass
        return True

    async def _install_weights(self, job: InstallJob, manifest: Manifest) -> None:
        weights = manifest.install.get("weights") or []
        if not weights:
            self._emit(job, "weights", 72, "No model weights required.")
            return
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is not installed; add it to the manifest") from exc
        for index, item in enumerate(weights):
            if job.cancel_event.is_set():
                raise asyncio.CancelledError()
            dest = self.settings.workspace / item["dest"]
            percent = 72 + int((index / max(1, len(weights))) * 18)
            size_mb = item.get("size_mb")
            if self._weight_size_ok(dest, size_mb):
                self._emit(job, "weights", percent, f"{item['filename']} already cached.")
                continue
            if dest.is_file():
                self._emit(job, "weights", percent, f"Removing incomplete {item['filename']} before re-download...")
                dest.unlink(missing_ok=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            self._emit(
                job,
                "weights",
                percent,
                f"Downloading {item['filename']}...",
                log=f"hf_hub_download {item['repo_id']}/{item['filename']} -> {dest.parent}",
            )
            dl_task = asyncio.create_task(
                asyncio.to_thread(
                    hf_hub_download,
                    repo_id=item["repo_id"],
                    filename=item["filename"],
                    local_dir=str(dest.parent),
                )
            )
            tick = 0
            try:
                while not dl_task.done():
                    if job.cancel_event.is_set():
                        raise asyncio.CancelledError()
                    await asyncio.sleep(2.0)
                    tick += 1
                    if not dl_task.done() and tick % 3 == 0:
                        self._emit(
                            job,
                            "weights",
                            min(90, percent + min(12, tick // 3)),
                            f"Still downloading {item['filename']} ({tick * 2}s elapsed)...",
                        )
                downloaded = await dl_task
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise RuntimeError(f"weight download failed: {exc}") from exc
            downloaded_path = Path(downloaded)
            if downloaded_path.resolve() != dest.resolve() and downloaded_path.is_file():
                import shutil

                shutil.copy2(downloaded_path, dest)
            self._emit(job, "weights", percent + 3, f"{item['filename']} ready.")
        self._emit(job, "weights", 92, "Model weights verified.")

    # ------------------------------------------------------------------
    def _emit(
        self,
        job: InstallJob,
        phase: str,
        percent: int,
        message: str = "",
        log: str = "",
        done: bool = False,
        error: Optional[str] = None,
    ) -> None:
        event = {
            "seq": len(job.events) + 1,
            "ts": time.time(),
            "tool_id": job.tool_id,
            "phase": phase,
            "percent": max(0, min(100, int(percent))),
            "message": message or "",
            "log": log or "",
            "done": bool(done),
            "error": error,
        }
        job.events.append(event)
        if len(job.events) > 5000:
            del job.events[:1000]
        try:
            with open(job.log_path, "a", encoding="utf-8") as handle:
                if message:
                    handle.write(f"[{phase}] {message}\n")
                if log:
                    handle.write(log + "\n")
                handle.flush()
        except Exception:
            pass

    async def stream(self, tool_id: str, after: int = 0) -> AsyncGenerator[Dict[str, Any], None]:
        job = self._jobs.get(tool_id)
        if job is None:
            yield {
                "seq": 0,
                "ts": time.time(),
                "tool_id": tool_id,
                "phase": "error",
                "percent": 0,
                "message": "No install job has been started.",
                "log": "",
                "done": True,
                "error": "not_started",
            }
            return
        sent = max(0, int(after))
        while True:
            while sent < len(job.events):
                event = job.events[sent]
                sent += 1
                yield event
            if job.status in ("done", "error", "cancelled"):
                break
            await asyncio.sleep(0.2)

    def _save_state(self, tool_id: str, probe: Dict[str, Any]) -> None:
        path = self.settings.install_state_file
        data: Dict[str, Any] = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data[tool_id] = {
            "ready": probe.get("ready", False),
            "checked_at": probe.get("checked_at"),
            "updated_at": time.time(),
            "steps": probe.get("steps", []),
        }
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            pass
