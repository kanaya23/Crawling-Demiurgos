"""Single-active-slot process supervisor.

The invariant is simple: one tool process may own the GPUs. Switching tools
terminates the previous process tree, verifies the port is free, waits for the
driver to reclaim VRAM, then starts the next process and proves it answers.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import httpx

from .config import Settings
from .gpu import GpuSampler
from .manifests import ManifestLoader
from .models import Manifest

if TYPE_CHECKING:
    from .gpu_idle_slot import GpuSlotManager
from .processes import (
    creation_kwargs,
    find_free_port,
    pid_alive,
    port_is_free,
    spawn_sandboxed_process,
    tail_file,
    terminate_pid_tree,
    terminate_process_tree,
)


class SlotError(RuntimeError):
    def __init__(self, code: str, message: str, log_tail: str = "", details: Optional[dict] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.log_tail = log_tail
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "message": self.message,
            "log_tail": self.log_tail,
            "details": self.details,
        }


class SlotNotInstalled(SlotError):
    def __init__(self, message: str, probe: dict):
        super().__init__("TOOL_NOT_INSTALLED", message, details=probe)


class SlotManager:
    def __init__(
        self,
        settings: Settings,
        loader: ManifestLoader,
        gpu: GpuSampler,
        probe_func: Callable[..., Any],
        gpu_guard: Optional["GpuSlotManager"] = None,
    ):
        self.settings = settings
        self.loader = loader
        self.gpu = gpu
        self.probe_func = probe_func
        self.gpu_guard = gpu_guard

        self.state: str = "IDLE"
        self.active_tool_id: Optional[str] = None
        self.active_process: Optional[asyncio.subprocess.Process] = None
        self.active_pid: Optional[int] = None
        self.active_port: Optional[int] = None
        self.generation: int = 0
        self.started_at: Optional[float] = None
        self.error: Optional[str] = None
        self.error_code: Optional[str] = None
        self.last_eviction: Optional[dict] = None
        self.log_path: Optional[Path] = None

        self._lock = asyncio.Lock()
        self._watchdog: Optional[asyncio.Task] = None
        self._health_failures = 0
        self._health_client = httpx.AsyncClient(timeout=settings.health_request_timeout, trust_env=False)
        self._load_state()

    # ------------------------------------------------------------------
    def _load_state(self) -> None:
        path = self.settings.slot_state_file
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.generation = int(data.get("generation") or 0)
        if data.get("state") == "RUNNING":
            self.state = "RUNNING"
            self.active_tool_id = data.get("tool_id")
            self.active_pid = data.get("pid")
            self.active_port = data.get("port")
            self.started_at = data.get("started_at")
            if self.active_tool_id:
                self.log_path = self.settings.tool_log_path(self.active_tool_id)
        elif data.get("state") in ("ERROR", "ACTIVATING", "EVICTING"):
            self.state = "IDLE"
            self.generation = max(self.generation, 1)

    def _save_state(self) -> None:
        self.settings.ensure_dirs()
        data = {
            "state": self.state,
            "tool_id": self.active_tool_id,
            "pid": self.active_pid,
            "port": self.active_port,
            "generation": self.generation,
            "started_at": self.started_at,
            "error": self.error,
            "error_code": self.error_code,
            "updated_at": time.time(),
        }
        path = self.settings.slot_state_file
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            pass

    # ------------------------------------------------------------------
    async def recover(self) -> None:
        """Adopt a live survivor or clean up a dead one after a restart."""
        if self.state != "RUNNING" or not self.active_tool_id or not self.active_port:
            await self._cleanup_stale()
            return
        manifest = self.loader.get(self.active_tool_id)
        if manifest is None or not pid_alive(self.active_pid):
            await self._cleanup_stale()
            return
        if await self._health(self.active_port, manifest.health_path):
            self.state = "RUNNING"
            self.error = None
            self.error_code = None
            self.log_path = self.settings.tool_log_path(manifest.tool_id)
            self._save_state()
            print(f"[DemiUrgos] Adopted running slot '{manifest.tool_id}' on :{self.active_port} (pid {self.active_pid})")
            return
        print(f"[DemiUrgos] Slot survivor pid {self.active_pid} is not healthy; terminating it.")
        await terminate_pid_tree(self.active_pid)
        await self._cleanup_stale()

    async def _cleanup_stale(self) -> None:
        stale_tool = self.active_tool_id
        if self.active_pid and pid_alive(self.active_pid):
            await terminate_pid_tree(self.active_pid)
        self.state = "IDLE"
        self.active_tool_id = None
        self.active_process = None
        self.active_pid = None
        self.active_port = None
        self.started_at = None
        self.error = None
        self.error_code = None
        self.generation = max(self.generation, 0)
        self._save_state()
        if self.gpu_guard is not None:
            await self.gpu_guard.force_release_for_tool(stale_tool)
            await self.gpu_guard.resume_after_slot()

    # ------------------------------------------------------------------
    async def activate(self, tool_id: str) -> Dict[str, Any]:
        manifest = self.loader.get(tool_id)
        if manifest is None:
            raise SlotError("TOOL_NOT_FOUND", f"Unknown tool '{tool_id}'")
        if not manifest.valid:
            raise SlotError("INVALID_MANIFEST", "; ".join(manifest.errors), details={"errors": manifest.errors})

        probe = await self.probe_func(tool_id, force=True)
        if not probe.get("ready"):
            raise SlotNotInstalled(
                f"{manifest.name} is not installed. Build its environment first.",
                probe,
            )

        async with self._lock:
            if self.state == "RUNNING" and self.active_tool_id == tool_id and self._process_alive():
                return self.snapshot()

            if self.state in ("ACTIVATING", "EVICTING"):
                raise SlotError("SLOT_BUSY", f"Slot is busy ({self.state}).")

            await self._evict_locked(reason="swap")
            self.state = "ACTIVATING"
            self.error = None
            self.error_code = None
            self._save_state()

            try:
                result = await self._spawn_locked(manifest)
            except SlotError as exc:
                self.state = "ERROR"
                self.active_tool_id = tool_id
                self.log_path = self.settings.tool_log_path(tool_id)
                self.error = exc.message
                self.error_code = exc.code
                self._save_state()
                raise
            except Exception as exc:
                self.state = "ERROR"
                self.active_tool_id = tool_id
                self.log_path = self.settings.tool_log_path(tool_id)
                self.error = str(exc)
                self.error_code = "ACTIVATION_FAILED"
                self._save_state()
                raise SlotError("ACTIVATION_FAILED", str(exc), self._read_log_tail()) from exc
            return result

    async def _spawn_locked(self, manifest: Manifest) -> Dict[str, Any]:
        if manifest.source_dir is None:
            raise SlotError("SOURCE_MISSING", "Tool source directory is unavailable.")
        entrypoint = manifest.entrypoint_path()
        if entrypoint is None or not entrypoint.is_file():
            raise SlotError("ENTRYPOINT_MISSING", f"Entrypoint not found: {entrypoint}")

        preferred = manifest.preferred_port or self.settings.port_range[0]
        port = find_free_port(preferred, *self.settings.port_range)
        self.settings.ensure_dirs()
        log_path = self.settings.tool_log_path(manifest.tool_id)
        self.log_path = log_path

        args = []
        for arg in manifest.runtime.get("args") or ["{port}"]:
            args.append(
                str(arg)
                .replace("{port}", str(port))
                .replace("{source_dir}", str(manifest.source_dir))
                .replace("{workspace_dir}", str(self.settings.workspace))
            )

        env = os.environ.copy()
        env["PORT"] = str(port)
        env["DEMIURGOS_WORKSPACE"] = str(self.settings.workspace)
        env["DEMIURGOS_WORKFOLDER"] = str(self.settings.workfolder)
        if self.settings.lite:
            env["DEMIURGOS_LITE"] = "1"
            env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES") or "0"
        else:
            env["KAGGLE_WORKING"] = env.get("KAGGLE_WORKING") or str(self.settings.workspace)
        env["PYTHONUNBUFFERED"] = "1"

        pythonpath: list[str] = []
        for template in manifest.runtime.get("pythonpath") or []:
            value = (
                str(template)
                .replace("{source_dir}", str(manifest.source_dir))
                .replace("{workspace_dir}", str(self.settings.workspace))
                .replace("{port}", str(port))
            )
            if value:
                pythonpath.append(value)
        pythonpath.extend([str(manifest.source_dir), str(self.settings.workspace), str(self.settings.root)])
        existing = env.get("PYTHONPATH", "")
        if existing:
            pythonpath.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)

        for key, template in (manifest.runtime.get("env") or {}).items():
            value = (
                str(template)
                .replace("{source_dir}", str(manifest.source_dir))
                .replace("{workspace_dir}", str(self.settings.workspace))
                .replace("{port}", str(port))
            )
            if key.endswith("PATH") and key in env and env[key]:
                env[key] = value + os.pathsep + env[key]
            else:
                env[key] = value

        # Unified Hub-API GPU Lease coordination: keep hub idle worker active until a job acquires a lease.
        env["DEMIURGOS_HUB_URL"] = f"http://127.0.0.1:{self.settings.port}"
        env["DEMIURGOS_TOOL_ID"] = manifest.tool_id
        env["STUDIO_GPU_SLOT"] = "0"

        await self._preflight(manifest, env, port)

        with open(log_path, "ab") as log_handle:
            log_handle.write(
                f"\n\n===== DemiUrgos slot activation {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode()
            )
            log_handle.flush()
            command = [sys.executable, str(entrypoint)] + args
            process = await spawn_sandboxed_process(
                command,
                cwd=manifest.source_dir,
                env=env,
                stdout=log_handle,
                stderr=asyncio.subprocess.STDOUT,
            )

        self.active_tool_id = manifest.tool_id
        self.active_process = process
        self.active_pid = process.pid
        self.active_port = port
        self.started_at = time.time()
        self._health_failures = 0
        self._save_state()
        print(f"[DemiUrgos] Spawned '{manifest.tool_id}' on :{port} (pid {process.pid})")

        deadline = time.monotonic() + manifest.ready_timeout
        while time.monotonic() < deadline:
            if process.returncode is not None:
                tail = self._read_log_tail()
                await self._evict_locked(reason="failed")
                raise SlotError(
                    "TOOL_EXITED",
                    f"{manifest.name} exited during startup (code {process.returncode}).",
                    tail,
                )
            if await self._health(port, manifest.health_path):
                self.state = "RUNNING"
                self.generation += 1
                self.error = None
                self.error_code = None
                self._save_state()
                return self.snapshot()
            await asyncio.sleep(self.settings.health_poll_interval)

        tail = self._read_log_tail()
        await self._evict_locked(reason="timeout")
        raise SlotError(
            "HEALTH_TIMEOUT",
            f"{manifest.name} did not answer on :{port} within {manifest.ready_timeout:.0f}s.",
            tail,
        )

    async def _preflight(self, manifest: Manifest, env: Dict[str, str], port: int) -> None:
        checks = manifest.runtime.get("preflight") or []
        for check in checks:
            if not isinstance(check, dict):
                continue
            kind = check.get("kind")
            if kind == "command":
                name = str(check.get("name") or "")
                from shutil import which

                if name and not which(name):
                    raise SlotError("PREFLIGHT_FAILED", f"Required command '{name}' is not installed.")
            elif kind == "module":
                name = str(check.get("name") or "")
                try:
                    import importlib.util

                    if importlib.util.find_spec(name) is None:
                        raise SlotError("PREFLIGHT_FAILED", f"Required Python module '{name}' is missing.")
                except SlotError:
                    raise
                except Exception:
                    raise SlotError("PREFLIGHT_FAILED", f"Could not probe Python module '{name}'.")
            elif kind == "cuda":
                # A cheap, isolated probe; only runs when the manifest asks for it.
                code = "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    code,
                    env=env,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                code_value = await process.wait()
                if code_value != 0:
                    raise SlotError("PREFLIGHT_FAILED", "CUDA is not available to this tool.")

    # ------------------------------------------------------------------
    async def evict(self) -> Dict[str, Any]:
        async with self._lock:
            return await self._evict_locked(reason="manual")

    async def _evict_locked(self, reason: str) -> Dict[str, Any]:
        if not self.active_tool_id and not self.active_pid and self.state == "IDLE":
            return {"status": "noop", "message": "No active tool to evict."}

        evicted = self.active_tool_id
        port = self.active_port
        self.state = "EVICTING"
        self._save_state()
        print(f"[DemiUrgos] Evicting '{evicted}' (pid {self.active_pid}, :{port}) reason={reason}")

        if self.active_process is not None:
            await terminate_process_tree(self.active_process)
        elif self.active_pid:
            await terminate_pid_tree(self.active_pid)

        if port:
            for _ in range(40):
                if port_is_free(port):
                    break
                await asyncio.sleep(0.1)

        guard_state = self.gpu_guard.snapshot().get("state") if self.gpu_guard is not None else None
        if guard_state == "idle_computing":
            vram = await self.gpu.snapshot(force=True)
            vram = {**vram, "released": True, "note": "Hub idle-GPU engine holds evictable VRAM"}
        else:
            vram = await self.gpu.wait_for_release(
                tolerance_mb=self.settings.vram_tolerance_mb,
                timeout=self.settings.vram_release_timeout,
            )
        self.last_eviction = {
            "tool_id": evicted,
            "port": port,
            "reason": reason,
            "vram": vram,
            "at": time.time(),
        }
        self.state = "IDLE"
        self.active_tool_id = None
        self.active_process = None
        self.active_pid = None
        self.active_port = None
        self.started_at = None
        self.error = None
        self.error_code = None
        self.generation += 1
        self._save_state()
        if self.gpu_guard is not None:
            await self.gpu_guard.force_release_for_tool(evicted)
            await self.gpu_guard.resume_after_slot()
        return {
            "status": "evicted",
            "tool_id": evicted,
            "port": port,
            "vram": vram,
            "generation": self.generation,
        }

    # ------------------------------------------------------------------
    async def _health(self, port: int, path: str) -> bool:
        url = f"http://127.0.0.1:{int(port)}{path or '/'}"
        try:
            response = await self._health_client.get(url)
            return response.status_code < 500
        except Exception:
            return False

    def _process_alive(self) -> bool:
        if self.active_process is not None:
            return self.active_process.returncode is None
        return pid_alive(self.active_pid)

    def _read_log_tail(self) -> str:
        if self.log_path and self.log_path.exists():
            return tail_file(self.log_path, lines=self.settings.log_tail_lines)
        return ""

    # ------------------------------------------------------------------
    def start_watchdog(self) -> None:
        if self._watchdog is None or self._watchdog.done():
            self._watchdog = asyncio.create_task(self._watchdog_loop())

    async def _watchdog_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.settings.watchdog_interval)
                if self.state != "RUNNING":
                    continue
                manifest = self.loader.get(self.active_tool_id or "")
                if manifest is None:
                    continue
                if not self._process_alive():
                    failed_tool = self.active_tool_id
                    self._fail("TOOL_EXITED", f"{manifest.name} exited unexpectedly.")
                    if self.gpu_guard is not None:
                        await self.gpu_guard.force_release_for_tool(failed_tool)
                    continue
                if not self.active_port:
                    continue
                if await self._health(self.active_port, manifest.health_path):
                    self._health_failures = 0
                    continue
                self._health_failures += 1
                if self._health_failures >= 3:
                    failed_tool = self.active_tool_id
                    self._fail(
                        "HEALTH_LOST",
                        f"{manifest.name} stopped answering on :{self.active_port}.",
                    )
                    if self.gpu_guard is not None:
                        await self.gpu_guard.force_release_for_tool(failed_tool)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                print(f"[DemiUrgos] Watchdog error: {exc}")

    def _fail(self, code: str, message: str) -> None:
        if self.state != "RUNNING":
            return
        self.state = "ERROR"
        self.error = message
        self.error_code = code
        self._save_state()
        print(f"[DemiUrgos] Slot error: {code} - {message}")

    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        manifest = self.loader.get(self.active_tool_id) if self.active_tool_id else None
        return {
            "state": self.state,
            "tool_id": self.active_tool_id,
            "tool_name": manifest.name if manifest else None,
            "port": self.active_port,
            "pid": self.active_pid,
            "generation": self.generation,
            "started_at": self.started_at,
            "uptime_sec": round(time.time() - self.started_at, 1) if self.started_at else None,
            "healthy": self.state == "RUNNING" and self._process_alive(),
            "error": self.error,
            "error_code": self.error_code,
            "log_tail": (self._read_log_tail().splitlines()[-40:] if self.state in ("ERROR", "RUNNING") else []),
            "last_eviction": self.last_eviction,
        }

    async def shutdown(self) -> None:
        if self._watchdog:
            self._watchdog.cancel()
            try:
                await self._watchdog
            except (asyncio.CancelledError, Exception):
                pass
            self._watchdog = None
        await self.evict()
        await self._health_client.aclose()
