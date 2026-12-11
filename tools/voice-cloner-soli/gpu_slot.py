"""Exclusive GPU Slot Coordinator with Evictable Colab Idle-Prevention Engine.

Guarantees single-slot mutual exclusion between application ML jobs and a background
idle-prevention compute worker (`workers/worker_gpu_idle.py`). When an app job requests
the GPU slot, the idle worker is immediately evicted before the job starts; once all
queued app jobs finish, the idle worker re-arms automatically (adapting its tensor
working set to any primed model still occupying VRAM).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

try:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from demiurgos.lease_client import hub_gpu_configure, hub_gpu_lease, hub_gpu_status
except Exception:  # pragma: no cover - standalone fallback without DemiUrgos package
    hub_gpu_lease = None  # type: ignore[assignment]
    hub_gpu_status = None  # type: ignore[assignment]
    hub_gpu_configure = None  # type: ignore[assignment]


def probe_gpu_metrics() -> dict[str, Any]:
    """Query live GPU name, SM utilization %, and VRAM usage via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                return {
                    "available": True,
                    "name": parts[0],
                    "gpu_util_pct": float(parts[1]),
                    "vram_used_mb": float(parts[2]),
                    "vram_free_mb": float(parts[3]),
                    "vram_total_mb": float(parts[4]),
                }
    except Exception:
        pass
    return {
        "available": False,
        "name": "CPU",
        "gpu_util_pct": 0.0,
        "vram_used_mb": 0.0,
        "vram_free_mb": 0.0,
        "vram_total_mb": 0.0,
    }


class GpuSlotManager:
    """Coordinates exclusive GPU slot access between app workers and the idle compute engine."""

    def __init__(
        self,
        worker_script: Path,
        venv_base: Path,
        *,
        enabled: bool = True,
        workload: str = "auto",
        duty: float = 0.45,
        burst_ms: int = 160,
        max_vram_mb: int = 96,
        rearm_delay_s: float = 0.8,
        evict_timeout_s: float = 1.5,
        allow_cpu_sim: bool = False,
    ) -> None:
        self.worker_script = Path(worker_script)
        self.venv_base = Path(venv_base)
        self.enabled = enabled
        self.paused = False
        self.workload = workload
        self.duty = max(0.15, min(0.85, float(duty)))
        self.burst_ms = max(40, min(400, int(burst_ms)))
        self.max_vram_mb = max(16, int(max_vram_mb))
        self.rearm_delay_s = max(0.1, float(rearm_delay_s))
        self.evict_timeout_s = max(0.2, float(evict_timeout_s))
        self.allow_cpu_sim = allow_cpu_sim

        self._lock = asyncio.Lock()
        self._waiters = 0
        self._state = "initializing" if enabled else "disabled"
        self._holder: Optional[str] = None
        self._cuda_python: Optional[str] = None
        self._has_gpu: bool = False

        self._idle_proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task[None]] = None
        self._rearm_task: Optional[asyncio.Task[None]] = None

        self.evictions_count = 0
        self.jobs_served = 0
        self.last_evict_ms = 0.0
        self.primed_vram_mb = 0.0
        self.last_telemetry: dict[str, Any] = {}

    def _resolve_cuda_python_sync(self) -> tuple[bool, Optional[str]]:
        """Find a Python interpreter with CUDA-enabled PyTorch available."""
        gpu_info = probe_gpu_metrics()
        if not gpu_info["available"] and not self.allow_cpu_sim:
            return False, None

        candidates = [sys.executable]
        for env_name in ("omnivoice", "sep", "speechsep", "seedvc", "chatterbox"):
            cand = self.venv_base / env_name / "bin" / "python"
            if cand.exists():
                candidates.append(str(cand))

        if self.allow_cpu_sim and not gpu_info["available"]:
            return True, sys.executable

        check_code = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
        for py in candidates:
            try:
                p = subprocess.run([py, "-c", check_code], capture_output=True, timeout=8)
                if p.returncode == 0:
                    return True, py
            except Exception:
                continue
        if self.allow_cpu_sim:
            return True, sys.executable
        return False, None

    async def start(self) -> None:
        """Probe CUDA availability and arm the idle GPU engine if enabled."""
        if not self.enabled:
            self._state = "disabled"
            return
        self._has_gpu, self._cuda_python = await asyncio.to_thread(self._resolve_cuda_python_sync)
        if not self._has_gpu or not self._cuda_python:
            self._state = "cpu_only"
            print("[gpu-slot] No CUDA PyTorch environment detected; running in CPU-only lock mode.", flush=True)
            return
        if not self.paused and not self._lock.locked() and self._waiters == 0:
            await self._spawn_idle_worker()

    async def stop(self) -> None:
        """Stop timers and terminate any running idle GPU worker cleanly."""
        self._cancel_rearm()
        await self._evict_idle_worker(count_eviction=False)
        if self.enabled:
            self._state = "stopped"

    def _cancel_rearm(self) -> None:
        if self._rearm_task and not self._rearm_task.done():
            self._rearm_task.cancel()
        self._rearm_task = None

    async def _spawn_idle_worker(self) -> None:
        if not self.enabled or self.paused or not self._has_gpu or not self._cuda_python:
            return
        if self._idle_proc and self._idle_proc.returncode is None:
            return
        if not self.worker_script.exists():
            self._state = "missing_worker"
            return

        cmd = [
            self._cuda_python,
            "-u",
            str(self.worker_script),
            "--workload",
            self.workload,
            "--duty",
            f"{self.duty:.2f}",
            "--burst-ms",
            str(self.burst_ms),
            "--max-vram-mb",
            str(self.max_vram_mb),
        ]
        if self.allow_cpu_sim:
            cmd.append("--allow-cpu-sim")

        self._idle_proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._state = "idle_computing"
        self._reader_task = asyncio.create_task(self._read_idle_stdout(self._idle_proc))
        gpu_info = await asyncio.to_thread(probe_gpu_metrics)
        self.primed_vram_mb = gpu_info.get("vram_used_mb", 0.0)
        print(
            f"[gpu-slot] Idle engine armed ({self.workload}, duty={int(self.duty * 100)}%, "
            f"primed_vram={self.primed_vram_mb:.0f} MB)",
            flush=True,
        )

    async def _read_idle_stdout(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode(errors="ignore").strip()
                if line.startswith("SLOT_TELEMETRY:"):
                    try:
                        self.last_telemetry = json.loads(line.split(":", 1)[1])
                    except Exception:
                        pass
        except asyncio.CancelledError:
            return
        except Exception:
            pass
        finally:
            rc = await proc.wait()
            # If worker exited unexpectedly while idle (not evicted or paused), handle gracefully
            if self._idle_proc is proc and self._state == "idle_computing":
                self._idle_proc = None
                if rc == 2 and not self.allow_cpu_sim:
                    self._state = "cpu_only"
                elif self.enabled and not self.paused and not self._lock.locked() and self._waiters == 0:
                    self._schedule_rearm(delay_s=3.0)

    async def _evict_idle_worker(self, count_eviction: bool = True) -> None:
        proc = self._idle_proc
        if proc is None or proc.returncode is not None:
            self._idle_proc = None
            return

        t0 = time.monotonic()
        self._state = "evicting"

        # Close stdin first so the pipe-EOF watcher triggers immediate fast exit
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()

        with contextlib.suppress(ProcessLookupError):
            proc.terminate()

        try:
            await asyncio.wait_for(proc.wait(), timeout=self.evict_timeout_s)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=1.0)

        if self._reader_task and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task

        self._idle_proc = None
        self._reader_task = None
        if count_eviction:
            self.evictions_count += 1
            self.last_evict_ms = round((time.monotonic() - t0) * 1000.0, 1)
            print(f"[gpu-slot] Evicted idle engine in {self.last_evict_ms:.1f} ms", flush=True)

    def _schedule_rearm(self, delay_s: Optional[float] = None) -> None:
        self._cancel_rearm()
        if not self.enabled or self.paused or not self._has_gpu:
            return
        delay = self.rearm_delay_s if delay_s is None else delay_s
        self._state = "cooldown"

        async def _delayed() -> None:
            try:
                await asyncio.sleep(delay)
                async with self._lock:
                    if not self.paused and self.enabled and self._waiters == 0:
                        await self._spawn_idle_worker()
            except asyncio.CancelledError:
                return

        self._rearm_task = asyncio.create_task(_delayed())

    @contextlib.asynccontextmanager
    async def acquire(self, holder_label: str) -> AsyncIterator[None]:
        """Acquire exclusive GPU slot, delegating to Hub Lease API when managed by DemiUrgos."""
        hub_url = os.environ.get("DEMIURGOS_HUB_URL", "").strip()
        if hub_url and hub_gpu_lease is not None:
            self._waiters += 1
            acquired = False
            try:
                async with self._lock:
                    self._waiters -= 1
                    acquired = True
                    self._state = "hub_leased"
                    self._holder = holder_label
                    tool_id = os.environ.get("DEMIURGOS_TOOL_ID", "voice-cloner-soli")
                    try:
                        async with hub_gpu_lease(holder_label, tool_id=tool_id, hub_url=hub_url):
                            yield
                    finally:
                        self._holder = None
                        self._state = "disabled" if not self.enabled else "idle"
                        self.jobs_served += 1
            except BaseException:
                if not acquired:
                    self._waiters = max(0, self._waiters - 1)
                raise
            return

        self._waiters += 1
        acquired = False
        try:
            async with self._lock:
                self._waiters -= 1
                acquired = True
                self._cancel_rearm()
                await self._evict_idle_worker(count_eviction=True)
                self._state = "app_active"
                self._holder = holder_label
                try:
                    yield
                finally:
                    self._holder = None
                    self.jobs_served += 1
                    if self._waiters == 0 and self.enabled and not self.paused and self._has_gpu:
                        self._schedule_rearm()
                    elif self._waiters > 0:
                        self._state = "handing_off"
                    elif self.paused:
                        self._state = "paused"
                    elif not self._has_gpu:
                        self._state = "cpu_only" if self.enabled else "disabled"
        except BaseException:
            if not acquired:
                self._waiters = max(0, self._waiters - 1)
            raise

    async def configure(
        self,
        *,
        paused: Optional[bool] = None,
        workload: Optional[str] = None,
        duty: Optional[float] = None,
    ) -> dict[str, Any]:
        """Update idle-engine settings or pause/resume without interrupting an active app job."""
        hub_url = os.environ.get("DEMIURGOS_HUB_URL", "").strip()
        if hub_url and hub_gpu_configure is not None:
            payload = {
                k: v
                for k, v in (("paused", paused), ("workload", workload), ("duty", duty))
                if v is not None
            }
            remote = await asyncio.to_thread(hub_gpu_configure, payload, hub_url)
            if remote is not None:
                return remote
        async with self._lock:
            restart_needed = False
            if workload is not None and workload in ("auto", "ml_spectral", "math_pde", "monte_carlo"):
                if workload != self.workload:
                    self.workload = workload
                    restart_needed = True
            if duty is not None:
                clamped = max(0.15, min(0.85, float(duty)))
                if abs(clamped - self.duty) > 1e-4:
                    self.duty = clamped
                    restart_needed = True
            if paused is not None:
                self.paused = bool(paused)

            if self.paused:
                self._cancel_rearm()
                await self._evict_idle_worker(count_eviction=False)
                self._state = "paused"
            elif self.enabled and self._has_gpu and self._waiters == 0:
                if restart_needed:
                    await self._evict_idle_worker(count_eviction=False)
                await self._spawn_idle_worker()
        return await self.status()

    def snapshot(self) -> dict[str, Any]:
        """Return lightweight synchronous slot state without spawning nvidia-smi."""
        return {
            "enabled": self.enabled,
            "paused": self.paused,
            "state": self._state,
            "holder": self._holder,
            "waiters": self._waiters,
            "has_gpu": self._has_gpu,
            "workload": self.workload,
            "duty": self.duty,
            "max_vram_mb": self.max_vram_mb,
            "primed_vram_mb": self.primed_vram_mb,
            "evictions_count": self.evictions_count,
            "jobs_served": self.jobs_served,
            "last_evict_ms": self.last_evict_ms,
            "worker_telemetry": self.last_telemetry,
        }

    async def status(self) -> dict[str, Any]:
        """Return full slot status merged with live nvidia-smi GPU telemetry."""
        hub_url = os.environ.get("DEMIURGOS_HUB_URL", "").strip()
        if hub_url and hub_gpu_status is not None:
            remote = await asyncio.to_thread(hub_gpu_status, hub_url)
            if remote is not None:
                return remote
        gpu = await asyncio.to_thread(probe_gpu_metrics)
        snap = self.snapshot()
        snap["gpu"] = gpu
        return snap
