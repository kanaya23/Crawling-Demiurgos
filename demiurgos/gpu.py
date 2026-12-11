"""Truthful NVIDIA telemetry.

There is deliberately no simulated fallback: a dashboard that fabricates GPU
numbers is worse than one that says the driver is unavailable.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional


class GpuSampler:
    def __init__(self, cache_ttl: float = 1.5):
        self.cache_ttl = cache_ttl
        self._cached: Optional[Dict[str, Any]] = None
        self._cached_at = 0.0
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------
    async def snapshot(self, force: bool = False) -> Dict[str, Any]:
        async with self._lock:
            now = time.monotonic()
            if not force and self._cached is not None and (now - self._cached_at) < self.cache_ttl:
                return self._cached
            data = await asyncio.to_thread(self._query_sync)
            self._cached = data
            self._cached_at = time.monotonic()
            return data

    # ------------------------------------------------------------------
    @staticmethod
    def _query_sync() -> Dict[str, Any]:
        binary = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
        if not binary:
            return {
                "source": "unavailable",
                "available": False,
                "devices": [],
                "error": "nvidia-smi not found in PATH",
                "checked_at": time.time(),
            }
        cmd = [
            binary,
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
                check=True,
            )
        except Exception as exc:  # driver missing, permission, timeout
            return {
                "source": "error",
                "available": False,
                "devices": [],
                "error": str(exc),
                "checked_at": time.time(),
            }

        devices: List[Dict[str, Any]] = []
        for line in result.stdout.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 6:
                continue
            try:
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
            except (TypeError, ValueError):
                continue
        if not devices:
            return {
                "source": "error",
                "available": False,
                "devices": [],
                "error": "nvidia-smi returned no parseable devices",
                "checked_at": time.time(),
            }
        return {
            "source": "nvidia-smi",
            "available": True,
            "devices": devices,
            "error": None,
            "checked_at": time.time(),
        }

    # ------------------------------------------------------------------
    async def wait_for_release(
        self,
        tolerance_mb: float = 512.0,
        timeout: float = 15.0,
        interval: float = 0.5,
    ) -> Dict[str, Any]:
        """Wait until aggregate VRAM is at or below ``tolerance_mb``.

        Returns a truthful result; ``verified`` is false when nvidia-smi is
        unavailable, in which case the caller must not claim VRAM was freed.
        """
        start = time.monotonic()
        last: Dict[str, Any] = {}
        while (time.monotonic() - start) <= timeout:
            snap = await self.snapshot(force=True)
            last = snap
            if not snap.get("available"):
                return {"verified": False, "freed_mb": None, "reason": snap.get("error")}
            used = sum(float(device["vram_used_mb"]) for device in snap["devices"])
            if used <= tolerance_mb:
                return {"verified": True, "freed_mb": used, "waited_sec": round(time.monotonic() - start, 2)}
            await asyncio.sleep(interval)
        used = None
        if last.get("devices"):
            used = sum(float(device["vram_used_mb"]) for device in last["devices"])
        return {
            "verified": False,
            "freed_mb": used,
            "reason": f"VRAM did not fall below {tolerance_mb:.0f} MB within {timeout:.0f}s",
        }
