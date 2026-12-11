"""Unified Hub-API GPU lease client for DemiUrgos instruments."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from typing import Any, AsyncIterator, Iterator, Optional


def _post_json(url: str, payload: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _resolve_hub_url(hub_url: Optional[str] = None) -> str:
    raw = hub_url if hub_url is not None else os.environ.get("DEMIURGOS_HUB_URL", "")
    return raw.strip().rstrip("/")


def _resolve_tool_id(tool_id: Optional[str] = None) -> Optional[str]:
    if tool_id is not None:
        return tool_id
    env_tool = os.environ.get("DEMIURGOS_TOOL_ID", "").strip()
    return env_tool or None


@contextlib.contextmanager
def hub_gpu_lease_sync(
    holder: str,
    *,
    tool_id: Optional[str] = None,
    ttl_sec: float = 600.0,
    wait_timeout_sec: float = 120.0,
    hub_url: Optional[str] = None,
) -> Iterator[Optional[str]]:
    """Acquire an exclusive Hub GPU lease around synchronous inference blocks."""
    base = _resolve_hub_url(hub_url)
    if not base:
        yield None
        return

    resolved_tool = _resolve_tool_id(tool_id)
    lease_id: Optional[str] = None
    try:
        res = _post_json(
            f"{base}/_demiurgos/api/gpu-lease/acquire",
            {
                "holder": holder,
                "tool_id": resolved_tool,
                "ttl_sec": float(ttl_sec),
                "wait_timeout_sec": float(wait_timeout_sec),
            },
            timeout=max(10.0, float(wait_timeout_sec) + 10.0),
        )
        lease_id = res.get("lease_id") if res.get("ok") else None
    except Exception as exc:
        print(f"[gpu-lease] Hub acquire unreachable/failed ({exc}); continuing without lease.", file=sys.stderr, flush=True)
        yield None
        return

    if not lease_id:
        yield None
        return

    stop_evt = threading.Event()
    interval = max(1.0, min(float(ttl_sec) / 3.0, 60.0))

    def _heartbeat_loop() -> None:
        while not stop_evt.wait(interval):
            try:
                _post_json(
                    f"{base}/_demiurgos/api/gpu-lease/heartbeat",
                    {"lease_id": lease_id, "extend_sec": float(ttl_sec)},
                    timeout=5.0,
                )
            except Exception:
                pass

    hb_thread = threading.Thread(target=_heartbeat_loop, name="demiurgos-lease-hb", daemon=True)
    hb_thread.start()
    try:
        yield lease_id
    finally:
        stop_evt.set()
        hb_thread.join(timeout=1.0)
        with contextlib.suppress(Exception):
            _post_json(
                f"{base}/_demiurgos/api/gpu-lease/release",
                {"lease_id": lease_id},
                timeout=5.0,
            )


@contextlib.asynccontextmanager
async def hub_gpu_lease(
    holder: str,
    *,
    tool_id: Optional[str] = None,
    ttl_sec: float = 600.0,
    wait_timeout_sec: float = 120.0,
    hub_url: Optional[str] = None,
) -> AsyncIterator[Optional[str]]:
    """Acquire an exclusive Hub GPU lease around async inference blocks."""
    base = _resolve_hub_url(hub_url)
    if not base:
        yield None
        return

    resolved_tool = _resolve_tool_id(tool_id)
    lease_id: Optional[str] = None
    try:
        res = await asyncio.to_thread(
            _post_json,
            f"{base}/_demiurgos/api/gpu-lease/acquire",
            {
                "holder": holder,
                "tool_id": resolved_tool,
                "ttl_sec": float(ttl_sec),
                "wait_timeout_sec": float(wait_timeout_sec),
            },
            max(10.0, float(wait_timeout_sec) + 10.0),
        )
        lease_id = res.get("lease_id") if res.get("ok") else None
    except Exception as exc:
        print(f"[gpu-lease] Hub acquire unreachable/failed ({exc}); continuing without lease.", file=sys.stderr, flush=True)
        yield None
        return

    if not lease_id:
        yield None
        return

    interval = max(1.0, min(float(ttl_sec) / 3.0, 60.0))

    async def _heartbeat_loop() -> None:
        try:
            while True:
                await asyncio.sleep(interval)
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        _post_json,
                        f"{base}/_demiurgos/api/gpu-lease/heartbeat",
                        {"lease_id": lease_id, "extend_sec": float(ttl_sec)},
                        5.0,
                    )
        except asyncio.CancelledError:
            return

    hb_task = asyncio.create_task(_heartbeat_loop())
    try:
        yield lease_id
    finally:
        hb_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await hb_task
        with contextlib.suppress(Exception):
            await asyncio.to_thread(
                _post_json,
                f"{base}/_demiurgos/api/gpu-lease/release",
                {"lease_id": lease_id},
                5.0,
            )


def hub_gpu_status(hub_url: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Fetch current Hub GPU guard status if running under DemiUrgos."""
    base = _resolve_hub_url(hub_url)
    if not base:
        return None
    try:
        return _get_json(f"{base}/_demiurgos/api/gpu-slot", timeout=4.0)
    except Exception:
        return None


def hub_gpu_configure(payload: dict[str, Any], hub_url: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Forward idle-engine configuration changes to the DemiUrgos Hub."""
    base = _resolve_hub_url(hub_url)
    if not base:
        return None
    try:
        return _post_json(f"{base}/_demiurgos/api/gpu-slot/config", payload, timeout=6.0)
    except Exception:
        return None
