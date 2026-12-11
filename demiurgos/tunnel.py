"""Supervised Cloudflare Quick Tunnel.

The old launcher started cloudflared once, printed the first URL it saw, and
never checked it again. This manager waits for a public health response,
restarts dead processes, and records a state file the dashboard/notebook can
trust.
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import re
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

from .config import Settings
from .processes import pid_alive, terminate_process_tree

QUICK_TUNNEL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
PROTOCOL_ATTEMPTS: Tuple[Tuple[str, str], ...] = (
    ("http2", "4"),
    ("http2", "auto"),
    ("quic", "auto"),
)
BACKOFF = (2, 5, 10, 20, 30)


class TunnelManager:
    def __init__(self, settings: Settings, target_url: str):
        self.settings = settings
        self.target_url = target_url.rstrip("/")
        self.process: Optional[asyncio.subprocess.Process] = None
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._log_lines: Deque[str] = collections.deque(maxlen=200)
        self._state: Dict[str, Any] = {
            "status": "disabled" if not settings.tunnel_enabled else "stopped",
            "url": None,
            "pid": None,
            "protocol": None,
            "edge_ip_version": None,
            "restarts": 0,
            "error": None,
            "error_code": None,
            "dns_ok": None,
            "public_ok": None,
            "started_at": None,
            "updated_at": time.time(),
            "binary": None,
            "version": None,
            "target": self.target_url,
        }
        if self.enabled:
            self._append_log(f"Tunnel target: {self.target_url}")

        # Check if an existing live tunnel process is already running for this target
        state_path = self.settings.tunnel_state_path
        if state_path.exists():
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                pid = data.get("pid")
                if (
                    pid
                    and pid_alive(pid)
                    and data.get("status") == "live"
                    and data.get("url")
                    and data.get("target") == self.target_url
                    and self._is_cloudflared_pid(pid)
                ):
                    self._state.update(data)
                    self._append_log(f"Adopted live tunnel pid {pid} at {data.get('url')}")
            except Exception:
                pass

    @staticmethod
    def _is_cloudflared_pid(pid: Optional[int]) -> bool:
        if not pid:
            return False
        try:
            from .processes import process_commandline

            cmd = process_commandline(pid).lower()
            return "cloudflared" in cmd if cmd else True
        except Exception:
            return True

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.settings.tunnel_enabled)

    def snapshot(self) -> Dict[str, Any]:
        data = dict(self._state)
        data["log_tail"] = list(self._log_lines)[-80:]
        return data

    async def start(self) -> None:
        if not self.enabled:
            self._state["status"] = "disabled"
            self._write_state()
            return
        if self._task and not self._task.done():
            return

        state_path = self.settings.tunnel_state_path
        if state_path.exists():
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                pid = data.get("pid")
                if (
                    pid
                    and pid_alive(pid)
                    and data.get("status") == "live"
                    and data.get("url")
                    and data.get("target") == self.target_url
                    and self._is_cloudflared_pid(pid)
                ):
                    self._state.update(data)
                    self._append_log(f"Adopted running tunnel pid {pid} at {data.get('url')}")
                    self._stop_event.clear()
                    self._task = asyncio.create_task(self._monitor_adopted_loop(int(pid)))
                    return
            except Exception:
                pass

        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop())

    async def _monitor_adopted_loop(self, pid: int) -> None:
        """Watch an adopted cloudflared process and restart if it exits."""
        while not self._stop_event.is_set() and pid_alive(pid):
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                continue
        if self._stop_event.is_set():
            return
        self._append_log(f"Adopted tunnel pid {pid} exited; starting fresh tunnel.")
        self._state["pid"] = None
        self._state["status"] = "restarting"
        self._state["url"] = None
        self._write_state()
        await self._run_loop()

    async def stop(self) -> None:
        self._stop_event.set()
        if self.process is not None:
            await terminate_process_tree(self.process, timeout=5)
            self.process = None
        elif self._state.get("pid") and pid_alive(self._state.get("pid")):
            from .processes import terminate_pid_tree

            await terminate_pid_tree(self._state.get("pid"), timeout=5)
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        self._state["status"] = "stopped"
        self._state["pid"] = None
        self._write_state()

    async def restart(self) -> None:
        self._append_log("Manual tunnel restart requested.")
        await self.stop()
        await asyncio.sleep(0.5)
        await self.start()

    # ------------------------------------------------------------------
    def resolve_binary(self) -> Optional[str]:
        if self.settings.cloudflared_binary:
            explicit = Path(self.settings.cloudflared_binary)
            return str(explicit) if explicit.is_file() else None
        candidates = [
            shutil.which("cloudflared"),
            shutil.which("cloudflared.exe"),
            "/usr/local/bin/cloudflared",
            str(Path.home() / ".local" / "bin" / "cloudflared"),
            str(self.settings.workspace / "bin" / ("cloudflared.exe" if sys.platform == "win32" else "cloudflared")),
        ]
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return str(Path(candidate))
        return None

    def _version(self, binary: str) -> Optional[str]:
        try:
            import subprocess

            result = subprocess.run(
                [binary, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
                check=False,
            )
            return (result.stdout or "").strip().splitlines()[0] if result.stdout else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    async def _run_loop(self) -> None:
        binary = self.resolve_binary()
        if not binary:
            self._fail(
                "binary_missing",
                "cloudflared is not installed. The launcher installs it, or place it in workspace/bin.",
            )
            return
        version = self._version(binary)
        self._state["binary"] = binary
        self._state["version"] = version
        self._append_log(f"cloudflared: {binary} ({version or 'version unknown'})")
        self._write_state()

        attempt_index = 0
        while not self._stop_event.is_set():
            offset = attempt_index % len(PROTOCOL_ATTEMPTS)
            protocol_attempts = PROTOCOL_ATTEMPTS[offset:] + PROTOCOL_ATTEMPTS[:offset]
            attempt_index += 1
            last_error: Optional[str] = None
            last_code: Optional[str] = None
            connected = False
            for protocol, edge in protocol_attempts:
                if self._stop_event.is_set():
                    return
                ok, code, message = await self._attempt(binary, protocol, edge)
                if self._stop_event.is_set():
                    return
                if ok:
                    connected = True
                    break
                last_error, last_code = message, code
                self._state["restarts"] += 1
                self._append_log(f"Attempt {protocol}/{edge} failed: {message}")
                await asyncio.sleep(1)

            if connected:
                # _attempt has already set status=restarting after monitoring a
                # live tunnel that exited. Back off, then try the protocols again.
                self._state["restarts"] += 1
                self._write_state()
                delay = BACKOFF[min(self._state["restarts"], len(BACKOFF) - 1)]
                self._append_log(f"Tunnel dropped; restarting in {delay}s.")
            else:
                self._fail(last_code or "handshake_failed", last_error or "cloudflared could not connect.")
                delay = 30
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def _attempt(self, binary: str, protocol: str, edge: str) -> Tuple[bool, str, str]:
        self._state.update(
            {
                "status": "starting",
                "url": None,
                "protocol": protocol,
                "edge_ip_version": edge,
                "error": None,
                "error_code": None,
                "dns_ok": None,
                "public_ok": None,
                "started_at": time.time(),
                "updated_at": time.time(),
            }
        )
        self._write_state()
        command = [
            binary,
            "tunnel",
            "--url",
            self.target_url,
            "--no-autoupdate",
            "--protocol",
            protocol,
            "--loglevel",
            "info",
        ]
        if edge != "auto":
            command.extend(["--edge-ip-version", edge])
        self._append_log("$ " + " ".join(command))
        try:
            self.process = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except Exception as exc:
            return False, "spawn_failed", str(exc)
        self._state["pid"] = self.process.pid
        self._write_state()
        assert self.process.stdout is not None

        url: Optional[str] = None
        started = time.monotonic()
        while time.monotonic() - started < 35:
            if self.process.returncode is not None:
                return False, self._classify_exit(), self._tail_text() or f"cloudflared exited ({self.process.returncode})"
            try:
                raw = await asyncio.wait_for(self.process.stdout.readline(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if not raw:
                await asyncio.sleep(0.1)
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            self._append_log(line)
            match = QUICK_TUNNEL_RE.search(line)
            if match and not url:
                url = match.group(0)
                self._state["url"] = url
                self._append_log(f"Quick tunnel URL: {url}")
                self._write_state()
                break

        if not url:
            await terminate_process_tree(self.process, timeout=4)
            self.process = None
            return False, "no_url", self._tail_text() or "cloudflared did not publish a trycloudflare URL"

        # Wait for a public health response. This is the step the old launcher
        # never did, and the reason a dead URL could be shown as live.
        ok, dns_ok = await self._probe_public(url)
        self._state["dns_ok"] = dns_ok
        self._state["public_ok"] = ok
        if not ok:
            await terminate_process_tree(self.process, timeout=4)
            self.process = None
            return False, "unreachable", f"{url} did not answer /_demiurgos/api/health"

        self._state.update(
            {
                "status": "live",
                "url": url,
                "error": None,
                "error_code": None,
                "updated_at": time.time(),
            }
        )
        self._write_state()
        self._append_log(f"Tunnel live: {url}")

        # Monitor until the process exits; keep draining logs so the pipe does
        # not fill and the dashboard sees useful diagnostics.
        while self.process.returncode is None and not self._stop_event.is_set():
            try:
                raw = await asyncio.wait_for(self.process.stdout.readline(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if not raw:
                await asyncio.sleep(0.2)
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._append_log(line)
        if self._stop_event.is_set():
            await terminate_process_tree(self.process, timeout=4)
        code = self.process.returncode
        self.process = None
        self._state["pid"] = None
        self._state["status"] = "restarting"
        self._state["url"] = None
        self._state["error"] = f"cloudflared exited ({code})" if code is not None else None
        self._state["error_code"] = "process_exited"
        self._write_state()
        return True, "process_exited", self._state["error"] or "tunnel exited"

    async def _probe_public(self, url: str) -> Tuple[bool, bool]:
        """Wait for DNS and a 200 from the public health endpoint.

        Quick Tunnel DNS records are created asynchronously. The first record
        query often returns NXDOMAIN for several seconds; failing immediately
        (and killing cloudflared) guarantees a false negative.
        """
        host = re.sub(r"^https?://", "", url).split("/")[0]
        health_url = url.rstrip("/") + "/_demiurgos/api/health"
        dns_ok = False
        attempts = max(1, int(self.settings.tunnel_probe_attempts))
        for attempt in range(attempts):
            if not dns_ok:
                try:
                    await asyncio.to_thread(socket.getaddrinfo, host, 443)
                    dns_ok = True
                    self._append_log(f"DNS resolved {host} ({attempt + 1}/{attempts})")
                except Exception:
                    self._append_log(f"DNS not ready for {host} ({attempt + 1}/{attempts})")
            if dns_ok:
                status = await asyncio.to_thread(self._public_status_sync, health_url)
                if status == 200:
                    self._append_log(f"Public health OK ({attempt + 1}/{attempts})")
                    return True, True
                if status is not None:
                    self._append_log(f"Public health HTTP {status} ({attempt + 1}/{attempts})")
                else:
                    self._append_log(f"Public health attempt {attempt + 1} could not connect")
            await asyncio.sleep(self.settings.tunnel_probe_interval)
        return False, dns_ok

    @staticmethod
    def _public_status_sync(url: str) -> Optional[int]:
        """Use urllib's OS resolver for the public probe.

        anyio/httpx can use a different resolver path and has produced
        spurious NXDOMAIN results for freshly created Quick Tunnel hostnames
        on Windows. urllib uses the same socket resolver the manager already
        verified.
        """
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "DemiUrgos/2.0 tunnel-probe", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return int(response.status)
        except urllib.error.HTTPError as exc:
            return int(exc.code)
        except Exception:
            return None

    # ------------------------------------------------------------------
    def _classify_exit(self) -> str:
        tail = self._tail_text().lower()
        if "unknown flag" in tail or "flag provided but not defined" in tail:
            return "unsupported_flag"
        if "failed to request quick tunnel" in tail or "unauthorized" in tail:
            return "handshake_failed"
        if "no such host" in tail or "network is unreachable" in tail:
            return "network_unreachable"
        return "process_exited"

    def _tail_text(self) -> str:
        return "\n".join(list(self._log_lines)[-40:])

    def _append_log(self, line: str) -> None:
        self._log_lines.append(line)
        try:
            self.settings.tunnel_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.settings.tunnel_log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except Exception:
            pass

    def _fail(self, code: str, message: str) -> None:
        self._state.update(
            {
                "status": "error",
                "error": message,
                "error_code": code,
                "url": None,
                "public_ok": False,
                "updated_at": time.time(),
            }
        )
        self._append_log(f"Tunnel error [{code}]: {message}")
        self._write_state()

    def _write_state(self) -> None:
        self._state["updated_at"] = time.time()
        path = self.settings.tunnel_state_path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            pass
