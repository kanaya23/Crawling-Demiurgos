"""Process, port and log helpers used by the slot manager."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def wrap_with_harness(command: list[str]) -> list[str]:
    """Wrap command line to run inside the demiurgos sandbox harness."""
    from .harness import wrap_command
    return wrap_command(command)


def creation_kwargs() -> Dict[str, Any]:
    """Keyword args that put a child in its own process group."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


async def spawn_sandboxed_process(
    command: list[str],
    cwd: Optional[str | Path] = None,
    env: Optional[Dict[str, str]] = None,
    stdout: Any = None,
    stderr: Any = None,
    **extra_kwargs: Any,
) -> asyncio.subprocess.Process:
    """Spawn a command wrapped in the demiurgos harness with death heartbeat and process grouping."""
    wrapped = wrap_with_harness(command)
    kwargs = creation_kwargs()
    kwargs.update(extra_kwargs)

    run_env = dict(env if env is not None else os.environ)
    package_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = run_env.get("PYTHONPATH", "")
    if package_root not in existing_pp.split(os.pathsep):
        run_env["PYTHONPATH"] = f"{package_root}{os.pathsep}{existing_pp}" if existing_pp else package_root

    return await asyncio.create_subprocess_exec(
        *wrapped,
        cwd=str(cwd) if cwd is not None else None,
        env=run_env,
        stdout=stdout,
        stderr=stderr,
        stdin=asyncio.subprocess.PIPE,
        **kwargs,
    )


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            ctypes.windll.kernel32.CloseHandle(handle)
            return bool(ok) and exit_code.value == 259  # STILL_ACTIVE
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def port_is_free(port: int, host: str = "127.0.0.1") -> bool:
    if not port:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def find_free_port(preferred: int, start: int, end: int) -> int:
    if preferred and port_is_free(preferred):
        return int(preferred)
    for port in range(int(start), int(end) + 1):
        if port_is_free(port):
            return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def terminate_process_tree(proc: Optional[asyncio.subprocess.Process], timeout: float = 5.0) -> None:
    if proc is None:
        return
    pid = proc.pid
    if proc.returncode is not None:
        return

    # 1. Close stdin to trigger anonymous pipe death heartbeat in the harness
    if proc.stdin:
        try:
            proc.stdin.close()
        except Exception:
            pass

    if sys.platform == "win32":
        await asyncio.to_thread(
            subprocess.run,
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except Exception:
                pass
        # Verify termination
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and pid_alive(pid):
            await asyncio.sleep(0.05)
        return

    # POSIX: signal the whole session only if it has its own process group,
    # never signalling our own process group.
    own_pgid = os.getpgrp()
    try:
        target_pgid = os.getpgid(pid)
    except (ProcessLookupError, PermissionError, OSError):
        target_pgid = None

    try:
        if target_pgid and target_pgid != own_pgid:
            os.killpg(target_pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=min(timeout, 2.0))
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline and pid_alive(pid):
            await asyncio.sleep(0.05)
        return
    except asyncio.TimeoutError:
        pass
    try:
        if target_pgid and target_pgid != own_pgid:
            os.killpg(target_pgid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except Exception:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except asyncio.TimeoutError:
        pass

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and pid_alive(pid):
        await asyncio.sleep(0.05)


async def terminate_pid_tree(pid: Optional[int], timeout: float = 5.0) -> None:
    """Terminate a process tree we adopted but do not own as an asyncio Process."""
    if not pid or not pid_alive(pid):
        return
    if sys.platform == "win32":
        await asyncio.to_thread(
            subprocess.run,
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and pid_alive(pid):
            await asyncio.sleep(0.05)
        return

    # POSIX: find any known descendants via /proc to ensure setsid orphans are reached
    descendants: set[int] = set()
    try:
        from .harness import get_linux_descendants
        descendants = get_linux_descendants(pid)
    except Exception:
        pass

    own_pgid = os.getpgrp()
    try:
        target_pgid = os.getpgid(pid)
    except (ProcessLookupError, PermissionError, OSError):
        target_pgid = None

    try:
        if target_pgid and target_pgid != own_pgid:
            os.killpg(target_pgid, signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for d_pid in descendants:
        try:
            os.kill(d_pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    deadline = time.monotonic() + min(timeout, 2.0)
    while time.monotonic() < deadline:
        if not pid_alive(pid) and not any(pid_alive(p) for p in descendants):
            return
        await asyncio.sleep(0.05)

    try:
        if target_pgid and target_pgid != own_pgid:
            os.killpg(target_pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    for d_pid in descendants:
        try:
            os.kill(d_pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline and pid_alive(pid):
        await asyncio.sleep(0.05)


def tail_file(path: Path, lines: int = 80, max_bytes: int = 220_000) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            start = max(0, size - max_bytes)
            handle.seek(start)
            data = handle.read()
        text = data.decode("utf-8", errors="replace")
        split = text.splitlines()
        return "\n".join(split[-max(1, lines):])
    except Exception:
        return ""


def read_log_page(path: Path, offset: int = 0, limit: int = 200) -> Tuple[str, int, int]:
    """Return a byte-offset page from a log file plus the new offset and size."""
    if not path.exists():
        return "", 0, 0
    try:
        size = path.stat().st_size
        offset = max(0, min(int(offset), size))
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read(max(1, int(limit)) * 4096)
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        consumed = len(data)
        # If the page is larger than requested, keep the first `limit` lines.
        if len(lines) > limit:
            lines = lines[:limit]
            consumed = len("\n".join(lines).encode("utf-8")) + (1 if lines else 0)
        return "\n".join(lines), offset + consumed, size
    except Exception:
        return "", offset, 0


def human_mb(value: Optional[float]) -> str:
    if value is None:
        return "--"
    return f"{value:.0f} MB"


def process_commandline(pid: Optional[int]) -> str:
    """Best-effort command line, for diagnostics only."""
    if not pid:
        return ""
    try:
        if sys.platform == "win32":
            out = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            )
            return (out.stdout or "").strip()
        return Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\x00", b" ").decode(
            "utf-8", errors="replace"
        ).strip()
    except Exception:
        return ""
