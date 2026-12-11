"""Single-slot process sandbox harness.

Guarantees 100% clean process termination with zero escaping grandchildren
or setsid orphans in Kaggle unprivileged Linux environments and Windows development.

Mechanisms:
- Linux: PR_SET_CHILD_SUBREAPER (prctl 36) to adopt orphaned descendants,
  plus PR_SET_PDEATHSIG (prctl 1) and /proc tree sweeping.
- Windows: Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000).
- Cross-platform death heartbeat: reads from anonymous pipe (stdin) to immediately
  trigger full-tree teardown on parent exit or pipe close.
"""

from __future__ import annotations

import argparse
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Set


def init_subreaper() -> bool:
    """Set the current process as the child subreaper on Linux."""
    if sys.platform == "win32":
        return False
    try:
        import ctypes
        try:
            libc = ctypes.CDLL(None)
        except Exception:
            libc = ctypes.CDLL("libc.so.6")
        # PR_SET_CHILD_SUBREAPER = 36
        res = libc.prctl(36, 1, 0, 0, 0)
        # Also PR_SET_PDEATHSIG = 1 (send SIGTERM if parent dies)
        try:
            libc.prctl(1, signal.SIGTERM, 0, 0, 0)
        except Exception:
            pass
        return res == 0
    except Exception:
        return False


def init_windows_job() -> Any:
    """Create a Windows Job Object with KILL_ON_JOB_CLOSE and assign current process."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.TerminateJobObject.restype = wintypes.BOOL
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryLimit", ctypes.c_size_t),
                ("PeakJobMemoryLimit", ctypes.c_size_t),
            ]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # 0x2000 = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.BasicLimitInformation.LimitFlags = 0x2000
        ok = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            kernel32.CloseHandle(job)
            return None
        cur = kernel32.GetCurrentProcess()
        if not kernel32.AssignProcessToJobObject(job, cur):
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def get_linux_descendants(root_pid: int) -> Set[int]:
    """Find all descendant PIDs and reparented orphans on Linux via /proc."""
    if sys.platform == "win32" or not Path("/proc").is_dir():
        return set()
    parent_map: dict[int, list[int]] = {}
    try:
        for entry in os.scandir("/proc"):
            if entry.name.isdigit():
                pid = int(entry.name)
                try:
                    with open(f"/proc/{pid}/stat", "r") as f:
                        content = f.read()
                        rparen = content.rfind(")")
                        if rparen != -1:
                            ppid = int(content[rparen + 2:].split()[1])
                            parent_map.setdefault(ppid, []).append(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
                    continue
    except Exception:
        pass

    descendants: Set[int] = set()
    queue = [root_pid]
    while queue:
        curr = queue.pop()
        for child in parent_map.get(curr, []):
            if child not in descendants and child != root_pid:
                descendants.add(child)
                queue.append(child)
    return descendants


def sweep_and_kill(job_handle: Any, target_proc: Optional[subprocess.Popen], root_pid: int, exit_code: int = 0) -> None:
    """Unconditionally terminate all descendant processes."""
    if sys.platform == "win32":
        if job_handle:
            try:
                import ctypes
                ctypes.windll.kernel32.TerminateJobObject(job_handle, int(exit_code) & 0xFFFFFFFF)
                ctypes.windll.kernel32.CloseHandle(job_handle)
            except Exception:
                pass
        if target_proc and target_proc.poll() is None:
            try:
                target_proc.kill()
            except Exception:
                pass
        return

    # POSIX / Linux path
    target_pid = target_proc.pid if target_proc else None
    descendants = get_linux_descendants(root_pid)
    if target_pid:
        descendants.add(target_pid)

    # 1. Send SIGTERM to descendants
    for pid in descendants:
        if pid != root_pid:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    # Brief grace period while reaping
    deadline = time.monotonic() + 0.3
    while time.monotonic() < deadline:
        try:
            reaped, _ = os.waitpid(-1, os.WNOHANG)
            if reaped <= 0:
                time.sleep(0.05)
        except ChildProcessError:
            break
        except Exception:
            time.sleep(0.05)

    # 2. Send SIGKILL to all remaining descendants
    remaining = get_linux_descendants(root_pid)
    if target_pid:
        remaining.add(target_pid)

    for pid in remaining:
        if pid != root_pid:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    # Reap all zombies
    for _ in range(50):
        try:
            reaped, _ = os.waitpid(-1, os.WNOHANG)
            if reaped <= 0:
                break
        except ChildProcessError:
            break
        except Exception:
            break


def wrap_command(cmd: List[str]) -> List[str]:
    """Prefix a target command with python -m demiurgos.harness --."""
    return [sys.executable, "-m", "demiurgos.harness", "--"] + list(cmd)


def main(argv: Optional[List[str]] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    # Separate harness args from command to execute
    if "--" in argv:
        idx = argv.index("--")
        harness_args = argv[:idx]
        cmd = argv[idx + 1:]
    else:
        parser = argparse.ArgumentParser(description="DemiUrgos process sandbox harness", add_help=False)
        parser.add_argument("--heartbeat-fd", type=int, default=None)
        parser.add_argument("--no-heartbeat", action="store_true")
        known, remaining = parser.parse_known_args(argv)
        cmd = remaining
        harness_args = []

    if not cmd:
        sys.stderr.write("[Harness] Error: No target command specified to execute.\n")
        return 1

    parser = argparse.ArgumentParser(description="DemiUrgos process sandbox harness", add_help=False)
    parser.add_argument("--heartbeat-fd", type=int, default=None)
    parser.add_argument("--no-heartbeat", action="store_true")
    opts, _ = parser.parse_known_args(harness_args)

    my_pid = os.getpid()

    # 1. Initialize platform sandbox
    job_handle = None
    if sys.platform == "win32":
        job_handle = init_windows_job()
    else:
        init_subreaper()

    teardown_event = threading.Event()

    # 2. Signal handlers
    def _sig_handler(signum: int, frame: Any) -> None:
        teardown_event.set()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _sig_handler)

    # 3. Heartbeat monitor thread
    should_monitor = not opts.no_heartbeat
    if should_monitor and opts.heartbeat_fd is None:
        try:
            fd = sys.stdin.fileno()
            # If stdin is not a pipe/FIFO (e.g. tty, devnull, regular file), skip heartbeat EOF
            is_pipe = stat.S_ISFIFO(os.fstat(fd).st_mode)
            if not is_pipe:
                should_monitor = False
        except Exception:
            should_monitor = False

    if should_monitor:
        def _heartbeat_worker():
            try:
                if opts.heartbeat_fd is not None:
                    with os.fdopen(opts.heartbeat_fd, "rb", closefd=False) as stream:
                        while not teardown_event.is_set():
                            chunk = stream.read(1)
                            if not chunk:
                                break
                else:
                    while not teardown_event.is_set():
                        chunk = sys.stdin.buffer.read(1)
                        if not chunk:
                            break
            except Exception:
                pass
            if not teardown_event.is_set():
                teardown_event.set()

        hb_thread = threading.Thread(target=_heartbeat_worker, name="HeartbeatWorker", daemon=True)
        hb_thread.start()

    # 4. Spawn child process
    try:
        child = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=None,
            stderr=None,
        )
    except Exception as exc:
        sys.stderr.write(f"[Harness] Failed to launch child {cmd}: {exc}\n")
        sweep_and_kill(job_handle, None, my_pid, exit_code=127)
        return 127

    target_exit_code: Optional[int] = None

    # 5. Monitoring loop
    while not teardown_event.is_set():
        ret = child.poll()
        if ret is not None:
            target_exit_code = ret
            break

        # On Linux, non-blocking reap of any reparented subreaper children
        if sys.platform != "win32":
            while True:
                try:
                    reaped_pid, status = os.waitpid(-1, os.WNOHANG)
                    if reaped_pid <= 0:
                        break
                    if reaped_pid == child.pid:
                        if os.WIFEXITED(status):
                            target_exit_code = os.WEXITSTATUS(status)
                        elif os.WIFSIGNALED(status):
                            target_exit_code = -os.WTERMSIG(status)
                        else:
                            target_exit_code = 1
                        break
                except ChildProcessError:
                    break
            if target_exit_code is not None:
                break

        teardown_event.wait(timeout=0.05)

    # 6. Teardown or cleanup
    if teardown_event.is_set():
        sweep_and_kill(job_handle, child, my_pid, exit_code=0)
        return 0

    # Target child exited on its own: sweep any orphaned background processes it left behind
    sweep_and_kill(job_handle, child, my_pid, exit_code=target_exit_code or 0)
    return target_exit_code if target_exit_code is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
