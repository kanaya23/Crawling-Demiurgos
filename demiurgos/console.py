"""Console presentation. The spider stays on the command line too."""

from __future__ import annotations

import sys
from pathlib import Path

from .config import ROOT

_RESET = "\x1b[0m"
_DIM = "\x1b[2m"
_BLUE = "\x1b[38;5;63m"
_PAPER = "\x1b[97m"


def _enable_windows_vt() -> None:
    if sys.platform != "win32":
        return
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def print_banner(title: str = "DemiUrgos Workstation Hub", subtitle: str = "") -> None:
    _enable_windows_vt()
    art_path = ROOT / "static" / "art" / "ascii" / "math_circuit_70w.txt"
    try:
        art = art_path.read_text(encoding="utf-8")
    except Exception:
        art = ""
    if art:
        print(f"{_DIM}{_BLUE}{art}{_RESET}")
    print(f"{_PAPER}╭─────────────────────────────────────────────────────╮{_RESET}")
    print(f"{_PAPER}│ {title:<51} │{_RESET}")
    if subtitle:
        print(f"{_PAPER}│ {subtitle:<51} │{_RESET}")
    print(f"{_PAPER}╰─────────────────────────────────────────────────────╯{_RESET}")


def print_line(label: str, value: str) -> None:
    print(f"{_DIM}{label:<16}{_RESET}{value}")
