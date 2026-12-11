"""DemiUrgos-Lite supervisor CLI (Single Tesla T4 / Colab edition).

Usage:
    python supervisor_lite.py --port 8000
    python supervisor_lite.py --port 8000 --tunnel
"""

from __future__ import annotations

from supervisor import main as supervisor_main


def main() -> int:
    return supervisor_main(default_lite=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[DemiUrgos-Lite] interrupted; slot and tunnel are stopped by lifespan shutdown.")
        raise SystemExit(0)
