"""DemiUrgos supervisor CLI.

Usage:
    python supervisor.py --port 8000
    python supervisor.py --port 8000 --tunnel
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, Sequence

from demiurgos.app import create_app
from demiurgos.config import VERSION, Settings
from demiurgos.console import print_banner, print_line


def main(argv: Optional[Sequence[str]] = None, *, default_lite: bool = True) -> int:
    parser = argparse.ArgumentParser(description="DemiUrgos Workstation Hub")
    parser.add_argument("--port", type=int, default=8000, help="Public supervisor port (default: 8000)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--tunnel", action="store_true", help="Supervise a Cloudflare Quick Tunnel")
    parser.add_argument("--cloudflared", type=str, default=None, help="Path to the cloudflared binary")
    parser.add_argument("--workspace", type=str, default=None, help="Workspace directory override")
    parser.add_argument("--manifests", type=str, default=None, help="Manifests directory override")
    parser.add_argument("--lite", action="store_true", default=default_lite, help="Run DemiUrgos-Lite (single T4 / Colab mode, default)")
    parser.add_argument("--full", action="store_true", help="Override to non-lite mode (temporarily retired / coming soon)")
    parser.add_argument("--log-level", type=str, default="info", help="uvicorn log level")
    parser.add_argument("--no-banner", action="store_true", help="Suppress the ASCII banner")
    args = parser.parse_args(argv)

    lite_mode = False if args.full else bool(args.lite)
    if lite_mode:
        os.environ["DEMIURGOS_LITE"] = "1"
    else:
        os.environ["DEMIURGOS_LITE"] = "0"

    settings = Settings.from_env(lite=lite_mode)
    settings.host = args.host
    settings.port = args.port
    settings.tunnel_enabled = bool(args.tunnel)
    settings.cloudflared_binary = args.cloudflared
    if args.workspace:
        settings.workspace = Path(args.workspace).expanduser()
    if args.manifests:
        settings.manifests_dir = Path(args.manifests).expanduser()
    settings.ensure_dirs()

    if not args.no_banner:
        title = "DemiUrgos-Lite Workstation Hub" if settings.lite else "DemiUrgos Workstation Hub"
        subtitle = (
            f"Single-T4 Colab supervisor | bind {args.host}:{args.port}"
            if settings.lite
            else f"AIO single-notebook supervisor | bind {args.host}:{args.port}"
        )
        print_banner(title, subtitle)
        print_line("version", VERSION)
        print_line("mode", f"lite ({settings.environment})" if settings.lite else f"full ({settings.environment})")
        print_line("manifests", str(settings.manifests_dir))
        print_line("workspace", str(settings.workspace))
        print_line("tunnel", "enabled" if settings.tunnel_enabled else "disabled")
        print_line("cloudflared", settings.cloudflared_binary or "auto-detect")

    app = create_app(settings)
    import uvicorn

    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=args.log_level,
        timeout_keep_alive=75,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[DemiUrgos] interrupted; slot and tunnel are stopped by lifespan shutdown.")
        raise SystemExit(0)
