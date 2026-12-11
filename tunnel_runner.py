"""Standalone tunnel runner for debugging.

The supervisor owns the tunnel when started with ``--tunnel``; this CLI is for
running/inspecting the same manager without the dashboard.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from demiurgos.config import Settings
from demiurgos.tunnel import TunnelManager


async def _run(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    settings.tunnel_enabled = True
    settings.cloudflared_binary = args.cloudflared
    if args.state:
        settings.tunnel_state_file = Path(args.state).expanduser()
    settings.ensure_dirs()
    tunnel = TunnelManager(settings, args.target)
    await tunnel.start()
    last = None
    try:
        while True:
            snapshot = tunnel.snapshot()
            marker = (snapshot["status"], snapshot["url"])
            if marker != last:
                print(json.dumps({k: snapshot[k] for k in ("status", "url", "pid", "protocol", "error", "error_code")}, indent=2))
                last = marker
            if args.once and snapshot["status"] in ("live", "error"):
                return 0 if snapshot["status"] == "live" else 2
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        await tunnel.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="DemiUrgos Cloudflare tunnel runner")
    parser.add_argument("--target", default="http://127.0.0.1:8000")
    parser.add_argument("--state", default=None)
    parser.add_argument("--cloudflared", default=None)
    parser.add_argument("--once", action="store_true", help="Exit after reaching live or error")
    args = parser.parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
