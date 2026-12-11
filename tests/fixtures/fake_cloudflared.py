"""Fake cloudflared used by tunnel tests.

The test creates a .cmd wrapper on Windows (or a shell script on POSIX) so the
manager can spawn it like the real binary.
"""

from __future__ import annotations

import os
import sys
import time


def main() -> int:
    args = sys.argv[1:]
    if "--version" in args or "version" in args:
        print("fake-cloudflared 0.0.0")
        return 0
    if os.environ.get("FAKE_CLOUDFLARED_FAIL"):
        print("failed to request quick Tunnel: simulated failure", file=sys.stderr, flush=True)
        return 1
    if os.environ.get("FAKE_CLOUDFLARED_NO_URL"):
        print("starting tunnel without a URL", flush=True)
        time.sleep(120)
        return 0
    print("INF Requesting new quick Tunnel on trycloudflare.com...", flush=True)
    print("INF |  https://fake-tunnel.trycloudflare.com  |", flush=True)
    print("INF Registered tunnel connection connIndex=0", flush=True)
    time.sleep(120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
