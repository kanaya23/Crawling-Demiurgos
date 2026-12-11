"""Tiny HTTP tool used by the slot lifecycle tests. No GPU, no FastAPI."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


class Handler(http.server.BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str = "text/html") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            self._send(200, b'{"status":"ok","tool":"fake"}', "application/json")
        else:
            self._send(200, b"<html><body>FAKE TOOL</body></html>")
        self.log_message("GET %s", self.path)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("content-length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        self._send(200, json.dumps({"echo": body.decode("utf-8", errors="replace")}).encode(), "application/json")

    def log_message(self, fmt: str, *args) -> None:
        if os.environ.get("FAKE_TOOL_VERBOSE"):
            sys.stderr.write(f"[fake-tool] {fmt % args}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--unruly", action="store_true")
    parser.add_argument("--no-listen", action="store_true")
    parser.add_argument("--exit-after", type=float, default=0)
    args = parser.parse_args()

    pidfile = os.environ.get("FAKE_PIDFILE")
    if pidfile:
        Path(pidfile).write_text(str(os.getpid()), encoding="utf-8")

    if args.child:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        childfile = os.environ.get("FAKE_CHILD_PIDFILE")
        if childfile:
            Path(childfile).write_text(str(child.pid), encoding="utf-8")

    if args.unruly:
        unruly_pidfile = os.environ.get("FAKE_UNRULY_PIDFILE")
        if sys.platform == "win32":
            code = (
                "import os, sys, time; "
                f"pidfile = r'{unruly_pidfile}'; "
                "open(pidfile, 'w').write(str(os.getpid())) if pidfile else None; "
                "time.sleep(120)"
            )
            subprocess.Popen(
                [sys.executable, "-c", code],
                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            pid1 = os.fork()
            if pid1 == 0:
                os.setsid()
                pid2 = os.fork()
                if pid2 == 0:
                    if unruly_pidfile:
                        Path(unruly_pidfile).write_text(str(os.getpid()), encoding="utf-8")
                    while True:
                        time.sleep(1)
                else:
                    os._exit(0)

    if args.exit_after:
        def stop_later():
            time.sleep(args.exit_after)
            os._exit(2)

        import threading

        threading.Thread(target=stop_later, daemon=True).start()

    if args.no_listen:
        print("FAKE_TOOL_NOT_LISTENING", flush=True)
        time.sleep(120)
        return 0

    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"FAKE_TOOL_READY port={args.port} pid={os.getpid()}", flush=True)

    def stop(_signum, _frame):
        server.shutdown()
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, stop)
    except Exception:
        pass
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
