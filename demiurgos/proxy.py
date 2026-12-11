"""Transparent reverse proxy for the active tool."""

from __future__ import annotations

import html
import time
from typing import Optional

import httpx
from fastapi import Request
from fastapi.responses import HTMLResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.datastructures import MutableHeaders

from .config import VERSION
from .slots import SlotManager

_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
_EXCLUDED_RESPONSE = {
    "content-encoding",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "upgrade",
}


def _shell(title: str, kicker: str, body: str, status: int = 200) -> HTMLResponse:
    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} // DemiUrgos</title>
  <link rel="stylesheet" href="/static/css/demiurgos.css">
</head>
<body class="proxy-page">
  <main class="proxy-page__card">
    <p class="label label-dim">{html.escape(kicker)}</p>
    <h1 class="display display--card">{html.escape(title)}</h1>
    {body}
    <div class="proxy-page__actions">
      <a class="btn btn--paper btn--compact" href="/#catalog" target="_top">RETURN TO INVENTORY</a>
      <a class="btn btn--ghost btn--compact" href="/#system" target="_top">SYSTEM STATUS</a>
    </div>
    <p class="label label-dim proxy-page__version">DEMIURGOS v{VERSION}</p>
  </main>
</body>
</html>"""
    return HTMLResponse(document, status_code=status, headers={"Cache-Control": "no-store"})


class ToolProxy:
    def __init__(self, slots: SlotManager):
        self.slots = slots
        self.client: Optional[httpx.AsyncClient] = None

    async def start(self) -> None:
        if self.client is None:
            self.client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=10.0, read=None, write=None, pool=10.0),
                follow_redirects=False,
                trust_env=False,
                limits=httpx.Limits(max_connections=50, max_keepalive_connections=0),
            )

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()
            self.client = None

    # ------------------------------------------------------------------
    async def handle(self, request: Request, subpath: str):
        snapshot = self.slots.snapshot()
        if snapshot["state"] == "ERROR":
            body = (
                "<p class=\"body\">The tool in the slot stopped answering. "
                "Its process may still be alive and holding VRAM.</p>"
                f"<pre class=\"proxy-page__log\">{html.escape(chr(10).join(snapshot.get('log_tail') or []))}</pre>"
            )
            return _shell("SLOT ERROR", "THE ACTIVE PROCESS FAILED", body, status=503)
        if snapshot["state"] != "RUNNING" or not snapshot.get("port"):
            body = (
                "<p class=\"body\">No tool currently occupies the GPU slot. "
                "All VRAM is free. Choose an instrument from the inventory and bind it.</p>"
            )
            return _shell("NO OCCUPANT", "SLOT STATUS // IDLE", body, status=200)

        if self.client is None:
            await self.start()

        port = int(snapshot["port"])
        target = f"http://127.0.0.1:{port}/{subpath.lstrip('/')}"
        if request.url.query:
            target += f"?{request.url.query}"

        headers = []
        for key, value in request.headers.items():
            if key.lower() in _HOP_HEADERS:
                continue
            headers.append((key, value))
        headers.append(("x-forwarded-host", request.headers.get("host", f"127.0.0.1:{port}")))
        headers.append(("x-forwarded-proto", request.url.scheme))
        headers.append(("x-demiurgos-slot", str(snapshot.get("tool_id") or "")))

        try:
            # Buffer request bodies so upstream servers get a normal
            # Content-Length request instead of an HTTP/1.1 chunked stream.
            # Tool uploads are already chunked by their frontends (15 MB).
            body = b""
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                body = await request.body()
            proxy_request = self.client.build_request(
                method=request.method,
                url=target,
                headers=headers,
                content=body if body else None,
            )
            proxy_response = await self.client.send(proxy_request, stream=True)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            body = (
                "<p class=\"body\">The proxy could not reach the active tool. "
                "Use the system status page to inspect the process and its log.</p>"
                f"<pre class=\"proxy-page__log\">{html.escape(repr(exc))}</pre>"
            )
            return _shell("PROXY UNREACHABLE", "THE ACTIVE PROCESS DID NOT ANSWER", body, status=502)

        response_headers = MutableHeaders()
        internal_origin = f"http://127.0.0.1:{port}"
        for key, value in proxy_response.headers.multi_items():
            if key.lower() in _EXCLUDED_RESPONSE or key.lower() == "content-type":
                continue
            if key.lower() == "location" and value.startswith(internal_origin):
                value = value[len(internal_origin):] or "/"
            response_headers.append(key, value)
        content_type = proxy_response.headers.get("content-type", "")
        # In a single-slot dynamic tenancy system, proxied tool assets must never
        # bleed across tool evictions and swaps.
        response_headers["cache-control"] = "no-cache, no-store, must-revalidate, max-age=0"
        response_headers["pragma"] = "no-cache"
        response_headers["expires"] = "0"
        is_sse = "text/event-stream" in content_type
        if is_sse:
            response_headers["cache-control"] = "no-cache, no-transform"
            response_headers["x-accel-buffering"] = "no"

        async def body_stream():
            try:
                chunk_size = 1024 if is_sse else None
                async for chunk in proxy_response.aiter_bytes(chunk_size=chunk_size):
                    yield chunk
            except (httpx.StreamError, Exception):
                pass

        return StreamingResponse(
            body_stream(),
            status_code=proxy_response.status_code,
            headers=response_headers,
            media_type=content_type or None,
            background=BackgroundTask(proxy_response.aclose),
        )


def now() -> float:
    return time.time()
