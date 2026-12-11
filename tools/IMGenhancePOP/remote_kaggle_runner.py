#!/usr/bin/env python3
"""
IMGenhancePOP: Remote Kaggle 2x T4 Orchestrator
==============================================
Manages cloud deployment to Kaggle Jupyter instances:
- Inspects remote hardware (2x Tesla T4 GPUs)
- Verifies and provisions HYPIR weights and dependencies
- Uploads images to remote container
- Dispatches tiled FP16/BF16 1-step restoration
- Downloads pristine lossless 4K results
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.parse
import urllib.request

PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from flight_recorder import FlightRecorder


class RemoteKaggleRunner:
    """
    Direct HTTP client for Kaggle Jupyter proxy server.
    Interacts with Jupyter REST API (contents, terminals, kernels).
    """

    def __init__(self, proxy_url: str):
        # Clean URL
        self.proxy_url = proxy_url.rstrip("/")
        if not self.proxy_url.endswith("/proxy"):
            if "/proxy" in self.proxy_url:
                self.proxy_url = self.proxy_url.split("/proxy")[0] + "/proxy"
        FlightRecorder.trace("RemoteKaggleRunner.__init__", "initialized", proxy_url=self.proxy_url)

    def _api_request(
        self,
        endpoint: str,
        method: str = "GET",
        data: Optional[Dict[str, Any]] = None,
        timeout: int = 60,
    ) -> Dict[str, Any]:
        """Dispatches an authenticated HTTP request to the Jupyter proxy API."""
        url = f"{self.proxy_url}/api/{endpoint.lstrip('/')}"
        headers = {
            "User-Agent": "IMGenhancePOP-Client/1.0",
            "Content-Type": "application/json",
        }
        body = json.dumps(data).encode("utf-8") if data is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method)

        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                raw = resp.read().decode("utf-8", errors="replace")
                latency_ms = (time.time() - t0) * 1000
                FlightRecorder.boundary(
                    choke_point="kaggle_jupyter_api",
                    direction="OUTBOUND",
                    target=url,
                    status=status,
                    latency_ms=latency_ms,
                    params={"endpoint": endpoint, "method": method},
                    raw_payload=raw[:500],
                )
                if raw:
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError:
                        return {"raw_text": raw}
                return {}
        except Exception as e:
            latency_ms = (time.time() - t0) * 1000
            FlightRecorder.boundary(
                choke_point="kaggle_jupyter_api",
                direction="OUTBOUND",
                target=url,
                status=500,
                latency_ms=latency_ms,
                params={"endpoint": endpoint, "method": method, "error": str(e)},
            )
            raise

    def check_status(self) -> Dict[str, Any]:
        """Checks remote Jupyter server status and kernel sessions."""
        return self._api_request("status")

    def upload_file(self, local_path: Path, remote_filename: str) -> None:
        """Uploads a local image file to /kaggle/working/input/."""
        with open(local_path, "rb") as f:
            b64_content = base64.b64encode(f.read()).decode("ascii")

        payload = {
            "content": b64_content,
            "format": "base64",
            "type": "file",
        }
        # Upload to input/ directory
        self._api_request(f"contents/input/{remote_filename}", method="PUT", data=payload)
        FlightRecorder.trace("upload_file", "success", local_path=str(local_path), remote=remote_filename)

    def download_file(self, remote_relative_path: str, local_dest: Path) -> Path:
        """Downloads a file from Kaggle Jupyter workspace to local destination."""
        resp = self._api_request(f"contents/{remote_relative_path}?content=1", method="GET")
        fmt = resp.get("format")
        content = resp.get("content")
        local_dest.parent.mkdir(parents=True, exist_ok=True)

        if fmt == "base64":
            data = base64.b64decode(content)
            with open(local_dest, "wb") as f:
                f.write(data)
        else:
            with open(local_dest, "w", encoding="utf-8") as f:
                f.write(content)

        FlightRecorder.trace("download_file", "success", remote=remote_relative_path, local=str(local_dest))
        return local_dest
