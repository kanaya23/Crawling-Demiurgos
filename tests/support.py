"""Shared test fixtures. No GPU and no network are required."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from demiurgos.config import Settings

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
FIXTURES = TESTS_DIR / "fixtures"


def make_settings(tmp: Path, *, tunnel_enabled: bool = False, cloudflared: Optional[str] = None) -> Settings:
    root = tmp / "root"
    (root / "tools").mkdir(parents=True, exist_ok=True)
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "workspace").mkdir(parents=True, exist_ok=True)
    (root / "workfolder").mkdir(parents=True, exist_ok=True)
    settings = Settings(
        root=root,
        static_dir=ROOT / "static",
        templates_dir=ROOT / "templates",
        manifests_dir=root / "manifests",
        workspace=root / "workspace",
        workfolder=root / "workfolder",
        host="127.0.0.1",
        port=18000,
        port_range=(18200, 18240),
        health_poll_interval=0.05,
        health_request_timeout=0.5,
        watchdog_interval=0.2,
        default_tool_timeout=6.0,
        vram_tolerance_mb=10**9,
        vram_release_timeout=0.2,
        tunnel_enabled=tunnel_enabled,
        cloudflared_binary=cloudflared,
        tunnel_probe_attempts=1,
        tunnel_probe_interval=0.1,
        tunnel_ready_timeout=5.0,
    )
    settings.ensure_dirs()
    return settings


def add_fake_tool(
    settings: Settings,
    tool_id: str = "fake-tool",
    *,
    preferred_port: int = 18210,
    extra_args: Optional[list] = None,
    missing_module: Optional[str] = None,
    ready_timeout: float = 6.0,
) -> Dict[str, Any]:
    tool_dir = settings.root / "tools" / tool_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURES / "fake_tool.py", tool_dir / "fake_tool.py")
    args = ["--port", "{port}"] + list(extra_args or [])
    manifest = {
        "schema": 2,
        "id": tool_id,
        "name": tool_id.replace("-", " ").title(),
        "version": "1.0.0",
        "category": "Test",
        "summary": "Fake tool for lifecycle tests",
        "description": "No GPU. Serves a health endpoint.",
        "badges": ["TEST"],
        "art": {"style": "classic", "columns": 70},
        "vram_gb": 1,
        "install": {
            "python_modules": ["json"] + ([missing_module] if missing_module else []),
            "pip_packages": [],
            "git": [],
            "weights": [],
        },
        "runtime": {
            "source_dir": f"tools/{tool_id}",
            "entrypoint": "fake_tool.py",
            "args": args,
            "preferred_port": preferred_port,
            "health_path": "/health",
            "ready_timeout_sec": ready_timeout,
            "pythonpath": [],
            "env": {},
            "preflight": [],
        },
    }
    path = settings.manifests_dir / f"{tool_id}.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


async def ready_probe(tool_id: str, force: bool = False) -> Dict[str, Any]:
    return {
        "ready": True,
        "tool_id": tool_id,
        "missing_modules": [],
        "missing_packages": [],
        "steps": [
            {"id": "python", "label": "Python modules", "done": True, "detail": "all present"},
            {"id": "git", "label": "Repositories", "done": True, "detail": "present"},
            {"id": "weights", "label": "Model weights", "done": True, "detail": "present"},
        ],
        "errors": [],
        "checked_at": 0,
    }


def cloudflared_wrapper(tmp: Path) -> Path:
    """Create a spawnable fake cloudflared and return its path."""
    if os.name == "nt":
        path = tmp / "fake-cloudflared.cmd"
        path.write_text(
            f'@echo off\r\n"{sys.executable}" "{FIXTURES / "fake_cloudflared.py"}" %*\r\n',
            encoding="utf-8",
        )
        return path
    path = tmp / "fake-cloudflared"
    path.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{FIXTURES / "fake_cloudflared.py"}" "$@"\n',
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path
