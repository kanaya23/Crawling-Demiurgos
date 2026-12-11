"""Runtime configuration for the DemiUrgos hub.

Everything that used to be hardcoded in supervisor.py/slot_manager.py lives
here, with environment overrides so the same code runs locally and on Kaggle.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

VERSION = "2.0.0"
ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
TEMPLATES_DIR = ROOT / "templates"
MANIFESTS_DIR = ROOT / "manifests"


def _is_colab() -> bool:
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    return Path("/content").exists() and not Path("/kaggle/working").exists()


def _default_lite() -> bool:
    raw = os.environ.get("DEMIURGOS_LITE", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def _default_workspace() -> Path:
    explicit = os.environ.get("DEMIURGOS_WORKSPACE")
    if explicit:
        return Path(explicit).expanduser()
    kaggle = os.environ.get("KAGGLE_WORKING")
    if kaggle:
        return Path(kaggle)
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working")
    if _is_colab():
        return Path("/content/demiurgos_workspace")
    return ROOT / "workspace"


def _default_workfolder() -> Path:
    explicit = os.environ.get("DEMIURGOS_WORKFOLDER")
    if explicit:
        return Path(explicit).expanduser()
    if _is_colab():
        return Path("/content/Workfolder")
    return Path.home() / "tmp" / "Workfolder"


def _default_manifests_dir(lite: bool = False) -> Path:
    explicit = os.environ.get("DEMIURGOS_MANIFESTS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    if lite and (ROOT / "manifests_lite").is_dir():
        return ROOT / "manifests_lite"
    return MANIFESTS_DIR


@dataclass
class Settings:
    root: Path = ROOT
    static_dir: Path = STATIC_DIR
    templates_dir: Path = TEMPLATES_DIR
    manifests_dir: Path = field(default_factory=lambda: _default_manifests_dir(_default_lite()))
    workspace: Path = field(default_factory=_default_workspace)
    workfolder: Path = field(default_factory=_default_workfolder)
    lite: bool = field(default_factory=_default_lite)
    non_lite_status: str = "coming_soon"
    non_lite_notice: str = (
        "Non-Lite (Kaggle Dual-T4) is temporarily retired while Kaggle infrastructure is overloaded. "
        "DemiUrgos Lite is active."
    )

    host: str = "0.0.0.0"
    port: int = 8000

    port_range: Tuple[int, int] = (8100, 8199)
    health_poll_interval: float = 0.25
    health_request_timeout: float = 1.5
    watchdog_interval: float = 2.0
    default_tool_timeout: float = 60.0
    vram_tolerance_mb: float = 512.0
    vram_release_timeout: float = 15.0
    log_tail_lines: int = 120

    tunnel_enabled: bool = False
    cloudflared_binary: Optional[str] = None
    tunnel_state_file: Optional[Path] = None
    tunnel_log_file: Optional[Path] = None
    tunnel_ready_timeout: float = 60.0
    tunnel_probe_attempts: int = 20
    tunnel_probe_interval: float = 3.0

    build: str = VERSION
    started_at: float = 0.0

    # ---- derived paths -------------------------------------------------
    @property
    def logs_dir(self) -> Path:
        return self.workspace / "logs"

    @property
    def install_state_file(self) -> Path:
        return self.workspace / "install_state.json"

    @property
    def slot_state_file(self) -> Path:
        return self.workspace / "slot.json"

    @property
    def tunnel_state_path(self) -> Path:
        return self.tunnel_state_file or (self.workspace / "tunnel.json")

    @property
    def tunnel_log_path(self) -> Path:
        return self.tunnel_log_file or (self.logs_dir / "tunnel.log")

    def ensure_dirs(self) -> None:
        for path in (self.workspace, self.logs_dir, self.workfolder):
            path.mkdir(parents=True, exist_ok=True)

    def tool_log_path(self, tool_id: str) -> Path:
        return self.logs_dir / f"tool-{tool_id}.log"

    def install_log_path(self, tool_id: str) -> Path:
        return self.logs_dir / f"install-{tool_id}.log"

    @property
    def environment(self) -> str:
        if os.environ.get("KAGGLE_WORKING") or Path("/kaggle/working").exists():
            return "kaggle"
        if _is_colab():
            return "colab"
        return "local"

    @classmethod
    def from_env(cls, *, lite: Optional[bool] = None) -> "Settings":
        settings = cls()
        if lite is not None:
            settings.lite = bool(lite)
        settings.manifests_dir = _default_manifests_dir(settings.lite)
        settings.workspace = _default_workspace()
        settings.workfolder = _default_workfolder()
        settings.ensure_dirs()
        return settings

    def describe(self) -> dict:
        return {
            "root": str(self.root),
            "workspace": str(self.workspace),
            "workfolder": str(self.workfolder),
            "manifests_dir": str(self.manifests_dir),
            "lite": self.lite,
            "non_lite_status": self.non_lite_status,
            "non_lite_notice": self.non_lite_notice,
            "environment": self.environment,
            "host": self.host,
            "port": self.port,
            "port_range": list(self.port_range),
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "version": VERSION,
        }
