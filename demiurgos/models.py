"""Small value objects shared by the loader, slots and API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


ART_STYLES = [
    "classic",
    "cyber_matrix",
    "unicode_blocks",
    "math_circuit",
    "directional_vectors",
    "minimalist",
    "solid_silhouette",
    "alphanumeric",
    "dithered_floyd_steinberg",
]

ART_COLUMNS = [38, 70, 100, 140]


def fallback_art(tool_id: str) -> Dict[str, Any]:
    style = ART_STYLES[sum(tool_id.encode("utf-8")) % len(ART_STYLES)]
    return {"style": style, "plate": f"crawler_{style}_140w", "columns": 140}


@dataclass
class Manifest:
    raw: Dict[str, Any]
    tool_id: str
    name: str
    version: str
    category: str
    summary: str
    description: str
    badges: List[str]
    art: Dict[str, Any]
    ui: Dict[str, Any]
    vram_gb: float
    install: Dict[str, Any]
    runtime: Dict[str, Any]
    source_dir: Optional[Path] = None
    errors: List[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def entrypoint(self) -> str:
        return str(self.runtime.get("entrypoint") or "")

    @property
    def health_path(self) -> str:
        return str(self.runtime.get("health_path") or "/")

    @property
    def preferred_port(self) -> int:
        try:
            return int(self.runtime.get("preferred_port") or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def ready_timeout(self) -> float:
        try:
            return float(self.runtime.get("ready_timeout_sec") or 60.0)
        except (TypeError, ValueError):
            return 60.0

    def entrypoint_path(self) -> Optional[Path]:
        if not self.source_dir or not self.entrypoint:
            return None
        return self.source_dir / self.entrypoint

    def public(self) -> Dict[str, Any]:
        runtime = {
            "entrypoint": self.entrypoint,
            "health_path": self.health_path,
            "preferred_port": self.preferred_port,
            "source_dir": str(self.source_dir) if self.source_dir else None,
        }
        return {
            "id": self.tool_id,
            "name": self.name,
            "version": self.version,
            "category": self.category,
            "summary": self.summary,
            "description": self.description,
            "badges": list(self.badges),
            "art": dict(self.art),
            "ui": dict(self.ui),
            "vram_gb": self.vram_gb,
            "runtime": runtime,
            "install": {
                "python_modules": list(self.install.get("python_modules") or []),
                "pip_packages": list(self.install.get("pip_packages") or []),
                "git": list(self.install.get("git") or []),
                "weights": list(self.install.get("weights") or []),
            },
        }
