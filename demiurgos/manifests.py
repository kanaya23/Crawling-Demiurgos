"""Manifest discovery and validation (schema v2)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ROOT
from .models import ART_COLUMNS, ART_STYLES, Manifest, fallback_art

TOOL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_UNSAFE_PATH = re.compile(r"(^[/\\]|(^|[/\\])\.\.([/\\]|$))")


def _safe_rel(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.replace("\\", "/").strip()
    if _UNSAFE_PATH.search(value):
        return None
    return value


class ManifestLoader:
    """Loads every ``manifests/*.json`` file and resolves repo-local sources."""

    def __init__(self, manifests_dir: Optional[Path] = None, project_root: Optional[Path] = None):
        self.root = Path(project_root) if project_root else ROOT
        self.manifests_dir = Path(manifests_dir) if manifests_dir else (self.root / "manifests")
        self.static_dir = self.root / "static"
        self._manifests: Dict[str, Manifest] = {}
        self.errors: List[str] = []
        self.reload()

    # ------------------------------------------------------------------
    def reload(self) -> None:
        self._manifests.clear()
        self.errors = []
        if not self.manifests_dir.exists():
            self.errors.append(f"Manifest directory missing: {self.manifests_dir}")
            return
        for manifest_file in sorted(self.manifests_dir.glob("*.json")):
            try:
                data = json.loads(manifest_file.read_text(encoding="utf-8"))
            except Exception as exc:
                self.errors.append(f"{manifest_file.name}: invalid JSON ({exc})")
                continue
            manifest = self._build(data, manifest_file)
            if manifest is None:
                continue
            if manifest.tool_id in self._manifests:
                self.errors.append(f"{manifest_file.name}: duplicate id '{manifest.tool_id}'")
                continue
            self._manifests[manifest.tool_id] = manifest
            for error in manifest.errors:
                self.errors.append(f"{manifest_file.name}: {error}")

    # ------------------------------------------------------------------
    def _build(self, data: Dict[str, Any], manifest_file: Path) -> Optional[Manifest]:
        if not isinstance(data, dict):
            self.errors.append(f"{manifest_file.name}: manifest must be an object")
            return None
        tool_id = str(data.get("id") or "").strip()
        if not TOOL_ID_RE.match(tool_id):
            self.errors.append(f"{manifest_file.name}: invalid or missing id")
            return None
        name = str(data.get("name") or tool_id).strip()
        runtime = data.get("runtime") if isinstance(data.get("runtime"), dict) else {}
        install = data.get("install") if isinstance(data.get("install"), dict) else {}
        errors: List[str] = []

        if int(data.get("schema") or 0) != 2:
            errors.append(f"unsupported schema {data.get('schema')!r}; expected 2")
        if not runtime.get("entrypoint"):
            errors.append("runtime.entrypoint is required")
        if not runtime.get("health_path"):
            errors.append("runtime.health_path is required")

        source_dir = self._resolve_source(runtime.get("source_dir"), tool_id)
        if source_dir is None:
            errors.append("runtime.source_dir could not be resolved (expected a repo tools/ path)")
        elif not source_dir.exists():
            errors.append(f"runtime.source_dir does not exist: {source_dir}")
        else:
            entrypoint = _safe_rel(runtime.get("entrypoint"))
            if entrypoint and not (source_dir / entrypoint).is_file():
                errors.append(f"runtime.entrypoint not found: {source_dir / entrypoint}")

        art = self._resolve_art(data.get("art"), tool_id, errors)
        ui = data.get("ui") if isinstance(data.get("ui"), dict) else {}
        badges = data.get("badges") if isinstance(data.get("badges"), list) else []
        try:
            vram_gb = float(data.get("vram_gb") or 0)
        except (TypeError, ValueError):
            vram_gb = 0.0

        install = self._clean_install(install, errors)
        runtime = self._clean_runtime(runtime, errors)

        return Manifest(
            raw=data,
            tool_id=tool_id,
            name=name,
            version=str(data.get("version") or "0.0.0"),
            category=str(data.get("category") or "Workstation Tool"),
            summary=str(data.get("summary") or ""),
            description=str(data.get("description") or ""),
            badges=[str(item) for item in badges],
            art=art,
            ui={
                "eyebrow": str(ui.get("eyebrow") or "WORKSTATION TOOL"),
                "accent": str(ui.get("accent") or "paper"),
            },
            vram_gb=vram_gb,
            install=install,
            runtime=runtime,
            source_dir=source_dir,
            errors=errors,
        )

    # ------------------------------------------------------------------
    def _resolve_source(self, source_dir: Any, tool_id: str) -> Optional[Path]:
        rel = _safe_rel(source_dir)
        if not rel:
            rel = f"tools/{tool_id}"
        candidates = [
            self.root / rel,
            self.root / "tools" / Path(rel).name,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        # Case-insensitive search for the basename under tools/ (Linux clones can
        # contain either Tools/ or tools/).
        tools_dir = self.root / "tools"
        if tools_dir.exists():
            wanted = Path(rel).name.lower()
            for child in tools_dir.iterdir():
                if child.name.lower() == wanted:
                    return child.resolve()
        return (self.root / rel).resolve()

    def _resolve_art(self, art: Any, tool_id: str, errors: List[str]) -> Dict[str, Any]:
        data = dict(art) if isinstance(art, dict) else {}
        custom_file = str(data.get("file") or "").strip()
        if custom_file:
            rel = custom_file.lstrip("/").replace("static/", "", 1)
            if (self.static_dir / rel).exists():
                return {
                    "style": str(data.get("style") or "custom"),
                    "plate": str(data.get("plate") or "custom"),
                    "columns": int(data.get("columns") or 140),
                    "file": custom_file if custom_file.startswith("/") else f"/{custom_file}",
                }
        style = str(data.get("style") or "").strip()
        if style not in ART_STYLES:
            style = fallback_art(tool_id)["style"]
        try:
            columns = int(data.get("columns") or 140)
        except (TypeError, ValueError):
            columns = 140
        if columns not in ART_COLUMNS:
            columns = 140
        plate = str(data.get("plate") or f"crawler_{style}_{columns}w")
        plate_path = self.static_dir / "art" / f"{plate}.png"
        if not plate_path.exists():
            # The asset build may not have run yet; fall back without making the
            # tool unusable. `tools/build_plates.py --check` reports the gap.
            plate = f"crawler_{style}_{columns}w"
        return {
            "style": style,
            "plate": plate,
            "columns": columns,
            "file": f"/static/art/{plate}.png",
        }

    @staticmethod
    def _clean_install(install: Dict[str, Any], errors: List[str]) -> Dict[str, Any]:
        modules = [str(item) for item in install.get("python_modules") or [] if str(item).strip()]
        packages = [str(item) for item in install.get("pip_packages") or [] if str(item).strip()]
        git_items: List[Dict[str, str]] = []
        for item in install.get("git") or []:
            if not isinstance(item, dict):
                errors.append("install.git entries must be objects")
                continue
            url = str(item.get("url") or "").strip()
            dest = _safe_rel(item.get("dest"))
            if not url or not dest:
                errors.append("install.git needs url and repo-relative dest")
                continue
            git_items.append({"url": url, "dest": dest})
        weights: List[Dict[str, Any]] = []
        for item in install.get("weights") or []:
            if not isinstance(item, dict):
                errors.append("install.weights entries must be objects")
                continue
            repo_id = str(item.get("repo_id") or "").strip()
            filename = _safe_rel(item.get("filename"))
            dest = _safe_rel(item.get("dest") or filename)
            if not repo_id or not filename or not dest:
                errors.append("install.weights needs repo_id, filename and repo-relative dest")
                continue
            weights.append(
                {
                    "repo_id": repo_id,
                    "filename": filename,
                    "dest": dest,
                    "size_mb": item.get("size_mb"),
                }
            )
        return {
            "python_modules": modules,
            "pip_packages": packages,
            "git": git_items,
            "weights": weights,
        }

    @staticmethod
    def _clean_runtime(runtime: Dict[str, Any], errors: List[str]) -> Dict[str, Any]:
        env = runtime.get("env") if isinstance(runtime.get("env"), dict) else {}
        pythonpath = runtime.get("pythonpath") if isinstance(runtime.get("pythonpath"), list) else []
        args = runtime.get("args") if isinstance(runtime.get("args"), list) else []
        preferred = runtime.get("preferred_port")
        try:
            preferred_port = int(preferred) if preferred is not None else 0
        except (TypeError, ValueError):
            errors.append("runtime.preferred_port must be an integer")
            preferred_port = 0
        return {
            "entrypoint": _safe_rel(runtime.get("entrypoint")) or "",
            "args": [str(arg) for arg in args],
            "preferred_port": preferred_port,
            "health_path": str(runtime.get("health_path") or "/"),
            "ready_timeout_sec": runtime.get("ready_timeout_sec") or 60,
            "env": {str(k): str(v) for k, v in env.items()},
            "pythonpath": [str(item) for item in pythonpath],
            "preflight": runtime.get("preflight") if isinstance(runtime.get("preflight"), list) else [],
        }

    # ------------------------------------------------------------------
    def get_all(self) -> List[Manifest]:
        return list(self._manifests.values())

    def get(self, tool_id: str) -> Optional[Manifest]:
        return self._manifests.get(tool_id)

    def __len__(self) -> int:
        return len(self._manifests)
