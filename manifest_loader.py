"""Compatibility shim for the old manifest loader import."""

from __future__ import annotations

from demiurgos.config import MANIFESTS_DIR
from demiurgos.manifests import ManifestLoader

loader = ManifestLoader(MANIFESTS_DIR)

__all__ = ["ManifestLoader", "loader"]
