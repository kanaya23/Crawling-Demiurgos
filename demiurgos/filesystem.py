"""FileSystem and dedicated tool workfolders for DemiUrgos.

Manages ~/tmp/Workfolder/ with dedicated directories for each registered tool
and a shared workspace. Provides safe path resolution, file tree inspection,
streaming downloads, file uploads, and deletion with strict path traversal guards.
"""

from __future__ import annotations

import datetime
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


class FileSystemError(Exception):
    """Base exception for file system operations."""
    pass


class PathTraversalError(FileSystemError):
    """Raised when a path traversal attempt is detected."""
    pass


class FileNotFoundFS(FileSystemError):
    """Raised when a requested file or directory does not exist."""
    pass


def format_size(size_bytes: int) -> str:
    """Format byte size into human readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.2f} GB"


class FileSystemManager:
    """Manages the ~/tmp/Workfolder/ hierarchy and secure file operations."""

    def __init__(self, base_dir: Optional[Path] = None, manifest_loader: Any = None):
        if base_dir:
            self.base_dir = Path(base_dir).resolve()
        else:
            explicit = os.environ.get("DEMIURGOS_WORKFOLDER")
            if explicit:
                self.base_dir = Path(explicit).expanduser().resolve()
            else:
                self.base_dir = (Path.home() / "tmp" / "Workfolder").resolve()

        self.manifest_loader = manifest_loader

    def ensure_dirs(self) -> None:
        """Create the base workfolder and default dedicated tool directories."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "shared").mkdir(parents=True, exist_ok=True)

        if self.manifest_loader:
            try:
                manifests = self.manifest_loader.get_all()
                for manifest in manifests:
                    tool_dir = self.base_dir / manifest.tool_id
                    tool_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    def safe_resolve(
        self,
        relative_path: str,
        must_exist: bool = False,
        file_only: bool = False,
    ) -> Path:
        """Resolve a relative path inside base_dir, rejecting path traversals.

        Rejects:
        - None, empty string, or whitespace
        - Segments containing '..'
        - Absolute paths (starting with '/' or Windows drive letters)
        - Null bytes
        - Paths resolving outside self.base_dir
        """
        if not relative_path or not isinstance(relative_path, str):
            raise PathTraversalError("Invalid or empty path")

        if "\0" in relative_path:
            raise PathTraversalError("Null byte in path")

        norm = relative_path.replace("\\", "/").strip()
        if not norm:
            raise PathTraversalError("Path cannot be empty")

        # Reject absolute paths
        if norm.startswith("/") or re.match(r"^[a-zA-Z]:", norm):
            raise PathTraversalError("Absolute paths are forbidden")

        parts = [p for p in norm.split("/") if p]
        if ".." in parts:
            raise PathTraversalError("Path traversal attempt detected ('..')")

        resolved = (self.base_dir / norm).resolve()
        base_resolved = self.base_dir.resolve()

        try:
            resolved.relative_to(base_resolved)
        except ValueError:
            raise PathTraversalError("Target path escapes base workfolder")

        if must_exist and not resolved.exists():
            raise FileNotFoundFS(f"File not found: {relative_path}")

        if file_only:
            if resolved == base_resolved:
                raise PathTraversalError("Base directory cannot be accessed as a file")
            if must_exist and not resolved.is_file():
                raise FileNotFoundFS(f"Path is not a regular file: {relative_path}")

        return resolved

    def get_tool_manifest_map(self) -> Dict[str, Any]:
        """Return a mapping of tool_id -> manifest name."""
        mapping: Dict[str, str] = {"shared": "Shared Workfolder"}
        if self.manifest_loader:
            try:
                for manifest in self.manifest_loader.get_all():
                    mapping[manifest.tool_id] = getattr(manifest, "name", manifest.tool_id)
            except Exception:
                pass
        return mapping

    def get_tree(self) -> Dict[str, Any]:
        """List all workfolders and contained files with sizes, dates, and tool tags."""
        self.ensure_dirs()
        tool_map = self.get_tool_manifest_map()

        folders_data: List[Dict[str, Any]] = []
        total_files = 0
        total_size = 0

        # Scan all directories in base_dir
        subdirs = sorted([d for d in self.base_dir.iterdir() if d.is_dir()], key=lambda d: d.name.lower())

        # Ensure 'shared' comes first if present
        subdirs = sorted(subdirs, key=lambda d: 0 if d.name == "shared" else 1)

        for folder in subdirs:
            folder_name = folder.name
            tool_id = folder_name
            tool_name = tool_map.get(tool_id, folder_name)

            files_list: List[Dict[str, Any]] = []
            folder_size = 0

            for root, _, filenames in os.walk(folder):
                for filename in sorted(filenames):
                    file_path = Path(root) / filename
                    if not file_path.is_file():
                        continue

                    try:
                        st = file_path.stat()
                        f_size = st.st_size
                        f_mtime = st.st_mtime
                    except OSError:
                        continue

                    rel_path = str(file_path.relative_to(self.base_dir)).replace("\\", "/")
                    iso_time = datetime.datetime.fromtimestamp(f_mtime, tz=datetime.timezone.utc).isoformat()

                    files_list.append({
                        "name": filename,
                        "path": rel_path,
                        "size": f_size,
                        "size_formatted": format_size(f_size),
                        "modified": f_mtime,
                        "modified_iso": iso_time,
                        "tool_id": tool_id,
                        "extension": file_path.suffix.lower(),
                    })
                    folder_size += f_size

            total_files += len(files_list)
            total_size += folder_size

            folders_data.append({
                "name": folder_name,
                "tool_id": tool_id,
                "tool_name": tool_name,
                "path": str(folder.relative_to(self.base_dir)).replace("\\", "/"),
                "file_count": len(files_list),
                "total_size": folder_size,
                "total_size_formatted": format_size(folder_size),
                "files": files_list,
            })

        return {
            "ok": True,
            "base": str(self.base_dir),
            "folders": folders_data,
            "total_files": total_files,
            "total_size": total_size,
            "total_size_formatted": format_size(total_size),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).timestamp(),
        }

    def prepare_upload_path(self, folder: str, filename: str) -> Path:
        """Resolve and validate the destination path for an uploaded file."""
        if not folder or not isinstance(folder, str):
            folder = "shared"

        target_dir = self.safe_resolve(folder)
        target_dir.mkdir(parents=True, exist_ok=True)

        if not filename or not isinstance(filename, str):
            raise PathTraversalError("Invalid filename")

        safe_name = Path(filename).name.strip()
        if not safe_name or safe_name in (".", "..") or "/" in safe_name or "\\" in safe_name:
            raise PathTraversalError(f"Invalid filename: {filename}")

        file_path = (target_dir / safe_name).resolve()
        base_resolved = self.base_dir.resolve()
        try:
            file_path.relative_to(base_resolved)
        except ValueError:
            raise PathTraversalError("File path escapes base workfolder")
        return file_path

    def describe_file(self, file_path: Path, folder: str) -> Dict[str, Any]:
        st = file_path.stat()
        rel_path = str(file_path.relative_to(self.base_dir)).replace("\\", "/")
        return {
            "name": file_path.name,
            "path": rel_path,
            "size": st.st_size,
            "size_formatted": format_size(st.st_size),
            "modified": st.st_mtime,
            "folder": folder,
        }

    def save_upload(self, folder: str, filename: str, content: bytes) -> Dict[str, Any]:
        """Save uploaded content into the specified folder with strict traversal checks."""
        if not folder or not isinstance(folder, str):
            folder = "shared"
        file_path = self.prepare_upload_path(folder, filename)
        file_path.write_bytes(content)
        return self.describe_file(file_path, folder)

    def resolve_file(self, relative_path: str) -> Path:
        """Resolve an existing file path, ensuring it is a file and inside base_dir."""
        return self.safe_resolve(relative_path, must_exist=True, file_only=True)

    def delete_file(self, relative_path: str) -> bool:
        """Delete an existing file inside base_dir."""
        file_path = self.resolve_file(relative_path)
        file_path.unlink()
        return True
