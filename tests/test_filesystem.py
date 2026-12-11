"""Unit tests for the FileSystem API and dedicated tool workfolders."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from fastapi.testclient import TestClient

from demiurgos.app import create_app
from demiurgos.filesystem import FileSystemManager, PathTraversalError, FileNotFoundFS
from support import add_fake_tool, make_settings


class FileSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.settings = make_settings(cls.tmp)
        add_fake_tool(cls.settings, "fake-a", preferred_port=18210)
        add_fake_tool(cls.settings, "fake-b", preferred_port=18211)
        cls.app = create_app(cls.settings)
        cls.client = TestClient(cls.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.tmpdir.cleanup()

    def test_ensure_dirs_creates_workfolders(self):
        workfolder = self.settings.workfolder
        self.assertTrue(workfolder.exists())
        self.assertTrue((workfolder / "shared").is_dir())
        self.assertTrue((workfolder / "fake-a").is_dir())
        self.assertTrue((workfolder / "fake-b").is_dir())

    def test_fs_tree_empty(self):
        res = self.client.get("/_demiurgos/api/fs/tree")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["ok"])
        self.assertIn("folders", data)
        self.assertGreaterEqual(len(data["folders"]), 3)
        folder_names = [f["name"] for f in data["folders"]]
        self.assertIn("shared", folder_names)
        self.assertIn("fake-a", folder_names)
        self.assertIn("fake-b", folder_names)

    def test_fs_upload_single_and_download(self):
        file_bytes = b"Hello DemiUrgos FileSystem!"
        files = {"files": ("sample.txt", io.BytesIO(file_bytes), "text/plain")}
        data = {"folder": "shared"}

        upload_res = self.client.post("/_demiurgos/api/fs/upload", data=data, files=files)
        self.assertEqual(upload_res.status_code, 200)
        upload_data = upload_res.json()
        self.assertTrue(upload_data["ok"])
        self.assertEqual(len(upload_data["uploaded"]), 1)
        self.assertEqual(upload_data["uploaded"][0]["name"], "sample.txt")
        self.assertEqual(upload_data["uploaded"][0]["path"], "shared/sample.txt")

        # Verify tree reflects uploaded file
        tree_res = self.client.get("/_demiurgos/api/fs/tree")
        self.assertEqual(tree_res.status_code, 200)
        tree = tree_res.json()
        shared_folder = next(f for f in tree["folders"] if f["name"] == "shared")
        self.assertGreaterEqual(shared_folder["file_count"], 1)
        sample_file = next((f for f in shared_folder["files"] if f["name"] == "sample.txt"), None)
        self.assertIsNotNone(sample_file)
        self.assertEqual(sample_file["name"], "sample.txt")
        self.assertEqual(sample_file["size"], len(file_bytes))

        # Verify download
        dl_res = self.client.get("/_demiurgos/api/fs/download", params={"path": "shared/sample.txt"})
        self.assertEqual(dl_res.status_code, 200)
        self.assertEqual(dl_res.content, file_bytes)

        # Verify inline preview
        inline_res = self.client.get("/_demiurgos/api/fs/download", params={"path": "shared/sample.txt", "inline": "true"})
        self.assertEqual(inline_res.status_code, 200)
        self.assertEqual(inline_res.content, file_bytes)
        self.assertIn("text/plain", inline_res.headers.get("content-type", ""))
        self.assertNotIn("attachment", inline_res.headers.get("content-disposition", ""))

    def test_fs_upload_to_tool_workfolder(self):
        file_bytes = b"Neural weights or tool data"
        files = {"files": ("model.bin", io.BytesIO(file_bytes), "application/octet-stream")}
        data = {"folder": "fake-a"}

        upload_res = self.client.post("/_demiurgos/api/fs/upload", data=data, files=files)
        self.assertEqual(upload_res.status_code, 200)
        upload_data = upload_res.json()
        self.assertEqual(upload_data["uploaded"][0]["path"], "fake-a/model.bin")

        # Verify tree
        tree = self.client.get("/_demiurgos/api/fs/tree").json()
        tool_folder = next(f for f in tree["folders"] if f["name"] == "fake-a")
        self.assertEqual(tool_folder["tool_id"], "fake-a")
        self.assertEqual(tool_folder["file_count"], 1)
        self.assertEqual(tool_folder["files"][0]["name"], "model.bin")

    def test_fs_delete(self):
        # Upload file to delete
        file_bytes = b"To be deleted"
        files = {"files": ("delete_me.txt", io.BytesIO(file_bytes), "text/plain")}
        self.client.post("/_demiurgos/api/fs/upload", data={"folder": "shared"}, files=files)

        # Delete it
        del_res = self.client.delete("/_demiurgos/api/fs/delete", params={"path": "shared/delete_me.txt"})
        self.assertEqual(del_res.status_code, 200)
        self.assertTrue(del_res.json()["ok"])

        # Check download returns 404
        dl_res = self.client.get("/_demiurgos/api/fs/download", params={"path": "shared/delete_me.txt"})
        self.assertEqual(dl_res.status_code, 404)

        # Delete again returns 404
        del_res2 = self.client.delete("/_demiurgos/api/fs/delete", params={"path": "shared/delete_me.txt"})
        self.assertEqual(del_res2.status_code, 404)

    def test_fs_path_traversal_guards(self):
        # 1. Download attempts
        bad_paths = [
            "../outside.txt",
            "../../etc/passwd",
            "..\\windows\\system32",
            "/etc/shadow",
            "C:/boot.ini",
            "shared/../../secret.txt",
        ]
        for bad in bad_paths:
            res = self.client.get("/_demiurgos/api/fs/download", params={"path": bad})
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad}")

        # 2. Delete attempts
        for bad in bad_paths:
            res = self.client.delete("/_demiurgos/api/fs/delete", params={"path": bad})
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad}")

        # 3. Upload folder traversal
        files = {"files": ("exploit.txt", io.BytesIO(b"evil"), "text/plain")}
        res = self.client.post("/_demiurgos/api/fs/upload", data={"folder": "../../etc"}, files=files)
        self.assertEqual(res.status_code, 400)

        # 4. Upload filename traversal
        files = {"files": ("../../exploit.txt", io.BytesIO(b"evil"), "text/plain")}
        # In save_upload, Path(filename).name strips path or rejects traversal
        res = self.client.post("/_demiurgos/api/fs/upload", data={"folder": "shared"}, files=files)
        # Should succeed with sanitized basename 'exploit.txt' or reject 400
        if res.status_code == 200:
            uploaded = res.json()["uploaded"][0]
            self.assertEqual(uploaded["name"], "exploit.txt")
            self.assertEqual(uploaded["path"], "shared/exploit.txt")
        else:
            self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
