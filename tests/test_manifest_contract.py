from __future__ import annotations

import unittest
from pathlib import Path

from demiurgos.manifests import ManifestLoader

ROOT = Path(__file__).resolve().parent.parent


class ManifestContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = ManifestLoader(ROOT / "manifests", project_root=ROOT)

    def test_all_tools_load_valid(self):
        self.assertEqual(len(self.loader), 2, self.loader.errors)
        self.assertEqual(self.loader.errors, [])
        for manifest in self.loader.get_all():
            self.assertTrue(manifest.valid, manifest.errors)
            self.assertEqual(manifest.runtime["preferred_port"] in (8101, 8102), True)
            self.assertTrue(manifest.entrypoint_path().is_file())
            self.assertTrue((ROOT / "static" / "art" / f"{manifest.art['plate']}.png").is_file())
            self.assertTrue(manifest.install["python_modules"])
            self.assertIn("python_multipart", manifest.install["python_modules"])

    def test_ids_and_ports_are_unique(self):
        tools = self.loader.get_all()
        self.assertEqual(len({tool.tool_id for tool in tools}), len(tools))
        self.assertEqual(len({tool.preferred_port for tool in tools}), len(tools))

    def test_source_dirs_are_repo_local(self):
        for manifest in self.loader.get_all():
            self.assertIsNotNone(manifest.source_dir)
            self.assertTrue(str(manifest.source_dir).startswith(str(ROOT)))


if __name__ == "__main__":
    unittest.main()
