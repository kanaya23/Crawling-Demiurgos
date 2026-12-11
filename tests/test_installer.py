from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from demiurgos.installer import InstallManager
from demiurgos.manifests import ManifestLoader
from support import add_fake_tool, make_settings


class FakeProcess:
    def __init__(self, lines=None, returncode=0, delay=0):
        self.lines = list(lines or [])
        self.returncode = returncode
        self.delay = delay
        self.stdout = self
        self.pid = 99999

    async def readline(self):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.lines:
            return self.lines.pop(0).encode("utf-8") + b"\n"
        return b""

    async def wait(self):
        return self.returncode


class InstallerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.settings = make_settings(self.tmp)
        self.loader = ManifestLoader(self.settings.manifests_dir, self.settings.root)

    async def asyncTearDown(self):
        self.tmpdir.cleanup()

    async def test_probes_skip_present_modules(self):
        add_fake_tool(self.settings, "tool-present", missing_module=None)
        self.loader.reload()
        installer = InstallManager(self.loader, self.settings)

        probe = await installer.probe("tool-present")
        self.assertTrue(probe["ready"])
        self.assertEqual(probe["missing_modules"], [])
        self.assertEqual(probe["missing_packages"], [])

        job = await installer.start("tool-present")
        self.assertEqual(job.status, "done")
        self.assertEqual(job.events[-1]["phase"], "done")
        self.assertEqual(job.events[-1]["percent"], 100)

    async def test_probe_detects_missing_module(self):
        add_fake_tool(
            self.settings,
            "tool-missing",
            missing_module="definitely_absent_module_xyz_123",
        )
        self.loader.reload()
        installer = InstallManager(self.loader, self.settings)

        probe = await installer.probe("tool-missing")
        self.assertFalse(probe["ready"])
        self.assertIn("definitely_absent_module_xyz_123", probe["missing_modules"])

    async def test_fake_pip_streams_and_succeeds(self):
        add_fake_tool(
            self.settings,
            "tool-needs-pip",
            missing_module="fake_pkg_to_install",
        )
        manifest = self.settings.manifests_dir / "tool-needs-pip.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["install"]["pip_packages"] = ["fake-pkg-to-install>=1.0.0"]
        manifest.write_text(json.dumps(data), encoding="utf-8")

        self.loader.reload()
        installer = InstallManager(self.loader, self.settings)

        fake_proc = FakeProcess(
            lines=["Collecting fake-pkg-to-install", "Installing collected packages", "Successfully installed fake-pkg-to-install"],
            returncode=0,
        )

        orig_probe = installer._probe_sync

        def mock_probe_sync(manifest):
            res = orig_probe(manifest)
            if getattr(installer, "_simulated_installed", False):
                res["ready"] = True
                res["missing_modules"] = []
                res["missing_packages"] = []
            return res

        installer._probe_sync = mock_probe_sync

        async def fake_create_subprocess_exec(*cmd, **kwargs):
            installer._simulated_installed = True
            return fake_proc

        with patch("asyncio.create_subprocess_exec", side_effect=fake_create_subprocess_exec):
            job = await installer.start("tool-needs-pip")
            task = installer._tasks.get("tool-needs-pip")
            if task:
                await task

            self.assertEqual(job.status, "done")
            phases = [e["phase"] for e in job.events]
            self.assertIn("packages", phases)
            self.assertIn("done", phases)
            self.assertTrue(any("Successfully installed" in (e.get("log") or "") for e in job.events))

    async def test_pip_failure_emits_error_event(self):
        add_fake_tool(
            self.settings,
            "tool-failing-pip",
            missing_module="missing_fail_module",
        )
        manifest = self.settings.manifests_dir / "tool-failing-pip.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["install"]["pip_packages"] = ["broken-package"]
        manifest.write_text(json.dumps(data), encoding="utf-8")

        self.loader.reload()
        installer = InstallManager(self.loader, self.settings)

        fake_proc = FakeProcess(
            lines=["ERROR: Could not find a version that satisfies the requirement"],
            returncode=1,
        )

        async def fake_create_subprocess_exec(*cmd, **kwargs):
            return fake_proc

        with patch("asyncio.create_subprocess_exec", side_effect=fake_create_subprocess_exec):
            job = await installer.start("tool-failing-pip")
            task = installer._tasks.get("tool-failing-pip")
            if task:
                await task

            self.assertEqual(job.status, "error")
            last_event = job.events[-1]
            self.assertEqual(last_event["phase"], "error")
            self.assertTrue(last_event["done"])
            self.assertIn("pip install failed with exit code 1", last_event["error"])

    async def test_cancel_install_job(self):
        add_fake_tool(
            self.settings,
            "tool-cancel",
            missing_module="missing_cancel_mod",
        )
        manifest = self.settings.manifests_dir / "tool-cancel.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["install"]["pip_packages"] = ["cancel-package"]
        manifest.write_text(json.dumps(data), encoding="utf-8")

        self.loader.reload()
        installer = InstallManager(self.loader, self.settings)

        # Hanging process simulation
        hang_event = asyncio.Event()

        class HangingFakeProcess(FakeProcess):
            def __init__(self):
                super().__init__(returncode=None)

            async def readline(self):
                try:
                    await hang_event.wait()
                except asyncio.CancelledError:
                    pass
                return b""

            async def wait(self):
                self.returncode = -15
                return -15

        async def fake_create_subprocess_exec(*cmd, **kwargs):
            return HangingFakeProcess()

        async def fake_terminate_tree(proc, timeout=3):
            hang_event.set()

        with patch("asyncio.create_subprocess_exec", side_effect=fake_create_subprocess_exec), \
             patch("demiurgos.installer.terminate_process_tree", side_effect=fake_terminate_tree):
            job = await installer.start("tool-cancel")
            await asyncio.sleep(0.05)
            self.assertEqual(job.status, "running")

            cancelled = await installer.cancel("tool-cancel")
            self.assertTrue(cancelled)

            task = installer._tasks.get("tool-cancel")
            if task:
                await task

            self.assertIn(job.status, ("cancelled", "error"))
            self.assertTrue(job.events[-1]["done"])

    async def test_verification_failure_reports_missing_weights_and_git(self):
        add_fake_tool(self.settings, "tool-weights-fail", missing_module=None)
        manifest_path = self.settings.manifests_dir / "tool-weights-fail.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["install"]["weights"] = [
            {"repo_id": "test/repo", "filename": "model.pth", "dest": "weights/model.pth", "size_mb": 1000}
        ]
        data["install"]["git"] = [
            {"url": "https://github.com/test/repo.git", "dest": "test-git-repo"}
        ]
        manifest_path.write_text(json.dumps(data), encoding="utf-8")

        self.loader.reload()
        installer = InstallManager(self.loader, self.settings)

        # Write an undersized weight file (100KB < 800MB required)
        weight_dest = self.settings.workspace / "weights" / "model.pth"
        weight_dest.parent.mkdir(parents=True, exist_ok=True)
        weight_dest.write_bytes(b"X" * (100 * 1024))

        # Mock install phases to succeed without actual downloads
        async def fake_install_phase(*args, **kwargs):
            return

        installer._install_python = fake_install_phase
        installer._install_git = fake_install_phase
        installer._install_weights = fake_install_phase

        job = await installer.start("tool-weights-fail")
        task = installer._tasks.get("tool-weights-fail")
        if task:
            await task

        self.assertEqual(job.status, "error")
        self.assertIn("Verification failed; still missing:", job.error)
        self.assertIn("git repos: test-git-repo", job.error)
        self.assertIn("weights: model.pth", job.error)
        self.assertIn("expected ~1000 MB", job.error)


if __name__ == "__main__":
    unittest.main()
