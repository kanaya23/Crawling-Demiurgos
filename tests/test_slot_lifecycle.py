from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from demiurgos.config import Settings
from demiurgos.gpu import GpuSampler
from demiurgos.manifests import ManifestLoader
from demiurgos.processes import pid_alive, port_is_free
from demiurgos.slots import SlotError, SlotManager
from support import add_fake_tool, make_settings, ready_probe


class SlotLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.settings = make_settings(self.tmp)
        add_fake_tool(self.settings, "fake-a", preferred_port=18210)
        add_fake_tool(self.settings, "fake-b", preferred_port=18211)
        self.loader = ManifestLoader(self.settings.manifests_dir, project_root=self.settings.root)
        self.slots = SlotManager(self.settings, self.loader, GpuSampler(), ready_probe)
        await self.slots.recover()

    async def asyncTearDown(self):
        await self.slots.shutdown()
        self.tmpdir.cleanup()

    async def test_activate_health_and_evict(self):
        snapshot = await self.slots.activate("fake-a")
        self.assertEqual(snapshot["state"], "RUNNING")
        self.assertEqual(snapshot["tool_id"], "fake-a")
        self.assertTrue(snapshot["port"])
        self.assertTrue(snapshot["pid"])
        self.assertEqual(snapshot["generation"], 1)
        async with httpx.AsyncClient() as client:
            response = await client.get(f"http://127.0.0.1:{snapshot['port']}/health", timeout=2)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["tool"], "fake")

        result = await self.slots.evict()
        self.assertEqual(result["status"], "evicted")
        self.assertEqual(self.slots.state, "IDLE")
        self.assertIsNone(self.slots.active_tool_id)
        self.assertTrue(port_is_free(snapshot["port"]))

    async def test_swap_terminates_previous_process(self):
        first = await self.slots.activate("fake-a")
        first_pid = first["pid"]
        second = await self.slots.activate("fake-b")
        self.assertEqual(second["tool_id"], "fake-b")
        self.assertGreater(second["generation"], first["generation"])
        self.assertNotEqual(second["pid"], first_pid)
        deadline = time.time() + 3
        while pid_alive(first_pid) and time.time() < deadline:
            await asyncio.sleep(0.1)
        self.assertFalse(pid_alive(first_pid))
        self.assertTrue(port_is_free(first["port"]))
        self.assertTrue(second["port"])

    async def test_process_tree_is_terminated(self):
        add_fake_tool(self.settings, "fake-child", preferred_port=18216, extra_args=["--child"])
        self.loader.reload()
        child_file = self.tmp / "child.pid"
        with patch.dict(os.environ, {"FAKE_CHILD_PIDFILE": str(child_file)}):
            snapshot = await self.slots.activate("fake-child")
        deadline = time.time() + 3
        while not child_file.exists() and time.time() < deadline:
            await asyncio.sleep(0.05)
        self.assertTrue(child_file.exists())
        child_pid = int(child_file.read_text(encoding="utf-8"))
        self.assertTrue(pid_alive(child_pid))
        await self.slots.evict()
        deadline = time.time() + 5
        while pid_alive(child_pid) and time.time() < deadline:
            await asyncio.sleep(0.1)
        self.assertFalse(pid_alive(child_pid))

    async def test_unruly_grandchild_process_killed_on_eviction(self):
        """Assert that an unruly setsid/double-forking or detached grandchild is killed on eviction."""
        add_fake_tool(self.settings, "fake-unruly", preferred_port=18217, extra_args=["--unruly"])
        self.loader.reload()
        unruly_file = self.tmp / "unruly.pid"
        with patch.dict(os.environ, {"FAKE_UNRULY_PIDFILE": str(unruly_file)}):
            snapshot = await self.slots.activate("fake-unruly")
        self.assertEqual(snapshot["state"], "RUNNING")

        deadline = time.time() + 5
        unruly_pid = None
        while time.time() < deadline:
            if unruly_file.exists():
                text = unruly_file.read_text(encoding="utf-8").strip()
                if text.isdigit():
                    unruly_pid = int(text)
                    break
            await asyncio.sleep(0.05)
        self.assertIsNotNone(unruly_pid, "Unruly grandchild PID was not recorded")
        self.assertTrue(pid_alive(unruly_pid), f"Grandchild PID {unruly_pid} should be alive initially")

        result = await self.slots.evict()
        self.assertEqual(result["status"], "evicted")
        self.assertEqual(self.slots.state, "IDLE")

        deadline = time.time() + 5
        while pid_alive(unruly_pid) and time.time() < deadline:
            await asyncio.sleep(0.1)
        self.assertFalse(pid_alive(unruly_pid), f"Unruly grandchild PID {unruly_pid} survived eviction")

    async def test_health_timeout(self):
        add_fake_tool(
            self.settings,
            "fake-silent",
            preferred_port=18212,
            extra_args=["--no-listen"],
            ready_timeout=1.0,
        )
        self.loader.reload()
        with self.assertRaises(SlotError) as context:
            await self.slots.activate("fake-silent")
        self.assertEqual(context.exception.code, "HEALTH_TIMEOUT")
        self.assertEqual(self.slots.state, "ERROR")
        self.assertEqual(self.slots.active_tool_id, "fake-silent")
        self.assertEqual(self.slots.error_code, "HEALTH_TIMEOUT")
        self.assertTrue(self.slots.error)
        await self.slots.evict()
        self.assertEqual(self.slots.state, "IDLE")

    async def test_crash_before_health(self):
        add_fake_tool(
            self.settings,
            "fake-crash",
            preferred_port=18213,
            extra_args=["--no-listen", "--exit-after", "0.2"],
            ready_timeout=3.0,
        )
        self.loader.reload()
        with self.assertRaises(SlotError) as context:
            await self.slots.activate("fake-crash")
        self.assertEqual(context.exception.code, "TOOL_EXITED")
        self.assertEqual(self.slots.state, "ERROR")
        await self.slots.evict()

    async def test_busy_preferred_port_is_avoided(self):
        guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        guard.bind(("127.0.0.1", 18214))
        guard.listen(1)
        try:
            add_fake_tool(self.settings, "fake-port", preferred_port=18214)
            self.loader.reload()
            snapshot = await self.slots.activate("fake-port")
            self.assertNotEqual(snapshot["port"], 18214)
            self.assertTrue(port_is_free(snapshot["port"]) or snapshot["state"] == "RUNNING")
        finally:
            guard.close()

    async def test_orphan_recovery_adopts_live_process(self):
        add_fake_tool(self.settings, "fake-orphan", preferred_port=18215)
        self.loader.reload()
        manifest = self.loader.get("fake-orphan")
        port = 18215
        process = subprocess.Popen(
            [sys.executable, str(manifest.entrypoint_path()), "--port", str(port)],
            cwd=str(manifest.source_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            deadline = time.time() + 5
            while time.time() < deadline:
                try:
                    import urllib.request
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5)
                    break
                except Exception:
                    time.sleep(0.1)
            self.settings.slot_state_file.write_text(
                json.dumps(
                    {
                        "state": "RUNNING",
                        "tool_id": "fake-orphan",
                        "pid": process.pid,
                        "port": port,
                        "generation": 4,
                        "started_at": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            manager = SlotManager(self.settings, self.loader, GpuSampler(), ready_probe)
            await manager.recover()
            self.assertEqual(manager.state, "RUNNING")
            self.assertEqual(manager.active_tool_id, "fake-orphan")
            self.assertEqual(manager.active_pid, process.pid)
            self.assertEqual(manager.generation, 4)
            await manager.evict()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except Exception:
                    process.kill()

    async def test_dead_state_is_cleaned(self):
        self.settings.slot_state_file.write_text(
            json.dumps({"state": "RUNNING", "tool_id": "fake-a", "pid": 999999, "port": 18210, "generation": 2}),
            encoding="utf-8",
        )
        manager = SlotManager(self.settings, self.loader, GpuSampler(), ready_probe)
        await manager.recover()
        self.assertEqual(manager.state, "IDLE")
        self.assertIsNone(manager.active_tool_id)


if __name__ == "__main__":
    unittest.main()
