from __future__ import annotations

import asyncio
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from demiurgos.tunnel import TunnelManager
from support import cloudflared_wrapper, make_settings


class TunnelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.wrapper = cloudflared_wrapper(self.tmp)
        self.settings = make_settings(self.tmp, tunnel_enabled=True, cloudflared=str(self.wrapper))
        self.tunnel = TunnelManager(self.settings, "http://127.0.0.1:8000")

    async def asyncTearDown(self):
        await self.tunnel.stop()
        self.tmpdir.cleanup()

    async def wait_for(self, predicate, timeout=12.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return True
            await asyncio.sleep(0.1)
        return False

    async def test_reaches_live_with_verified_probe(self):
        async def fake_probe(url):
            return True, True

        self.tunnel._probe_public = fake_probe  # type: ignore[assignment]
        await self.tunnel.start()
        self.assertTrue(await self.wait_for(lambda: self.tunnel.snapshot()["status"] == "live"))
        snapshot = self.tunnel.snapshot()
        self.assertEqual(snapshot["url"], "https://fake-tunnel.trycloudflare.com")
        self.assertEqual(snapshot["protocol"], "http2")
        self.assertTrue(snapshot["public_ok"])
        self.assertTrue(self.settings.tunnel_state_path.is_file())
        stored = self.settings.tunnel_state_path.read_text(encoding="utf-8")
        self.assertIn("fake-tunnel", stored)

    async def test_restarts_after_process_death(self):
        async def fake_probe(url):
            return True, True

        self.tunnel._probe_public = fake_probe  # type: ignore[assignment]
        await self.tunnel.start()
        self.assertTrue(await self.wait_for(lambda: self.tunnel.snapshot()["status"] == "live"))
        self.assertIsNotNone(self.tunnel.process)
        self.tunnel.process.kill()
        self.assertTrue(
            await self.wait_for(
                lambda: self.tunnel.snapshot()["status"] in ("starting", "live", "restarting"),
                timeout=15,
            )
        )
        self.assertTrue(
            await self.wait_for(
                lambda: self.tunnel.snapshot()["status"] == "live" and self.tunnel.snapshot()["restarts"] >= 1,
                timeout=20,
            )
        )

    async def test_missing_binary_is_actionable(self):
        settings = make_settings(self.tmp / "missing", tunnel_enabled=True, cloudflared=str(self.tmp / "nope"))
        tunnel = TunnelManager(settings, "http://127.0.0.1:8000")
        await tunnel.start()
        self.assertTrue(await self.wait_for(lambda: tunnel.snapshot()["status"] == "error"))
        snapshot = tunnel.snapshot()
        self.assertEqual(snapshot["error_code"], "binary_missing")
        await tunnel.stop()

    async def test_cloudflared_failure_is_recorded(self):
        with patch.dict(os.environ, {"FAKE_CLOUDFLARED_FAIL": "1"}):
            await self.tunnel.start()
            self.assertTrue(await self.wait_for(lambda: self.tunnel.snapshot()["status"] == "error", timeout=15))
            snapshot = self.tunnel.snapshot()
            self.assertIn(snapshot["error_code"], ("handshake_failed", "process_exited", "no_url"))
            self.assertTrue(snapshot["error"])


if __name__ == "__main__":
    unittest.main()
