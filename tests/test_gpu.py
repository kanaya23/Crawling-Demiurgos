from __future__ import annotations

import asyncio
import types
import unittest
from unittest.mock import patch

from demiurgos.gpu import GpuSampler


class GpuTests(unittest.TestCase):
    def test_unavailable_without_binary(self):
        with patch("demiurgos.gpu.shutil.which", return_value=None):
            data = asyncio.run(GpuSampler().snapshot())
        self.assertEqual(data["source"], "unavailable")
        self.assertFalse(data["available"])
        self.assertEqual(data["devices"], [])

    def test_parse_nvidia_smi(self):
        output = "0, Tesla T4, 1120, 15360, 2, 41\n1, Tesla T4, 512, 15360, 0, 39\n"
        fake = types.SimpleNamespace(stdout=output, returncode=0)
        with patch("demiurgos.gpu.shutil.which", return_value="/usr/bin/nvidia-smi"), patch(
            "demiurgos.gpu.subprocess.run", return_value=fake
        ):
            data = asyncio.run(GpuSampler(cache_ttl=0).snapshot(force=True))
        self.assertTrue(data["available"])
        self.assertEqual(len(data["devices"]), 2)
        self.assertEqual(data["devices"][0]["name"], "Tesla T4")
        self.assertEqual(data["devices"][1]["vram_used_mb"], 512.0)

    def test_release_is_unverified_when_no_driver(self):
        with patch("demiurgos.gpu.shutil.which", return_value=None):
            result = asyncio.run(GpuSampler().wait_for_release(timeout=0.1))
        self.assertFalse(result["verified"])
        self.assertIsNone(result["freed_mb"])


if __name__ == "__main__":
    unittest.main()
