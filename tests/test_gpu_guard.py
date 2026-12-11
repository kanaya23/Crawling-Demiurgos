from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import uvicorn
from fastapi.testclient import TestClient

from demiurgos.app import create_app
from demiurgos.gpu import GpuSampler
from demiurgos.gpu_idle_slot import GpuSlotManager
from demiurgos.lease_client import hub_gpu_lease, hub_gpu_lease_sync
from demiurgos.manifests import ManifestLoader
from demiurgos.processes import find_free_port
from demiurgos.slots import SlotManager
from support import add_fake_tool, make_settings, ready_probe

ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = ROOT / "demiurgos" / "workers" / "worker_gpu_idle.py"


class GpuGuardTests(unittest.TestCase):
    def test_idle_worker_eviction_and_rearm_in_cpu_sim(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                mgr = GpuSlotManager(
                    worker_script=WORKER_SCRIPT,
                    venv_base=Path(tmp),
                    enabled=True,
                    rearm_delay_s=0.15,
                    evict_timeout_s=1.5,
                    allow_cpu_sim=True,
                )
                await mgr.start()
                try:
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")
                    self.assertAlmostEqual(mgr.snapshot()["target_vram_pct"], 0.40, places=2)

                    await mgr.suspend_for_slot("voice-cloner-soli")
                    snap_active = mgr.snapshot()
                    self.assertEqual(snap_active["state"], "slot_active")
                    self.assertEqual(snap_active["holder"], "slot:voice-cloner-soli")
                    self.assertEqual(snap_active["evictions_count"], 1)
                    self.assertLess(snap_active["last_evict_ms"], 1500.0)

                    await mgr.resume_after_slot()
                    await asyncio.sleep(0.35)
                    snap_rearmed = mgr.snapshot()
                    self.assertEqual(snap_rearmed["state"], "idle_computing")
                    self.assertEqual(snap_rearmed["jobs_served"], 1)
                finally:
                    await mgr.stop()

        asyncio.run(run())

    def test_lease_acquire_heartbeat_release_contention_and_ttl(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                mgr = GpuSlotManager(
                    worker_script=WORKER_SCRIPT,
                    venv_base=Path(tmp),
                    enabled=True,
                    rearm_delay_s=0.15,
                    evict_timeout_s=1.5,
                    allow_cpu_sim=True,
                )
                await mgr.start()
                try:
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")

                    lease1 = await mgr.acquire_lease("transcriber:j1", tool_id="kggl-transcriber", ttl_sec=5.0)
                    self.assertTrue(lease1["ok"])
                    snap = mgr.snapshot()
                    self.assertEqual(snap["state"], "leased")
                    self.assertEqual(snap["holder"], "transcriber:j1")
                    self.assertIsNotNone(snap["active_lease"])
                    self.assertEqual(snap["evictions_count"], 1)

                    with self.assertRaises(TimeoutError):
                        await mgr.acquire_lease("imgenhance:j2", tool_id="imgenhancepop", wait_timeout_sec=0.25)

                    hb = await mgr.heartbeat_lease(lease1["lease_id"], extend_sec=5.0)
                    self.assertTrue(hb["ok"])
                    bad_hb = await mgr.heartbeat_lease("missing_lease")
                    self.assertFalse(bad_hb["ok"])

                    async def delayed_release():
                        await asyncio.sleep(0.15)
                        return await mgr.release_lease(lease1["lease_id"])

                    rel_task = asyncio.create_task(delayed_release())
                    lease2 = await mgr.acquire_lease("imgenhance:j2", tool_id="imgenhancepop", wait_timeout_sec=2.0)
                    rel_res = await rel_task
                    self.assertTrue(rel_res["released"])
                    self.assertTrue(lease2["ok"])
                    self.assertEqual(mgr.snapshot()["holder"], "imgenhance:j2")

                    await mgr.release_lease(lease2["lease_id"])
                    await asyncio.sleep(0.35)
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")
                    self.assertEqual(mgr.snapshot()["jobs_served"], 2)

                    # TTL expiration watchdog test
                    lease3 = await mgr.acquire_lease("stale:j3", tool_id="kggl-transcriber", ttl_sec=2.0)
                    self.assertTrue(lease3["ok"])
                    await asyncio.sleep(3.4)
                    self.assertIsNone(mgr.snapshot()["active_lease"])
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")
                finally:
                    await mgr.stop()

        asyncio.run(run())

    def test_hub_gpu_slot_and_lease_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            with patch.dict(
                os.environ,
                {"DEMIURGOS_GPU_GUARD": "1", "DEMIURGOS_GPU_GUARD_SIM": "1"},
                clear=False,
            ):
                app = create_app(settings)
                with TestClient(app) as client:
                    res = client.get("/_demiurgos/api/gpu-slot")
                    self.assertEqual(res.status_code, 200)
                    body = res.json()
                    self.assertTrue(body["enabled"])
                    self.assertEqual(body["state"], "idle_computing")
                    self.assertAlmostEqual(body["target_vram_pct"], 0.40, places=2)

                    acq = client.post(
                        "/_demiurgos/api/gpu-lease/acquire",
                        json={"holder": "voice:job1", "tool_id": "voice-cloner-soli", "ttl_sec": 30.0},
                    )
                    self.assertEqual(acq.status_code, 200)
                    lease_id = acq.json()["lease_id"]

                    during = client.get("/_demiurgos/api/gpu-slot").json()
                    self.assertEqual(during["state"], "leased")
                    self.assertEqual(during["holder"], "voice:job1")

                    hb = client.post(
                        "/_demiurgos/api/gpu-lease/heartbeat",
                        json={"lease_id": lease_id, "extend_sec": 45.0},
                    )
                    self.assertEqual(hb.status_code, 200)
                    self.assertTrue(hb.json()["ok"])

                    miss = client.post(
                        "/_demiurgos/api/gpu-lease/heartbeat",
                        json={"lease_id": "nonexistent"},
                    )
                    self.assertEqual(miss.status_code, 404)

                    contend = client.post(
                        "/_demiurgos/api/gpu-lease/acquire",
                        json={"holder": "other", "wait_timeout_sec": 0.2},
                    )
                    self.assertEqual(contend.status_code, 408)

                    rel = client.post(
                        "/_demiurgos/api/gpu-lease/release",
                        json={"lease_id": lease_id},
                    )
                    self.assertEqual(rel.status_code, 200)
                    self.assertTrue(rel.json()["released"])

                    upd = client.post(
                        "/_demiurgos/api/gpu-slot/config",
                        json={"paused": True, "workload": "math_pde", "target_vram_pct": 0.45},
                    )
                    self.assertEqual(upd.status_code, 200)
                    upd_body = upd.json()
                    self.assertTrue(upd_body["paused"])
                    self.assertEqual(upd_body["state"], "paused")
                    self.assertEqual(upd_body["workload"], "math_pde")
                    self.assertAlmostEqual(upd_body["target_vram_pct"], 0.45, places=2)

                    resumed = client.post(
                        "/_demiurgos/api/gpu-slot/config",
                        json={"paused": False},
                    )
                    self.assertEqual(resumed.status_code, 200)
                    self.assertFalse(resumed.json()["paused"])
                    self.assertEqual(resumed.json()["state"], "idle_computing")

    def test_lease_client_sync_and_async_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            port = find_free_port(18350, 18350, 18399)
            settings.port = port
            with patch.dict(
                os.environ,
                {"DEMIURGOS_GPU_GUARD": "1", "DEMIURGOS_GPU_GUARD_SIM": "1"},
                clear=False,
            ):
                app = create_app(settings)
                config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
                server = uvicorn.Server(config)
                thread = threading.Thread(target=server.run, daemon=True)
                thread.start()
                try:
                    hub_url = f"http://127.0.0.1:{port}"
                    # Wait for ephemeral hub startup
                    for _ in range(50):
                        try:
                            with hub_gpu_lease_sync("probe", hub_url=hub_url, ttl_sec=5.0) as lid:
                                if lid:
                                    break
                        except Exception:
                            pass
                        time.sleep(0.1)

                    with hub_gpu_lease_sync("transcriber:sync", tool_id="kggl-transcriber", hub_url=hub_url) as lid:
                        self.assertIsNotNone(lid)
                        snap = app.state.hub.gpu_guard.snapshot()
                        self.assertEqual(snap["state"], "leased")
                        self.assertEqual(snap["holder"], "transcriber:sync")

                    async def run_async_check():
                        async with hub_gpu_lease("voice:async", tool_id="voice-cloner-soli", hub_url=hub_url) as lid:
                            self.assertIsNotNone(lid)
                            snap = app.state.hub.gpu_guard.snapshot()
                            self.assertEqual(snap["state"], "leased")
                            self.assertEqual(snap["holder"], "voice:async")

                    asyncio.run(run_async_check())
                    time.sleep(1.0)
                    self.assertEqual(app.state.hub.gpu_guard.snapshot()["state"], "idle_computing")

                    # Standalone / unreachable Hub fail-open behavior
                    with hub_gpu_lease_sync("standalone", hub_url="") as lid:
                        self.assertIsNone(lid)
                    with hub_gpu_lease_sync("unreachable", hub_url="http://127.0.0.1:1") as lid:
                        self.assertIsNone(lid)
                finally:
                    server.should_exit = True
                    thread.join(timeout=5)

    def test_slot_activation_keeps_idle_computing_and_eviction_clears_lease(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                settings = make_settings(Path(tmp))
                add_fake_tool(settings, "fake-tool", preferred_port=find_free_port(18210, 18200, 18240))
                loader = ManifestLoader(settings.manifests_dir, project_root=settings.root)
                gpu = GpuSampler()
                mgr = GpuSlotManager(
                    worker_script=WORKER_SCRIPT,
                    venv_base=settings.workspace,
                    enabled=True,
                    rearm_delay_s=0.15,
                    evict_timeout_s=1.5,
                    allow_cpu_sim=True,
                )
                slots = SlotManager(settings, loader, gpu, ready_probe, gpu_guard=mgr)
                await mgr.start()
                try:
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")

                    snap = await slots.activate("fake-tool")
                    self.assertEqual(snap["state"], "RUNNING")
                    # Opening tool UI must NOT suspend the idle engine
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")

                    # Simulate leaked GPU lease from active tool, then evict slot
                    lease = await mgr.acquire_lease("fake-tool:stuck", tool_id="fake-tool")
                    self.assertEqual(mgr.snapshot()["state"], "leased")
                    self.assertTrue(lease["ok"])

                    evicted = await slots.evict()
                    self.assertEqual(evicted["status"], "evicted")
                    self.assertIsNone(mgr.snapshot()["active_lease"])
                    await asyncio.sleep(0.35)
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")
                finally:
                    await slots.shutdown()
                    await mgr.stop()

        asyncio.run(run())

    def test_watchdog_self_heals_if_idle_worker_missing(self):
        async def run():
            with tempfile.TemporaryDirectory() as tmp:
                mgr = GpuSlotManager(
                    worker_script=WORKER_SCRIPT,
                    venv_base=Path(tmp),
                    enabled=True,
                    rearm_delay_s=0.15,
                    evict_timeout_s=1.5,
                    allow_cpu_sim=True,
                )
                await mgr.start()
                try:
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")
                    # Simulate idle worker unexpectedly dying while no lease is held
                    await mgr._evict_idle_worker(count_eviction=False)
                    mgr._state = "idle_computing"
                    self.assertIsNone(mgr._idle_proc)
                    await asyncio.sleep(1.4)
                    self.assertEqual(mgr.snapshot()["state"], "idle_computing")
                    self.assertIsNotNone(mgr._idle_proc)
                    self.assertIsNone(mgr._idle_proc.returncode)
                finally:
                    await mgr.stop()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
