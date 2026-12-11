from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from demiurgos.app import create_app
from support import add_fake_tool, make_settings


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.settings = make_settings(cls.tmp)
        add_fake_tool(cls.settings, "fake-a", preferred_port=18210)
        add_fake_tool(cls.settings, "fake-b", preferred_port=18211)
        add_fake_tool(
            cls.settings,
            "fake-missing",
            preferred_port=18212,
            missing_module="definitely_missing_module_xyz",
        )
        cls.app = create_app(cls.settings)
        cls.client = TestClient(cls.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        cls.tmpdir.cleanup()

    def test_health_and_state(self):
        health = self.client.get("/_demiurgos/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        state = self.client.get("/_demiurgos/api/state").json()
        self.assertIn("server", state)
        self.assertIn("gpu", state)
        self.assertIn("slot", state)
        self.assertIn("tunnel", state)
        ids = {tool["id"] for tool in state["tools"]}
        self.assertEqual(ids, {"fake-a", "fake-b", "fake-missing"})
        missing = [tool for tool in state["tools"] if tool["id"] == "fake-missing"][0]
        self.assertEqual(missing["status"], "NOT_INSTALLED")

    def test_dashboard_and_static(self):
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("DEMIURGOS", root.text)
        self.assertIn("One notebook.", root.text)
        css = self.client.get("/static/css/demiurgos.css")
        self.assertEqual(css.status_code, 200)
        self.assertIn("--ground", css.text)
        catalog = self.client.get("/static/art/catalog.json")
        self.assertEqual(catalog.status_code, 200)
        self.assertEqual(len(catalog.json()["plates"]), 36)

    def test_idle_app_page(self):
        response = self.client.get("/app")
        self.assertEqual(response.status_code, 200)
        self.assertIn("NO OCCUPANT", response.text)

    def test_activation_proxy_and_eviction(self):
        response = self.client.post("/_demiurgos/api/slot/activate", json={"tool_id": "fake-a"})
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload["ok"])
        slot = payload["slot"]
        self.assertEqual(slot["state"], "RUNNING")
        self.assertEqual(slot["tool_id"], "fake-a")
        self.assertEqual(slot["generation"], 1)

        page = self.client.get("/app")
        self.assertEqual(page.status_code, 200)
        self.assertIn("FAKE TOOL", page.text)

        api = self.client.post("/api/echo", content=b"hello")
        self.assertEqual(api.status_code, 200)
        self.assertEqual(api.json()["echo"], "hello")

        state = self.client.get("/_demiurgos/api/state").json()
        self.assertEqual(state["slot"]["state"], "RUNNING")
        self.assertEqual(state["slot"]["generation"], 1)

        evicted = self.client.post("/_demiurgos/api/slot/evict")
        self.assertEqual(evicted.status_code, 200)
        self.assertEqual(evicted.json()["slot"]["state"], "IDLE")

    def test_not_installed_activation_is_409(self):
        response = self.client.post("/_demiurgos/api/slot/activate", json={"tool_id": "fake-missing"})
        self.assertEqual(response.status_code, 409)
        body = response.json()
        self.assertEqual(body["code"], "TOOL_NOT_INSTALLED")
        self.assertIn("missing_modules", body["details"])

    def test_legacy_aliases(self):
        tools = self.client.get("/_demiurgos/api/tools")
        self.assertEqual(tools.status_code, 200)
        data = tools.json()
        self.assertEqual(len(data["tools"]), 3)
        self.assertIn("status_info", data["tools"][0])
        self.assertIn("port", data["tools"][0])
        tool = self.client.get("/_demiurgos/api/tool/fake-a")
        self.assertEqual(tool.status_code, 200)
        self.assertEqual(tool.json()["manifest"]["id"], "fake-a")
        self.assertEqual(self.client.get("/_demiurgos/api/tool/nope").status_code, 404)
        gpus = self.client.get("/_demiurgos/api/gpus")
        self.assertEqual(gpus.status_code, 200)
        self.assertIn("gpus", gpus.json())

    def test_install_events_contract(self):
        start = self.client.post("/_demiurgos/api/tools/fake-a/install")
        self.assertEqual(start.status_code, 200, start.text)
        job = start.json()
        self.assertEqual(job["status"], "done")
        with self.client.stream("GET", "/_demiurgos/api/install/fake-a/events?after=0") as response:
            body = "".join(response.iter_text())
        self.assertIn('"phase": "done"', body)
        self.assertIn('"done": true', body)
        self.assertIn('"percent": 100', body)

    def test_diagnostics(self):
        response = self.client.get("/_demiurgos/api/diagnostics")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("server", data)
        self.assertIn("tunnel", data)
        self.assertIn("tools", data)


if __name__ == "__main__":
    unittest.main()
