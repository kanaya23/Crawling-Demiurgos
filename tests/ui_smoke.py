"""Optional Playwright smoke test for the dashboard iframe handover.

Run with the local supervisor on :8000. It intercepts the state/activate API so
no real GPU tool is required.
"""

from __future__ import annotations

import asyncio
import copy
import json

import requests
from playwright.async_api import async_playwright


def base_state() -> dict:
    return requests.get("http://127.0.0.1:8000/_demiurgos/api/state", timeout=10).json()


def fake_tool(source: dict, tool_id: str, name: str, port: int) -> dict:
    tool = copy.deepcopy(source)
    tool["id"] = tool_id
    tool["name"] = name
    tool["status"] = "READY"
    tool["errors"] = []
    tool["install"] = {
        "ready": True,
        "missing_modules": [],
        "missing_packages": [],
        "steps": [
            {"id": "python", "label": "Python modules", "done": True, "detail": "all present"},
            {"id": "git", "label": "Repositories", "done": True, "detail": "present"},
            {"id": "weights", "label": "Model weights", "done": True, "detail": "present"},
        ],
    }
    tool["runtime"] = dict(tool["runtime"])
    tool["runtime"]["preferred_port"] = port
    return tool


async def main() -> int:
    state = base_state()
    source = state["tools"][0]
    state["tools"] = [
        fake_tool(source, "tool-a", "Tool A", 8101),
        fake_tool(source, "tool-b", "Tool B", 8102),
    ]
    state["slot"] = {
        "state": "IDLE",
        "tool_id": None,
        "tool_name": None,
        "port": None,
        "pid": None,
        "generation": 0,
        "healthy": False,
        "log_tail": [],
        "last_eviction": None,
    }
    generation = {"value": 0}

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        page = await browser.new_page(viewport={"width": 1600, "height": 1000})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )

        async def state_route(route):
            await route.fulfill(status=200, content_type="application/json", body=json.dumps(state))

        async def activate_route(route):
            body = json.loads(route.request.post_data or "{}")
            tool_id = body.get("tool_id")
            tool = next(item for item in state["tools"] if item["id"] == tool_id)
            generation["value"] += 1
            state["slot"] = {
                "state": "RUNNING",
                "tool_id": tool_id,
                "tool_name": tool["name"],
                "port": tool["runtime"]["preferred_port"],
                "pid": 4242,
                "generation": generation["value"],
                "healthy": True,
                "log_tail": ["fake health ok"],
                "last_eviction": None,
            }
            await route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True, "slot": state["slot"]}))

        await page.route("**/_demiurgos/api/state", state_route)
        await page.route("**/_demiurgos/api/slot/activate", activate_route)

        await page.goto("http://127.0.0.1:8000/", wait_until="networkidle")
        first = page.locator(".tool-card").first
        await first.click()
        await page.locator("#drawer-action").click()
        await page.wait_for_function(
            "() => { const f = document.getElementById('tool-iframe'); return f && f.src.includes('slot=tool-a'); }",
            timeout=10000,
        )
        first_src = await page.locator("#tool-iframe").get_attribute("src")
        print("first iframe:", first_src)

        await page.evaluate("window.showCatalogView()")
        await page.wait_for_timeout(400)
        await page.locator(".tool-card").nth(1).click()
        await page.locator("#drawer-action").click()
        await page.wait_for_function(
            "() => { const f = document.getElementById('tool-iframe'); return f && f.src.includes('slot=tool-b'); }",
            timeout=10000,
        )
        second_src = await page.locator("#tool-iframe").get_attribute("src")
        print("second iframe:", second_src)
        assert first_src != second_src, "iframe did not reload for the new slot"
        assert "gen=1" in first_src and "gen=2" in second_src
        assert errors == [], f"browser errors: {errors}"
        await browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
