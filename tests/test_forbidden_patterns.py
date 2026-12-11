from __future__ import annotations

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent.parent
STATIC_JS = ROOT / "static" / "js"
TEMPLATES = ROOT / "templates"


class ForbiddenPatternTests(unittest.TestCase):
    def test_no_tool_ids_in_dashboard_js(self):
        """Dashboard JS must be generic and dynamically load tools from manifest/state."""
        dashboard_files = [STATIC_JS / "demiurgos.js", STATIC_JS / "art.js"]
        tool_id_patterns = [
            re.compile(r"\bimgenhancepop\b", re.IGNORECASE),
            re.compile(r"\bkggl[-_]transcriber\b", re.IGNORECASE),
        ]
        matches = []
        for file_path in dashboard_files:
            content = file_path.read_text(encoding="utf-8")
            for pattern in tool_id_patterns:
                for match in pattern.finditer(content):
                    line_no = content[:match.start()].count("\n") + 1
                    matches.append(f"{file_path.name}:{line_no} -> {match.group(0)}")
        self.assertEqual(matches, [], f"Forbidden tool ID found in dashboard JS: {matches}")

    def test_no_payload_pct(self):
        """Installer contract uses 'percent', not 'payload.pct'."""
        files = [STATIC_JS / "demiurgos.js", STATIC_JS / "art.js", TEMPLATES / "index.html"]
        pct_pattern = re.compile(r"payload\.pct")
        matches = []
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            for match in pct_pattern.finditer(content):
                line_no = content[:match.start()].count("\n") + 1
                matches.append(f"{file_path.name}:{line_no}")
        self.assertEqual(matches, [], f"Forbidden payload.pct pattern found: {matches}")

    def test_no_phase_complete(self):
        """Installer contract uses 'done', not 'complete'."""
        files = [STATIC_JS / "demiurgos.js", STATIC_JS / "art.js", TEMPLATES / "index.html"]
        phase_pattern = re.compile(r"phase\s*===?\s*['\"]complete['\"]")
        matches = []
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            for match in phase_pattern.finditer(content):
                line_no = content[:match.start()].count("\n") + 1
                matches.append(f"{file_path.name}:{line_no}")
        self.assertEqual(matches, [], f"Forbidden phase complete pattern found: {matches}")

    def test_no_tool_port_in_dashboard_js(self):
        """Dashboard must proxy through /app instead of accessing tool.port directly."""
        files = [STATIC_JS / "demiurgos.js", STATIC_JS / "art.js", TEMPLATES / "index.html"]
        port_pattern = re.compile(r"tool\.port\b")
        matches = []
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            for match in port_pattern.finditer(content):
                line_no = content[:match.start()].count("\n") + 1
                matches.append(f"{file_path.name}:{line_no}")
        self.assertEqual(matches, [], f"Forbidden tool.port pattern found: {matches}")


if __name__ == "__main__":
    unittest.main()
