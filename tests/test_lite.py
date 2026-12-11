from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from demiurgos.app import create_app
from demiurgos.config import Settings
from demiurgos.manifests import ManifestLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "kggl-Transcriber"))
import dual_gpu_engine as transcriber_engine  # noqa: E402


class DemiurgosLiteTests(unittest.TestCase):
    def test_lite_manifests_exclude_t4isp_and_fit_single_t4(self):
        loader = ManifestLoader(ROOT / "manifests_lite", project_root=ROOT)
        self.assertEqual(loader.errors, [])
        ids = {m.tool_id for m in loader.get_all()}
        self.assertEqual(ids, {"kggl-transcriber", "imgenhancepop", "voice-cloner-soli"})
        voice_manifest = loader.get("voice-cloner-soli")
        self.assertIsNotNone(voice_manifest)
        self.assertIn("SoLi-optimized", voice_manifest.badges)
        for manifest in loader.get_all():
            self.assertTrue(manifest.valid, manifest.errors)
            self.assertLessEqual(manifest.vram_gb, 12)
            self.assertTrue(manifest.entrypoint_path().is_file())
            self.assertNotIn("av<14", manifest.install["pip_packages"])

    def test_lite_is_default_and_non_lite_coming_soon(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env_clean = dict(os.environ)
            env_clean.pop("DEMIURGOS_LITE", None)
            env_clean["DEMIURGOS_WORKSPACE"] = str(tmp_path / "ws")
            env_clean["DEMIURGOS_WORKFOLDER"] = str(tmp_path / "wf")
            with patch.dict(os.environ, env_clean, clear=True):
                settings = Settings.from_env()
                self.assertTrue(settings.lite)
                self.assertEqual(settings.non_lite_status, "coming_soon")
                self.assertEqual(settings.manifests_dir, ROOT / "manifests_lite")

    def test_lite_app_state_and_health(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "DEMIURGOS_LITE": "1",
                    "DEMIURGOS_WORKSPACE": str(tmp_path / "ws"),
                    "DEMIURGOS_WORKFOLDER": str(tmp_path / "wf"),
                },
                clear=False,
            ):
                settings = Settings.from_env(lite=True)
                self.assertTrue(settings.lite)
                self.assertEqual(settings.manifests_dir, ROOT / "manifests_lite")
                app = create_app(settings)
                with TestClient(app) as client:
                    health = client.get("/_demiurgos/api/health").json()
                    self.assertTrue(health["lite"])
                    self.assertEqual(health["non_lite_status"], "coming_soon")
                    state = client.get("/_demiurgos/api/state").json()
                    self.assertTrue(state["server"]["lite"])
                    self.assertEqual(state["server"]["non_lite_status"], "coming_soon")
                    self.assertTrue(state["disk"]["available"])
                    self.assertEqual(
                        {tool["id"] for tool in state["tools"]},
                        {"kggl-transcriber", "imgenhancepop", "voice-cloner-soli"},
                    )

    def test_transcriber_clamps_to_single_gpu_in_lite_mode(self):
        with patch.dict(os.environ, {"DEMIURGOS_LITE": "1", "WHISPER_BATCH_SIZE": "6"}, clear=False):
            with patch.object(transcriber_engine, "_detect_cuda_device_count", return_value=2):
                eng = transcriber_engine.DualGPUTranscriber(
                    model_size="large-v3-turbo",
                    gpu_indices=(0, 1),
                )
            self.assertEqual(eng.gpu_indices, (0,))
            self.assertEqual(eng.default_batch_size, 6)
            with patch.object(eng, "transcribe_single", return_value={"ok": True}) as mock_single:
                res = eng.transcribe_single_split("dummy.wav")
                self.assertEqual(res, {"ok": True})
                mock_single.assert_called_once()

    def test_launcher_notebooks_valid_python_and_complete(self):
        for nb_name, expected_steps in (
            ("demiurgos_lite_colab.ipynb", ("[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]")),
            ("demiurgos_launcher.ipynb", ("[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]")),
        ):
            nb_path = ROOT / nb_name
            self.assertTrue(nb_path.is_file(), f"Missing {nb_name}")
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            code_cells = [c for c in data["cells"] if c.get("cell_type") == "code"]
            self.assertEqual(len(code_cells), 5, f"{nb_name} should have 5 code cells")
            joined = "\n".join(
                "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
                for c in code_cells
            )
            for marker in expected_steps:
                self.assertIn(marker, joined, f"{nb_name} missing {marker}")
            for idx, cell in enumerate(code_cells, start=1):
                src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
                compile(src, f"{nb_name}:cell{idx}", "exec")

        lite_nb = json.loads((ROOT / "demiurgos_lite_colab.ipynb").read_text(encoding="utf-8"))
        lite_code = [c for c in lite_nb["cells"] if c.get("cell_type") == "code"]
        cell3 = "".join(lite_code[2]["source"])
        for leaked_pkg in ("faster-whisper", "yt-dlp", "aiofiles", "soundfile", "libsox-fmt-all"):
            self.assertNotIn(leaked_pkg, cell3, f"Thin Colab notebook leaked tool dep {leaked_pkg}")
        cell4 = "".join(lite_code[3]["source"])
        self.assertIn("DEMIURGOS_GPU_IDLE_TARGET_VRAM_PCT", cell4)
        self.assertIn("0.40", cell4)


if __name__ == "__main__":
    unittest.main()
