from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "kggl-Transcriber"))
sys.path.insert(0, str(ROOT / "tools"))

import dual_gpu_engine as engine  # noqa: E402


class TranscriberEngineTests(unittest.TestCase):
    def test_timestamp_formats(self):
        self.assertEqual(engine.format_timestamp(3661.5), "01:01:01.500")
        self.assertEqual(engine.format_timestamp(3661.5, srt_format=True), "01:01:01,500")

    def test_academic_task_schema(self):
        segments = [
            {"start": 1.0, "end": 3.0, "text": "Jangan lupa tugas minggu depan."},
            {"start": 4.0, "end": 6.0, "text": "Ini bukan pengumuman."},
        ]
        tasks = engine.scan_academic_tasks(segments)
        self.assertEqual(len(tasks), 1)
        self.assertIn("keywords", tasks[0])
        self.assertIn("quote", tasks[0])
        self.assertIn("tugas", tasks[0]["keywords"])
        self.assertIn("tugas", tasks[0]["quote"])

    def test_srt_output(self):
        srt = engine.to_srt([{"start": 1.0, "end": 2.5, "text": "Halo."}])
        self.assertIn("00:00:01,000 --> 00:00:02,500", srt)
        self.assertIn("Halo.", srt)

    def test_prompt_engineering(self):
        self.assertIn("matematika", engine.build_engineered_prompt("id", "matematika").lower())
        self.assertIn("python", engine.build_engineered_prompt("en", "coding").lower())
        custom = engine.build_engineered_prompt("id", "sejarah perang dunia")
        self.assertIn("sejarah perang dunia", custom)


class ServerHelperTests(unittest.TestCase):
    def test_transcriber_safe_name(self):
        import server_app as transcriber

        self.assertEqual(transcriber._safe_name("../../evil.mp4"), "evil.mp4")
        self.assertEqual(transcriber._safe_name(""), "upload")

    def test_image_safe_name(self):
        from IMGenhancePOP import server as image_server

        self.assertEqual(image_server._safe_name("../../evil.png"), "evil.png")
        self.assertEqual(image_server._safe_name(""), "image.png")

    def test_image_public_job_shape(self):
        from IMGenhancePOP import server as image_server

        job = {
            "job_id": "abc",
            "status": "queued",
            "percent": 0,
            "progress": "Queued",
            "error": None,
            "results": [],
            "logs": ["hello"],
            "seq": 1,
            "created_at": 0,
            "finished_at": None,
            "engine": None,
            "engine_error": None,
        }
        public = image_server._public_job(job)
        self.assertEqual(public["job_id"], "abc")
        self.assertEqual(public["progress"], "Queued")
        self.assertIn("results", public)

    def test_tool_workfolder_output_dirs(self):
        import server_app as transcriber
        from IMGenhancePOP import server as image_server

        self.assertTrue(str(image_server.OUTPUT_DIR).replace("\\", "/").endswith("imgenhancepop"))
        self.assertTrue(str(transcriber.OUTPUT_DIR).replace("\\", "/").endswith("kggl-transcriber"))

    def test_hypir_engine_defaults_to_fp16(self):
        from unittest.mock import MagicMock
        import IMGenhancePOP.hypir_engine as hypir_mod

        mock_torch = MagicMock()
        mock_torch.float16 = "float16_type"
        mock_torch.bfloat16 = "bfloat16_type"
        mock_torch.float32 = "float32_type"

        orig_avail = hypir_mod.TORCH_AVAILABLE
        orig_torch = getattr(hypir_mod, "torch", None)
        try:
            hypir_mod.TORCH_AVAILABLE = True
            hypir_mod.torch = mock_torch

            engine = hypir_mod.HYPIREngine()
            self.assertEqual(engine.dtype, "float16_type")

            # Verify explicit bf16 fallback option if needed
            engine_bf16 = hypir_mod.HYPIREngine(fp16=False, use_bfloat16=True)
            self.assertEqual(engine_bf16.dtype, "bfloat16_type")
        finally:
            hypir_mod.TORCH_AVAILABLE = orig_avail
            hypir_mod.torch = orig_torch


class VoiceSelectorHeuristicTests(unittest.TestCase):
    def test_prefers_phonetic_and_pitch_diversity_over_monotone_clarity(self):
        import importlib.util
        import numpy as np
        from unittest.mock import MagicMock

        worker_path = ROOT / "tools" / "voice-cloner-soli" / "workers" / "worker_speechsep.py"
        stubs = {}
        for mod_name in ("soundfile", "torch"):
            if mod_name not in sys.modules:
                stubs[mod_name] = MagicMock()
                sys.modules[mod_name] = stubs[mod_name]
        try:
            spec = importlib.util.spec_from_file_location("_test_worker_speechsep", worker_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            # Synthetic 16kHz audio sweeping 110Hz (low) -> 220Hz (high, 12 semitones)
            sr = 16000
            t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
            freq = np.where(t < 1.0, 110.0, 220.0)
            phase = 2.0 * np.pi * np.cumsum(freq) / sr
            sig = (0.25 * np.sin(phase)).astype(np.float32)
            pitch = mod._analyze_segment_pitch(sig, sr=sr)
            self.assertGreater(pitch["f0_high_hz"], 190.0)
            self.assertLess(pitch["f0_low_hz"], 130.0)
            self.assertGreater(pitch["pitch_span_st"], 8.0)

            segments = [
                # Cluster A: slightly higher raw clarity (97%), but repetitive letters and flat monotone pitch (0.5 st)
                {"id": 0, "start_s": 0.0, "end_s": 4.5, "duration_s": 4.5, "text": "aaa aaa aaa aaa aaa", "score": 97, "f0_low_hz": 140.0, "f0_high_hz": 144.0, "pitch_span_st": 0.5},
                {"id": 1, "start_s": 4.8, "end_s": 9.5, "duration_s": 4.7, "text": "aaa eee aaa eee aaa", "score": 97, "f0_low_hz": 141.0, "f0_high_hz": 145.0, "pitch_span_st": 0.5},
                # Cluster B: slightly lower raw clarity (91%), rich alphabet/phonemes + natural highs & lows (8.5 st)
                {"id": 2, "start_s": 20.0, "end_s": 24.8, "duration_s": 4.8, "text": "Saya juga respek dengan kualitas proyek baru kita", "score": 91, "f0_low_hz": 115.0, "f0_high_hz": 185.0, "pitch_span_st": 8.2},
                {"id": 3, "start_s": 25.0, "end_s": 30.0, "duration_s": 5.0, "text": "Bentuk vokal jelas membawa variasi nada tinggi dan rendah", "score": 91, "f0_low_hz": 120.0, "f0_high_hz": 200.0, "pitch_span_st": 8.8},
            ]
            picked = mod._pick_recommended_ids(
                segments,
                target_text="Saya jugak rispek sama dusat, sangat mantap ya",
            )
            self.assertEqual(picked, [2, 3])
        finally:
            for mod_name in stubs:
                sys.modules.pop(mod_name, None)


if __name__ == "__main__":
    unittest.main()
