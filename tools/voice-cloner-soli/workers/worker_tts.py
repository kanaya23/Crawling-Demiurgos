"""Isolated SoLi-tuned OmniVoice TTS cloning & dubbing worker (FP16, 16 or 8 steps)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import emit_progress, save_wav


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniVoice FP16 zero-shot TTS worker")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--ref-text", default="")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--lang", default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--result-json", required=True)
    args = parser.parse_args()

    emit_progress(10, "Importing OmniVoice engine")
    from omnivoice import OmniVoice, OmniVoiceGenerationConfig

    emit_progress(20, f"Loading OmniVoice (FP16, {args.steps} steps)")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=device, dtype=dtype).to(dtype=dtype)
    sr = int(getattr(model, "sampling_rate", 24000))
    gen_cfg = OmniVoiceGenerationConfig(num_step=args.steps)

    kwargs = {
        "text": args.text,
        "ref_audio": args.ref,
        "ref_text": args.ref_text if args.ref_text else None,
        "generation_config": gen_cfg,
    }
    if args.lang and args.lang.lower() != "auto":
        kwargs["language"] = args.lang
    if args.duration is not None and args.duration > 0:
        kwargs["duration"] = float(args.duration)
    if args.speed is not None and args.speed > 0:
        kwargs["speed"] = float(args.speed)

    emit_progress(55, "Synthesizing cloned voice")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        wavs = model.generate(**kwargs)

    emit_progress(90, "Writing output audio")
    meta = save_wav(args.out, wavs[0], sr)

    os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
    with open(args.result_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    emit_progress(100, "Synthesis complete")


if __name__ == "__main__":
    main()
