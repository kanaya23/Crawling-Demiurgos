"""Isolated Voice Conversion worker supporting Seed-VC v2 and ChatterboxVC."""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import emit_progress, save_wav


def _patch_chatterbox_dtypes() -> None:
    """Fix float64/Half mismatches in S3Tokenizer and VoiceEncoder under numpy 2.x + AMP FP16."""
    import torch.nn.functional as F
    from chatterbox.models.s3tokenizer.s3tokenizer import S3_HOP, S3Tokenizer
    from chatterbox.models.voice_encoder.voice_encoder import VoiceEncoder

    def safe_log_mel_spectrogram(self, audio, padding: int = 0):
        with torch.amp.autocast("cuda", enabled=False):
            if not torch.is_tensor(audio):
                audio = torch.from_numpy(audio)
            audio = audio.to(self.device).float()
            if padding > 0:
                audio = F.pad(audio, (0, padding))
            stft = torch.stft(
                audio,
                self.n_fft,
                S3_HOP,
                window=self.window.to(self.device, dtype=torch.float32),
                return_complex=True,
            )
            magnitudes = stft[..., :-1].abs() ** 2
            mel_spec = self._mel_filters.to(self.device, dtype=magnitudes.dtype) @ magnitudes
            log_spec = torch.clamp(mel_spec, min=1e-10).log10()
            log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
            return (log_spec + 4.0) / 4.0

    orig_ve_forward = VoiceEncoder.forward

    def safe_ve_forward(self, mels):
        with torch.amp.autocast("cuda", enabled=False):
            mels = mels.to(self.lstm.weight_ih_l0.dtype)
            return orig_ve_forward(self, mels)

    S3Tokenizer.log_mel_spectrogram = safe_log_mel_spectrogram
    VoiceEncoder.forward = safe_ve_forward


def run_seedvc2(src_wav: str, ref_wav: str, out_wav: str, mode: str, seedvc_repo: str) -> dict:
    repo_dir = os.path.abspath(seedvc_repo)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)

    is_max_disguise = mode == "max_disguise"
    steps = 25 if is_max_disguise else 12
    convert_style = bool(is_max_disguise)
    use_fp16 = not is_max_disguise and torch.cuda.is_available()

    emit_progress(20, f"Loading Seed-VC v2 ({steps} steps, style={'ON' if convert_style else 'OFF'})")
    orig_cwd = os.getcwd()
    os.chdir(repo_dir)
    try:
        import inference_v2

        inference_v2.dtype = torch.float16 if use_fp16 else torch.float32
        args = SimpleNamespace(
            source=src_wav,
            target=ref_wav,
            output=os.path.dirname(out_wav),
            diffusion_steps=steps,
            length_adjust=1.0,
            compile=False,
            intelligibility_cfg_rate=0.7,
            similarity_cfg_rate=0.7,
            top_p=0.9,
            temperature=1.0,
            repetition_penalty=1.0,
            convert_style=convert_style,
            anonymization_only=False,
            ar_checkpoint_path=None,
            cfm_checkpoint_path=None,
        )
        inference_v2.vc_wrapper_v2 = inference_v2.load_v2_models(args)
        emit_progress(60, "Transforming vocal identity")
        with torch.inference_mode():
            sr, wav = inference_v2.convert_voice_v2(src_wav, ref_wav, args)
    finally:
        os.chdir(orig_cwd)

    emit_progress(92, "Writing transformed audio")
    return save_wav(out_wav, wav, int(sr))


def run_chatterbox_vc(src_wav: str, ref_wav: str, out_wav: str) -> dict:
    from chatterbox.vc import ChatterboxVC

    emit_progress(20, "Loading ChatterboxVC (AMP FP16)")
    _patch_chatterbox_dtypes()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ChatterboxVC.from_pretrained(device)

    emit_progress(60, "Applying natural-cadence voice conversion")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        wav = model.generate(audio=src_wav, target_voice_path=ref_wav)

    arr = wav.detach().float().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav)
    emit_progress(92, "Writing converted audio")
    return save_wav(out_wav, arr, int(model.sr))


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated voice conversion worker")
    parser.add_argument("--engine", required=True, choices=["seedvc2", "chatterbox"])
    parser.add_argument("--mode", default="identity", choices=["identity", "max_disguise", "natural"])
    parser.add_argument("--src", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seedvc-repo", default="/content/studio_repos/seed-vc")
    parser.add_argument("--result-json", required=True)
    args = parser.parse_args()

    if args.engine == "seedvc2":
        meta = run_seedvc2(args.src, args.ref, args.out, args.mode, args.seedvc_repo)
    else:
        meta = run_chatterbox_vc(args.src, args.ref, args.out)

    os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
    with open(args.result_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    emit_progress(100, "Transformation complete")


if __name__ == "__main__":
    main()
