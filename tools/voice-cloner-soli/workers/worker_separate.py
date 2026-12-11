"""Isolated audio-separator worker for layer-by-layer stem extraction (FP16 autocast + streaming chunks)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import emit_progress, save_wav

STREAM_THRESHOLD_S = 150.0
CHUNK_S = 120.0
OVERLAP_S = 2.0


def _match_file(files: list[str], preferred_tokens: list[str], fallback_idx: int = 0) -> str:
    lower_pairs = [(f, os.path.basename(f).lower()) for f in files]
    for tok in preferred_tokens:
        for path, name in lower_pairs:
            if f"({tok})" in name or tok in name:
                return path
    return files[min(fallback_idx, len(files) - 1)]


def _read_stereo_aligned(path: str, target_len: int | None = None) -> tuple[np.ndarray, int]:
    arr, sr = sf.read(path, dtype="float32")
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    if target_len is not None:
        if arr.shape[0] > target_len:
            arr = arr[:target_len]
        elif arr.shape[0] < target_len:
            pad = np.zeros((target_len - arr.shape[0], arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)
    return arr, int(sr)


def _trim_wav_ffmpeg(input_wav: str, out_wav: str, start_s: float | None, end_s: float | None) -> str:
    cmd = ["ffmpeg", "-y"]
    if start_s is not None and start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    if end_s is not None and end_s > 0:
        cmd.extend(["-to", f"{end_s:.3f}"])
    cmd.extend(["-i", input_wav, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", out_wav])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg trim failed: {proc.stderr[-500:]}")
    return out_wav


def _slice_chunk_ffmpeg(input_wav: str, out_wav: str, c_start: float, c_dur: float, sr: int = 44100) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{c_start:.3f}",
        "-t",
        f"{c_dur:.3f}",
        "-i",
        input_wav,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sr),
        "-ac",
        "2",
        out_wav,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg chunk slice failed: {proc.stderr[-400:]}")


def _run_sep(model_filename: str, input_wav: str, tmp_dir: str, out_subdir: str) -> list[str]:
    from audio_separator.separator import Separator

    dest_dir = os.path.join(tmp_dir, out_subdir)
    os.makedirs(dest_dir, exist_ok=True)
    model_dir = os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "/content/studio_models/audio_separator")
    os.makedirs(model_dir, exist_ok=True)

    sep = Separator(
        output_dir=dest_dir,
        output_format="WAV",
        model_file_dir=model_dir,
        use_autocast=torch.cuda.is_available(),
    )
    sep.load_model(model_filename=model_filename)
    raw_outputs = sep.separate(input_wav)
    full_outputs = [p if os.path.isabs(p) else os.path.join(dest_dir, p) for p in raw_outputs]
    del sep
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return full_outputs


def _stitch_and_write_chunk(
    writer: sf.SoundFile,
    arr: np.ndarray,
    prev_tail: np.ndarray | None,
    ov_frames: int,
    is_last: bool,
) -> np.ndarray | None:
    """Crossfade 2s overlap with previous chunk tail and stream completed frames to disk."""
    n = arr.shape[0]
    if prev_tail is None:
        if is_last or n <= ov_frames:
            writer.write(arr)
            return None if is_last else arr
        writer.write(arr[:-ov_frames])
        return arr[-ov_frames:].copy()

    ov = min(ov_frames, prev_tail.shape[0], n)
    if ov > 0:
        fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)[:, None]
        blended = prev_tail[:ov] * (1.0 - fade_in) + arr[:ov] * fade_in
        writer.write(blended)
    if prev_tail.shape[0] > ov:
        writer.write(prev_tail[ov:])
    rem = arr[ov:]
    if is_last or rem.shape[0] <= ov_frames:
        if is_last and rem.shape[0] > 0:
            writer.write(rem)
            return None
        return None if is_last else rem.copy()
    writer.write(rem[:-ov_frames])
    return rem[-ov_frames:].copy()


def _separate_streaming(
    model_filename: str,
    input_wav: str,
    tmp_dir: str,
    stem_specs: list[dict],
    pct_start: int,
    pct_end: int,
    stage_prefix: str,
) -> dict[str, dict]:
    """Stream long files in 120s chunks with 2s crossfade so RAM stays well under 3 GB.

    Each stem_spec dict contains:
      - key: identifier
      - out_path: destination WAV path
      - label / slug: optional metadata for final stems
      - extract(files, target_len) -> (np.ndarray, sr): selects/combines chunk outputs
    """
    from audio_separator.separator import Separator

    total_dur = float(sf.info(input_wav).duration)
    hop_s = CHUNK_S - OVERLAP_S
    starts: list[float] = []
    pos = 0.0
    while pos < total_dur - 0.1:
        starts.append(pos)
        if pos + CHUNK_S >= total_dur - 1e-3:
            break
        pos += hop_s
    if not starts:
        starts = [0.0]

    chunk_work = os.path.join(tmp_dir, f"stream_{abs(hash(stage_prefix)) % 100000}")
    os.makedirs(chunk_work, exist_ok=True)
    model_dir = os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "/content/studio_models/audio_separator")
    os.makedirs(model_dir, exist_ok=True)

    emit_progress(pct_start, f"{stage_prefix}: Loading model...")
    sep = Separator(
        output_dir=chunk_work,
        output_format="WAV",
        model_file_dir=model_dir,
        use_autocast=torch.cuda.is_available(),
    )
    sep.load_model(model_filename=model_filename)

    writers: dict[str, sf.SoundFile] = {}
    tails: dict[str, np.ndarray | None] = {sp["key"]: None for sp in stem_specs}
    srs: dict[str, int] = {}

    try:
        n_chunks = len(starts)
        for idx, c_start in enumerate(starts):
            is_last = idx == (n_chunks - 1)
            c_dur = min(CHUNK_S, max(0.5, total_dur - c_start))
            pct = int(pct_start + ((idx + 0.5) / n_chunks) * max(1, pct_end - pct_start))
            emit_progress(pct, f"{stage_prefix} (chunk {idx + 1}/{n_chunks})")

            c_in = os.path.join(chunk_work, f"chunk_{idx}.wav")
            _slice_chunk_ffmpeg(input_wav, c_in, c_start, c_dur, sr=44100)
            raw_outputs = sep.separate(c_in)
            full_outputs = [p if os.path.isabs(p) else os.path.join(chunk_work, p) for p in raw_outputs]

            for sp in stem_specs:
                key = sp["key"]
                arr, sr = sp["extract"](full_outputs)
                if key not in writers:
                    os.makedirs(os.path.dirname(os.path.abspath(sp["out_path"])), exist_ok=True)
                    writers[key] = sf.SoundFile(sp["out_path"], mode="w", samplerate=sr, channels=2, subtype="PCM_16")
                    srs[key] = sr
                ov_frames = int(OVERLAP_S * sr)
                tails[key] = _stitch_and_write_chunk(writers[key], arr, tails[key], ov_frames, is_last)
                del arr

            for fp in [c_in, *full_outputs]:
                try:
                    os.remove(fp)
                except OSError:
                    pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results: dict[str, dict] = {}
        for sp in stem_specs:
            key = sp["key"]
            if key in writers:
                if tails[key] is not None and tails[key].shape[0] > 0:
                    writers[key].write(tails[key])
                writers[key].close()
                info = sf.info(sp["out_path"])
                results[key] = {
                    "path": os.path.abspath(sp["out_path"]),
                    "duration_s": round(float(info.duration), 3),
                    "sr": int(info.samplerate),
                }
        return results
    finally:
        for w in writers.values():
            try:
                w.close()
            except Exception:
                pass
        del sep
        shutil.rmtree(chunk_work, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _stream_subtract_residual(orig_wav: str, clean_wav: str, out_wav: str) -> dict:
    """Compute (orig - clean) block-by-block in constant memory for clean_room residual."""
    block = 120 * 44100
    with sf.SoundFile(orig_wav, "r") as f_orig, sf.SoundFile(clean_wav, "r") as f_clean:
        sr = int(f_clean.samplerate)
        os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
        with sf.SoundFile(out_wav, mode="w", samplerate=sr, channels=2, subtype="PCM_16") as f_out:
            while True:
                c_blk = f_clean.read(block, dtype="float32", always_2d=True)
                if c_blk.shape[0] == 0:
                    break
                o_blk = f_orig.read(c_blk.shape[0], dtype="float32", always_2d=True)
                if o_blk.shape[1] == 1:
                    o_blk = np.repeat(o_blk, 2, axis=1)
                if c_blk.shape[1] == 1:
                    c_blk = np.repeat(c_blk, 2, axis=1)
                if o_blk.shape[0] < c_blk.shape[0]:
                    pad = np.zeros((c_blk.shape[0] - o_blk.shape[0], 2), dtype=np.float32)
                    o_blk = np.concatenate([o_blk, pad], axis=0)
                f_out.write(np.clip(o_blk[: c_blk.shape[0]] - c_blk, -1.0, 1.0))
    info = sf.info(out_wav)
    return {"path": os.path.abspath(out_wav), "duration_s": round(float(info.duration), 3), "sr": int(info.samplerate)}


def _run_streaming_mode(mode: str, work_input: str, out_dir: str, tmp_dir: str) -> list[dict]:
    stems_meta: list[dict] = []
    # Normalize work_input once to 44.1 kHz stereo PCM if needed so chunk offsets match exactly
    src_info = sf.info(work_input)
    norm_input = work_input
    if src_info.samplerate != 44100 or src_info.channels != 2:
        norm_input = os.path.join(tmp_dir, "norm_44k.wav")
        _trim_wav_ffmpeg(work_input, norm_input, None, None)

    if mode == "vocals_music":
        res = _separate_streaming(
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            norm_input,
            tmp_dir,
            [
                {
                    "key": "voice_dialogue",
                    "out_path": os.path.join(out_dir, "voice_dialogue.wav"),
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["vocals", "vocal"], 0)),
                },
                {
                    "key": "background_music",
                    "out_path": os.path.join(out_dir, "background_music.wav"),
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["instrumental", "other", "no_vocals"], 1)),
                },
            ],
            12,
            96,
            "BS-RoFormer streaming split",
        )
        stems_meta.append({"label": "Voice / Dialogue", "slug": "voice_dialogue", **res["voice_dialogue"]})
        stems_meta.append({"label": "Background Music", "slug": "background_music", **res["background_music"]})

    elif mode == "cinematic_3stem":
        tmp_res = os.path.join(tmp_dir, "pass1_instrumental.wav")
        p1 = _separate_streaming(
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            norm_input,
            tmp_dir,
            [
                {
                    "key": "speech",
                    "out_path": os.path.join(out_dir, "speech.wav"),
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["vocals", "vocal"], 0)),
                },
                {
                    "key": "inst",
                    "out_path": tmp_res,
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["instrumental", "other", "no_vocals"], 1)),
                },
            ],
            10,
            52,
            "Pass 1/2 Speech extraction",
        )

        def _extract_music(fs: list[str]) -> tuple[np.ndarray, int]:
            d_arr, sr_d = _read_stereo_aligned(_match_file(fs, ["drums"], 0))
            b_arr, _ = _read_stereo_aligned(_match_file(fs, ["bass"], 1), target_len=d_arr.shape[0])
            return np.clip(d_arr + b_arr, -1.0, 1.0), sr_d

        p2 = _separate_streaming(
            "htdemucs_ft.yaml",
            tmp_res,
            tmp_dir,
            [
                {
                    "key": "music",
                    "out_path": os.path.join(out_dir, "background_music.wav"),
                    "extract": _extract_music,
                },
                {
                    "key": "ambient_sfx",
                    "out_path": os.path.join(out_dir, "ambient_sfx.wav"),
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["other"], 2)),
                },
            ],
            54,
            96,
            "Pass 2/2 Music & Ambient split",
        )
        stems_meta.append({"label": "Speech", "slug": "speech", **p1["speech"]})
        stems_meta.append({"label": "Background Music", "slug": "music", **p2["music"]})
        stems_meta.append({"label": "Ambient / SFX", "slug": "ambient_sfx", **p2["ambient_sfx"]})

    elif mode == "clean_room":
        tmp_dry = os.path.join(tmp_dir, "pass1_dry.wav")
        _separate_streaming(
            "dereverb_mel_band_roformer_mono_anvuew.ckpt",
            norm_input,
            tmp_dir,
            [
                {
                    "key": "dry",
                    "out_path": tmp_dry,
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["no reverb", "noreverb", "dry", "vocals"], 0)),
                }
            ],
            10,
            48,
            "Pass 1/2 De-Reverb",
        )
        clean_out = os.path.join(out_dir, "cleaned_voice.wav")
        p2 = _separate_streaming(
            "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
            tmp_dry,
            tmp_dir,
            [
                {
                    "key": "cleaned_voice",
                    "out_path": clean_out,
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["dry", "no noise", "nonoise", "vocals"], 0)),
                }
            ],
            50,
            88,
            "Pass 2/2 De-Noise",
        )
        emit_progress(92, "Computing removed room noise layer")
        rem_meta = _stream_subtract_residual(norm_input, clean_out, os.path.join(out_dir, "removed_noise.wav"))
        stems_meta.append({"label": "Cleaned Voice", "slug": "cleaned_voice", **p2["cleaned_voice"]})
        stems_meta.append({"label": "Removed Room & Noise", "slug": "removed_noise", **rem_meta})

    elif mode == "music_6stem":
        mapping = [
            ("Vocals", "vocals", ["vocals"], 0),
            ("Drums", "drums", ["drums"], 1),
            ("Bass", "bass", ["bass"], 2),
            ("Guitar", "guitar", ["guitar"], 3),
            ("Piano", "piano", ["piano"], 4),
            ("Other / Synth", "other", ["other"], 5),
        ]
        specs = [
            {
                "key": slug,
                "out_path": os.path.join(out_dir, f"{slug}.wav"),
                "extract": (lambda tks, fidx: lambda fs: _read_stereo_aligned(_match_file(fs, tks, fidx)))(tokens, idx),
            }
            for _, slug, tokens, idx in mapping
        ]
        res = _separate_streaming("htdemucs_6s.yaml", norm_input, tmp_dir, specs, 12, 96, "6-stem Demucs streaming")
        for label, slug, _, _ in mapping:
            stems_meta.append({"label": label, "slug": slug, **res[slug]})

    elif mode == "crowd_clean":
        def _extract_main(fs: list[str]) -> tuple[np.ndarray, int]:
            c_src = _match_file(fs, ["crowd"], 0)
            others = [f for f in fs if f != c_src]
            return _read_stereo_aligned(others[0] if others else fs[-1])

        res = _separate_streaming(
            "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
            norm_input,
            tmp_dir,
            [
                {"key": "voice_main", "out_path": os.path.join(out_dir, "voice_main.wav"), "extract": _extract_main},
                {
                    "key": "crowd_audience",
                    "out_path": os.path.join(out_dir, "crowd_audience.wav"),
                    "extract": lambda fs: _read_stereo_aligned(_match_file(fs, ["crowd"], 0)),
                },
            ],
            12,
            96,
            "Crowd separation streaming",
        )
        stems_meta.append({"label": "Voice / Main", "slug": "voice_main", **res["voice_main"]})
        stems_meta.append({"label": "Crowd / Audience", "slug": "crowd_audience", **res["crowd_audience"]})
    else:
        raise ValueError(f"Unsupported separation mode: {mode}")

    emit_progress(100, "Separation complete")
    return stems_meta


def run_separation(
    mode: str,
    input_wav: str,
    out_dir: str,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="sep_work_")
    stems_meta: list[dict] = []

    try:
        work_input = input_wav
        if start_s is not None or end_s is not None:
            emit_progress(8, "Trimming requested time window...")
            trimmed = os.path.join(tmp_dir, "trimmed_input.wav")
            work_input = _trim_wav_ffmpeg(input_wav, trimmed, start_s, end_s)

        dur_s = float(sf.info(work_input).duration)
        if dur_s > STREAM_THRESHOLD_S:
            return _run_streaming_mode(mode, work_input, out_dir, tmp_dir)

        if mode == "vocals_music":
            emit_progress(15, "Loading BS-RoFormer vocal separator (FP16)")
            files = _run_sep("model_bs_roformer_ep_317_sdr_12.9755.ckpt", work_input, tmp_dir, "m1")
            emit_progress(80, "Writing Voice and Background Music layers")
            voc_path = _match_file(files, ["vocals", "vocal"], 0)
            inst_path = _match_file(files, ["instrumental", "other", "no_vocals"], 1)
            for label, slug, src in [
                ("Voice / Dialogue", "voice_dialogue", voc_path),
                ("Background Music", "background_music", inst_path),
            ]:
                arr, sr = _read_stereo_aligned(src)
                meta = save_wav(os.path.join(out_dir, f"{slug}.wav"), arr, sr)
                stems_meta.append({"label": label, "slug": slug, **meta})

        elif mode == "cinematic_3stem":
            emit_progress(15, "Pass 1/2: Extracting Speech with BS-RoFormer")
            pass1 = _run_sep("model_bs_roformer_ep_317_sdr_12.9755.ckpt", work_input, tmp_dir, "p1")
            speech_src = _match_file(pass1, ["vocals", "vocal"], 0)
            res_src = _match_file(pass1, ["instrumental", "other", "no_vocals"], 1)

            emit_progress(50, "Pass 2/2: Splitting Background Music vs Ambient / SFX")
            pass2 = _run_sep("htdemucs_ft.yaml", res_src, tmp_dir, "p2")
            drums_src = _match_file(pass2, ["drums"], 0)
            bass_src = _match_file(pass2, ["bass"], 1)
            other_src = _match_file(pass2, ["other"], 2)

            emit_progress(85, "Exporting Speech, Music, and Ambient/SFX layers")
            speech_arr, sr = _read_stereo_aligned(speech_src)
            stems_meta.append(
                {"label": "Speech", "slug": "speech", **save_wav(os.path.join(out_dir, "speech.wav"), speech_arr, sr)}
            )

            drums_arr, sr_d = _read_stereo_aligned(drums_src)
            bass_arr, _ = _read_stereo_aligned(bass_src, target_len=drums_arr.shape[0])
            music_arr = np.clip(drums_arr + bass_arr, -1.0, 1.0)
            stems_meta.append(
                {
                    "label": "Background Music",
                    "slug": "music",
                    **save_wav(os.path.join(out_dir, "background_music.wav"), music_arr, sr_d),
                }
            )

            sfx_arr, sr_o = _read_stereo_aligned(other_src)
            stems_meta.append(
                {
                    "label": "Ambient / SFX",
                    "slug": "ambient_sfx",
                    **save_wav(os.path.join(out_dir, "ambient_sfx.wav"), sfx_arr, sr_o),
                }
            )

        elif mode == "clean_room":
            emit_progress(15, "Pass 1/2: Removing room echo & reverb (MelBand RoFormer)")
            pass1 = _run_sep("dereverb_mel_band_roformer_mono_anvuew.ckpt", work_input, tmp_dir, "p1")
            dry_src = _match_file(pass1, ["no reverb", "noreverb", "dry", "vocals"], 0)

            emit_progress(55, "Pass 2/2: Removing background mic noise & hum")
            pass2 = _run_sep("denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", dry_src, tmp_dir, "p2")
            clean_src = _match_file(pass2, ["dry", "no noise", "nonoise", "vocals"], 0)

            emit_progress(85, "Computing Cleaned Voice and Removed Room/Noise stem")
            orig_arr, sr_orig = _read_stereo_aligned(work_input)
            clean_arr, sr_clean = _read_stereo_aligned(clean_src, target_len=orig_arr.shape[0] if sr_orig else None)
            if orig_arr.shape[0] != clean_arr.shape[0]:
                orig_arr, _ = _read_stereo_aligned(work_input, target_len=clean_arr.shape[0])
            removed_arr = np.clip(orig_arr - clean_arr, -1.0, 1.0)

            stems_meta.append(
                {
                    "label": "Cleaned Voice",
                    "slug": "cleaned_voice",
                    **save_wav(os.path.join(out_dir, "cleaned_voice.wav"), clean_arr, sr_clean),
                }
            )
            stems_meta.append(
                {
                    "label": "Removed Room & Noise",
                    "slug": "removed_noise",
                    **save_wav(os.path.join(out_dir, "removed_noise.wav"), removed_arr, sr_clean),
                }
            )

        elif mode == "music_6stem":
            emit_progress(20, "Running 6-stem Demucs music decomposition")
            files = _run_sep("htdemucs_6s.yaml", work_input, tmp_dir, "m6")
            emit_progress(82, "Exporting 6 instrument & vocal layers")
            mapping = [
                ("Vocals", "vocals", ["vocals"]),
                ("Drums", "drums", ["drums"]),
                ("Bass", "bass", ["bass"]),
                ("Guitar", "guitar", ["guitar"]),
                ("Piano", "piano", ["piano"]),
                ("Other / Synth", "other", ["other"]),
            ]
            for idx, (label, slug, tokens) in enumerate(mapping):
                src = _match_file(files, tokens, idx)
                arr, sr = _read_stereo_aligned(src)
                stems_meta.append({"label": label, "slug": slug, **save_wav(os.path.join(out_dir, f"{slug}.wav"), arr, sr)})

        elif mode == "crowd_clean":
            emit_progress(20, "Separating lead speech from crowd/audience ambiance")
            files = _run_sep("mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt", work_input, tmp_dir, "mc")
            emit_progress(82, "Exporting Main Voice and Crowd layers")
            crowd_src = _match_file(files, ["crowd"], 0)
            other_cands = [f for f in files if f != crowd_src]
            voice_src = other_cands[0] if other_cands else files[-1]
            for label, slug, src in [
                ("Voice / Main", "voice_main", voice_src),
                ("Crowd / Audience", "crowd_audience", crowd_src),
            ]:
                arr, sr = _read_stereo_aligned(src)
                stems_meta.append({"label": label, "slug": slug, **save_wav(os.path.join(out_dir, f"{slug}.wav"), arr, sr)})

        else:
            raise ValueError(f"Unsupported separation mode: {mode}")

        emit_progress(100, "Separation complete")
        return stems_meta
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated audio-separator layer extraction worker")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=["vocals_music", "cinematic_3stem", "clean_room", "music_6stem", "crowd_clean"],
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--result-json", required=True)
    args = parser.parse_args()

    stems = run_separation(args.mode, args.input, args.out_dir, args.start, args.end)
    os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
    with open(args.result_json, "w", encoding="utf-8") as f:
        json.dump({"mode": args.mode, "stems": stems}, f, indent=2)


if __name__ == "__main__":
    main()
