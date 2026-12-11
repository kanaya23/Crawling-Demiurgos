"""Isolated ClearerVoice-Studio + faster-whisper worker for speaker separation, ASR, and speech scanning."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import emit_progress, save_wav


def _fmt_s(sec: float) -> str:
    tot = max(0, int(sec))
    m, s = divmod(tot, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


def _ffmpeg_slice_16k_mono(input_path: str, out_wav: str, start_s: float | None = None, end_s: float | None = None) -> str:
    cmd = ["ffmpeg", "-y"]
    if start_s is not None and start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    if end_s is not None and end_s > 0:
        cmd.extend(["-to", f"{end_s:.3f}"])
    cmd.extend(["-i", input_path, "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", out_wav])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 16k slice failed: {proc.stderr[-500:]}")
    return out_wav


def run_transcribe(input_wav: str, start_s: float | None = None, end_s: float | None = None) -> dict:
    from faster_whisper import WhisperModel

    tmp_dir = tempfile.mkdtemp(prefix="asr_")
    try:
        emit_progress(15, "Extracting 16 kHz speech stream")
        wav_16k = os.path.join(tmp_dir, "audio_16k.wav")
        _ffmpeg_slice_16k_mono(input_path=input_wav, out_wav=wav_16k, start_s=start_s, end_s=end_s)
        dur_s = float(sf.info(wav_16k).duration)

        emit_progress(40, "Loading Whisper base (CPU int8)")
        audio, _ = sf.read(wav_16k, dtype="float32")
        asr = WhisperModel("base", device="cpu", compute_type="int8")
        segments, info = asr.transcribe(audio, word_timestamps=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        emit_progress(100, "Transcription complete")
        return {
            "text": text,
            "language": getattr(info, "language", "en"),
            "duration_s": round(dur_s, 3),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_PHONEME_CLASSES = {
    "vowels": set("aeiou"),
    "plosives": set("pbtdkg"),
    "fricatives": set("fvszhcx"),
    "nasals": set("mn"),
    "liquids": set("lrwyj"),
}


def _extract_letters(text: str) -> set[str]:
    return {ch for ch in (text or "").lower() if ch.isalpha()}


def _phoneme_classes(letters: set[str]) -> set[str]:
    return {name for name, chars in _PHONEME_CLASSES.items() if letters & chars}


def _analyze_segment_pitch(seg_audio: np.ndarray, sr: int = 16000) -> dict:
    """Estimate voiced F0 low/median/high (Hz) and semitone span via autocorrelation."""
    frame_len = int(sr * 0.030)
    hop_len = int(sr * 0.015)
    if len(seg_audio) < frame_len:
        return {"f0_low_hz": 0.0, "f0_med_hz": 0.0, "f0_high_hz": 0.0, "pitch_span_st": 0.0}

    seg_rms = float(np.sqrt(np.mean(np.square(seg_audio)) + 1e-12))
    rms_floor = max(0.012, seg_rms * 0.18)
    min_lag = max(2, int(sr / 420.0))
    max_lag = min(frame_len - 2, int(sr / 65.0))
    f0s: list[float] = []

    for start in range(0, len(seg_audio) - frame_len + 1, hop_len):
        frame = seg_audio[start : start + frame_len]
        frame_rms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
        if frame_rms < rms_floor:
            continue
        x = frame - float(np.mean(frame))
        energy = float(np.dot(x, x))
        if energy <= 1e-10:
            continue
        # FFT-based autocorrelation (fast and exact for 480-sample frames)
        nfft = 1024
        spec = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        if ac[0] <= 1e-10:
            continue
        window = ac[min_lag : max_lag + 1] / ac[0]
        peak_idx = int(np.argmax(window))
        peak_val = float(window[peak_idx])
        if peak_val >= 0.45:
            lag = min_lag + peak_idx
            f0s.append(float(sr) / float(lag))

    if len(f0s) < 3:
        return {"f0_low_hz": 0.0, "f0_med_hz": 0.0, "f0_high_hz": 0.0, "pitch_span_st": 0.0}

    arr = np.asarray(f0s, dtype=np.float64)
    p10 = float(np.percentile(arr, 10))
    p50 = float(np.percentile(arr, 50))
    p90 = float(np.percentile(arr, 90))
    span_st = 12.0 * math.log2(max(p90, 1.0) / max(p10, 1.0)) if p10 > 0 else 0.0
    return {
        "f0_low_hz": round(p10, 1),
        "f0_med_hz": round(p50, 1),
        "f0_high_hz": round(p90, 1),
        "pitch_span_st": round(max(0.0, span_st), 2),
    }


def _score_pitch_span(span_st: float) -> float:
    """Score semitone pitch range: rewards natural expressive lows+highs (~5-11.5 st)."""
    if span_st <= 0.0:
        return 0.35
    if span_st < 5.0:
        return max(0.15, span_st / 5.0)
    if span_st <= 11.5:
        return 1.0
    if span_st <= 18.0:
        return max(0.45, 1.0 - (span_st - 11.5) / 12.0)
    return 0.4


def _score_subset(
    segs: list[dict],
    target_letters: set[str] | None = None,
    contiguous_bonus: float = 0.0,
) -> float:
    if not segs:
        return -1.0
    total_dur = max(0.1, sum(float(s["duration_s"]) for s in segs))
    clarity = sum((float(s["score"]) / 100.0) * float(s["duration_s"]) for s in segs) / total_dur

    union_letters: set[str] = set()
    total_words = 0
    lows: list[float] = []
    highs: list[float] = []
    for s in segs:
        txt = str(s.get("text") or "")
        union_letters |= _extract_letters(txt)
        total_words += len(re.findall(r"\b\w+\b", txt))
        lo = float(s.get("f0_low_hz") or 0.0)
        hi = float(s.get("f0_high_hz") or 0.0)
        if lo > 0 and hi > 0:
            lows.append(lo)
            highs.append(hi)

    classes = _phoneme_classes(union_letters)
    alpha_cov = 0.60 * min(1.0, len(union_letters) / 18.0) + 0.40 * (len(classes) / 5.0)

    if lows and highs:
        combined_span = 12.0 * math.log2(max(highs) / max(min(lows), 1.0))
    else:
        combined_span = 0.0
    pitch_score = _score_pitch_span(combined_span)

    wps = total_words / total_dur
    if 1.8 <= wps <= 4.2:
        cadence = 1.0
    elif wps < 1.8:
        cadence = max(0.25, wps / 1.8)
    else:
        cadence = max(0.30, 1.0 - (wps - 4.2) / 3.0)

    if target_letters:
        target_cov = len(union_letters & target_letters) / max(1, len(target_letters))
        base = 0.32 * clarity + 0.20 * alpha_cov + 0.20 * target_cov + 0.20 * pitch_score + 0.08 * cadence
    else:
        base = 0.38 * clarity + 0.28 * alpha_cov + 0.24 * pitch_score + 0.10 * cadence
    return base + contiguous_bonus


def _pick_recommended_ids(
    segments: list[dict],
    target_min: float = 8.0,
    target_max: float = 15.0,
    target_text: str = "",
) -> list[int]:
    """Select ~8-15s maximizing clarity, alphabet/phoneme diversity, and prosodic pitch range."""
    if not segments:
        return []
    eligible = [s for s in segments if float(s["duration_s"]) >= 1.2]
    if not eligible:
        eligible = segments

    target_letters = _extract_letters(target_text) if target_text else None
    best_ids: list[int] = []
    best_score = -1.0
    n = len(eligible)

    # 1. Evaluate contiguous clusters (preferred for natural prosodic flow)
    for i in range(n):
        dur = 0.0
        cluster: list[dict] = []
        for j in range(i, n):
            if j > i and float(eligible[j]["start_s"]) - float(eligible[j - 1]["end_s"]) > 2.5:
                break
            seg = eligible[j]
            if dur + float(seg["duration_s"]) > target_max + 2.0 and cluster:
                break
            cluster.append(seg)
            dur += float(seg["duration_s"])
            if target_min <= dur <= target_max:
                sc = _score_subset(cluster, target_letters=target_letters, contiguous_bonus=0.04)
                if sc > best_score:
                    best_score = sc
                    best_ids = [s["id"] for s in cluster]
            if dur >= target_max:
                break

    # 2. Evaluate greedy set-cover across all eligible segments (maximizes alphabet + pitch span)
    picked: list[dict] = []
    remaining = list(eligible)
    acc_dur = 0.0
    while remaining and acc_dur < target_min:
        best_cand = None
        best_cand_score = -1.0
        for cand in remaining:
            if acc_dur + float(cand["duration_s"]) > target_max + 1.5 and picked:
                continue
            sc = _score_subset(picked + [cand], target_letters=target_letters, contiguous_bonus=0.0)
            if sc > best_cand_score:
                best_cand_score = sc
                best_cand = cand
        if best_cand is None:
            break
        picked.append(best_cand)
        remaining.remove(best_cand)
        acc_dur += float(best_cand["duration_s"])

    if picked:
        greedy_score = _score_subset(picked, target_letters=target_letters, contiguous_bonus=0.0)
        if greedy_score > best_score:
            best_score = greedy_score
            best_ids = sorted(s["id"] for s in picked)

    if best_ids:
        return sorted(best_ids)

    ranked = sorted(eligible, key=lambda s: (s["score"], s["duration_s"]), reverse=True)
    return [ranked[0]["id"]]


def run_scan_segments(input_wav: str, start_s: float = 0.0, end_s: float | None = 300.0) -> dict:
    from faster_whisper import WhisperModel

    tmp_dir = tempfile.mkdtemp(prefix="scan_")
    try:
        effective_end = None if (end_s is not None and end_s <= 0) else end_s
        emit_progress(10, "Preparing 16 kHz window for speech detection...")
        wav_16k = os.path.join(tmp_dir, "scan_16k.wav")
        _ffmpeg_slice_16k_mono(input_wav, wav_16k, start_s=start_s, end_s=effective_end)
        win_dur = max(0.1, float(sf.info(wav_16k).duration))
        audio, _ = sf.read(wav_16k, dtype="float32")

        emit_progress(22, f"Scanning spoken lines across {_fmt_s(win_dur)}...")
        asr = WhisperModel("base", device="cpu", compute_type="int8")
        seg_iter, info = asr.transcribe(
            audio,
            word_timestamps=False,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
        )

        segments: list[dict] = []
        idx = 0
        for seg in seg_iter:
            txt = seg.text.strip()
            if not txt:
                continue
            s0 = max(0, int(seg.start * 16000))
            s1 = min(len(audio), max(s0 + 1, int(seg.end * 16000)))
            rms = float(np.sqrt(np.mean(np.square(audio[s0:s1])) + 1e-12))
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_lp = float(getattr(seg, "avg_logprob", -0.5) or -0.5)
            # Composite quality score 0..100 favoring confident, audible speech
            speech_conf = max(0.0, min(1.0, 1.0 - no_speech))
            lp_norm = max(0.0, min(1.0, (avg_lp + 1.5) / 1.5))
            rms_norm = max(0.0, min(1.0, rms / 0.08))
            score = int(round((0.5 * speech_conf + 0.3 * lp_norm + 0.2 * rms_norm) * 100))

            abs_start = round(float(start_s + seg.start), 2)
            abs_end = round(float(start_s + seg.end), 2)
            dur = round(max(0.1, abs_end - abs_start), 2)
            pitch = _analyze_segment_pitch(audio[s0:s1], sr=16000)
            letters = _extract_letters(txt)
            segments.append(
                {
                    "id": idx,
                    "start_s": abs_start,
                    "end_s": abs_end,
                    "duration_s": dur,
                    "text": txt,
                    "score": score,
                    "f0_low_hz": pitch["f0_low_hz"],
                    "f0_high_hz": pitch["f0_high_hz"],
                    "pitch_span_st": pitch["pitch_span_st"],
                    "unique_letters": len(letters),
                }
            )
            idx += 1
            pct = min(96, max(25, int(25 + (seg.end / win_dur) * 70)))
            emit_progress(pct, f"Found {idx} lines ({_fmt_s(abs_start)} / {_fmt_s(start_s + win_dur)})...")

        rec_ids = _pick_recommended_ids(segments)
        emit_progress(100, f"Scan complete — found {len(segments)} spoken segments")
        return {
            "segments": segments,
            "recommended_ids": rec_ids,
            "language": getattr(info, "language", "en"),
            "scanned_start_s": round(float(start_s), 2),
            "scanned_end_s": round(float(start_s + win_dur), 2),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _upscale_48k_chunked(wav_16k_path: str, out_48k_path: str, sr_model) -> dict:
    """Run MossFormer2_SR_48K via file-path chunks <=14s to avoid GitHub #169 chunking bugs."""
    audio, sr = sf.read(wav_16k_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    chunk_samples = 14 * 16000
    tmp_dir = tempfile.mkdtemp(prefix="cv_sr_")
    pieces = []
    try:
        for idx, start in enumerate(range(0, len(audio), chunk_samples)):
            seg = audio[start : start + chunk_samples]
            if len(seg) < 1600:
                continue
            in_chunk = os.path.join(tmp_dir, f"in_{idx}.wav")
            out_chunk = os.path.join(tmp_dir, f"out_{idx}.wav")
            sf.write(in_chunk, seg, 16000)
            out_arr = sr_model(input_path=in_chunk, online_write=False)
            sr_model.write(out_arr, output_path=out_chunk)
            up_seg, _ = sf.read(out_chunk, dtype="float32")
            if up_seg.ndim > 1:
                up_seg = up_seg.mean(axis=1)
            expected_len = int(round(len(seg) * 48000 / 16000))
            pieces.append(up_seg[:expected_len])
        if not pieces:
            return save_wav(out_48k_path, audio, 16000)
        full_48k = np.concatenate(pieces, axis=0)
        return save_wav(out_48k_path, full_48k, 48000)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_speakers_2(
    input_wav: str,
    out_dir: str,
    upscale: bool,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list[dict]:
    from clearvoice import ClearVoice

    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="sp_in_")
    try:
        emit_progress(10, "Extracting 16 kHz audio stream")
        in_16k = os.path.join(tmp_dir, "in_16k.wav")
        _ffmpeg_slice_16k_mono(input_wav, in_16k, start_s=start_s, end_s=end_s)

        emit_progress(20, "Loading MossFormer2_SS_16K speaker separator")
        ss_model = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])

        audio, _ = sf.read(in_16k, dtype="float32")
        total_len = len(audio)
        win = 16 * 16000
        ov = 2 * 16000
        hop = win - ov

        emit_progress(35, "Separating overlapping speakers across aligned windows")
        if total_len <= win:
            inp = np.reshape(audio, [1, total_len]).astype(np.float32)
            out = ss_model(inp, False)
            spk1 = np.asarray(out[0, 0, :total_len], dtype=np.float32)
            spk2 = np.asarray(out[1, 0, :total_len], dtype=np.float32)
        else:
            spk1 = np.zeros(total_len, dtype=np.float32)
            spk2 = np.zeros(total_len, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
            fade_out = 1.0 - fade_in

            for idx, start in enumerate(range(0, total_len, hop)):
                end = min(start + win, total_len)
                seg = audio[start:end]
                seg_len = len(seg)
                if seg_len < 3200:
                    break
                inp = np.reshape(seg, [1, seg_len]).astype(np.float32)
                out = ss_model(inp, False)
                w1 = np.asarray(out[0, 0, :seg_len], dtype=np.float32)
                w2 = np.asarray(out[1, 0, :seg_len], dtype=np.float32)

                if idx == 0:
                    spk1[start:end] = w1
                    spk2[start:end] = w2
                else:
                    ov_len = min(ov, seg_len)
                    prev1 = spk1[start : start + ov_len]
                    prev2 = spk2[start : start + ov_len]
                    score_same = _norm_corr(prev1, w1[:ov_len]) + _norm_corr(prev2, w2[:ov_len])
                    score_swap = _norm_corr(prev1, w2[:ov_len]) + _norm_corr(prev2, w1[:ov_len])
                    if score_swap > score_same:
                        w1, w2 = w2, w1

                    spk1[start : start + ov_len] = prev1 * fade_out[:ov_len] + w1[:ov_len] * fade_in[:ov_len]
                    spk2[start : start + ov_len] = prev2 * fade_out[:ov_len] + w2[:ov_len] * fade_in[:ov_len]
                    if seg_len > ov_len:
                        spk1[start + ov_len : end] = w1[ov_len:]
                        spk2[start + ov_len : end] = w2[ov_len:]

                if end >= total_len:
                    break

        del ss_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        p1 = os.path.join(out_dir, "speaker_1.wav")
        p2 = os.path.join(out_dir, "speaker_2.wav")
        meta1 = save_wav(p1, spk1, 16000)
        meta2 = save_wav(p2, spk2, 16000)

        if upscale:
            emit_progress(75, "Restoring 48 kHz studio clarity (MossFormer2_SR_48K)")
            sr_model = ClearVoice(task="speech_super_resolution", model_names=["MossFormer2_SR_48K"])
            meta1 = _upscale_48k_chunked(p1, p1, sr_model)
            meta2 = _upscale_48k_chunked(p2, p2, sr_model)
            del sr_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        emit_progress(100, "Speaker separation complete")
        return [
            {"label": "Speaker 1", "slug": "speaker_1", **meta1},
            {"label": "Speaker 2", "slug": "speaker_2", **meta2},
        ]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ClearerVoice speaker separation, ASR & speech scan worker")
    parser.add_argument("--task", required=True, choices=["transcribe", "speakers_2", "scan_segments"])
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--upscale", type=int, default=1)
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--result-json", required=True)
    args = parser.parse_args()

    if args.task == "transcribe":
        payload = run_transcribe(args.input, args.start, args.end)
    elif args.task == "scan_segments":
        payload = run_scan_segments(args.input, float(args.start or 0.0), args.end if args.end is not None else 300.0)
    else:
        if not args.out_dir:
            raise ValueError("--out-dir is required for --task speakers_2")
        stems = run_speakers_2(args.input, args.out_dir, bool(args.upscale), args.start, args.end)
        payload = {"mode": "speakers_2", "stems": stems}

    os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
    with open(args.result_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
