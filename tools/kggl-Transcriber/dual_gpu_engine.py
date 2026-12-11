"""
Dual-T4 Parallel Whisper Engine (kggl-Transcriber)
--------------------------------------------------
Optimized specifically for Kaggle 2x NVIDIA Tesla T4 GPUs (32GB VRAM total).
Retains full OpenAI Whisper large-v3 precision using native FP16 Tensor Cores.

Features:
- Dual-GPU Parallelism:
    1. Single Long File: Midpoint audio split -> Worker 0 (GPU 0) + Worker 1 (GPU 1) in parallel (2x speedup).
    2. Batch Files: Parallel worker queue dispatching files concurrently across GPU 0 & GPU 1.
- Native FP16 execution (CTranslate2 compute_type="float16") avoiding Turing BF16 slowdown.
- Pre-tuned Indonesian academic vocabulary prompt to eliminate phoneme distortion & hallucinations.
- Voice Activity Detection (VAD) filter with Silero VAD to prevent ghost repeats during silent pauses.
- Formatters: Timestamped transcript, clean text, SubRip (.srt), and automatic Task/Exam keyword scanner.
"""

import os
import sys
import time
import math
import json
import re
import subprocess
import threading
import wave
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Tuple, Optional, Callable

# Kaggle / Linux / Windows compatibility & CUDA library resolution
if sys.platform != "win32":
    import ctypes
    import glob
    # 1. Update LD_LIBRARY_PATH for any child subprocesses
    for candidate_dir in [
        "/usr/local/lib/python*/dist-packages/nvidia/*/lib",
        "/usr/lib/python*/dist-packages/nvidia/*/lib",
    ]:
        for p in glob.glob(candidate_dir):
            current_ld = os.environ.get("LD_LIBRARY_PATH", "")
            if p not in current_ld:
                os.environ["LD_LIBRARY_PATH"] = f"{p}:{current_ld}"

    # 2. Preload essential cuBLAS & cuDNN libraries into global symbol table for CTranslate2
    for lib_pattern in ["*cublasLt.so*", "*cublas.so*", "*cudnn*.so*"]:
        for so_file in sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib/" + lib_pattern)):
            try:
                ctypes.CDLL(so_file, mode=ctypes.RTLD_GLOBAL)
            except Exception:
                pass

try:
    from faster_whisper import WhisperModel, BatchedInferencePipeline
except ImportError:
    WhisperModel = None
    BatchedInferencePipeline = None


class TranscriptionCancelled(Exception):
    """Raised from a progress callback to stop a running job."""

# Topic dictionary for dynamic prompt synthesis (Neutral default, zero hardcoded bias)
TOPIC_PRESETS = {
    "umum": {
        "id": "Transkripsi percakapan Bahasa Indonesia dengan ejaan dan tanda baca yang tepat.",
        "en": "Clean English conversation transcription with standard punctuation.",
        "auto": "Clear spoken transcription with proper capitalization and punctuation."
    },
    "matematika": {
        "id": "Kuliah matematika keuangan dan aljabar: anuitas, suku bunga, angsuran pokok, sisa pinjaman, matriks, invers, determinan, rumus, tugas mandiri, ulangan harian, kalkulator.",
        "en": "Mathematics and financial algebra lecture covering annuities, interest rates, installment principal, loan balance, matrices, formulas, and homework.",
        "auto": "Mathematics and finance lecture, formulas, calculations."
    },
    "coding": {
        "id": "Diskusi teknologi dan rekayasa perangkat lunak: Python, TypeScript, API, Docker, database, Git, backend, frontend, cloud, terminal, bugs, repository.",
        "en": "Software engineering and coding discussion: Python, TypeScript, APIs, Docker, database, Git, architecture, debugging, deployment.",
        "auto": "Software engineering, programming code, tech terminology."
    },
    "sains": {
        "id": "Pembahasan materi sains, fisika, biologi, kimia, laboratorium, eksperimen, rumus, hipotesis, dan metode ilmiah.",
        "en": "Science lecture covering physics, chemistry, biology, laboratory experiments, hypothesis, and scientific formulas.",
        "auto": "Science and scientific terminology transcription."
    }
}

DEFAULT_ID_PROMPT = TOPIC_PRESETS["umum"]["id"]



def build_engineered_prompt(language: str = "id", topic: str = "umum") -> str:
    """
    Dynamically engineer Whisper initial prompt based on language and topic.
    Defaults to neutral (umum) to avoid false phonetic snapping or hallucinated terms.
    """
    lang_key = (language or "id").lower()
    if lang_key not in ["id", "en"]:
        lang_key = "auto"

    topic_key = (topic or "umum").strip().lower()

    # Match predefined presets
    if topic_key in ["umum", "general", "netral", "default", ""]:
        return TOPIC_PRESETS["umum"].get(lang_key, TOPIC_PRESETS["umum"]["auto"])
    elif any(k in topic_key for k in ["matematika", "math", "keuangan", "finance", "anuitas"]):
        return TOPIC_PRESETS["matematika"].get(lang_key, TOPIC_PRESETS["matematika"]["auto"])
    elif any(k in topic_key for k in ["it", "coding", "software", "program", "komputer", "tech"]):
        return TOPIC_PRESETS["coding"].get(lang_key, TOPIC_PRESETS["coding"]["auto"])
    elif any(k in topic_key for k in ["sains", "science", "biologi", "fisika", "kimia"]):
        return TOPIC_PRESETS["sains"].get(lang_key, TOPIC_PRESETS["sains"]["auto"])
    else:
        # Custom topic provided by user
        if lang_key == "id":
            return f"Transkripsi pembahasan materi {topic.strip()} Bahasa Indonesia dengan istilah teknis dan ejaan yang tepat."
        else:
            return f"Transcription covering {topic.strip()} with accurate domain terminology and punctuation."


# Common school task/exam keywords for automated scanning
TASK_KEYWORDS = [
    r"\btugas\b", r"\bulangan\b", r"\bujian\b", r"\bpr\b", r"\bpe-er\b",
    r"\bcatat\b", r"\bcatatan\b", r"\bkalkulator\b", r"\bkonsekuensi\b",
    r"\brabu\b", r"\bselasa\b", r"\bkamis\b", r"\bjumat\b", r"\bsenin\b",
    r"\bdeadline\b", r"\bkumpul\b", r"\bdikeluarkan\b", r"\bkeluar kelas\b"
]


def format_timestamp(seconds: float, srt_format: bool = False) -> str:
    """Format seconds into HH:MM:SS.mmm or HH:MM:SS,mmm for SRT."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    sep = "," if srt_format else "."
    return f"{hrs:02d}:{mins:02d}:{secs:02d}{sep}{millis:03d}"


def get_audio_duration(file_path: str) -> float:
    """Get duration of audio/video file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return float(res.stdout.strip())
    except Exception as e:
        # Fallback to ffmpeg -i parsing if ffprobe is absent
        cmd_fallback = ["ffmpeg", "-i", file_path]
        res_fb = subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in res_fb.stderr.splitlines():
            if "Duration:" in line:
                dur_str = line.strip().split(",")[0].replace("Duration: ", "").strip()
                h, m, s = dur_str.split(":")
                return float(h) * 3600 + float(m) * 60 + float(s)
        raise RuntimeError(f"Failed to get audio duration for {file_path}: {e}")


def _load_pcm16_mono_array(wav_path: str):
    """Load 16kHz mono PCM WAV directly into float32 ndarray, bypassing PyAV API drift."""
    try:
        import numpy as np
        with wave.open(wav_path, "rb") as wf:
            if wf.getnchannels() != 1 or wf.getframerate() != 16000 or wf.getsampwidth() != 2:
                return None
            frames = wf.readframes(wf.getnframes())
        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return None


def extract_mono_wav(input_path: str, output_wav: str) -> str:
    """Extract lightweight 16kHz mono WAV from any audio/video container."""
    os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        output_wav
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return output_wav


def split_audio_half(input_wav: str, work_dir: str) -> Tuple[str, str, float]:
    """Split WAV file into two halves for parallel dual-GPU processing."""
    total_duration = get_audio_duration(input_wav)
    midpoint = total_duration / 2.0

    part1_wav = os.path.join(work_dir, "part1.wav")
    part2_wav = os.path.join(work_dir, "part2.wav")

    # Part 1: from 0 to midpoint
    cmd_part1 = [
        "ffmpeg", "-y", "-i", input_wav,
        "-t", str(midpoint), "-c", "copy", part1_wav
    ]
    subprocess.run(cmd_part1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

    # Part 2: from midpoint to end
    cmd_part2 = [
        "ffmpeg", "-y", "-i", input_wav,
        "-ss", str(midpoint), "-c", "copy", part2_wav
    ]
    subprocess.run(cmd_part2, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

    return part1_wav, part2_wav, midpoint


def _detect_cuda_device_count() -> int:
    try:
        import ctranslate2
        count = int(ctranslate2.get_cuda_device_count())
        if count > 0:
            return count
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.device_count())
    except Exception:
        pass
    return 1


class DualGPUTranscriber:
    """
    GPU Transcriber Engine managing CTranslate2 WhisperModel instances.
    Supports Dual-T4 midpoint parallel splitting as well as Single-T4 Lite mode.
    """

    def __init__(
        self,
        model_size: str = "large-v3",
        compute_type: str = "float16",
        device: str = "cuda",
        gpu_indices: Optional[Tuple[int, ...]] = None,
        use_batched: bool = True,
        batch_size: Optional[int] = None,
    ):
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.use_batched = use_batched
        lite_env = os.environ.get("DEMIURGOS_LITE", "").strip().lower() in ("1", "true", "yes", "on")
        if batch_size is not None:
            self.default_batch_size = max(1, int(batch_size))
        else:
            env_bs = os.environ.get("WHISPER_BATCH_SIZE")
            self.default_batch_size = max(1, int(env_bs)) if env_bs and env_bs.isdigit() else (8 if lite_env else 16)

        if gpu_indices is None:
            detected = _detect_cuda_device_count()
            self.gpu_indices = (0,) if (lite_env or detected < 2) else (0, 1)
        else:
            detected = _detect_cuda_device_count()
            if lite_env:
                self.gpu_indices = (gpu_indices[0],) if gpu_indices else (0,)
            elif device == "cuda" and detected < len(gpu_indices):
                self.gpu_indices = tuple(idx for idx in gpu_indices if idx < detected) or (0,)
            else:
                self.gpu_indices = tuple(gpu_indices)

        self.models: Dict[int, WhisperModel] = {}
        self.pipelines: Dict[int, BatchedInferencePipeline] = {}
        self._is_loaded = False
        self._load_lock = threading.Lock()

    def load_models(self, progress_callback: Optional[Callable[[str], None]] = None):
        """Loads Whisper large-v3 instances onto GPU 0 and GPU 1 with thread-safety."""
        with self._load_lock:
            if self._is_loaded:
                return

            if WhisperModel is None:
                raise ImportError("faster-whisper is not installed. Run: pip install faster-whisper")

            for idx in self.gpu_indices:
                msg = f"Loading {self.model_size} ({self.compute_type}) onto GPU {idx}..."
                if progress_callback:
                    progress_callback(msg)
                else:
                    print(msg)

                t0 = time.time()
                model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    device_index=idx,
                    compute_type=self.compute_type,
                    cpu_threads=4
                )
                self.models[idx] = model
                if self.use_batched and BatchedInferencePipeline is not None:
                    self.pipelines[idx] = BatchedInferencePipeline(model=model)
                
                elapsed = time.time() - t0
                ready_msg = f"GPU {idx} Model Ready in {elapsed:.2f}s"
                if progress_callback:
                    progress_callback(ready_msg)
                else:
                    print(ready_msg)

            self._is_loaded = True

    def _transcribe_segment(
        self,
        gpu_id: int,
        audio_path: str,
        time_offset: float = 0.0,
        language: str = "id",
        initial_prompt: str = DEFAULT_ID_PROMPT,
        batch_size: Optional[int] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[float], None]] = None,
        total_duration: Optional[float] = None
    ) -> List[Dict]:
        """Transcribe an audio slice on the designated GPU and apply time offset."""
        if not self._is_loaded:
            self.load_models(progress_callback)

        engine = self.pipelines.get(gpu_id) if self.use_batched else self.models.get(gpu_id)
        if engine is None:
            engine = self.models[gpu_id]

        resolved_batch = self.default_batch_size if batch_size is None else max(1, int(batch_size))
        transcribe_kwargs = {
            "language": language,
            "initial_prompt": initial_prompt,
            "vad_filter": True,
            "vad_parameters": dict(min_silence_duration_ms=500),
            "beam_size": 5,
            "temperature": [0.0, 0.2, 0.4]
        }
        if self.use_batched and isinstance(engine, BatchedInferencePipeline):
            transcribe_kwargs["batch_size"] = resolved_batch

        audio_input = _load_pcm16_mono_array(audio_path)
        segments, info = engine.transcribe(audio_input if audio_input is not None else audio_path, **transcribe_kwargs)

        results = []
        for seg in segments:
            results.append({
                "start": seg.start + time_offset,
                "end": seg.end + time_offset,
                "text": seg.text.strip()
            })
            if on_progress is not None and total_duration and total_duration > 0:
                on_progress(min(1.0, max(0.0, float(seg.end) / float(total_duration))))
        return results

    def transcribe_single_split(
        self,
        video_or_audio_path: str,
        work_dir: str = "/tmp/transcriber_work",
        language: str = "id",
        topic: str = "umum",
        initial_prompt: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[float], None]] = None,
    ) -> Dict:
        """
        Split a single video/audio into 2 halves and transcribe simultaneously
        across GPU 0 and GPU 1. Falls back to single-GPU sequential mode when
        fewer than 2 GPUs are available.
        """
        if len(self.gpu_indices) < 2:
            if progress_callback:
                progress_callback(f"Single-T4 mode: running batched FP16 on GPU {self.gpu_indices[0]}...")
            return self.transcribe_single(
                video_or_audio_path=video_or_audio_path,
                work_dir=work_dir,
                language=language,
                topic=topic,
                initial_prompt=initial_prompt,
                progress_callback=progress_callback,
                on_progress=on_progress,
            )

        os.makedirs(work_dir, exist_ok=True)
        t_start = time.time()

        # Resolve prompt: use custom if provided, otherwise dynamically synthesize from topic
        resolved_prompt = initial_prompt if initial_prompt else build_engineered_prompt(language, topic)

        if progress_callback:
            progress_callback("Extracting 16kHz mono WAV from source...")
        base_wav = os.path.join(work_dir, "extracted_full.wav")
        extract_mono_wav(video_or_audio_path, base_wav)

        total_sec = get_audio_duration(base_wav)
        if progress_callback:
            progress_callback(f"Audio Duration: {format_timestamp(total_sec)} ({total_sec:.1f}s). Splitting into 2 halves...")

        part1_wav, part2_wav, midpoint = split_audio_half(base_wav, work_dir)
        half_duration = max(0.001, total_sec / 2.0)

        if progress_callback:
            progress_callback(f"Engaging Dual T4 GPUs (Topic: {topic.upper()}, Lang: {language.upper()})...")

        # Explicitly ensure models are initialized before spawning worker threads
        if not self._is_loaded:
            self.load_models(progress_callback)

        def half_progress(base: float):
            def callback(fraction: float):
                if on_progress is not None:
                    on_progress(base + max(0.0, min(1.0, float(fraction))) * 0.5)
            return callback

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                fut0 = executor.submit(
                    self._transcribe_segment,
                    gpu_id=self.gpu_indices[0],
                    audio_path=part1_wav,
                    time_offset=0.0,
                    language=language if language != "auto" else None,
                    initial_prompt=resolved_prompt,
                    progress_callback=progress_callback,
                    on_progress=half_progress(0.0),
                    total_duration=half_duration,
                )
                fut1 = executor.submit(
                    self._transcribe_segment,
                    gpu_id=self.gpu_indices[1],
                    audio_path=part2_wav,
                    time_offset=midpoint,
                    language=language if language != "auto" else None,
                    initial_prompt=resolved_prompt,
                    progress_callback=progress_callback,
                    on_progress=half_progress(0.5),
                    total_duration=half_duration,
                )
                res_part1 = fut0.result()
                res_part2 = fut1.result()
        finally:
            # Cleanup temporary slice WAV files even if a worker raises.
            for f in [base_wav, part1_wav, part2_wav]:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except Exception:
                        pass

        # Merge segments in chronological order
        merged_segments = sorted(res_part1 + res_part2, key=lambda x: x["start"])
        elapsed = time.time() - t_start

        # Cleanup temporary slice WAV files
        for f in [base_wav, part1_wav, part2_wav]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass

        speed_factor = total_sec / elapsed if elapsed > 0 else 0
        if progress_callback:
            progress_callback(f"Transcription Finished in {elapsed:.2f}s ({speed_factor:.1f}x Realtime Speed)!")

        return {
            "source": video_or_audio_path,
            "duration": total_sec,
            "elapsed_seconds": elapsed,
            "speedup_factor": speed_factor,
            "segments": merged_segments,
            "text": " ".join(s["text"] for s in merged_segments)
        }

    def transcribe_single(
        self,
        video_or_audio_path: str,
        work_dir: str = "/tmp/transcriber_work",
        language: str = "id",
        topic: str = "umum",
        initial_prompt: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[float], None]] = None,
    ) -> Dict:
        """Single-GPU sequential mode for short files or a one-card fallback."""
        os.makedirs(work_dir, exist_ok=True)
        t_start = time.time()
        resolved_prompt = initial_prompt if initial_prompt else build_engineered_prompt(language, topic)
        base_wav = os.path.join(work_dir, "extracted_full.wav")
        try:
            if progress_callback:
                progress_callback("Extracting 16kHz mono WAV from source...")
            extract_mono_wav(video_or_audio_path, base_wav)
            total_sec = get_audio_duration(base_wav)
            if progress_callback:
                progress_callback(
                    f"Audio Duration: {format_timestamp(total_sec)}. Single-GPU sequential mode on GPU {self.gpu_indices[0]}..."
                )
            if not self._is_loaded:
                self.load_models(progress_callback)
            segments = self._transcribe_segment(
                gpu_id=self.gpu_indices[0],
                audio_path=base_wav,
                time_offset=0.0,
                language=language if language != "auto" else None,
                initial_prompt=resolved_prompt,
                progress_callback=progress_callback,
                on_progress=on_progress,
                total_duration=total_sec,
            )
        finally:
            if os.path.exists(base_wav):
                try:
                    os.remove(base_wav)
                except Exception:
                    pass
        elapsed = time.time() - t_start
        speed_factor = total_sec / elapsed if elapsed > 0 else 0
        if progress_callback:
            progress_callback(f"Transcription Finished in {elapsed:.2f}s ({speed_factor:.1f}x Realtime Speed)!")
        return {
            "source": video_or_audio_path,
            "duration": total_sec,
            "elapsed_seconds": elapsed,
            "speedup_factor": speed_factor,
            "segments": segments,
            "text": " ".join(s["text"] for s in segments),
        }

    def transcribe_batch_queue(
        self,
        files: List[str],
        work_dir: str = "/tmp/transcriber_batch",
        language: str = "id",
        topic: str = "umum",
        initial_prompt: Optional[str] = None,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> List[Dict]:
        """
        Transcribe a list of files concurrently across GPU 0 and GPU 1.
        Dispatches file pairs in parallel.
        """
        os.makedirs(work_dir, exist_ok=True)
        results = []
        resolved_prompt = initial_prompt if initial_prompt else build_engineered_prompt(language, topic)

        def process_file_on_gpu(file_path: str, gpu_id: int) -> Dict:
            sub_wav = os.path.join(work_dir, f"gpu{gpu_id}_{os.path.basename(file_path)}.wav")
            extract_mono_wav(file_path, sub_wav)
            dur = get_audio_duration(sub_wav)
            t0 = time.time()
            if progress_callback:
                progress_callback(f"[GPU {gpu_id}] Transcribing {os.path.basename(file_path)} ({format_timestamp(dur)})...")
            segs = self._transcribe_segment(
                gpu_id=gpu_id,
                audio_path=sub_wav,
                time_offset=0.0,
                language=language if language != "auto" else None,
                initial_prompt=resolved_prompt
            )
            dt = time.time() - t0
            if os.path.exists(sub_wav):
                os.remove(sub_wav)
            return {
                "source": file_path,
                "duration": dur,
                "elapsed_seconds": dt,
                "speedup_factor": dur / dt if dt > 0 else 0,
                "segments": segs
            }

        # Process across available GPUs (2 in parallel on dual T4, 1 on single T4)
        workers = max(1, min(2, len(self.gpu_indices)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = []
            for i, f in enumerate(files):
                target_gpu = self.gpu_indices[i % len(self.gpu_indices)]
                futures.append(executor.submit(process_file_on_gpu, f, target_gpu))
            for fut in futures:
                results.append(fut.result())

        return results


# ---------------------------------------------------------------------------
# Output Formatters & Academic Scanners
# ---------------------------------------------------------------------------

def to_timestamped_text(segments: List[Dict]) -> str:
    """Format segments into [00:12:34.500 -> 00:12:45.000] Text."""
    lines = []
    for s in segments:
        ts_start = format_timestamp(s["start"])
        ts_end = format_timestamp(s["end"])
        lines.append(f"[{ts_start} -> {ts_end}] {s['text']}")
    return "\n".join(lines)


def to_srt(segments: List[Dict]) -> str:
    """Format segments into SubRip (.srt) subtitle standard."""
    blocks = []
    for i, s in enumerate(segments, start=1):
        start = format_timestamp(s["start"], srt_format=True)
        end = format_timestamp(s["end"], srt_format=True)
        blocks.append(f"{i}\n{start} --> {end}\n{s['text']}\n")
    return "\n".join(blocks)


def scan_academic_tasks(segments: List[Dict]) -> List[Dict]:
    """Scan transcript for teacher announcements regarding tasks, exams, deadlines, and notes."""
    pattern = re.compile("|".join(TASK_KEYWORDS), re.IGNORECASE)
    flagged = []
    for s in segments:
        text = s["text"]
        matches = pattern.findall(text)
        if matches:
            flagged.append({
                "timestamp": f"{format_timestamp(s['start'])} - {format_timestamp(s['end'])}",
                "keywords": list(set(m.lower() for m in matches)),
                "quote": text
            })
    return flagged


def export_all_formats(transcription_result: Dict, output_base_path: str):
    """Save .txt timestamped, .srt subtitle, and .json structured bundle."""
    out_dir = os.path.dirname(os.path.abspath(output_base_path))
    os.makedirs(out_dir, exist_ok=True)

    segments = transcription_result["segments"]

    # 1. Plain text with timestamps
    txt_path = f"{output_base_path}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(to_timestamped_text(segments))

    # 2. SRT Subtitles
    srt_path = f"{output_base_path}.srt"
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(to_srt(segments))

    # 3. Tasks & Exams Scanner Briefing (.md)
    tasks = scan_academic_tasks(segments)
    md_path = f"{output_base_path}_academic_briefing.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Academic Briefing: {os.path.basename(output_base_path)}\n\n")
        f.write(f"- **Source File**: `{transcription_result['source']}`\n")
        f.write(f"- **Duration**: {format_timestamp(transcription_result['duration'])}\n")
        f.write(f"- **Transcription Time**: {transcription_result['elapsed_seconds']:.2f}s ({transcription_result['speedup_factor']:.1f}x Realtime)\n\n")
        f.write("## 📌 Detected Tasks, Exams, and Deadlines\n\n")
        if not tasks:
            f.write("_No explicit task/exam keywords detected in this recording._\n")
        else:
            f.write("| Timestamp | Matched Keywords | Spoken Statement |\n")
            f.write("| :--- | :--- | :--- |\n")
            for t in tasks:
                kw_str = ", ".join(t["keywords"])
                f.write(f"| `{t['timestamp']}` | **{kw_str}** | {t['quote']} |\n")

    return {
        "txt": txt_path,
        "srt": srt_path,
        "briefing": md_path
    }
