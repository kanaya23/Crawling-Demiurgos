# kggl-Transcriber: Dual-T4 Academic Audio & Video Transcriber

A high-performance speech-to-text workstation optimized specifically for Kaggle's free dual NVIDIA Tesla T4 GPUs (32GB VRAM total). 

Built to handle long, reverberant classroom lectures, Google Meet recordings, and technical academic discussions in Bahasa Indonesia with full OpenAI Whisper `large-v3` precision, zero truncations, and 2x realtime speedups.

---

## 1. Architectural Highlights

```
                          [Source Video / Audio]
                                    │
                         (Local or Server FFmpeg)
                                    ▼
                        [16kHz Mono Master Audio]
                                    │
                                    ▼
                [Automatic Midpoint Splitting at Duration / 2]
                       ┌────────────┴────────────┐
                       ▼                         ▼
                 [Part 1: WAV]             [Part 2: WAV]
                       │                         │
                       ▼                         ▼
             [GPU 0: Tesla T4]          [GPU 1: Tesla T4]
             faster-whisper FP16        faster-whisper FP16
             (Large-v3, 32 layers)      (Large-v3, 32 layers)
                       │                         │
                       └────────────┬────────────┘
                                    ▼
               [Chronological Merge & Timestamp Adjustment]
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
   [Timestamped .TXT]       [SubRip .SRT]         [Academic Briefing .MD]
   [00:12:34 -> ...]        Video subtitles       Detected tasks, exams,
                                                  deadlines & quotes
```

### Why Dual T4 Parallelism Matters
Standard Whisper inference processes audio sequentially on a single GPU. `kggl-Transcriber` splits long recordings into two halves and dispatches Part 1 to `cuda:0` and Part 2 to `cuda:1` concurrently. Part 2 timestamps are offset by `+ midpoint_seconds` and merged seamlessly. A 90-minute lecture is transcribed in approximately 3 to 4 minutes.

---

## 2. Directory Structure

```text
kggl-Transcriber/
├── dual_gpu_engine.py             # Core dual-T4 Whisper engine (CTranslate2 FP16 + VAD)
├── server_app.py                  # FastAPI hardware supervisor & chunked upload handler
├── web_ui.html                    # Editorial motion-design frontend (zero slop, WCAG AA)
├── local_batch_runner.py          # Windows client for 1-click batching local video folders
├── kggl_transcriber_launcher.ipynb # Turnkey 1-cell notebook for Kaggle
├── guide.md                       # Complete operational runbook (this document)
└── journal.md                     # State persistence ledger & benchmark log
```

---

## 3. Quickstart: 3 Ways to Run

### Method A: Web UI via Kaggle Notebook (Recommended for Interactive Use)

1. **Create a Kaggle Notebook**:
   - Go to [kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
   - Under **Notebook Options** (right sidebar):
     - **Accelerator**: Select **GPU T4 x 2**.
     - **Internet**: Toggle to **On** (required for model downloads and tunnels).
2. **Import or Paste `kggl_transcriber_launcher.ipynb`**:
   - Upload the notebook file or copy the cells.
3. **Run Cell 1, 2, and 3**:
   - Cell 3 boots `server_app.py` in the background and opens a Cloudflare Quick Tunnel.
   - Click the printed URL: `https://xxxx.trycloudflare.com`.
4. **Transcribe in Browser**:
   - Drag and drop your lecture video or paste a Google Drive / YouTube link.
   - Click **Execute Dual-T4 Transcription**.
   - Download the timestamped `.txt`, `.srt`, and `_academic_briefing.md` with one click.

---

### Method B: Local Batch Runner (Best for Folders of Local MP4s)

If you have multiple local video recordings on your Windows PC (e.g., `C:\Users\Mantissa\Videos\*.mp4`), you do not need to upload huge multi-gigabyte video files through the browser.

`local_batch_runner.py` uses local `ffmpeg` to strip video frames and compress the audio into a lightweight 16kHz mono WAV locally (shrinking a 300MB video to ~15MB in 3 seconds) before transmitting it to Kaggle.

**Command**:
```bash
python local_batch_runner.py \
  --url "https://xxxx.trycloudflare.com" \
  --files "C:\Users\Mantissa\Videos\lecture1.mp4" "C:\Users\Mantissa\Videos\lecture2.mp4" \
  --out "C:\Users\Mantissa\Videos\Transkripsi\Matematika"
```

The script uploads each small WAV in 20MB chunks, triggers dual-GPU parallel inference, and saves `.txt`, `.srt`, and task briefings directly to your local folder.

---

### Method C: Headless via Antigravity `agentic-jupyter` MCP

If you are working with Antigravity directly via link-based Jupyter execution:

1. Connect to your Kaggle VS Code proxy URL:
   ```python
   jupyter_connect(url="https://kkb-production.jupyter-proxy.kaggle.net/k/.../proxy")
   ```
2. Spawn the batch script as a background daemon immune to the 60-second shell timeout:
   ```python
   jupyter_spawn_daemon(
       name="transcribe_batch",
       command="python kggl-Transcriber/dual_gpu_engine.py",
       log_file="transcribe.log"
   )
   ```
3. Tail live status:
   ```python
   jupyter_daemon_logs(name="transcribe_batch", lines=20)
   ```

---

## 4. Hardware Constraints & Field Solutions

### 1. The Turing Architecture Constraint (Tesla T4 = FP16 Only)
* **Trap**: NVIDIA Tesla T4 is Turing (`sm_75`). It possesses dedicated FP16 Tensor Cores but **completely lacks native BF16 (bfloat16) hardware units**. Specifying `torch.bfloat16` or `compute_type="bfloat16"` forces slow CPU/software emulation (destroying throughput by 10x) or throws runtime exceptions.
* **Solution**: `dual_gpu_engine.py` hard-locks `compute_type="float16"`, running at the absolute peak throughput of T4 Tensor Cores.

### 2. The Cloudflare 100MB Body Limit Trap
* **Trap**: Standard Cloudflare Quick Tunnels (`trycloudflare.com`) reject HTTP POST requests exceeding 100 MB (`413 Request Entity Too Large`). Uploading a 200MB lecture video via a standard `<input type="file">` fails silently or errors.
* **Solution**: `web_ui.html` and `local_batch_runner.py` slice files into 20 MB chunks using `Blob.slice()` and stream them sequentially to `/api/upload-chunk`. The server reassembles the binary in `/tmp` before transcription begins.

### 3. The Kaggle 60-Second Shell Timeout
* **Trap**: Running synchronous terminal commands in Kaggle via notebooks or web shells halts at 60 seconds with error code `124`.
* **Solution**: `kggl_transcriber_launcher.ipynb` uses detached background processes (`subprocess.Popen` / `jupyter_spawn_daemon`) with dedicated log files, completely bypassing frontend shell timeouts.

### 4. Preventing Hallucinations During Classroom Pauses
* **Trap**: When teachers pause, write on the whiteboard, or leave the room, standard Whisper can hallucinate repeating phrases ("Terima kasih", "Subtitle by...").
* **Solution**: Silero VAD (Voice Activity Detection) is enabled (`vad_filter=True`, `min_silence_duration_ms=500`). Audio segments without active human voice are trimmed before entering Whisper attention layers.

---

## 5. Dynamic Prompt Synthesis & Domain Tuning

Instead of forcing users to craft complex raw prompt paragraphs, `kggl-Transcriber` uses an automated **Prompt Engineering Engine** driven by two simple inputs: **Language** and **Topic**.

### Pre-Tuned Topic Presets

| Topic Preset | Engine Behavior & Generated Vocabulary Prefix |
| :--- | :--- |
| **`Umum / Netral`** *(Default)* | **Zero-bias baseline**. Uses punctuation-only guidance. Eliminates false phonetic snapping, hallucinations during classroom silence, and domain warping. |
| **`Matematika & Keuangan`** | Injects terms: *anuitas, suku bunga, angsuran pokok, sisa pinjaman, matriks, invers, determinan, rumus, tugas mandiri, ulangan harian, kalkulator*. |
| **`IT & Coding`** | Injects terms: *Python, TypeScript, API, Docker, database, Git, backend, frontend, cloud, terminal, bugs, repository, architecture*. |
| **`Sains & Laboratorium`** | Injects terms: *fisika, biologi, kimia, laboratorium, eksperimen, rumus, hipotesis, metode ilmiah*. |
| **`Custom Topic...`** | Enter any custom string (e.g. `Sejarah Perang Dunia`). The engine automatically wraps it into a natural domain anchor prefix. |

---

## 6. Automated Task & Deadline Detection
Every segment is parsed against regex patterns targeting announcements:
- Tasks & Homework: `tugas`, `pr`, `tugas mandiri`, `kumpul`, `keluar kelas`
- Exams & Tests: `ulangan`, `ujian`, `ulangan harian`, `kisi-kisi`
- Deadlines & Rules: `hari selasa`, `hari rabu`, `kalkulator`, `catatan`, `konsekuensi`

The engine compiles these into a dedicated Markdown table (`_academic_briefing.md`) alongside the full transcript so you can spot teacher mandates in seconds without reading an entire 80-page text dump.
