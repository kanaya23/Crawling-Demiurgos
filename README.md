# DEMIURGOS v2

> One notebook. One GPU slot. Every instrument.

DemiUrgos is a single-slot workstation hub and process supervisor designed primarily for Google Colab (`DemiUrgos-Lite` on a single NVIDIA Tesla T4) and local development workstations. It serves a manifest-driven catalog, installs only the modules a tool is missing, terminates the previous process tree before binding the next tenant, manages a `>=40%` VRAM idle-GPU guard with unified Hub leases, and supervises a Cloudflare Quick Tunnel that is only shown as **live** after the public health endpoint answers.

See [system_guide.md](system_guide.md) for the full Lite architecture, GPU lease protocol, and instrument wiring.

The dashboard is a ground-up AEGIS implementation: visible grid, condensed
display type, crawler plates converted to transparent ink, a live specimen
window, a nine-style art matrix and a generation-keyed workstation frame.

---

## 1. Why the old build failed

| Defect | Cause | Fix |
|---|---|---|
| Dead `trycloudflare.com` URL | launcher started cloudflared once, never waited for public health, never restarted | `demiurgos/tunnel.py` waits for DNS + public `/health`, restarts with backoff, forces HTTP/2 first |
| Image enhancer opened the transcriber | iframe source only assigned when it did not contain `/app` | iframe URL carries `slot` + `gen`; every activation reloads |
| Frozen install bar | JS read `pct`/`phase=="complete"`; server sent `percent`/`"done"` | one event schema, contract tests |
| `PORT UNDEFINED`, blank specs | JS read fields the manifests did not have | manifest v2 + public state contract |
| White art rectangles | source renders are black on opaque white | `tools/build_plates.py` converts luminance to alpha |
| Long transcription 524 | one blocking HTTP request | async job registry + SSE + on-demand result files |
| Fake GPU telemetry | simulated fallback in `query_nvidia_smi` | `source: unavailable/error`; never fabricate numbers |
| Stale tool / VRAM leak | parent-only kill, no runtime state | process-group kill, `slot.json`, startup adopt-or-kill, VRAM wait |

---

## 2. Quickstart

### Google Colab (DemiUrgos-Lite, Default)

1. Open `demiurgos_lite_colab.ipynb` in a Colab runtime with **T4 GPU** and internet.
2. Run all cells. The thin bootloader clones the public repo, installs minimal hub dependencies and `cloudflared`, starts `supervisor_lite.py --tunnel`, verifies the public URL, and keeps a heartbeat cell alive.
3. Open the verified URL and install/activate instruments from the catalog.

The notebook shows a URL only after `/_demiurgos/api/health` passes through the
tunnel. If the tunnel is down it prints the error code and the tunnel log tail
instead of a dead link.

### Local

```bash
pip install -r requirements.txt        # or -r requirements-dev.txt for psutil & playwright
python tools/build_plates.py --check
python -m unittest discover -s tests -v
python supervisor_lite.py --port 8000
```

Open <http://localhost:8000>. To test the tunnel locally:

```bash
python supervisor_lite.py --port 8000 --tunnel --cloudflared /path/to/cloudflared
```

`tunnel_runner.py` is a standalone debug runner for the same manager.

---

## 3. Architecture

```
supervisor.py                 CLI -> uvicorn
demiurgos/
  config.py                   paths, ports, timeouts
  manifests.py                schema v2 discovery/validation
  models.py                   Manifest + art fallback
  gpu.py                      truthful nvidia-smi parser/cache
  processes.py                process groups, ports, log tails
  installer.py                probe + idempotent install jobs + SSE
  slots.py                    single-slot state machine, watchdog, recovery
  proxy.py                    streaming reverse proxy, idle/error pages
  tunnel.py                   supervised cloudflared + verified state
  app.py                      FastAPI factory, API, static, lifespan
  console.py                  crawler ASCII banner
templates/index.html          AEGIS landing + live cockpit
static/css/                   tokens, landing, dashboard
static/js/                    art deck and dashboard controller
static/art/                   36 transparent plates + 18 ASCII files + catalog
tools/build_plates.py         Arts/renders -> alpha plates
tools/build_launcher_notebook.py  regenerates the launcher
tools/kggl-Transcriber/       async Whisper job API + tool UI
tools/IMGenhancePOP/          async HYPIR batch API + tool UI
tests/                        unittest suite + optional Playwright smoke
```

The old `manifest_loader.py` and `slot_manager.py` are compatibility shims; new
code imports `demiurgos.*`.

---

## 4. Slot protocol

`IDLE -> ACTIVATING -> RUNNING -> EVICTING -> IDLE` (plus `ERROR`).

1. **Probe** the manifest's modules, repositories and weights.
2. **Evict** the current process tree (POSIX process group / Windows
   `taskkill /T /F`), wait for the port, and ask nvidia-smi to confirm VRAM
   release. If nvidia-smi is unavailable the result is `verified: false`; the
   hub does not claim success it cannot observe.
3. **Spawn** with a free port, `PYTHONUNBUFFERED=1`, resolved `PYTHONPATH`, and
   the tool's own log file.
4. **Prove** the health endpoint answers before the workstation frame is handed
   over. A process that exits or never answers is evicted.
5. Persist `workspace/slot.json`; on restart, adopt a live matching process or
   kill it and return to idle.

A watchdog marks the slot `ERROR` after three failed health probes. It does not
restart a broken tool in a loop.

---

## 5. Manifests (schema v2)

```json
{
  "schema": 2,
  "id": "my-tool",
  "name": "My Tool",
  "version": "1.0.0",
  "category": "Reasoning",
  "summary": "...",
  "description": "...",
  "badges": ["Dual T4"],
  "art": {"style": "math_circuit", "columns": 140},
  "vram_gb": 12,
  "install": {
    "python_modules": ["my_module", "fastapi", "python_multipart"],
    "pip_packages": ["my-package", "fastapi", "python-multipart"],
    "git": [],
    "weights": []
  },
  "runtime": {
    "source_dir": "tools/my-tool",
    "entrypoint": "server.py",
    "args": ["--port", "{port}"],
    "preferred_port": 8103,
    "health_path": "/api/health",
    "ready_timeout_sec": 60,
    "pythonpath": ["{source_dir}", "{workspace_dir}"],
    "env": {},
    "preflight": [{"kind": "command", "name": "ffmpeg"}]
  }
}
```

- `python_modules` are import names; `pip_packages` are installed only when the
  corresponding module is missing. This protects Kaggle's matched torch/CUDA
  stack.
- `source_dir` must be repo-relative. Absolute paths are rejected.
- `art` selects one of the nine crawler styles; `tools/build_plates.py` owns the
  catalog.

---

## 6. API

```
GET  /_demiurgos/api/health
GET  /_demiurgos/api/state
GET  /_demiurgos/api/diagnostics
GET  /_demiurgos/api/tools/{id}/logs?offset=&limit=
POST /_demiurgos/api/tools/{id}/install
GET  /_demiurgos/api/install/{id}/events?after=
POST /_demiurgos/api/install/{id}/cancel
POST /_demiurgos/api/slot/activate   {"tool_id": "..."}
POST /_demiurgos/api/slot/evict
GET  /_demiurgos/api/tunnel
GET  /_demiurgos/api/tunnel/log
POST /_demiurgos/api/tunnel/restart
GET  /app[/{path}]                   active tool (iframe)
GET  /api/{path}                     active tool API (compat)
```

The dashboard polls `state` every 2.5s. Install progress is SSE with
`seq/phase/percent/message/log/done/error`; the UI never reads a second naming
scheme.

### Tool APIs

- Transcriber: `POST /api/jobs` → `202`, `GET /api/jobs/{id}`,
  `/events`, `/cancel`, `/result/{txt|srt|briefing|json}`,
  `/download/{fmt}`. The old blocking `/api/transcribe` is gone; the local batch
  runner uses the job API.
- Image enhancer: `POST /api/restore` → `202`, `GET /api/job/{id}`,
  `/api/restore/{id}/events`, `/cancel`, `/results`, file/download routes.

Both tools bind `127.0.0.1` and are only reachable through the proxy.

---

## 7. Art pipeline

The source renders live in `../Arts/renders` (outside this repo). They are black
glyphs on opaque white, so the build converts luminance to alpha and writes
paper-coloured transparent plates:

```bash
python tools/build_plates.py          # regenerate
python tools/build_plates.py --check  # 36 plates, 18 ascii files, catalog
```

The nine styles are classic, cyber matrix, unicode blocks, math circuit,
directional vectors, minimalist, solid silhouette, alphanumeric and
Floyd-Steinberg. The landing page uses the catalog for the hero deck, the
nine-plate matrix and the protocol ASCII signatures. The source `Arts/` and
`hermes-reference/` directories are not modified.

---

## 8. Cloudflare Quick Tunnel

Quick Tunnels are ephemeral. The manager:

1. Resolves cloudflared and records its version.
2. Starts with `--protocol http2 --edge-ip-version 4` (falls back to auto/QUIC).
3. Waits for a URL, then waits for **DNS** and a public 200 from
   `/_demiurgos/api/health`.
4. Restarts the process when it exits, with backoff and a new URL.
5. Writes `workspace/tunnel.json` and `workspace/logs/tunnel.log`.
6. Exposes `POST /_demiurgos/api/tunnel/restart`.

The public health wait is deliberately patient: the first DNS query for a new
Quick Tunnel hostname often returns NXDOMAIN for several seconds. Killing the
tunnel at that moment guarantees a false failure.

If the Kaggle kernel stops, the tunnel dies. No local process can keep an
account-less Quick Tunnel alive after its host session ends. Rapidly creating
and discarding many Quick Tunnels can also be throttled by Cloudflare; the
manager backs off, and the notebook only restarts after an explicit error.

**Access:** the Quick Tunnel URL is the only access boundary in this build.
Both tools bind `127.0.0.1`, so they are not directly reachable, but anyone with
the URL can use the hub. Do not share it. Add an access gate before exposing
private data.

---

## 9. Tests and verification

```bash
python -m unittest discover -s tests -v
python tests/ui_smoke.py          # optional; supervisor on :8000 + Playwright
```

The unittest suite covers manifests, alpha plates, nvidia-smi parsing, install
probing, slot activation/swap/eviction, process-tree termination, health
timeouts, crashes, orphan adoption, proxy routing, SSE contracts, tunnel
lifecycle and tool helpers. It does not require a GPU or network.

The Playwright smoke mocks state/activation and asserts the iframe source
changes from `slot=tool-a&gen=1` to `slot=tool-b&gen=2`.

Live tunnel smoke on this machine reached:

```
status=live protocol=http2
https://oaks-attempting-busy-clara.trycloudflare.com/_demiurgos/api/health -> 200
```

Quick Tunnel hostnames are disposable; use the one printed by the current
notebook, not that historical example.

---

## 10. Troubleshooting

- **TUNNEL: ERROR / binary_missing** — cloudflared is not installed. Run the
  launcher's dependency cell or pass `--cloudflared`.
- **TUNNEL: ERROR / unreachable** — DNS propagated but public health failed.
  Check `workspace/logs/tunnel.log`; the manager already retried HTTP/2 and QUIC.
- **Chrome says `DNS_PROBE_POSSIBLE` but the notebook says VERIFIED** — the
  tunnel is live and Python's resolver reached it; Chrome is using a different
  resolver (Secure DNS/DoH, a VPN, or a negative cache). Flush
  `chrome://net-internals/#dns`, run `ipconfig /flushdns` on Windows, disable
  Secure DNS temporarily, or open the URL in another browser. This was one of
  the failure modes behind the original screenshot.
- **Activation 409 TOOL_NOT_INSTALLED** — open the tool drawer and build the
  environment; the plan lists missing modules.
- **Activation 500 HEALTH_TIMEOUT** — read the tool log tail in the drawer. The
  process was evicted; fix the entrypoint and deploy again.
- **SLOT: ERROR** — the watchdog lost health. The EVICT button terminates the
  process tree and releases the slot.
- **No GPU numbers** — nvidia-smi is unavailable; the UI shows `NO DRIVER`
  rather than simulated T4 values.

---

## 11. Art notice

The crawler renders belong to the `Arts/` archive; the web copies in `static/art/` are derived alpha plates.
