"""Generate the Google Colab Single-T4 DemiUrgos-Lite launcher notebook."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip()}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(text).strip(),
    }


CELLS = [
    md(
        """
        # DEMIURGOS-LITE / Google Colab Single-T4 Launcher

        > **Topology**: 1x NVIDIA Tesla T4 (15 GB VRAM), FP16, single active process + evictable Idle-GPU Guard.
        > **Instruments**: `kggl-Transcriber (Lite)` + `IMGenhancePOP (Lite)` + `Voice Studio (SoLi)`.
        > **Tunnel**: supervised Cloudflare Quick Tunnel (verified via `/_demiurgos/api/health`) + Colab proxy fallback.
        > **Repo**: `kanaya23/Crawling-Demiurgos` (override with `DEMIURGOS_REPO` / `DEMIURGOS_BRANCH`).

        Just click **Runtime → Run all**. Wait for Cell `[4/5]` to print your live **LAUNCH DEMIURGOS-LITE** button; Cell `[5/5]` keeps the tunnel monitored and auto-restarts it if needed.

        If Chrome reports `DNS_PROBE_POSSIBLE` while the panel says **VERIFIED**, flush `chrome://net-internals/#dns`, open in incognito, or use the Colab Proxy link printed alongside the tunnel button.
        """
    ),
    code(
        """
        # [1/5] Pre-flight (Single Tesla T4 + Colab RAM/Disk)
        import os, sys, subprocess, json, time, re, shutil, platform
        from pathlib import Path

        print("DemiUrgos-Lite pre-flight")
        print("  python  :", sys.version.split()[0])
        print("  platform:", platform.platform())
        for command in ("nvidia-smi", "ffmpeg", "git", "pkill", "fuser"):
            print(f"  {command:10s}:", shutil.which(command) or "missing")
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=True,
            )
            print("  GPU     :", gpu.stdout.strip())
        except Exception as exc:
            print("  WARNING : No GPU detected (Runtime -> Change runtime type -> T4 GPU):", exc)
        """
    ),
    code(
        """
        # [2/5] Sync repository into /content/Crawling-Demiurgos
        import io, zipfile

        REPO = os.environ.get("DEMIURGOS_REPO", "kanaya23/Crawling-Demiurgos")
        WORKSPACE = Path("/content/demiurgos_workspace")
        (WORKSPACE / "logs").mkdir(parents=True, exist_ok=True)
        TARGET = Path("/content/Crawling-Demiurgos")

        def run_git(args, timeout=300):
            env = os.environ.copy()
            env["GIT_TERMINAL_PROMPT"] = "0"
            return subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)

        public_url = f"https://github.com/{REPO}.git"
        token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip() or None
        auth_url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else public_url

        if (TARGET / "supervisor_lite.py").exists() and not (TARGET / ".git").exists() and os.environ.get("DEMIURGOS_SKIP_SYNC") == "1":
            print("  using existing local directory:", TARGET)
        else:
            probe = run_git(["git", "ls-remote", "--symref", auth_url, "HEAD"], timeout=45)
            branch = os.environ.get("DEMIURGOS_BRANCH", "").strip()
            if not branch:
                match = re.search(r"ref: refs/heads/(\\S+)\\s+HEAD", probe.stdout or "")
                branch = match.group(1) if match else "master"
            print("  branch  :", branch)

            if (TARGET / ".git").exists():
                run_git(["git", "-C", str(TARGET), "remote", "set-url", "origin", auth_url])
                fetched = run_git(["git", "-C", str(TARGET), "fetch", "--depth", "1", "origin", branch])
                if fetched.returncode != 0:
                    raise RuntimeError("git fetch failed: " + (fetched.stderr or fetched.stdout)[-1200:])
                run_git(["git", "-C", str(TARGET), "reset", "--hard", f"origin/{branch}"])
                print("  repository updated")
            else:
                cloned = run_git(["git", "clone", "--depth", "1", "--branch", branch, auth_url, str(TARGET)])
                if cloned.returncode != 0:
                    print("  git clone failed; trying GitHub REST zipball...")
                    if TARGET.exists():
                        shutil.rmtree(TARGET, ignore_errors=True)
                    import urllib.request
                    headers = {"Accept": "application/vnd.github+json"}
                    if token:
                        headers["Authorization"] = f"Bearer {token}"
                    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/zipball/{branch}", headers=headers)
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        raw_zip = resp.read()
                    archive = zipfile.ZipFile(io.BytesIO(raw_zip))
                    root_prefix = archive.namelist()[0].split("/")[0]
                    TARGET.mkdir(parents=True, exist_ok=True)
                    for member in archive.namelist():
                        relative = member[len(root_prefix) + 1:]
                        if not relative:
                            continue
                        dest = TARGET / relative
                        if member.endswith("/"):
                            dest.mkdir(parents=True, exist_ok=True)
                        else:
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_bytes(archive.read(member))
                    print("  repository synced via REST zipball")

            if (TARGET / ".git").exists():
                run_git(["git", "-C", str(TARGET), "remote", "set-url", "origin", public_url])

        del token, auth_url
        required = ["supervisor_lite.py", "demiurgos/app.py", "manifests_lite", "static/art/catalog.json"]
        missing = [p for p in required if not (TARGET / p).exists()]
        if missing:
            raise RuntimeError("Repository is incomplete: " + ", ".join(missing))
        print("  repository ready:", TARGET)
        """
    ),
    code(
        """
        # [3/5] Thin hub runtime dependencies (tools install their own engines from manifests)
        import importlib.util
        import urllib.request

        def pip_install(*packages):
            cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *packages]
            subprocess.run(cmd, check=True)

        core_mods = {
            "fastapi": "fastapi",
            "uvicorn": "uvicorn[standard]",
            "httpx": "httpx",
            "multipart": "python-multipart",
        }
        missing_core = [pkg for mod, pkg in core_mods.items() if importlib.util.find_spec(mod) is None]
        if missing_core:
            print("installing core hub packages:", missing_core)
            pip_install(*missing_core)
        else:
            print("core hub dependencies present")

        if not shutil.which("ffmpeg") and shutil.which("apt-get"):
            print("installing ffmpeg...")
            subprocess.run(["apt-get", "update", "-qq"], check=False)
            subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)

        arch = "amd64" if platform.machine().lower() in ("x86_64", "amd64") else "arm64"
        clf_candidates = [
            Path("/usr/local/bin/cloudflared"),
            Path.home() / ".local" / "bin" / "cloudflared",
        ]
        clf = next((p for p in clf_candidates if p.is_file()), None)
        if clf is None:
            clf = Path("/usr/local/bin/cloudflared") if os.access("/usr/local/bin", os.W_OK) else Path.home() / ".local" / "bin" / "cloudflared"
            clf.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
            print("downloading", url)
            urllib.request.urlretrieve(url, clf)
            clf.chmod(0o755)

        print("cloudflared:", subprocess.run([str(clf), "--version"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[0])
        print("ffmpeg     :", shutil.which("ffmpeg") or "MISSING")
        """
    ),
    code(
        """
        # [4/5] Launch DemiUrgos-Lite and print verified plug-and-play link
        from IPython.display import display, HTML

        for pattern in ("supervisor_lite.py", "supervisor.py --port 8000", "server_app.py --port", "IMGenhancePOP/server.py", "voice-cloner-soli/server.py", "worker_gpu_idle.py"):
            if shutil.which("pkill"):
                subprocess.run(["pkill", "-f", pattern], capture_output=True)
        if shutil.which("fuser"):
            subprocess.run(["fuser", "-k", "8000/tcp"], capture_output=True)
        time.sleep(1)

        launch_env = os.environ.copy()
        launch_env.setdefault("DEMIURGOS_GPU_GUARD", "1")
        launch_env.setdefault("DEMIURGOS_GPU_IDLE_WORKLOAD", "auto")
        launch_env.setdefault("DEMIURGOS_GPU_IDLE_DUTY", "0.45")
        launch_env.setdefault("DEMIURGOS_GPU_IDLE_MAX_VRAM_MB", "96")
        launch_env.setdefault("DEMIURGOS_GPU_IDLE_TARGET_VRAM_PCT", "0.40")

        log_path = WORKSPACE / "logs" / "supervisor_lite.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", encoding="utf-8")
        supervisor_proc = subprocess.Popen(
            [sys.executable, "supervisor_lite.py", "--port", "8000", "--tunnel", "--cloudflared", str(clf)],
            cwd=str(TARGET),
            env=launch_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        print("supervisor_lite pid:", supervisor_proc.pid)

        def api(path, method="GET", body=None, timeout=5):
            req = urllib.request.Request(
                f"http://127.0.0.1:8000{path}",
                method=method,
                data=json.dumps(body).encode() if body is not None else None,
                headers={"Content-Type": "application/json"} if body is not None else {},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        health = None
        for _ in range(30):
            if supervisor_proc.poll() is not None:
                break
            try:
                health = api("/_demiurgos/api/health")
                break
            except Exception:
                time.sleep(1)
        if not health:
            print("supervisor_lite failed to start. Log tail:")
            print(log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
            raise RuntimeError("Supervisor failed to start.")

        tunnel = {}
        for attempt in range(90):
            if supervisor_proc.poll() is not None:
                break
            try:
                state = api("/_demiurgos/api/state")
                tunnel = state.get("tunnel", {})
                if tunnel.get("status") in ("live", "error"):
                    break
            except Exception:
                pass
            if attempt % 10 == 0:
                print("waiting for tunnel:", tunnel.get("status", "starting"))
            time.sleep(1)

        colab_proxy_url = None
        try:
            from google.colab.output import eval_js
            colab_proxy_url = eval_js("google.colab.kernel.proxyPort(8000)")
        except Exception:
            pass

        def render_launch_card(url, colab_url=None, proto=None, restarts=0):
            extra = (
                f'<div style="margin-top:12px;font-size:12.5px;color:#44474E">Colab proxy backup: '
                f'<a href="{colab_url}" target="_blank" style="color:#0B57D0;font-weight:500">{colab_url}</a></div>'
                if colab_url else ""
            )
            display(HTML(f'''
            <div style="background:#ECF0F8;border:1px solid #C4C6D0;border-radius:24px;padding:24px;margin:18px 0;font-family:system-ui,-apple-system,sans-serif;color:#191C20">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:12px;flex-wrap:wrap">
                <span style="font-size:20px;font-weight:700;letter-spacing:-0.01em">DemiUrgos Lite · Single-T4</span>
                <span style="background:#9FF2E2;color:#00201B;padding:4px 12px;border-radius:9999px;font-size:12px;font-weight:600">Verified</span>
              </div>
              <p style="color:#44474E;margin:0 0 16px;font-size:14px">Public health passed on Tesla T4. Open the workspace below.</p>
              <a href="{url}" target="_blank" style="display:inline-block;background:#0B57D0;color:#FFFFFF;padding:11px 22px;border-radius:9999px;font-size:14px;font-weight:600;text-decoration:none">Launch DemiUrgos Lite</a>
              <div style="margin-top:12px;font-family:monospace;font-size:12.5px;color:#0B57D0">{url}</div>
              <div style="margin-top:4px;color:#44474E;font-size:12px">protocol={proto} · restarts={restarts}</div>
              {extra}
            </div>
            '''))

        tunnel_url = tunnel.get("url") if tunnel.get("status") == "live" else None
        if tunnel_url:
            try:
                guard_info = api("/_demiurgos/api/gpu-slot")
                print("GPU Idle Guard:", guard_info.get("state"), "| workload:", guard_info.get("workload"))
            except Exception:
                pass
            render_launch_card(tunnel_url, colab_proxy_url, tunnel.get("protocol"), tunnel.get("restarts"))
        elif colab_proxy_url:
            print("Cloudflare tunnel unavailable (", tunnel.get("error_code"), tunnel.get("error"), "); using Colab proxy:")
            render_launch_card(colab_proxy_url, None, "colab-proxy", 0)
            tunnel_url = colab_proxy_url
        else:
            print("TUNNEL NOT LIVE")
            print("  status     :", tunnel.get("status"))
            print("  error code :", tunnel.get("error_code"))
            print("  error      :", tunnel.get("error"))
            print("  log tail   :")
            print("\\n".join(tunnel.get("log_tail", [])[-30:]))
            print("supervisor log:")
            print(log_path.read_text(encoding="utf-8", errors="replace")[-2000:])
            raise RuntimeError("Tunnel did not reach verified live state.")
        """
    ),
    code(
        """
        # [5/5] Heartbeat & auto-recovery. Keep this cell running while using DemiUrgos-Lite.
        last_url = tunnel_url
        try:
            while True:
                if supervisor_proc.poll() is not None:
                    print("supervisor_lite exited with code", supervisor_proc.returncode)
                    print(log_path.read_text(encoding="utf-8", errors="replace")[-2000:])
                    break
                time.sleep(30)
                try:
                    state = api("/_demiurgos/api/state")
                    tunnel = state.get("tunnel", {})
                    slot = state.get("slot", {})
                    current = tunnel.get("url") if tunnel.get("status") == "live" else None
                    if current and current != last_url:
                        last_url = current
                        print("TUNNEL URL UPDATED:", current)
                        render_launch_card(current, colab_proxy_url, tunnel.get("protocol"), tunnel.get("restarts"))
                    if tunnel.get("status") == "error":
                        print("TUNNEL ERROR:", tunnel.get("error_code"), tunnel.get("error"))
                        try:
                            api("/_demiurgos/api/tunnel/restart", method="POST")
                            print("tunnel restart requested")
                        except Exception as exc:
                            print("tunnel restart failed:", exc)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] hub={state.get('server', {}).get('uptime_sec')}s "
                        f"slot={slot.get('state')} tool={slot.get('tool_id')} "
                        f"guard={state.get('gpu_guard', {}).get('state')} tunnel={tunnel.get('status')}"
                    )
                except Exception as exc:
                    print("heartbeat error:", exc)
        except KeyboardInterrupt:
            print("Stopping DemiUrgos-Lite supervisor and tunnel...")
            supervisor_proc.terminate()
            try:
                supervisor_proc.wait(timeout=10)
            except Exception:
                supervisor_proc.kill()
            print("cleanup complete")
        """
    ),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

if __name__ == "__main__":
    output = ROOT / "demiurgos_lite_colab.ipynb"
    output.write_text(json.dumps(NOTEBOOK, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {output} ({len(CELLS)} cells)")
