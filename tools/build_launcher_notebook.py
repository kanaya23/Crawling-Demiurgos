"""Generate the Kaggle launcher notebook.

Keeping the notebook source in one Python builder avoids hand-escaping JSON and
makes the launch/verification logic reviewable in a normal diff.
"""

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
        # DEMIURGOS v2 / Kaggle launcher

        > **Topology**: 2x NVIDIA Tesla T4, FP16, single active process.
        > **Tunnel**: supervised Cloudflare Quick Tunnel. The URL is shown only after public health passes.
        > **Repo**: `kanaya23/Crawling-Demiurgos` (override with `DEMIURGOS_REPO`).
        > **Secrets**: `GITHUB_TOKEN` or `GH_TOKEN` from Kaggle Secrets.

        Run all cells. Do not open an old tunnel tab: Quick Tunnel hostnames die with the process.

        If Chrome reports `DNS_PROBE_POSSIBLE` while the launcher panel says **VERIFIED**, the
        tunnel is live but your local resolver failed. Flush the Chrome host cache
        (`chrome://net-internals/#dns`), try incognito or another browser, or disable Secure DNS
        temporarily. The panel's public-health check uses Python's system resolver; Chrome may use
        a different one.
        """
    ),
    code(
        """
        # [1/5] Pre-flight
        import os, sys, subprocess, json, time, re, socket, shutil, platform
        from pathlib import Path

        print("DemiUrgos pre-flight")
        print("  python  :", sys.version.split()[0])
        print("  platform:", platform.platform())
        for command in ("nvidia-smi", "ffmpeg", "git", "pkill", "fuser"):
            print(f"  {command:10s}:", shutil.which(command) or "missing")
        try:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=True,
            )
            print(gpu.stdout.strip())
        except Exception as exc:
            print("  GPU query notice:", exc)
        """
    ),
    code(
        """
        # [2/5] Sync the private repository
        REPO = os.environ.get("DEMIURGOS_REPO", "kanaya23/Crawling-Demiurgos")
        WORKSPACE = Path("/kaggle/working")
        TARGET = WORKSPACE / "Crawling-Demiurgos"

        public_url = f"https://github.com/{REPO}.git"

        def run(args, timeout=300):
            print("  $", " ".join(args[:3]), "...")
            env = os.environ.copy()
            env["GIT_TERMINAL_PROMPT"] = "0"
            return subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)

        token = None
        try:
            from kaggle_secrets import UserSecretsClient
            secrets = UserSecretsClient()
            token = secrets.get_secret("GITHUB_TOKEN") or secrets.get_secret("GH_TOKEN")
        except Exception:
            pass
        if not token:
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

        auth_url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else public_url
        probe = run(["git", "ls-remote", "--symref", auth_url, "HEAD"], timeout=60)
        if probe.returncode != 0 and not token:
            import getpass
            token = getpass.getpass("GitHub Personal Access Token: ").strip()
            if not token:
                raise SystemExit("GITHUB_TOKEN is required to clone the private repo.")
            auth_url = f"https://x-access-token:{token}@github.com/{REPO}.git"
            probe = run(["git", "ls-remote", "--symref", auth_url, "HEAD"], timeout=60)

        branch = os.environ.get("DEMIURGOS_BRANCH", "").strip() or "main"
        if not os.environ.get("DEMIURGOS_BRANCH"):
            match = re.search(r"ref: refs/heads/(\\S+)\\s+HEAD", probe.stdout or "")
            if match:
                branch = match.group(1)
        print("  branch:", branch)

        if (TARGET / ".git").exists():
            run(["git", "-C", str(TARGET), "remote", "set-url", "origin", auth_url])
            fetched = run(["git", "-C", str(TARGET), "fetch", "--depth", "1", "origin", branch])
            if fetched.returncode != 0:
                raise RuntimeError("git fetch failed: " + (fetched.stderr or fetched.stdout)[-1200:])
            run(["git", "-C", str(TARGET), "reset", "--hard", f"origin/{branch}"])
            print("  repository updated")
        else:
            cloned = run(["git", "clone", "--depth", "1", "--branch", branch, auth_url, str(TARGET)])
            if cloned.returncode != 0:
                print("  git clone failed; trying GitHub REST zipball")
                import io, zipfile, requests
                response = requests.get(
                    f"https://api.github.com/repos/{REPO}/zipball/{branch}",
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                    timeout=180,
                )
                if response.status_code != 200:
                    raise RuntimeError(f"REST sync failed: HTTP {response.status_code}: {response.text[:500]}")
                archive = zipfile.ZipFile(io.BytesIO(response.content))
                root = archive.namelist()[0].split("/")[0]
                TARGET.mkdir(parents=True, exist_ok=True)
                for member in archive.namelist():
                    relative = member[len(root) + 1:]
                    if not relative:
                        continue
                    destination = TARGET / relative
                    if member.endswith("/"):
                        destination.mkdir(parents=True, exist_ok=True)
                    else:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(archive.read(member))
                print("  repository synced via REST")

        if (TARGET / ".git").exists():
            run(["git", "-C", str(TARGET), "remote", "set-url", "origin", f"https://github.com/{REPO}.git"])
        del token, auth_url
        required = ["supervisor.py", "demiurgos/app.py", "manifests", "static/art/catalog.json"]
        missing = [path for path in required if not (TARGET / path).exists()]
        if missing:
            raise RuntimeError("Repository is incomplete: " + ", ".join(missing))
        print("  repository ready:", TARGET)
        """
    ),
    code(
        """
        # [3/5] Core dependencies + cloudflared
        import urllib.request

        def pip_install(*packages):
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *packages],
                check=True,
            )

        try:
            import fastapi, uvicorn, httpx, multipart  # noqa: F401
            print("core Python dependencies present")
        except Exception:
            pip_install("fastapi", "uvicorn[standard]", "httpx", "python-multipart")

        arch = "amd64" if platform.machine().lower() in ("x86_64", "amd64") else "arm64"
        cloudflared_candidates = [
            Path("/usr/local/bin/cloudflared"),
            Path.home() / ".local" / "bin" / "cloudflared",
        ]
        clf = next((path for path in cloudflared_candidates if path.is_file()), None)
        if clf is None:
            target = Path("/usr/local/bin/cloudflared") if os.access("/usr/local/bin", os.W_OK) else Path.home() / ".local" / "bin" / "cloudflared"
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
            print("downloading", url)
            urllib.request.urlretrieve(url, target)
            target.chmod(0o755)
            clf = target
        version = subprocess.run([str(clf), "--version"], capture_output=True, text=True, timeout=10, check=True)
        print("cloudflared:", version.stdout.strip().splitlines()[0])
        print("ffmpeg    :", shutil.which("ffmpeg") or "MISSING")
        print("nvidia-smi:", shutil.which("nvidia-smi") or "MISSING")
        """
    ),
    code(
        """
        # [4/5] Start the supervisor and verify the tunnel
        from IPython.display import display, HTML

        # Stop a previous supervisor on this port. Both tools are optional on Kaggle.
        if shutil.which("pkill"):
            subprocess.run(["pkill", "-f", "supervisor.py --port 8000"], capture_output=True)
        elif shutil.which("fuser"):
            subprocess.run(["fuser", "-k", "8000/tcp"], capture_output=True)
        time.sleep(1)

        supervisor_log_path = WORKSPACE / "supervisor.log"
        supervisor_log = open(supervisor_log_path, "w", encoding="utf-8")
        supervisor_proc = subprocess.Popen(
            [sys.executable, "supervisor.py", "--port", "8000", "--tunnel", "--cloudflared", str(clf)],
            cwd=str(TARGET),
            stdout=supervisor_log,
            stderr=subprocess.STDOUT,
        )
        print("supervisor pid:", supervisor_proc.pid)

        def api(path, method="GET", body=None, timeout=5):
            request = urllib.request.Request(
                f"http://127.0.0.1:8000{path}",
                method=method,
                data=json.dumps(body).encode() if body is not None else None,
                headers={"Content-Type": "application/json"} if body is not None else {},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))

        health = None
        for attempt in range(30):
            try:
                health = api("/_demiurgos/api/health")
                break
            except Exception:
                time.sleep(1)
        if not health:
            print("supervisor did not answer. Last log lines:")
            print(supervisor_log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
            raise RuntimeError("Supervisor failed to start.")

        tunnel = {}
        for attempt in range(90):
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

        def render_launch_card(url, proto=None, restarts=0):
            display(HTML(f'''
            <div style="background:#0D0D24;border:2px solid #0000F2;padding:24px;margin:18px 0;font-family:monospace;color:#F2F2F2">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
                <span style="font-size:20px;font-weight:700">DEMIURGOS / TUNNEL LIVE</span>
                <span style="background:#00F288;color:#0D0D24;padding:4px 10px;font-weight:700">VERIFIED</span>
              </div>
              <p style="color:#8585F9;margin:0 0 16px">Public health passed. The URL below is the current supervised tunnel.</p>
              <a href="{url}" target="_blank" style="display:inline-block;background:#0000F2;color:#F2F2F2;padding:12px 22px;font-weight:700;text-decoration:none">LAUNCH DEMIURGOS &rarr;</a>
              <div style="margin-top:12px;color:#8585F9">{url}</div>
              <div style="margin-top:8px;color:#8585F9;font-size:12px">protocol={proto} / restarts={restarts}</div>
            </div>
            '''))

        tunnel_url = tunnel.get("url") if tunnel.get("status") == "live" else None
        if tunnel_url:
            render_launch_card(tunnel_url, tunnel.get("protocol"), tunnel.get("restarts"))
        else:
            print("TUNNEL NOT LIVE")
            print("  status      :", tunnel.get("status"))
            print("  error code  :", tunnel.get("error_code"))
            print("  error       :", tunnel.get("error"))
            print("  cloudflared :", clf)
            print("  log tail    :")
            print("\\n".join(tunnel.get("log_tail", [])[-30:]))
            raise RuntimeError("Tunnel did not reach verified live state.")
        """
    ),
    code(
        """
        # [5/5] Heartbeat. Keep this cell running while you use the workstation.
        last_url = tunnel_url
        try:
            while True:
                if supervisor_proc.poll() is not None:
                    print("supervisor exited with code", supervisor_proc.returncode)
                    print(supervisor_log_path.read_text(encoding="utf-8", errors="replace")[-2000:])
                    break
                time.sleep(30)
                try:
                    state = api("/_demiurgos/api/state")
                    tunnel = state.get("tunnel", {})
                    slot = state.get("slot", {})
                    current = tunnel.get("url") if tunnel.get("status") == "live" else None
                    if current and current != last_url:
                        last_url = current
                        print("TUNNEL URL CHANGED:", current)
                        render_launch_card(current, tunnel.get("protocol"), tunnel.get("restarts"))
                    if tunnel.get("status") == "error":
                        print("TUNNEL ERROR:", tunnel.get("error_code"), tunnel.get("error"))
                        try:
                            api("/_demiurgos/api/tunnel/restart", method="POST")
                            print("restart requested")
                        except Exception as exc:
                            print("restart request failed:", exc)
                    print(
                        f"[{time.strftime('%H:%M:%S')}] hub={state.get('server', {}).get('uptime_sec')}s "
                        f"slot={slot.get('state')} tool={slot.get('tool_id')} tunnel={tunnel.get('status')}"
                    )
                except Exception as exc:
                    print("heartbeat error:", exc)
        except KeyboardInterrupt:
            print("Stopping supervisor and tunnel...")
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
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

if __name__ == "__main__":
    output = ROOT / "demiurgos_launcher.ipynb"
    output.write_text(json.dumps(NOTEBOOK, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {output} ({len(CELLS)} cells)")
