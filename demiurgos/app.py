"""FastAPI application for the DemiUrgos workstation hub."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import shutil
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import VERSION, Settings
from .filesystem import FileNotFoundFS, FileSystemManager, PathTraversalError
from .gpu import GpuSampler
from .gpu_idle_slot import GpuSlotManager
from .installer import InstallManager
from .manifests import ManifestLoader
from .processes import process_commandline, read_log_page, tail_file
from .proxy import ToolProxy
from .slots import SlotError, SlotManager
from .tunnel import TunnelManager


class Hub:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.ensure_dirs()
        self.started_at = time.time()
        self.loader = ManifestLoader(settings.manifests_dir, project_root=settings.root)
        self.gpu = GpuSampler()
        self.gpu_guard = GpuSlotManager(
            worker_script=Path(__file__).resolve().parent / "workers" / "worker_gpu_idle.py",
            venv_base=settings.workspace,
            enabled=os.environ.get("DEMIURGOS_GPU_GUARD", "1") != "0",
            workload=os.environ.get("DEMIURGOS_GPU_IDLE_WORKLOAD", "auto"),
            duty=float(os.environ.get("DEMIURGOS_GPU_IDLE_DUTY", "0.45")),
            max_vram_mb=int(os.environ.get("DEMIURGOS_GPU_IDLE_MAX_VRAM_MB", "96")),
            target_vram_pct=float(os.environ.get("DEMIURGOS_GPU_IDLE_TARGET_VRAM_PCT", "0.40")),
            allow_cpu_sim=os.environ.get("DEMIURGOS_GPU_GUARD_SIM", "0") == "1",
        )
        self.installer = InstallManager(self.loader, settings)
        self.slots = SlotManager(settings, self.loader, self.gpu, self.installer.probe, gpu_guard=self.gpu_guard)
        self.tunnel = TunnelManager(settings, f"http://127.0.0.1:{settings.port}")
        self.proxy = ToolProxy(self.slots)
        self.fs = FileSystemManager(self.settings.workfolder, self.loader)
        self.fs.ensure_dirs()

    def tool_status(self, manifest, probe: Dict[str, Any]) -> str:
        if self.slots.state == "RUNNING" and self.slots.active_tool_id == manifest.tool_id:
            return "ACTIVE"
        if self.slots.state == "ERROR" and self.slots.active_tool_id == manifest.tool_id:
            return "ERROR"
        job = self.installer.job(manifest.tool_id)
        if job and job.status == "running":
            return "INSTALLING"
        if not manifest.valid:
            return "ERROR"
        if probe.get("ready"):
            return "READY"
        return "NOT_INSTALLED"

    async def snapshot(self) -> Dict[str, Any]:
        gpu = await self.gpu.snapshot()
        tools = []
        installing = []
        for manifest in self.loader.get_all():
            probe = await self.installer.probe(manifest.tool_id)
            status = self.tool_status(manifest, probe)
            if status == "INSTALLING":
                installing.append(manifest.tool_id)
            public = manifest.public()
            public["status"] = status
            public["install"] = probe
            public["errors"] = list(manifest.errors)
            tools.append(public)
        slot = self.slots.snapshot()
        ram_info = {"available": False, "total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "percent": 0.0}
        try:
            import psutil
            vm = psutil.virtual_memory()
            ram_info = {
                "available": True,
                "total_gb": round(vm.total / (1024**3), 1),
                "used_gb": round(vm.used / (1024**3), 1),
                "free_gb": round(vm.available / (1024**3), 1),
                "percent": round(vm.percent, 1),
            }
        except Exception:
            pass

        disk_info = {"available": False, "total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "percent": 0.0}
        try:
            usage = shutil.disk_usage(self.settings.workspace)
            total_gb = round(usage.total / (1024**3), 1)
            used_gb = round(usage.used / (1024**3), 1)
            free_gb = round(usage.free / (1024**3), 1)
            pct = round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0
            disk_info = {
                "available": True,
                "total_gb": total_gb,
                "used_gb": used_gb,
                "free_gb": free_gb,
                "percent": pct,
            }
        except Exception:
            pass

        return {
            "server": {
                "version": VERSION,
                "started_at": self.started_at,
                "uptime_sec": round(time.time() - self.started_at, 1),
                "platform": sys.platform,
                "python": sys.version.split()[0],
                "port": self.settings.port,
                "lite": self.settings.lite,
                "non_lite_status": self.settings.non_lite_status,
                "non_lite_notice": self.settings.non_lite_notice,
                "environment": self.settings.environment,
            },
            "gpu": gpu,
            "gpu_guard": self.gpu_guard.snapshot(),
            "ram": ram_info,
            "disk": disk_info,
            "slot": slot,
            "tools": tools,
            "tunnel": self.tunnel.snapshot(),
            "operations": {
                "installing": installing,
                "activating": slot["state"] == "ACTIVATING",
            },
            "manifest_errors": list(self.loader.errors),
            "timestamp": time.time(),
        }

    def log_path(self, tool_id: str) -> Path:
        return self.settings.tool_log_path(tool_id)


class ActivateRequest(BaseModel):
    tool_id: str


class EvictRequest(BaseModel):
    pass


class GpuGuardConfigRequest(BaseModel):
    paused: Optional[bool] = None
    workload: Optional[str] = Field(default=None, pattern="^(auto|ml_spectral|math_pde|monte_carlo)$")
    duty: Optional[float] = Field(default=None, ge=0.15, le=0.85)
    target_vram_pct: Optional[float] = Field(default=None, ge=0.0, le=0.75)


class GpuLeaseAcquireRequest(BaseModel):
    holder: str = Field(min_length=1, max_length=120)
    tool_id: Optional[str] = None
    ttl_sec: float = Field(default=600.0, ge=2.0, le=7200.0)
    wait_timeout_sec: float = Field(default=120.0, ge=0.2, le=600.0)


class GpuLeaseHeartbeatRequest(BaseModel):
    lease_id: str = Field(min_length=1, max_length=64)
    extend_sec: float = Field(default=600.0, ge=2.0, le=7200.0)


class GpuLeaseReleaseRequest(BaseModel):
    lease_id: str = Field(min_length=1, max_length=64)


def _legacy_status_info(hub: Hub, manifest, probe: Dict[str, Any]) -> Dict[str, Any]:
    status = hub.tool_status(manifest, probe)
    return {
        "id": manifest.tool_id,
        "installed": status in ("READY", "ACTIVE"),
        "active": status == "ACTIVE",
        "installing": status == "INSTALLING",
        "status": status,
        "port": hub.slots.active_port if status == "ACTIVE" else None,
        "probe": probe,
    }


async def _sse_events(hub: Hub, tool_id: str, after: int) -> Any:
    """Yield SSE frames, with comments during quiet pip periods."""
    agen = hub.installer.stream(tool_id, after).__aiter__()
    try:
        while True:
            try:
                event = await asyncio.wait_for(agen.__anext__(), timeout=15.0)
            except asyncio.TimeoutError:
                yield ": ping\n\n"
                continue
            except StopAsyncIteration:
                break
            yield f"data: {json.dumps(event)}\n\n"
    finally:
        try:
            await agen.aclose()
        except Exception:
            pass
    yield "event: end\ndata: {}\n\n"


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.ensure_dirs()
    hub = Hub(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await hub.proxy.start()
        await hub.gpu_guard.start()
        await hub.slots.recover()
        hub.slots.start_watchdog()
        if settings.tunnel_enabled:
            await hub.tunnel.start()
        print(f"[DemiUrgos] Hub ready on http://{settings.host}:{settings.port}")
        try:
            yield
        finally:
            await hub.tunnel.stop()
            await hub.slots.shutdown()
            await hub.gpu_guard.stop()
            await hub.proxy.close()

    app = FastAPI(
        title="DemiUrgos Workstation Hub",
        version=VERSION,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.hub = hub

    settings.static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        if request.url.path in ("/",) or request.url.path.startswith("/_demiurgos"):
            if "text/event-stream" not in response.headers.get("content-type", ""):
                response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ------------------------------------------------------------------
    # Dashboard
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def serve_dashboard():
        index_file = settings.templates_dir / "index.html"
        if not index_file.exists():
            return HTMLResponse("<h1>DemiUrgos</h1><p>templates/index.html is missing.</p>", status_code=500)
        document = index_file.read_text(encoding="utf-8")
        document = document.replace("__VERSION__", VERSION)
        document = document.replace("__BUILD__", settings.build)
        return HTMLResponse(document, headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    @app.get("/_demiurgos/api/health")
    async def health():
        return {
            "status": "ok",
            "version": VERSION,
            "lite": settings.lite,
            "non_lite_status": settings.non_lite_status,
            "environment": settings.environment,
            "uptime_sec": round(time.time() - hub.started_at, 1),
            "slot": hub.slots.state,
            "tool": hub.slots.active_tool_id,
            "gpu_guard": hub.gpu_guard.snapshot()["state"],
            "tunnel": hub.tunnel.snapshot()["status"],
            "timestamp": time.time(),
        }

    @app.get("/_demiurgos/api/gpu-slot")
    async def gpu_slot_status():
        return await hub.gpu_guard.status()

    @app.post("/_demiurgos/api/gpu-slot/config")
    async def gpu_slot_config(body: GpuGuardConfigRequest):
        return await hub.gpu_guard.configure(
            paused=body.paused,
            workload=body.workload,
            duty=body.duty,
            target_vram_pct=body.target_vram_pct,
        )

    @app.post("/_demiurgos/api/gpu-lease/acquire")
    async def gpu_lease_acquire(body: GpuLeaseAcquireRequest):
        try:
            return await hub.gpu_guard.acquire_lease(
                body.holder,
                tool_id=body.tool_id,
                ttl_sec=body.ttl_sec,
                wait_timeout_sec=body.wait_timeout_sec,
            )
        except TimeoutError as exc:
            return JSONResponse({"ok": False, "error": "lease_timeout", "message": str(exc)}, status_code=408)

    @app.post("/_demiurgos/api/gpu-lease/heartbeat")
    async def gpu_lease_heartbeat(body: GpuLeaseHeartbeatRequest):
        res = await hub.gpu_guard.heartbeat_lease(body.lease_id, extend_sec=body.extend_sec)
        if not res.get("ok"):
            return JSONResponse(res, status_code=404)
        return res

    @app.post("/_demiurgos/api/gpu-lease/release")
    async def gpu_lease_release(body: GpuLeaseReleaseRequest):
        return await hub.gpu_guard.release_lease(body.lease_id)

    @app.get("/_demiurgos/api/state")
    async def state():
        return await hub.snapshot()

    @app.get("/_demiurgos/api/diagnostics")
    async def diagnostics():
        tunnel_log = tail_file(settings.tunnel_log_path, lines=120)
        sup_log_path = settings.logs_dir / "supervisor.log"
        if not sup_log_path.exists() and (settings.workspace / "supervisor.log").exists():
            sup_log_path = settings.workspace / "supervisor.log"
        supervisor_log = tail_file(sup_log_path, lines=80)
        return {
            "server": {
                **settings.describe(),
                "pid": __import__("os").getpid(),
                "uptime_sec": round(time.time() - hub.started_at, 1),
            },
            "gpu": await hub.gpu.snapshot(force=True),
            "gpu_guard": await hub.gpu_guard.status(),
            "slot": hub.slots.snapshot(),
            "slot_process": process_commandline(hub.slots.active_pid),
            "tunnel": hub.tunnel.snapshot(),
            "tunnel_log": tunnel_log,
            "supervisor_log": supervisor_log,
            "manifest_errors": list(hub.loader.errors),
            "tools": [
                {
                    "id": manifest.tool_id,
                    "valid": manifest.valid,
                    "errors": manifest.errors,
                    "probe": await hub.installer.probe(manifest.tool_id),
                }
                for manifest in hub.loader.get_all()
            ],
        }

    @app.get("/_demiurgos/api/tools/{tool_id}/logs")
    async def tool_logs(tool_id: str, offset: int = 0, limit: int = 200):
        manifest = hub.loader.get(tool_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Tool not found")
        lines, next_offset, size = read_log_page(hub.log_path(tool_id), offset=offset, limit=limit)
        return {"tool_id": tool_id, "lines": lines, "next_offset": next_offset, "size": size}

    # ------------------------------------------------------------------
    # Installation
    # ------------------------------------------------------------------
    @app.post("/_demiurgos/api/tools/{tool_id}/install")
    async def start_install(tool_id: str):
        manifest = hub.loader.get(tool_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Tool not found")
        try:
            job = await hub.installer.start(tool_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"ok": True, "job": job.to_dict(), "job_id": job.job_id, "status": job.status}

    @app.get("/_demiurgos/api/install/{tool_id}/events")
    async def install_events(tool_id: str, after: int = 0):
        manifest = hub.loader.get(tool_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Tool not found")
        return StreamingResponse(
            _sse_events(hub, tool_id, after),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/_demiurgos/api/install/{tool_id}/cancel")
    async def cancel_install(tool_id: str):
        cancelled = await hub.installer.cancel(tool_id)
        return {"ok": cancelled, "tool_id": tool_id}

    # ------------------------------------------------------------------
    # Slot
    # ------------------------------------------------------------------
    @app.post("/_demiurgos/api/slot/activate")
    async def activate_slot(body: ActivateRequest):
        try:
            snapshot = await hub.slots.activate(body.tool_id)
            return {"ok": True, "slot": snapshot}
        except SlotError as exc:
            status = 409 if exc.code == "TOOL_NOT_INSTALLED" else 500
            return JSONResponse(exc.to_dict(), status_code=status)
        except Exception as exc:
            return JSONResponse(
                {"ok": False, "code": "ACTIVATION_FAILED", "message": str(exc), "log_tail": ""},
                status_code=500,
            )

    @app.post("/_demiurgos/api/slot/evict")
    async def evict_slot():
        try:
            result = await hub.slots.evict()
            return {"ok": True, "result": result, "slot": hub.slots.snapshot()}
        except Exception as exc:
            return JSONResponse(
                {"ok": False, "code": "EVICT_FAILED", "message": str(exc)}, status_code=500
            )

    # ------------------------------------------------------------------
    # Tunnel
    # ------------------------------------------------------------------
    @app.get("/_demiurgos/api/tunnel")
    async def tunnel_state():
        return hub.tunnel.snapshot()

    @app.get("/_demiurgos/api/tunnel/log")
    async def tunnel_log(lines: int = 100):
        return {"lines": tail_file(settings.tunnel_log_path, lines=max(1, min(lines, 500)))}

    @app.post("/_demiurgos/api/tunnel/restart")
    async def tunnel_restart():
        if not settings.tunnel_enabled:
            return JSONResponse(
                {"ok": False, "code": "TUNNEL_DISABLED", "message": "Supervisor was started without --tunnel."},
                status_code=409,
            )
        await hub.tunnel.restart()
        return {"ok": True, "tunnel": hub.tunnel.snapshot()}

    # ------------------------------------------------------------------
    # FileSystem Workfolders API
    # ------------------------------------------------------------------
    @app.get("/_demiurgos/api/fs/tree")
    async def fs_tree():
        try:
            return hub.fs.get_tree()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.post("/_demiurgos/api/fs/upload")
    async def fs_upload(request: Request):
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid form data: {exc}")

        target_folder = form.get("folder") or request.query_params.get("folder") or "shared"
        if not isinstance(target_folder, str):
            target_folder = "shared"

        uploaded_files = []
        for key, val in form.multi_items():
            if hasattr(val, "filename") and getattr(val, "filename", None):
                uploaded_files.append(val)

        if not uploaded_files:
            raise HTTPException(status_code=400, detail="No files uploaded")

        results = []
        for up in uploaded_files:
            try:
                dest_path = hub.fs.prepare_upload_path(target_folder, up.filename)
                with open(dest_path, "wb") as handle:
                    while True:
                        chunk = await up.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                res = hub.fs.describe_file(dest_path, target_folder)
                results.append(res)
            except PathTraversalError as err:
                raise HTTPException(status_code=400, detail=f"Security violation: {err}")
            except Exception as err:
                raise HTTPException(status_code=500, detail=str(err))
            finally:
                try:
                    await up.close()
                except Exception:
                    pass

        return {"ok": True, "uploaded": results, "folder": target_folder}

    @app.get("/_demiurgos/api/fs/download")
    async def fs_download(
        path: str = Query(..., description="Relative file path"),
        inline: bool = Query(False, description="Serve inline for browser preview"),
    ):
        try:
            file_path = hub.fs.resolve_file(path)
        except PathTraversalError as err:
            raise HTTPException(status_code=400, detail=f"Security violation: {err}")
        except FileNotFoundFS as err:
            raise HTTPException(status_code=404, detail=str(err))
        except Exception as err:
            raise HTTPException(status_code=500, detail=str(err))

        if inline:
            guessed, _ = mimetypes.guess_type(str(file_path))
            ext = file_path.suffix.lower()
            if ext in (".srt", ".md", ".log", ".json", ".txt", ".py", ".csv"):
                guessed = "text/plain; charset=utf-8"
            media_type = guessed or "application/octet-stream"
            return FileResponse(
                path=str(file_path),
                media_type=media_type,
                content_disposition_type="inline",
            )

        return FileResponse(
            path=str(file_path),
            filename=file_path.name,
            media_type="application/octet-stream",
        )

    @app.api_route("/_demiurgos/api/fs/delete", methods=["DELETE", "POST"])
    async def fs_delete(request: Request, path: Optional[str] = Query(None)):
        target_path = path
        if not target_path:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    target_path = body.get("path")
            except Exception:
                pass
        if not target_path:
            raise HTTPException(status_code=400, detail="Missing path parameter")

        try:
            hub.fs.delete_file(target_path)
        except PathTraversalError as err:
            raise HTTPException(status_code=400, detail=f"Security violation: {err}")
        except FileNotFoundFS as err:
            raise HTTPException(status_code=404, detail=str(err))
        except Exception as err:
            raise HTTPException(status_code=500, detail=str(err))

        return {"ok": True, "deleted": target_path}

    # ------------------------------------------------------------------
    # Legacy aliases (used by older frontends / local scripts)
    # ------------------------------------------------------------------
    @app.get("/_demiurgos/api/tools")
    async def legacy_tools():
        tools = []
        for manifest in hub.loader.get_all():
            probe = await hub.installer.probe(manifest.tool_id)
            item = manifest.public()
            item["status_info"] = _legacy_status_info(hub, manifest, probe)
            item["port"] = manifest.preferred_port
            tools.append(item)
        return {
            "tools": tools,
            "active_slot": {
                "tool_id": hub.slots.active_tool_id,
                "port": hub.slots.active_port,
                "is_alive": hub.slots.snapshot()["healthy"],
            },
            "timestamp": time.time(),
        }

    @app.get("/_demiurgos/api/tool/{tool_id}")
    async def legacy_tool(tool_id: str):
        manifest = hub.loader.get(tool_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail="Tool not found")
        probe = await hub.installer.probe(tool_id)
        return {"manifest": manifest.public(), "status_info": _legacy_status_info(hub, manifest, probe)}

    @app.get("/_demiurgos/api/gpus")
    async def legacy_gpus():
        gpu = await hub.gpu.snapshot()
        return {
            "gpus": gpu.get("devices", []),
            "source": gpu.get("source"),
            "available": gpu.get("available"),
            "error": gpu.get("error"),
            "active_tool": hub.slots.active_tool_id,
            "active_port": hub.slots.active_port,
            "timestamp": time.time(),
        }

    @app.post("/_demiurgos/api/activate/{tool_id}")
    async def legacy_activate(tool_id: str):
        return await activate_slot(ActivateRequest(tool_id=tool_id))

    @app.post("/_demiurgos/api/evict")
    async def legacy_evict():
        return await evict_slot()

    @app.get("/_demiurgos/api/install/{tool_id}")
    async def legacy_install(tool_id: str, after: int = 0):
        return await install_events(tool_id, after)

    # ------------------------------------------------------------------
    # Active tool proxy
    # ------------------------------------------------------------------
    @app.api_route("/app", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
    async def proxy_app_root(request: Request):
        return await hub.proxy.handle(request, "")

    @app.api_route("/app/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
    async def proxy_app_subpath(request: Request, path: str):
        return await hub.proxy.handle(request, path)

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
    async def proxy_tool_api(request: Request, path: str):
        return await hub.proxy.handle(request, f"api/{path}")

    @app.api_route("/docs", methods=["GET"])
    @app.api_route("/openapi.json", methods=["GET"])
    async def proxy_tool_docs(request: Request):
        return await hub.proxy.handle(request, request.url.path.lstrip("/"))

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
    async def catch_all(request: Request, path: str):
        if path.startswith("_demiurgos") or path.startswith("static"):
            raise HTTPException(status_code=404, detail="Not found")
        return await hub.proxy.handle(request, path)

    return app


# Use ``create_app()`` from supervisor.py (or tests) so each process owns one
# Hub. A module-level app would initialize a second slot/tunnel manager on import.
