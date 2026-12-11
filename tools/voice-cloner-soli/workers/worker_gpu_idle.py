"""Evictable background GPU compute worker to prevent Google Colab idle-GPU reclamation.

Runs lightweight, VRAM-bounded mathematical and ML workloads (subspace power-iteration SVD,
2D Helmholtz/diffusion stencil + FFT, or quasi-Monte Carlo paths) at a controlled duty cycle
so `nvidia-smi` utilization stays active while preserving any primed model already in VRAM.
Exits within ~50 ms on SIGTERM/SIGINT/stdin-EOF when an application job requests the GPU slot.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import signal
import sys
import threading
import time
from typing import Optional

STOP_EVENT = threading.Event()


def _handle_stop_signal(_signum: int, _frame: object) -> None:
    STOP_EVENT.set()


def _watch_stdin_eof() -> None:
    """Trigger immediate eviction if the parent closes the control pipe or dies."""
    try:
        while not STOP_EVENT.is_set():
            chunk = sys.stdin.buffer.read(1)
            if not chunk:
                STOP_EVENT.set()
                return
    except Exception:
        STOP_EVENT.set()


def _emit(payload: dict) -> None:
    sys.stdout.write(f"SLOT_TELEMETRY:{json.dumps(payload)}\n")
    sys.stdout.flush()


def _choose_matrix_dim(free_bytes: int, max_vram_mb: int, elem_bytes: int, tensors_count: int = 6) -> int:
    """Pick largest safe square dimension n whose working set fits in <=12% of free VRAM."""
    budget = min(max_vram_mb * 1024 * 1024, max(8 * 1024 * 1024, int(free_bytes * 0.12)))
    for n in (2048, 1536, 1024, 768, 512, 384, 256):
        est = n * n * elem_bytes * tensors_count
        if est <= budget:
            return n
    return 256


def _sync_vram_reservoir(
    torch_mod,
    state: dict,
    device: str,
    target_vram_pct: float,
    min_free_mb: int,
) -> tuple[int, int]:
    """Maintain total GPU VRAM usage >= target_vram_pct using evictable FP16 chunks."""
    free_bytes, total_bytes = torch_mod.cuda.mem_get_info(device)
    if total_bytes <= 0:
        return free_bytes, total_bytes

    reservoir: list = state.setdefault("reservoir", [])
    used_bytes = max(0, total_bytes - free_bytes)
    # mem_get_info() excludes ~3% CUDA context/driver headroom vs nvidia-smi memory.total.
    effective_ratio = min(0.78, target_vram_pct + 0.03) if target_vram_pct > 0.0 else 0.0
    target_bytes = int(total_bytes * effective_ratio)
    min_free_bytes = max(0, int(min_free_mb)) * 1024 * 1024
    alloc_hysteresis = 16 * 1024 * 1024
    trim_hysteresis = 192 * 1024 * 1024
    chunk_cap_bytes = 512 * 1024 * 1024

    if target_vram_pct <= 0.0 and reservoir:
        reservoir.clear()
        gc.collect()
        torch_mod.cuda.empty_cache()
        return torch_mod.cuda.mem_get_info(device)

    if target_vram_pct > 0.0 and used_bytes < (target_bytes - alloc_hysteresis):
        available_for_add = free_bytes - min_free_bytes
        if available_for_add > 16 * 1024 * 1024:
            needed = min(target_bytes - used_bytes, available_for_add)
            while needed >= 16 * 1024 * 1024 and not STOP_EVENT.is_set():
                slice_bytes = min(needed, chunk_cap_bytes)
                elems = max(1, slice_bytes // 2)
                tensor = torch_mod.empty((elems,), device=device, dtype=torch_mod.float16).uniform_(-0.1, 0.1)
                reservoir.append(tensor)
                needed -= slice_bytes
            free_bytes, total_bytes = torch_mod.cuda.mem_get_info(device)
    elif used_bytes > (target_bytes + trim_hysteresis) and reservoir:
        while reservoir and (total_bytes - free_bytes) > (target_bytes + alloc_hysteresis):
            reservoir.pop()
            torch_mod.cuda.empty_cache()
            free_bytes, total_bytes = torch_mod.cuda.mem_get_info(device)
        gc.collect()
        torch_mod.cuda.empty_cache()
        free_bytes, total_bytes = torch_mod.cuda.mem_get_info(device)

    return free_bytes, total_bytes


def _touch_vram_reservoir(state: dict) -> None:
    """Touch a slice of the VRAM reservoir so allocated GPU pages stay active."""
    reservoir = state.get("reservoir")
    if not reservoir:
        return
    head = reservoir[0]
    if head.numel() >= 4096:
        head[:4096].mul_(1.0001).clamp_(-0.2, 0.2)


def _run_ml_spectral_step(torch_mod, state: dict, n: int, device: str, dtype) -> tuple[str, float]:
    """Subspace power-iteration + randomized spectral residual estimation on GPU."""
    if state.get("n") != n or state.get("mode") != "ml_spectral":
        reservoir = state.get("reservoir", [])
        state.clear()
        state["reservoir"] = reservoir
        state["mode"] = "ml_spectral"
        state["n"] = n
        # Generate streaming synthetic acoustic-covariance sketch A = X^T X / n
        x = torch_mod.randn((n, n), device=device, dtype=dtype)
        state["A"] = (x @ x.T) / float(n)
        k = min(64, max(16, n // 16))
        q = torch_mod.randn((n, k), device=device, dtype=dtype)
        state["Q"] = q / (q.norm(dim=0, keepdim=True) + 1e-6)
        state["step"] = 0

    A = state["A"]
    Q = state["Q"]
    # Multiple FP16 Tensor-Core matmuls per sub-step for real SM + Tensor Core activity
    for _ in range(4):
        Z = A @ Q
        # Orthonormalize in FP32 on thin (n, k) matrix, then cast back
        q_f32, _ = torch_mod.linalg.qr(Z.float(), mode="reduced")
        Q = q_f32.to(dtype=dtype)
        if STOP_EVENT.is_set():
            break
    # Periodically refresh sketch so workload continuously processes new data
    state["step"] += 1
    if state["step"] % 64 == 0:
        noise = torch_mod.randn((n, n), device=device, dtype=dtype)
        state["A"] = 0.85 * A + 0.15 * ((noise @ noise.T) / float(n))
    state["Q"] = Q
    spec_est = float((A @ Q[:, :1]).norm().item())
    return "spectral_norm", round(spec_est, 4)


def _run_math_pde_step(torch_mod, state: dict, n: int, device: str, dtype) -> tuple[str, float]:
    """2D damped wave/diffusion PDE stencil + 2D real FFT energy monitoring."""
    if state.get("n") != n or state.get("mode") != "math_pde":
        reservoir = state.get("reservoir", [])
        state.clear()
        state["reservoir"] = reservoir
        state["mode"] = "math_pde"
        state["n"] = n
        grid = torch_mod.linspace(-math.pi, math.pi, n, device=device, dtype=torch_mod.float32)
        gx, gy = torch_mod.meshgrid(grid, grid, indexing="ij")
        state["u"] = torch_mod.sin(gx * 2.0) * torch_mod.cos(gy * 2.0)
        state["v"] = torch_mod.zeros_like(state["u"])
        state["step"] = 0

    u = state["u"]
    v = state["v"]
    alpha = 0.14
    damp = 0.9992
    for _ in range(6):
        lap = (
            torch_mod.roll(u, 1, dims=0)
            + torch_mod.roll(u, -1, dims=0)
            + torch_mod.roll(u, 1, dims=1)
            + torch_mod.roll(u, -1, dims=1)
            - 4.0 * u
        )
        v = damp * v + alpha * lap
        u = u + 0.25 * v
        if STOP_EVENT.is_set():
            break

    spec = torch_mod.fft.rfft2(u)
    energy = float((spec.real.square() + spec.imag.square()).mean().sqrt().item())
    state["u"] = u
    state["v"] = v
    state["step"] += 1
    if state["step"] % 120 == 0 or not math.isfinite(energy) or energy < 1e-4:
        # Inject smooth harmonic excitation to sustain non-trivial wave dynamics
        state["u"] = u + 0.05 * torch_mod.randn_like(u)
    return "fft_energy", round(energy, 5)


def _run_monte_carlo_step(torch_mod, state: dict, n: int, device: str, dtype) -> tuple[str, float]:
    """Batched antithetic Monte Carlo path simulation & variance estimation."""
    if state.get("n") != n or state.get("mode") != "monte_carlo":
        reservoir = state.get("reservoir", [])
        state.clear()
        state["reservoir"] = reservoir
        state["mode"] = "monte_carlo"
        state["n"] = n
        state["acc"] = 0.0
        state["count"] = 0

    paths = max(256, n)
    steps = max(256, n // 2)
    z = torch_mod.randn((paths, steps), device=device, dtype=dtype)
    drift = -0.5 * (0.2 ** 2) * (1.0 / steps)
    vol = 0.2 * math.sqrt(1.0 / steps)
    # Antithetic variates (+z and -z) for variance reduction
    log_ret_pos = (drift + vol * z).sum(dim=1)
    log_ret_neg = (drift - vol * z).sum(dim=1)
    payoff = 0.5 * (torch_mod.clamp(torch_mod.exp(log_ret_pos.float()) - 1.0, min=0.0)
                    + torch_mod.clamp(torch_mod.exp(log_ret_neg.float()) - 1.0, min=0.0))
    batch_mean = float(payoff.mean().item())
    state["count"] += 1
    state["acc"] += (batch_mean - state["acc"]) / state["count"]
    return "mc_mean", round(state["acc"], 5)


def _run_cpu_sim_loop(args: argparse.Namespace) -> int:
    """CPU-only simulation loop used exclusively for local unit testing without a CUDA GPU."""
    step = 0
    last_emit = 0.0
    while not STOP_EVENT.is_set():
        t0 = time.monotonic()
        step += 1
        burst_s = max(0.02, args.burst_ms / 1000.0)
        # Tiny numpy/math work simulating compute burst while honoring stop fast
        acc = 0.0
        while not STOP_EVENT.is_set() and (time.monotonic() - t0) < min(burst_s, 0.04):
            acc += math.sin(step * 0.01) * math.cos(step * 0.02)
        now = time.monotonic()
        if now - last_emit >= 1.5:
            _emit(
                {
                    "event": "heartbeat",
                    "step": step,
                    "workload": args.workload if args.workload != "auto" else "ml_spectral",
                    "simulated_cpu": True,
                    "vram_self_mb": 0.0,
                    "vram_free_mb": 0.0,
                    "vram_total_mb": 0.0,
                    "vram_used_pct": 0.0,
                    "target_vram_pct": round(float(args.target_vram_pct), 3),
                    "metric_label": "sim_val",
                    "metric_val": round(acc, 5),
                }
            )
            last_emit = now
        sleep_s = burst_s * max(0.15, (1.0 - args.duty) / max(args.duty, 0.1))
        STOP_EVENT.wait(timeout=min(sleep_s, 0.25))

    _emit({"event": "evicted", "step": step, "simulated_cpu": True})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evictable Colab GPU Idle-Prevention Worker")
    parser.add_argument("--workload", default="auto", choices=["auto", "ml_spectral", "math_pde", "monte_carlo"])
    parser.add_argument("--duty", type=float, default=0.45, help="Target GPU active duty ratio (0.15..0.85)")
    parser.add_argument("--burst-ms", type=int, default=160, help="Compute burst window in milliseconds")
    parser.add_argument("--max-vram-mb", type=int, default=96, help="Max VRAM working set for idle compute")
    parser.add_argument("--target-vram-pct", type=float, default=0.40, help="Target total GPU VRAM occupancy ratio (0.0..0.75)")
    parser.add_argument("--min-free-mb", type=int, default=48, help="Minimum free VRAM required to run")
    parser.add_argument("--telemetry-interval", type=float, default=8.0, help="Telemetry emit interval (s)")
    parser.add_argument("--allow-cpu-sim", action="store_true", help="Run CPU simulation mode if CUDA unavailable")
    args = parser.parse_args()

    args.duty = max(0.15, min(0.85, float(args.duty)))
    args.burst_ms = max(40, min(400, int(args.burst_ms)))
    args.target_vram_pct = max(0.0, min(0.75, float(args.target_vram_pct)))

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)
    if not sys.stdin.isatty():
        t = threading.Thread(target=_watch_stdin_eof, daemon=True)
        t.start()

    try:
        import torch
    except Exception as exc:
        if args.allow_cpu_sim:
            return _run_cpu_sim_loop(args)
        _emit({"event": "unavailable", "reason": f"torch import failed: {exc}"})
        return 2

    if not torch.cuda.is_available():
        if args.allow_cpu_sim:
            return _run_cpu_sim_loop(args)
        _emit({"event": "unavailable", "reason": "cuda not available"})
        return 2

    device = "cuda:0"
    dtype = torch.float16
    elem_bytes = 2
    state: dict = {}
    step = 0
    burst_idx = 0
    n: Optional[int] = None
    last_emit = 0.0
    vram_scale_cap = args.max_vram_mb
    effective_target_vram_pct = args.target_vram_pct

    _emit(
        {
            "event": "armed",
            "workload": args.workload,
            "duty": args.duty,
            "target_vram_pct": round(effective_target_vram_pct, 3),
        }
    )

    try:
        while not STOP_EVENT.is_set():
            try:
                # Maintain target VRAM floor and re-probe free VRAM periodically
                if n is None or (burst_idx % 10 == 0):
                    free_bytes, total_bytes = _sync_vram_reservoir(
                        torch,
                        state,
                        device,
                        effective_target_vram_pct,
                        args.min_free_mb,
                    )
                    free_mb = free_bytes / (1024 * 1024)
                    if free_mb < args.min_free_mb:
                        state.clear()
                        gc.collect()
                        torch.cuda.empty_cache()
                        _emit(
                            {
                                "event": "waiting_vram",
                                "vram_free_mb": round(free_mb, 1),
                                "vram_total_mb": round(total_bytes / (1024 * 1024), 1),
                            }
                        )
                        STOP_EVENT.wait(timeout=1.0)
                        continue
                    target_n = _choose_matrix_dim(free_bytes, vram_scale_cap, elem_bytes)
                    if n is None or target_n < n:
                        n = target_n
                    elif target_n > n and free_mb > (vram_scale_cap * 3):
                        n = target_n

                assert n is not None
                active_mode = args.workload
                if active_mode == "auto":
                    cycle = (int(time.monotonic()) // 45) % 2
                    active_mode = "ml_spectral" if cycle == 0 else "math_pde"

                burst_start = time.monotonic()
                burst_limit = args.burst_ms / 1000.0
                metric_label = "step"
                metric_val = 0.0

                while not STOP_EVENT.is_set() and (time.monotonic() - burst_start) < burst_limit:
                    if active_mode == "ml_spectral":
                        metric_label, metric_val = _run_ml_spectral_step(torch, state, n, device, dtype)
                    elif active_mode == "math_pde":
                        metric_label, metric_val = _run_math_pde_step(torch, state, n, device, dtype)
                    else:
                        metric_label, metric_val = _run_monte_carlo_step(torch, state, n, device, dtype)
                    _touch_vram_reservoir(state)
                    torch.cuda.synchronize(device)
                    step += 1

                burst_elapsed = max(0.005, time.monotonic() - burst_start)
                burst_idx += 1

                now = time.monotonic()
                if now - last_emit >= args.telemetry_interval:
                    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                    self_mb = torch.cuda.memory_reserved(device) / (1024 * 1024)
                    used_pct = ((total_bytes - free_bytes) / total_bytes) if total_bytes > 0 else 0.0
                    _emit(
                        {
                            "event": "heartbeat",
                            "step": step,
                            "workload": active_mode,
                            "matrix_dim": n,
                            "duty": args.duty,
                            "target_vram_pct": round(effective_target_vram_pct, 3),
                            "vram_used_pct": round(used_pct, 3),
                            "vram_self_mb": round(self_mb, 1),
                            "vram_free_mb": round(free_bytes / (1024 * 1024), 1),
                            "vram_total_mb": round(total_bytes / (1024 * 1024), 1),
                            "metric_label": metric_label,
                            "metric_val": metric_val,
                        }
                    )
                    last_emit = now

                if not STOP_EVENT.is_set():
                    sleep_s = burst_elapsed * ((1.0 - args.duty) / args.duty)
                    STOP_EVENT.wait(timeout=max(0.02, min(sleep_s, 0.50)))

            except torch.OutOfMemoryError:
                state.clear()
                gc.collect()
                torch.cuda.empty_cache()
                vram_scale_cap = max(16, vram_scale_cap // 2)
                effective_target_vram_pct = max(0.0, round(effective_target_vram_pct * 0.5, 2))
                n = max(256, (n or 512) // 2)
                _emit(
                    {
                        "event": "oom_backoff",
                        "new_matrix_dim": n,
                        "new_cap_mb": vram_scale_cap,
                        "new_target_vram_pct": effective_target_vram_pct,
                    }
                )
                STOP_EVENT.wait(timeout=0.5)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    state.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                    vram_scale_cap = max(16, vram_scale_cap // 2)
                    effective_target_vram_pct = max(0.0, round(effective_target_vram_pct * 0.5, 2))
                    n = max(256, (n or 512) // 2)
                    _emit(
                        {
                            "event": "oom_backoff",
                            "new_matrix_dim": n,
                            "new_cap_mb": vram_scale_cap,
                            "new_target_vram_pct": effective_target_vram_pct,
                        }
                    )
                    STOP_EVENT.wait(timeout=0.5)
                else:
                    raise
    finally:
        state.clear()
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        _emit({"event": "evicted", "step": step})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
