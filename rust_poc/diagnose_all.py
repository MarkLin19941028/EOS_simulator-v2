"""Follow-up diagnostics for Phase 0 Rust PoC:
1. CFL stiffness breakdown (wave_max/dx vs 4*diff_max/dx^2)
2. Rayon thread-count sweep + AoS vs SoA branchless SIMD benchmark & verification
3. .venv site-packages disk size audit (PyInstaller impact)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

from eos_film_poc import RustFilmKernel
from eos_sim.core.models import FluidProperties
from eos_sim.core.units import ml_per_min_to_m3_per_s, rpm_to_rad_per_s, um_to_m
from eos_sim.physics.film_solver import (
    _DEFAULT_NOZZLE_RADIUS_M,
    _advance_film_cfl_kernel,
    _cell_wave_diff,
    _effective_leveling_gravity,
    _fill_gaussian_weights_serial,
    _nozzle_jet_accel_scale,
)
from eos_sim.physics.radial import build_wafer_grid

_CFL_MAX = 0.25
_LEVELING_COEFF = 1.0
_SIGMA_M = 0.005
_TAU_CHEM_S = 0.5


def _make_fluid_and_mob(grid, evap_um_s: float = 0.3):
    fluid = FluidProperties(
        name="DIW",
        density_kg_m3=998.0,
        viscosity_mpa_s=1.0,
        surface_tension_mn_m=72.3,
        evaporation_rate_um_s=evap_um_s,
    ).to_si()
    mob = np.zeros_like(grid.x_m, dtype=np.float64)
    mob[grid.wafer_mask] = (fluid.density_kg_m3 / 3.0) / fluid.viscosity_pa_s
    return fluid, mob


def run_cfl_breakdown() -> None:
    print("=== EXPERIMENT 1: CFL STIFFNESS BREAKDOWN (wave_max/dx vs 4*diff_max/dx^2) ===")
    scenarios = [
        ("HighLoad (2000 mL/min, 100 RPM, h0=250um, center)", 250.0, 100.0, 2000.0, (0.0, 0.0), 0.005, 10, [80, 160, 200]),
        ("StandardRinse (1500 mL/min, 300 RPM, h0=100um, r=30mm)", 100.0, 300.0, 1500.0, (0.03, 0.0), 0.005, 10, [160, 200]),
        ("SpinDry (0 mL/min, 300 RPM, h0=50um)", 50.0, 300.0, 0.0, (0.0, 0.0), 0.05, 10, [80, 160, 200]),
        ("ThickIdle (0 mL/min, 50 RPM, h0=200um)", 200.0, 50.0, 0.0, (0.0, 0.0), 0.05, 10, [160, 200]),
    ]
    print(f"{'Scenario':52s} | {'N':>3s} | {'dx(mm)':>6s} | {'wave/dx':>10s} | {'4*diff/dx^2':>11s} | {'diff %':>7s} | {'dt_cfl(us)':>10s}")
    print("-" * 116)
    for label, h0, rpm, flow, nxy, dt_s, n_steps, ns in scenarios:
        for n in ns:
            grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
            fluid, mob = _make_fluid_and_mob(grid)
            g_eff = _effective_leveling_gravity(fluid)
            omega = rpm_to_rad_per_s(rpm, "ccw")
            omega2 = omega * omega
            lg = _LEVELING_COEFF * g_eff
            q_main = ml_per_min_to_m3_per_s(flow)
            jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
            has_jet = q_main > 0.0 and jet_main > 0.0
            eff_evap = um_to_m(0.3)

            h = np.zeros_like(grid.x_m, dtype=np.float64)
            h[grid.wafer_mask] = um_to_m(h0)
            c = np.ones_like(grid.x_m, dtype=np.float64)
            c[~grid.wafer_mask] = 0.0
            rk = RustFilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m)
            for _ in range(n_steps):
                rk.advance_cfl_parallel(
                    h, c, mob, dt_s, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                    eff_evap, _TAU_CHEM_S, q_main, nxy[0], nxy[1], _SIGMA_M, jet_main,
                    track_chemistry=False,
                )

            w_buf = np.zeros_like(h)
            if has_jet:
                _fill_gaussian_weights_serial(w_buf, grid.x_m, grid.y_m, grid.wafer_mask, nxy[0], nxy[1], _SIGMA_M)

            dx = grid.dx_m
            half_dx = 0.5 * dx
            wave_max = 0.0
            diff_max = 0.0
            for i in range(n):
                for j in range(n):
                    if not grid.wafer_mask[i, j]:
                        continue
                    hij = h[i, j]
                    if hij <= 1e-12:
                        continue
                    w, d = _cell_wave_diff(
                        hij, mob[i, j], omega2, lg, grid.x_m[i, j], grid.y_m[i, j], half_dx,
                        has_jet, jet_main if has_jet else 0.0, nxy[0], nxy[1], w_buf[i, j] if has_jet else 0.0,
                        False, 0.0, 0.0, 0.0, 0.0,
                    )
                    if w > wave_max:
                        wave_max = w
                    if d > diff_max:
                        diff_max = d
            wave_rate = wave_max / dx
            diff_rate = 4.0 * diff_max / (dx * dx)
            tot = wave_rate + diff_rate
            diff_pct = 100.0 * diff_rate / tot if tot > 0 else 0.0
            dt_us = (_CFL_MAX / tot) * 1e6 if tot > 0 else 0.0
            print(
                f"{label:52s} | {n:3d} | {dx*1e3:6.2f} | {wave_rate:10.1f} | {diff_rate:11.1f} | {diff_pct:6.1f}% | {dt_us:10.2f}"
            )
    print()


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if path.is_file():
        return path.stat().st_size
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    return total


def run_size_audit() -> None:
    print("=== EXPERIMENT 3: .venv SITE-PACKAGES DISK SIZE AUDIT ===")
    sp = Path(".venv/lib/python3.11/site-packages")
    sizes: list[tuple[int, str]] = []
    total = 0
    for entry in sp.iterdir():
        if entry.name.endswith(".dist-info") or entry.name == "__pycache__":
            continue
        sz = _dir_size_bytes(entry)
        sizes.append((sz, entry.name))
        total += sz
    sizes.sort(reverse=True)

    print(f"Total site-packages size: {total / (1024*1024):.1f} MB")
    print(f"{'Package / Entry':32s} | {'Size (MB)':>10s} | {'Share %':>8s}")
    print("-" * 58)
    for sz, name in sizes[:18]:
        mb = sz / (1024 * 1024)
        print(f"{name:32s} | {mb:10.2f} | {100*sz/total:7.1f}%")

    numba_llvmlite = sum(sz for sz, name in sizes if name in ("numba", "llvmlite"))
    print("-" * 58)
    print(f"numba + llvmlite combined:       {numba_llvmlite / (1024*1024):10.2f} MB ({100*numba_llvmlite/total:.1f}% of site-packages)\n")


def _bench_one_mode(mode: str, track_chem: bool, n: int, repeats: int = 3) -> float:
    grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
    fluid, mob = _make_fluid_and_mob(grid)
    g_eff = _effective_leveling_gravity(fluid)
    omega = rpm_to_rad_per_s(100.0, "ccw")
    q_main = ml_per_min_to_m3_per_s(2000.0)
    jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
    eff_evap = um_to_m(0.3)
    rk = RustFilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m)

    def _run():
        h = np.zeros_like(grid.x_m, dtype=np.float64)
        h[grid.wafer_mask] = um_to_m(250.0)
        c = np.ones_like(grid.x_m, dtype=np.float64)
        c[~grid.wafer_mask] = 0.0
        for _ in range(20):
            if mode == "aos":
                rk.advance_cfl_parallel(
                    h, c, mob, 0.005, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                    eff_evap, _TAU_CHEM_S, q_main, 0.0, 0.0, _SIGMA_M, jet_main,
                    track_chemistry=track_chem,
                )
            else:
                rk.advance_cfl_parallel_soa(
                    h, c, mob, 0.005, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                    eff_evap, _TAU_CHEM_S, q_main, 0.0, 0.0, _SIGMA_M, jet_main,
                    track_chemistry=track_chem,
                )

    _run()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _run()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def run_verify_soa() -> None:
    print("=== VERIFY SoA BRANCHLESS KERNEL vs NUMBA ===")
    for n in (80, 160):
        for track_chem in (True, False):
            grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
            fluid, mob = _make_fluid_and_mob(grid)
            g_eff = _effective_leveling_gravity(fluid)
            omega = rpm_to_rad_per_s(100.0, "ccw")
            q_main = ml_per_min_to_m3_per_s(2000.0)
            jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
            eff_evap = um_to_m(0.3)

            h_ref = np.zeros_like(grid.x_m)
            h_ref[grid.wafer_mask] = um_to_m(250.0)
            c_ref = np.ones_like(grid.x_m)
            c_ref[~grid.wafer_mask] = 0.0
            h_buf = np.zeros_like(h_ref)
            c_buf = np.zeros_like(c_ref)
            w_buf = np.zeros_like(h_ref)
            sw_buf = np.zeros_like(h_ref)
            steps = 6
            s_ref = 0
            for _ in range(steps):
                _, _, _, s = _advance_film_cfl_kernel(
                    h_ref, c_ref, h_buf, c_buf, w_buf, sw_buf, mob,
                    grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m,
                    0.005, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                    eff_evap, _TAU_CHEM_S, q_main, 0.0, 0.0, _SIGMA_M, jet_main,
                )
                s_ref += s

            h_soa = np.zeros_like(grid.x_m)
            h_soa[grid.wafer_mask] = um_to_m(250.0)
            c_soa = np.ones_like(grid.x_m)
            c_soa[~grid.wafer_mask] = 0.0
            rk = RustFilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m)
            s_soa = 0
            for _ in range(steps):
                _, _, _, s = rk.advance_cfl_parallel_soa(
                    h_soa, c_soa, mob, 0.005, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                    eff_evap, _TAU_CHEM_S, q_main, 0.0, 0.0, _SIGMA_M, jet_main,
                    track_chemistry=track_chem,
                )
                s_soa += s

            m = grid.wafer_mask
            h_rmse = float(np.sqrt(np.mean((h_soa[m] - h_ref[m]) ** 2)) / np.sqrt(np.mean(h_ref[m] ** 2)))
            c_rmse = float(np.sqrt(np.mean((c_soa[m] - c_ref[m]) ** 2)) / np.sqrt(np.mean(c_ref[m] ** 2))) if track_chem else 0.0
            assert not np.any(np.isnan(h_soa)) and not np.any(np.isnan(c_soa)), "NaN detected!"
            assert h_rmse < 1e-5 and c_rmse < 1e-5, f"Mismatch: h={h_rmse}, c={c_rmse}"
            mode = "H+C" if track_chem else "H-only"
            print(f"[PASS] N={n:3d} {mode:6s} | subs={s_soa}/{s_ref} | h_rmse={h_rmse:.2e} | c_rmse={c_rmse:.2e}")
    print()


def run_thread_sweep() -> None:
    print("=== EXPERIMENT 2: RAYON THREAD COUNT SWEEP (AoS vs SoA, Scenario A) ===")
    print(f"{'Threads':>7s} | {'N':>3s} | {'Mode':>6s} | {'AoS (ms)':>10s} | {'SoA (ms)':>10s} | {'SoA vs AoS':>10s}")
    print("-" * 62)
    for t in (2, 4, 6, 8):
        env = dict(os.environ)
        env["RAYON_NUM_THREADS"] = str(t)
        cmd = [sys.executable, __file__, "--worker"]
        out = subprocess.check_output(cmd, env=env, text=True).strip()
        for line in out.splitlines():
            print(f"{t:7d} | {line}")
    print()


def run_worker() -> None:
    for n in (80, 128, 160, 200):
        for track_chem in (True, False):
            mode = "H+C" if track_chem else "H-only"
            t_aos = _bench_one_mode("aos", track_chem, n, repeats=3)
            t_soa = _bench_one_mode("soa", track_chem, n, repeats=3)
            print(f"{n:3d} | {mode:6s} | {t_aos:10.2f} | {t_soa:10.2f} | {t_aos/t_soa:9.2f}x")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        run_worker()
        return
    run_cfl_breakdown()
    run_verify_soa()
    run_thread_sweep()
    run_size_audit()


if __name__ == "__main__":
    main()
