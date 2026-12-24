"""Verification and benchmark suite for the Phase 0 Rust (PyO3) PoC."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics
import sys
import time

import numpy as np

from eos_film_poc import RustFilmKernel
from eos_sim.core.models import FluidProperties
from eos_sim.core.units import ml_per_min_to_m3_per_s, rpm_to_rad_per_s, um_to_m
from eos_sim.physics.film_solver import (
    _DEFAULT_NOZZLE_RADIUS_M,
    _advance_film_cfl_kernel,
    _advance_film_cfl_kernel_serial,
    _advance_film_h_only_cfl_kernel,
    _advance_film_h_only_cfl_kernel_serial,
    _effective_leveling_gravity,
    _nozzle_jet_accel_scale,
)
from eos_sim.physics.radial import build_wafer_grid

_CFL_MAX = 0.25
_LEVELING_COEFF = 1.0
_SIGMA_M = 0.005  # nozzle_impact_radius_mm = 5.0
_TAU_CHEM_S = 0.5


def _make_mobility(grid, fluid_si) -> np.ndarray:
    mob_val = (fluid_si.density_kg_m3 / 3.0) / fluid_si.viscosity_pa_s
    mob = np.zeros_like(grid.x_m, dtype=np.float64)
    mob[grid.wafer_mask] = mob_val
    return mob


def _run_kernel(
    backend: str,
    track_chem: bool,
    grid,
    rust_kernel: RustFilmKernel | None,
    h: np.ndarray,
    c: np.ndarray,
    h_buf: np.ndarray,
    c_buf: np.ndarray,
    w_buf: np.ndarray,
    sw_buf: np.ndarray,
    mob: np.ndarray,
    dt_total: float,
    omega: float,
    g_eff: float,
    eff_evap_m_s: float,
    tau_chem_s: float,
    active_flow: float,
    nozzle_x: float,
    nozzle_y: float,
    sigma_m: float,
    jet_scale: float,
    inlet_activity: float = 1.0,
    active_side_flow: float = 0.0,
    side_nozzle_x: float = 0.0,
    side_nozzle_y: float = 0.0,
    side_jet_scale: float = 0.0,
) -> tuple[float, float, float, int]:
    if backend == "numba_serial":
        if track_chem:
            return _advance_film_cfl_kernel_serial(
                h, c, h_buf, c_buf, w_buf, sw_buf, mob,
                grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m,
                dt_total, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                eff_evap_m_s, tau_chem_s, active_flow, nozzle_x, nozzle_y,
                sigma_m, jet_scale, inlet_activity, active_side_flow,
                side_nozzle_x, side_nozzle_y, side_jet_scale,
            )
        return _advance_film_h_only_cfl_kernel_serial(
            h, h_buf, w_buf, sw_buf, mob,
            grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m,
            dt_total, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
            eff_evap_m_s, active_flow, nozzle_x, nozzle_y,
            sigma_m, jet_scale, active_side_flow,
            side_nozzle_x, side_nozzle_y, side_jet_scale,
        )
    if backend == "numba_parallel":
        if track_chem:
            return _advance_film_cfl_kernel(
                h, c, h_buf, c_buf, w_buf, sw_buf, mob,
                grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m,
                dt_total, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                eff_evap_m_s, tau_chem_s, active_flow, nozzle_x, nozzle_y,
                sigma_m, jet_scale, inlet_activity, active_side_flow,
                side_nozzle_x, side_nozzle_y, side_jet_scale,
            )
        return _advance_film_h_only_cfl_kernel(
            h, h_buf, w_buf, sw_buf, mob,
            grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m,
            dt_total, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
            eff_evap_m_s, active_flow, nozzle_x, nozzle_y,
            sigma_m, jet_scale, active_side_flow,
            side_nozzle_x, side_nozzle_y, side_jet_scale,
        )
    if backend == "rust_serial":
        assert rust_kernel is not None
        return rust_kernel.advance_cfl_serial(
            h, c, mob, dt_total, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
            eff_evap_m_s, tau_chem_s, active_flow, nozzle_x, nozzle_y,
            sigma_m, jet_scale, inlet_activity, active_side_flow,
            side_nozzle_x, side_nozzle_y, side_jet_scale, track_chemistry=track_chem,
        )
    if backend == "rust_parallel":
        assert rust_kernel is not None
        return rust_kernel.advance_cfl_parallel(
            h, c, mob, dt_total, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
            eff_evap_m_s, tau_chem_s, active_flow, nozzle_x, nozzle_y,
            sigma_m, jet_scale, inlet_activity, active_side_flow,
            side_nozzle_x, side_nozzle_y, side_jet_scale, track_chemistry=track_chem,
        )
    raise ValueError(f"Unknown backend: {backend}")


def _simulate_case(
    backend: str,
    track_chem: bool,
    resolution: int,
    h0_um: float,
    rpm: float,
    flow_ml_min: float,
    nozzle_xy: tuple[float, float],
    dt_step: float,
    n_steps: int,
    evap_um_s: float = 0.3,
    side_flow_ml_min: float = 0.0,
    side_xy: tuple[float, float] = (0.0, 0.0),
    c0: float = 1.0,
    inlet_activity: float = 1.0,
    tau_chem_s: float = _TAU_CHEM_S,
):
    grid = build_wafer_grid(resolution=resolution, wafer_radius_m=0.15)
    fluid = FluidProperties(
        name="DIW",
        density_kg_m3=998.0,
        viscosity_mpa_s=1.0,
        surface_tension_mn_m=72.3,
        evaporation_rate_um_s=evap_um_s,
    ).to_si()
    mob = _make_mobility(grid, fluid)
    g_eff = _effective_leveling_gravity(fluid)
    omega = rpm_to_rad_per_s(rpm, "ccw")
    q_main = ml_per_min_to_m3_per_s(flow_ml_min)
    q_side = ml_per_min_to_m3_per_s(side_flow_ml_min)
    jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
    jet_side = _nozzle_jet_accel_scale(q_side, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
    eff_evap = um_to_m(evap_um_s)

    h = np.zeros_like(grid.x_m, dtype=np.float64)
    h[grid.wafer_mask] = um_to_m(h0_um)
    c = np.zeros_like(grid.x_m, dtype=np.float64)
    c[grid.wafer_mask] = c0
    h_buf = np.zeros_like(h)
    c_buf = np.zeros_like(c)
    w_buf = np.zeros_like(h)
    sw_buf = np.zeros_like(h)

    rk = RustFilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m) if backend.startswith("rust") else None
    cell_area = grid.dx_m * grid.dx_m
    init_vol = float(np.sum(h[grid.wafer_mask])) * cell_area
    inj_tot = 0.0
    spun_tot = 0.0
    evap_tot = 0.0
    steps_tot = 0

    for _ in range(n_steps):
        inj, spun, evap, subs = _run_kernel(
            backend, track_chem, grid, rk, h, c, h_buf, c_buf, w_buf, sw_buf, mob,
            dt_step, omega, g_eff, eff_evap, tau_chem_s,
            q_main, nozzle_xy[0], nozzle_xy[1], _SIGMA_M, jet_main,
            inlet_activity, q_side, side_xy[0], side_xy[1], jet_side,
        )
        inj_tot += inj
        spun_tot += spun
        evap_tot += evap
        steps_tot += subs

    rem_vol = float(np.sum(h[grid.wafer_mask])) * cell_area
    total_in = init_vol + inj_tot
    mass_rel_err = abs((total_in - spun_tot - evap_tot) - rem_vol) / max(total_in, 1e-30)
    return {
        "grid": grid,
        "h": h,
        "c": c,
        "inj": inj_tot,
        "spun": spun_tot,
        "evap": evap_tot,
        "rem": rem_vol,
        "mass_rel_err": mass_rel_err,
        "substeps": steps_tot,
    }


def _rel_rmse(ref: np.ndarray, test: np.ndarray, mask: np.ndarray) -> float:
    r = ref[mask]
    t = test[mask]
    denom = float(np.sqrt(np.mean(r * r)))
    if denom < 1e-30:
        return float(np.sqrt(np.mean((t - r) ** 2)))
    return float(np.sqrt(np.mean((t - r) ** 2))) / denom


def run_verify() -> None:
    cases = [
        ("MassConservation_N80_H+C", True, 80, 20.0, 300.0, 1500.0, (0.02, 0.01), 0.05, 10, 5.0, 0.0, (0.0, 0.0)),
        ("HighLoad_N80_H+C", True, 80, 250.0, 100.0, 2000.0, (0.0, 0.0), 0.005, 10, 0.3, 0.0, (0.0, 0.0)),
        ("HighLoad_N80_Honly", False, 80, 250.0, 100.0, 2000.0, (0.0, 0.0), 0.005, 10, 0.3, 0.0, (0.0, 0.0)),
        ("HighLoad_N160_H+C", True, 160, 250.0, 100.0, 2000.0, (0.0, 0.0), 0.005, 6, 0.3, 0.0, (0.0, 0.0)),
        ("HighLoad_N160_Honly", False, 160, 250.0, 100.0, 2000.0, (0.0, 0.0), 0.005, 6, 0.3, 0.0, (0.0, 0.0)),
        ("DualNozzle_N96_H+C", True, 96, 50.0, 300.0, 1500.0, (0.03, -0.02), 0.01, 10, 2.0, 500.0, (-0.04, 0.03)),
        ("SpinDry_N128_H+C", True, 128, 50.0, 300.0, 0.0, (0.0, 0.0), 0.05, 10, 0.3, 0.0, (0.0, 0.0)),
        ("DryStart_N80_H+C", True, 80, 0.0, 150.0, 1500.0, (0.0, 0.0), 0.01, 10, 0.3, 0.0, (0.0, 0.0)),
    ]

    print("=== VERIFICATION SUITE (Rust Serial & Parallel vs Numba) ===")
    all_ok = True
    for name, track_chem, n, h0, rpm, flow, nxy, dt_s, n_steps, evap, sflow, sxy in cases:
        ref_b = "numba_parallel" if n >= 96 else "numba_serial"
        ref = _simulate_case(ref_b, track_chem, n, h0, rpm, flow, nxy, dt_s, n_steps, evap, sflow, sxy)
        grid = ref["grid"]
        edge_mask = grid.wafer_mask & (grid.r_m > 0.140)
        for rb in ("rust_serial", "rust_parallel"):
            res = _simulate_case(rb, track_chem, n, h0, rpm, flow, nxy, dt_s, n_steps, evap, sflow, sxy)
            h_err = _rel_rmse(ref["h"], res["h"], grid.wafer_mask)
            h_edge_err = _rel_rmse(ref["h"], res["h"], edge_mask)
            c_err = _rel_rmse(ref["c"], res["c"], grid.wafer_mask) if track_chem else 0.0
            spun_err = abs(res["spun"] - ref["spun"]) / max(ref["spun"], 1e-30) if ref["spun"] > 1e-18 else abs(res["spun"] - ref["spun"])
            ok = (
                res["mass_rel_err"] < 1e-6
                and h_err < 1e-5
                and h_edge_err < 1e-5
                and c_err < 1e-5
                and spun_err < 1e-4
            )
            all_ok &= ok
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {name:24s} | {rb:13s} | "
                f"subs={res['substeps']:4d}/{ref['substeps']:4d} | "
                f"mass_err={res['mass_rel_err']:.2e} | "
                f"h_rmse={h_err:.2e} | edge_rmse={h_edge_err:.2e} | "
                f"c_rmse={c_err:.2e} | spun_diff={spun_err:.2e}"
            )
    if not all_ok:
        sys.exit(1)
    print("ALL VERIFICATION CHECKS PASSED!\n")


def _bench_single(
    backend: str,
    track_chem: bool,
    n: int,
    h0_um: float,
    rpm: float,
    flow_ml_min: float,
    dt_step: float,
    n_steps: int,
    repeats: int = 3,
) -> tuple[float, int]:
    grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
    fluid = FluidProperties(
        name="DIW",
        density_kg_m3=998.0,
        viscosity_mpa_s=1.0,
        surface_tension_mn_m=72.3,
        evaporation_rate_um_s=0.3,
    ).to_si()
    mob = _make_mobility(grid, fluid)
    g_eff = _effective_leveling_gravity(fluid)
    omega = rpm_to_rad_per_s(rpm, "ccw")
    q_main = ml_per_min_to_m3_per_s(flow_ml_min)
    jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
    eff_evap = um_to_m(0.3)

    rk = RustFilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m) if backend.startswith("rust") else None

    def _run_once() -> int:
        h = np.zeros_like(grid.x_m, dtype=np.float64)
        h[grid.wafer_mask] = um_to_m(h0_um)
        c = np.ones_like(grid.x_m, dtype=np.float64)
        c[~grid.wafer_mask] = 0.0
        h_buf = np.zeros_like(h)
        c_buf = np.zeros_like(c)
        w_buf = np.zeros_like(h)
        sw_buf = np.zeros_like(h)
        subs = 0
        for _ in range(n_steps):
            _, _, _, s = _run_kernel(
                backend, track_chem, grid, rk, h, c, h_buf, c_buf, w_buf, sw_buf, mob,
                dt_step, omega, g_eff, eff_evap, _TAU_CHEM_S,
                q_main, 0.0, 0.0, _SIGMA_M, jet_main,
            )
            subs += s
        return subs

    # Warmup
    _run_once()
    times = []
    subs_out = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        subs_out = _run_once()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), subs_out


def run_bench() -> None:
    resolutions = [80, 128, 160, 200]
    backends = ["numba_serial", "numba_parallel", "rust_serial", "rust_parallel"]

    # Show topology stats & .so size
    import eos_film_poc
    so_path = Path(eos_film_poc.__file__)
    print(f"=== EXTENSION INFO ===")
    print(f"Path: {so_path}")
    print(f"Size: {so_path.stat().st_size / (1024 * 1024):.2f} MB")
    for n in resolutions:
        g = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
        rk = RustFilmKernel(g.x_m, g.y_m, g.wafer_mask, g.dx_m)
        wafer = int(np.sum(g.wafer_mask))
        print(f"  N={n:3d}: wafer={wafer:5d}, core={rk.core_cell_count:5d} ({100*rk.core_cell_count/wafer:.1f}%), rim={rk.rim_cell_count:4d}")
    print()

    scenarios = [
        ("Scenario A (HighLoad: 2000 mL/min, 100 RPM, h0=250um, 0.1s)", 250.0, 100.0, 2000.0, 0.005, 20),
        ("Scenario B (Standard: 0 mL/min, 300 RPM, h0=50um, 0.5s)", 50.0, 300.0, 0.0, 0.05, 10),
    ]

    for label, h0, rpm, flow, dt_s, n_steps in scenarios:
        for track_chem in (True, False):
            mode = "H+C" if track_chem else "H-only"
            print(f"=== {label} [{mode}] ===")
            print(
                f"{'N':>4s} | {'Subs':>5s} | {'NB-Ser(ms)':>10s} | {'NB-Par(ms)':>10s} | "
                f"{'RS-Ser(ms)':>10s} | {'RS-Par(ms)':>10s} | {'Best RS vs Best NB':>18s}"
            )
            print("-" * 86)
            for n in resolutions:
                res_ms = {}
                subs = 0
                for b in backends:
                    ms, subs = _bench_single(b, track_chem, n, h0, rpm, flow, dt_s, n_steps, repeats=3)
                    res_ms[b] = ms
                best_nb = min(res_ms["numba_serial"], res_ms["numba_parallel"])
                best_rs = min(res_ms["rust_serial"], res_ms["rust_parallel"])
                speedup = best_nb / best_rs
                print(
                    f"{n:4d} | {subs:5d} | {res_ms['numba_serial']:10.2f} | {res_ms['numba_parallel']:10.2f} | "
                    f"{res_ms['rust_serial']:10.2f} | {res_ms['rust_parallel']:10.2f} | {speedup:17.2f}x"
                )
            print()

    # Batch 8-thread throughput test at N=160 (Scenario A, H+C)
    print("=== BATCH 8-TASK THROUGHPUT (N=160, Scenario A, H+C) ===")
    n_batch = 160
    n_tasks = 8
    grid = build_wafer_grid(resolution=n_batch, wafer_radius_m=0.15)
    fluid = FluidProperties(
        name="DIW",
        density_kg_m3=998.0,
        viscosity_mpa_s=1.0,
        surface_tension_mn_m=72.3,
        evaporation_rate_um_s=0.3,
    ).to_si()
    mob = _make_mobility(grid, fluid)
    g_eff = _effective_leveling_gravity(fluid)
    omega = rpm_to_rad_per_s(100.0, "ccw")
    q_main = ml_per_min_to_m3_per_s(2000.0)
    jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, _SIGMA_M)
    eff_evap = um_to_m(0.3)

    # Warmup
    _bench_single("numba_parallel", True, n_batch, 250.0, 100.0, 2000.0, 0.005, 2, repeats=1)
    _bench_single("rust_serial", True, n_batch, 250.0, 100.0, 2000.0, 0.005, 2, repeats=1)

    # 8 sequential Numba Parallel runs
    t0 = time.perf_counter()
    for _ in range(n_tasks):
        h = np.zeros_like(grid.x_m, dtype=np.float64)
        h[grid.wafer_mask] = um_to_m(250.0)
        c = np.ones_like(grid.x_m, dtype=np.float64)
        c[~grid.wafer_mask] = 0.0
        h_buf = np.zeros_like(h)
        c_buf = np.zeros_like(c)
        w_buf = np.zeros_like(h)
        sw_buf = np.zeros_like(h)
        for _ in range(20):
            _run_kernel(
                "numba_parallel", True, grid, None, h, c, h_buf, c_buf, w_buf, sw_buf, mob,
                0.005, omega, g_eff, eff_evap, _TAU_CHEM_S, q_main, 0.0, 0.0, _SIGMA_M, jet_main,
            )
    t_nb_seq = time.perf_counter() - t0

    # 8 concurrent Rust Serial runs via ThreadPoolExecutor (GIL released!)
    def _rust_worker(_: int) -> None:
        rk = RustFilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m)
        h = np.zeros_like(grid.x_m, dtype=np.float64)
        h[grid.wafer_mask] = um_to_m(250.0)
        c = np.ones_like(grid.x_m, dtype=np.float64)
        c[~grid.wafer_mask] = 0.0
        dummy = np.empty((1, 1), dtype=np.float64)
        for _ in range(20):
            rk.advance_cfl_serial(
                h, c, mob, 0.005, _CFL_MAX, omega, g_eff, _LEVELING_COEFF,
                eff_evap, _TAU_CHEM_S, q_main, 0.0, 0.0, _SIGMA_M, jet_main,
                1.0, 0.0, 0.0, 0.0, 0.0, track_chemistry=True,
            )

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_rust_worker, range(n_tasks)))
    t_rs_batch = time.perf_counter() - t0

    print(f"8x Numba Parallel (sequential): {t_nb_seq:.3f} s ({t_nb_seq/n_tasks:.3f} s/task)")
    print(f"8x Rust Serial (8 threads):     {t_rs_batch:.3f} s ({t_rs_batch/n_tasks:.3f} s/task)")
    print(f"Batch Throughput Speedup:       {t_nb_seq / t_rs_batch:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    if not args.verify and not args.bench:
        args.verify = True
        args.bench = True
    if args.verify:
        run_verify()
    if args.bench:
        run_bench()


if __name__ == "__main__":
    main()
