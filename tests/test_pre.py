"""Tests for native Rust PRE kernels and PREModule integration."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from eos_sim._native_loader import get_native_module
from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import ArmState, KinematicsState
from eos_sim.core.models import FluidProperties
from eos_sim.physics.film_solver import FilmSolverState
from eos_sim.physics.pre import PREModule
from eos_sim.physics.radial import build_wafer_grid

_DRY_EPS_M = 1.0e-12
_PARTICLE_SLIP_FACTOR = 0.6


def _ref_coord_to_grid_idx(
    coord_m: float, wafer_radius_m: float, inv_dx: float, n_grid: int
) -> int:
    idx = math.floor((coord_m + wafer_radius_m) * inv_dx)
    if idx < 0:
        return 0
    if idx >= n_grid:
        return n_grid - 1
    return idx


def _ref_accumulate_cleaning_dose(
    dose: np.ndarray,
    instant_rate: np.ndarray,
    h_m: np.ndarray,
    tau_w_pa: np.ndarray,
    c: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    wafer_mask: np.ndarray,
    dt_s: float,
    pre_alpha: float,
    pre_beta: float,
    pre_undercut_coeff: float,
    p_jet_pa: float,
    sigma_m: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
    p_jet_side_pa: float,
    has_side_nozzle: bool,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
) -> None:
    n = dose.shape[0]
    use_main_imp = has_nozzle and (pre_beta > 0.0) and (p_jet_pa > 0.0) and (sigma_m > 0.0)
    use_side_imp = (
        has_side_nozzle and (pre_beta > 0.0) and (p_jet_side_pa > 0.0) and (sigma_m > 0.0)
    )
    use_imp = use_main_imp or use_side_imp
    inv_two_sig2 = (1.0 / (2.0 * sigma_m * sigma_m)) if use_imp else 0.0
    cutoff_r2 = (4.5 * sigma_m) ** 2 if use_imp else 0.0
    use_undercut = pre_undercut_coeff > 0.0

    for i in range(n):
        for j in range(n):
            if (not wafer_mask[i, j]) or (h_m[i, j] <= _DRY_EPS_M):
                instant_rate[i, j] = 0.0
                continue
            r_shear = pre_alpha * tau_w_pa[i, j]
            r_imp = 0.0
            if use_imp:
                if use_main_imp:
                    dx_n = x_m[i, j] - nozzle_x_m
                    dy_n = y_m[i, j] - nozzle_y_m
                    r2 = dx_n * dx_n + dy_n * dy_n
                    if r2 <= cutoff_r2:
                        r_imp += pre_beta * p_jet_pa * math.exp(-r2 * inv_two_sig2)
                if use_side_imp:
                    dx_s = x_m[i, j] - side_nozzle_x_m
                    dy_s = y_m[i, j] - side_nozzle_y_m
                    r2_s = dx_s * dx_s + dy_s * dy_s
                    if r2_s <= cutoff_r2:
                        r_imp += pre_beta * p_jet_side_pa * math.exp(-r2_s * inv_two_sig2)
            r_undercut = 0.0
            if use_undercut and c[i, j] > 0.0:
                r_undercut = pre_undercut_coeff * c[i, j]
            r_total = max(0.0, r_shear + r_imp + r_undercut)
            instant_rate[i, j] = r_total
            dose[i, j] += r_total * dt_s


def _ref_update_defects(
    px_m: np.ndarray,
    py_m: np.ndarray,
    adhesion_resistance: np.ndarray,
    state: np.ndarray,
    u_rand: np.ndarray,
    instant_rate: np.ndarray,
    h_m: np.ndarray,
    ux_m_s: np.ndarray,
    uy_m_s: np.ndarray,
    wafer_radius_m: float,
    dx_m: float,
    h_crit_m: float,
    dt_s: float,
    redep_coeff: float,
    redep_factor: float,
) -> int:
    n_particles = state.shape[0]
    n_grid = instant_rate.shape[0]
    inv_dx = 1.0 / dx_m
    r2_wafer = wafer_radius_m * wafer_radius_m
    removed_count = 0

    for p in range(n_particles):
        st = int(state[p])
        if st >= 2:
            removed_count += 1
            continue
        x = float(px_m[p])
        y = float(py_m[p])
        col_j = _ref_coord_to_grid_idx(x, wafer_radius_m, inv_dx, n_grid)
        row_i = _ref_coord_to_grid_idx(y, wafer_radius_m, inv_dx, n_grid)
        local_rate = float(instant_rate[row_i, col_j])

        if st == 0:
            if local_rate > 0.0:
                k_desorp = local_rate / float(adhesion_resistance[p])
                p_desorp = 1.0 - math.exp(-k_desorp * dt_s)
                if u_rand[p] < p_desorp:
                    state[p] = 1
        elif st == 1:
            x_new = x + _PARTICLE_SLIP_FACTOR * float(ux_m_s[row_i, col_j]) * dt_s
            y_new = y + _PARTICLE_SLIP_FACTOR * float(uy_m_s[row_i, col_j]) * dt_s
            if (x_new * x_new + y_new * y_new) > r2_wafer:
                px_m[p] = x_new
                py_m[p] = y_new
                state[p] = 2
                removed_count += 1
                continue
            px_m[p] = x_new
            py_m[p] = y_new
            col_new = _ref_coord_to_grid_idx(x_new, wafer_radius_m, inv_dx, n_grid)
            row_new = _ref_coord_to_grid_idx(y_new, wafer_radius_m, inv_dx, n_grid)
            if h_m[row_new, col_new] < h_crit_m:
                state[p] = 0
            elif redep_coeff > 0.0:
                rate_new = float(instant_rate[row_new, col_new])
                k_redep = redep_coeff * redep_factor * math.exp(-rate_new)
                p_redep = 1.0 - math.exp(-k_redep * dt_s)
                if u_rand[p] < p_redep:
                    state[p] = 0
    return removed_count


def _rel_rmse(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.sqrt(np.mean(b * b)))
    if denom == 0.0:
        return float(np.sqrt(np.mean((a - b) ** 2)))
    return float(np.sqrt(np.mean((a - b) ** 2)) / denom)


def test_pre_module_has_no_numba_imports_or_njit() -> None:
    pre_path = Path(__file__).resolve().parents[1] / "eos_sim" / "physics" / "pre.py"
    source = pre_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("numba"), f"Found numba import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                assert not node.module.startswith("numba"), f"Found numba import: {node.module}"
        elif isinstance(node, ast.Name):
            assert node.id != "njit", "Found njit reference in pre.py"


def test_accumulate_cleaning_dose_matches_reference() -> None:
    native = get_native_module()
    n = 32
    rng = np.random.default_rng(123)
    grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)

    h_m = rng.uniform(0.0, 5e-5, size=(n, n))
    tau_w_pa = rng.uniform(0.0, 20.0, size=(n, n))
    c = rng.uniform(0.0, 1.0, size=(n, n))

    dose_native = rng.uniform(0.0, 0.5, size=(n, n))
    dose_ref = dose_native.copy()
    rate_native = np.zeros((n, n), dtype=np.float64)
    rate_ref = np.zeros((n, n), dtype=np.float64)

    params = (
        0.01,   # dt_s
        0.15,   # pre_alpha
        1.2e-3, # pre_beta
        0.25,   # pre_undercut_coeff
        5000.0, # p_jet_pa
        0.005,  # sigma_m
        True,   # has_nozzle
        0.02,   # nozzle_x_m
        -0.01,  # nozzle_y_m
        3000.0, # p_jet_side_pa
        True,   # has_side_nozzle
        -0.04,  # side_nozzle_x_m
        0.03,   # side_nozzle_y_m
    )

    native.accumulate_cleaning_dose(
        dose_native,
        rate_native,
        h_m,
        tau_w_pa,
        c,
        grid.x_m,
        grid.y_m,
        grid.wafer_mask,
        *params,
    )
    _ref_accumulate_cleaning_dose(
        dose_ref,
        rate_ref,
        h_m,
        tau_w_pa,
        c,
        grid.x_m,
        grid.y_m,
        grid.wafer_mask,
        *params,
    )

    assert _rel_rmse(rate_native, rate_ref) < 1e-12
    assert _rel_rmse(dose_native, dose_ref) < 1e-12


def test_accumulate_cleaning_dose_dry_and_negative_rate_guard() -> None:
    native = get_native_module()
    n = 16
    grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
    h_m = np.full((n, n), 1.0e-4, dtype=np.float64)
    # Mark half the grid as dry (<= _DRY_EPS_M)
    h_m[: n // 2, :] = _DRY_EPS_M
    # Negative shear stress to trigger r_total < 0.0 guard
    tau_w_pa = np.full((n, n), -10.0, dtype=np.float64)
    c = np.zeros((n, n), dtype=np.float64)

    dose = np.ones((n, n), dtype=np.float64) * 2.5
    instant_rate = np.ones((n, n), dtype=np.float64) * 99.0

    native.accumulate_cleaning_dose(
        dose,
        instant_rate,
        h_m,
        tau_w_pa,
        c,
        grid.x_m,
        grid.y_m,
        grid.wafer_mask,
        0.01,
        1.0,
        0.0,
        0.0,
        0.0,
        0.005,
        False,
        0.0,
        0.0,
        0.0,
        False,
        0.0,
        0.0,
    )

    assert np.all(instant_rate == 0.0)
    assert np.allclose(dose, 2.5)


def test_update_defects_matches_reference() -> None:
    native = get_native_module()
    n_grid = 32
    n_particles = 500
    rng = np.random.default_rng(77)
    grid = build_wafer_grid(resolution=n_grid, wafer_radius_m=0.15)

    px_native = rng.uniform(-0.14, 0.14, size=n_particles)
    py_native = rng.uniform(-0.14, 0.14, size=n_particles)
    px_ref = px_native.copy()
    py_ref = py_native.copy()

    adhesion = rng.uniform(0.1, 5.0, size=n_particles)
    state_native = rng.choice(np.array([0, 1, 2], dtype=np.int8), size=n_particles, p=[0.5, 0.4, 0.1])
    state_ref = state_native.copy()
    u_rand = rng.random(size=n_particles)

    instant_rate = rng.uniform(0.0, 20.0, size=(n_grid, n_grid))
    h_m = rng.uniform(1e-7, 1e-4, size=(n_grid, n_grid))
    ux_m_s = rng.uniform(-2.0, 2.0, size=(n_grid, n_grid))
    uy_m_s = rng.uniform(-2.0, 2.0, size=(n_grid, n_grid))

    params = (
        grid.wafer_radius_m,
        grid.dx_m,
        5e-6,  # h_crit_m
        0.02,  # dt_s
        1.5,   # redep_coeff
        0.4,   # redep_factor
    )

    removed_native = native.update_defects(
        px_native,
        py_native,
        adhesion,
        state_native,
        u_rand,
        instant_rate,
        h_m,
        ux_m_s,
        uy_m_s,
        *params,
    )
    removed_ref = _ref_update_defects(
        px_ref,
        py_ref,
        adhesion,
        state_ref,
        u_rand,
        instant_rate,
        h_m,
        ux_m_s,
        uy_m_s,
        *params,
    )

    assert removed_native == removed_ref
    assert np.array_equal(state_native, state_ref)
    assert _rel_rmse(px_native, px_ref) < 1e-12
    assert _rel_rmse(py_native, py_ref) < 1e-12


def test_update_defects_empty_particles_returns_zero() -> None:
    native = get_native_module()
    n_grid = 16
    grid = build_wafer_grid(resolution=n_grid, wafer_radius_m=0.15)
    empty_f64 = np.empty(0, dtype=np.float64)
    empty_i8 = np.empty(0, dtype=np.int8)
    zeros_2d = np.zeros((n_grid, n_grid), dtype=np.float64)

    removed = native.update_defects(
        empty_f64,
        empty_f64.copy(),
        empty_f64.copy(),
        empty_i8,
        empty_f64.copy(),
        zeros_2d,
        zeros_2d,
        zeros_2d,
        zeros_2d,
        grid.wafer_radius_m,
        grid.dx_m,
        1e-6,
        0.01,
        1.0,
        0.5,
    )
    assert removed == 0


def test_update_defects_boundary_and_outside_wafer_clamping() -> None:
    native = get_native_module()
    n_grid = 16
    r_wafer = 0.15
    grid = build_wafer_grid(resolution=n_grid, wafer_radius_m=r_wafer)

    # Particles at exact boundary and far outside grid bounds
    px = np.array([r_wafer, -r_wafer * 2.0, r_wafer * 2.0, 0.149], dtype=np.float64)
    py = np.array([0.0, -r_wafer * 2.0, r_wafer * 2.0, 0.0], dtype=np.float64)
    adhesion = np.ones(4, dtype=np.float64)
    # 0: pinned outside; 1: moving outside; 0: pinned far outside; 1: moving across boundary
    state = np.array([0, 1, 0, 1], dtype=np.int8)
    u_rand = np.full(4, 0.99, dtype=np.float64)

    instant_rate = np.full((n_grid, n_grid), 1.0, dtype=np.float64)
    h_m = np.full((n_grid, n_grid), 1e-4, dtype=np.float64)
    ux_m_s = np.full((n_grid, n_grid), 1.0, dtype=np.float64)
    uy_m_s = np.zeros((n_grid, n_grid), dtype=np.float64)

    removed = native.update_defects(
        px,
        py,
        adhesion,
        state,
        u_rand,
        instant_rate,
        h_m,
        ux_m_s,
        uy_m_s,
        r_wafer,
        grid.dx_m,
        1e-6,
        0.05,
        0.0,
        0.0,
    )
    # Particles 1 and 3 are state==1 and end up with r > r_wafer -> state=2
    assert removed == 2
    assert state[1] == 2
    assert state[3] == 2


def test_update_defects_validates_array_lengths_and_state_dtype() -> None:
    native = get_native_module()
    n_grid = 8
    grid = build_wafer_grid(resolution=n_grid, wafer_radius_m=0.15)
    zeros_2d = np.zeros((n_grid, n_grid), dtype=np.float64)

    px = np.zeros(5, dtype=np.float64)
    py_bad_len = np.zeros(4, dtype=np.float64)
    py_ok = np.zeros(5, dtype=np.float64)
    adhesion = np.ones(5, dtype=np.float64)
    state_ok = np.zeros(5, dtype=np.int8)
    state_bad_dtype = np.zeros(5, dtype=np.int32)
    u_rand = np.zeros(5, dtype=np.float64)

    with pytest.raises(ValueError):
        native.update_defects(
            px,
            py_bad_len,
            adhesion,
            state_ok,
            u_rand,
            zeros_2d,
            zeros_2d,
            zeros_2d,
            zeros_2d,
            grid.wafer_radius_m,
            grid.dx_m,
            1e-6,
            0.01,
            1.0,
            0.5,
        )

    with pytest.raises(ValueError):
        native.update_defects(
            px,
            py_ok,
            adhesion,
            state_bad_dtype,
            u_rand,
            zeros_2d,
            zeros_2d,
            zeros_2d,
            zeros_2d,
            grid.wafer_radius_m,
            grid.dx_m,
            1e-6,
            0.01,
            1.0,
            0.5,
        )


def test_pre_module_on_step_and_finalize_with_native_kernels() -> None:
    n = 24
    grid = build_wafer_grid(resolution=n, wafer_radius_m=0.15)
    cfg = SimConfig(grid_resolution=n, pre_defect_count=100, pre_seed=7).to_si()
    mod = PREModule(record_keyframes=False)

    film_state = FilmSolverState(
        h_m=np.full((n, n), 5e-5, dtype=np.float64),
        ux_m_s=np.full((n, n), 0.5, dtype=np.float64),
        uy_m_s=np.zeros((n, n), dtype=np.float64),
        tau_w_pa=np.full((n, n), 5.0, dtype=np.float64),
        c=np.full((n, n), 0.5, dtype=np.float64),
        wet_mask=grid.wafer_mask.copy(),
        wet_coverage_pct=100.0,
        remaining_volume_m3=1e-6,
    )
    kin_state = KinematicsState(
        time_s=0.0,
        state=ArmState.RUNNING_PROCESS,
        process_index=0,
        active_arm_id=1,
        is_spraying=True,
        flow_rate_ml_min=1500.0,
        flow_rate_m3_s=2.5e-5,
        rpm=50.0 * 60.0 / (2.0 * math.pi),
        omega_rad_s=50.0,
        wafer_angle_rad=0.0,
        nozzle_pos_chamber_mm=np.array([0.0, 0.0], dtype=np.float64),
        nozzle_pos_wafer_mm=np.array([0.0, 0.0], dtype=np.float64),
        nozzle_speed_mms=0.0,
        step_label="step_0",
        fluid=FluidProperties.diw(),
    )

    mod.on_step(0.05, film_state, kin_state, grid, cfg)
    res = mod.finalize(grid, cfg)
    assert res.initial_defect_count == 100
    assert np.all(np.isfinite(res.final_cleaning_dose))
    assert 0.0 <= res.overall_pre_pct <= 100.0
