"""Tests for Rust-native charging kernels (`eos_sim._native`) and `ChargingModule`."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np
import pytest

from eos_sim._native_loader import get_native_module
from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.physics.charging import ChargingModule, ChargingResult
from eos_sim.physics.runner import run_simulation

_VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
_DRY_EPS_M = 1.0e-12
_MAX_TRANSPORT_SUBSTEPS = 256


def _ref_phi1_neg(x: float) -> float:
    if x < 1.0e-6:
        return 1.0 - 0.5 * x + (x * x) / 6.0
    return (1.0 - math.exp(-x)) / x


def _ref_evolve_charging(
    sigma_s: np.ndarray,
    sigma_l: np.ndarray,
    h_m: np.ndarray,
    tau_w_pa: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    wafer_mask: np.ndarray,
    h_crit_m: float,
    dt_s: float,
    eff_base: float,
    interfacial_relax_coeff: float,
    spray_radius_m: float,
    conductivity_s_m: float,
    rel_permittivity: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
    has_side_nozzle: bool,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
) -> None:
    n = sigma_s.shape[0]
    eps = max(1.0, rel_permittivity) * _VACUUM_PERMITTIVITY_F_M
    cond = max(conductivity_s_m, 1.0e-16)
    k_bulk = cond / eps
    x_bulk = k_bulk * dt_s
    relax_bulk = math.exp(-x_bulk)
    phi1_bulk = _ref_phi1_neg(x_bulk)

    k_int = max(0.0, interfacial_relax_coeff) * k_bulk
    x_int = k_int * dt_s
    relax_int = math.exp(-x_int)
    phi1_int = _ref_phi1_neg(x_int)

    use_spray = (has_nozzle or has_side_nozzle) and (spray_radius_m > 0.0)
    inv_two_sig2 = (1.0 / (2.0 * spray_radius_m * spray_radius_m)) if use_spray else 0.0
    cutoff_r2 = (4.5 * spray_radius_m) ** 2 if use_spray else 0.0

    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                sigma_s[i, j] = 0.0
                sigma_l[i, j] = 0.0
                continue

            hij = float(h_m[i, j])
            qs = float(sigma_s[i, j])
            ql = float(sigma_l[i, j])

            if hij > _DRY_EPS_M:
                imp = 1.0
                if use_spray:
                    if has_nozzle:
                        dx_n = float(x_m[i, j]) - nozzle_x_m
                        dy_n = float(y_m[i, j]) - nozzle_y_m
                        r2 = dx_n * dx_n + dy_n * dy_n
                        if r2 <= cutoff_r2:
                            imp += math.exp(-r2 * inv_two_sig2)
                    if has_side_nozzle:
                        dx_s = float(x_m[i, j]) - side_nozzle_x_m
                        dy_s = float(y_m[i, j]) - side_nozzle_y_m
                        r2_s = dx_s * dx_s + dy_s * dy_s
                        if r2_s <= cutoff_r2:
                            imp += math.exp(-r2_s * inv_two_sig2)

                j_sep = eff_base * float(tau_w_pa[i, j]) * imp
                if hij >= h_crit_m:
                    qs = qs * relax_int + j_sep * dt_s * phi1_int
                else:
                    qs = qs + j_sep * dt_s

                ql = ql * relax_bulk - j_sep * dt_s * phi1_bulk
            else:
                ql = 0.0

            sigma_s[i, j] = qs
            sigma_l[i, j] = ql


def _ref_advect_liquid_charge(
    sigma_l: np.ndarray,
    sigma_l_buf: np.ndarray,
    h_m: np.ndarray,
    ux_m_s: np.ndarray,
    uy_m_s: np.ndarray,
    wafer_mask: np.ndarray,
    dx_m: float,
    dt_s: float,
    cfl_max: float,
) -> None:
    if dt_s <= 0.0 or dx_m <= 0.0:
        return

    n = sigma_l.shape[0]
    max_u = 0.0
    max_q = 0.0
    for i in range(n):
        for j in range(n):
            if wafer_mask[i, j] and h_m[i, j] > _DRY_EPS_M:
                u_sum = abs(float(ux_m_s[i, j])) + abs(float(uy_m_s[i, j]))
                if u_sum > max_u:
                    max_u = u_sum
                aq = abs(float(sigma_l[i, j]))
                if aq > max_q:
                    max_q = aq

    if max_u <= 1.0e-15 or max_q <= 1.0e-30:
        return

    cfl_cap = min(0.45, max(0.05, cfl_max))
    n_sub = min(_MAX_TRANSPORT_SUBSTEPS, max(1, math.ceil(max_u * dt_s / (cfl_cap * dx_m))))
    sub_dt = dt_s / float(n_sub)
    inv_dx = 1.0 / dx_m

    src = sigma_l
    dst = sigma_l_buf
    for _ in range(n_sub):
        for i in range(n):
            for j in range(n):
                if not wafer_mask[i, j] or h_m[i, j] <= _DRY_EPS_M:
                    dst[i, j] = 0.0
                    continue

                q_c = float(src[i, j])
                u_x = float(ux_m_s[i, j])
                u_y = float(uy_m_s[i, j])

                if j + 1 < n and wafer_mask[i, j + 1]:
                    if h_m[i, j + 1] > _DRY_EPS_M:
                        ue = 0.5 * (u_x + float(ux_m_s[i, j + 1]))
                        fe = ue * q_c if ue >= 0.0 else ue * float(src[i, j + 1])
                    else:
                        fe = 0.0
                else:
                    fe = u_x * q_c if u_x > 0.0 else 0.0

                if j - 1 >= 0 and wafer_mask[i, j - 1]:
                    if h_m[i, j - 1] > _DRY_EPS_M:
                        uw = 0.5 * (float(ux_m_s[i, j - 1]) + u_x)
                        fw = uw * float(src[i, j - 1]) if uw >= 0.0 else uw * q_c
                    else:
                        fw = 0.0
                else:
                    fw = u_x * q_c if u_x < 0.0 else 0.0

                if i + 1 < n and wafer_mask[i + 1, j]:
                    if h_m[i + 1, j] > _DRY_EPS_M:
                        un = 0.5 * (u_y + float(uy_m_s[i + 1, j]))
                        fn = un * q_c if un >= 0.0 else un * float(src[i + 1, j])
                    else:
                        fn = 0.0
                else:
                    fn = u_y * q_c if u_y > 0.0 else 0.0

                if i - 1 >= 0 and wafer_mask[i - 1, j]:
                    if h_m[i - 1, j] > _DRY_EPS_M:
                        us = 0.5 * (float(uy_m_s[i - 1, j]) + u_y)
                        fs = us * float(src[i - 1, j]) if us >= 0.0 else us * q_c
                    else:
                        fs = 0.0
                else:
                    fs = u_y * q_c if u_y < 0.0 else 0.0

                dst[i, j] = q_c - sub_dt * inv_dx * ((fe - fw) + (fn - fs))

        src, dst = dst, src

    if n_sub % 2 == 1:
        sigma_l[:, :] = src


def _ref_diffuse_surface_charge(
    sigma_s: np.ndarray,
    sigma_s_buf: np.ndarray,
    wafer_mask: np.ndarray,
    dx_m: float,
    dt_s: float,
    diffusivity_m2_s: float,
    alpha_limit: float,
) -> None:
    if diffusivity_m2_s <= 0.0 or dt_s <= 0.0:
        return

    n = sigma_s.shape[0]
    alpha_cap = min(0.24, max(1.0e-3, alpha_limit))
    dx2 = dx_m * dx_m
    fo_total = diffusivity_m2_s * dt_s / dx2
    if fo_total <= 0.0:
        return

    n_sub = min(_MAX_TRANSPORT_SUBSTEPS, max(1, math.ceil(fo_total / alpha_cap)))
    alpha = min(alpha_cap, fo_total / float(n_sub))

    src = sigma_s
    dst = sigma_s_buf
    for _ in range(n_sub):
        for i in range(n):
            for j in range(n):
                if not wafer_mask[i, j]:
                    dst[i, j] = 0.0
                    continue
                center = float(src[i, j])
                lap = 0.0
                if j + 1 < n and wafer_mask[i, j + 1]:
                    lap += float(src[i, j + 1]) - center
                if j - 1 >= 0 and wafer_mask[i, j - 1]:
                    lap += float(src[i, j - 1]) - center
                if i + 1 < n and wafer_mask[i + 1, j]:
                    lap += float(src[i + 1, j]) - center
                if i - 1 >= 0 and wafer_mask[i - 1, j]:
                    lap += float(src[i - 1, j]) - center
                dst[i, j] = center + alpha * lap

        src, dst = dst, src

    if n_sub % 2 == 1:
        sigma_s[:, :] = src


def _ref_compute_potential(
    sigma_s: np.ndarray,
    sigma_l: np.ndarray,
    potential_v: np.ndarray,
    wafer_mask: np.ndarray,
    inv_cap: float,
) -> tuple[float, float, float, float]:
    n = potential_v.shape[0]
    total_sum = 0.0
    total_cnt = 0
    max_abs = 0.0
    total_abs_s = 0.0
    total_abs_l = 0.0

    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                potential_v[i, j] = 0.0
                continue
            qs = float(sigma_s[i, j])
            ql = float(sigma_l[i, j])
            v = (qs + ql) * inv_cap
            potential_v[i, j] = v
            total_sum += v
            total_cnt += 1
            av = abs(v)
            if av > max_abs:
                max_abs = av
            total_abs_s += abs(qs)
            total_abs_l += abs(ql)

    mean_v = (total_sum / float(total_cnt)) if total_cnt > 0 else 0.0
    total_abs = total_abs_s + total_abs_l
    if total_abs > 1.0e-30:
        surf_pct = 100.0 * total_abs_s / total_abs
        liq_pct = 100.0 * total_abs_l / total_abs
    else:
        surf_pct = 0.0
        liq_pct = 0.0
    return mean_v, max_abs, surf_pct, liq_pct


def _relative_rmse(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.sqrt(np.mean(b * b)))
    if denom == 0.0:
        return float(np.sqrt(np.mean((a - b) ** 2)))
    return float(np.sqrt(np.mean((a - b) ** 2)) / denom)


def _make_sample_fields(n: int = 24, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    coords = np.linspace(-0.15, 0.15, n, dtype=np.float64)
    x_m, y_m = np.meshgrid(coords, coords)
    wafer_mask = np.ascontiguousarray((x_m * x_m + y_m * y_m) <= 0.15 * 0.15)
    h_m = np.ascontiguousarray(rng.uniform(0.0, 4.0e-5, size=(n, n)))
    h_m[n // 2, :3] = 0.0  # dry cells inside wafer
    tau_w_pa = np.ascontiguousarray(rng.uniform(0.0, 15.0, size=(n, n)))
    ux_m_s = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(n, n)))
    uy_m_s = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(n, n)))
    sigma_s = np.ascontiguousarray(rng.uniform(-1.0e-5, 1.0e-5, size=(n, n)))
    sigma_l = np.ascontiguousarray(rng.uniform(-1.0e-5, 1.0e-5, size=(n, n)))
    return {
        "x_m": np.ascontiguousarray(x_m),
        "y_m": np.ascontiguousarray(y_m),
        "wafer_mask": wafer_mask,
        "h_m": h_m,
        "tau_w_pa": tau_w_pa,
        "ux_m_s": ux_m_s,
        "uy_m_s": uy_m_s,
        "sigma_s": sigma_s,
        "sigma_l": sigma_l,
    }


def test_charging_module_has_no_numba_imports_or_decorators() -> None:
    src_path = Path(__file__).resolve().parents[1] / "eos_sim" / "physics" / "charging.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "numba" not in alias.name, f"Found numba import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module is None or "numba" not in node.module, (
                f"Found numba import from: {node.module}"
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                assert "njit" not in dec_src, f"Found @njit decorator on {node.name}"


def test_evolve_charging_matches_reference() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=24, seed=11)

    ss_rs = fields["sigma_s"].copy()
    sl_rs = fields["sigma_l"].copy()
    ss_ref = fields["sigma_s"].copy()
    sl_ref = fields["sigma_l"].copy()

    args = (
        fields["h_m"],
        fields["tau_w_pa"],
        fields["x_m"],
        fields["y_m"],
        fields["wafer_mask"],
        1.5e-5,
        0.02,
        -1.2e-5,
        0.35,
        0.012,
        5.5e-6,
        80.0,
        True,
        0.03,
        -0.02,
        True,
        -0.04,
        0.05,
    )

    native.evolve_charging(ss_rs, sl_rs, *args)
    _ref_evolve_charging(ss_ref, sl_ref, *args)

    assert _relative_rmse(ss_rs, ss_ref) < 1e-12
    assert _relative_rmse(sl_rs, sl_ref) < 1e-12


def test_advect_liquid_charge_matches_reference_odd_and_even_substeps() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=24, seed=19)

    for dt_s in (0.001, 0.05):
        sl_rs = fields["sigma_l"].copy()
        buf_rs = np.zeros_like(sl_rs)
        sl_ref = fields["sigma_l"].copy()
        buf_ref = np.zeros_like(sl_ref)

        native.advect_liquid_charge(
            sl_rs,
            buf_rs,
            fields["h_m"],
            fields["ux_m_s"],
            fields["uy_m_s"],
            fields["wafer_mask"],
            0.3 / 24.0,
            dt_s,
            0.4,
        )
        _ref_advect_liquid_charge(
            sl_ref,
            buf_ref,
            fields["h_m"],
            fields["ux_m_s"],
            fields["uy_m_s"],
            fields["wafer_mask"],
            0.3 / 24.0,
            dt_s,
            0.4,
        )
        assert _relative_rmse(sl_rs, sl_ref) < 1e-12


def test_diffuse_surface_charge_matches_reference_odd_and_even_substeps() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=24, seed=29)

    for diffusivity in (1.0e-5, 5.0e-3):
        ss_rs = fields["sigma_s"].copy()
        buf_rs = np.zeros_like(ss_rs)
        ss_ref = fields["sigma_s"].copy()
        buf_ref = np.zeros_like(ss_ref)

        native.diffuse_surface_charge(
            ss_rs,
            buf_rs,
            fields["wafer_mask"],
            0.3 / 24.0,
            0.05,
            diffusivity,
            0.2,
        )
        _ref_diffuse_surface_charge(
            ss_ref,
            buf_ref,
            fields["wafer_mask"],
            0.3 / 24.0,
            0.05,
            diffusivity,
            0.2,
        )
        assert _relative_rmse(ss_rs, ss_ref) < 1e-12


def test_compute_potential_matches_reference() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=24, seed=37)
    pot_rs = np.zeros_like(fields["sigma_s"])
    pot_ref = np.zeros_like(fields["sigma_s"])
    inv_cap = 1.0 / 3.45e-4

    mean_rs, max_rs, sp_rs, lp_rs = native.compute_potential(
        fields["sigma_s"], fields["sigma_l"], pot_rs, fields["wafer_mask"], inv_cap
    )
    mean_ref, max_ref, sp_ref, lp_ref = _ref_compute_potential(
        fields["sigma_s"], fields["sigma_l"], pot_ref, fields["wafer_mask"], inv_cap
    )

    assert _relative_rmse(pot_rs, pot_ref) < 1e-12
    assert abs(mean_rs - mean_ref) < 1e-12
    assert abs(max_rs - max_ref) < 1e-12
    assert abs(sp_rs - sp_ref) < 1e-12
    assert abs(lp_rs - lp_ref) < 1e-12


def test_phi1_neg_extreme_x_regimes_via_evolve_charging() -> None:
    """Edge case 1: x = 0.0, x = 1e-12 (Taylor), and x = 1000.0 (asymptotic 1/x)."""
    native = get_native_module()
    fields = _make_sample_fields(n=8, seed=41)
    # Choose k_bulk = 1.0 so x_bulk == dt_s exactly:
    # eps = 1.0 * _VACUUM_PERMITTIVITY_F_M, cond = eps -> k_bulk = 1.0
    cond = _VACUUM_PERMITTIVITY_F_M
    rel_perm = 1.0

    for dt_s in (0.0, 1.0e-12, 1000.0):
        ss_rs = fields["sigma_s"].copy()
        sl_rs = fields["sigma_l"].copy()
        ss_ref = fields["sigma_s"].copy()
        sl_ref = fields["sigma_l"].copy()

        args = (
            fields["h_m"],
            fields["tau_w_pa"],
            fields["x_m"],
            fields["y_m"],
            fields["wafer_mask"],
            1.0e-5,
            dt_s,
            -1.0e-5,
            1.0,
            0.01,
            cond,
            rel_perm,
            False,
            0.0,
            0.0,
            False,
            0.0,
            0.0,
        )
        native.evolve_charging(ss_rs, sl_rs, *args)
        _ref_evolve_charging(ss_ref, sl_ref, *args)

        assert np.all(np.isfinite(ss_rs))
        assert np.all(np.isfinite(sl_rs))
        assert _relative_rmse(ss_rs, ss_ref) < 1e-12
        assert _relative_rmse(sl_rs, sl_ref) < 1e-12


def test_low_conductivity_and_permittivity_clamping() -> None:
    """Edge case 2: conductivity_s_m <= 0.0 and rel_permittivity < 1.0 are safely clamped."""
    native = get_native_module()
    fields = _make_sample_fields(n=8, seed=43)

    for cond in (0.0, -5.0):
        for rel_perm in (0.5, -2.0):
            ss_rs = fields["sigma_s"].copy()
            sl_rs = fields["sigma_l"].copy()
            ss_ref = fields["sigma_s"].copy()
            sl_ref = fields["sigma_l"].copy()

            args = (
                fields["h_m"],
                fields["tau_w_pa"],
                fields["x_m"],
                fields["y_m"],
                fields["wafer_mask"],
                1.0e-5,
                0.05,
                -1.0e-5,
                0.5,
                0.01,
                cond,
                rel_perm,
                True,
                0.0,
                0.0,
                False,
                0.0,
                0.0,
            )
            native.evolve_charging(ss_rs, sl_rs, *args)
            _ref_evolve_charging(ss_ref, sl_ref, *args)

            assert np.all(np.isfinite(ss_rs))
            assert np.all(np.isfinite(sl_rs))
            assert _relative_rmse(ss_rs, ss_ref) < 1e-12
            assert _relative_rmse(sl_rs, sl_ref) < 1e-12


def test_dry_wafer_and_zero_dt_are_safe() -> None:
    """Edge case 3: dry film (h_m <= _DRY_EPS_M) or dt_s == 0.0 causes no divergence."""
    native = get_native_module()
    fields = _make_sample_fields(n=10, seed=47)
    dry_h = np.full_like(fields["h_m"], 0.5 * _DRY_EPS_M)

    ss_rs = fields["sigma_s"].copy()
    sl_rs = fields["sigma_l"].copy()
    native.evolve_charging(
        ss_rs,
        sl_rs,
        dry_h,
        fields["tau_w_pa"],
        fields["x_m"],
        fields["y_m"],
        fields["wafer_mask"],
        1.0e-5,
        0.05,
        -1.0e-5,
        0.5,
        0.01,
        5.5e-6,
        80.0,
        True,
        0.0,
        0.0,
        False,
        0.0,
        0.0,
    )
    assert np.all(sl_rs == 0.0)
    assert np.all(np.isfinite(ss_rs))

    # Zero dt_s on advection and diffusion leaves arrays unchanged
    sl_before = fields["sigma_l"].copy()
    sl_after = sl_before.copy()
    buf = np.zeros_like(sl_after)
    native.advect_liquid_charge(
        sl_after,
        buf,
        fields["h_m"],
        fields["ux_m_s"],
        fields["uy_m_s"],
        fields["wafer_mask"],
        0.01,
        0.0,
        0.4,
    )
    assert np.array_equal(sl_after, sl_before)

    ss_before = fields["sigma_s"].copy()
    ss_after = ss_before.copy()
    native.diffuse_surface_charge(
        ss_after, buf, fields["wafer_mask"], 0.01, 0.0, 1.0e-3, 0.2
    )
    assert np.array_equal(ss_after, ss_before)


def test_validation_rejects_non_contiguous_and_mismatched_shapes() -> None:
    """Edge case 4: PyO3 boundary raises ValueError on non-contiguous or mismatched arrays."""
    native = get_native_module()
    fields = _make_sample_fields(n=12, seed=53)
    pot = np.zeros_like(fields["sigma_s"])
    buf = np.zeros_like(fields["sigma_s"])
    bad_shape = np.zeros((10, 10), dtype=np.float64)
    non_square = np.zeros((12, 10), dtype=np.float64)
    fortran_arr = np.asfortranarray(fields["h_m"])

    # evolve_charging
    with pytest.raises(ValueError):
        native.evolve_charging(
            fields["sigma_s"].copy(),
            fields["sigma_l"].copy(),
            fortran_arr,
            fields["tau_w_pa"],
            fields["x_m"],
            fields["y_m"],
            fields["wafer_mask"],
            1.0e-5,
            0.01,
            -1.0e-5,
            0.3,
            0.01,
            5.5e-6,
            80.0,
            False,
            0.0,
            0.0,
            False,
            0.0,
            0.0,
        )
    with pytest.raises(ValueError):
        native.evolve_charging(
            bad_shape,
            fields["sigma_l"].copy(),
            fields["h_m"],
            fields["tau_w_pa"],
            fields["x_m"],
            fields["y_m"],
            fields["wafer_mask"],
            1.0e-5,
            0.01,
            -1.0e-5,
            0.3,
            0.01,
            5.5e-6,
            80.0,
            False,
            0.0,
            0.0,
            False,
            0.0,
            0.0,
        )

    # advect_liquid_charge
    with pytest.raises(ValueError):
        native.advect_liquid_charge(
            fields["sigma_l"].copy(),
            buf,
            fields["h_m"],
            np.asfortranarray(fields["ux_m_s"]),
            fields["uy_m_s"],
            fields["wafer_mask"],
            0.01,
            0.01,
            0.4,
        )
    with pytest.raises(ValueError):
        native.advect_liquid_charge(
            fields["sigma_l"].copy(),
            non_square,
            fields["h_m"],
            fields["ux_m_s"],
            fields["uy_m_s"],
            fields["wafer_mask"],
            0.01,
            0.01,
            0.4,
        )

    # diffuse_surface_charge
    with pytest.raises(ValueError):
        native.diffuse_surface_charge(
            fields["sigma_s"].copy()[::2, ::2],
            buf,
            fields["wafer_mask"],
            0.01,
            0.01,
            1.0e-4,
            0.2,
        )
    with pytest.raises(ValueError):
        native.diffuse_surface_charge(
            fields["sigma_s"].copy(),
            bad_shape,
            fields["wafer_mask"],
            0.01,
            0.01,
            1.0e-4,
            0.2,
        )

    # compute_potential
    with pytest.raises(ValueError):
        native.compute_potential(
            np.asfortranarray(fields["sigma_s"]),
            fields["sigma_l"],
            pot,
            fields["wafer_mask"],
            1.0e3,
        )
    with pytest.raises(ValueError):
        native.compute_potential(
            fields["sigma_s"],
            fields["sigma_l"],
            bad_shape,
            fields["wafer_mask"],
            1.0e3,
        )


def test_concurrent_calls_release_gil_safely() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=32, seed=61)

    def _worker() -> tuple[float, float]:
        ss = fields["sigma_s"].copy()
        sl = fields["sigma_l"].copy()
        buf = np.zeros_like(ss)
        pot = np.zeros_like(ss)
        native.evolve_charging(
            ss,
            sl,
            fields["h_m"],
            fields["tau_w_pa"],
            fields["x_m"],
            fields["y_m"],
            fields["wafer_mask"],
            1.5e-5,
            0.02,
            -1.2e-5,
            0.35,
            0.012,
            5.5e-6,
            80.0,
            True,
            0.02,
            0.01,
            False,
            0.0,
            0.0,
        )
        native.advect_liquid_charge(
            sl,
            buf,
            fields["h_m"],
            fields["ux_m_s"],
            fields["uy_m_s"],
            fields["wafer_mask"],
            0.3 / 32.0,
            0.02,
            0.4,
        )
        native.diffuse_surface_charge(
            ss, buf, fields["wafer_mask"], 0.3 / 32.0, 0.02, 1.0e-4, 0.2
        )
        mean_v, max_abs_v, _, _ = native.compute_potential(
            ss, sl, pot, fields["wafer_mask"], 1.0 / 3.45e-4
        )
        return float(mean_v), float(max_abs_v)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _worker(), range(8)))

    assert all(np.isfinite(m) and np.isfinite(x) for m, x in results)
    assert all(abs(m - results[0][0]) < 1e-14 for m, _ in results)
    assert all(abs(x - results[0][1]) < 1e-14 for _, x in results)


def test_charging_module_end_to_end_with_native_kernels() -> None:
    recipe = Recipe(
        name="native_charge_e2e",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=0.3,
                spin_params=SpinParams(mode="Simple", rpm=800.0),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )
    cfg = SimConfig(
        grid_resolution=32,
        output_fps=20.0,
        keyframe_fps=10.0,
        charging_efficiency=1.0e-4,
        surface_diffusion_coeff=0.05,
    )
    res = run_simulation(
        recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()], dt_macro_s=0.025
    )
    charge_res = res.module_outputs["charging"]
    assert isinstance(charge_res, ChargingResult)
    assert np.all(np.isfinite(charge_res.final_surface_potential_v))
    assert np.all(np.isfinite(charge_res.final_surface_charge_c_m2))
    assert np.all(np.isfinite(charge_res.final_liquid_charge_c_m2))
    assert charge_res.max_abs_potential_v > 0.0
