"""Tests for the Rust-native etching kernel (`eos_sim._native.accumulate_etching`) and `EtchingModule`."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from eos_sim._native_loader import get_native_module
from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    ARRHENIUS_B_ETCH_K,
    REF_TEMP_K,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.physics.etching import EtchingModule, EtchingResult
from eos_sim.physics.runner import run_simulation

_DRY_EPS_M = 1.0e-12


def _reference_accumulate_etching(
    etch: np.ndarray,
    h_m: np.ndarray,
    tau_w_pa: np.ndarray,
    c: np.ndarray,
    t_film_k: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    wafer_mask: np.ndarray,
    dt_s: float,
    global_scale: float,
    sat_h_m: float,
    shear_coeff: float,
    imp_bonus: float,
    sigma_m: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
    has_side_nozzle: bool,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
    has_t_film: bool,
    arrhenius_b_k: float,
    ref_temp_k: float,
) -> float:
    """Independent reference implementation of the etching accumulation formula."""
    n = etch.shape[0]
    inv_sat_h = (1.0 / sat_h_m) if sat_h_m > 0.0 else 0.0
    imp_excess = max(0.0, imp_bonus - 1.0)
    use_imp = (has_nozzle or has_side_nozzle) and (imp_excess > 0.0) and (sigma_m > 0.0)
    inv_two_sig2 = (1.0 / (2.0 * sigma_m * sigma_m)) if use_imp else 0.0
    cutoff_r2 = (4.5 * sigma_m) ** 2 if use_imp else 0.0

    total_sum = 0.0
    total_cnt = 0
    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            total_cnt += 1
            hij = float(h_m[i, j])
            if hij > _DRY_EPS_M:
                cij = float(c[i, j])
                if cij > 0.0:
                    sat_factor = float(np.tanh(hij * inv_sat_h)) if inv_sat_h > 0.0 else 1.0
                    tau_ij = float(tau_w_pa[i, j])
                    shear_factor = 1.0 + shear_coeff * (tau_ij ** (1.0 / 3.0)) if tau_ij > 0.0 else 1.0
                    temp_factor = 1.0
                    if has_t_film:
                        t_ij = float(t_film_k[i, j])
                        if t_ij > 0.0:
                            temp_factor = float(np.exp(arrhenius_b_k * (1.0 / ref_temp_k - 1.0 / t_ij)))
                    imp_factor = 1.0
                    if use_imp:
                        imp_sum = 0.0
                        if has_nozzle:
                            dx_n = float(x_m[i, j]) - nozzle_x_m
                            dy_n = float(y_m[i, j]) - nozzle_y_m
                            r2 = dx_n * dx_n + dy_n * dy_n
                            if r2 <= cutoff_r2:
                                imp_sum += float(np.exp(-r2 * inv_two_sig2))
                        if has_side_nozzle:
                            dx_s = float(x_m[i, j]) - side_nozzle_x_m
                            dy_s = float(y_m[i, j]) - side_nozzle_y_m
                            r2_s = dx_s * dx_s + dy_s * dy_s
                            if r2_s <= cutoff_r2:
                                imp_sum += float(np.exp(-r2_s * inv_two_sig2))
                        imp_factor = 1.0 + imp_excess * imp_sum
                    rate = global_scale * cij * temp_factor * sat_factor * shear_factor * imp_factor
                    if rate > 0.0:
                        etch[i, j] += rate * dt_s
            total_sum += float(etch[i, j])
    return (total_sum / float(total_cnt)) if total_cnt > 0 else 0.0


def _make_sample_fields(n: int = 24, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    coords = np.linspace(-0.15, 0.15, n, dtype=np.float64)
    x_m, y_m = np.meshgrid(coords, coords)
    wafer_mask = np.ascontiguousarray((x_m * x_m + y_m * y_m) <= 0.15 * 0.15)
    h_m = np.ascontiguousarray(rng.uniform(0.0, 5.0e-5, size=(n, n)))
    h_m[0, :] = 0.0  # include dry cells
    tau_w_pa = np.ascontiguousarray(rng.uniform(0.0, 12.0, size=(n, n)))
    c = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(n, n)))
    t_film_k = np.ascontiguousarray(rng.uniform(285.0, 340.0, size=(n, n)))
    return {
        "x_m": np.ascontiguousarray(x_m),
        "y_m": np.ascontiguousarray(y_m),
        "wafer_mask": wafer_mask,
        "h_m": h_m,
        "tau_w_pa": tau_w_pa,
        "c": c,
        "t_film_k": t_film_k,
    }


def test_etching_py_has_no_numba_imports_or_njit() -> None:
    etching_path = Path(__file__).resolve().parents[1] / "eos_sim" / "physics" / "etching.py"
    source = etching_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("numba"), f"Found numba import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                assert not node.module.startswith("numba"), f"Found numba import from: {node.module}"
        elif isinstance(node, ast.Name):
            assert node.id != "njit", "Found njit reference in etching.py"


@pytest.mark.parametrize("has_t_film", [False, True])
def test_native_accumulate_etching_matches_reference_dual_nozzle(has_t_film: bool) -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=28, seed=101 + int(has_t_film))

    etch_native = np.zeros_like(fields["h_m"])
    etch_ref = np.zeros_like(fields["h_m"])

    dt_s = 0.05
    global_scale = 2.5
    sat_h_m = 2.0e-5
    shear_coeff = 0.015
    imp_bonus = 1.8
    sigma_m = 0.012
    has_nozzle = True
    nozzle_x_m = 0.02
    nozzle_y_m = -0.01
    has_side_nozzle = True
    side_nozzle_x_m = -0.03
    side_nozzle_y_m = 0.025

    mean_native = float(
        native.accumulate_etching(
            etch_native,
            fields["h_m"],
            fields["tau_w_pa"],
            fields["c"],
            fields["t_film_k"],
            fields["x_m"],
            fields["y_m"],
            fields["wafer_mask"],
            dt_s,
            global_scale,
            sat_h_m,
            shear_coeff,
            imp_bonus,
            sigma_m,
            has_nozzle,
            nozzle_x_m,
            nozzle_y_m,
            has_side_nozzle,
            side_nozzle_x_m,
            side_nozzle_y_m,
            has_t_film,
            ARRHENIUS_B_ETCH_K,
            REF_TEMP_K,
        )
    )
    mean_ref = _reference_accumulate_etching(
        etch_ref,
        fields["h_m"],
        fields["tau_w_pa"],
        fields["c"],
        fields["t_film_k"],
        fields["x_m"],
        fields["y_m"],
        fields["wafer_mask"],
        dt_s,
        global_scale,
        sat_h_m,
        shear_coeff,
        imp_bonus,
        sigma_m,
        has_nozzle,
        nozzle_x_m,
        nozzle_y_m,
        has_side_nozzle,
        side_nozzle_x_m,
        side_nozzle_y_m,
        has_t_film,
        ARRHENIUS_B_ETCH_K,
        REF_TEMP_K,
    )

    ref_norm = float(np.sqrt(np.mean(etch_ref**2)))
    assert ref_norm > 0.0
    rel_rmse = float(np.sqrt(np.mean((etch_native - etch_ref) ** 2))) / ref_norm
    assert rel_rmse < 1e-12
    assert abs(mean_native - mean_ref) / max(abs(mean_ref), 1e-15) < 1e-12


def test_dry_wafer_or_zero_chemistry_accumulates_nothing() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=16, seed=7)

    # Case 1: All-dry wafer (h_m == 0)
    etch_dry = np.zeros_like(fields["h_m"])
    mean_dry = native.accumulate_etching(
        etch_dry,
        np.zeros_like(fields["h_m"]),
        fields["tau_w_pa"],
        fields["c"],
        fields["t_film_k"],
        fields["x_m"],
        fields["y_m"],
        fields["wafer_mask"],
        0.1,
        2.0,
        2.0e-5,
        0.01,
        1.5,
        0.01,
        True,
        0.0,
        0.0,
        False,
        0.0,
        0.0,
        True,
        ARRHENIUS_B_ETCH_K,
        REF_TEMP_K,
    )
    assert mean_dry == 0.0
    assert np.all(etch_dry == 0.0)
    assert np.all(np.isfinite(etch_dry))

    # Case 2: All-zero chemical activity (c == 0)
    etch_zero_c = np.zeros_like(fields["h_m"])
    mean_zero_c = native.accumulate_etching(
        etch_zero_c,
        fields["h_m"],
        fields["tau_w_pa"],
        np.zeros_like(fields["c"]),
        fields["t_film_k"],
        fields["x_m"],
        fields["y_m"],
        fields["wafer_mask"],
        0.1,
        2.0,
        2.0e-5,
        0.01,
        1.5,
        0.01,
        True,
        0.0,
        0.0,
        False,
        0.0,
        0.0,
        True,
        ARRHENIUS_B_ETCH_K,
        REF_TEMP_K,
    )
    assert mean_zero_c == 0.0
    assert np.all(etch_zero_c == 0.0)
    assert np.all(np.isfinite(etch_zero_c))

    # Case 3: Empty wafer_mask (all False) -> no division by zero
    etch_empty_mask = np.zeros_like(fields["h_m"])
    mean_empty = native.accumulate_etching(
        etch_empty_mask,
        fields["h_m"],
        fields["tau_w_pa"],
        fields["c"],
        fields["t_film_k"],
        fields["x_m"],
        fields["y_m"],
        np.zeros_like(fields["wafer_mask"]),
        0.1,
        2.0,
        2.0e-5,
        0.01,
        1.5,
        0.01,
        True,
        0.0,
        0.0,
        False,
        0.0,
        0.0,
        True,
        ARRHENIUS_B_ETCH_K,
        REF_TEMP_K,
    )
    assert mean_empty == 0.0
    assert not np.isnan(mean_empty)


def test_nonpositive_sat_sigma_and_t_film_fall_back_to_unity_factors() -> None:
    native = get_native_module()
    n = 8
    fields = _make_sample_fields(n=n, seed=11)
    # Set uniform positive h_m, c, tau=0, and t_film_k <= 0
    h_m = np.full((n, n), 1.0e-4, dtype=np.float64)
    tau_w_pa = np.zeros((n, n), dtype=np.float64)
    c = np.full((n, n), 0.5, dtype=np.float64)
    t_film_k = np.full((n, n), -10.0, dtype=np.float64)
    mask = np.ones((n, n), dtype=bool)
    etch = np.zeros((n, n), dtype=np.float64)

    dt_s = 0.2
    global_scale = 3.0
    mean_val = native.accumulate_etching(
        etch,
        h_m,
        tau_w_pa,
        c,
        t_film_k,
        fields["x_m"],
        fields["y_m"],
        mask,
        dt_s,
        global_scale,
        0.0,    # sat_h_m <= 0 -> sat_factor = 1.0
        0.05,
        2.5,    # imp_bonus > 1, but sigma_m <= 0 -> imp_factor = 1.0
        -0.01,  # sigma_m <= 0 -> imp_factor = 1.0
        True,
        0.0,
        0.0,
        True,
        0.01,
        0.01,
        True,   # has_t_film=True, but t_film_k <= 0 -> temp_factor = 1.0
        ARRHENIUS_B_ETCH_K,
        REF_TEMP_K,
    )

    expected_cell = global_scale * 0.5 * 1.0 * 1.0 * 1.0 * 1.0 * dt_s
    assert np.all(np.isfinite(etch))
    assert np.allclose(etch, expected_cell, rtol=1e-13, atol=1e-15)
    assert abs(mean_val - expected_cell) < 1e-14


def test_non_contiguous_or_mismatched_shapes_raise_value_error() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=12, seed=19)
    etch = np.zeros((12, 12), dtype=np.float64)

    def _call_with(**overrides: np.ndarray) -> float:
        args = {
            "etch": etch,
            "h_m": fields["h_m"],
            "tau_w_pa": fields["tau_w_pa"],
            "c": fields["c"],
            "t_film_k": fields["t_film_k"],
            "x_m": fields["x_m"],
            "y_m": fields["y_m"],
            "wafer_mask": fields["wafer_mask"],
        }
        args.update(overrides)
        return float(
            native.accumulate_etching(
                args["etch"],
                args["h_m"],
                args["tau_w_pa"],
                args["c"],
                args["t_film_k"],
                args["x_m"],
                args["y_m"],
                args["wafer_mask"],
                0.05,
                1.0,
                2.0e-5,
                0.01,
                1.5,
                0.01,
                False,
                0.0,
                0.0,
                False,
                0.0,
                0.0,
                False,
                ARRHENIUS_B_ETCH_K,
                REF_TEMP_K,
            )
        )

    # Non-contiguous input array (Fortran order)
    with pytest.raises(ValueError):
        _call_with(h_m=np.asfortranarray(fields["h_m"]))

    # Non-contiguous output array (strided slice)
    big_etch = np.zeros((24, 24), dtype=np.float64)
    with pytest.raises(ValueError):
        _call_with(etch=big_etch[::2, ::2])

    # Mismatched shape
    with pytest.raises(ValueError):
        _call_with(c=np.zeros((10, 10), dtype=np.float64))

    # Non-square shape
    with pytest.raises(ValueError):
        _call_with(tau_w_pa=np.zeros((12, 10), dtype=np.float64))


def test_concurrent_calls_release_gil_safely() -> None:
    native = get_native_module()
    fields = _make_sample_fields(n=32, seed=23)

    def _worker() -> float:
        etch = np.zeros_like(fields["h_m"])
        return float(
            native.accumulate_etching(
                etch,
                fields["h_m"],
                fields["tau_w_pa"],
                fields["c"],
                fields["t_film_k"],
                fields["x_m"],
                fields["y_m"],
                fields["wafer_mask"],
                0.05,
                2.0,
                2.0e-5,
                0.01,
                1.5,
                0.01,
                True,
                0.0,
                0.0,
                False,
                0.0,
                0.0,
                True,
                ARRHENIUS_B_ETCH_K,
                REF_TEMP_K,
            )
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _worker(), range(8)))

    assert all(r > 0.0 and np.isfinite(r) for r in results)
    assert all(abs(r - results[0]) < 1e-14 for r in results)


def test_etching_module_end_to_end_with_native_kernel() -> None:
    recipe = Recipe(
        name="native_etch_e2e",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=0.3,
                spin_params=SpinParams(mode="Simple", rpm=500.0),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.dhf(),
            )
        ],
    )
    cfg = SimConfig(
        grid_resolution=32,
        output_fps=20.0,
        keyframe_fps=10.0,
        etching_global_scale=2.0,
        etching_tau_s=0.3,
        etching_saturation_thickness_um=20.0,
        etching_shear_coeff=0.005,
        etching_impingement_bonus=1.5,
    )
    res = run_simulation(recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()], dt_macro_s=0.025)
    etch_res = res.module_outputs["etching"]
    assert isinstance(etch_res, EtchingResult)
    assert etch_res.mean_etch_amount > 0.0
    assert etch_res.max_etch_amount >= etch_res.mean_etch_amount
    assert np.all(np.isfinite(etch_res.final_etch_amount))
