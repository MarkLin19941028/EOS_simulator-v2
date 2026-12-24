"""Tests for AutoTuner v2 (DOE and Normalized Shape Calibration)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest

from eos_sim.calibration import (
    CalibrationDatasetEntry,
    CalibrationResult,
    TuningParameterSpec,
    compute_pre_radial_pct_profile,
    default_tuning_parameters,
    evaluate_radial_fit,
    fold_global_scale_into_config,
    parse_experimental_curve_csv,
    run_calibration,
    run_sensitivity_analysis,
    should_use_log_scale,
    solve_global_scale_factor,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.charging import ChargingModule
from eos_sim.physics.etching import EtchingModule
from eos_sim.physics.pre import PREModule
from eos_sim.physics.radial import RadialProfile
from eos_sim.physics.runner import run_simulation


def test_log_scale_detection_and_edge_exclusion_metrics() -> None:
    # Spans >= 2 orders of magnitude (100x) -> auto log=True
    assert should_use_log_scale(1e-6, 1e-4) is True
    assert should_use_log_scale(0.01, 1.0) is True
    # Spans < 2 orders of magnitude without meta hint -> False
    assert should_use_log_scale(1.0, 50.0) is False
    # Meta hint enables log scale when low > 0
    assert should_use_log_scale(1.0, 50.0, meta_log_scale=True) is True
    # Non-positive lower bound cannot use Optuna log=True
    assert should_use_log_scale(0.0, 100.0, meta_log_scale=True) is False
    assert should_use_log_scale(-1.0, 1.0, meta_log_scale=True) is False

    # Edge exclusion masks outer corrupt points before normalization and RMSE
    r_sim = np.array([10.0, 50.0, 100.0, 145.0, 149.0], dtype=np.float64)
    y_sim = np.array([2.0, 4.0, 6.0, 8.0, 8.2], dtype=np.float64)
    profile = RadialProfile(
        r_centers_mm=r_sim,
        mean=y_sim,
        std=np.zeros_like(y_sim),
        min=y_sim,
        max=y_sim,
        counts=np.ones(len(r_sim), dtype=np.int64),
    )

    # Experimental curve scaled 10x inside valid region, with extreme outlier at r=149 mm
    r_exp = np.array([10.0, 50.0, 100.0, 145.0, 149.0], dtype=np.float64)
    y_exp = np.array([20.0, 40.0, 60.0, 80.0, 999999.0], dtype=np.float64)

    eval_masked = evaluate_radial_fit(
        r_exp_mm=r_exp,
        y_exp_raw=y_exp,
        sim_profile=profile,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=4.0,  # excludes r > 146 mm
        normalization="mean",
        entry_name="edge_test",
        split="train",
        weight=1.0,
    )
    assert eval_masked.excluded_point_count == 1
    assert eval_masked.r_mm.tolist() == [10.0, 50.0, 100.0, 145.0]
    assert eval_masked.nrmse == pytest.approx(0.0, abs=1e-12)
    assert eval_masked.r2 == pytest.approx(1.0, abs=1e-12)

    # CSV parsing skips header and sorts by radius
    csv_text = "radius_mm,etch_au\n100,60\n10,20\n# comment\n50,40\n"
    parsed_r, parsed_y = parse_experimental_curve_csv(csv_text)
    assert parsed_r.tolist() == [10.0, 50.0, 100.0]
    assert parsed_y.tolist() == [20.0, 40.0, 60.0]


def _make_calibration_recipe(
    name: str = "cal_recipe",
    rpm: float = 400.0,
    fluid: FluidProperties | None = None,
) -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1200.0,
                total_duration_s=1.0,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=15.0, speed=40.0)],
                fluid=fluid if fluid is not None else FluidProperties.dhf(),
            )
        ],
    )


def test_single_recipe_normalized_shape_synthetic_recovery() -> None:
    recipe = _make_calibration_recipe("etch_single", rpm=400.0)
    machine = MachineConfig.eos()
    true_cfg = SimConfig(
        grid_resolution=36,
        etching_tau_s=0.08,
        etching_impingement_bonus=4.5,
    )
    true_res = run_simulation(
        recipe,
        machine,
        true_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    true_prof = true_res.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(true_prof.mean)
    r_exp = true_prof.r_centers_mm[valid]
    # Arbitrary 37.5x absolute unit scaling (e.g. Angstroms vs a.u.)
    y_exp = true_prof.mean[valid] * 37.5

    base_cfg = SimConfig(
        grid_resolution=36,
        etching_tau_s=1.2,
        etching_impingement_bonus=1.0,
    )
    entry = CalibrationDatasetEntry(
        name="etch_single",
        recipe=recipe,
        exp_radius_mm=r_exp,
        exp_values=y_exp,
        split="train",
        machine_config=machine,
    )
    params = [
        TuningParameterSpec("etching_tau_s", low=0.02, high=2.5),
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0),
    ]
    result = run_calibration(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_trials=12,
        n_workers=1,
        calibration_grid_resolution=36,
        dt_macro_s=0.1,
        seed=42,
    )

    assert result.normalization == "mean"
    assert result.n_trials_completed == 12
    assert result.best_train_nrmse < result.baseline_train_nrmse
    assert result.best_train_nrmse < 0.08
    assert result.train_evaluations[0].r2 > result.baseline_train_evaluations[0].r2

    applied = result.apply_to_config(SimConfig(grid_resolution=200))
    assert applied.grid_resolution == 200  # untuned setting preserved
    assert applied.etching_tau_s == pytest.approx(result.best_params["etching_tau_s"])
    assert applied.etching_impingement_bonus == pytest.approx(
        result.best_params["etching_impingement_bonus"]
    )


def test_multi_recipe_train_validation_recovery_and_edge_exclusion() -> None:
    machine = replace(
        MachineConfig.eos(),
        wafer=replace(MachineConfig.eos().wafer, edge_exclusion_mm=0.0),
    )
    train_recipe = _make_calibration_recipe("etch_300", rpm=300.0)
    val_recipe = _make_calibration_recipe("etch_800", rpm=800.0)

    true_cfg = SimConfig(
        grid_resolution=36,
        etching_tau_s=0.06,
        etching_impingement_bonus=5.0,
    )
    entries: list[CalibrationDatasetEntry] = []
    for name, rec, split, scale in (
        ("etch_300", train_recipe, "train", 12.0),
        ("etch_800", val_recipe, "validation", 12.0),
    ):
        sim = run_simulation(
            rec,
            machine,
            true_cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        prof = sim.module_outputs["etching"].radial_etch_amount
        valid = np.isfinite(prof.mean)
        r_pts = prof.r_centers_mm[valid].copy()
        y_pts = (prof.mean[valid] * scale).copy()
        # Inject gross outliers in edge-exclusion region (r > 145 mm)
        y_pts[r_pts > 145.0] = 1.0e6
        entries.append(
            CalibrationDatasetEntry(
                name=name,
                recipe=rec,
                exp_radius_mm=r_pts,
                exp_values=y_pts,
                split=split,  # type: ignore[arg-type]
                machine_config=machine,
            )
        )

    base_cfg = SimConfig(
        grid_resolution=36,
        etching_tau_s=1.8,
        etching_impingement_bonus=1.0,
    )
    result = run_calibration(
        entries,
        base_cfg,
        target="etching",
        parameters=[
            TuningParameterSpec("etching_tau_s", low=0.02, high=2.5),
            TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0),
        ],
        normalization="mean",
        edge_exclusion_mm=5.0,
        n_trials=12,
        n_workers=1,
        calibration_grid_resolution=36,
        dt_macro_s=0.1,
        seed=7,
    )

    assert len(result.train_evaluations) == 1
    assert len(result.validation_evaluations) == 1
    assert result.train_evaluations[0].excluded_point_count >= 1
    assert result.validation_evaluations[0].excluded_point_count >= 1
    assert result.best_train_nrmse < result.baseline_train_nrmse
    assert result.baseline_val_nrmse is not None
    assert result.best_val_nrmse is not None
    assert result.best_val_nrmse < result.baseline_val_nrmse
    assert result.best_val_nrmse < 0.08


def test_pre_calibration_fixed_seed_and_auto_log_scale() -> None:
    recipe = _make_calibration_recipe("pre_cal", rpm=600.0)
    machine = MachineConfig.eos()
    fixed_seed = 9876
    true_cfg = SimConfig(
        grid_resolution=36,
        pre_alpha=0.05,
        pre_beta=0.8,
        pre_defect_count=1200,
        pre_seed=fixed_seed,
    )
    true_sim = run_simulation(
        recipe,
        machine,
        true_cfg,
        modules=[PREModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    true_prof = compute_pre_radial_pct_profile(
        true_sim.module_outputs["pre"],
        wafer_radius_mm=150.0,
        interval_mm=true_cfg.report_interval_mm,
        edge_exclusion_mm=3.0,
    )
    valid = np.isfinite(true_prof.mean)

    entry = CalibrationDatasetEntry(
        name="pre_cal",
        recipe=recipe,
        exp_radius_mm=true_prof.r_centers_mm[valid],
        exp_values=true_prof.mean[valid],
        split="train",
        machine_config=machine,
    )
    base_cfg = SimConfig(
        grid_resolution=36,
        pre_alpha=1e-4,
        pre_beta=0.2,
        pre_defect_count=1200,
        pre_seed=111,  # overridden by explicit pre_seed below
    )
    result = run_calibration(
        [entry],
        base_cfg,
        target="pre",
        parameters=[
            TuningParameterSpec("pre_alpha", low=1e-6, high=1.0),
            TuningParameterSpec("pre_beta", low=0.0, high=2.0),
            TuningParameterSpec("pre_undercut_coeff", low=0.0, high=5.0),
        ],
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_trials=8,
        n_workers=1,
        calibration_grid_resolution=36,
        dt_macro_s=0.1,
        seed=13,
        pre_seed=fixed_seed,
    )

    assert result.used_pre_seed == fixed_seed
    assert result.best_config.pre_seed == fixed_seed
    spec_map = {s.name: s for s in result.resolved_parameters}
    assert spec_map["pre_alpha"].use_log_scale is True
    assert spec_map["pre_beta"].use_log_scale is False
    assert result.best_train_nrmse <= result.baseline_train_nrmse

    # Charging normalized defaults exclude pure global scale charging_efficiency
    chg_norm_names = [s.name for s in default_tuning_parameters("charging", normalization="mean")]
    assert "charging_efficiency" not in chg_norm_names
    chg_raw_names = [s.name for s in default_tuning_parameters("charging", normalization="none")]
    assert "charging_efficiency" in chg_raw_names

    # Re-evaluating best_config produces identical PRE% output (zero stochastic seed drift)
    re_eval = run_simulation(
        recipe,
        machine,
        result.best_config,
        modules=[PREModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    re_prof = compute_pre_radial_pct_profile(
        re_eval.module_outputs["pre"],
        wafer_radius_mm=150.0,
        interval_mm=result.best_config.report_interval_mm,
        edge_exclusion_mm=3.0,
    )
    re_fit = evaluate_radial_fit(
        entry.exp_radius_mm,
        entry.exp_values,
        re_prof,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="mean",
    )
    assert re_fit.nrmse == pytest.approx(result.best_train_nrmse, abs=1e-12)


def test_oat_sensitivity_and_multiprocess_optuna() -> None:
    recipe = _make_calibration_recipe("oat_mp", rpm=500.0)
    machine = MachineConfig.eos()
    true_cfg = SimConfig(
        grid_resolution=32,
        etching_tau_s=0.05,
        etching_impingement_bonus=4.0,
    )
    true_sim = run_simulation(
        recipe,
        machine,
        true_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = true_sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="oat_mp",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid] * 10.0,
        split="train",
        machine_config=machine,
    )

    base_cfg = SimConfig(grid_resolution=32, etching_tau_s=1.0, etching_impingement_bonus=1.5)
    params = [
        TuningParameterSpec("etching_tau_s", low=0.01, high=5.0),
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=10.0),
        TuningParameterSpec("etching_global_scale", low=1e-4, high=100.0),
    ]
    oat = run_sensitivity_analysis(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_workers=1,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
    )
    assert len(oat.items) == 3
    assert [item.rank for item in oat.items] == [1, 2, 3]
    # In normalized mode, pure global scale does not change normalized radial shape
    scale_item = next(item for item in oat.items if item.name == "etching_global_scale")
    assert scale_item.sensitivity_score == pytest.approx(0.0, abs=1e-10)
    assert oat.items[0].sensitivity_score > 0.0

    # Parallel Optuna workers via ProcessPoolExecutor
    mp_res = run_calibration(
        [entry],
        base_cfg,
        target="etching",
        parameters=params[:2],
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_trials=6,
        n_workers=2,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=99,
    )
    assert mp_res.n_workers == 2
    assert mp_res.n_trials_completed == 6
    assert len(mp_res.trial_history) == 6
    assert mp_res.best_train_nrmse <= mp_res.baseline_train_nrmse


def test_calibration_headless_no_gui_imports() -> None:
    import subprocess
    import sys

    code = (
        "import sys, eos_sim.calibration; "
        "bad = [m for m in ('tkinter', 'streamlit', 'matplotlib.pyplot') if m in sys.modules]; "
        "assert not bad, f'Unexpected GUI imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_global_scale_factor_solver_and_radial_fit() -> None:
    # 1. Exact K* across weighted positive curves
    r_grid = np.array([10.0, 50.0, 100.0, 140.0], dtype=np.float64)
    pred1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    pred2 = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float64)
    exp1 = pred1 * 5.0
    exp2 = pred2 * 5.0
    k_pos = solve_global_scale_factor([(exp1, pred1, 1.0), (exp2, pred2, 2.0)])
    assert k_pos == pytest.approx(5.0, rel=1e-12)

    # 2. Negative curves (e.g. KPFM charging potentials): both < 0 -> positive K*
    k_neg = solve_global_scale_factor([(-exp1, -pred1, 1.0), (-exp2, -pred2, 1.0)])
    assert k_neg == pytest.approx(5.0, rel=1e-12)

    # 3. Zero or opposite-sign predictions safely fall back to 1.0
    zeros = np.zeros_like(pred1)
    assert solve_global_scale_factor([(exp1, zeros, 1.0)]) == 1.0
    assert solve_global_scale_factor([(exp1, -pred1, 1.0)]) == 1.0

    # 4. evaluate_radial_fit with normalization="global_scale" and shared K*
    prof1 = RadialProfile(
        r_centers_mm=r_grid,
        mean=pred1,
        std=np.zeros_like(pred1),
        min=pred1,
        max=pred1,
        counts=np.ones(len(r_grid), dtype=np.int64),
    )
    prof2 = RadialProfile(
        r_centers_mm=r_grid,
        mean=pred2,
        std=np.zeros_like(pred2),
        min=pred2,
        max=pred2,
        counts=np.ones(len(r_grid), dtype=np.int64),
    )
    fit1 = evaluate_radial_fit(
        r_grid,
        exp1,
        prof1,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="global_scale",
        scale_factor=k_pos,
    )
    assert fit1.exp_eval.tolist() == pytest.approx(exp1.tolist())
    assert fit1.pred_eval.tolist() == pytest.approx(exp1.tolist())
    assert fit1.nrmse == pytest.approx(0.0, abs=1e-12)
    assert fit1.r2 == pytest.approx(1.0, abs=1e-12)

    # Cross-recipe ratio mismatch: curve 2 scaled by 10x instead of 5x cannot both be zero-error
    exp2_mismatch = pred2 * 10.0
    k_mix = solve_global_scale_factor([(exp1, pred1, 1.0), (exp2_mismatch, pred2, 1.0)])
    fit_mismatch_1 = evaluate_radial_fit(
        r_grid,
        exp1,
        prof1,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="global_scale",
        scale_factor=k_mix,
    )
    fit_mismatch_2 = evaluate_radial_fit(
        r_grid,
        exp2_mismatch,
        prof2,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="global_scale",
        scale_factor=k_mix,
    )
    assert fit_mismatch_1.nrmse > 0.1
    assert fit_mismatch_2.nrmse > 0.1


def test_default_tuning_parameters_identifiability() -> None:
    # PRE: pre_defect_cali is removed alongside pre_alpha/pre_beta across all modes
    for mode in ("global_scale", "mean", "minmax", "none"):
        pre_names = [s.name for s in default_tuning_parameters("pre", normalization=mode)]  # type: ignore[arg-type]
        assert "pre_defect_cali" not in pre_names
        assert {"pre_alpha", "pre_beta", "pre_redep_coeff", "pre_undercut_coeff"}.issubset(
            pre_names
        )

    # Default normalization for default_tuning_parameters("pre") includes active PRE knobs
    assert "pre_alpha" in [s.name for s in default_tuning_parameters("pre")]

    # Etching & Charging: pure global scale excluded for normalized/global_scale, included for none
    for mode in ("global_scale", "mean", "minmax"):
        etch_names = [s.name for s in default_tuning_parameters("etching", normalization=mode)]  # type: ignore[arg-type]
        assert "etching_global_scale" not in etch_names
        chg_names = [s.name for s in default_tuning_parameters("charging", normalization=mode)]  # type: ignore[arg-type]
        assert "charging_efficiency" not in chg_names
        assert "charging_interfacial_relax_coeff" in chg_names

    assert "etching_global_scale" in [
        s.name for s in default_tuning_parameters("etching", normalization="none")
    ]
    assert "charging_efficiency" in [
        s.name for s in default_tuning_parameters("charging", normalization="none")
    ]


def test_multi_rpm_charging_global_scale_recovery_and_efficiency_fold() -> None:
    machine = MachineConfig.eos()
    train_low = _make_calibration_recipe("chg_300", rpm=300.0, fluid=FluidProperties.diw())
    train_high = _make_calibration_recipe("chg_1000", rpm=1000.0, fluid=FluidProperties.diw())
    val_mid = _make_calibration_recipe("chg_650", rpm=650.0, fluid=FluidProperties.diw())

    true_cfg = SimConfig(
        grid_resolution=32,
        charging_interfacial_relax_coeff=1.0e-3,
        charging_efficiency=5.0e-4,  # 5x larger than base 1.0e-4 -> K* = 5.0
    )
    entries: list[CalibrationDatasetEntry] = []
    for name, rec, split in (
        ("chg_300", train_low, "train"),
        ("chg_1000", train_high, "train"),
        ("chg_650", val_mid, "validation"),
    ):
        sim = run_simulation(
            rec,
            machine,
            true_cfg,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        prof = sim.module_outputs["charging"].radial_surface_potential_v
        valid = np.isfinite(prof.mean)
        entries.append(
            CalibrationDatasetEntry(
                name=name,
                recipe=rec,
                exp_radius_mm=prof.r_centers_mm[valid],
                exp_values=prof.mean[valid],
                split=split,  # type: ignore[arg-type]
                machine_config=machine,
            )
        )

    base_cfg = SimConfig(
        grid_resolution=32,
        charging_interfacial_relax_coeff=1.0e-4,
        charging_efficiency=1.0e-4,
    )
    result = run_calibration(
        entries,
        base_cfg,
        target="charging",
        parameters=[
            TuningParameterSpec(
                "charging_interfacial_relax_coeff", low=1.0e-5, high=1.0e-1, log_scale=True
            )
        ],
        normalization="global_scale",
        edge_exclusion_mm=3.0,
        n_trials=12,
        n_workers=1,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=42,
    )

    assert result.normalization == "global_scale"
    assert result.global_scale_factor is not None
    assert result.global_scale_factor == pytest.approx(5.0, rel=0.15)
    assert result.best_params["charging_interfacial_relax_coeff"] == pytest.approx(
        1.0e-3, rel=0.25
    )
    assert result.best_config.charging_efficiency == pytest.approx(5.0e-4, rel=0.15)
    assert result.best_train_nrmse < 0.05
    assert result.best_val_nrmse is not None and result.best_val_nrmse < 0.05

    # Re-simulating with best_config matches raw experimental curves directly (normalization="none")
    for entry in entries:
        re_sim = run_simulation(
            entry.recipe,
            machine,
            result.best_config,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        re_fit = evaluate_radial_fit(
            entry.exp_radius_mm,
            entry.exp_values,
            re_sim.module_outputs["charging"].radial_surface_potential_v,
            wafer_radius_mm=150.0,
            edge_exclusion_mm=3.0,
            normalization="none",
        )
        assert re_fit.nrmse < 0.05

    # apply_to_config is idempotent and preserves untuned grid_resolution
    applied_1 = result.apply_to_config(SimConfig(grid_resolution=150))
    applied_2 = result.apply_to_config(applied_1)
    assert applied_1.grid_resolution == 150
    assert applied_1.charging_efficiency == pytest.approx(result.best_config.charging_efficiency)
    assert applied_2.charging_efficiency == pytest.approx(applied_1.charging_efficiency)


def test_etching_global_scale_analytical_fold() -> None:
    machine = MachineConfig.eos()
    rec_low = _make_calibration_recipe("etch_300", rpm=300.0)
    rec_high = _make_calibration_recipe("etch_800", rpm=800.0)

    true_cfg = SimConfig(
        grid_resolution=32,
        etching_tau_s=0.08,
        etching_global_scale=12.5,
    )
    entries: list[CalibrationDatasetEntry] = []
    for name, rec in (("etch_300", rec_low), ("etch_800", rec_high)):
        sim = run_simulation(
            rec,
            machine,
            true_cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        prof = sim.module_outputs["etching"].radial_etch_amount
        valid = np.isfinite(prof.mean)
        entries.append(
            CalibrationDatasetEntry(
                name=name,
                recipe=rec,
                exp_radius_mm=prof.r_centers_mm[valid],
                exp_values=prof.mean[valid],
                split="train",
                machine_config=machine,
            )
        )

    base_cfg = SimConfig(
        grid_resolution=32,
        etching_tau_s=1.0,
        etching_global_scale=1.0,
    )
    result = run_calibration(
        entries,
        base_cfg,
        target="etching",
        parameters=[TuningParameterSpec("etching_tau_s", low=0.02, high=2.5)],
        normalization="global_scale",
        edge_exclusion_mm=3.0,
        n_trials=24,
        n_workers=1,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=42,
    )

    assert result.global_scale_factor is not None
    assert result.global_scale_factor == pytest.approx(12.5, rel=0.15)
    assert result.best_config.etching_global_scale == pytest.approx(12.5, rel=0.15)
    assert result.best_train_nrmse < 0.08

    re_sim = run_simulation(
        rec_low,
        machine,
        result.best_config,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    re_fit = evaluate_radial_fit(
        entries[0].exp_radius_mm,
        entries[0].exp_values,
        re_sim.module_outputs["etching"].radial_etch_amount,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="none",
    )
    assert re_fit.nrmse < 0.08


@pytest.mark.parametrize("bad_weight", [0.0, -1.0, float("nan"), float("inf")])
def test_solve_global_scale_factor_invalid_weight_edge_cases(bad_weight: float) -> None:
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    with pytest.raises(ValueError, match="weight"):
        solve_global_scale_factor([(arr, arr, bad_weight)])


@pytest.mark.parametrize(
    ("exp_arr", "pred_arr"),
    [
        (np.array([], dtype=np.float64), np.array([], dtype=np.float64)),
        (np.ones((2, 2), dtype=np.float64), np.ones((2, 2), dtype=np.float64)),
        (np.array([1.0], dtype=np.float64), np.array([1.0, 2.0, 3.0], dtype=np.float64)),
    ],
)
def test_solve_global_scale_factor_invalid_shape_edge_cases(
    exp_arr: np.ndarray, pred_arr: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        solve_global_scale_factor([(exp_arr, pred_arr, 1.0)])


def test_solve_global_scale_factor_edge_cases() -> None:
    # Empty pairs falls back to 1.0
    assert solve_global_scale_factor([]) == 1.0

    # Small-magnitude predictions (|pred| ~ 1e-7 -> pred^2 ~ 1e-14 < 1e-12) still solve K*
    small_pred = np.array([1.0e-7, 2.0e-7, 3.0e-7], dtype=np.float64)
    assert solve_global_scale_factor([(small_pred * 5.0, small_pred, 1.0)]) == pytest.approx(
        5.0, rel=1e-9
    )

    # Very small positive true scale (1e-14) still solves K* instead of falling back to 1.0
    large_pred = np.array([1.0e8, 2.0e8], dtype=np.float64)
    assert solve_global_scale_factor([(large_pred * 1.0e-14, large_pred, 1.0)]) == pytest.approx(
        1.0e-14, rel=1e-9
    )

    # Mixed finite / non-finite points filter cleanly; all non-finite falls back to 1.0
    exp_mixed = np.array([5.0, float("nan"), 15.0, float("inf")], dtype=np.float64)
    pred_mixed = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    assert solve_global_scale_factor([(exp_mixed, pred_mixed, 1.0)]) == pytest.approx(5.0, rel=1e-9)

    all_nan = np.array([float("nan"), float("nan")], dtype=np.float64)
    assert solve_global_scale_factor([(all_nan, np.array([1.0, 2.0]), 1.0)]) == 1.0


@pytest.mark.parametrize("bad_scale", [0.0, -2.0, float("nan"), float("inf")])
def test_evaluate_radial_fit_global_scale_invalid_scale_edge_cases(bad_scale: float) -> None:
    r_grid = np.array([10.0, 50.0, 100.0, 140.0], dtype=np.float64)
    pred = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    prof = RadialProfile(
        r_centers_mm=r_grid,
        mean=pred,
        std=np.zeros_like(pred),
        min=pred,
        max=pred,
        counts=np.ones(len(r_grid), dtype=np.int64),
    )
    with pytest.raises(ValueError, match="scale_factor"):
        evaluate_radial_fit(
            r_grid,
            pred * 3.0,
            prof,
            wafer_radius_mm=150.0,
            edge_exclusion_mm=3.0,
            normalization="global_scale",
            scale_factor=bad_scale,
        )


def test_evaluate_radial_fit_global_scale_edge_cases() -> None:
    r_grid = np.array([10.0, 50.0, 100.0, 140.0], dtype=np.float64)
    pred = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    prof = RadialProfile(
        r_centers_mm=r_grid,
        mean=pred,
        std=np.zeros_like(pred),
        min=pred,
        max=pred,
        counts=np.ones(len(r_grid), dtype=np.int64),
    )
    fit = evaluate_radial_fit(
        r_grid,
        pred * 4.0,
        prof,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="global_scale",
        scale_factor=None,
    )
    assert fit.nrmse == pytest.approx(0.0, abs=1e-12)
    assert fit.pred_eval.tolist() == pytest.approx((pred * 4.0).tolist())


@pytest.mark.parametrize("invalid_k", [None, 0.0, -1.5, float("nan"), float("inf")])
def test_fold_global_scale_invalid_k_edge_cases(invalid_k: float | None) -> None:
    cfg = SimConfig(etching_global_scale=2.5, charging_efficiency=1.0e-4)
    assert fold_global_scale_into_config(cfg, "etching", invalid_k) == cfg
    assert fold_global_scale_into_config(cfg, "charging", invalid_k) == cfg


def test_fold_global_scale_and_apply_to_config_edge_cases() -> None:
    cfg = SimConfig(etching_global_scale=2.5, charging_efficiency=1.0e-4)
    # PRE target has no global scale parameter to fold
    assert fold_global_scale_into_config(cfg, "pre", 3.0) == cfg

    # CalibrationResult.apply_to_config does not overwrite scale params under mean/none
    for mode in ("mean", "none"):
        result = CalibrationResult(
            target="charging",
            normalization=mode,  # type: ignore[arg-type]
            edge_exclusion_mm=3.0,
            used_pre_seed=None,
            resolved_parameters=(),
            baseline_params={"charging_interfacial_relax_coeff": 1.0e-4},
            best_params={"charging_interfacial_relax_coeff": 2.0e-4},
            best_config=SimConfig(
                charging_interfacial_relax_coeff=2.0e-4, charging_efficiency=2.0e-4
            ),
            baseline_train_nrmse=0.5,
            best_train_nrmse=0.1,
            baseline_val_nrmse=None,
            best_val_nrmse=None,
            train_evaluations=(),
            validation_evaluations=(),
            baseline_train_evaluations=(),
            baseline_validation_evaluations=(),
            trial_history=(),
            n_trials_completed=1,
            n_workers=1,
            global_scale_factor=2.0,
        )
        applied = result.apply_to_config(SimConfig(charging_efficiency=1.0e-4))
        assert applied.charging_efficiency == pytest.approx(1.0e-4)
        assert applied.charging_interfacial_relax_coeff == pytest.approx(2.0e-4)


def test_default_tuning_parameters_edge_cases() -> None:
    for mode in ("global_scale", "mean", "minmax"):
        chg_names = [s.name for s in default_tuning_parameters("charging", normalization=mode)]  # type: ignore[arg-type]
        assert "charging_efficiency" not in chg_names

    raw_names = [s.name for s in default_tuning_parameters("charging", normalization="none")]
    assert "charging_efficiency" in raw_names

    with pytest.raises(ValueError, match="Unsupported normalization mode"):
        default_tuning_parameters("charging", normalization="invalid")  # type: ignore[arg-type]


def test_spatial_weighting_area_vs_uniform_in_evaluate_radial_fit_and_k_star() -> None:
    from eos_sim.calibration import compute_spatial_weights

    radii = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    w_area = compute_spatial_weights(radii, mode="area")
    w_unif = compute_spatial_weights(radii, mode="uniform")
    assert w_area.tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4], rel=1e-12)
    assert w_unif.tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25], rel=1e-12)

    # r=0 should get positive non-NaN weight and still sum to 1
    w_zero = compute_spatial_weights(np.array([0.0, 10.0, 20.0], dtype=np.float64), mode="area")
    assert np.all(np.isfinite(w_zero))
    assert float(np.sum(w_zero)) == pytest.approx(1.0, abs=1e-12)
    assert w_zero[0] > 0.0
    assert w_zero[2] > w_zero[1] > w_zero[0]

    with pytest.raises(ValueError, match="Unsupported spatial weighting"):
        compute_spatial_weights(radii, mode="invalid")  # type: ignore[arg-type]

    # Compare inner-error vs outer-error under area vs uniform weighting
    r_grid = np.array([10.0, 50.0, 100.0, 140.0], dtype=np.float64)
    y_exp = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    y_inner_err = np.array([14.0, 10.0, 10.0, 10.0], dtype=np.float64)
    y_outer_err = np.array([10.0, 10.0, 10.0, 14.0], dtype=np.float64)

    def _make_prof(vals: np.ndarray) -> RadialProfile:
        return RadialProfile(
            r_centers_mm=r_grid,
            mean=vals,
            std=np.zeros_like(vals),
            min=vals,
            max=vals,
            counts=np.ones(len(r_grid), dtype=np.int64),
        )

    ev_inner_area = evaluate_radial_fit(
        r_grid, y_exp, _make_prof(y_inner_err), 150.0, 3.0, "none", spatial_weighting="area"
    )
    ev_outer_area = evaluate_radial_fit(
        r_grid, y_exp, _make_prof(y_outer_err), 150.0, 3.0, "none", spatial_weighting="area"
    )
    ev_inner_unif = evaluate_radial_fit(
        r_grid, y_exp, _make_prof(y_inner_err), 150.0, 3.0, "none", spatial_weighting="uniform"
    )
    ev_outer_unif = evaluate_radial_fit(
        r_grid, y_exp, _make_prof(y_outer_err), 150.0, 3.0, "none", spatial_weighting="uniform"
    )
    assert ev_outer_area.rmse > ev_inner_area.rmse
    assert ev_outer_unif.rmse == pytest.approx(ev_inner_unif.rmse, rel=1e-12)

    # solve_global_scale_factor with area weights emphasizes outer radii
    pred = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    exp = np.array([2.0, 2.0, 2.0, 10.0], dtype=np.float64)
    sw = compute_spatial_weights(r_grid, mode="area")
    k_area = solve_global_scale_factor([(exp, pred, 1.0)], spatial_weights=[sw])
    k_unif = solve_global_scale_factor([(exp, pred, 1.0)])
    assert k_unif == pytest.approx(4.0, rel=1e-12)
    assert k_area == pytest.approx(float(np.sum(sw * exp)), rel=1e-12)
    assert k_area > k_unif


def test_engineering_diagnostics_wiwnu_zones_and_boundary_warnings() -> None:
    from eos_sim.calibration import ResolvedParameterSpec, detect_boundary_hits

    # WIWNU% = (max - min) / (2 * |mean|) * 100
    # Zones on wafer_radius=150, edge_exclusion=3 -> valid_r=147 -> thirds at 49 mm and 98 mm
    r_grid = np.array([10.0, 30.0, 60.0, 80.0, 110.0, 130.0], dtype=np.float64)
    y_exp = np.array([8.0, 10.0, 10.0, 10.0, 10.0, 12.0], dtype=np.float64)  # mean=10, range=4 -> WIWNU=20%
    y_pred = np.array([10.0, 12.0, 10.0, 10.0, 8.0, 10.0], dtype=np.float64)  # mean=10, range=4 -> WIWNU=20%
    prof = RadialProfile(
        r_centers_mm=r_grid,
        mean=y_pred,
        std=np.zeros_like(y_pred),
        min=y_pred,
        max=y_pred,
        counts=np.ones(len(r_grid), dtype=np.int64),
    )
    ev = evaluate_radial_fit(
        r_grid,
        y_exp,
        prof,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=3.0,
        normalization="none",
        spatial_weighting="uniform",
    )
    assert ev.spatial_weighting == "uniform"
    assert ev.exp_wiwnu_pct == pytest.approx(20.0, rel=1e-12)
    assert ev.pred_wiwnu_pct == pytest.approx(20.0, rel=1e-12)
    assert ev.wiwnu_delta_pct == pytest.approx(0.0, abs=1e-12)

    assert len(ev.zone_metrics) == 3
    z_map = {z.zone: z for z in ev.zone_metrics}
    assert z_map["center"].point_count == 2
    assert z_map["center"].mean_bias == pytest.approx(2.0, rel=1e-12)
    assert z_map["mid"].point_count == 2
    assert z_map["mid"].nrmse == pytest.approx(0.0, abs=1e-12)
    assert z_map["mid"].mean_bias == pytest.approx(0.0, abs=1e-12)
    assert z_map["edge"].point_count == 2
    assert z_map["edge"].mean_bias == pytest.approx(-2.0, rel=1e-12)

    # Boundary-hitting parameter detection (linear & log)
    specs = (
        ResolvedParameterSpec("a_lin_low", "A", "-", "float", 0.0, 10.0, False, 5.0),
        ResolvedParameterSpec("b_lin_high", "B", "-", "float", 0.0, 10.0, False, 5.0),
        ResolvedParameterSpec("c_log_low", "C", "-", "float", 1.0, 1000.0, True, 10.0),
        ResolvedParameterSpec("d_interior", "D", "-", "float", 0.0, 10.0, False, 5.0),
    )
    warnings = detect_boundary_hits(
        specs,
        {
            "a_lin_low": 0.1,      # 1% from low -> flag
            "b_lin_high": 9.9,     # 1% from high -> flag
            "c_log_low": 1.05,     # log10(1.05)/3 = 0.007 < 0.02 -> flag
            "d_interior": 5.0,     # 50% -> do not flag
        },
        tolerance_frac=0.02,
    )
    flagged = {w.parameter_name: w for w in warnings}
    assert set(flagged.keys()) == {"a_lin_low", "b_lin_high", "c_log_low"}
    assert flagged["a_lin_low"].bound_side == "low"
    assert flagged["b_lin_high"].bound_side == "high"
    assert flagged["c_log_low"].bound_side == "low"


def test_cli_calibrate_report_includes_spatial_weighting_and_diagnostics(tmp_path) -> None:
    import json
    from eos_sim.cli import main as cli_main
    from eos_sim.core.recipe_io import save_recipe_json

    recipe = _make_calibration_recipe("cli_diag_rec", rpm=400.0)
    rec_path = tmp_path / "rec.json"
    save_recipe_json(rec_path, recipe)

    true_cfg = SimConfig(grid_resolution=28, etching_tau_s=0.08, etching_impingement_bonus=4.0)
    sim = run_simulation(
        recipe,
        MachineConfig.eos(),
        true_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    csv_lines = ["radius_mm,value"] + [
        f"{r},{v}" for r, v in zip(prof.r_centers_mm[valid], prof.mean[valid])
    ]
    csv_path = tmp_path / "exp.csv"
    csv_path.write_text("\n".join(csv_lines), encoding="utf-8")
    report_path = tmp_path / "report.json"

    rc = cli_main(
        [
            "calibrate",
            "--recipe",
            str(rec_path),
            "--exp-csv",
            str(csv_path),
            "--target",
            "etching",
            "--normalization",
            "global_scale",
            "--spatial-weighting",
            "area",
            "--params",
            "etching_impingement_bonus",
            "--trials",
            "2",
            "--workers",
            "1",
            "--grid",
            "28",
            "--output-report",
            str(report_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["spatial_weighting"] == "area"
    assert "boundary_warnings" in report
    assert len(report["train_diagnostics"]) == 1
    diag = report["train_diagnostics"][0]
    assert "exp_wiwnu_pct" in diag
    assert "pred_wiwnu_pct" in diag
    assert [z["zone"] for z in diag["zone_metrics"]] == ["center", "mid", "edge"]


def test_downstream_only_parameter_detection() -> None:
    from eos_sim.calibration import is_downstream_only_parameter_set

    assert is_downstream_only_parameter_set(
        [
            TuningParameterSpec("etching_impingement_bonus"),
            TuningParameterSpec("etching_shear_coeff"),
            TuningParameterSpec("etching_saturation_thickness_um"),
        ]
    ) is True
    assert is_downstream_only_parameter_set(default_tuning_parameters("pre")) is True
    assert is_downstream_only_parameter_set(default_tuning_parameters("charging")) is True

    # etching_tau_s couples into ContinuumFilmSolver -> not downstream-only
    assert is_downstream_only_parameter_set([TuningParameterSpec("etching_tau_s")]) is False
    assert (
        is_downstream_only_parameter_set(default_tuning_parameters("etching")) is False
    )

    # Upstream Thin Film parameters -> not downstream-only
    assert (
        is_downstream_only_parameter_set(
            [
                TuningParameterSpec("nozzle_impact_radius_mm"),
                TuningParameterSpec("pre_alpha"),
            ]
        )
        is False
    )
    assert is_downstream_only_parameter_set([]) is False


def test_downstream_cached_calibration_matches_uncached_parity() -> None:
    recipe = _make_calibration_recipe("cache_parity", rpm=400.0)
    machine = MachineConfig.eos()
    true_cfg = SimConfig(
        grid_resolution=32,
        etching_tau_s=0.08,
        etching_impingement_bonus=4.2,
        etching_shear_coeff=0.03,
    )
    true_res = run_simulation(
        recipe,
        machine,
        true_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = true_res.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="cache_parity",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid] * 2.5,
        split="train",
        machine_config=machine,
    )
    params = [
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0),
        TuningParameterSpec("etching_shear_coeff", low=0.005, high=0.1),
    ]
    base_cfg = SimConfig(grid_resolution=32, etching_tau_s=0.08)

    res_cached = run_calibration(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="global_scale",
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=17,
        use_liquid_cache=True,
    )
    res_uncached = run_calibration(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="global_scale",
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=17,
        use_liquid_cache=False,
    )

    assert res_cached.used_liquid_cache is True
    assert res_uncached.used_liquid_cache is False
    assert res_cached.best_train_nrmse == pytest.approx(
        res_uncached.best_train_nrmse, rel=2e-2, abs=1e-2
    )
    assert np.allclose(
        res_cached.train_evaluations[0].pred_raw,
        res_uncached.train_evaluations[0].pred_raw,
        rtol=5e-3,
        atol=1e-4,
    )

    sens_cached = run_sensitivity_analysis(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        use_liquid_cache=True,
    )
    assert sens_cached.used_liquid_cache is True


def test_etching_tau_s_bypasses_downstream_liquid_cache() -> None:
    recipe = _make_calibration_recipe("tau_bypass", rpm=400.0)
    machine = MachineConfig.eos()
    true_cfg = SimConfig(grid_resolution=28, etching_tau_s=0.08)
    sim = run_simulation(
        recipe,
        machine,
        true_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="tau_bypass",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=machine,
    )
    res = run_calibration(
        [entry],
        SimConfig(grid_resolution=28),
        target="etching",
        parameters=[TuningParameterSpec("etching_tau_s", low=0.04, high=0.2)],
        n_trials=2,
        n_workers=1,
        calibration_grid_resolution=28,
        dt_macro_s=0.1,
        use_liquid_cache=True,
    )
    assert res.used_liquid_cache is False


def test_multiworker_cached_calibration_completes_without_race_conditions() -> None:
    machine = MachineConfig.eos()
    r_train = _make_calibration_recipe("mw_train", rpm=300.0)
    r_val = _make_calibration_recipe("mw_val", rpm=600.0)
    true_cfg = SimConfig(
        grid_resolution=28,
        charging_interfacial_relax_coeff=5.0e-4,
        surface_diffusion_coeff=0.2,
    )

    def _make_entry(rec: Recipe, split: str) -> CalibrationDatasetEntry:
        sim = run_simulation(
            rec,
            machine,
            true_cfg,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        prof = sim.module_outputs["charging"].radial_surface_potential_v
        valid = np.isfinite(prof.mean)
        return CalibrationDatasetEntry(
            name=rec.name,
            recipe=rec,
            exp_radius_mm=prof.r_centers_mm[valid],
            exp_values=prof.mean[valid],
            split=split,  # type: ignore[arg-type]
            machine_config=machine,
        )

    dataset = [_make_entry(r_train, "train"), _make_entry(r_val, "validation")]
    res = run_calibration(
        dataset,
        SimConfig(grid_resolution=28),
        target="charging",
        parameters=[
            TuningParameterSpec("charging_interfacial_relax_coeff", low=1e-6, high=1e-2),
            TuningParameterSpec("surface_diffusion_coeff", low=0.05, high=1.0),
        ],
        normalization="global_scale",
        n_trials=4,
        n_workers=2,
        calibration_grid_resolution=28,
        dt_macro_s=0.1,
        seed=11,
        use_liquid_cache=True,
    )
    assert res.used_liquid_cache is True
    assert res.n_trials_completed == 4
    assert res.best_val_nrmse is not None


@pytest.mark.parametrize("bad_dt", [0.0, -0.05, float("nan"), float("inf")])
def test_liquid_cache_rejects_non_positive_or_non_finite_dt_macro(
    bad_dt: float, tmp_path
) -> None:
    from eos_sim.physics.liquid_cache import LiquidTrajectoryCache

    recipe = _make_calibration_recipe("bad_dt", rpm=300.0)
    cache = LiquidTrajectoryCache(max_entries=2, cache_dir=tmp_path)
    try:
        with pytest.raises(ValueError, match="dt_macro_s"):
            cache.get_or_compute(
                recipe,
                MachineConfig.eos(),
                SimConfig(grid_resolution=24),
                grid_resolution=24,
                dt_macro_s=bad_dt,
            )
    finally:
        cache.clear()


def test_liquid_cache_record_keyframes_false_and_atexit_unregister() -> None:
    import atexit
    from eos_sim.physics.liquid_cache import LiquidTrajectoryCache

    recipe = _make_calibration_recipe("no_kf", rpm=300.0)
    cache = LiquidTrajectoryCache(max_entries=2)
    try:
        traj = cache.get_or_compute(
            recipe,
            MachineConfig.eos(),
            SimConfig(grid_resolution=24),
            grid_resolution=24,
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        assert traj is not None
        assert traj.keyframes == ()
    finally:
        cache.clear()
        # Re-registering or checking unregister behavior: calling unregister again is a no-op,
        # and atexit._ncallbacks() should not retain cache.clear.
        assert not cache.cache_dir.exists()
        atexit.unregister(cache.clear)


def test_compute_spatial_weights_duplicate_radii_splits_annular_weight() -> None:
    from eos_sim.calibration import compute_spatial_weights

    r_dup = np.array([10.0, 10.0, 20.0, 30.0], dtype=np.float64)
    w_dup = compute_spatial_weights(r_dup, mode="area")
    w_uniq = compute_spatial_weights(np.array([10.0, 20.0, 30.0], dtype=np.float64), mode="area")
    assert float(np.sum(w_dup)) == pytest.approx(1.0, abs=1e-12)
    assert w_dup[0] > 0.0
    assert w_dup[0] == pytest.approx(w_dup[1], rel=1e-12)
    assert w_dup[0] + w_dup[1] == pytest.approx(w_uniq[0], rel=1e-12)

    w_all_same = compute_spatial_weights(np.array([25.0, 25.0, 25.0], dtype=np.float64), mode="area")
    assert w_all_same.tolist() == pytest.approx([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], rel=1e-12)


def test_mean_profile_shift_respects_spatial_weighting() -> None:
    from eos_sim.calibration.engine import _mean_profile_shift
    from eos_sim.calibration.models import EntryCalibrationEvaluation

    r_mm = np.array([10.0, 50.0, 100.0, 140.0], dtype=np.float64)
    base_pred = np.zeros_like(r_mm)
    inner_shift = np.array([4.0, 0.0, 0.0, 0.0], dtype=np.float64)
    outer_shift = np.array([0.0, 0.0, 0.0, 4.0], dtype=np.float64)

    def _ev(pred: np.ndarray, sw_mode: str) -> EntryCalibrationEvaluation:
        return EntryCalibrationEvaluation(
            entry_name="e",
            split="train",
            weight=1.0,
            r_mm=r_mm,
            exp_raw=base_pred,
            pred_raw=pred,
            exp_eval=base_pred,
            pred_eval=pred,
            residuals=pred,
            rmse=0.0,
            nrmse=0.0,
            mae=0.0,
            r2=1.0,
            excluded_point_count=0,
            spatial_weighting=sw_mode,  # type: ignore[arg-type]
        )

    s_inner_area = _mean_profile_shift([_ev(inner_shift, "area")], [_ev(base_pred, "area")])
    s_outer_area = _mean_profile_shift([_ev(outer_shift, "area")], [_ev(base_pred, "area")])
    s_inner_unif = _mean_profile_shift([_ev(inner_shift, "uniform")], [_ev(base_pred, "uniform")])
    s_outer_unif = _mean_profile_shift([_ev(outer_shift, "uniform")], [_ev(base_pred, "uniform")])

    assert s_outer_area > s_inner_area
    assert s_outer_unif == pytest.approx(s_inner_unif, rel=1e-12)


def test_bin_count_weighting_suppresses_center_pre_step_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eos_sim.calibration import apply_bin_count_weighting
    import eos_sim.calibration.engine as cal_engine

    r_grid = np.array([1.0, 50.0, 100.0, 140.0], dtype=np.float64)
    y_exp = np.array([80.0, 80.0, 80.0, 80.0], dtype=np.float64)

    # Uniform counts -> weights remain unchanged
    prof_uniform = RadialProfile(
        r_centers_mm=r_grid,
        mean=y_exp.copy(),
        std=np.zeros_like(y_exp),
        min=y_exp.copy(),
        max=y_exp.copy(),
        counts=np.array([50, 50, 50, 50], dtype=np.int64),
    )
    base_w = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    w_unif = apply_bin_count_weighting(base_w, r_grid, prof_uniform)
    assert w_unif == pytest.approx(base_w, rel=1e-12)

    # Low sample count in center bin (1 vs 100) drastically reduces center bin weight
    prof_a = RadialProfile(
        r_centers_mm=r_grid,
        mean=np.array([0.0, 80.0, 80.0, 80.0], dtype=np.float64),
        std=np.zeros_like(y_exp),
        min=np.zeros_like(y_exp),
        max=np.zeros_like(y_exp),
        counts=np.array([1, 100, 100, 100], dtype=np.int64),
    )
    prof_b = RadialProfile(
        r_centers_mm=r_grid,
        mean=np.array([100.0, 80.0, 80.0, 80.0], dtype=np.float64),
        std=np.zeros_like(y_exp),
        min=np.zeros_like(y_exp),
        max=np.zeros_like(y_exp),
        counts=np.array([1, 100, 100, 100], dtype=np.int64),
    )
    w_low_center = apply_bin_count_weighting(base_w, r_grid, prof_a)
    assert w_low_center[0] < 0.01
    assert float(np.sum(w_low_center)) == pytest.approx(1.0, abs=1e-12)

    # Under spatial_weighting="area", saturating reliability avoids r^2 double area weighting
    from eos_sim.calibration import compute_spatial_weights

    w_area = compute_spatial_weights(r_grid, mode="area")
    w_area_unif_counts = apply_bin_count_weighting(
        w_area, r_grid, prof_uniform, spatial_weighting="area"
    )
    assert w_area_unif_counts == pytest.approx(w_area, rel=1e-12)

    prof_linear_counts = RadialProfile(
        r_centers_mm=r_grid,
        mean=y_exp.copy(),
        std=np.zeros_like(y_exp),
        min=y_exp.copy(),
        max=y_exp.copy(),
        counts=np.array([1, 50, 100, 140], dtype=np.int64),
    )
    w_area_bc = apply_bin_count_weighting(
        w_area, r_grid, prof_linear_counts, spatial_weighting="area"
    )
    assert float(np.sum(w_area_bc)) == pytest.approx(1.0, abs=1e-12)
    assert w_area_bc[0] < w_area[0] * 0.25
    assert (w_area_bc[3] / w_area_bc[1]) < 1.3 * (w_area[3] / w_area[1])

    ev_a_weighted = evaluate_radial_fit(
        r_grid,
        y_exp,
        prof_a,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=0.0,
        normalization="none",
        spatial_weighting="uniform",
        bin_count_weighting=True,
    )
    ev_a_unweighted = evaluate_radial_fit(
        r_grid,
        y_exp,
        prof_a,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=0.0,
        normalization="none",
        spatial_weighting="uniform",
        bin_count_weighting=False,
    )
    ev_b_weighted = evaluate_radial_fit(
        r_grid,
        y_exp,
        prof_b,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=0.0,
        normalization="none",
        spatial_weighting="uniform",
        bin_count_weighting=True,
    )
    ev_b_unweighted = evaluate_radial_fit(
        r_grid,
        y_exp,
        prof_b,
        wafer_radius_mm=150.0,
        edge_exclusion_mm=0.0,
        normalization="none",
        spatial_weighting="uniform",
        bin_count_weighting=False,
    )
    assert ev_a_weighted.rmse < ev_a_unweighted.rmse * 0.25
    assert ev_b_weighted.rmse < ev_b_unweighted.rmse * 0.25

    # Verify run_calibration & run_sensitivity_analysis use bin_count_weighting=True during search/OAT
    # and bin_count_weighting=False for baseline and final best evaluations.
    recorded_flags: list[bool] = []
    real_worker = cal_engine._evaluate_dataset_worker

    def _spy_worker(*args, **kwargs):  # type: ignore[no-untyped-def]
        recorded_flags.append(bool(kwargs.get("bin_count_weighting", False)))
        return real_worker(*args, **kwargs)

    monkeypatch.setattr(cal_engine, "_evaluate_dataset_worker", _spy_worker)

    recipe = _make_calibration_recipe("pre_noise_spy", rpm=400.0)
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=24, pre_defect_count=200)
    sim = run_simulation(
        recipe,
        machine,
        cfg,
        modules=[PREModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = compute_pre_radial_pct_profile(
        sim.module_outputs["pre"],
        wafer_radius_mm=150.0,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=3.0,
    )
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="pre_noise_spy",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=machine,
    )
    params = [TuningParameterSpec("pre_alpha", low=1e-5, high=1e-2)]

    run_calibration(
        [entry],
        cfg,
        target="pre",
        parameters=params,
        normalization="mean",
        n_trials=2,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=7,
    )
    # Call order: 2 trials (True, True), baseline (False), final best (False)
    assert recorded_flags == [True, True, False, False]

    recorded_flags.clear()
    run_sensitivity_analysis(
        [entry],
        cfg,
        target="pre",
        parameters=params,
        normalization="mean",
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
    )
    # OAT baseline + low + high all use True for target="pre"
    assert recorded_flags == [True, True, True]


def test_run_calibration_uses_multivariate_tpe_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import optuna

    captured: list[dict[str, object]] = []
    real_tpe = optuna.samplers.TPESampler

    class _SpyTPESampler(real_tpe):  # type: ignore[misc]
        def __init__(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            captured.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(optuna.samplers, "TPESampler", _SpyTPESampler)

    recipe = _make_calibration_recipe("tpe_spy", rpm=400.0)
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=24)
    sim = run_simulation(
        recipe,
        machine,
        cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="tpe_spy",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=machine,
    )
    run_calibration(
        [entry],
        cfg,
        target="etching",
        parameters=[TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0)],
        n_trials=2,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=123,
    )
    assert len(captured) == 1
    assert captured[0].get("seed") == 123
    assert captured[0].get("multivariate") is True


def test_identifiability_spread_and_underdetermined_diagnostics() -> None:
    import math
    from eos_sim.calibration import (
        ParameterIdentifiability,
        ResolvedParameterSpec,
        TrialRecord,
        compute_parameter_identifiability,
    )

    specs = (
        ResolvedParameterSpec("tight_lin", "Tight", "-", "float", 0.0, 10.0, False, 5.0),
        ResolvedParameterSpec("mod_lin", "Mod", "-", "float", 0.0, 10.0, False, 5.0),
        ResolvedParameterSpec("loose_lin", "Loose", "-", "float", 0.0, 10.0, False, 5.0),
        ResolvedParameterSpec("tight_log", "TightLog", "-", "float", 1e-4, 1.0, True, 1e-2),
    )

    # 20 trials -> top 10% = 2 best trials (trials 0 and 1)
    trials: list[TrialRecord] = [
        TrialRecord(
            trial_number=0,
            params={"tight_lin": 5.0, "mod_lin": 4.0, "loose_lin": 1.0, "tight_log": 1e-2},
            train_loss=0.01,
            best_so_far=0.01,
        ),
        TrialRecord(
            trial_number=1,
            params={"tight_lin": 5.5, "mod_lin": 8.0, "loose_lin": 9.0, "tight_log": 1.2e-2},
            train_loss=0.02,
            best_so_far=0.01,
        ),
    ]
    for i in range(2, 20):
        trials.append(
            TrialRecord(
                trial_number=i,
                params={"tight_lin": 1.0, "mod_lin": 1.0, "loose_lin": 5.0, "tight_log": 1e-4},
                train_loss=0.5 + 0.01 * i,
                best_so_far=0.01,
            )
        )

    ident = compute_parameter_identifiability(specs, trials)
    assert len(ident) == 4
    by_name: dict[str, ParameterIdentifiability] = {item.parameter_name: item for item in ident}

    assert by_name["tight_lin"].top_trial_count == 2
    assert by_name["tight_lin"].normalized_range == pytest.approx(0.05, rel=1e-12)
    assert by_name["tight_lin"].normalized_iqr == pytest.approx(0.025, rel=1e-12)
    assert by_name["tight_lin"].status == "tightly_constrained"

    assert by_name["mod_lin"].normalized_range == pytest.approx(0.40, rel=1e-12)
    assert by_name["mod_lin"].normalized_iqr == pytest.approx(0.20, rel=1e-12)
    assert by_name["mod_lin"].status == "moderately_constrained"

    assert by_name["loose_lin"].normalized_range == pytest.approx(0.80, rel=1e-12)
    assert by_name["loose_lin"].normalized_iqr == pytest.approx(0.40, rel=1e-12)
    assert by_name["loose_lin"].status == "loosely_determined"

    # Log-scale normalization in log10 space: (log10(1.2e-2) - log10(1e-2)) / 4
    expected_log_range = (math.log10(1.2e-2) - math.log10(1e-2)) / 4.0
    assert by_name["tight_log"].normalized_range == pytest.approx(expected_log_range, rel=1e-12)
    assert by_name["tight_log"].status == "tightly_constrained"

    # Edge case: < 2 finite trials -> insufficient_trials & NaN metrics
    ident_empty = compute_parameter_identifiability(specs, [])
    assert all(item.status == "insufficient_trials" for item in ident_empty)
    assert all(math.isnan(item.normalized_range) and math.isnan(item.normalized_iqr) for item in ident_empty)

    ident_one_finite = compute_parameter_identifiability(
        specs,
        [
            TrialRecord(0, {"tight_lin": 5.0}, 0.1, 0.1),
            TrialRecord(1, {"tight_lin": 6.0}, float("nan"), 0.1),
        ],
    )
    assert all(item.status == "insufficient_trials" for item in ident_one_finite)
    assert all(item.top_trial_count == 1 for item in ident_one_finite)

    # Integration with run_calibration: underdetermined vs well-determined
    r1 = _make_calibration_recipe("ident_r1", rpm=300.0)
    r2 = _make_calibration_recipe("ident_r2", rpm=600.0)
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=24)

    def _entry(rec: Recipe, name: str) -> CalibrationDatasetEntry:
        sim = run_simulation(
            rec,
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        prof = sim.module_outputs["etching"].radial_etch_amount
        valid = np.isfinite(prof.mean)
        return CalibrationDatasetEntry(
            name=name,
            recipe=rec,
            exp_radius_mm=prof.r_centers_mm[valid],
            exp_values=prof.mean[valid],
            split="train",
            machine_config=machine,
        )

    e1 = _entry(r1, "e1")
    e2 = _entry(r2, "e2")

    # 1 train entry, 2 params -> underdetermined
    res_under = run_calibration(
        [e1],
        cfg,
        target="etching",
        parameters=[
            TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0),
            TuningParameterSpec("etching_shear_coeff", low=0.005, high=0.1),
        ],
        n_trials=3,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=11,
    )
    assert res_under.is_underdetermined is True
    assert res_under.underdetermined_warning is not None and len(res_under.underdetermined_warning) > 0
    assert len(res_under.parameter_identifiability) == 2

    # 2 train entries, 1 param -> not underdetermined
    res_well = run_calibration(
        [e1, e2],
        cfg,
        target="etching",
        parameters=[TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0)],
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=11,
    )
    assert res_well.is_underdetermined is False
    assert res_well.underdetermined_warning is None
    assert len(res_well.parameter_identifiability) == 1
    assert res_well.parameter_identifiability[0].top_trial_count >= 2


def test_cli_calibrate_report_includes_identifiability_and_underdetermined(tmp_path) -> None:
    import json
    from eos_sim.cli import main as cli_main
    from eos_sim.core.recipe_io import save_recipe_json

    recipe = _make_calibration_recipe("cli_ident_rec", rpm=400.0)
    rec_path = tmp_path / "rec.json"
    save_recipe_json(rec_path, recipe)

    cfg = SimConfig(grid_resolution=28, etching_tau_s=0.08, etching_impingement_bonus=4.0)
    sim = run_simulation(
        recipe,
        MachineConfig.eos(),
        cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    csv_lines = ["radius_mm,value"] + [
        f"{r},{v}" for r, v in zip(prof.r_centers_mm[valid], prof.mean[valid])
    ]
    csv_path = tmp_path / "exp.csv"
    csv_path.write_text("\n".join(csv_lines), encoding="utf-8")
    report_path = tmp_path / "report.json"

    rc = cli_main(
        [
            "calibrate",
            "--recipe",
            str(rec_path),
            "--exp-csv",
            str(csv_path),
            "--target",
            "etching",
            "--params",
            "etching_impingement_bonus,etching_shear_coeff",
            "--trials",
            "3",
            "--workers",
            "1",
            "--grid",
            "28",
            "--output-report",
            str(report_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["is_underdetermined"] is True
    assert isinstance(report["underdetermined_warning"], str) and len(report["underdetermined_warning"]) > 0
    ident_list = report["parameter_identifiability"]
    assert len(ident_list) == 2
    for item in ident_list:
        assert set(item.keys()) == {
            "parameter_name",
            "top_trial_count",
            "normalized_range",
            "normalized_iqr",
            "status",
        }

    # --trials 1 -> insufficient_trials, NaN metrics sanitized to JSON null (no bare NaN)
    report_1_path = tmp_path / "report_1.json"
    rc_1 = cli_main(
        [
            "calibrate",
            "--recipe",
            str(rec_path),
            "--exp-csv",
            str(csv_path),
            "--target",
            "etching",
            "--params",
            "etching_impingement_bonus,etching_shear_coeff",
            "--trials",
            "1",
            "--workers",
            "1",
            "--grid",
            "28",
            "--output-report",
            str(report_1_path),
        ]
    )
    assert rc_1 == 0

    def _reject_nonstandard_json(token: str) -> None:
        raise ValueError(f"Invalid JSON constant: {token}")

    report_1 = json.loads(
        report_1_path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonstandard_json,
    )
    assert len(report_1["parameter_identifiability"]) == 2
    for item in report_1["parameter_identifiability"]:
        assert item["status"] == "insufficient_trials"
        assert item["normalized_range"] is None
        assert item["normalized_iqr"] is None


def test_calibration_dataset_entry_optional_target() -> None:
    recipe = _make_calibration_recipe("opt_target", rpm=400.0)
    r_mm = np.array([10.0, 50.0, 100.0], dtype=np.float64)
    vals = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    e_none = CalibrationDatasetEntry(
        name="e_none", recipe=recipe, exp_radius_mm=r_mm, exp_values=vals
    )
    assert e_none.target is None

    for tgt in ("etching", "pre", "charging"):
        e_tgt = CalibrationDatasetEntry(
            name=f"e_{tgt}",
            recipe=recipe,
            exp_radius_mm=r_mm,
            exp_values=vals,
            target=tgt,  # type: ignore[arg-type]
        )
        assert e_tgt.target == tgt

    with pytest.raises(ValueError, match="target"):
        CalibrationDatasetEntry(
            name="e_bad",
            recipe=recipe,
            exp_radius_mm=r_mm,
            exp_values=vals,
            target="invalid",  # type: ignore[arg-type]
        )

    from eos_sim.calibration import build_synthetic_dataset_entry

    syn = build_synthetic_dataset_entry(
        name="syn_etch",
        target="etching",
        recipe=recipe,
        machine_config=MachineConfig.eos(),
        sim_config=SimConfig(grid_resolution=24),
        grid_resolution=24,
    )
    assert syn.target == "etching"


def test_upstream_thin_film_parameter_group_and_hierarchical_calibration() -> None:
    from eos_sim.calibration import (
        UPSTREAM_THIN_FILM_PARAMETERS,
        upstream_tuning_parameters,
    )

    assert UPSTREAM_THIN_FILM_PARAMETERS == (
        "nozzle_impact_radius_mm",
        "critical_dewetting_thickness_um",
        "leveling_coeff",
        "rpm_evap_coeff",
    )
    up_specs = upstream_tuning_parameters()
    assert [s.name for s in up_specs] == list(UPSTREAM_THIN_FILM_PARAMETERS)

    with_up = default_tuning_parameters("etching", include_upstream=True)
    with_up_names = [s.name for s in with_up]
    assert len(with_up_names) == len(set(with_up_names))
    for name in UPSTREAM_THIN_FILM_PARAMETERS:
        assert name in with_up_names

    recipe = _make_calibration_recipe("hier_etch", rpm=400.0)
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=24)
    sim = run_simulation(
        recipe,
        machine,
        cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="hier_etch",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=machine,
    )

    params = [
        TuningParameterSpec("nozzle_impact_radius_mm", low=2.0, high=12.0),
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0),
    ]
    res = run_calibration(
        [entry],
        cfg,
        target="etching",
        parameters=params,
        hierarchical=True,
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res.used_hierarchical is True
    assert res.stage1_param_names == ("nozzle_impact_radius_mm",)
    assert res.stage2_param_names == ("etching_impingement_bonus",)
    assert res.used_liquid_cache is True
    assert res.n_trials_completed == 4
    stages = [rec.stage for rec in res.trial_history]
    assert "upstream" in stages
    assert "downstream" in stages

    # Graceful fallback when hierarchical=True but only downstream parameters are given
    res_fallback = run_calibration(
        [entry],
        cfg,
        target="etching",
        parameters=[TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0)],
        hierarchical=True,
        n_trials=2,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res_fallback.used_hierarchical is False
    assert res_fallback.used_liquid_cache is True


def test_multi_fidelity_coarse_to_fine_verification_and_drift_warning() -> None:
    recipe = _make_calibration_recipe("mf_etch", rpm=400.0)
    machine = MachineConfig.eos()
    fine_cfg = SimConfig(grid_resolution=36)
    sim = run_simulation(
        recipe,
        machine,
        fine_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="mf_etch",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=machine,
    )
    params = [TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0)]

    # Threshold 0.0 -> guarantees drift warning when coarse != fine
    res_warn = run_calibration(
        [entry],
        fine_cfg,
        target="etching",
        parameters=params,
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=24,
        verify_top_k=3,
        drift_warning_threshold=0.0,
        dt_macro_s=0.1,
        seed=42,
    )
    mf = res_warn.multi_fidelity
    assert mf is not None
    assert mf.coarse_grid_resolution == 24
    assert mf.fine_grid_resolution == 36
    assert 1 <= len(mf.candidates) <= 3
    assert res_warn.best_train_nrmse == pytest.approx(mf.fine_nrmse)
    assert mf.drift_warning is not None and len(mf.drift_warning) > 0

    # Generous threshold -> no drift warning
    res_ok = run_calibration(
        [entry],
        fine_cfg,
        target="etching",
        parameters=params,
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=24,
        verify_top_k=3,
        drift_warning_threshold=10.0,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res_ok.multi_fidelity is not None
    assert res_ok.multi_fidelity.drift_warning is None

    # verify_top_k=0 disables verification
    res_disabled = run_calibration(
        [entry],
        fine_cfg,
        target="etching",
        parameters=params,
        n_trials=2,
        n_workers=1,
        calibration_grid_resolution=24,
        verify_top_k=0,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res_disabled.multi_fidelity is None

    # Same grid resolution skips verification
    res_same_grid = run_calibration(
        [entry],
        fine_cfg,
        target="etching",
        parameters=params,
        n_trials=2,
        n_workers=1,
        calibration_grid_resolution=36,
        verify_top_k=3,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res_same_grid.multi_fidelity is None

    # Local refinement at high resolution
    res_refine = run_calibration(
        [entry],
        fine_cfg,
        target="etching",
        parameters=params,
        n_trials=3,
        n_workers=1,
        calibration_grid_resolution=24,
        verify_top_k=2,
        verify_local_refinement_trials=2,
        drift_warning_threshold=10.0,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res_refine.multi_fidelity is not None
    assert res_refine.multi_fidelity.local_refinement_trials == 2


def test_cli_calibrate_hierarchical_and_multi_fidelity(tmp_path) -> None:
    import json
    from eos_sim.cli import main as cli_main
    from eos_sim.core.recipe_io import save_recipe_json

    recipe = _make_calibration_recipe("cli_mf_rec", rpm=400.0)
    rec_path = tmp_path / "rec.json"
    save_recipe_json(rec_path, recipe)

    fine_cfg = SimConfig(grid_resolution=32, etching_tau_s=0.08, etching_impingement_bonus=4.0)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(fine_cfg.to_dict()), encoding="utf-8")

    sim = run_simulation(
        recipe,
        MachineConfig.eos(),
        fine_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    csv_lines = ["radius_mm,value"] + [
        f"{r},{v}" for r, v in zip(prof.r_centers_mm[valid], prof.mean[valid])
    ]
    csv_path = tmp_path / "exp.csv"
    csv_path.write_text("\n".join(csv_lines), encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "name": "cli_mf_entry",
                    "recipe": str(rec_path),
                    "exp_csv": str(csv_path),
                    "split": "train",
                    "target": "etching",
                }
            ]
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report_mf.json"

    rc = cli_main(
        [
            "calibrate",
            "--manifest",
            str(manifest_path),
            "--target",
            "etching",
            "--config",
            str(cfg_path),
            "--include-upstream",
            "--hierarchical",
            "--upstream-trials",
            "2",
            "--trials",
            "2",
            "--workers",
            "1",
            "--grid",
            "24",
            "--verify-top-k",
            "2",
            "--drift-warning-threshold",
            "0.0",
            "--output-report",
            str(report_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    from eos_sim.calibration import UPSTREAM_THIN_FILM_PARAMETERS

    assert report["used_hierarchical"] is True
    assert set(UPSTREAM_THIN_FILM_PARAMETERS).issubset(set(report["stage1_param_names"]))
    assert len(report["stage2_param_names"]) >= 1
    mf = report["multi_fidelity"]
    assert mf is not None
    assert mf["coarse_grid_resolution"] == 24
    assert mf["fine_grid_resolution"] == 32
    assert 1 <= len(mf["candidates"]) <= 2
    assert "relative_drift" in mf
    assert mf["drift_warning"] is not None


def test_hierarchical_identifiability_evaluates_each_stage_independently() -> None:
    recipe = _make_calibration_recipe("hier_ident", rpm=400.0)
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=24)
    sim = run_simulation(
        recipe,
        machine,
        cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="hier_ident",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=machine,
    )
    params = [
        TuningParameterSpec("nozzle_impact_radius_mm", low=2.0, high=12.0),
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0),
    ]
    res = run_calibration(
        [entry],
        cfg,
        target="etching",
        parameters=params,
        hierarchical=True,
        upstream_trials=4,
        n_trials=4,
        n_workers=1,
        calibration_grid_resolution=24,
        dt_macro_s=0.1,
        seed=42,
    )
    ident_map = {item.parameter_name: item for item in res.parameter_identifiability}
    # Stage 1 has 4 trials with varying upstream params; it must NOT collapse to 0.0 from Stage 2
    s1_ident = ident_map["nozzle_impact_radius_mm"]
    assert s1_ident.normalized_range > 0.0
    assert s1_ident.top_trial_count >= 2
    # Stage 2 also has 4 trials with varying downstream params
    s2_ident = ident_map["etching_impingement_bonus"]
    assert s2_ident.normalized_range > 0.0
    assert s2_ident.top_trial_count >= 2


def test_multi_fidelity_verification_handles_non_finite_and_cancel_and_local_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import eos_sim.calibration.engine as engine_mod
    from eos_sim.calibration.models import TrialRecord

    recipe = _make_calibration_recipe("mf_edge", rpm=400.0)
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=32)
    r_mm = np.array([10.0, 50.0, 100.0], dtype=np.float64)
    vals = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    entry = CalibrationDatasetEntry(
        name="mf_edge",
        recipe=recipe,
        exp_radius_mm=r_mm,
        exp_values=vals,
        split="train",
        machine_config=machine,
    )
    ctx = engine_mod._resolve_run_context(
        target="etching",
        base_config=cfg,
        parameters=[TuningParameterSpec("etching_impingement_bonus", low=1.0, high=8.0)],
        normalization="global_scale",
        edge_exclusion_mm=None,
        default_machine=machine,
        pre_seed=None,
    )

    # 1. All non-finite trial losses -> returns None without IndexError
    nan_history = [
        TrialRecord(
            trial_number=0,
            params={"etching_impingement_bonus": 2.0},
            train_loss=float("nan"),
            best_so_far=float("inf"),
        )
    ]
    assert (
        engine_mod._run_multi_fidelity_verification(
            trial_history=nan_history,
            train_entries=[entry],
            base_config=cfg,
            ctx=ctx,
            target="etching",
            normalization="global_scale",
            spatial_weighting="area",
            coarse_grid_resolution=24,
            dt_macro_s=0.1,
            initial_film_thickness_um=0.0,
            verify_top_k=3,
            drift_warning_threshold=0.15,
            verify_local_refinement_trials=0,
            n_workers=1,
            seed=42,
            fine_cached_trajs=None,
            coarse_cached_trajs=None,
            cancel_event=None,
        )
        is None
    )

    # 2. Pre-set cancel_event -> returns None cleanly
    valid_history = [
        TrialRecord(
            trial_number=0,
            params={"etching_impingement_bonus": 2.0},
            train_loss=0.10,
            best_so_far=0.10,
        )
    ]
    cancel_ev = threading.Event()
    cancel_ev.set()
    assert (
        engine_mod._run_multi_fidelity_verification(
            trial_history=valid_history,
            train_entries=[entry],
            base_config=cfg,
            ctx=ctx,
            target="etching",
            normalization="global_scale",
            spatial_weighting="area",
            coarse_grid_resolution=24,
            dt_macro_s=0.1,
            initial_film_thickness_um=0.0,
            verify_top_k=3,
            drift_warning_threshold=0.15,
            verify_local_refinement_trials=0,
            n_workers=1,
            seed=42,
            fine_cached_trajs=None,
            coarse_cached_trajs=None,
            cancel_event=cancel_ev,
        )
        is None
    )

    # 3. Local refinement improvement does NOT inflate mesh convergence drift
    eval_calls = {"n": 0}

    def _fake_eval(*args, **kwargs):  # type: ignore[no-untyped-def]
        eval_calls["n"] += 1
        # Call 1: Top-1 fine evaluation -> 0.10 (matches coarse 0.10 -> 0% mesh drift)
        # Call 2: Refined fine evaluation -> 0.02 (improved by local refinement)
        nrmse = 0.10 if eval_calls["n"] == 1 else 0.02
        return nrmse, [], 1.0

    def _fake_stage(**kwargs):  # type: ignore[no-untyped-def]
        return {"etching_impingement_bonus": 3.5}, [], 0.02

    monkeypatch.setattr(engine_mod, "_evaluate_dataset_worker", _fake_eval)
    monkeypatch.setattr(engine_mod, "_run_optuna_stage", _fake_stage)

    outcome = engine_mod._run_multi_fidelity_verification(
        trial_history=valid_history,
        train_entries=[entry],
        base_config=cfg,
        ctx=ctx,
        target="etching",
        normalization="global_scale",
        spatial_weighting="area",
        coarse_grid_resolution=24,
        dt_macro_s=0.1,
        initial_film_thickness_um=0.0,
        verify_top_k=1,
        drift_warning_threshold=0.15,
        verify_local_refinement_trials=2,
        n_workers=1,
        seed=42,
        fine_cached_trajs=None,
        coarse_cached_trajs=None,
        cancel_event=None,
    )
    assert outcome is not None
    report, _, best_fine_nrmse, _, _ = outcome
    assert report.local_refinement_improved is True
    assert best_fine_nrmse == pytest.approx(0.02)
    assert report.fine_nrmse == pytest.approx(0.02)
    # Mesh drift must reflect chosen candidate's coarse (0.10) vs fine (0.10) = 0%
    assert report.relative_drift == pytest.approx(0.0)
    assert report.drift_warning is None


def test_cli_calibrate_params_and_include_upstream_combined(tmp_path) -> None:
    import json
    from eos_sim.calibration import UPSTREAM_THIN_FILM_PARAMETERS
    from eos_sim.cli import main as cli_main
    from eos_sim.core.recipe_io import save_recipe_json

    recipe = _make_calibration_recipe("cli_combo", rpm=400.0)
    rec_path = tmp_path / "rec.json"
    save_recipe_json(rec_path, recipe)

    cfg = SimConfig(grid_resolution=24)
    sim = run_simulation(
        recipe,
        MachineConfig.eos(),
        cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    csv_path = tmp_path / "exp.csv"
    csv_path.write_text(
        "\n".join(
            ["radius_mm,value"]
            + [f"{r},{v}" for r, v in zip(prof.r_centers_mm[valid], prof.mean[valid])]
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report_combo.json"
    rc = cli_main(
        [
            "calibrate",
            "--recipe",
            str(rec_path),
            "--exp-csv",
            str(csv_path),
            "--target",
            "etching",
            "--params",
            "etching_impingement_bonus",
            "--include-upstream",
            "--trials",
            "2",
            "--workers",
            "1",
            "--grid",
            "24",
            "--verify-top-k",
            "0",
            "--output-report",
            str(report_path),
        ]
    )
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tuned_names = set(report["best_params"].keys())
    assert "etching_impingement_bonus" in tuned_names
    assert set(UPSTREAM_THIN_FILM_PARAMETERS).issubset(tuned_names)


def test_core_parameters_and_global_scale_folding_v21() -> None:
    from eos_sim.calibration import CORE_PARAMETERS_BY_TARGET

    assert CORE_PARAMETERS_BY_TARGET["etching"] == (
        "etching_tau_s",
        "etching_saturation_thickness_um",
        "etching_impingement_bonus",
        "etching_shear_coeff",
        "etching_global_scale",
    )
    assert CORE_PARAMETERS_BY_TARGET["pre"] == (
        "pre_alpha",
        "pre_beta",
        "pre_redep_coeff",
        "pre_undercut_coeff",
    )
    assert CORE_PARAMETERS_BY_TARGET["charging"] == (
        "charging_efficiency",
        "charging_interfacial_relax_coeff",
        "surface_diffusion_coeff",
    )

    cfg = SimConfig(etching_global_scale=2.0, charging_efficiency=1.0e-4)
    etch_folded = fold_global_scale_into_config(cfg, "etching", 1.5)
    assert etch_folded.etching_global_scale == pytest.approx(3.0)
    chg_folded = fold_global_scale_into_config(cfg, "charging", 2.5)
    assert chg_folded.charging_efficiency == pytest.approx(2.5e-4)


def test_resolve_run_context_uses_wafer_edge_exclusion_ssot() -> None:
    import eos_sim.calibration.engine as engine_mod
    from eos_sim.core.models import WaferGeometry

    custom_wafer = replace(WaferGeometry(), edge_exclusion_mm=6.5)
    machine = replace(MachineConfig.eos(), wafer=custom_wafer)
    ctx_default = engine_mod._resolve_run_context(
        target="pre",
        base_config=SimConfig(),
        parameters=None,
        normalization="global_scale",
        edge_exclusion_mm=None,
        default_machine=machine,
        pre_seed=None,
    )
    assert ctx_default.edge_exclusion_mm == pytest.approx(6.5)

    ctx_override = engine_mod._resolve_run_context(
        target="pre",
        base_config=SimConfig(),
        parameters=None,
        normalization="global_scale",
        edge_exclusion_mm=4.0,
        default_machine=machine,
        pre_seed=None,
    )
    assert ctx_override.edge_exclusion_mm == pytest.approx(4.0)


def test_sample_doe_datasets_clean_and_consistent_with_v21() -> None:
    from eos_sim.calibration import apply_params_to_sim_config
    from eos_sim.calibration.engine import _evaluate_dataset_worker
    from eos_sim.core.config import PARAMETER_REGISTRY
    from eos_sim.core.recipe_io import load_recipe_bundle

    doe_dir = Path(__file__).resolve().parent.parent / "sample_doe"
    gt = json.loads((doe_dir / "ground_truth_params.json").read_text(encoding="utf-8"))
    assert set(gt.keys()).issubset(PARAMETER_REGISTRY.keys())
    assert gt["charging_efficiency"] > 0.0

    for rec_path in sorted((doe_dir / "recipes").glob("*.json")):
        payload = json.loads(rec_path.read_text(encoding="utf-8"))
        sim_cfg_keys = set(payload.get("sim_config", {}).keys())
        unknown = sim_cfg_keys - set(PARAMETER_REGISTRY.keys()) - {"critical_dewetting_override"}
        assert unknown == set(), f"{rec_path.name} has retired/unknown sim_config keys: {unknown}"

    gt_cfg = apply_params_to_sim_config(SimConfig(grid_resolution=40), gt)
    for target, manifest_name in (
        ("etching", "manifest_etching.json"),
        ("pre", "manifest_pre.json"),
        ("charging", "manifest_charging.json"),
    ):
        raw_items = json.loads((doe_dir / manifest_name).read_text(encoding="utf-8"))
        entries = []
        for item in raw_items:
            bundle = load_recipe_bundle(doe_dir / item["recipe"])
            r_arr, v_arr = parse_experimental_curve_csv(
                (doe_dir / item["exp_csv"]).read_text(encoding="utf-8-sig")
            )
            entries.append(
                CalibrationDatasetEntry(
                    name=item["name"],
                    recipe=bundle.recipe,
                    exp_radius_mm=r_arr,
                    exp_values=v_arr,
                    split=item.get("split", "train"),
                    weight=float(item.get("weight", 1.0)),
                    machine_config=bundle.machine_config,
                    wafer=bundle.wafer,
                    environment=bundle.environment,
                )
            )
        assert len(entries) >= 3
        loss, evals, k_star = _evaluate_dataset_worker(
            entries,
            gt_cfg,
            MachineConfig.eos(),
            target,  # type: ignore[arg-type]
            "global_scale" if target != "pre" else "none",
            3.0,
            None,
            0.0,
        )
        assert np.isfinite(loss)
        assert loss < 0.05, f"{target} sample_doe ground-truth NRMSE too high: {loss:.4f}"
        if k_star is not None:
            assert k_star == pytest.approx(1.0, abs=0.1)
        for ev in evals:
            assert ev.r2 > 0.90, f"{target}/{ev.entry_name} R2 too low: {ev.r2:.4f}"


def test_extract_target_radial_profile_re_bins_when_edge_exclusion_overridden() -> None:
    from eos_sim.calibration.engine import _extract_target_radial_profile
    from eos_sim.core.models import WaferGeometry
    from eos_sim.core.units import m_to_mm
    from eos_sim.physics.runner import build_coupled_module, run_simulation

    recipe = _make_calibration_recipe("ee_override_rec", rpm=400.0)
    cfg = SimConfig(grid_resolution=40, report_interval_mm=2.0, output_fps=10.0, keyframe_fps=5.0)
    wafer = replace(WaferGeometry(), edge_exclusion_mm=3.0)
    sim_res = run_simulation(
        recipe,
        MachineConfig.eos(),
        cfg,
        wafer=wafer,
        modules=[build_coupled_module("etching"), build_coupled_module("charging")],
        dt_macro_s=0.05,
        record_keyframes=False,
    )
    assert sim_res.edge_exclusion_mm == pytest.approx(3.0)
    wafer_r = m_to_mm(sim_res.grid.wafer_radius_m)

    for target in ("etching", "charging"):
        prof_default, _ = _extract_target_radial_profile(sim_res, cfg, target, edge_exclusion_mm=None)
        prof_zero_ee, _ = _extract_target_radial_profile(sim_res, cfg, target, edge_exclusion_mm=0.0)
        assert prof_default.r_centers_mm[-1] <= wafer_r - 3.0 + 1e-6
        assert prof_zero_ee.r_centers_mm[-1] > wafer_r - 3.0 + 1e-6


def test_calibration_and_sensitivity_use_threadpool_serial_no_thread_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import concurrent.futures
    import threading
    import eos_sim.calibration.engine as cal_engine
    from eos_sim.physics.runner import build_coupled_module

    def _forbid_process_pool(*args: object, **kwargs: object) -> object:
        raise AssertionError("ProcessPoolExecutor must not be used in calibration engine")

    monkeypatch.setattr(cal_engine, "ProcessPoolExecutor", _forbid_process_pool, raising=False)
    monkeypatch.setattr(
        concurrent.futures, "ProcessPoolExecutor", _forbid_process_pool
    )

    main_tid = threading.main_thread().ident
    worker_modes: list[str] = []
    orig_run_sim = cal_engine.run_simulation

    def _spy_run_simulation(*args: object, **kwargs: object) -> object:
        if threading.get_ident() != main_tid:
            worker_modes.append(str(kwargs.get("execution_mode", "MISSING")))
        return orig_run_sim(*args, **kwargs)

    monkeypatch.setattr(cal_engine, "run_simulation", _spy_run_simulation)

    recipe = _make_calibration_recipe("tp_cal_rec", rpm=500.0)
    base_cfg = SimConfig(grid_resolution=32, etching_tau_s=0.05, etching_impingement_bonus=2.5)
    sim = orig_run_sim(
        recipe,
        MachineConfig.eos(),
        base_cfg,
        modules=[build_coupled_module("etching", record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    entry = CalibrationDatasetEntry(
        name="tp_entry",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm,
        exp_values=np.nan_to_num(prof.mean, nan=0.0),
    )
    params = [
        TuningParameterSpec("etching_tau_s", low=0.02, high=0.15),
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=6.0),
    ]

    threads_before = threading.active_count()
    oat = run_sensitivity_analysis(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_workers=2,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
    )
    assert len(oat.items) == 2

    res = run_calibration(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_trials=4,
        n_workers=2,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=42,
    )
    assert res.n_trials_completed == 4
    assert worker_modes and all(m == "serial" for m in worker_modes)
    assert threading.active_count() <= threads_before


def test_calibration_uses_eos_sim_threads_and_isolates_trial_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import eos_sim.calibration.engine as cal_engine
    from eos_sim.physics.runner import build_coupled_module

    observed_workers: list[int] = []
    orig_pool = cal_engine.ThreadPoolExecutor

    class _SpyPool(orig_pool):  # type: ignore[misc]
        def __init__(self, max_workers: int | None = None, **kwargs: object) -> None:
            if max_workers is not None:
                observed_workers.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(cal_engine, "ThreadPoolExecutor", _SpyPool)
    monkeypatch.setenv("EOS_SIM_THREADS", "3")

    recipe = _make_calibration_recipe("tp_cal_err_rec", rpm=500.0)
    base_cfg = SimConfig(grid_resolution=32, etching_tau_s=0.05, etching_impingement_bonus=2.5)
    sim = cal_engine.run_simulation(
        recipe,
        MachineConfig.eos(),
        base_cfg,
        modules=[build_coupled_module("etching", record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    entry = CalibrationDatasetEntry(
        name="tp_entry",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm,
        exp_values=np.nan_to_num(prof.mean, nan=0.0),
    )
    params = [
        TuningParameterSpec("etching_tau_s", low=0.02, high=0.15),
        TuningParameterSpec("etching_impingement_bonus", low=1.0, high=6.0),
    ]

    orig_eval = cal_engine._evaluate_dataset_worker
    call_count = 0
    call_lock = threading.Lock()

    def _flaky_eval(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        with call_lock:
            call_count += 1
            idx = call_count
        if idx == 2:
            raise RuntimeError("injected trial failure")
        return orig_eval(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cal_engine, "_evaluate_dataset_worker", _flaky_eval)

    threads_before = threading.active_count()
    res = run_calibration(
        [entry],
        base_cfg,
        target="etching",
        parameters=params,
        normalization="mean",
        edge_exclusion_mm=3.0,
        n_trials=4,
        n_workers=None,
        calibration_grid_resolution=32,
        dt_macro_s=0.1,
        seed=42,
    )
    assert observed_workers == [3]
    assert res.n_trials_completed == 3
    assert threading.active_count() <= threads_before


