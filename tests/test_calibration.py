"""Tests for AutoTuner v2 (DOE and Normalized Shape Calibration)."""

from __future__ import annotations

import numpy as np
import pytest

from eos_sim.calibration import (
    CalibrationDatasetEntry,
    TuningParameterSpec,
    compute_pre_radial_pct_profile,
    default_tuning_parameters,
    evaluate_radial_fit,
    parse_experimental_curve_csv,
    run_calibration,
    run_sensitivity_analysis,
    should_use_log_scale,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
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


def _make_calibration_recipe(name: str = "cal_recipe", rpm: float = 400.0) -> Recipe:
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
                fluid=FluidProperties.diw(),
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
        edge_exclusion_mm=3.0,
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
        edge_exclusion_mm=3.0,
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
    machine = MachineConfig.eos()
    train_recipe = _make_calibration_recipe("etch_300", rpm=300.0)
    val_recipe = _make_calibration_recipe("etch_800", rpm=800.0)

    true_cfg = SimConfig(
        grid_resolution=36,
        etching_tau_s=0.06,
        etching_impingement_bonus=5.0,
        edge_exclusion_mm=0.0,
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
        pre_defect_cali=80.0,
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
        pre_defect_cali=2.0,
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
            TuningParameterSpec("pre_defect_cali", low=0.5, high=500.0),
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
    assert spec_map["pre_defect_cali"].use_log_scale is True
    assert spec_map["pre_beta"].use_log_scale is False
    assert result.best_train_nrmse <= result.baseline_train_nrmse

    # Charging normalized defaults exclude pure global divisor kpfm_capacitance
    chg_norm_names = [s.name for s in default_tuning_parameters("charging", normalization="mean")]
    assert "kpfm_capacitance" not in chg_norm_names
    chg_raw_names = [s.name for s in default_tuning_parameters("charging", normalization="none")]
    assert "kpfm_capacitance" in chg_raw_names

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
