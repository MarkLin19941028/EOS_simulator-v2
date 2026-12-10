"""Tests for CalibrationJobManager lifecycle, cancellation, failure isolation, and ThreadJobStore."""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import pytest

from eos_sim.calibration import (
    CalibrationDatasetEntry,
    CalibrationJobManager,
    CalibrationJobSnapshot,
    CalibrationJobStatus,
    CalibrationResult,
    SensitivityReport,
    TuningParameterSpec,
    compute_pre_radial_pct_profile,
    run_calibration,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.runner import build_coupled_module, run_simulation


def _calibration_fixture() -> tuple[list[CalibrationDatasetEntry], SimConfig]:
    recipe = Recipe(
        name="cal_job_smoke",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=0.3,
                spin_params=SpinParams(mode="Simple", rpm=600.0),
                steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )
    cfg = SimConfig(grid_resolution=32, etching_global_scale=1.2)
    sim_res = run_simulation(
        recipe,
        MachineConfig.eos(),
        cfg,
        modules=[build_coupled_module("etching", record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim_res.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    entry = CalibrationDatasetEntry(
        name="train_1",
        recipe=recipe,
        exp_radius_mm=prof.r_centers_mm[valid],
        exp_values=prof.mean[valid],
        split="train",
        machine_config=MachineConfig.eos(),
    )
    return [entry], cfg


def _sync_launcher(target: Callable[[], None], _name: str) -> None:
    target()


class TestCalibrationJobManager:
    def test_calibration_and_sensitivity_jobs_complete_deterministically(self) -> None:
        dataset, cfg = _calibration_fixture()
        mgr = CalibrationJobManager(launcher=_sync_launcher)
        params = [TuningParameterSpec("etching_global_scale", low=0.2, high=4.0)]

        cal_id = mgr.submit_calibration(
            dataset,
            cfg,
            target="etching",
            parameters=params,
            n_trials=3,
            n_workers=1,
            calibration_grid_resolution=32,
            dt_macro_s=0.1,
            seed=7,
        )
        cal_snap = mgr.get_snapshot(cal_id)
        assert isinstance(cal_snap, CalibrationJobSnapshot)
        assert cal_snap.job_kind == "calibration"
        assert cal_snap.status == CalibrationJobStatus.COMPLETED
        assert cal_snap.completed_trials == 3
        assert cal_snap.finished_at is not None
        assert cal_snap.finished_at >= cal_snap.submitted_at
        assert isinstance(mgr.get_calibration_result(cal_id), CalibrationResult)

        sens_id = mgr.submit_sensitivity(
            dataset,
            cfg,
            target="etching",
            parameters=params,
            n_workers=1,
            calibration_grid_resolution=32,
            dt_macro_s=0.1,
        )
        sens_snap = mgr.get_snapshot(sens_id)
        assert sens_snap.job_kind == "sensitivity"
        assert sens_snap.status == CalibrationJobStatus.COMPLETED
        assert sens_snap.completed_trials == 1
        assert isinstance(mgr.get_sensitivity_report(sens_id), SensitivityReport)

    def test_cancel_deferred_job_and_failure_isolation(self) -> None:
        dataset, cfg = _calibration_fixture()
        queued: list[Callable[[], None]] = []

        def _deferred_launcher(target: Callable[[], None], _name: str) -> None:
            queued.append(target)

        mgr = CalibrationJobManager(launcher=_deferred_launcher)
        job_id = mgr.submit_calibration(
            dataset,
            cfg,
            target="etching",
            n_trials=2,
            n_workers=1,
            calibration_grid_resolution=32,
            dt_macro_s=0.1,
        )
        assert mgr.get_snapshot(job_id).status == CalibrationJobStatus.RUNNING
        assert mgr.cancel(job_id) is True
        assert mgr.cancel("missing-id") is False
        queued.pop(0)()

        cancelled_snap = mgr.get_snapshot(job_id)
        assert cancelled_snap.status == CalibrationJobStatus.CANCELLED
        with pytest.raises(RuntimeError, match="no calibration result"):
            mgr.get_calibration_result(job_id)

        # Invalid dataset triggers FAILED isolation rather than crashing caller
        bad_mgr = CalibrationJobManager(launcher=_sync_launcher)
        bad_id = bad_mgr.submit_sensitivity([], cfg, target="etching")
        bad_snap = bad_mgr.get_snapshot(bad_id)
        assert bad_snap.status == CalibrationJobStatus.FAILED
        assert bad_snap.error is not None and "ValueError" in bad_snap.error

        with pytest.raises(KeyError, match="Unknown calibration job_id"):
            bad_mgr.get_snapshot("does-not-exist")

    def test_default_threaded_execution_completes(self) -> None:
        dataset, cfg = _calibration_fixture()
        mgr = CalibrationJobManager()
        job_id = mgr.submit_sensitivity(
            dataset,
            cfg,
            target="etching",
            parameters=[TuningParameterSpec("etching_global_scale", low=0.2, high=4.0)],
            n_workers=1,
            calibration_grid_resolution=32,
            dt_macro_s=0.1,
        )
        deadline = time.monotonic() + 30.0
        snap = mgr.get_snapshot(job_id)
        while snap.status == CalibrationJobStatus.RUNNING and time.monotonic() < deadline:
            time.sleep(0.05)
            snap = mgr.get_snapshot(job_id)
        assert snap.status == CalibrationJobStatus.COMPLETED
        assert isinstance(mgr.get_sensitivity_report(job_id), SensitivityReport)

    def test_run_calibration_stops_mid_run_when_cancel_event_is_set(self) -> None:
        dataset, cfg = _calibration_fixture()
        cancel_ev = threading.Event()

        def _cancel_after_first(done: int, _total: int, _best: float) -> None:
            if done >= 1:
                cancel_ev.set()

        res = run_calibration(
            dataset,
            cfg,
            target="etching",
            parameters=[TuningParameterSpec("etching_global_scale", low=0.2, high=4.0)],
            n_trials=8,
            n_workers=1,
            calibration_grid_resolution=32,
            dt_macro_s=0.1,
            progress_callback=_cancel_after_first,
            cancel_event=cancel_ev,
        )
        assert res.n_trials_completed == 1

    def test_submit_calibration_forwards_hierarchical_and_multi_fidelity(self) -> None:
        from eos_sim.calibration.models import TuningParameterSpec

        dataset, cfg = _calibration_fixture()
        seen_kwargs: dict[str, object] = {}

        mgr = CalibrationJobManager()
        import eos_sim.calibration.jobs as jobs_mod

        orig_run = jobs_mod.run_calibration

        def _fake_run_calibration(ds, base_cfg, **kwargs):  # type: ignore[no-untyped-def]
            seen_kwargs.update(kwargs)
            kwargs["verify_top_k"] = 0
            kwargs["hierarchical"] = False
            return orig_run(ds, base_cfg, **kwargs)

        jobs_mod.run_calibration = _fake_run_calibration  # type: ignore[assignment]
        try:
            job_id = mgr.submit_calibration(
                dataset,
                cfg,
                target="etching",
                parameters=[TuningParameterSpec("etching_global_scale", low=0.2, high=4.0)],
                n_trials=2,
                n_workers=1,
                calibration_grid_resolution=32,
                dt_macro_s=0.1,
                hierarchical=True,
                upstream_trials=3,
                verify_top_k=2,
                drift_warning_threshold=0.2,
                verify_local_refinement_trials=1,
            )
            deadline = time.monotonic() + 30.0
            snap = mgr.get_snapshot(job_id)
            while snap.status in (CalibrationJobStatus.PENDING, CalibrationJobStatus.RUNNING) and time.monotonic() < deadline:
                time.sleep(0.05)
                snap = mgr.get_snapshot(job_id)
            assert snap.status == CalibrationJobStatus.COMPLETED
        finally:
            jobs_mod.run_calibration = orig_run  # type: ignore[assignment]

        assert seen_kwargs["hierarchical"] is True
        assert seen_kwargs["upstream_trials"] == 3
        assert seen_kwargs["verify_top_k"] == 2
        assert seen_kwargs["drift_warning_threshold"] == pytest.approx(0.2)
        assert seen_kwargs["verify_local_refinement_trials"] == 1
