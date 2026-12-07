"""Tests for non-blocking background simulation job manager."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.jobs import BackgroundJobManager, JobSnapshot, JobStatus


def _fast_dry_recipe(name: str = "bg_dry") -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                total_duration_s=0.3,
                spin_params=SpinParams(mode="Simple", rpm=600.0),
                steps=[],
                fluid=FluidProperties.ipa(),
            )
        ],
    )


def _wait_for_terminal(mgr: BackgroundJobManager, job_id: str, timeout_s: float = 30.0) -> JobSnapshot:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snap = mgr.get_status(job_id)
        if snap.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            return snap
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


class TestBackgroundJobManager:
    def test_non_blocking_submit_and_idempotent_completion(self, tmp_path: Path) -> None:
        cfg = SimConfig(grid_resolution=36, output_fps=10.0, keyframe_fps=5.0)
        mp4_path = tmp_path / "bg_out.mp4"

        with BackgroundJobManager(max_workers=1) as mgr:
            job_id = mgr.submit_simulation(
                _fast_dry_recipe(),
                MachineConfig.eos(),
                cfg,
                initial_film_thickness_um=15.0,
                output_video_path=mp4_path,
            )
            snap_init = mgr.get_status(job_id)
            assert snap_init.job_id == job_id
            assert snap_init.recipe_name == "bg_dry"

            snap_done = _wait_for_terminal(mgr, job_id)
            assert snap_done.status == JobStatus.COMPLETED
            assert snap_done.error is None
            assert snap_done.video_path == mp4_path
            assert mp4_path.exists()

            # Repeated reads are idempotent (Streamlit rerun safe)
            res1 = mgr.get_result(job_id)
            res2 = mgr.get_result(job_id)
            assert isinstance(res1, SimulationResult)
            assert res1 is res2

        cap = cv2.VideoCapture(str(mp4_path))
        try:
            assert cap.isOpened()
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 2
        finally:
            cap.release()

    def test_worker_failure_is_isolated_and_reported(self) -> None:
        cfg = SimConfig(grid_resolution=36, output_fps=10.0)
        with BackgroundJobManager(max_workers=1) as mgr:
            bad_id = mgr.submit_simulation(
                _fast_dry_recipe("bad_job"),
                MachineConfig.eos(),
                cfg,
                dt_macro_s=-1.0,  # triggers ValueError inside worker
            )
            bad_snap = _wait_for_terminal(mgr, bad_id)
            assert bad_snap.status == JobStatus.FAILED
            assert bad_snap.error is not None and "dt_macro_s" in bad_snap.error

            # Subsequent valid job succeeds cleanly
            good_id = mgr.submit_simulation(
                _fast_dry_recipe("good_job"),
                MachineConfig.eos(),
                cfg,
                initial_film_thickness_um=10.0,
            )
            good_snap = _wait_for_terminal(mgr, good_id)
            assert good_snap.status == JobStatus.COMPLETED
            assert mgr.get_result(good_id) is not None
