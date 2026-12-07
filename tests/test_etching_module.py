"""Tests for the coupled Numba Etching Amount physics module, exports, and background jobs."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.etching import EtchingKeyframe, EtchingModule, EtchingResult
from eos_sim.physics.runner import run_simulation
from eos_sim.reporting import (
    BackgroundJobManager,
    JobStatus,
    export_etching_radial_csv,
    export_etching_video,
    render_etching_summary_png,
)


def _dispense_recipe(
    name: str = "etch_dispense",
    *,
    flow_rate_ml_min: float = 1500.0,
    rpm: float = 500.0,
    duration_s: float = 0.5,
) -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=flow_rate_ml_min,
                total_duration_s=duration_s,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.dhf(),
            )
        ],
    )


class TestEtchingPhysicsInvariants:
    def test_dt_invariance_and_convergence(self) -> None:
        recipe = _dispense_recipe("dt_conv", flow_rate_ml_min=1400.0, rpm=600.0, duration_s=0.4)
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            etching_global_scale=2.0,
            etching_tau_s=0.3,
            etching_saturation_thickness_um=20.0,
            etching_shear_coeff=0.005,
            etching_impingement_bonus=1.5,
        )

        res_coarse = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()], dt_macro_s=0.05
        )
        res_mid = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()], dt_macro_s=0.025
        )
        res_fine = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()], dt_macro_s=0.0125
        )

        e_coarse: EtchingResult = res_coarse.module_outputs["etching"]
        e_mid: EtchingResult = res_mid.module_outputs["etching"]
        e_fine: EtchingResult = res_fine.module_outputs["etching"]

        assert isinstance(e_fine, EtchingResult)
        assert e_fine.mean_etch_amount > 0.0
        assert e_fine.max_etch_amount >= e_fine.mean_etch_amount

        rel_coarse_fine = abs(e_coarse.mean_etch_amount - e_fine.mean_etch_amount) / e_fine.mean_etch_amount
        rel_mid_fine = abs(e_mid.mean_etch_amount - e_fine.mean_etch_amount) / e_fine.mean_etch_amount
        assert rel_coarse_fine < 0.05
        assert rel_mid_fine < 0.03

        valid = ~np.isnan(e_fine.radial_etch_amount.mean)
        rad_rel = np.linalg.norm(
            e_mid.radial_etch_amount.mean[valid] - e_fine.radial_etch_amount.mean[valid]
        ) / np.linalg.norm(e_fine.radial_etch_amount.mean[valid])
        assert rad_rel < 0.05

    def test_flow_rate_shear_and_impingement_scaling_trends(self) -> None:
        base_cfg = SimConfig(
            grid_resolution=44,
            output_fps=20.0,
            keyframe_fps=10.0,
            etching_global_scale=1.5,
            etching_tau_s=0.35,
            etching_saturation_thickness_um=30.0,
            etching_shear_coeff=0.0,
            etching_impingement_bonus=1.0,
        )

        # 1. Higher flow rate yields higher mean etching amount
        res_low_q = run_simulation(
            _dispense_recipe("low_q", flow_rate_ml_min=400.0, rpm=500.0, duration_s=0.4),
            MachineConfig.eos(),
            base_cfg,
            modules=[EtchingModule()],
        )
        res_high_q = run_simulation(
            _dispense_recipe("high_q", flow_rate_ml_min=2200.0, rpm=500.0, duration_s=0.4),
            MachineConfig.eos(),
            base_cfg,
            modules=[EtchingModule()],
        )
        e_low_q: EtchingResult = res_low_q.module_outputs["etching"]
        e_high_q: EtchingResult = res_high_q.module_outputs["etching"]
        assert e_high_q.mean_etch_amount > e_low_q.mean_etch_amount

        # 2. Shear mass-transfer enhancement increases outer-radius etch at high RPM
        shear_cfg = replace(base_cfg, etching_shear_coeff=0.05)
        low_rpm_recipe = _dispense_recipe("low_rpm", flow_rate_ml_min=1500.0, rpm=200.0, duration_s=0.4)
        hi_rpm_recipe = _dispense_recipe("hi_rpm", flow_rate_ml_min=1500.0, rpm=1500.0, duration_s=0.4)
        e_no_shear: EtchingResult = run_simulation(
            hi_rpm_recipe, MachineConfig.eos(), base_cfg, modules=[EtchingModule()]
        ).module_outputs["etching"]
        e_with_shear: EtchingResult = run_simulation(
            hi_rpm_recipe, MachineConfig.eos(), shear_cfg, modules=[EtchingModule()]
        ).module_outputs["etching"]
        assert e_with_shear.mean_etch_amount > e_no_shear.mean_etch_amount
        valid = ~np.isnan(e_with_shear.radial_etch_amount.mean)
        assert np.all(
            e_with_shear.radial_etch_amount.mean[valid] >= e_no_shear.radial_etch_amount.mean[valid]
        )

        # High RPM with shear enhancement raises outer-radius shear-driven etch vs low RPM
        e_low_rpm_shear: EtchingResult = run_simulation(
            low_rpm_recipe, MachineConfig.eos(), shear_cfg, modules=[EtchingModule()]
        ).module_outputs["etching"]
        assert e_with_shear.mean_etch_amount > e_low_rpm_shear.mean_etch_amount

        # 3. Impingement bonus increases max etch near nozzle impact
        imp_cfg = replace(base_cfg, etching_impingement_bonus=3.0)
        e_with_imp: EtchingResult = run_simulation(
            _dispense_recipe("imp", flow_rate_ml_min=1500.0, rpm=500.0, duration_s=0.4),
            MachineConfig.eos(),
            imp_cfg,
            modules=[EtchingModule()],
        ).module_outputs["etching"]
        e_no_imp: EtchingResult = run_simulation(
            _dispense_recipe("no_imp", flow_rate_ml_min=1500.0, rpm=500.0, duration_s=0.4),
            MachineConfig.eos(),
            base_cfg,
            modules=[EtchingModule()],
        ).module_outputs["etching"]
        assert e_with_imp.max_etch_amount > e_no_imp.max_etch_amount

    def test_zero_flow_spin_dry_stops_etching_when_dry_and_is_monotonic(self) -> None:
        recipe = Recipe(
            name="dispense_then_dry",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.dhf(),
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=2000.0),
                    steps=[],
                    fluid=FluidProperties(
                        name="FastDry",
                        viscosity_mpa_s=0.8,
                        surface_tension_mn_m=21.7,
                        evaporation_rate_um_s=40.0,
                    ),
                ),
            ],
        )
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            report_log_interval_s=0.05,
            etching_global_scale=1.0,
            etching_saturation_thickness_um=10.0,
        )
        result = run_simulation(recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()])
        etch_res: EtchingResult = result.module_outputs["etching"]

        assert np.all(np.isfinite(etch_res.final_etch_amount))
        assert np.all(etch_res.final_etch_amount >= 0.0)
        assert np.all(np.diff(etch_res.mean_etch_history) >= -1e-12)
        assert len(etch_res.keyframes) >= 2
        assert isinstance(etch_res.keyframes[0], EtchingKeyframe)

        # Once the wafer is completely dry, cumulative mean etch plateaus
        assert result.final_wet_coverage_pct == pytest.approx(0.0)
        assert etch_res.mean_etch_history[-1] == pytest.approx(etch_res.mean_etch_history[-2], abs=1e-9)

    def test_etching_module_imports_zero_gui_frameworks(self) -> None:
        code = (
            "import sys, eos_sim.physics.etching; "
            "forbidden = {'tkinter', '_tkinter', 'streamlit', 'plotly', 'matplotlib', 'PyQt5', 'PyQt6'}; "
            "found = sorted(forbidden & set(sys.modules)); "
            "assert not found, f'Forbidden GUI imports detected: {found}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


class TestEtchingExportsVideoAndJobs:
    def test_etching_csv_png_streaming_video_and_background_job(self, tmp_path: Path) -> None:
        recipe = _dispense_recipe("etch_export", flow_rate_ml_min=1500.0, rpm=600.0, duration_s=0.4)
        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=10.0)

        mp4_path = tmp_path / "etch_stream.mp4"
        res_vid, out_vid = export_etching_video(
            mp4_path, recipe, MachineConfig.eos(), cfg, frame_size=(320, 320)
        )
        assert out_vid.exists() and out_vid.stat().st_size > 0
        assert "etching" in res_vid.module_outputs

        cap = cv2.VideoCapture(str(out_vid))
        assert cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count >= 3

        csv_path = export_etching_radial_csv(tmp_path / "etch_radial.csv", res_vid)
        png_path = render_etching_summary_png(tmp_path / "etch_summary.png", res_vid, dpi=90)
        assert csv_path.exists() and csv_path.stat().st_size > 0
        assert png_path.exists() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(res_vid.module_outputs["etching"].radial_etch_amount.r_centers_mm)
        assert "etch_amount_mean" in rows[0]

        bg_mp4 = tmp_path / "bg_etch.mp4"
        with BackgroundJobManager(max_workers=1) as mgr:
            jid = mgr.submit_simulation(
                recipe,
                MachineConfig.eos(),
                cfg,
                enable_etching=True,
                output_etching_video_path=bg_mp4,
                video_frame_size=(320, 320),
            )
            deadline = time.monotonic() + 30.0
            snap = mgr.get_status(jid)
            while snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
                assert time.monotonic() < deadline
                time.sleep(0.1)
                snap = mgr.get_status(jid)
            assert snap.status == JobStatus.COMPLETED, snap.error
            assert snap.etching_video_path == bg_mp4
            assert bg_mp4.exists() and bg_mp4.stat().st_size > 0
            bg_res = mgr.get_result(jid)
            assert bg_res is not None
            assert isinstance(bg_res.module_outputs.get("etching"), EtchingResult)
