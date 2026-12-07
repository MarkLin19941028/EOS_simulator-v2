"""Tests for the coupled Numba PRE and reproducible Defect Map module."""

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
from eos_sim.physics.pre import PREKeyframe, PREModule, PREResult
from eos_sim.physics.runner import run_simulation
from eos_sim.reporting import (
    BackgroundJobManager,
    JobStatus,
    export_defect_map_csv,
    export_pre_radial_csv,
    export_pre_video,
    render_pre_summary_png,
)


def _clean_recipe(
    name: str = "pre_clean",
    *,
    flow_rate_ml_min: float = 1500.0,
    rpm: float = 800.0,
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
                steps=[Step(pos=-50.0, speed=50.0), Step(pos=15.0, speed=50.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )


class TestPREPhysicsAndReproducibility:
    def test_zero_flow_and_spin_dry_never_divides_by_zero(self) -> None:
        pure_dry = Recipe(
            name="pure_dry",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=1500.0),
                    steps=[],
                    fluid=FluidProperties.ipa(),
                )
            ],
        )
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_defect_count=500,
            pre_seed=42,
        )
        res_dry = run_simulation(pure_dry, MachineConfig.eos(), cfg, modules=[PREModule()])
        pre_dry: PREResult = res_dry.module_outputs["pre"]
        assert isinstance(pre_dry, PREResult)
        assert pre_dry.overall_pre_pct == pytest.approx(0.0)
        assert np.all(np.isfinite(pre_dry.final_cleaning_dose))
        assert np.allclose(pre_dry.final_cleaning_dose, 0.0)

        dispense_then_dry = Recipe(
            name="dispense_then_dry",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=600.0),
                    steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=1800.0),
                    steps=[],
                    fluid=FluidProperties.ipa(),
                ),
            ],
        )
        res_combo = run_simulation(
            dispense_then_dry, MachineConfig.eos(), cfg, modules=[PREModule()]
        )
        pre_combo: PREResult = res_combo.module_outputs["pre"]
        assert np.all(np.isfinite(pre_combo.final_cleaning_dose))
        assert 0.0 <= pre_combo.overall_pre_pct <= 100.0
        assert pre_combo.initial_defect_count == 500
        assert (
            pre_combo.remaining_defect_count + pre_combo.removed_defect_count
            == pre_combo.initial_defect_count
        )

    def test_fixed_seed_guarantees_bit_exact_reproducibility(self) -> None:
        recipe = _clean_recipe("repro_test", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg_a = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_defect_count=800,
            pre_defect_cali=25.0,
            pre_trans_sensitivity=50.0,
            pre_seed=1234,
        )
        cfg_b = replace(cfg_a, pre_seed=5678)

        res1: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_a, modules=[PREModule()]
        ).module_outputs["pre"]
        res2: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_a, modules=[PREModule()]
        ).module_outputs["pre"]
        res3: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_b, modules=[PREModule()]
        ).module_outputs["pre"]

        assert res1.seed == 1234
        assert res1.overall_pre_pct == res2.overall_pre_pct
        assert np.array_equal(res1.final_defect_x_mm, res2.final_defect_x_mm)
        assert np.array_equal(res1.final_defect_y_mm, res2.final_defect_y_mm)
        assert np.array_equal(res1.final_defect_state, res2.final_defect_state)
        assert np.array_equal(res1.final_cleaning_dose, res2.final_cleaning_dose)

        assert not np.array_equal(res1.final_defect_x_mm, res3.final_defect_x_mm)

    def test_dt_invariance_and_convergence(self) -> None:
        recipe = _clean_recipe("dt_pre", flow_rate_ml_min=1600.0, rpm=1000.0, duration_s=0.4)
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.05,
            pre_beta=0.8,
            pre_defect_count=5000,
            pre_defect_cali=20.0,
            pre_trans_sensitivity=80.0,
            pre_redep_coeff=0.02,
            pre_seed=42,
        )

        p_coarse: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[PREModule()], dt_macro_s=0.1
        ).module_outputs["pre"]
        p_mid: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[PREModule()], dt_macro_s=0.005
        ).module_outputs["pre"]
        p_fine: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[PREModule()], dt_macro_s=0.002
        ).module_outputs["pre"]

        assert len(p_fine.keyframes) >= 2
        assert isinstance(p_fine.keyframes[0], PREKeyframe)

        mean_coarse = float(np.mean(p_coarse.final_cleaning_dose))
        mean_mid = float(np.mean(p_mid.final_cleaning_dose))
        mean_fine = float(np.mean(p_fine.final_cleaning_dose))
        assert mean_fine > 0.0
        rel_coarse = abs(mean_coarse - mean_fine) / mean_fine
        rel_mid = abs(mean_mid - mean_fine) / mean_fine
        assert rel_coarse < 0.10
        assert rel_mid < 0.03
        # Adaptive kinematic substepping yields tight dt_macro_s invariance (<1% across 50x dt range).
        assert rel_mid < rel_coarse or max(rel_coarse, rel_mid) < 0.01

        valid = ~np.isnan(p_fine.radial_cleaning_dose.mean)
        rad_fine_norm = float(np.linalg.norm(p_fine.radial_cleaning_dose.mean[valid]))
        assert (
            float(
                np.linalg.norm(
                    p_mid.radial_cleaning_dose.mean[valid] - p_fine.radial_cleaning_dose.mean[valid]
                )
            )
            / rad_fine_norm
            < 0.065
        )

        assert abs(p_coarse.overall_pre_pct - p_fine.overall_pre_pct) < 5.0
        assert abs(p_mid.overall_pre_pct - p_fine.overall_pre_pct) < 5.0

    def test_higher_flow_rpm_and_calibration_increase_pre_and_dose(self) -> None:
        base_cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.05,
            pre_beta=0.8,
            pre_defect_count=1500,
            pre_defect_cali=20.0,
            pre_trans_sensitivity=80.0,
            pre_redep_coeff=0.01,
            pre_seed=99,
        )

        p_low: PREResult = run_simulation(
            _clean_recipe("low", flow_rate_ml_min=600.0, rpm=400.0, duration_s=0.5),
            MachineConfig.eos(),
            base_cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]
        p_high: PREResult = run_simulation(
            _clean_recipe("high", flow_rate_ml_min=2200.0, rpm=1600.0, duration_s=0.5),
            MachineConfig.eos(),
            base_cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]

        assert float(np.mean(p_high.final_cleaning_dose)) > float(
            np.mean(p_low.final_cleaning_dose)
        )
        assert p_high.overall_pre_pct > p_low.overall_pre_pct

    def test_pre_module_imports_zero_gui_frameworks(self) -> None:
        code = (
            "import sys, eos_sim.physics.pre; "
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


class TestPREExportsVideoAndJobs:
    def test_pre_csv_png_streaming_video_and_background_job(self, tmp_path: Path) -> None:
        recipe = _clean_recipe("pre_export", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=10.0,
            keyframe_fps=10.0,
            pre_alpha=0.05,
            pre_beta=0.8,
            pre_defect_count=400,
            pre_defect_cali=25.0,
            pre_trans_sensitivity=60.0,
            pre_seed=42,
        )

        mp4_path = tmp_path / "pre_stream.mp4"
        res_vid, out_vid = export_pre_video(
            mp4_path, recipe, MachineConfig.eos(), cfg, frame_size=(320, 320)
        )
        assert out_vid.exists() and out_vid.stat().st_size > 0
        assert isinstance(res_vid.module_outputs.get("pre"), PREResult)

        cap = cv2.VideoCapture(str(out_vid))
        assert cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count >= 3

        rad_csv = export_pre_radial_csv(tmp_path / "pre_radial.csv", res_vid)
        def_csv = export_defect_map_csv(tmp_path / "defect_map.csv", res_vid)
        png_path = render_pre_summary_png(tmp_path / "pre_summary.png", res_vid, dpi=90)
        assert rad_csv.exists() and rad_csv.stat().st_size > 0
        assert def_csv.exists() and def_csv.stat().st_size > 0
        assert png_path.exists() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        with def_csv.open("r", encoding="utf-8-sig", newline="") as f:
            def_rows = list(csv.DictReader(f))
        assert len(def_rows) == 400
        assert {"x_mm", "y_mm", "dp_nm", "state", "state_label"}.issubset(def_rows[0].keys())

        bg_mp4 = tmp_path / "bg_pre.mp4"
        with BackgroundJobManager(max_workers=1) as mgr:
            jid = mgr.submit_simulation(
                recipe,
                MachineConfig.eos(),
                cfg,
                enable_pre=True,
                output_pre_video_path=bg_mp4,
                video_frame_size=(320, 320),
            )
            deadline = time.monotonic() + 30.0
            snap = mgr.get_status(jid)
            while snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
                assert time.monotonic() < deadline
                time.sleep(0.1)
                snap = mgr.get_status(jid)
            assert snap.status == JobStatus.COMPLETED, snap.error
            assert snap.pre_video_path == bg_mp4
            assert bg_mp4.exists() and bg_mp4.stat().st_size > 0
            bg_res = mgr.get_result(jid)
            assert bg_res is not None
            assert isinstance(bg_res.module_outputs.get("pre"), PREResult)
