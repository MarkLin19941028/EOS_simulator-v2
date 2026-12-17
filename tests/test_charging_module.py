"""Tests for coupled SI Charging (KPFM Surface Potential) module, exports, and jobs."""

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
from eos_sim.physics.charging import ChargingKeyframe, ChargingModule, ChargingResult
from eos_sim.physics.runner import run_simulation
from eos_sim.reporting import (
    BackgroundJobManager,
    JobStatus,
    export_charging_radial_csv,
    export_charging_video,
    render_charging_summary_png,
)


def _diw_charge_recipe(
    name: str = "diw_charge",
    *,
    flow_rate_ml_min: float = 1500.0,
    rpm: float = 1000.0,
    duration_s: float = 0.4,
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
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=15.0, speed=40.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )


class TestChargingPhysicsInvariants:
    def test_dt_convergence_and_diffusion_stability(self) -> None:
        recipe = Recipe(
            name="dt_charge",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[Step(pos=-50.0, speed=40.0), Step(pos=15.0, speed=40.0)],
                    fluid=replace(FluidProperties.diw(), conductivity_s_m=5.0e-12),
                )
            ],
        )
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            charging_efficiency=-1.0e-7,
            charging_rpm_factor=5.0,
            surface_diffusion_coeff=0.2,
        )

        c_coarse: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()], dt_macro_s=0.1
        ).module_outputs["charging"]
        c_mid: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()], dt_macro_s=0.005
        ).module_outputs["charging"]
        c_fine: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()], dt_macro_s=0.002
        ).module_outputs["charging"]

        assert isinstance(c_fine, ChargingResult)
        assert len(c_fine.keyframes) >= 2
        assert isinstance(c_fine.keyframes[0], ChargingKeyframe)
        assert c_fine.mean_potential_v < 0.0
        assert c_fine.max_abs_potential_v > 0.0

        rel_coarse = abs(c_coarse.mean_potential_v - c_fine.mean_potential_v) / abs(
            c_fine.mean_potential_v
        )
        rel_mid = abs(c_mid.mean_potential_v - c_fine.mean_potential_v) / abs(
            c_fine.mean_potential_v
        )
        assert rel_coarse < 0.12
        assert rel_mid < 0.05
        # Adaptive kinematic substepping yields tight dt_macro_s invariance (<1% across 50x dt range).
        assert rel_mid < rel_coarse or max(rel_coarse, rel_mid) < 0.01

        # High diffusivity stays strictly finite and bounded with adaptive sub-stepping
        hi_diff_cfg = replace(cfg, surface_diffusion_coeff=1.0, grid_resolution=60)
        c_diff: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), hi_diff_cfg, modules=[ChargingModule()]
        ).module_outputs["charging"]
        assert np.all(np.isfinite(c_diff.final_surface_potential_v))
        assert c_diff.max_abs_potential_v < 1.0e6

        # Intermediate-conductivity relaxing fluid (tau_e ~ 7 ms ~ dt) stays dt-invariant
        mid_cond_recipe = Recipe(
            name="mid_cond_dt",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[Step(pos=-50.0, speed=40.0), Step(pos=15.0, speed=40.0)],
                    fluid=FluidProperties(
                        name="MidCond",
                        density_kg_m3=998.0,
                        viscosity_mpa_s=1.0,
                        surface_tension_mn_m=72.8,
                        evaporation_rate_um_s=0.0,
                        conductivity_s_m=1.0e-7,
                        relative_permittivity=80.0,
                    ),
                )
            ],
        )
        mc_coarse: ChargingResult = run_simulation(
            mid_cond_recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()], dt_macro_s=0.1
        ).module_outputs["charging"]
        mc_fine: ChargingResult = run_simulation(
            mid_cond_recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()], dt_macro_s=0.002
        ).module_outputs["charging"]
        assert mc_fine.mean_potential_v < 0.0
        assert (
            abs(mc_coarse.mean_potential_v - mc_fine.mean_potential_v)
            / abs(mc_fine.mean_potential_v)
            < 0.12
        )

    def test_grid_resolution_invariance(self) -> None:
        recipe = _diw_charge_recipe("grid_inv", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg_40 = SimConfig(grid_resolution=40, output_fps=20.0, keyframe_fps=10.0)
        cfg_60 = replace(cfg_40, grid_resolution=60)

        c_40: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_40, modules=[ChargingModule()]
        ).module_outputs["charging"]
        c_60: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_60, modules=[ChargingModule()]
        ).module_outputs["charging"]

        assert c_40.mean_potential_v < 0.0 and c_60.mean_potential_v < 0.0
        rel_diff = abs(c_40.mean_potential_v - c_60.mean_potential_v) / abs(c_60.mean_potential_v)
        assert rel_diff < 0.25

        valid = (~np.isnan(c_40.radial_surface_potential_v.mean)) & (
            ~np.isnan(c_60.radial_surface_potential_v.mean)
        )
        assert np.any(valid)

    def test_per_process_fluid_conductivity_switching_neutralizes_charge(self) -> None:
        cfg = SimConfig(grid_resolution=40, output_fps=20.0, keyframe_fps=10.0)

        diw_only = _diw_charge_recipe("diw_only", flow_rate_ml_min=1500.0, rpm=1000.0, duration_s=0.4)
        diw_then_dhf = Recipe(
            name="diw_then_dhf",
            spin_dir="ccw",
            processes=[
                diw_only.processes[0],
                Process(
                    arm_id=2,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=800.0),
                    steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.dhf(),  # high conductivity -> rapid dielectric relaxation
                ),
            ],
        )
        diw_then_dry = Recipe(
            name="diw_then_dry",
            spin_dir="ccw",
            processes=[
                diw_only.processes[0],
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=0.5,
                    spin_params=SpinParams(mode="Simple", rpm=1800.0),
                    steps=[],
                    fluid=FluidProperties(
                        name="DrySpin",
                        viscosity_mpa_s=1.0,
                        surface_tension_mn_m=72.8,
                        evaporation_rate_um_s=40.0,
                        conductivity_s_m=5.0e-9,
                        relative_permittivity=80.0,
                    ),
                ),
            ],
        )

        res_diw: ChargingResult = run_simulation(
            diw_only, MachineConfig.eos(), cfg, modules=[ChargingModule()]
        ).module_outputs["charging"]
        res_dhf: ChargingResult = run_simulation(
            diw_then_dhf, MachineConfig.eos(), cfg, modules=[ChargingModule()]
        ).module_outputs["charging"]
        res_dry: ChargingResult = run_simulation(
            diw_then_dry, MachineConfig.eos(), cfg, modules=[ChargingModule()]
        ).module_outputs["charging"]

        # Conductive DHF neutralizes accumulated DIW surface charge
        assert abs(res_dhf.mean_potential_v) < 0.25 * abs(res_diw.mean_potential_v)
        # Dry spin preserves trapped surface potential once liquid film dries/spins off
        assert abs(res_dry.mean_potential_v) > abs(res_dhf.mean_potential_v)
        assert np.all(np.isfinite(res_dry.final_surface_potential_v))

    def test_charging_module_imports_zero_gui_frameworks(self) -> None:
        code = (
            "import sys, eos_sim.physics.charging; "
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


class TestChargingExportsVideoAndJobs:
    def test_charging_csv_png_streaming_video_and_background_job(self, tmp_path: Path) -> None:
        recipe = _diw_charge_recipe("chg_export", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=10.0)

        mp4_path = tmp_path / "charging_stream.mp4"
        res_vid, out_vid = export_charging_video(
            mp4_path, recipe, MachineConfig.eos(), cfg, frame_size=(320, 320)
        )
        assert out_vid.exists() and out_vid.stat().st_size > 0
        assert isinstance(res_vid.module_outputs.get("charging"), ChargingResult)

        cap = cv2.VideoCapture(str(out_vid))
        assert cap.isOpened()
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count >= 3

        csv_path = export_charging_radial_csv(tmp_path / "charging_radial.csv", res_vid)
        png_path = render_charging_summary_png(tmp_path / "charging_summary.png", res_vid, dpi=90)
        assert csv_path.exists() and csv_path.stat().st_size > 0
        assert png_path.exists() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert (
            len(rows)
            == len(res_vid.module_outputs["charging"].radial_surface_potential_v.r_centers_mm)
        )
        assert "surface_potential_mean_v" in rows[0]

        bg_mp4 = tmp_path / "bg_charging.mp4"
        with BackgroundJobManager(max_workers=1) as mgr:
            jid = mgr.submit_simulation(
                recipe,
                MachineConfig.eos(),
                cfg,
                enable_charging=True,
                output_charging_video_path=bg_mp4,
                video_frame_size=(320, 320),
            )
            deadline = time.monotonic() + 30.0
            snap = mgr.get_status(jid)
            while snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
                assert time.monotonic() < deadline
                time.sleep(0.1)
                snap = mgr.get_status(jid)
            assert snap.status == JobStatus.COMPLETED, snap.error
            assert snap.charging_video_path == bg_mp4
            assert bg_mp4.exists() and bg_mp4.stat().st_size > 0
            bg_res = mgr.get_result(jid)
            assert bg_res is not None
            assert isinstance(bg_res.module_outputs.get("charging"), ChargingResult)
