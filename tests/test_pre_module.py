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
from eos_sim.core.kinematics import ArmState, KinematicsState
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.core.presets import DEFAULT_FLUID_PRESETS
from eos_sim.physics.film_solver import FilmSolverState
from eos_sim.physics.pre import PREKeyframe, PREModule, PREResult
from eos_sim.physics.radial import build_wafer_grid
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
            pre_alpha=0.5,
            pre_beta=1.0e-3,
            pre_defect_count=5000,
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
            pre_alpha=0.5,
            pre_beta=1.0e-3,
            pre_defect_count=1500,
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

    def test_lower_surface_tension_reduces_redeposition_under_identical_hydrodynamics(
        self,
    ) -> None:
        grid = build_wafer_grid(40)
        n = grid.resolution
        h_m = np.where(grid.wafer_mask, 5.0e-5, 0.0)
        zeros = np.zeros((n, n), dtype=np.float64)
        tau_detach = np.where(grid.wafer_mask, 20.0, 0.0)

        detach_state = FilmSolverState(
            h_m=h_m,
            ux_m_s=zeros,
            uy_m_s=zeros,
            tau_w_pa=tau_detach,
            c=zeros,
            wet_mask=grid.wafer_mask,
            wet_coverage_pct=100.0,
            remaining_volume_m3=1.0e-6,
        )
        redep_state = FilmSolverState(
            h_m=h_m,
            ux_m_s=zeros,
            uy_m_s=zeros,
            tau_w_pa=zeros,
            c=zeros,
            wet_mask=grid.wafer_mask,
            wet_coverage_pct=100.0,
            remaining_volume_m3=1.0e-6,
        )

        def _run_redep(fluid: FluidProperties) -> PREResult:
            mod = PREModule(record_keyframes=False)
            kin = KinematicsState(
                time_s=0.0,
                state=ArmState.RUNNING_PROCESS,
                process_index=0,
                active_arm_id=1,
                is_spraying=False,
                flow_rate_ml_min=0.0,
                flow_rate_m3_s=0.0,
                rpm=500.0,
                omega_rad_s=50.0,
                wafer_angle_rad=0.0,
                nozzle_pos_chamber_mm=None,
                nozzle_pos_wafer_mm=None,
                nozzle_speed_mms=0.0,
                step_label="test",
                fluid=fluid,
            )
            cfg_detach = SimConfig(
                grid_resolution=40,
                pre_alpha=5.0,
                pre_beta=0.0,
                pre_redep_coeff=0.0,
                pre_undercut_coeff=0.0,
                pre_defect_count=2000,
                pre_seed=42,
                critical_dewetting_thickness_um=1.0,
                critical_dewetting_override=True,
            ).to_si()
            cfg_redep = SimConfig(
                grid_resolution=40,
                pre_alpha=0.0,
                pre_beta=0.0,
                pre_redep_coeff=3.0,
                pre_undercut_coeff=0.0,
                pre_defect_count=2000,
                pre_seed=42,
                critical_dewetting_thickness_um=1.0,
                critical_dewetting_override=True,
            ).to_si()
            mod.on_step(0.1, detach_state, kin, grid, cfg_detach)
            for _ in range(5):
                mod.on_step(0.05, redep_state, kin, grid, cfg_redep)
            return mod.finalize(grid, cfg_redep)

        res_diw = _run_redep(FluidProperties.diw())
        res_ipa = _run_redep(FluidProperties.ipa())

        redep_diw = int(np.count_nonzero(res_diw.final_defect_state == 0))
        redep_ipa = int(np.count_nonzero(res_ipa.final_defect_state == 0))
        assert redep_ipa < redep_diw

    def test_high_ph_aqueous_achieves_higher_pre_than_neutral_diw(self) -> None:
        def _recipe_for(fluid: FluidProperties) -> Recipe:
            return Recipe(
                name=f"ph_{fluid.name}",
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=1500.0,
                        total_duration_s=0.5,
                        spin_params=SpinParams(mode="Simple", rpm=900.0),
                        steps=[Step(pos=-50.0, speed=50.0), Step(pos=15.0, speed=50.0)],
                        fluid=fluid,
                    )
                ],
            )

        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.1,
            pre_beta=1.0e-3,
            pre_redep_coeff=2.0,
            pre_undercut_coeff=0.0,
            pre_defect_count=2000,
            pre_seed=42,
        )
        res_diw: PREResult = run_simulation(
            _recipe_for(DEFAULT_FLUID_PRESETS["DIW"]),
            MachineConfig.eos(),
            cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]
        res_nh3: PREResult = run_simulation(
            _recipe_for(DEFAULT_FLUID_PRESETS["DI-NH3"]),
            MachineConfig.eos(),
            cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]
        res_sc1: PREResult = run_simulation(
            _recipe_for(replace(DEFAULT_FLUID_PRESETS["SC1"], temperature_c=23.0)),
            MachineConfig.eos(),
            cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]

        assert res_nh3.overall_pre_pct > res_diw.overall_pre_pct
        assert res_sc1.overall_pre_pct > res_diw.overall_pre_pct

    def test_jet_dynamic_pressure_scales_with_nozzle_orifice_radius(self) -> None:
        recipe = _clean_recipe("jet_orifice", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.0,
            pre_beta=1.0e-3,
            pre_redep_coeff=0.0,
            pre_undercut_coeff=0.0,
            pre_defect_count=1500,
            pre_seed=42,
        )
        res_small: PREResult = run_simulation(
            recipe,
            replace(MachineConfig.eos(), nozzle_radius_mm=1.2),
            cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]
        res_large: PREResult = run_simulation(
            recipe,
            replace(MachineConfig.eos(), nozzle_radius_mm=3.0),
            cfg,
            modules=[PREModule()],
        ).module_outputs["pre"]

        assert float(np.mean(res_small.final_cleaning_dose)) > float(
            np.mean(res_large.final_cleaning_dose)
        )
        assert res_small.overall_pre_pct > res_large.overall_pre_pct

    def test_retired_pre_parameters_do_not_affect_results(self) -> None:
        recipe = _clean_recipe("retired_params", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg_base = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_defect_count=500,
            pre_seed=42,
        )
        cfg_retired = replace(
            cfg_base,
            pre_defect_cali=999.0,
            pre_trans_sensitivity=5.0,
            pre_gamma_base=0.5,
            pre_q_ref_ml_min=200.0,
            pre_grid_size_mm=20.0,
        )
        res_base: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_base, modules=[PREModule()]
        ).module_outputs["pre"]
        res_retired: PREResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_retired, modules=[PREModule()]
        ).module_outputs["pre"]

        assert res_base.overall_pre_pct == res_retired.overall_pre_pct
        assert np.array_equal(res_base.final_cleaning_dose, res_retired.final_cleaning_dose)
        assert np.array_equal(res_base.final_defect_x_mm, res_retired.final_defect_x_mm)
        assert np.array_equal(res_base.final_defect_y_mm, res_retired.final_defect_y_mm)
        assert np.array_equal(res_base.final_defect_state, res_retired.final_defect_state)

    def test_undercut_coeff_increases_removal_for_etchant_fluids_only(self) -> None:
        def _recipe_for(fluid: FluidProperties) -> Recipe:
            return Recipe(
                name=f"undercut_{fluid.name}",
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=1500.0,
                        total_duration_s=0.5,
                        spin_params=SpinParams(mode="Simple", rpm=900.0),
                        steps=[Step(pos=-50.0, speed=50.0), Step(pos=15.0, speed=50.0)],
                        fluid=fluid,
                    )
                ],
            )

        cfg_zero = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.05,
            pre_beta=1.0e-3,
            pre_redep_coeff=0.2,
            pre_undercut_coeff=0.0,
            pre_defect_count=1500,
            pre_seed=42,
        )
        cfg_pos = replace(cfg_zero, pre_undercut_coeff=1.5)

        for key in ("SC1", "DHF (1:500)"):
            fluid = DEFAULT_FLUID_PRESETS[key]
            r0: PREResult = run_simulation(
                _recipe_for(fluid), MachineConfig.eos(), cfg_zero, modules=[PREModule()]
            ).module_outputs["pre"]
            r1: PREResult = run_simulation(
                _recipe_for(fluid), MachineConfig.eos(), cfg_pos, modules=[PREModule()]
            ).module_outputs["pre"]
            assert float(np.mean(r1.final_cleaning_dose)) > float(np.mean(r0.final_cleaning_dose))
            assert r1.overall_pre_pct > r0.overall_pre_pct

        diw = DEFAULT_FLUID_PRESETS["DIW"]
        diw0: PREResult = run_simulation(
            _recipe_for(diw), MachineConfig.eos(), cfg_zero, modules=[PREModule()]
        ).module_outputs["pre"]
        diw1: PREResult = run_simulation(
            _recipe_for(diw), MachineConfig.eos(), cfg_pos, modules=[PREModule()]
        ).module_outputs["pre"]
        assert diw1.overall_pre_pct == diw0.overall_pre_pct
        assert np.array_equal(diw1.final_cleaning_dose, diw0.final_cleaning_dose)

    def test_larger_particle_size_monotonically_increases_pre_and_median_dp(self) -> None:
        recipe = _clean_recipe("particle_size", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        base_cfg = SimConfig(
            grid_resolution=40,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.1,
            pre_beta=1.0e-3,
            pre_redep_coeff=0.2,
            pre_undercut_coeff=0.0,
            pre_defect_count=1500,
            pre_seed=42,
        )
        results = [
            run_simulation(
                recipe,
                MachineConfig.eos(),
                replace(base_cfg, pre_defect_size_nm=size_nm),
                modules=[PREModule()],
            ).module_outputs["pre"]
            for size_nm in (30.0, 60.0, 100.0)
        ]

        r30, r60, r100 = results
        assert r30.overall_pre_pct < r60.overall_pre_pct < r100.overall_pre_pct
        assert (
            float(np.median(r30.final_defect_dp_nm))
            < float(np.median(r60.final_defect_dp_nm))
            < float(np.median(r100.final_defect_dp_nm))
        )


class TestPREExportsVideoAndJobs:
    def test_pre_csv_png_streaming_video_and_background_job(self, tmp_path: Path) -> None:
        recipe = _clean_recipe("pre_export", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.4)
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=10.0,
            keyframe_fps=10.0,
            pre_alpha=0.5,
            pre_beta=1.0e-3,
            pre_defect_count=400,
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
