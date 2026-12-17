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


class TestRinseTailAndThermalLeveque:
    def test_dhf_to_diw_rinse_tail_etches_outer_wafer_while_center_quenches_first(self) -> None:
        cfg = SimConfig(
            grid_resolution=48,
            output_fps=20.0,
            keyframe_fps=20.0,
            etching_global_scale=2.0,
            etching_tau_s=1.0,
            etching_saturation_thickness_um=20.0,
            etching_shear_coeff=0.0,
            etching_impingement_bonus=1.0,
        )
        machine = MachineConfig.eos()
        center_pos = machine.arms[1].center_pos_percent
        dhf_proc = Process(
            arm_id=1,
            flow_rate_ml_min=1500.0,
            total_duration_s=0.4,
            spin_params=SpinParams(mode="Simple", rpm=500.0),
            start_from_center=False,
            steps=[Step(pos=center_pos, speed=100.0)],
            fluid=FluidProperties.dhf(),
        )
        diw_proc = Process(
            arm_id=1,
            flow_rate_ml_min=1500.0,
            total_duration_s=0.6,
            spin_params=SpinParams(mode="Simple", rpm=500.0),
            start_from_center=False,
            steps=[Step(pos=center_pos, speed=100.0)],
            fluid=FluidProperties.diw(),
        )
        from eos_sim.core.kinematics import build_kinematics_timeline
        from eos_sim.physics.radial import build_wafer_grid

        recipe = Recipe(name="dhf_to_diw", spin_dir="ccw", processes=[dhf_proc, diw_proc])
        timeline = build_kinematics_timeline(recipe, machine, cfg)
        res_dhf_diw = run_simulation(
            recipe,
            machine,
            cfg,
            modules=[EtchingModule()],
            dt_macro_s=0.05,
        )
        e_rinse: EtchingResult = res_dhf_diw.module_outputs["etching"]
        kfs = e_rinse.keyframes
        diw_kfs = [
            k
            for k in kfs
            if (st := timeline.sample(k.time_s)).fluid is not None and st.fluid.name == "DIW"
        ]
        assert len(diw_kfs) >= 2
        kf_switch = diw_kfs[0]
        kf_end = diw_kfs[-1]
        kf_prev = diw_kfs[-2]

        grid = build_wafer_grid(resolution=48, wafer_radius_m=0.15)
        r_mm = np.hypot(grid.x_m, grid.y_m) * 1000.0
        center_mask = grid.wafer_mask & (r_mm <= 20.0)
        outer_mask = grid.wafer_mask & (r_mm >= 90.0)

        delta_map = kf_end.etch_amount.astype(np.float64) - kf_switch.etch_amount.astype(np.float64)
        outer_delta = float(np.mean(delta_map[outer_mask]))
        center_delta = float(np.mean(delta_map[center_mask]))

        # Outer wafer continues etching during DIW displacement (rinse-tail), more than center
        assert outer_delta > 0.01
        assert outer_delta > center_delta
        # By the end of DIW rinse, etching decays to ~0
        assert (kf_end.mean_etch_amount - kf_prev.mean_etch_amount) < 1e-3

    def test_leveque_one_third_shear_scaling(self) -> None:
        from eos_sim.core.kinematics import build_kinematics_timeline
        from eos_sim.physics.film_solver import FilmSolverState
        from eos_sim.physics.radial import build_wafer_grid

        grid = build_wafer_grid(resolution=24, wafer_radius_m=0.15)
        shape = (24, 24)
        h_m = np.full(shape, 50e-6, dtype=np.float64)
        c = np.ones(shape, dtype=np.float64)
        t_film_k = np.full(shape, 296.15, dtype=np.float64)
        zeros = np.zeros(shape, dtype=np.float64)
        wet_mask = grid.wafer_mask.copy()

        kin = build_kinematics_timeline(
            _dispense_recipe("k", flow_rate_ml_min=0.0, rpm=500.0, duration_s=0.2),
            MachineConfig.eos(),
            SimConfig(grid_resolution=24),
        ).sample(0.0)

        def _run_with_tau(tau_val: float, shear_coeff: float) -> float:
            cfg_si = SimConfig(
                grid_resolution=24,
                etching_global_scale=1.0,
                etching_saturation_thickness_um=1.0,
                etching_shear_coeff=shear_coeff,
                etching_impingement_bonus=1.0,
            ).to_si()
            mod = EtchingModule(record_keyframes=False)
            film = FilmSolverState(
                h_m=h_m,
                ux_m_s=zeros,
                uy_m_s=zeros,
                tau_w_pa=np.full(shape, tau_val, dtype=np.float64),
                c=c,
                wet_mask=wet_mask,
                wet_coverage_pct=100.0,
                remaining_volume_m3=1e-6,
                t_film_k=t_film_k,
            )
            mod.on_step(0.1, film, kin, grid, cfg_si)
            return mod.finalize(grid, cfg_si).mean_etch_amount

        e_0 = _run_with_tau(0.0, 0.25)
        e_1 = _run_with_tau(1.0, 0.25)
        e_8 = _run_with_tau(8.0, 0.25)
        # Lévêque tau_w^(1/3): 8^(1/3) = 2.0 -> (e_8 - e_0) / (e_1 - e_0) == 2.0
        assert (e_8 - e_0) / (e_1 - e_0) == pytest.approx(2.0, rel=1e-6)

    def test_local_film_temperature_arrhenius_modulation(self) -> None:
        from eos_sim.core.kinematics import build_kinematics_timeline
        from eos_sim.core.models import ARRHENIUS_B_ETCH_K, REF_TEMP_K
        from eos_sim.physics.film_solver import FilmSolverState
        from eos_sim.physics.radial import build_wafer_grid

        grid = build_wafer_grid(resolution=24, wafer_radius_m=0.15)
        shape = (24, 24)
        h_m = np.full(shape, 50e-6, dtype=np.float64)
        c = np.ones(shape, dtype=np.float64)
        zeros = np.zeros(shape, dtype=np.float64)
        r_m = np.hypot(grid.x_m, grid.y_m)
        t_hot = 333.15  # 60 C
        t_cold = REF_TEMP_K  # 23 C
        t_film_k = np.where(r_m <= 0.05, t_hot, t_cold)

        cfg = SimConfig(
            grid_resolution=24,
            etching_global_scale=1.0,
            etching_saturation_thickness_um=1.0,
            etching_shear_coeff=0.0,
            etching_impingement_bonus=1.0,
        )
        cfg_si = cfg.to_si()
        kin = build_kinematics_timeline(
            _dispense_recipe("k", flow_rate_ml_min=0.0, rpm=500.0, duration_s=0.2),
            MachineConfig.eos(),
            cfg,
        ).sample(0.0)
        film = FilmSolverState(
            h_m=h_m,
            ux_m_s=zeros,
            uy_m_s=zeros,
            tau_w_pa=zeros,
            c=c,
            wet_mask=grid.wafer_mask.copy(),
            wet_coverage_pct=100.0,
            remaining_volume_m3=1e-6,
            t_film_k=t_film_k,
        )
        mod = EtchingModule(record_keyframes=False)
        mod.on_step(0.1, film, kin, grid, cfg_si)
        res = mod.finalize(grid, cfg_si).final_etch_amount

        hot_val = float(np.mean(res[grid.wafer_mask & (r_m <= 0.04)]))
        cold_val = float(np.mean(res[grid.wafer_mask & (r_m >= 0.08)]))
        expected_ratio = float(np.exp(ARRHENIUS_B_ETCH_K * (1.0 / REF_TEMP_K - 1.0 / t_hot)))
        assert hot_val / cold_val == pytest.approx(expected_ratio, rel=1e-6)

    def test_pure_non_etching_recipe_produces_zero_etching(self) -> None:
        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=10.0)
        diw_recipe = Recipe(
            name="pure_diw",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=500.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        res = run_simulation(
            diw_recipe,
            MachineConfig.eos(),
            cfg,
            modules=[EtchingModule()],
            dt_macro_s=0.05,
        )
        e_res: EtchingResult = res.module_outputs["etching"]
        assert e_res.mean_etch_amount == 0.0
        assert e_res.max_etch_amount == 0.0
        assert np.all(e_res.final_etch_amount == 0.0)

    def test_arrhenius_fallback_when_t_film_k_is_none(self) -> None:
        from eos_sim.core.kinematics import KinematicsState
        from eos_sim.physics.film_solver import FilmSolverState
        from eos_sim.physics.radial import build_wafer_grid

        grid = build_wafer_grid(resolution=16, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=16).to_si()
        n = grid.resolution
        h_m = np.full((n, n), 2.0e-5, dtype=np.float64)
        tau_w = np.zeros((n, n), dtype=np.float64)
        ux = np.zeros((n, n), dtype=np.float64)
        uy = np.zeros((n, n), dtype=np.float64)
        c = np.ones((n, n), dtype=np.float64)

        film_state = FilmSolverState(
            h_m=h_m,
            ux_m_s=ux,
            uy_m_s=uy,
            tau_w_pa=tau_w,
            c=c,
            wet_mask=grid.wafer_mask.copy(),
            wet_coverage_pct=100.0,
            remaining_volume_m3=float(np.sum(h_m[grid.wafer_mask])) * grid.cell_area_m2,
            t_film_k=None,
        )

        f_cold = FluidProperties(name="DHF_23", etch_activity=1.0, temperature_c=23.0)
        f_hot = FluidProperties(name="DHF_60", etch_activity=1.0, temperature_c=60.0)

        mod_cold = EtchingModule(record_keyframes=False)
        mod_hot = EtchingModule(record_keyframes=False)
        kin_cold = KinematicsState(
            time_s=0.1,
            state="IDLE",
            process_index=0,
            active_arm_id=0,
            is_spraying=False,
            flow_rate_ml_min=0.0,
            flow_rate_m3_s=0.0,
            rpm=0.0,
            omega_rad_s=0.0,
            wafer_angle_rad=0.0,
            nozzle_pos_chamber_mm=None,
            nozzle_pos_wafer_mm=None,
            nozzle_speed_mms=0.0,
            step_label="test",
            fluid=f_cold,
        )
        kin_hot = KinematicsState(
            time_s=0.1,
            state="IDLE",
            process_index=0,
            active_arm_id=0,
            is_spraying=False,
            flow_rate_ml_min=0.0,
            flow_rate_m3_s=0.0,
            rpm=0.0,
            omega_rad_s=0.0,
            wafer_angle_rad=0.0,
            nozzle_pos_chamber_mm=None,
            nozzle_pos_wafer_mm=None,
            nozzle_speed_mms=0.0,
            step_label="test",
            fluid=f_hot,
        )
        mod_cold.on_step(0.1, film_state, kin_cold, grid, cfg_si)
        mod_hot.on_step(0.1, film_state, kin_hot, grid, cfg_si)
        res_cold = mod_cold.finalize(grid, cfg_si)
        res_hot = mod_hot.finalize(grid, cfg_si)
        assert res_hot.mean_etch_amount > res_cold.mean_etch_amount * 2.0

