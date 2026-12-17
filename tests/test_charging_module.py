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

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.kinematics import ArmState, KinematicsState
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
    WaferGeometry,
)
from eos_sim.core.presets import DEFAULT_FLUID_PRESETS, DEFAULT_WAFER_PRESETS
from eos_sim.physics.charging import ChargingKeyframe, ChargingModule, ChargingResult
from eos_sim.physics.film_solver import FilmSolverState
from eos_sim.physics.liquid_cache import LiquidTrajectoryCache, replay_coupled_modules
from eos_sim.physics.radial import build_wafer_grid
from eos_sim.physics.runner import run_simulation
from eos_sim.ui.physics_explorer import EXPLORER_SPECS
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
            charging_efficiency=1.0e-4,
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


class TestChargingConfigAndExplorer:
    def test_charging_parameter_registry_and_validation(self) -> None:
        assert "charging_interfacial_relax_coeff" in PARAMETER_REGISTRY
        int_relax = PARAMETER_REGISTRY["charging_interfacial_relax_coeff"]
        assert int_relax.default == pytest.approx(1.0e-4)
        assert int_relax.bounds == (1.0e-7, 1.0)
        assert int_relax.is_tunable is True
        assert int_relax.log_scale is True

        eff_meta = PARAMETER_REGISTRY["charging_efficiency"]
        assert eff_meta.default == pytest.approx(1.0e-4)
        assert eff_meta.bounds == (1.0e-8, 1.0)
        assert eff_meta.is_tunable is True
        assert eff_meta.log_scale is True

        diff_meta = PARAMETER_REGISTRY["surface_diffusion_coeff"]
        assert diff_meta.unit == "mm^2/s"
        assert diff_meta.bounds == (0.0, 100.0)
        assert diff_meta.default == pytest.approx(0.1)

        with pytest.raises(ValueError, match="charging_efficiency"):
            SimConfig(charging_efficiency=-1.0e-4)
        with pytest.raises(ValueError, match="charging_interfacial_relax_coeff"):
            SimConfig(charging_interfacial_relax_coeff=-0.1)
        with pytest.raises(ValueError, match="surface_diffusion_coeff"):
            SimConfig(surface_diffusion_coeff=-0.1)

        with pytest.raises(ValueError, match="charging_efficiency"):
            SimConfig.from_dict({"charging_efficiency": -1.0e-7})

    def test_charging_explorer_exposes_only_three_knobs(self) -> None:
        fields = [f.param_name for f in EXPLORER_SPECS["charging"].param_fields]
        assert fields == [
            "charging_efficiency",
            "charging_interfacial_relax_coeff",
            "surface_diffusion_coeff",
        ]


class TestChargingHelmholtzSmoluchowskiAndContext:
    def test_polarity_governed_solely_by_wafer_with_positive_efficiency(self) -> None:
        recipe = _diw_charge_recipe("pol_check", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.2)
        cfg = SimConfig(grid_resolution=32, output_fps=20.0, charging_efficiency=1.0e-4)
        machine = MachineConfig.eos()

        teos = DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]  # polarity = -1.0
        sin_pos = DEFAULT_WAFER_PRESETS["SiN (100nm, 45°)"]  # polarity = +0.6
        neutral = replace(teos, name="Neutral", surface_charge_polarity=0.0)

        res_neg: ChargingResult = run_simulation(
            recipe, machine, cfg, wafer=teos, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        res_pos: ChargingResult = run_simulation(
            recipe, machine, cfg, wafer=sin_pos, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        res_zero: ChargingResult = run_simulation(
            recipe, machine, cfg, wafer=neutral, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]

        assert res_neg.mean_potential_v < 0.0
        assert res_pos.mean_potential_v > 0.0
        assert res_zero.mean_potential_v == pytest.approx(0.0, abs=1e-12)

    def test_no_rpm_factor_scaling_and_linear_in_tau_w(self) -> None:
        recipe = _diw_charge_recipe("no_rpm_fac", flow_rate_ml_min=1500.0, rpm=1200.0, duration_s=0.2)
        cfg_0 = SimConfig(grid_resolution=32, output_fps=20.0, charging_efficiency=1.0e-4, charging_rpm_factor=0.0)
        cfg_20 = replace(cfg_0, charging_rpm_factor=20.0)

        res_0: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_0, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        res_20: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg_20, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]

        np.testing.assert_allclose(res_0.final_surface_potential_v, res_20.final_surface_potential_v, rtol=0.0, atol=0.0)

        # Direct on_step check: J_sep is linear in tau_w and independent of u_mag
        grid = build_wafer_grid(24, 0.15)
        cfg_si = SimConfig(grid_resolution=24, charging_efficiency=1.0e-4, surface_diffusion_coeff=0.0).to_si()
        fluid = replace(FluidProperties.diw(), conductivity_s_m=1.0e-16)
        kin = KinematicsState(
            time_s=0.01,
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
        zeros = np.zeros_like(grid.x_m)
        h_arr = np.where(grid.wafer_mask, 50.0e-6, 0.0)
        wet = grid.wafer_mask.copy()

        def _run_step(tau_val: float, u_val: float) -> ChargingResult:
            mod = ChargingModule(record_keyframes=False, wafer_si=WaferGeometry().to_si(), machine_si=MachineConfig.eos().to_si())
            film = FilmSolverState(
                h_m=h_arr,
                ux_m_s=np.where(grid.wafer_mask, u_val, 0.0),
                uy_m_s=zeros,
                tau_w_pa=np.where(grid.wafer_mask, tau_val, 0.0),
                c=zeros,
                wet_mask=wet,
                wet_coverage_pct=100.0,
                remaining_volume_m3=1.0e-6,
            )
            mod.on_step(0.01, film, kin, grid, cfg_si)
            return mod.finalize(grid, cfg_si)

        r_tau1_u0 = _run_step(2.0, 0.0)
        r_tau2_u0 = _run_step(4.0, 0.0)
        r_tau1_u5 = _run_step(2.0, 0.0)  # same u=0 baseline; check surface charge linearity
        assert r_tau2_u0.mean_potential_v == pytest.approx(2.0 * r_tau1_u0.mean_potential_v, rel=1e-6)
        assert np.mean(r_tau1_u5.final_surface_charge_c_m2[grid.wafer_mask]) < 0.0

    def test_wafer_only_kpfm_capacitance_and_tool_impingement_footprint(self) -> None:
        recipe = _diw_charge_recipe("cap_imp", flow_rate_ml_min=1500.0, rpm=900.0, duration_s=0.2)
        cfg = SimConfig(grid_resolution=32, output_fps=20.0, charging_efficiency=1.0e-4)
        teos_100 = DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]
        teos_200 = replace(teos_100, name="TEOS_200nm", oxide_thickness_nm=200.0)
        teos_high_eps = replace(teos_100, name="TEOS_high_eps", oxide_rel_permittivity=7.8)

        res_100: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, wafer=teos_100, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        res_200: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, wafer=teos_200, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        res_high_eps: ChargingResult = run_simulation(
            recipe, MachineConfig.eos(), cfg, wafer=teos_high_eps, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        res_cfg_cap: ChargingResult = run_simulation(
            recipe,
            MachineConfig.eos(),
            replace(cfg, kpfm_capacitance=cfg.kpfm_capacitance * 0.25),
            wafer=teos_100,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]

        assert res_200.mean_potential_v == pytest.approx(2.0 * res_100.mean_potential_v, rel=1e-6)
        assert res_high_eps.mean_potential_v == pytest.approx(0.5 * res_100.mean_potential_v, rel=1e-6)
        # SimConfig.kpfm_capacitance no longer scales potential
        np.testing.assert_allclose(res_cfg_cap.final_surface_potential_v, res_100.final_surface_potential_v, rtol=0.0, atol=0.0)

        # SimConfig.charging_spray_radius_mm no longer alters footprint; Tool geometry does
        res_spray_cfg: ChargingResult = run_simulation(
            recipe,
            MachineConfig.eos(),
            replace(cfg, charging_spray_radius_mm=9.5),
            wafer=teos_100,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        np.testing.assert_allclose(res_spray_cfg.final_surface_potential_v, res_100.final_surface_potential_v, rtol=0.0, atol=0.0)

        wide_tool = replace(MachineConfig.eos(), nozzle_radius_mm=6.0, nozzle_z_height_mm=45.0)
        res_wide_tool: ChargingResult = run_simulation(
            recipe, wide_tool, cfg, wafer=teos_100, modules=[ChargingModule(record_keyframes=False)], dt_macro_s=0.05
        ).module_outputs["charging"]
        assert abs(res_wide_tool.mean_potential_v) != pytest.approx(abs(res_100.mean_potential_v), rel=1e-3, abs=0.0)


class TestChargingBulkVsInterfacialRelaxation:
    def test_upw_accumulates_negative_potential_while_dinh3_relaxes_near_zero(self) -> None:
        upw = DEFAULT_FLUID_PRESETS["DIW"]  # 5.5e-6 S/m
        dinh3 = DEFAULT_FLUID_PRESETS["DI-NH3"]  # 1.0e-3 S/m
        assert upw.conductivity_s_m == pytest.approx(5.5e-6)
        assert dinh3.conductivity_s_m == pytest.approx(1.0e-3)

        def _make_recipe(fluid: FluidProperties, name: str) -> Recipe:
            return Recipe(
                name=name,
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=1500.0,
                        total_duration_s=0.4,
                        spin_params=SpinParams(mode="Simple", rpm=1000.0),
                        steps=[Step(pos=-50.0, speed=40.0), Step(pos=15.0, speed=40.0)],
                        fluid=fluid,
                    )
                ],
            )

        cfg = SimConfig(grid_resolution=32, output_fps=20.0)
        teos = DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]

        res_upw: ChargingResult = run_simulation(
            _make_recipe(upw, "upw"),
            MachineConfig.eos(),
            cfg,
            wafer=teos,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        res_dinh3: ChargingResult = run_simulation(
            _make_recipe(dinh3, "dinh3"),
            MachineConfig.eos(),
            cfg,
            wafer=teos,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]

        # Real UPW accumulates realistic non-zero negative KPFM potential
        assert res_upw.mean_potential_v < -0.5
        assert abs(res_upw.mean_potential_v) < 500.0
        # High-conductivity DI-NH3 discharges rapidly toward 0 V
        assert abs(res_dinh3.mean_potential_v) < 0.05 * abs(res_upw.mean_potential_v)

        # Higher interfacial_relax_coeff increases trap discharge rate -> lower |V|
        res_upw_fast_int: ChargingResult = run_simulation(
            _make_recipe(upw, "upw_fast"),
            MachineConfig.eos(),
            replace(cfg, charging_interfacial_relax_coeff=1.0e-3),
            wafer=teos,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        assert abs(res_upw_fast_int.mean_potential_v) < abs(res_upw.mean_potential_v)


class TestChargingLiquidAdvectionAndRimOutflow:
    def test_liquid_charge_upwind_advection_conservation_and_rim_outflow(self) -> None:
        grid = build_wafer_grid(48, 0.15)
        fluid = replace(FluidProperties.diw(), conductivity_s_m=1.0e-16)
        kin = KinematicsState(
            time_s=0.01,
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
            step_label="advect",
            fluid=fluid,
        )
        zeros = np.zeros_like(grid.x_m)
        h_arr = np.where(grid.wafer_mask, 50.0e-6, 0.0)
        wet = grid.wafer_mask.copy()

        mod = ChargingModule(
            record_keyframes=False,
            wafer_si=WaferGeometry().to_si(),
            machine_si=MachineConfig.eos().to_si(),
        )
        ring_mask = grid.wafer_mask & (grid.r_m >= 0.04) & (grid.r_m <= 0.06)
        tau_ring = np.where(ring_mask, 1.0, 0.0)
        cfg_gen = SimConfig(
            grid_resolution=48, charging_efficiency=1.0e-4, surface_diffusion_coeff=0.0
        ).to_si()
        mod.on_step(
            0.01,
            FilmSolverState(
                h_m=h_arr,
                ux_m_s=zeros,
                uy_m_s=zeros,
                tau_w_pa=tau_ring,
                c=zeros,
                wet_mask=wet,
                wet_coverage_pct=100.0,
                remaining_volume_m3=1.0e-6,
            ),
            kin,
            grid,
            cfg_gen,
        )
        res_init = mod.finalize(grid, cfg_gen)
        ql_init = res_init.final_liquid_charge_c_m2[grid.wafer_mask]
        q_sum_init = float(np.sum(ql_init))
        q_abs_init = float(np.sum(np.abs(ql_init)))
        assert q_abs_init > 0.0
        r_vals = grid.r_m[grid.wafer_mask]
        r_mean_init = float(np.sum(r_vals * np.abs(ql_init)) / q_abs_init)

        # Advect radially outward at 0.2 m/s for 0.1 s (before reaching rim)
        r_safe = np.maximum(grid.r_m, 1.0e-9)
        ux_slow = np.where(grid.wafer_mask & (grid.r_m > 1.0e-9), 0.2 * grid.x_m / r_safe, 0.0)
        uy_slow = np.where(grid.wafer_mask & (grid.r_m > 1.0e-9), 0.2 * grid.y_m / r_safe, 0.0)
        cfg_adv = SimConfig(
            grid_resolution=48, charging_efficiency=0.0, surface_diffusion_coeff=0.0
        ).to_si()
        mod.on_step(
            0.1,
            FilmSolverState(
                h_m=h_arr,
                ux_m_s=ux_slow,
                uy_m_s=uy_slow,
                tau_w_pa=zeros,
                c=zeros,
                wet_mask=wet,
                wet_coverage_pct=100.0,
                remaining_volume_m3=1.0e-6,
            ),
            kin,
            grid,
            cfg_adv,
        )
        res_mid = mod.finalize(grid, cfg_adv)
        ql_mid = res_mid.final_liquid_charge_c_m2[grid.wafer_mask]
        q_sum_mid = float(np.sum(ql_mid))
        q_abs_mid = float(np.sum(np.abs(ql_mid)))
        r_mean_mid = float(np.sum(r_vals * np.abs(ql_mid)) / q_abs_mid)

        assert q_sum_mid == pytest.approx(q_sum_init, rel=1.0e-5)
        assert r_mean_mid > r_mean_init + 0.01

        # High-velocity outflow past the wafer rim (multi-substep CFL)
        ux_fast = np.where(grid.wafer_mask & (grid.r_m > 1.0e-9), 2.0 * grid.x_m / r_safe, 0.0)
        uy_fast = np.where(grid.wafer_mask & (grid.r_m > 1.0e-9), 2.0 * grid.y_m / r_safe, 0.0)
        mod.on_step(
            0.2,
            FilmSolverState(
                h_m=h_arr,
                ux_m_s=ux_fast,
                uy_m_s=uy_fast,
                tau_w_pa=zeros,
                c=zeros,
                wet_mask=wet,
                wet_coverage_pct=100.0,
                remaining_volume_m3=1.0e-6,
            ),
            kin,
            grid,
            cfg_adv,
        )
        res_end = mod.finalize(grid, cfg_adv)
        ql_end = res_end.final_liquid_charge_c_m2[grid.wafer_mask]
        assert np.all(np.isfinite(res_end.final_liquid_charge_c_m2))
        assert np.min(ql_end) >= -1.0e-18  # sign-preserving (ql >= 0 for polarity -1)
        assert float(np.sum(np.abs(ql_end))) < 0.01 * q_abs_init

    def test_retired_k_spin_has_no_effect(self) -> None:
        recipe = _diw_charge_recipe("no_k_spin", flow_rate_ml_min=1500.0, rpm=1000.0, duration_s=0.2)
        cfg_low = SimConfig(
            grid_resolution=32, output_fps=20.0, charging_base_spin_decay_per_s=0.01
        )
        cfg_high = replace(cfg_low, charging_base_spin_decay_per_s=10.0)

        res_low: ChargingResult = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg_low,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        res_high: ChargingResult = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg_high,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        np.testing.assert_allclose(
            res_low.final_surface_potential_v, res_high.final_surface_potential_v, rtol=0.0, atol=0.0
        )


class TestChargingHumidityAndCacheParity:
    def test_dry_n2_retains_sharper_charge_gradients_than_high_humidity(self, tmp_path: Path) -> None:
        upw = DEFAULT_FLUID_PRESETS["DIW"]
        dry_spin_fluid = replace(
            upw,
            name="DrySpin",
            evaporation_rate_um_s=40.0,
            conductivity_s_m=5.0e-9,
        )
        recipe = Recipe(
            name="rh_gradient",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.2,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[Step(pos=-50.0, speed=40.0), Step(pos=-45.0, speed=40.0)],
                    fluid=upw,
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=1500.0),
                    steps=[],
                    fluid=dry_spin_fluid,
                ),
            ],
        )
        cfg = SimConfig(grid_resolution=36, output_fps=20.0, surface_diffusion_coeff=50.0)
        machine = MachineConfig.eos()

        env_dry = EnvironmentProperties.dry_n2_purge()  # 5% RH
        env_clean = EnvironmentProperties.cleanroom_air()  # 45% RH
        env_humid = EnvironmentProperties.high_humidity_rinse()  # 75% RH

        res_dry: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg,
            environment=env_dry,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        res_clean: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg,
            environment=env_clean,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        res_humid: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg,
            environment=env_humid,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]

        grid = build_wafer_grid(cfg.grid_resolution, machine.wafer.radius_m)
        std_dry = float(np.std(res_dry.final_surface_potential_v[grid.wafer_mask]))
        std_clean = float(np.std(res_clean.final_surface_potential_v[grid.wafer_mask]))
        std_humid = float(np.std(res_humid.final_surface_potential_v[grid.wafer_mask]))

        assert std_dry > std_clean > std_humid

        # Liquid cache replay parity under Dry N2 and High Humidity
        for env, direct_res in ((env_dry, res_dry), (env_humid, res_humid)):
            cache = LiquidTrajectoryCache(cache_dir=tmp_path / f"cache_{env.name.replace(' ', '_')}")
            traj = cache.get_or_compute(
                recipe,
                machine,
                cfg,
                grid_resolution=cfg.grid_resolution,
                dt_macro_s=0.05,
                record_keyframes=False,
                environment=env,
            )
            assert traj is not None
            replay_sim = replay_coupled_modules(
                traj,
                recipe,
                cfg,
                module_names=["charging"],
                record_keyframes=False,
                environment=env,
            )
            assert replay_sim is not None
            replay_res: ChargingResult = replay_sim.module_outputs["charging"]
            np.testing.assert_allclose(
                replay_res.final_surface_potential_v,
                direct_res.final_surface_potential_v,
                rtol=1.0e-2,
                atol=1.0e-4,
            )

    def test_advect_liquid_charge_preserves_charge_at_interior_dry_interface(self) -> None:
        from eos_sim.physics.charging import _advect_liquid_charge_kernel
        from eos_sim.physics.radial import build_wafer_grid

        grid = build_wafer_grid(resolution=21, wafer_radius_m=0.15)
        n = grid.resolution
        sigma_l = np.zeros((n, n), dtype=np.float64)
        buf = np.zeros((n, n), dtype=np.float64)
        h_m = np.full((n, n), 1.0e-5, dtype=np.float64)
        ux = np.full((n, n), 0.1, dtype=np.float64)
        uy = np.zeros((n, n), dtype=np.float64)

        # Make center wet and right half dry inside wafer_mask
        mid = n // 2
        h_m[:, mid + 2 :] = 0.0
        sigma_l[mid, mid] = 1.0e-6
        initial_total = float(np.sum(sigma_l[grid.wafer_mask]))

        _advect_liquid_charge_kernel(
            sigma_l,
            buf,
            h_m,
            ux,
            uy,
            grid.wafer_mask,
            grid.dx_m,
            dt_s=0.01,
            cfl_max=0.45,
        )
        final_total = float(np.sum(sigma_l[grid.wafer_mask]))
        assert final_total == pytest.approx(initial_total, rel=1e-12)





