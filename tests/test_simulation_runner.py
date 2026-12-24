"""Integration tests for run_simulation, spin-dry physics, convergence, and POR.txt."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import build_kinematics_timeline
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.core.recipe_io import load_legacy_recipe
from eos_sim.physics.film_solver import ContinuumFilmSolver
from eos_sim.physics.radial import build_wafer_grid
from eos_sim.physics.runner import (
    FilmKeyframe,
    FluidSICache,
    MassBalanceSummary,
    SimulationResult,
    TimeSeriesDiagnostics,
    build_coupled_module,
    run_simulation,
    step_film_interval,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _spin_dry_recipe(rpm: float, evap_um_s: float, duration_s: float = 2.0) -> Recipe:
    fluid = FluidProperties(
        name="SpinDryFluid",
        density_kg_m3=786.0,
        viscosity_mpa_s=2.4,
        surface_tension_mn_m=21.7,
        evaporation_rate_um_s=evap_um_s,
    )
    return Recipe(
        name=f"dry_{rpm}rpm_{evap_um_s}um",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                total_duration_s=duration_s,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                steps=[],
                fluid=fluid,
            )
        ],
    )


class TestSpinDryPhysics:
    def test_zero_flow_spin_dry_monotonic_and_rpm_evap_scaling(self) -> None:
        cfg = SimConfig(
            grid_resolution=60,
            critical_dewetting_thickness_um=5.0,
            dry_out_threshold_pct=1.0,
            keyframe_fps=10.0,
        )
        machine = MachineConfig.eos()

        res_slow = run_simulation(
            _spin_dry_recipe(rpm=400.0, evap_um_s=5.0, duration_s=4.0),
            machine,
            cfg,
            initial_film_thickness_um=20.0,
        )
        res_fast = run_simulation(
            _spin_dry_recipe(rpm=1200.0, evap_um_s=5.0, duration_s=4.0),
            machine,
            cfg,
            initial_film_thickness_um=20.0,
        )
        res_high_evap = run_simulation(
            _spin_dry_recipe(rpm=400.0, evap_um_s=15.0, duration_s=4.0),
            machine,
            cfg,
            initial_film_thickness_um=20.0,
        )

        # Wet coverage and dry-out front radius are monotonically non-increasing
        for res in (res_slow, res_fast, res_high_evap):
            cov = res.time_series.wet_coverage_pct
            front_r = res.time_series.dry_out_front_radius_mm
            assert np.all(np.diff(cov) <= 1e-9)
            assert front_r[0] == pytest.approx(150.0)
            assert front_r[-1] <= front_r[0]
            assert res.mass_balance.relative_error < 1e-6

        # Higher RPM dries faster
        assert res_fast.time_series.dry_out_time_s is not None
        if res_slow.time_series.dry_out_time_s is not None:
            assert res_fast.time_series.dry_out_time_s < res_slow.time_series.dry_out_time_s
        else:
            assert res_fast.final_wet_coverage_pct <= res_slow.final_wet_coverage_pct

        # Higher evaporation rate dries faster
        assert res_high_evap.time_series.dry_out_time_s is not None
        if res_slow.time_series.dry_out_time_s is not None:
            assert res_high_evap.time_series.dry_out_time_s < res_slow.time_series.dry_out_time_s
        else:
            assert res_high_evap.final_wet_coverage_pct < res_slow.final_wet_coverage_pct

    def test_coupled_module_hook_and_dry_out_front_mask(self) -> None:
        class _ProbeModule:
            name = "probe"

            def __init__(self) -> None:
                self.steps = 0
                self.integrated_shear = 0.0

            def on_step(self, dt_s, film_state, kin_state, grid, sim_config_si) -> None:  # type: ignore[no-untyped-def]
                self.steps += 1
                self.integrated_shear += float(np.sum(film_state.tau_w_pa[grid.wafer_mask])) * dt_s

            def finalize(self, grid, sim_config_si) -> dict[str, float]:  # type: ignore[no-untyped-def]
                return {"steps": float(self.steps), "integrated_shear": self.integrated_shear}

        cfg = SimConfig(grid_resolution=50, critical_dewetting_thickness_um=10.0)
        probe = _ProbeModule()
        res = run_simulation(
            _spin_dry_recipe(rpm=1200.0, evap_um_s=5.0, duration_s=1.0),
            MachineConfig.eos(),
            cfg,
            modules=[probe],
            initial_film_thickness_um=20.0,
        )
        assert res.module_outputs["probe"]["steps"] > 0
        assert res.module_outputs["probe"]["integrated_shear"] > 0.0
        # Partially dried wafer has non-empty dry-out front contour
        if 0.0 < res.final_wet_coverage_pct < 100.0:
            assert np.any(res.final_dry_out_front_mask)


class TestConvergenceAndMultiProcess:
    def test_dt_and_grid_convergence(self) -> None:
        recipe = Recipe(
            name="conv_test",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=400.0),
                    steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        machine = MachineConfig.eos()

        res_dt1 = run_simulation(recipe, machine, SimConfig(grid_resolution=60), dt_macro_s=0.05)
        res_dt2 = run_simulation(recipe, machine, SimConfig(grid_resolution=60), dt_macro_s=0.025)

        prof1 = res_dt1.radial_film_thickness_um.mean
        prof2 = res_dt2.radial_film_thickness_um.mean
        valid = ~np.isnan(prof1) & ~np.isnan(prof2)
        rel_l2 = float(np.linalg.norm(prof1[valid] - prof2[valid]) / np.linalg.norm(prof2[valid]))
        assert rel_l2 < 0.05

        res_fine = run_simulation(recipe, machine, SimConfig(grid_resolution=90), dt_macro_s=0.05)
        assert res_fine.mass_balance.relative_error < 1e-6
        assert np.all(np.isfinite(res_fine.final_film_thickness_um))

    def test_multi_process_fluid_switch_and_frame_callback(self) -> None:
        recipe = Recipe(
            name="dispense_then_dry",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-30.0, speed=50.0), Step(pos=0.0, speed=50.0)],
                    fluid=FluidProperties.diw(),
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=1.5,
                    spin_params=SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=1200.0),
                    steps=[],
                    fluid=FluidProperties.ipa(),
                ),
            ],
        )
        streamed_frames: list[FilmKeyframe] = []
        cfg = SimConfig(grid_resolution=60, keyframe_fps=5.0, critical_dewetting_thickness_um=10.0)
        res = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg,
            dt_macro_s=0.05,
            frame_callback=streamed_frames.append,
        )

        assert isinstance(res, SimulationResult)
        assert isinstance(res.mass_balance, MassBalanceSummary)
        assert isinstance(res.time_series, TimeSeriesDiagnostics)
        assert len(streamed_frames) >= 10
        assert len(res.keyframes) >= 2
        assert res.mass_balance.relative_error < 1e-6
        # Fluid dried down after IPA spin-dry phase
        assert res.final_wet_coverage_pct < max(res.time_series.wet_coverage_pct)

    def test_run_simulation_without_chemistry_matches_film_physics(self) -> None:
        recipe = Recipe(
            name="h_only_runner_check",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-60.0, speed=40.0), Step(pos=20.0, speed=40.0)],
                    fluid=FluidProperties.dhf(),
                )
            ],
        )
        machine = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=80)
        res_chem = run_simulation(recipe, machine, cfg, dt_macro_s=0.05, track_chemistry=True)
        res_honly = run_simulation(recipe, machine, cfg, dt_macro_s=0.05, track_chemistry=False)

        assert np.allclose(res_honly.final_film_thickness_um, res_chem.final_film_thickness_um, rtol=1e-12, atol=1e-12)
        assert res_honly.final_wet_coverage_pct == pytest.approx(res_chem.final_wet_coverage_pct, abs=1e-12)
        assert res_honly.mass_balance.relative_error < 1e-6
        assert np.any(res_chem.final_chemical_freshness > 0.0)
        assert np.all(res_honly.final_chemical_freshness == 0.0)

        from eos_sim.physics.etching import EtchingModule

        res_etch = run_simulation(
            recipe,
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.05,
            track_chemistry=False,
        )
        assert np.any(res_etch.final_chemical_freshness > 0.0)
        assert res_etch.module_outputs["etching"].mean_etch_amount > 0.0


class TestPORIntegrationAndHeadless:
    def test_run_simulation_on_legacy_por_txt(self) -> None:
        bundle = load_legacy_recipe(REPO_ROOT / "POR.txt")
        # Use coarser grid_resolution for fast unit test runtime while keeping POR parameters
        cfg = SimConfig.from_dict({**bundle.sim_config.to_dict(), "grid_resolution": 70})
        res = run_simulation(bundle.recipe, bundle.machine_config, cfg, dt_macro_s=0.05)

        assert res.recipe_name == "POR"
        assert res.mass_balance.relative_error < 1e-6
        assert res.mass_balance.injected_volume_ml == pytest.approx(250.0, rel=1e-4)
        assert res.final_wet_coverage_pct > 50.0
        assert np.all(np.isfinite(res.final_film_thickness_um))
        assert np.all(np.isfinite(res.final_wall_shear_pa))
        assert np.all((res.final_chemical_freshness >= 0.0) & (res.final_chemical_freshness <= 1.0))
        assert len(res.radial_film_thickness_um.r_centers_mm) > 0
        assert len(res.keyframes) >= 2

    def test_physics_package_has_zero_gui_imports(self) -> None:
        code = (
            "import sys, eos_sim, eos_sim.physics, eos_sim.physics.radial, "
            "eos_sim.physics.film_solver, eos_sim.physics.runner, eos_sim.physics.preview; "
            "forbidden = {'tkinter', '_tkinter', 'streamlit', 'PyQt5', 'PyQt6', 'PySide6', 'matplotlib', 'cv2'}; "
            "found = sorted(forbidden & set(sys.modules)); "
            "assert not found, f'Forbidden GUI/cv2 imports detected: {found}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    def test_build_coupled_module_registry_and_unknown_error(self) -> None:
        for name in ("etching", "pre", "charging"):
            mod = build_coupled_module(name, record_keyframes=False)
            assert mod.name == name

        with pytest.raises(ValueError, match="Unsupported coupled physics module"):
            build_coupled_module("thermal")

    def test_step_film_interval_respects_cancel_event_and_adaptive_substeps(self) -> None:
        recipe = Recipe(
            name="offcenter_high_rpm",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=3.0,
                    spin_params=SpinParams(mode="Simple", rpm=1500.0),
                    steps=[Step(pos=60.0, speed=100.0), Step(pos=60.0, speed=100.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        machine = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=48)
        cfg_si = cfg.to_si()
        grid = build_wafer_grid(resolution=cfg_si.grid_resolution, wafer_radius_m=machine.to_si().wafer.radius_m)
        timeline = build_kinematics_timeline(recipe, machine, cfg)
        solver = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si)
        fluid_cache = FluidSICache()

        substep_count = 0

        def _count_substeps(*_args: object) -> None:
            nonlocal substep_count
            substep_count += 1

        last_kin = step_film_interval(
            solver,
            timeline,
            fluid_cache,
            2.5,
            0.1,
            sigma_m=cfg_si.nozzle_impact_radius_m,
            max_dt_s=0.05,
            max_dtheta_rad=0.08,
            max_substeps=256,
            on_substep=_count_substeps,
        )
        assert last_kin is not None
        assert substep_count > 12

        cancel = threading.Event()
        cancel.set()
        assert (
            step_film_interval(
                solver,
                timeline,
                fluid_cache,
                2.5,
                0.05,
                sigma_m=cfg_si.nozzle_impact_radius_m,
                cancel_event=cancel,
            )
            is None
        )


class TestDualNozzleRunner:
    def test_treos_dual_nozzle_keyframes_and_global_mass_balance(self) -> None:
        machine = MachineConfig.treos()
        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=10.0)
        recipe = Recipe(
            name="treos_dual_balance",
            spin_dir="ccw",
            processes=[
                # Main-only
                Process(
                    arm_id=2,
                    flow_rate_ml_min=1000.0,
                    side_flow_rate_ml_min=0.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                ),
                # Side-only
                Process(
                    arm_id=2,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=600.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                ),
                # Both active
                Process(
                    arm_id=2,
                    flow_rate_ml_min=800.0,
                    side_flow_rate_ml_min=400.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                ),
            ],
        )
        res = run_simulation(recipe, machine, cfg, record_keyframes=True)
        # Expected injected volume in mL: (1000 + 600 + 1200) * (0.3 / 60) = 14.0 mL
        expected_ml = (1000.0 + 600.0 + 800.0 + 400.0) * (0.3 / 60.0)
        assert res.mass_balance.injected_volume_ml == pytest.approx(expected_ml, rel=0.02)
        assert res.mass_balance.relative_error < 1e-5
        dual_kfs = [kf for kf in res.keyframes if kf.side_flow_rate_ml_min > 0.0]
        assert len(dual_kfs) > 0
        assert all(kf.side_nozzle_pos_wafer_mm is not None for kf in dual_kfs)
        assert all(kf.side_nozzle_pos_chamber_mm is not None for kf in dual_kfs)


def test_resolve_eos_sim_threads_invalid_env_logs_warning_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from eos_sim.physics.film_solver import resolve_eos_sim_threads

    monkeypatch.setenv("EOS_SIM_THREADS", "3")
    assert resolve_eos_sim_threads() == 3

    for bad_val in ("", "abc", "0", "-4"):
        caplog.clear()
        monkeypatch.setenv("EOS_SIM_THREADS", bad_val)
        with caplog.at_level(logging.WARNING):
            resolved = resolve_eos_sim_threads()
        assert 4 <= resolved <= 6
        assert any(rec.levelno == logging.WARNING for rec in caplog.records), (
            f"Expected warning log for EOS_SIM_THREADS={bad_val!r}"
        )


def test_run_simulation_threadpool_serial_mode_matches_single_thread() -> None:
    from concurrent.futures import ThreadPoolExecutor

    recipe = Recipe(
        name="threadpool_serial_test",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1000.0,
                total_duration_s=0.4,
                spin_params=SpinParams(mode="Simple", rpm=500.0),
                steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=32, output_fps=10.0, keyframe_fps=5.0)

    ref = run_simulation(
        recipe,
        machine,
        cfg,
        dt_macro_s=0.1,
        record_keyframes=False,
        execution_mode="serial",
    )

    def _run_one(_idx: int) -> np.ndarray:
        res = run_simulation(
            recipe,
            machine,
            cfg,
            dt_macro_s=0.1,
            record_keyframes=False,
            execution_mode="serial",
        )
        return np.nan_to_num(res.radial_film_thickness_um.mean, nan=0.0)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, range(4)))

    ref_arr = np.nan_to_num(ref.radial_film_thickness_um.mean, nan=0.0)
    for arr in results:
        np.testing.assert_allclose(arr, ref_arr, rtol=1e-12, atol=1e-14)


