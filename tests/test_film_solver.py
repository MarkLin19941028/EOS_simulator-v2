"""Tests for mass-conserving 2D continuum thin-film solver and native Rust kernels."""

from __future__ import annotations

import math
import pathlib
from typing import Any
import numpy as np
import pytest

from eos_sim.core import DEFAULT_FLUID_PRESETS
from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.core.units import c_to_k, ml_per_min_to_m3_per_s, rpm_to_rad_per_s, um_to_m
from eos_sim.physics.film_solver import (
    ContinuumFilmSolver,
    FilmSolverState,
    _DEFAULT_NOZZLE_RADIUS_M,
    _effective_leveling_gravity,
    _nozzle_jet_accel_scale,
    effective_evaporation_rate_m_s,
)
from eos_sim.physics.radial import WaferGrid, build_wafer_grid


class TestMassConservationAndPhysicsInvariants:
    def test_exact_mass_conservation_with_dispense_spinoff_and_evaporation(self) -> None:
        grid = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=80, nozzle_impact_radius_mm=5.0)
        solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=1.0,
        )

        fluid = FluidProperties(
            name="VolatileRinse",
            density_kg_m3=998.0,
            viscosity_mpa_s=1.0,
            surface_tension_mn_m=72.8,
            evaporation_rate_um_s=5.0,
        ).to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(300.0, "ccw")
        nozzle_pos_m = np.array([0.02, 0.01], dtype=np.float64)

        for _ in range(20):
            solver.step(
                dt_s=0.05,
                omega_rad_s=omega,
                fluid_si=fluid,
                flow_rate_m3_s=q_m3_s,
                nozzle_pos_wafer_m=nozzle_pos_m,
            )

        state = solver.state()
        assert isinstance(state, FilmSolverState)
        total_in = solver.initial_volume_m3 + solver.injected_volume_m3
        expected_remaining = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
        rel_err = abs(expected_remaining - solver.remaining_volume_m3) / total_in
        assert rel_err < 1e-6
        assert solver.injected_volume_m3 == pytest.approx(q_m3_s * 1.0, rel=1e-9)
        assert solver.evaporated_volume_m3 > 0.0

    def test_analytical_emslie_bonner_peck_shear_and_velocity(self) -> None:
        grid = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=80, leveling_coeff=1.0)
        h0_m = um_to_m(50.0)
        solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=h0_m,
            initial_freshness=1.0,
        )

        fluid = FluidProperties.dhf().to_si()
        omega = rpm_to_rad_per_s(300.0, "ccw")
        solver.update_derived_fields(omega_rad_s=omega, fluid_si=fluid)
        state = solver.state()

        # Interior cells away from boundary step at r = R
        interior = grid.wafer_mask & (grid.r_m > 0.02) & (grid.r_m < 0.13)
        expected_tau = fluid.density_kg_m3 * (omega ** 2) * grid.r_m[interior] * h0_m
        u_mag = np.hypot(state.ux_m_s[interior], state.uy_m_s[interior])
        expected_u = (
            fluid.density_kg_m3 * (omega ** 2) * grid.r_m[interior] * (h0_m ** 2)
        ) / (3.0 * fluid.viscosity_pa_s)

        assert np.allclose(state.tau_w_pa[interior], expected_tau, rtol=1e-4)
        assert np.allclose(u_mag, expected_u, rtol=1e-4)

    def test_chemical_freshness_aging_is_dt_invariant(self) -> None:
        grid = build_wafer_grid(resolution=40, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=40, etching_tau_s=0.3, leveling_coeff=0.0)
        fluid = FluidProperties.dhf().to_si()

        solver_1step = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=1.0,
        )
        solver_1step.step(dt_s=0.3, omega_rad_s=0.0, fluid_si=fluid, flow_rate_m3_s=0.0)

        solver_10step = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg.to_si(),
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=1.0,
        )
        for _ in range(10):
            solver_10step.step(dt_s=0.03, omega_rad_s=0.0, fluid_si=fluid, flow_rate_m3_s=0.0)

        expected_c = math.exp(-0.3 / 0.3)
        assert np.allclose(solver_1step.c[grid.wafer_mask], expected_c, atol=1e-9)
        assert np.allclose(solver_10step.c[grid.wafer_mask], expected_c, atol=1e-9)

    def test_zero_flow_safety_and_parallel_determinism(self) -> None:
        # Use resolution >= 120 to directly exercise the parallel prange CFL kernel
        grid = build_wafer_grid(resolution=120, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=120)
        fluid = FluidProperties.ipa().to_si()
        omega = rpm_to_rad_per_s(600.0, "cw")

        results = []
        for _ in range(2):
            solver = ContinuumFilmSolver(
                grid=grid,
                sim_config_si=cfg.to_si(),
                initial_thickness_m=um_to_m(15.0),
                initial_freshness=1.0,
            )
            for _ in range(5):
                solver.step(
                    dt_s=0.05,
                    omega_rad_s=omega,
                    fluid_si=fluid,
                    flow_rate_m3_s=0.0,
                    nozzle_pos_wafer_m=None,
                )
            st = solver.state()
            assert np.all(np.isfinite(st.h_m))
            assert np.all(st.h_m >= 0.0)
            assert np.all(np.isfinite(st.tau_w_pa))
            assert np.all(st.tau_w_pa >= 0.0)
            assert np.all((st.c >= 0.0) & (st.c <= 1.0))
            results.append((st.h_m.copy(), st.tau_w_pa.copy(), solver.spun_off_volume_m3))

        assert np.array_equal(results[0][0], results[1][0])
        assert np.array_equal(results[0][1], results[1][1])
        assert results[0][2] == results[1][2]

    def test_center_dispense_rotational_symmetry_at_high_rpm(self) -> None:
        grid = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=80)
        solver = ContinuumFilmSolver(grid=grid, sim_config_si=cfg.to_si())
        fluid = FluidProperties.dhf().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(1000.0, "ccw")
        nozzle_pos_m = np.array([0.0, 0.0], dtype=np.float64)

        r_mm = grid.r_m * 1000.0
        ang = np.abs(np.arctan2(grid.y_m, grid.x_m))
        axis_mask = grid.wafer_mask & (
            (ang < np.deg2rad(6.0))
            | (np.abs(ang - math.pi / 2.0) < np.deg2rad(6.0))
            | (ang > np.deg2rad(174.0))
        )
        diag_mask = grid.wafer_mask & (
            (np.abs(ang - math.pi / 4.0) < np.deg2rad(6.0))
            | (np.abs(ang - 3.0 * math.pi / 4.0) < np.deg2rad(6.0))
        )

        # Check mid-wafer expanding front (t = 0.10s) and full-wafer steady state (t = 0.70s)
        for step_idx in range(1, 36):
            solver.step(
                dt_s=0.02,
                omega_rad_s=omega,
                fluid_si=fluid,
                flow_rate_m3_s=q_m3_s,
                nozzle_pos_wafer_m=nozzle_pos_m,
            )
            if step_idx in (5, 35):
                h_um = solver.h * 1.0e6
                r_ax = float(r_mm[axis_mask & (h_um >= 1.0)].max())
                r_dg = float(r_mm[diag_mask & (h_um >= 1.0)].max())
                assert abs(r_dg - r_ax) / r_ax < 0.08

    def test_face_based_serial_and_height_only_kernels_match_parallel_kernel(self) -> None:
        g_par = build_wafer_grid(resolution=56, wafer_radius_m=0.15)
        g_par_ho = build_wafer_grid(resolution=56, wafer_radius_m=0.15)
        g_ser = build_wafer_grid(resolution=56, wafer_radius_m=0.15)
        g_ho = build_wafer_grid(resolution=56, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=56).to_si()
        s_par = ContinuumFilmSolver(grid=g_par, sim_config_si=cfg_si)
        s_par_ho = ContinuumFilmSolver(grid=g_par_ho, sim_config_si=cfg_si)
        s_ser = ContinuumFilmSolver(grid=g_ser, sim_config_si=cfg_si)
        s_ho = ContinuumFilmSolver(grid=g_ho, sim_config_si=cfg_si)

        fluid = FluidProperties.dhf().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(500.0, "ccw")
        nozzle_pos_m = np.array([0.04, -0.02], dtype=np.float64)
        g_eff = _effective_leveling_gravity(fluid)
        eff_evap = effective_evaporation_rate_m_s(fluid, omega, cfg_si.rpm_evap_coeff)
        jet_scale = _nozzle_jet_accel_scale(
            q_m3_s, _DEFAULT_NOZZLE_RADIUS_M, cfg_si.nozzle_impact_radius_m
        )
        s_par._update_thermal_and_viscosity(
            0.0, omega, fluid, q_m3_s, float(nozzle_pos_m[0]), float(nozzle_pos_m[1])
        )
        s_par_ho._update_thermal_and_viscosity(
            0.0, omega, fluid, q_m3_s, float(nozzle_pos_m[0]), float(nozzle_pos_m[1])
        )

        for _ in range(8):
            inj_p, spun_p, evap_p, steps_p = s_par._kernel.advance_cfl(
                s_par.h,
                s_par.c,
                s_par._mobility,
                0.05,
                cfg_si.cfl_max,
                omega,
                g_eff,
                cfg_si.leveling_coeff,
                eff_evap,
                cfg_si.etching_tau_s,
                q_m3_s,
                float(nozzle_pos_m[0]),
                float(nozzle_pos_m[1]),
                cfg_si.nozzle_impact_radius_m,
                jet_scale,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                True,
                "parallel_soa",
            )
            inj_pho, spun_pho, evap_pho, steps_pho = s_par_ho._kernel.advance_cfl(
                s_par_ho.h,
                s_par_ho.c,
                s_par_ho._mobility,
                0.05,
                cfg_si.cfl_max,
                omega,
                g_eff,
                cfg_si.leveling_coeff,
                eff_evap,
                cfg_si.etching_tau_s,
                q_m3_s,
                float(nozzle_pos_m[0]),
                float(nozzle_pos_m[1]),
                cfg_si.nozzle_impact_radius_m,
                jet_scale,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                False,
                "parallel_soa",
            )
            assert steps_pho == steps_p
            assert inj_pho == pytest.approx(inj_p, rel=1e-12, abs=1e-15)
            assert spun_pho == pytest.approx(spun_p, rel=1e-12, abs=1e-15)
            assert evap_pho == pytest.approx(evap_p, rel=1e-12, abs=1e-15)
            s_ser.step(
                0.05,
                omega,
                fluid,
                q_m3_s,
                nozzle_pos_m,
                track_chemistry=True,
                update_derived=True,
            )
            s_ho.step(
                0.05,
                omega,
                fluid,
                q_m3_s,
                nozzle_pos_m,
                track_chemistry=False,
                update_derived=False,
            )

        assert np.allclose(s_ser.h, s_par.h, rtol=1e-12, atol=1e-15)
        assert np.allclose(s_ser.c, s_par.c, rtol=1e-12, atol=1e-15)
        assert np.allclose(s_ho.h, s_ser.h, rtol=1e-12, atol=1e-15)
        assert np.allclose(s_par_ho.h, s_par.h, rtol=1e-12, atol=1e-15)

    def test_high_resolution_height_only_step_matches_chemistry_step(self) -> None:
        g1 = build_wafer_grid(resolution=160, wafer_radius_m=0.15)
        g2 = build_wafer_grid(resolution=160, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=160).to_si()
        s_chem = ContinuumFilmSolver(grid=g1, sim_config_si=cfg_si, initial_thickness_m=um_to_m(25.0))
        s_honly = ContinuumFilmSolver(grid=g2, sim_config_si=cfg_si, initial_thickness_m=um_to_m(25.0))

        fluid = FluidProperties.dhf().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(300.0, "ccw")
        nozzle_pos_m = np.array([0.05, 0.0], dtype=np.float64)

        s_chem.step(0.05, omega, fluid, q_m3_s, nozzle_pos_m, track_chemistry=True, update_derived=False)
        s_honly.step(0.05, omega, fluid, q_m3_s, nozzle_pos_m, track_chemistry=False, update_derived=False)

        assert s_honly.substeps_taken == s_chem.substeps_taken
        assert np.allclose(s_honly.h, s_chem.h, rtol=1e-12, atol=1e-15)
        assert s_honly.injected_volume_m3 == pytest.approx(s_chem.injected_volume_m3, rel=1e-12)
        assert s_honly.spun_off_volume_m3 == pytest.approx(s_chem.spun_off_volume_m3, rel=1e-12)
        assert s_honly.evaporated_volume_m3 == pytest.approx(s_chem.evaporated_volume_m3, rel=1e-12)

        total_in = s_honly.initial_volume_m3 + s_honly.injected_volume_m3
        expected_rem = total_in - s_honly.spun_off_volume_m3 - s_honly.evaporated_volume_m3
        rel_err = abs(expected_rem - s_honly.remaining_volume_m3) / total_in
        assert rel_err < 1e-12


class TestVaporPressureEvaporation:
    def test_cold_aqueous_in_warm_humid_ambient_drops_to_zero(self) -> None:
        cold_diw = FluidProperties(
            name="ColdDIW",
            temperature_c=10.0,
            evaporation_rate_um_s=1.0,
            solvent_type="aqueous",
            auto_temp_scaling=True,
        ).to_si()
        warm_humid = EnvironmentProperties(
            name="WarmHumid",
            ambient_temp_c=30.0,
            relative_humidity_pct=80.0,
            exhaust_airflow_m_s=1.0,
        ).to_si()

        rate = effective_evaporation_rate_m_s(
            cold_diw, omega_rad_s=50.0, rpm_evap_coeff=0.2, env_si=warm_humid
        )
        assert rate == 0.0

    def test_heated_aqueous_in_saturated_ambient_continues_to_evaporate(self) -> None:
        hot_sc1 = FluidProperties(
            name="HotSC1",
            temperature_c=60.0,
            evaporation_rate_um_s=0.5,
            solvent_type="aqueous",
            auto_temp_scaling=True,
        ).to_si()
        saturated_23c = EnvironmentProperties(
            name="Sat23",
            ambient_temp_c=23.0,
            relative_humidity_pct=100.0,
            exhaust_airflow_m_s=0.5,
        ).to_si()

        rate = effective_evaporation_rate_m_s(
            hot_sc1, omega_rad_s=0.0, rpm_evap_coeff=0.2, env_si=saturated_23c
        )
        assert rate > 0.0

    def test_reference_aqueous_condition_matches_base_evaporation_rate(self) -> None:
        ref_diw = FluidProperties(
            name="RefDIW",
            temperature_c=23.0,
            evaporation_rate_um_s=0.3,
            solvent_type="aqueous",
            auto_temp_scaling=True,
        ).to_si()
        ref_env = EnvironmentProperties(
            name="RefEnv",
            ambient_temp_c=23.0,
            relative_humidity_pct=45.0,
            exhaust_airflow_m_s=0.0,
        ).to_si()

        rate = effective_evaporation_rate_m_s(
            ref_diw, omega_rad_s=0.0, rpm_evap_coeff=0.2, env_si=ref_env
        )
        assert rate == pytest.approx(ref_diw.evaporation_rate_m_s, rel=1e-12)

    def test_organic_solvent_unaffected_by_ambient_temp_and_rh(self) -> None:
        ipa = FluidProperties.ipa().to_si()
        env_cool_dry = EnvironmentProperties(
            name="CoolDry", ambient_temp_c=18.0, relative_humidity_pct=5.0, exhaust_airflow_m_s=0.5
        ).to_si()
        env_warm_wet = EnvironmentProperties(
            name="WarmWet", ambient_temp_c=35.0, relative_humidity_pct=95.0, exhaust_airflow_m_s=0.5
        ).to_si()

        rate_a = effective_evaporation_rate_m_s(
            ipa, omega_rad_s=30.0, rpm_evap_coeff=0.2, env_si=env_cool_dry
        )
        rate_b = effective_evaporation_rate_m_s(
            ipa, omega_rad_s=30.0, rpm_evap_coeff=0.2, env_si=env_warm_wet
        )
        assert rate_a == pytest.approx(rate_b, rel=1e-12)

    def test_auto_temp_scaling_disabled_is_symmetric_in_warm_ambient(self) -> None:
        fixed = FluidProperties(
            name="Fixed30",
            temperature_c=30.0,
            evaporation_rate_um_s=0.4,
            solvent_type="aqueous",
            auto_temp_scaling=False,
        ).to_si()
        warm_ref_rh = EnvironmentProperties(
            name="Warm45", ambient_temp_c=30.0, relative_humidity_pct=45.0, exhaust_airflow_m_s=0.0
        ).to_si()

        rate = effective_evaporation_rate_m_s(
            fixed, omega_rad_s=0.0, rpm_evap_coeff=0.2, env_si=warm_ref_rh
        )
        assert rate == pytest.approx(fixed.evaporation_rate_m_s, rel=1e-12)


class TestNozzleRadialMomentumProxy:
    def test_low_rpm_high_flow_narrow_nozzle_reduces_mound_and_conserves_mass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import eos_sim.physics.film_solver as fs_mod

        grid = build_wafer_grid(resolution=64, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=64, nozzle_impact_radius_mm=5.0).to_si()
        fluid = FluidProperties.dhf().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(50.0, "ccw")
        nozzle_pos_m = np.array([0.0, 0.0], dtype=np.float64)
        machine_si = MachineConfig(nozzle_radius_mm=2.0, nozzle_z_height_mm=15.0).to_si()

        s_jet = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si, machine_si=machine_si)
        for _ in range(10):
            s_jet.step(0.05, omega, fluid, q_m3_s, nozzle_pos_m)

        monkeypatch.setattr(fs_mod, "_NOZZLE_WALL_JET_COEFF", 0.0)
        s_vert = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si, machine_si=machine_si)
        for _ in range(10):
            s_vert.step(0.05, omega, fluid, q_m3_s, nozzle_pos_m)

        assert np.all(np.isfinite(s_jet.h))
        assert np.all(s_jet.h >= 0.0)
        peak_jet = float(np.max(s_jet.h[grid.wafer_mask]))
        peak_vert = float(np.max(s_vert.h[grid.wafer_mask]))
        assert peak_jet < peak_vert * 0.9

        total_in = s_jet.initial_volume_m3 + s_jet.injected_volume_m3
        expected_rem = total_in - s_jet.spun_off_volume_m3 - s_jet.evaporated_volume_m3
        rel_err = abs(expected_rem - s_jet.remaining_volume_m3) / total_in
        assert rel_err < 1e-6

    def test_centered_nozzle_on_odd_grid_cell_center_stays_cfl_stable(self) -> None:
        grid = build_wafer_grid(resolution=65, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=65, nozzle_impact_radius_mm=3.0).to_si()
        fluid = FluidProperties.dhf().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(2000.0)
        omega = rpm_to_rad_per_s(20.0, "ccw")
        nozzle_pos_m = np.array([0.0, 0.0], dtype=np.float64)
        machine_si = MachineConfig(nozzle_radius_mm=1.5, nozzle_z_height_mm=15.0).to_si()

        solver = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si, machine_si=machine_si)
        for _ in range(10):
            solver.step(0.05, omega, fluid, q_m3_s, nozzle_pos_m)

        assert np.all(np.isfinite(solver.h))
        assert np.all(solver.h >= 0.0)
        total_in = solver.initial_volume_m3 + solver.injected_volume_m3
        expected_rem = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
        rel_err = abs(expected_rem - solver.remaining_volume_m3) / total_in
        assert rel_err < 1e-6


class TestThermalFilmCooling:
    def test_heated_dispense_produces_radially_decreasing_t_film_and_airflow_cooling(self) -> None:
        grid = build_wafer_grid(resolution=64, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=64).to_si()
        sc1_hot = DEFAULT_FLUID_PRESETS["SC1"].to_si()  # 60 C
        q_m3_s = ml_per_min_to_m3_per_s(1200.0)
        omega = rpm_to_rad_per_s(400.0, "ccw")
        nozzle_pos_m = np.array([0.0, 0.0], dtype=np.float64)

        env_low = EnvironmentProperties(
            name="LowAir", ambient_temp_c=23.0, relative_humidity_pct=45.0, exhaust_airflow_m_s=0.2
        ).to_si()
        env_high = EnvironmentProperties(
            name="HighAir", ambient_temp_c=23.0, relative_humidity_pct=45.0, exhaust_airflow_m_s=2.0
        ).to_si()

        s_low = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si, environment_si=env_low)
        s_high = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si, environment_si=env_high)
        for _ in range(10):
            s_low.step(0.05, omega, sc1_hot, q_m3_s, nozzle_pos_m)
            s_high.step(0.05, omega, sc1_hot, q_m3_s, nozzle_pos_m)

        st_low = s_low.state()
        st_high = s_high.state()
        assert st_low.t_film_k is not None
        assert st_low.t_film_k.shape == (64, 64)

        wet = st_low.wet_mask
        assert np.all(st_low.t_film_k[wet] >= env_low.ambient_temp_k - 1e-9)
        assert np.all(st_low.t_film_k[wet] <= sc1_hot.temperature_k + 1e-9)

        inner = wet & (grid.r_m < 0.03)
        outer = wet & (grid.r_m > 0.11)
        assert np.any(inner) and np.any(outer)
        t_inner = float(np.mean(st_low.t_film_k[inner]))
        t_outer = float(np.mean(st_low.t_film_k[outer]))
        assert t_inner > t_outer + 0.5

        assert st_high.t_film_k is not None
        t_outer_high_air = float(np.mean(st_high.t_film_k[st_high.wet_mask & (grid.r_m > 0.11)]))
        assert t_outer_high_air < t_outer

    def test_local_viscosity_reflects_local_t_film_when_auto_scaling_enabled(self) -> None:
        grid = build_wafer_grid(resolution=64, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=64, leveling_coeff=0.0).to_si()
        env = EnvironmentProperties(
            name="CoolAir", ambient_temp_c=23.0, relative_humidity_pct=45.0, exhaust_airflow_m_s=1.5
        ).to_si()
        sc1_hot = DEFAULT_FLUID_PRESETS["SC1"].to_si()
        sc1_fixed = FluidProperties(
            name="SC1Fixed",
            density_kg_m3=sc1_hot.density_kg_m3,
            viscosity_mpa_s=0.93,
            surface_tension_mn_m=72.0,
            evaporation_rate_um_s=0.3,
            temperature_c=60.0,
            solvent_type="aqueous",
            auto_temp_scaling=False,
        ).to_si()

        omega = rpm_to_rad_per_s(600.0, "ccw")
        h0 = um_to_m(30.0)
        s_scaled = ContinuumFilmSolver(
            grid=grid, sim_config_si=cfg_si, initial_thickness_m=h0, environment_si=env
        )
        s_fixed = ContinuumFilmSolver(
            grid=grid, sim_config_si=cfg_si, initial_thickness_m=h0, environment_si=env
        )
        # Impose a radial temperature gradient on both solvers via 1 dispense step
        q_m3_s = ml_per_min_to_m3_per_s(1000.0)
        noz = np.array([0.0, 0.0], dtype=np.float64)
        s_scaled.step(0.05, omega, sc1_hot, q_m3_s, noz)
        s_fixed.step(0.05, omega, sc1_fixed, q_m3_s, noz)

        # Reset h to uniform h0 and update derived fields without resetting t_film_k
        s_scaled.h[grid.wafer_mask] = h0
        s_fixed.h[grid.wafer_mask] = h0
        s_scaled.update_derived_fields(omega, sc1_hot)
        s_fixed.update_derived_fields(omega, sc1_fixed)

        # Ratio u / (r * omega^2) is proportional to 1 / mu_local
        band_in = grid.wafer_mask & (grid.r_m > 0.015) & (grid.r_m < 0.035)
        band_out = grid.wafer_mask & (grid.r_m > 0.11) & (grid.r_m < 0.13)
        mob_in_scaled = float(np.mean(np.hypot(s_scaled.ux, s_scaled.uy)[band_in] / grid.r_m[band_in]))
        mob_out_scaled = float(np.mean(np.hypot(s_scaled.ux, s_scaled.uy)[band_out] / grid.r_m[band_out]))
        assert mob_in_scaled > mob_out_scaled

        mob_in_fixed = float(np.mean(np.hypot(s_fixed.ux, s_fixed.uy)[band_in] / grid.r_m[band_in]))
        mob_out_fixed = float(np.mean(np.hypot(s_fixed.ux, s_fixed.uy)[band_out] / grid.r_m[band_out]))
        assert mob_in_fixed == pytest.approx(mob_out_fixed, rel=1e-4)


class TestMultiProcessMassConservationAndCache:
    def test_multi_process_recipe_mass_balance_and_cache_t_film(self, tmp_path) -> None:
        from eos_sim.physics.liquid_cache import (
            LiquidTrajectoryCache,
            replay_coupled_modules,
        )
        from eos_sim.physics.runner import run_simulation

        sc1 = DEFAULT_FLUID_PRESETS["SC1"]
        diw = DEFAULT_FLUID_PRESETS["DIW"]
        ipa = DEFAULT_FLUID_PRESETS["IPA"]
        recipe = Recipe(
            name="sc1_diw_ipa",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=0.15,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=50.0)],
                    fluid=sc1,
                ),
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=0.15,
                    spin_params=SpinParams(mode="Simple", rpm=500.0),
                    steps=[Step(pos=0.0, speed=50.0)],
                    fluid=diw,
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=0.15,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[],
                    fluid=ipa,
                ),
            ],
        )
        cfg = SimConfig(grid_resolution=40, output_fps=20.0)
        machine = MachineConfig.eos()

        res = run_simulation(recipe, machine, cfg, dt_macro_s=0.05)
        mb = res.mass_balance
        total_in = mb.initial_volume_ml + mb.injected_volume_ml
        expected_rem = total_in - mb.spun_off_volume_ml - mb.evaporated_volume_ml
        rel_err = abs(expected_rem - mb.remaining_volume_ml) / total_in
        assert rel_err < 1e-4

        cache = LiquidTrajectoryCache(cache_dir=tmp_path)
        traj = cache.get_or_compute(
            recipe, machine, cfg, grid_resolution=40, dt_macro_s=0.05
        )
        assert traj is not None
        mm = traj.open_fields_readonly()
        assert mm is not None
        assert mm.shape[1] == 6
        replayed = replay_coupled_modules(traj, recipe, cfg, module_names=["etching"])
        assert replayed is not None
        assert "etching" in replayed.module_outputs

    def test_cache_key_includes_memmap_schema_version(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import eos_sim.physics.liquid_cache as lc_mod

        recipe = Recipe(
            name="schema_spin",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=0.1,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        cfg = SimConfig(grid_resolution=40, output_fps=20.0)
        machine = MachineConfig.eos()
        assert lc_mod._MEMMAP_SCHEMA_VERSION >= 2
        key_v2 = lc_mod.compute_liquid_cache_key(recipe, machine, cfg, grid_resolution=40)
        monkeypatch.setattr(lc_mod, "_MEMMAP_SCHEMA_VERSION", lc_mod._MEMMAP_SCHEMA_VERSION + 1)
        key_v3 = lc_mod.compute_liquid_cache_key(recipe, machine, cfg, grid_resolution=40)
        assert key_v2 != key_v3


class TestAdvectedChemicalActivity:
    def test_dispense_injects_etch_activity_and_diw_quenches_from_center(self) -> None:
        grid = build_wafer_grid(resolution=48, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=48, etching_tau_s=1.0).to_si()
        solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg_si,
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=0.0,
        )

        dhf = FluidProperties.dhf().to_si()
        diw = FluidProperties.diw().to_si()
        sc1 = DEFAULT_FLUID_PRESETS["SC1"].to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(600.0, "ccw")
        center = np.array([0.0, 0.0], dtype=np.float64)

        # 1. Pure DIW dispense onto zero-activity film keeps activity identically 0.0
        diw_solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg_si,
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=0.0,
        )
        diw_solver.step(0.1, omega, diw, q_m3_s, center, track_chemistry=True)
        assert np.all(diw_solver.state().c == 0.0)

        # 2. SC1 (etch_activity=0.4) dispense injects bounded <= 0.4 activity
        sc1_solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg_si,
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=0.0,
        )
        sc1_solver.step(0.2, omega, sc1, q_m3_s, center, track_chemistry=True)
        sc1_c = sc1_solver.state().c[grid.wafer_mask]
        assert np.max(sc1_c) > 0.1
        assert np.max(sc1_c) <= sc1.etch_activity + 1e-12

        # 3. DHF (etch_activity=1.0) followed by DIW (0.0) quenches center first while outer retains activity
        for _ in range(4):
            solver.step(0.05, omega, dhf, q_m3_s, center, track_chemistry=True)
        c_after_dhf = solver.state().c
        r_m = np.hypot(grid.x_m, grid.y_m)
        center_mask = grid.wafer_mask & (r_m <= 0.02)
        outer_mask = grid.wafer_mask & (r_m >= 0.09)
        assert float(np.mean(c_after_dhf[center_mask])) > 0.5

        solver.step(0.1, omega, diw, q_m3_s, center, track_chemistry=True)
        c_after_diw = solver.state().c
        assert float(np.mean(c_after_diw[center_mask])) < 0.2
        assert float(np.mean(c_after_diw[outer_mask])) > float(np.mean(c_after_diw[center_mask]))

    def test_high_activity_etchant_to_diw_preserves_activity_above_one(self) -> None:
        grid = build_wafer_grid(resolution=40, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=40, etching_tau_s=100.0).to_si()
        strong_dhf = FluidProperties(name="StrongDHF", etch_activity=2.0).to_si()
        diw = FluidProperties.diw().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(800.0, "ccw")
        center = np.array([0.0, 0.0], dtype=np.float64)

        solver = ContinuumFilmSolver(
            grid=grid,
            sim_config_si=cfg_si,
            initial_thickness_m=um_to_m(20.0),
            initial_freshness=0.0,
        )
        for _ in range(10):
            solver.step(0.05, omega, strong_dhf, q_m3_s, center, track_chemistry=True)

        assert float(np.max(solver.state().c[grid.wafer_mask])) > 1.5
        solver.step(0.02, omega, diw, q_m3_s, center, track_chemistry=True)
        assert float(np.max(solver.state().c[grid.wafer_mask])) > 1.2

    def test_center_dispense_rotational_isotropy(self) -> None:
        """9-point isotropic stencil keeps 4-fold axis-vs-diagonal bias < 1% at 56x56."""
        grid = build_wafer_grid(resolution=56, wafer_radius_m=0.15)
        cfg_si = SimConfig(grid_resolution=56).to_si()
        diw = DEFAULT_FLUID_PRESETS["DIW"].to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1000.0)
        omega = rpm_to_rad_per_s(300.0, "ccw")
        center = np.array([0.0, 0.0], dtype=np.float64)

        solver = ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si)
        for _ in range(20):
            solver.step(0.05, omega, diw, q_m3_s, center, track_chemistry=False)

        h = solver.h
        x_1d = grid.x_m[0, :]
        y_1d = grid.y_m[:, 0]

        def sample_bilinear(x_pt: float, y_pt: float) -> float:
            j = int(np.searchsorted(x_1d, x_pt)) - 1
            i = int(np.searchsorted(y_1d, y_pt)) - 1
            tx = (x_pt - x_1d[j]) / (x_1d[j + 1] - x_1d[j])
            ty = (y_pt - y_1d[i]) / (y_1d[i + 1] - y_1d[i])
            return float(
                (1.0 - ty) * ((1.0 - tx) * h[i, j] + tx * h[i, j + 1])
                + ty * ((1.0 - tx) * h[i + 1, j] + tx * h[i + 1, j + 1])
            )

        for r_m in (0.02, 0.04, 0.07):
            h_axis = sample_bilinear(r_m, 0.0)
            h_diag = sample_bilinear(r_m * math.sqrt(0.5), r_m * math.sqrt(0.5))
            rel_diff = abs(h_axis - h_diag) / (0.5 * (h_axis + h_diag))
            assert rel_diff < 0.01


class TestDualNozzleFilmSolver:
    @staticmethod
    def _make_solver(
        resolution: int = 48,
        nozzle_impact_radius_mm: float = 5.0,
    ) -> tuple[ContinuumFilmSolver, object]:
        grid = build_wafer_grid(resolution=resolution, wafer_radius_m=0.15)
        cfg_si = SimConfig(
            grid_resolution=resolution,
            nozzle_impact_radius_mm=nozzle_impact_radius_mm,
        ).to_si()
        return ContinuumFilmSolver(grid=grid, sim_config_si=cfg_si), cfg_si

    def test_main_only_equivalence_with_explicit_zero_side_nozzle(self) -> None:
        s_legacy, _ = self._make_solver()
        s_dual_zero, _ = self._make_solver()
        fluid = FluidProperties.dhf().to_si()
        q_main = ml_per_min_to_m3_per_s(1200.0)
        omega = rpm_to_rad_per_s(300.0, "ccw")
        p_main = np.array([0.02, -0.01], dtype=np.float64)
        p_side = np.array([-0.06, 0.04], dtype=np.float64)

        for _ in range(4):
            s_legacy.step(0.05, omega, fluid, q_main, p_main, track_chemistry=True)
            s_dual_zero.step(
                0.05,
                omega,
                fluid,
                q_main,
                p_main,
                side_flow_rate_m3_s=0.0,
                side_nozzle_pos_wafer_m=p_side,
                track_chemistry=True,
            )

        np.testing.assert_allclose(s_dual_zero.h, s_legacy.h, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(s_dual_zero.c, s_legacy.c, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(s_dual_zero.tau_w, s_legacy.tau_w, rtol=1e-12, atol=1e-15)
        assert s_dual_zero.injected_volume_m3 == pytest.approx(
            s_legacy.injected_volume_m3, rel=1e-12
        )

    def test_side_only_injects_strictly_at_side_footprint(self) -> None:
        solver, _ = self._make_solver()
        grid = solver.grid
        fluid = FluidProperties.dhf().to_si()
        q_side = ml_per_min_to_m3_per_s(900.0)
        p_main = np.array([0.05, 0.05], dtype=np.float64)
        p_side = np.array([-0.06, -0.04], dtype=np.float64)

        solver.step(
            dt_s=0.05,
            omega_rad_s=rpm_to_rad_per_s(100.0, "ccw"),
            fluid_si=fluid,
            flow_rate_m3_s=0.0,
            nozzle_pos_wafer_m=p_main,
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=p_side,
            track_chemistry=True,
        )

        st = solver.state()
        assert solver.injected_volume_m3 == pytest.approx(q_side * 0.05, rel=1e-9)
        dist_main = np.hypot(grid.x_m - p_main[0], grid.y_m - p_main[1])
        dist_side = np.hypot(grid.x_m - p_side[0], grid.y_m - p_side[1])
        near_main = grid.wafer_mask & (dist_main < 0.015)
        near_side = grid.wafer_mask & (dist_side < 0.015)
        assert float(np.max(st.h_m[near_side])) > 0.0
        assert float(np.max(st.c[near_side])) > 0.0
        assert float(np.max(st.tau_w_pa[near_side])) > 0.0
        assert float(np.max(st.h_m[near_main])) == pytest.approx(0.0, abs=1e-12)
        assert float(np.max(st.c[near_main])) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("track_chemistry", [True, False])
    @pytest.mark.parametrize(
        ("q_main_ml", "q_side_ml"),
        [
            (0.0, 0.0),
            (0.0, 1500.0),
            (1500.0, 0.0),
            (3000.0, 1.0),
            (2500.0, 2500.0),
        ],
    )
    def test_both_nozzles_extreme_flow_ratios_and_mass_balance(
        self, q_main_ml: float, q_side_ml: float, track_chemistry: bool
    ) -> None:
        solver, _ = self._make_solver()
        fluid = FluidProperties.dhf().to_si()
        q_main = ml_per_min_to_m3_per_s(q_main_ml)
        q_side = ml_per_min_to_m3_per_s(q_side_ml)
        p_main = np.array([0.04, 0.0], dtype=np.float64)
        p_side = np.array([-0.05, 0.03], dtype=np.float64)
        dt_s = 0.05

        solver.step(
            dt_s=dt_s,
            omega_rad_s=rpm_to_rad_per_s(300.0, "ccw"),
            fluid_si=fluid,
            flow_rate_m3_s=q_main,
            nozzle_pos_wafer_m=p_main,
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=p_side,
            track_chemistry=track_chemistry,
        )

        st = solver.state()
        assert np.all(np.isfinite(st.h_m))
        assert np.all(st.h_m >= 0.0)
        assert np.all(np.isfinite(st.c))
        assert np.all(st.c >= 0.0)
        assert np.all(np.isfinite(st.tau_w_pa))

        expected_inj = (q_main + q_side) * dt_s
        assert solver.injected_volume_m3 == pytest.approx(expected_inj, rel=1e-9, abs=1e-18)
        total_in = solver.initial_volume_m3 + solver.injected_volume_m3
        if total_in > 0.0:
            expected_rem = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
            assert abs(expected_rem - solver.remaining_volume_m3) / total_in < 1e-6

    @pytest.mark.parametrize("track_chemistry", [True, False])
    def test_large_dt_triggers_stable_cfl_substepping(self, track_chemistry: bool) -> None:
        solver, _ = self._make_solver()
        fluid = FluidProperties.dhf().to_si()
        q_main = ml_per_min_to_m3_per_s(1200.0)
        q_side = ml_per_min_to_m3_per_s(800.0)
        dt_s = 0.5
        solver.step(
            dt_s=dt_s,
            omega_rad_s=rpm_to_rad_per_s(300.0, "ccw"),
            fluid_si=fluid,
            flow_rate_m3_s=q_main,
            nozzle_pos_wafer_m=np.array([0.03, 0.0], dtype=np.float64),
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=np.array([-0.04, 0.02], dtype=np.float64),
            track_chemistry=track_chemistry,
        )
        assert solver.substeps_taken > 1
        assert np.all(np.isfinite(solver.h))
        assert np.all(solver.h >= 0.0)
        total_in = solver.initial_volume_m3 + solver.injected_volume_m3
        expected_rem = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
        assert solver.injected_volume_m3 == pytest.approx((q_main + q_side) * dt_s, rel=1e-9)
        assert abs(expected_rem - solver.remaining_volume_m3) / total_in < 1e-6

    def test_off_wafer_and_coincident_nozzles_are_stable(self) -> None:
        fluid = FluidProperties.dhf().to_si()
        q_main = ml_per_min_to_m3_per_s(800.0)
        q_side = ml_per_min_to_m3_per_s(600.0)
        omega = rpm_to_rad_per_s(200.0, "ccw")

        # Main off-wafer, Side on-wafer
        s_off, _ = self._make_solver()
        p_off = np.array([0.25, 0.25], dtype=np.float64)
        p_on = np.array([0.0, 0.0], dtype=np.float64)
        s_off.step(
            0.05,
            omega,
            fluid,
            q_main,
            p_off,
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=p_on,
        )
        assert np.all(np.isfinite(s_off.h))
        assert np.all(np.isfinite(s_off.c))
        assert s_off.injected_volume_m3 == pytest.approx((q_main + q_side) * 0.05, rel=1e-9)
        assert s_off.spun_off_volume_m3 >= q_main * 0.05 * (1.0 - 1e-9)
        assert s_off.remaining_volume_m3 > 0.0

        # Both off-wafer -> zero phantom mass on wafer
        s_both_off, _ = self._make_solver()
        s_both_off.step(
            0.05,
            omega,
            fluid,
            q_main,
            p_off,
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=np.array([-0.25, -0.25], dtype=np.float64),
        )
        assert np.all(np.isfinite(s_both_off.h))
        assert np.all(np.isfinite(s_both_off.c))
        assert s_both_off.remaining_volume_m3 == pytest.approx(0.0, abs=1e-18)
        assert s_both_off.spun_off_volume_m3 == pytest.approx(
            s_both_off.injected_volume_m3, rel=1e-9
        )

        # Coincident nozzles (distance -> 0) and dry-wafer start
        s_coin, _ = self._make_solver()
        s_coin.step(
            0.05,
            omega,
            fluid,
            q_main,
            np.array([0.02, 0.02], dtype=np.float64),
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=np.array([0.02 + 1e-9, 0.02], dtype=np.float64),
        )
        assert np.all(np.isfinite(s_coin.h))
        assert np.all(s_coin.h >= 0.0)
        assert np.all(np.isfinite(s_coin.c))
        assert np.all((s_coin.c >= 0.0) & (s_coin.c <= 1.0 + 1e-9))

        # dt_s = 0.0 is a safe no-op
        h_before = s_coin.h.copy()
        s_coin.step(
            0.0,
            omega,
            fluid,
            q_main,
            p_on,
            side_flow_rate_m3_s=q_side,
            side_nozzle_pos_wafer_m=p_on,
        )
        assert np.array_equal(s_coin.h, h_before)

    def test_dual_nozzle_serial_vs_parallel_parity_same_resolution(self) -> None:
        fluid = FluidProperties.dhf().to_si()
        q_main = ml_per_min_to_m3_per_s(1000.0)
        q_side = ml_per_min_to_m3_per_s(600.0)
        omega = rpm_to_rad_per_s(300.0, "ccw")
        sigma_m = 0.006
        jet_main = _nozzle_jet_accel_scale(q_main, _DEFAULT_NOZZLE_RADIUS_M, sigma_m)
        jet_side = _nozzle_jet_accel_scale(q_side, _DEFAULT_NOZZLE_RADIUS_M, sigma_m)
        g_eff = _effective_leveling_gravity(fluid)
        eff_evap = effective_evaporation_rate_m_s(fluid, omega, 0.0)
        nx, ny = 0.03, 0.01
        snx, sny = -0.04, -0.02
        dt_s = 0.05

        # Full chemistry parity at identical resolution
        s_ser, cfg_si = self._make_solver(resolution=80, nozzle_impact_radius_mm=6.0)
        s_par, _ = self._make_solver(resolution=80, nozzle_impact_radius_mm=6.0)
        s_ser._update_thermal_and_viscosity(0.0, omega, fluid, q_main, nx, ny, q_side, snx, sny)
        s_par._update_thermal_and_viscosity(0.0, omega, fluid, q_main, nx, ny, q_side, snx, sny)
        assert isinstance(cfg_si, type(s_ser.cfg_si))
        inj_s, spun_s, evap_s, _ = s_ser._kernel.advance_cfl(
            s_ser.h, s_ser.c, s_ser._mobility, dt_s, cfg_si.cfl_max, omega, g_eff,
            cfg_si.leveling_coeff, eff_evap, cfg_si.etching_tau_s, q_main, nx, ny,
            sigma_m, jet_main, float(fluid.etch_activity), q_side, snx, sny, jet_side,
            True, "serial",
        )
        inj_p, spun_p, evap_p, _ = s_par._kernel.advance_cfl(
            s_par.h, s_par.c, s_par._mobility, dt_s, cfg_si.cfl_max, omega, g_eff,
            cfg_si.leveling_coeff, eff_evap, cfg_si.etching_tau_s, q_main, nx, ny,
            sigma_m, jet_main, float(fluid.etch_activity), q_side, snx, sny, jet_side,
            True, "parallel_soa",
        )
        np.testing.assert_allclose(s_par.h, s_ser.h, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(s_par.c, s_ser.c, rtol=1e-12, atol=1e-15)
        assert inj_p == pytest.approx(inj_s, rel=1e-12)
        assert spun_p == pytest.approx(spun_s, rel=1e-12, abs=1e-18)
        assert evap_p == pytest.approx(evap_s, rel=1e-12, abs=1e-18)

        # H-only parity at identical resolution
        h_ser, _ = self._make_solver(resolution=80, nozzle_impact_radius_mm=6.0)
        h_par, _ = self._make_solver(resolution=80, nozzle_impact_radius_mm=6.0)
        h_ser._update_thermal_and_viscosity(0.0, omega, fluid, q_main, nx, ny, q_side, snx, sny)
        h_par._update_thermal_and_viscosity(0.0, omega, fluid, q_main, nx, ny, q_side, snx, sny)
        hinj_s, hspun_s, hevap_s, _ = h_ser._kernel.advance_cfl(
            h_ser.h, h_ser.c, h_ser._mobility, dt_s, cfg_si.cfl_max, omega, g_eff,
            cfg_si.leveling_coeff, eff_evap, cfg_si.etching_tau_s, q_main, nx, ny,
            sigma_m, jet_main, float(fluid.etch_activity), q_side, snx, sny, jet_side,
            False, "serial",
        )
        hinj_p, hspun_p, hevap_p, _ = h_par._kernel.advance_cfl(
            h_par.h, h_par.c, h_par._mobility, dt_s, cfg_si.cfl_max, omega, g_eff,
            cfg_si.leveling_coeff, eff_evap, cfg_si.etching_tau_s, q_main, nx, ny,
            sigma_m, jet_main, float(fluid.etch_activity), q_side, snx, sny, jet_side,
            False, "parallel_soa",
        )
        np.testing.assert_allclose(h_par.h, h_ser.h, rtol=1e-12, atol=1e-15)
        assert hinj_p == pytest.approx(hinj_s, rel=1e-12)
        assert hspun_p == pytest.approx(hspun_s, rel=1e-12, abs=1e-18)
        assert hevap_p == pytest.approx(hevap_s, rel=1e-12, abs=1e-18)

    def test_dual_nozzle_thermal_update_warms_both_footprints_and_scales_by_flow(self) -> None:
        hot_fluid = FluidProperties(
            name="HotDIW",
            density_kg_m3=998.0,
            viscosity_mpa_s=1.0,
            surface_tension_mn_m=72.8,
            temperature_c=60.0,
        ).to_si()
        p_main = np.array([0.05, 0.0], dtype=np.float64)
        p_side = np.array([-0.06, 0.0], dtype=np.float64)
        solver, _ = self._make_solver()
        grid = solver.grid
        solver.step(
            0.05,
            rpm_to_rad_per_s(100.0, "ccw"),
            hot_fluid,
            ml_per_min_to_m3_per_s(1000.0),
            p_main,
            side_flow_rate_m3_s=ml_per_min_to_m3_per_s(1000.0),
            side_nozzle_pos_wafer_m=p_side,
        )
        t_film = solver.state().t_film_k
        assert t_film is not None
        near_main = grid.wafer_mask & (np.hypot(grid.x_m - p_main[0], grid.y_m - p_main[1]) < 0.01)
        near_side = grid.wafer_mask & (np.hypot(grid.x_m - p_side[0], grid.y_m - p_side[1]) < 0.01)
        assert float(np.max(t_film[near_main])) > 320.0
        assert float(np.max(t_film[near_side])) > 320.0

        # Extreme ratio (3000 / 1 mL/min): main footprint stays warmer over a wider ring than tiny side trickle
        s_ext, _ = self._make_solver()
        ring_main = grid.wafer_mask & (
            np.abs(np.hypot(grid.x_m - p_main[0], grid.y_m - p_main[1]) - 0.025) < 0.008
        )
        ring_side = grid.wafer_mask & (
            np.abs(np.hypot(grid.x_m - p_side[0], grid.y_m - p_side[1]) - 0.025) < 0.008
        )
        s_ext.h[grid.wafer_mask] = um_to_m(50.0)
        s_ext._update_thermal_and_viscosity(
            0.0,
            rpm_to_rad_per_s(100.0, "ccw"),
            hot_fluid,
            ml_per_min_to_m3_per_s(3000.0),
            float(p_main[0]),
            float(p_main[1]),
            ml_per_min_to_m3_per_s(1.0),
            float(p_side[0]),
            float(p_side[1]),
        )
        assert float(np.mean(s_ext.t_film_k[ring_main])) > float(
            np.mean(s_ext.t_film_k[ring_side])
        )


class TestNativeFilmKernelEdgeCases:
    def _make_kernel(self, resolution: int = 32) -> tuple[Any, WaferGrid]:
        from eos_sim._native_loader import get_native_module

        native = get_native_module()
        grid = build_wafer_grid(resolution=resolution, wafer_radius_m=0.15)
        kernel = native.FilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m)
        return kernel, grid

    def test_dt_le_1e_12_returns_zero_tuple_without_mutating_fields(self) -> None:
        kernel, grid = self._make_kernel(32)
        h = np.where(grid.wafer_mask, 50e-6, 0.0).astype(np.float64)
        c = np.where(grid.wafer_mask, 0.42, 0.0).astype(np.float64)
        mob = np.where(grid.wafer_mask, 3.0e5, 0.0).astype(np.float64)
        h_ref = h.copy()
        c_ref = c.copy()

        for dt_val in (0.0, -1.0e-3, 1.0e-12, 5.0e-13):
            res = kernel.advance_cfl(
                h, c, mob,
                dt_total=dt_val,
                cfl_max=0.25,
                omega=10.0,
                g_eff=9.81,
                leveling_coeff=1.0,
                eff_evap_m_s=1.0e-6,
                tau_chem_s=5.0,
                active_flow=2.0e-5,
                nozzle_x_m=0.0,
                nozzle_y_m=0.0,
                sigma_m=0.005,
                jet_accel_scale=0.0,
                inlet_activity=1.0,
                track_chemistry=True,
                mode="serial",
            )
            assert res == (0.0, 0.0, 0.0, 0)
            np.testing.assert_array_equal(h, h_ref)
            np.testing.assert_array_equal(c, c_ref)

    def test_nozzle_outside_wafer_accounts_all_volume_as_spun_off(self) -> None:
        kernel, grid = self._make_kernel(32)
        h = np.zeros_like(grid.x_m, dtype=np.float64)
        c = np.zeros_like(grid.x_m, dtype=np.float64)
        mob = np.where(grid.wafer_mask, 3.0e5, 0.0).astype(np.float64)
        dt_total = 0.05
        q_main = 2.0e-5
        inj, spun, evap, steps = kernel.advance_cfl(
            h, c, mob,
            dt_total=dt_total,
            cfl_max=0.25,
            omega=10.0,
            g_eff=9.81,
            leveling_coeff=1.0,
            eff_evap_m_s=0.0,
            tau_chem_s=5.0,
            active_flow=q_main,
            nozzle_x_m=0.5,
            nozzle_y_m=0.5,
            sigma_m=0.005,
            jet_accel_scale=0.0,
            inlet_activity=1.0,
            track_chemistry=True,
            mode="parallel_soa",
        )
        assert steps >= 1
        assert inj == pytest.approx(q_main * dt_total, rel=1e-12)
        assert spun == pytest.approx(inj, rel=1e-12)
        assert evap == 0.0
        assert float(np.sum(h)) == 0.0

    def test_invalid_array_dtype_contiguity_and_shape_raise_value_error(self) -> None:
        from eos_sim._native_loader import get_native_module

        native = get_native_module()
        grid = build_wafer_grid(resolution=16, wafer_radius_m=0.15)

        # Shape mismatch on constructor
        with pytest.raises(ValueError):
            native.FilmKernel(grid.x_m[:-1, :], grid.y_m, grid.wafer_mask, grid.dx_m)

        # Non-contiguous array on constructor
        with pytest.raises(ValueError):
            native.FilmKernel(np.asfortranarray(grid.x_m), grid.y_m, grid.wafer_mask, grid.dx_m)

        # float32 dtype on constructor
        with pytest.raises(ValueError):
            native.FilmKernel(grid.x_m.astype(np.float32), grid.y_m, grid.wafer_mask, grid.dx_m)

        # Invalid dx on constructor
        with pytest.raises(ValueError):
            native.FilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, 0.0)
        with pytest.raises(ValueError):
            native.FilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, -1.0e-3)
        with pytest.raises(ValueError):
            native.FilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, float("nan"))

        kernel = native.FilmKernel(grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m)
        h = np.zeros_like(grid.x_m, dtype=np.float64)
        c = np.zeros_like(grid.x_m, dtype=np.float64)
        mob = np.where(grid.wafer_mask, 3.0e5, 0.0).astype(np.float64)

        kwargs = dict(
            dt_total=0.01,
            cfl_max=0.25,
            omega=10.0,
            g_eff=9.81,
            leveling_coeff=1.0,
            eff_evap_m_s=0.0,
            tau_chem_s=5.0,
            active_flow=0.0,
            nozzle_x_m=0.0,
            nozzle_y_m=0.0,
            sigma_m=0.005,
            jet_accel_scale=0.0,
            inlet_activity=1.0,
            track_chemistry=True,
            mode="serial",
        )

        # Shape mismatch on step
        with pytest.raises(ValueError):
            kernel.advance_cfl(h[:-1, :], c, mob, **kwargs)

        # Non-contiguous h on step
        with pytest.raises(ValueError):
            kernel.advance_cfl(np.asfortranarray(h), c, mob, **kwargs)

        # float32 h on step
        with pytest.raises(ValueError):
            kernel.advance_cfl(h.astype(np.float32), c, mob, **kwargs)

        # Read-only h on step (must raise ValueError, not PanicException)
        h_ro = h.copy()
        h_ro.flags.writeable = False
        with pytest.raises(ValueError):
            kernel.advance_cfl(h_ro, c, mob, **kwargs)

        # Aliased h and c on step (must raise ValueError, not PanicException)
        with pytest.raises(ValueError):
            kernel.advance_cfl(h, h, mob, **kwargs)

        # Read-only output buffer in compute_derived_fields / update_thermal_and_viscosity
        ux_ro = np.zeros_like(h)
        ux_ro.flags.writeable = False
        uy = np.zeros_like(h)
        tau = np.zeros_like(h)
        with pytest.raises(ValueError):
            native.compute_derived_fields(
                h, ux_ro, uy, tau, mob, grid.x_m, grid.y_m, grid.wafer_mask,
                grid.dx_m, 998.0, 10.0, 9.81, 1.0,
            )
        t_ro = np.full_like(h, 296.15)
        t_ro.flags.writeable = False
        with pytest.raises(ValueError):
            native.update_thermal_and_viscosity(
                h, t_ro, mob, grid.x_m, grid.y_m, grid.wafer_mask,
                grid.wafer_radius_m, 0.01, 998.0, 1.0e-3, 1800.0, False,
                296.15, 296.15, 4184.0, 0.5, 10.0, 0.0, 0.0, 0.0, False,
            )

    def test_film_solver_removes_legacy_numba_cfl_kernels(self) -> None:
        import eos_sim.physics.film_solver as fs_mod

        for removed in (
            "_advance_film_cfl_kernel",
            "_advance_film_cfl_kernel_serial",
            "_advance_film_h_only_cfl_kernel",
            "_advance_film_h_only_cfl_kernel_serial",
            "_SERIAL_KERNEL_MAX_RESOLUTION",
            "_SERIAL_H_ONLY_MAX_RESOLUTION",
        ):
            assert not hasattr(fs_mod, removed), f"{removed} should be removed"

    def test_film_solver_matches_pre_migration_numba_baseline(self) -> None:
        baseline_path = pathlib.Path(__file__).resolve().parent / "fixtures" / "numba_film_baseline.npz"
        base = np.load(baseline_path)
        cfg = SimConfig().to_si()
        from eos_sim.core.models import WaferGeometry

        wafer = WaferGeometry().to_si()
        env = EnvironmentProperties().to_si()
        machine = MachineConfig.eos().to_si()
        fluid = FluidProperties().to_si()
        fluid_warm = FluidProperties(temperature_c=45.0, auto_temp_scaling=True).to_si()
        grid = build_wafer_grid(80, wafer.radius_m)
        rim_mask = grid.wafer_mask & (grid.r_m > 0.14)
        assert np.any(rim_mask)

        def rel_rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
            diff = a[mask] - b[mask]
            denom = float(np.sqrt(np.mean(b[mask] ** 2)))
            if denom == 0.0:
                return float(np.sqrt(np.mean(diff ** 2)))
            return float(np.sqrt(np.mean(diff ** 2))) / denom

        def assert_mass_conserved(solver: ContinuumFilmSolver) -> None:
            total_in = solver.initial_volume_m3 + solver.injected_volume_m3
            expected_rem = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
            assert abs(expected_rem - solver.remaining_volume_m3) / total_in < 1e-6

        # 1. Dual nozzle + chemistry
        s = ContinuumFilmSolver(
            grid, cfg, initial_thickness_m=20e-6, initial_freshness=0.2,
            wafer_si=wafer, environment_si=env, machine_si=machine,
        )
        nozzle_main = np.array([0.0, 0.0], dtype=np.float64)
        nozzle_side = np.array([0.08, 0.02], dtype=np.float64)
        for _ in range(5):
            s.step(
                0.05, 10.0, fluid, flow_rate_m3_s=2.0e-5, nozzle_pos_wafer_m=nozzle_main,
                side_flow_rate_m3_s=1.0e-5, side_nozzle_pos_wafer_m=nozzle_side,
                track_chemistry=True, update_derived=True,
            )
        assert rel_rmse(s.h, base["dual_h"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s.c, base["dual_c"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s.ux, base["dual_ux"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s.uy, base["dual_uy"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s.tau_w, base["dual_tau"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s.h, base["dual_h"], rim_mask) < 1e-5
        assert rel_rmse(s.c, base["dual_c"], rim_mask) < 1e-5
        assert_mass_conserved(s)

        # 2. Spin-dry H-only with thermal scaling
        s2 = ContinuumFilmSolver(
            grid, cfg, initial_thickness_m=50e-6, initial_freshness=1.0,
            wafer_si=wafer, environment_si=env, machine_si=machine,
        )
        for _ in range(5):
            s2.step(0.05, 100.0, fluid_warm, flow_rate_m3_s=0.0, track_chemistry=False, update_derived=True)
        assert rel_rmse(s2.h, base["dry_h"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s2.t_film_k, base["dry_t"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s2.h, base["dry_h"], rim_mask) < 1e-5
        assert_mass_conserved(s2)

        # 3. Dry start with dispense
        s3 = ContinuumFilmSolver(
            grid, cfg, initial_thickness_m=0.0, initial_freshness=0.0,
            wafer_si=wafer, environment_si=env, machine_si=machine,
        )
        for _ in range(5):
            s3.step(0.05, 20.0, fluid, flow_rate_m3_s=3.0e-5, nozzle_pos_wafer_m=nozzle_main, track_chemistry=True, update_derived=True)
        assert rel_rmse(s3.h, base["start_h"], grid.wafer_mask) < 1e-5
        assert rel_rmse(s3.c, base["start_c"], grid.wafer_mask) < 1e-5
        start_rim_wet = rim_mask & (base["start_h"] > 1e-12)
        if np.any(start_rim_wet):
            assert rel_rmse(s3.h, base["start_h"], start_rim_wet) < 1e-5
        assert_mass_conserved(s3)





