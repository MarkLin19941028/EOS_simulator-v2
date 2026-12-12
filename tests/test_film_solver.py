"""Tests for mass-conserving 2D continuum thin-film solver and Numba kernels."""

from __future__ import annotations

import math
import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties
from eos_sim.core.units import ml_per_min_to_m3_per_s, rpm_to_rad_per_s, um_to_m
from eos_sim.physics.film_solver import (
    ContinuumFilmSolver,
    FilmSolverState,
    _advance_film_cfl_kernel,
    _advance_film_h_only_cfl_kernel,
    _advance_film_h_only_cfl_kernel_serial,
    _effective_leveling_gravity,
    effective_evaporation_rate_m_s,
)
from eos_sim.physics.radial import build_wafer_grid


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

        fluid = FluidProperties.diw().to_si()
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
        fluid = FluidProperties.diw().to_si()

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
        fluid = FluidProperties.diw().to_si()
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

        fluid = FluidProperties.diw().to_si()
        q_m3_s = ml_per_min_to_m3_per_s(1500.0)
        omega = rpm_to_rad_per_s(500.0, "ccw")
        nozzle_pos_m = np.array([0.04, -0.02], dtype=np.float64)
        g_eff = _effective_leveling_gravity(fluid)
        eff_evap = effective_evaporation_rate_m_s(fluid, omega, cfg_si.rpm_evap_coeff)

        for _ in range(8):
            inj_p, spun_p, evap_p, steps_p = _advance_film_cfl_kernel(
                s_par.h,
                s_par.c,
                s_par._h_buf,
                s_par._c_buf,
                s_par._weights_buf,
                g_par.x_m,
                g_par.y_m,
                g_par.wafer_mask,
                g_par.dx_m,
                0.05,
                cfg_si.cfl_max,
                fluid.density_kg_m3,
                fluid.viscosity_pa_s,
                omega,
                g_eff,
                cfg_si.leveling_coeff,
                eff_evap,
                cfg_si.etching_tau_s,
                q_m3_s,
                float(nozzle_pos_m[0]),
                float(nozzle_pos_m[1]),
                cfg_si.nozzle_impact_radius_m,
            )
            inj_pho, spun_pho, evap_pho, steps_pho = _advance_film_h_only_cfl_kernel(
                s_par_ho.h,
                s_par_ho._h_buf,
                s_par_ho._weights_buf,
                g_par_ho.x_m,
                g_par_ho.y_m,
                g_par_ho.wafer_mask,
                g_par_ho.dx_m,
                0.05,
                cfg_si.cfl_max,
                fluid.density_kg_m3,
                fluid.viscosity_pa_s,
                omega,
                g_eff,
                cfg_si.leveling_coeff,
                eff_evap,
                q_m3_s,
                float(nozzle_pos_m[0]),
                float(nozzle_pos_m[1]),
                cfg_si.nozzle_impact_radius_m,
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

        fluid = FluidProperties.diw().to_si()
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
