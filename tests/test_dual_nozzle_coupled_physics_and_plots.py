"""Tests for dual-nozzle coupled physics modules (Etching, PRE, Charging) and Explorer 2D plots."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import ArmState, KinematicsState
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    WaferGeometry,
)
from eos_sim.core.units import ml_per_min_to_m3_per_s, rpm_to_rad_per_s
from eos_sim.physics.charging import ChargingModule
from eos_sim.physics.etching import EtchingModule
from eos_sim.physics.film_solver import FilmSolverState
from eos_sim.physics.pre import PREModule
from eos_sim.physics.radial import build_wafer_grid
from eos_sim.physics.runner import FilmKeyframe
from eos_sim.ui.plots import (
    build_charging_heatmap_figure,
    build_etching_heatmap_figure,
    build_film_heatmap_figure,
    build_pre_defect_map_figure,
)


def _make_grid(resolution: int = 41) -> object:
    return build_wafer_grid(resolution=resolution, wafer_radius_m=0.15)


def _make_uniform_film(
    resolution: int = 41,
    *,
    h_m: float = 5.0e-5,
    tau_w_pa: float = 1.0,
    c: float = 1.0,
    ux_m_s: float = 0.0,
    uy_m_s: float = 0.0,
) -> FilmSolverState:
    shape = (resolution, resolution)
    return FilmSolverState(
        h_m=np.full(shape, h_m, dtype=np.float64),
        ux_m_s=np.full(shape, ux_m_s, dtype=np.float64),
        uy_m_s=np.full(shape, uy_m_s, dtype=np.float64),
        tau_w_pa=np.full(shape, tau_w_pa, dtype=np.float64),
        c=np.full(shape, c, dtype=np.float64),
        wet_mask=np.full(shape, h_m > 0.0, dtype=np.bool_),
        wet_coverage_pct=100.0 if h_m > 0.0 else 0.0,
        remaining_volume_m3=float(h_m) * (np.pi * 0.15 * 0.15),
    )


def _make_kin_state(
    *,
    main_pos_mm: tuple[float, float] | None = None,
    main_flow_ml_min: float = 0.0,
    side_pos_mm: tuple[float, float] | None = None,
    side_flow_ml_min: float = 0.0,
    fluid: FluidProperties | None = None,
    rpm: float = 500.0,
    time_s: float = 0.0,
) -> KinematicsState:
    main_arr = np.asarray(main_pos_mm, dtype=np.float64) if main_pos_mm is not None else None
    side_arr = np.asarray(side_pos_mm, dtype=np.float64) if side_pos_mm is not None else None
    return KinematicsState(
        time_s=time_s,
        state=ArmState.RUNNING_PROCESS,
        process_index=0,
        active_arm_id=2 if (main_pos_mm is not None or side_pos_mm is not None) else 0,
        is_spraying=(main_flow_ml_min > 0.0 or side_flow_ml_min > 0.0),
        flow_rate_ml_min=main_flow_ml_min,
        flow_rate_m3_s=ml_per_min_to_m3_per_s(main_flow_ml_min),
        rpm=rpm,
        omega_rad_s=rpm_to_rad_per_s(rpm),
        wafer_angle_rad=0.0,
        nozzle_pos_chamber_mm=main_arr,
        nozzle_pos_wafer_mm=main_arr,
        nozzle_speed_mms=0.0,
        step_label="test",
        fluid=fluid if fluid is not None else FluidProperties.dhf(),
        side_flow_rate_ml_min=side_flow_ml_min,
        side_flow_rate_m3_s=ml_per_min_to_m3_per_s(side_flow_ml_min),
        side_nozzle_pos_chamber_mm=side_arr,
        side_nozzle_pos_wafer_mm=side_arr,
    )


def _nearest_idx(grid: object, x_mm: float, y_mm: float) -> tuple[int, int]:
    dist2 = (grid.x_m - x_mm * 1.0e-3) ** 2 + (grid.y_m - y_mm * 1.0e-3) ** 2  # type: ignore[attr-defined]
    return tuple(int(v) for v in np.unravel_index(int(np.argmin(dist2)), dist2.shape))  # type: ignore[return-value]


class TestDualNozzleEtching:
    def _cfg(self) -> SimConfig:
        return SimConfig(
            grid_resolution=41,
            output_fps=20.0,
            keyframe_fps=10.0,
            etching_global_scale=1.0,
            etching_saturation_thickness_um=20.0,
            etching_shear_coeff=0.0,
            etching_impingement_bonus=2.0,
            nozzle_impact_radius_mm=15.0,
        )

    def test_main_only_side_only_and_both_impingement(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg().to_si()
        film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=1.0, c=1.0)
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()

        main_pt = (-50.0, 0.0)
        side_pt = (50.0, 0.0)
        i_main, j_main = _nearest_idx(grid, *main_pt)
        i_side, j_side = _nearest_idx(grid, *side_pt)

        mod_main = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_main.on_step(
            0.1,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=0.0),
            grid,
            cfg_si,
        )
        res_main = mod_main.finalize(grid, cfg_si)

        mod_side = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_side.on_step(
            0.1,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=0.0, side_pos_mm=side_pt, side_flow_ml_min=1000.0),
            grid,
            cfg_si,
        )
        res_side = mod_side.finalize(grid, cfg_si)

        mod_both = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_both.on_step(
            0.1,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=1000.0),
            grid,
            cfg_si,
        )
        res_both = mod_both.finalize(grid, cfg_si)

        # Symmetry between main-only and side-only
        assert res_main.final_etch_amount[i_main, j_main] > res_main.final_etch_amount[i_side, j_side]
        assert res_side.final_etch_amount[i_side, j_side] > res_side.final_etch_amount[i_main, j_main]
        assert res_main.final_etch_amount[i_main, j_main] == pytest.approx(
            res_side.final_etch_amount[i_side, j_side], rel=1.0e-6
        )

        # Both nozzles accumulate enhancement at BOTH locations
        assert res_both.final_etch_amount[i_side, j_side] > res_main.final_etch_amount[i_side, j_side]
        assert res_both.final_etch_amount[i_main, j_main] > res_side.final_etch_amount[i_main, j_main]
        assert res_both.mean_etch_amount > res_main.mean_etch_amount

        # Keyframes preserve dual-nozzle wafer-frame positions
        assert len(res_both.keyframes) > 0
        kf = res_both.keyframes[-1]
        assert kf.nozzle_pos_wafer_mm == pytest.approx(main_pt)
        assert kf.side_nozzle_pos_wafer_mm == pytest.approx(side_pt)

    def test_non_etching_fluid_produces_strictly_zero_etch(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg().to_si()
        film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=2.0, c=0.0)
        diw = replace(FluidProperties.diw(), etch_activity=0.0)
        mod = EtchingModule(wafer_si=WaferGeometry().to_si(), machine_si=MachineConfig.treos().to_si())
        mod.on_step(
            0.2,
            film,
            _make_kin_state(
                main_pos_mm=(-40.0, 0.0),
                main_flow_ml_min=1500.0,
                side_pos_mm=(40.0, 0.0),
                side_flow_ml_min=1500.0,
                fluid=diw,
            ),
            grid,
            cfg_si,
        )
        res = mod.finalize(grid, cfg_si)
        assert np.all(res.final_etch_amount == 0.0)
        assert res.mean_etch_amount == 0.0

    def test_dry_wafer_zero_flow_off_wafer_and_coincident(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg().to_si()
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()

        # Dry wafer + zero flow
        dry_film = _make_uniform_film(41, h_m=0.0, tau_w_pa=0.0, c=1.0)
        mod_dry = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_dry.on_step(
            0.1,
            dry_film,
            _make_kin_state(main_pos_mm=(0.0, 0.0), main_flow_ml_min=0.0, side_pos_mm=(30.0, 0.0), side_flow_ml_min=0.0),
            grid,
            cfg_si,
        )
        res_dry = mod_dry.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res_dry.final_etch_amount))
        assert np.all(res_dry.final_etch_amount == 0.0)

        # Mixed on-wafer / off-wafer and both off-wafer
        wet_film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=1.0, c=1.0)
        for main_pt, side_pt in [((0.0, 0.0), (500.0, 500.0)), ((400.0, 0.0), (-400.0, 0.0))]:
            mod_off = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
            mod_off.on_step(
                0.1,
                wet_film,
                _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=1000.0),
                grid,
                cfg_si,
            )
            res_off = mod_off.finalize(grid, cfg_si)
            assert np.all(np.isfinite(res_off.final_etch_amount))

        # Coincident dual nozzles: finite and monotonic vs single nozzle
        pt = (0.0, 0.0)
        i0, j0 = _nearest_idx(grid, *pt)
        mod_single = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_single.on_step(
            0.1,
            wet_film,
            _make_kin_state(main_pos_mm=pt, main_flow_ml_min=1000.0, side_pos_mm=pt, side_flow_ml_min=0.0),
            grid,
            cfg_si,
        )
        res_single = mod_single.finalize(grid, cfg_si)

        mod_coinc = EtchingModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_coinc.on_step(
            0.1,
            wet_film,
            _make_kin_state(main_pos_mm=pt, main_flow_ml_min=1000.0, side_pos_mm=pt, side_flow_ml_min=1000.0),
            grid,
            cfg_si,
        )
        res_coinc = mod_coinc.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res_coinc.final_etch_amount))
        assert res_coinc.final_etch_amount[i0, j0] >= res_single.final_etch_amount[i0, j0]


class TestDualNozzlePRE:
    def _cfg(self, defect_count: int = 200) -> SimConfig:
        return SimConfig(
            grid_resolution=41,
            output_fps=20.0,
            keyframe_fps=10.0,
            pre_alpha=0.0,
            pre_beta=1.0e-3,
            pre_undercut_coeff=0.0,
            pre_defect_count=defect_count,
            pre_seed=7,
            nozzle_impact_radius_mm=15.0,
        )

    def test_main_only_side_only_and_flow_weighted_both(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg(defect_count=50).to_si()
        film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=0.0, c=0.0)
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()

        main_pt = (-50.0, 0.0)
        side_pt = (50.0, 0.0)
        i_main, j_main = _nearest_idx(grid, *main_pt)
        i_side, j_side = _nearest_idx(grid, *side_pt)

        mod_main = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_main.on_step(
            0.1,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=0.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_main = mod_main.finalize(grid, cfg_si)

        mod_side = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_side.on_step(
            0.1,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=0.0, side_pos_mm=side_pt, side_flow_ml_min=1000.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_side = mod_side.finalize(grid, cfg_si)

        # Unequal flow rates: main 1000 mL/min, side 2000 mL/min -> side p_jet is 4x main p_jet
        mod_both = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_both.on_step(
            0.1,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=2000.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_both = mod_both.finalize(grid, cfg_si)

        assert res_main.final_cleaning_dose[i_main, j_main] == pytest.approx(
            res_side.final_cleaning_dose[i_side, j_side], rel=1.0e-6
        )
        assert res_both.final_cleaning_dose[i_side, j_side] > res_main.final_cleaning_dose[i_side, j_side]
        assert res_both.final_cleaning_dose[i_side, j_side] == pytest.approx(
            4.0 * res_both.final_cleaning_dose[i_main, j_main], rel=1.0e-3
        )

        # Keyframes preserve dual-nozzle wafer-frame positions
        assert len(res_both.keyframes) > 0
        kf = res_both.keyframes[-1]
        assert kf.nozzle_pos_wafer_mm == pytest.approx(main_pt)
        assert kf.side_nozzle_pos_wafer_mm == pytest.approx(side_pt)

    def test_empty_particles_dry_wafer_off_wafer_and_coincident(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()

        # Empty particle array (SimConfigSI with 0 particles)
        cfg_empty = replace(self._cfg(defect_count=1).to_si(), pre_defect_count=0)
        wet_film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=0.5, c=0.0)
        mod_empty = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_empty.on_step(
            0.1,
            wet_film,
            _make_kin_state(main_pos_mm=(-30.0, 0.0), main_flow_ml_min=1000.0, side_pos_mm=(30.0, 0.0), side_flow_ml_min=1000.0, fluid=FluidProperties.diw()),
            grid,
            cfg_empty,
        )
        res_empty = mod_empty.finalize(grid, cfg_empty)
        assert res_empty.initial_defect_count == 0
        assert res_empty.removed_defect_count == 0
        assert res_empty.overall_pre_pct == 0.0
        assert np.all(np.isfinite(res_empty.final_cleaning_dose))

        # Dry wafer + zero flow
        cfg_si = self._cfg(defect_count=50).to_si()
        dry_film = _make_uniform_film(41, h_m=0.0, tau_w_pa=0.0, c=0.0)
        mod_dry = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_dry.on_step(
            0.1,
            dry_film,
            _make_kin_state(main_pos_mm=(0.0, 0.0), main_flow_ml_min=0.0, side_pos_mm=(30.0, 0.0), side_flow_ml_min=0.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_dry = mod_dry.finalize(grid, cfg_si)
        assert res_dry.removed_defect_count == 0
        assert np.all(res_dry.final_cleaning_dose == 0.0)

        # Mixed on-wafer / off-wafer
        mod_off = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_off.on_step(
            0.1,
            wet_film,
            _make_kin_state(main_pos_mm=(0.0, 0.0), main_flow_ml_min=1000.0, side_pos_mm=(500.0, -500.0), side_flow_ml_min=1000.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_off = mod_off.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res_off.final_cleaning_dose))

        # Coincident dual nozzles: finite & monotonic
        pt = (0.0, 0.0)
        i0, j0 = _nearest_idx(grid, *pt)
        mod_single = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_single.on_step(
            0.1,
            wet_film,
            _make_kin_state(main_pos_mm=pt, main_flow_ml_min=1000.0, side_pos_mm=pt, side_flow_ml_min=0.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_single = mod_single.finalize(grid, cfg_si)

        mod_coinc = PREModule(wafer_si=wafer_si, machine_si=machine_si)
        mod_coinc.on_step(
            0.1,
            wet_film,
            _make_kin_state(main_pos_mm=pt, main_flow_ml_min=1000.0, side_pos_mm=pt, side_flow_ml_min=1000.0, fluid=FluidProperties.diw()),
            grid,
            cfg_si,
        )
        res_coinc = mod_coinc.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res_coinc.final_cleaning_dose))
        assert res_coinc.final_cleaning_dose[i0, j0] > res_single.final_cleaning_dose[i0, j0]

    def test_exhausted_particles_under_dual_nozzle_stepping(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg(defect_count=20).to_si()
        wet_film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=2.0, c=0.0)
        kin = _make_kin_state(
            main_pos_mm=(-30.0, 0.0),
            main_flow_ml_min=1500.0,
            side_pos_mm=(30.0, 0.0),
            side_flow_ml_min=1500.0,
            fluid=FluidProperties.diw(),
        )
        mod = PREModule(wafer_si=WaferGeometry().to_si(), machine_si=MachineConfig.treos().to_si())
        mod.on_step(0.1, wet_film, kin, grid, cfg_si)
        # Force all particles into already-removed state (2) and step again
        assert mod._state is not None
        mod._state.fill(2)
        mod.on_step(0.1, wet_film, kin, grid, cfg_si)
        res = mod.finalize(grid, cfg_si)
        assert res.initial_defect_count == 20
        assert res.removed_defect_count == 20
        assert res.remaining_defect_count == 0
        assert res.overall_pre_pct == pytest.approx(100.0)
        assert np.all(np.isfinite(res.final_cleaning_dose))


class TestDualNozzleCharging:
    def _cfg(self) -> SimConfig:
        return SimConfig(
            grid_resolution=41,
            output_fps=20.0,
            keyframe_fps=10.0,
            charging_efficiency=1.0e-5,
            surface_diffusion_coeff=0.0,
        )

    def test_main_only_side_only_and_both_spray_zones(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg().to_si()
        film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=1.0, c=0.0)
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()
        env_si = EnvironmentProperties().to_si()
        fluid = replace(FluidProperties.diw(), conductivity_s_m=1.0e-8)

        main_pt = (-50.0, 0.0)
        side_pt = (50.0, 0.0)
        i_main, j_main = _nearest_idx(grid, *main_pt)
        i_side, j_side = _nearest_idx(grid, *side_pt)

        mod_main = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod_main.on_step(
            0.05,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=0.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res_main = mod_main.finalize(grid, cfg_si)

        mod_side = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod_side.on_step(
            0.05,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=0.0, side_pos_mm=side_pt, side_flow_ml_min=1000.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res_side = mod_side.finalize(grid, cfg_si)

        mod_both = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod_both.on_step(
            0.05,
            film,
            _make_kin_state(main_pos_mm=main_pt, main_flow_ml_min=1000.0, side_pos_mm=side_pt, side_flow_ml_min=1000.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res_both = mod_both.finalize(grid, cfg_si)

        # Spray-zone charge separation magnitude is symmetric for main-only vs side-only
        assert abs(res_main.final_surface_charge_c_m2[i_main, j_main]) == pytest.approx(
            abs(res_side.final_surface_charge_c_m2[i_side, j_side]), rel=1.0e-6
        )
        # Both nozzles apply spray-zone enhancement at BOTH footprints
        assert abs(res_both.final_surface_charge_c_m2[i_side, j_side]) > abs(
            res_main.final_surface_charge_c_m2[i_side, j_side]
        )
        assert abs(res_both.final_surface_charge_c_m2[i_main, j_main]) > abs(
            res_side.final_surface_charge_c_m2[i_main, j_main]
        )

        # Keyframes preserve dual-nozzle wafer-frame positions
        assert len(res_both.keyframes) > 0
        kf = res_both.keyframes[-1]
        assert kf.nozzle_pos_wafer_mm == pytest.approx(main_pt)
        assert kf.side_nozzle_pos_wafer_mm == pytest.approx(side_pt)

    @pytest.mark.parametrize("cond", [0.0, 1.0e-12])
    def test_extreme_conductivity_high_flow_and_dry_wafer(self, cond: float) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg().to_si()
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()
        env_si = EnvironmentProperties().to_si()
        fluid = replace(FluidProperties.diw(), conductivity_s_m=cond)

        wet_film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=5.0, c=0.0)
        mod = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod.on_step(
            0.2,
            wet_film,
            _make_kin_state(main_pos_mm=(-20.0, 0.0), main_flow_ml_min=5000.0, side_pos_mm=(20.0, 0.0), side_flow_ml_min=5000.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res = mod.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res.final_surface_potential_v))
        assert np.all(np.isfinite(res.final_surface_charge_c_m2))
        assert np.all(np.isfinite(res.final_liquid_charge_c_m2))

        # Dry wafer + zero flow
        dry_film = _make_uniform_film(41, h_m=0.0, tau_w_pa=0.0, c=0.0)
        mod_dry = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod_dry.on_step(
            0.1,
            dry_film,
            _make_kin_state(main_pos_mm=(0.0, 0.0), main_flow_ml_min=0.0, side_pos_mm=(30.0, 0.0), side_flow_ml_min=0.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res_dry = mod_dry.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res_dry.final_surface_potential_v))
        assert np.all(res_dry.final_surface_potential_v == 0.0)

    def test_mixed_off_wafer_and_coincident_dual_nozzles(self) -> None:
        grid = build_wafer_grid(resolution=41, wafer_radius_m=0.15)
        cfg_si = self._cfg().to_si()
        machine_si = MachineConfig.treos().to_si()
        wafer_si = WaferGeometry().to_si()
        env_si = EnvironmentProperties().to_si()
        fluid = replace(FluidProperties.diw(), conductivity_s_m=1.0e-8)
        wet_film = _make_uniform_film(41, h_m=5.0e-5, tau_w_pa=1.0, c=0.0)

        # Mixed on-wafer / off-wafer and both off-wafer
        for main_pt, side_pt in [((0.0, 0.0), (500.0, -500.0)), ((400.0, 0.0), (-400.0, 0.0))]:
            mod_off = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
            mod_off.on_step(
                0.05,
                wet_film,
                _make_kin_state(
                    main_pos_mm=main_pt,
                    main_flow_ml_min=1000.0,
                    side_pos_mm=side_pt,
                    side_flow_ml_min=1000.0,
                    fluid=fluid,
                ),
                grid,
                cfg_si,
            )
            res_off = mod_off.finalize(grid, cfg_si)
            assert np.all(np.isfinite(res_off.final_surface_potential_v))
            assert np.all(np.isfinite(res_off.final_surface_charge_c_m2))

        # Coincident dual nozzles: finite and monotonic magnitude vs single nozzle
        pt = (0.0, 0.0)
        i0, j0 = _nearest_idx(grid, *pt)
        mod_single = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod_single.on_step(
            0.05,
            wet_film,
            _make_kin_state(main_pos_mm=pt, main_flow_ml_min=1000.0, side_pos_mm=pt, side_flow_ml_min=0.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res_single = mod_single.finalize(grid, cfg_si)

        mod_coinc = ChargingModule(wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si)
        mod_coinc.on_step(
            0.05,
            wet_film,
            _make_kin_state(main_pos_mm=pt, main_flow_ml_min=1000.0, side_pos_mm=pt, side_flow_ml_min=1000.0, fluid=fluid),
            grid,
            cfg_si,
        )
        res_coinc = mod_coinc.finalize(grid, cfg_si)
        assert np.all(np.isfinite(res_coinc.final_surface_potential_v))
        assert abs(res_coinc.final_surface_charge_c_m2[i0, j0]) > abs(
            res_single.final_surface_charge_c_m2[i0, j0]
        )


class TestExplorerPlotsDualNozzleMarkers:
    @pytest.mark.parametrize(
        ("main_pt", "side_pt", "expected_names"),
        [
            (None, None, set()),
            ((0.0, 0.0), None, {"Active Nozzle"}),
            (None, (40.0, -20.0), {"Side Nozzle"}),
            ((0.0, 0.0), (40.0, -20.0), {"Active Nozzle", "Side Nozzle"}),
        ],
    )
    def test_2d_plots_render_active_nozzle_markers(
        self,
        main_pt: tuple[float, float] | None,
        side_pt: tuple[float, float] | None,
        expected_names: set[str],
    ) -> None:
        grid = build_wafer_grid(resolution=21, wafer_radius_m=0.15)
        field = np.zeros((21, 21), dtype=np.float64)

        fig_etch = build_etching_heatmap_figure(
            field,
            grid,
            nozzle_pos_wafer_mm=main_pt,
            side_nozzle_pos_wafer_mm=side_pt,
        )
        fig_pre = build_pre_defect_map_figure(
            field,
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.int8),
            grid,
            nozzle_pos_wafer_mm=main_pt,
            side_nozzle_pos_wafer_mm=side_pt,
        )
        fig_chg = build_charging_heatmap_figure(
            field,
            grid,
            nozzle_pos_wafer_mm=main_pt,
            side_nozzle_pos_wafer_mm=side_pt,
        )
        sim_kf = FilmKeyframe(
            time_s=0.1,
            process_index=0,
            active_arm_id=2 if expected_names else 0,
            rpm=500.0,
            wafer_angle_rad=0.0,
            nozzle_pos_chamber_mm=main_pt,
            nozzle_pos_wafer_mm=main_pt,
            film_thickness_um=field.astype(np.float32),
            wet_mask=np.ones((21, 21), dtype=np.bool_),
            wet_coverage_pct=50.0,
            dry_out_front_radius_mm=150.0,
            side_nozzle_pos_chamber_mm=side_pt,
            side_nozzle_pos_wafer_mm=side_pt,
        )
        fig_film = build_film_heatmap_figure(sim_kf, grid)

        for fig in (fig_etch, fig_pre, fig_chg, fig_film):
            trace_names = {t.name for t in fig.data if t.name in {"Active Nozzle", "Side Nozzle"}}
            assert trace_names == expected_names
