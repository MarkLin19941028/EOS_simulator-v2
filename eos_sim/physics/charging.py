"""Coupled SI Charging (KPFM Surface Potential) module driven by continuum thin-film fields."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from eos_sim._native_loader import get_native_module
from eos_sim.core.config import SimConfigSI
from eos_sim.core.kinematics import KinematicsState
from eos_sim.core.models import (
    EnvironmentPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    WaferGeometry,
    WaferGeometrySI,
)
from eos_sim.core.units import m_to_mm
from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.film_solver import (
    CriticalThicknessCache,
    FilmSolverState,
    resolve_edge_exclusion_mm,
)
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile

_DEFAULT_CONDUCTIVITY_S_M = 5.5e-6
_DEFAULT_REL_PERMITTIVITY = 80.0
_DEFAULT_IMPINGEMENT_BASE_M = MachineConfig.eos().to_si().impingement_radius_m()
_DEFAULT_WAFER_KPFM_CAP_F_M2 = WaferGeometry().to_si().kpfm_capacitance_f_m2
_REF_RH_FRAC = 0.45
_RH_DIFFUSION_BETA = 6.0


@dataclass(frozen=True)
class ChargingKeyframe:
    """Lightweight KPFM Surface Potential snapshot for Time Scrubber and streaming MP4."""

    time_s: float
    rpm: float
    nozzle_pos_wafer_mm: tuple[float, float] | None
    surface_potential_v: NDArray[np.float32]
    mean_potential_v: float
    max_abs_potential_v: float
    surface_charge_share_pct: float = 0.0
    liquid_charge_share_pct: float = 0.0
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None


@dataclass(frozen=True)
class ChargingResult:
    """Final coupled Charging (KPFM) output returned via SimulationResult.module_outputs."""

    final_surface_potential_v: NDArray[np.float64]
    final_surface_charge_c_m2: NDArray[np.float64]
    final_liquid_charge_c_m2: NDArray[np.float64]
    radial_surface_potential_v: RadialProfile
    mean_potential_v: float
    min_potential_v: float
    max_potential_v: float
    max_abs_potential_v: float
    time_s: NDArray[np.float64]
    mean_potential_history_v: NDArray[np.float64]
    max_abs_potential_history_v: NDArray[np.float64]
    keyframes: tuple[ChargingKeyframe, ...]
    surface_charge_share_history_pct: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    liquid_charge_share_history_pct: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )


def _advect_liquid_charge_kernel(
    sigma_l: NDArray[np.float64],
    sigma_l_buf: NDArray[np.float64],
    h_m: NDArray[np.float64],
    ux_m_s: NDArray[np.float64],
    uy_m_s: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx_m: float,
    dt_s: float,
    cfl_max: float,
) -> None:
    """Delegate liquid charge advection to the Rust-native kernel."""
    get_native_module().advect_liquid_charge(
        sigma_l,
        sigma_l_buf,
        h_m,
        ux_m_s,
        uy_m_s,
        wafer_mask,
        dx_m,
        dt_s,
        cfl_max,
    )


class ChargingModule:
    """CoupledPhysicsModule predicting SI electrostatic charge and KPFM Surface Potential."""

    name: str = "charging"

    def __init__(
        self,
        *,
        record_keyframes: bool = True,
        frame_callback: Callable[[ChargingKeyframe], None] | None = None,
        frame_callback_fps: float | None = None,
        wafer_si: WaferGeometrySI | None = None,
        machine_si: MachineConfigSI | None = None,
        environment_si: EnvironmentPropertiesSI | None = None,
    ) -> None:
        self._cadence = StepCadenceRecorder[ChargingKeyframe](
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
        )
        self._wafer_si = wafer_si
        self._machine_si = machine_si
        self._environment_si = environment_si
        self._native = get_native_module()
        self._h_crit_cache = CriticalThicknessCache()

        self._sigma_s: NDArray[np.float64] | None = None
        self._sigma_s_buf: NDArray[np.float64] | None = None
        self._sigma_l: NDArray[np.float64] | None = None
        self._sigma_l_buf: NDArray[np.float64] | None = None
        self._potential_v: NDArray[np.float64] | None = None

        self._mean_v: float = 0.0
        self._max_abs_v: float = 0.0
        self._surface_share_pct: float = 0.0
        self._liquid_share_pct: float = 0.0
        self._mean_history_v: list[float] = []
        self._max_abs_history_v: list[float] = []
        self._surface_share_history_pct: list[float] = []
        self._liquid_share_history_pct: list[float] = []

    def configure_context(
        self,
        *,
        wafer_si: WaferGeometrySI | None = None,
        machine_si: MachineConfigSI | None = None,
        environment_si: EnvironmentPropertiesSI | None = None,
    ) -> None:
        """Bind Wafer, Tool, and Environment SI properties before simulation stepping."""
        if wafer_si is not None:
            self._wafer_si = wafer_si
        if machine_si is not None:
            self._machine_si = machine_si
        if environment_si is not None:
            self._environment_si = environment_si

    def _make_keyframe(
        self,
        time_s: float,
        rpm: float,
        nozzle_mm: tuple[float, float] | None,
        side_nozzle_mm: tuple[float, float] | None,
    ) -> ChargingKeyframe:
        assert self._potential_v is not None
        return ChargingKeyframe(
            time_s=time_s,
            rpm=rpm,
            nozzle_pos_wafer_mm=nozzle_mm,
            surface_potential_v=self._potential_v.astype(np.float32),
            mean_potential_v=self._mean_v,
            max_abs_potential_v=self._max_abs_v,
            surface_charge_share_pct=self._surface_share_pct,
            liquid_charge_share_pct=self._liquid_share_pct,
            side_nozzle_pos_wafer_mm=side_nozzle_mm,
        )

    def _alloc_arrays(self, resolution: int) -> None:
        self._sigma_s = np.zeros((resolution, resolution), dtype=np.float64)
        self._sigma_s_buf = np.zeros((resolution, resolution), dtype=np.float64)
        self._sigma_l = np.zeros((resolution, resolution), dtype=np.float64)
        self._sigma_l_buf = np.zeros((resolution, resolution), dtype=np.float64)
        self._potential_v = np.zeros((resolution, resolution), dtype=np.float64)

    def _ensure_initialized(
        self,
        grid: WaferGrid,
        kin_state: KinematicsState,
        sim_config_si: SimConfigSI,
    ) -> None:
        if self._sigma_s is not None:
            return
        self._alloc_arrays(grid.resolution)
        self._mean_history_v = [0.0]
        self._max_abs_history_v = [0.0]
        self._surface_share_history_pct = [0.0]
        self._liquid_share_history_pct = [0.0]
        self._cadence.start(kin_state, sim_config_si, self._make_keyframe)

    def on_step(
        self,
        dt_s: float,
        film_state: FilmSolverState,
        kin_state: KinematicsState,
        grid: WaferGrid,
        sim_config_si: SimConfigSI,
    ) -> None:
        """Advance SI charge separation, dielectric relaxation, diffusion, and spin-off."""
        if dt_s <= 0.0:
            return
        self._ensure_initialized(grid, kin_state, sim_config_si)
        assert self._sigma_s is not None
        assert self._sigma_s_buf is not None
        assert self._sigma_l is not None
        assert self._sigma_l_buf is not None
        assert self._potential_v is not None

        nozzle_m = kin_state.nozzle_pos_wafer_m
        has_nozzle = (kin_state.flow_rate_m3_s > 0.0) and (nozzle_m is not None)
        nx = float(nozzle_m[0]) if nozzle_m is not None else 0.0
        ny = float(nozzle_m[1]) if nozzle_m is not None else 0.0
        side_nozzle_m = kin_state.side_nozzle_pos_wafer_m
        has_side_nozzle = (kin_state.side_flow_rate_m3_s > 0.0) and (side_nozzle_m is not None)
        snx = float(side_nozzle_m[0]) if side_nozzle_m is not None else 0.0
        sny = float(side_nozzle_m[1]) if side_nozzle_m is not None else 0.0

        cond = (
            kin_state.fluid.conductivity_s_m
            if kin_state.fluid is not None
            else _DEFAULT_CONDUCTIVITY_S_M
        )
        rel_perm = (
            kin_state.fluid.relative_permittivity
            if kin_state.fluid is not None
            else _DEFAULT_REL_PERMITTIVITY
        )

        h_crit_m = self._h_crit_cache.get(sim_config_si, self._wafer_si, kin_state.fluid)
        spray_radius_m = (
            self._machine_si.impingement_radius_m()
            if self._machine_si is not None
            else _DEFAULT_IMPINGEMENT_BASE_M
        )
        # Polarity is governed solely by Wafer surface_charge_polarity with non-negative efficiency.
        polarity = (
            self._wafer_si.surface_charge_polarity if self._wafer_si is not None else -1.0
        )
        eff_base = sim_config_si.charging_efficiency * polarity
        # KPFM capacitance is derived exclusively from the Wafer oxide stack.
        eff_cap = (
            self._wafer_si.kpfm_capacitance_f_m2
            if self._wafer_si is not None
            else _DEFAULT_WAFER_KPFM_CAP_F_M2
        )

        self._native.evolve_charging(
            self._sigma_s,
            self._sigma_l,
            film_state.h_m,
            film_state.tau_w_pa,
            grid.x_m,
            grid.y_m,
            grid.wafer_mask,
            h_crit_m,
            float(dt_s),
            eff_base,
            sim_config_si.charging_interfacial_relax_coeff,
            spray_radius_m,
            cond,
            rel_perm,
            has_nozzle,
            nx,
            ny,
            has_side_nozzle,
            snx,
            sny,
        )

        self._native.advect_liquid_charge(
            self._sigma_l,
            self._sigma_l_buf,
            film_state.h_m,
            film_state.ux_m_s,
            film_state.uy_m_s,
            grid.wafer_mask,
            grid.dx_m,
            float(dt_s),
            sim_config_si.cfl_max,
        )

        rh_frac = (
            self._environment_si.relative_humidity_frac
            if self._environment_si is not None
            else _REF_RH_FRAC
        )
        eff_diffusivity_m2_s = sim_config_si.surface_diffusion_coeff_m2_s * math.exp(
            _RH_DIFFUSION_BETA * (rh_frac - _REF_RH_FRAC)
        )
        self._native.diffuse_surface_charge(
            self._sigma_s,
            self._sigma_s_buf,
            grid.wafer_mask,
            grid.dx_m,
            float(dt_s),
            eff_diffusivity_m2_s,
            sim_config_si.charging_diffusion_stability_limit,
        )

        inv_cap = 1.0 / max(1.0e-18, eff_cap)
        mean_v, max_abs_v, surf_pct, liq_pct = self._native.compute_potential(
            self._sigma_s,
            self._sigma_l,
            self._potential_v,
            grid.wafer_mask,
            inv_cap,
        )
        self._mean_v = float(mean_v)
        self._max_abs_v = float(max_abs_v)
        self._surface_share_pct = float(surf_pct)
        self._liquid_share_pct = float(liq_pct)

        if self._cadence.record_step(dt_s, kin_state, sim_config_si, self._make_keyframe):
            self._mean_history_v.append(self._mean_v)
            self._max_abs_history_v.append(self._max_abs_v)
            self._surface_share_history_pct.append(self._surface_share_pct)
            self._liquid_share_history_pct.append(self._liquid_share_pct)

    def finalize(self, grid: WaferGrid, sim_config_si: SimConfigSI) -> ChargingResult:
        """Compute final radial KPFM potential profile and scalar diagnostics."""
        if self._sigma_s is None:
            self._alloc_arrays(grid.resolution)

        assert self._sigma_s is not None
        assert self._sigma_l is not None
        assert self._potential_v is not None

        wafer_vals = self._potential_v[grid.wafer_mask]
        mean_v = float(np.mean(wafer_vals)) if wafer_vals.size > 0 else 0.0
        min_v = float(np.min(wafer_vals)) if wafer_vals.size > 0 else 0.0
        max_v = float(np.max(wafer_vals)) if wafer_vals.size > 0 else 0.0
        max_abs_v = float(np.max(np.abs(wafer_vals))) if wafer_vals.size > 0 else 0.0
        self._mean_v = mean_v
        self._max_abs_v = max_abs_v

        abs_s_sum = float(np.sum(np.abs(self._sigma_s[grid.wafer_mask])))
        abs_l_sum = float(np.sum(np.abs(self._sigma_l[grid.wafer_mask])))
        tot_abs = abs_s_sum + abs_l_sum
        self._surface_share_pct = (100.0 * abs_s_sum / tot_abs) if tot_abs > 1.0e-30 else 0.0
        self._liquid_share_pct = (100.0 * abs_l_sum / tot_abs) if tot_abs > 1.0e-30 else 0.0

        if self._cadence.finalize(self._make_keyframe):
            self._mean_history_v.append(mean_v)
            self._max_abs_history_v.append(max_abs_v)
            self._surface_share_history_pct.append(self._surface_share_pct)
            self._liquid_share_history_pct.append(self._liquid_share_pct)

        radial_v = compute_radial_profile(
            self._potential_v,
            grid,
            interval_mm=m_to_mm(sim_config_si.report_interval_m),
            edge_exclusion_mm=resolve_edge_exclusion_mm(self._wafer_si),
        )
        return ChargingResult(
            final_surface_potential_v=self._potential_v.copy(),
            final_surface_charge_c_m2=self._sigma_s.copy(),
            final_liquid_charge_c_m2=self._sigma_l.copy(),
            radial_surface_potential_v=radial_v,
            mean_potential_v=mean_v,
            min_potential_v=min_v,
            max_potential_v=max_v,
            max_abs_potential_v=max_abs_v,
            time_s=np.asarray(self._cadence.time_history, dtype=np.float64),
            mean_potential_history_v=np.asarray(self._mean_history_v, dtype=np.float64),
            max_abs_potential_history_v=np.asarray(self._max_abs_history_v, dtype=np.float64),
            keyframes=tuple(self._cadence.keyframes),
            surface_charge_share_history_pct=np.asarray(
                self._surface_share_history_pct, dtype=np.float64
            ),
            liquid_charge_share_history_pct=np.asarray(
                self._liquid_share_history_pct, dtype=np.float64
            ),
        )
