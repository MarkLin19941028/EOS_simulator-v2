"""Coupled 2D Etching Amount module driven directly by continuum thin-film fields."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from eos_sim._native_loader import get_native_module
from eos_sim.core.config import SimConfigSI
from eos_sim.core.kinematics import KinematicsState
from eos_sim.core.models import (
    ARRHENIUS_B_ETCH_K,
    REF_TEMP_K,
    EnvironmentPropertiesSI,
    MachineConfigSI,
    WaferGeometrySI,
)
from eos_sim.core.units import m_to_mm
from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.film_solver import (
    FilmSolverState,
    resolve_edge_exclusion_mm,
    resolve_nozzle_footprint_m,
)
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile


@dataclass(frozen=True)
class EtchingKeyframe:
    """Lightweight cumulative etching snapshot for Time Scrubber and streaming MP4."""

    time_s: float
    rpm: float
    nozzle_pos_wafer_mm: tuple[float, float] | None
    etch_amount: NDArray[np.float32]
    mean_etch_amount: float
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None


@dataclass(frozen=True)
class EtchingResult:
    """Final coupled Etching Amount output returned via SimulationResult.module_outputs."""

    final_etch_amount: NDArray[np.float64]
    radial_etch_amount: RadialProfile
    mean_etch_amount: float
    max_etch_amount: float
    time_s: NDArray[np.float64]
    mean_etch_history: NDArray[np.float64]
    keyframes: tuple[EtchingKeyframe, ...]


class EtchingModule:
    """CoupledPhysicsModule predicting cumulative Etching Amount from (h, tau_w, c)."""

    name: str = "etching"

    def __init__(
        self,
        *,
        record_keyframes: bool = True,
        frame_callback: Callable[[EtchingKeyframe], None] | None = None,
        frame_callback_fps: float | None = None,
        wafer_si: WaferGeometrySI | None = None,
        machine_si: MachineConfigSI | None = None,
    ) -> None:
        self._cadence = StepCadenceRecorder[EtchingKeyframe](
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
        )
        self._wafer_si = wafer_si
        self._machine_si = machine_si
        self._native = get_native_module()
        self._etch: NDArray[np.float64] | None = None
        self._mean_etch: float = 0.0
        self._mean_history: list[float] = []
        self._has_active_chemistry: bool = False

    def configure_context(
        self,
        *,
        wafer_si: WaferGeometrySI | None = None,
        machine_si: MachineConfigSI | None = None,
        environment_si: EnvironmentPropertiesSI | None = None,
    ) -> None:
        """Bind Wafer and Tool SI properties before simulation stepping."""
        del environment_si
        if wafer_si is not None:
            self._wafer_si = wafer_si
        if machine_si is not None:
            self._machine_si = machine_si

    def _make_keyframe(
        self,
        time_s: float,
        rpm: float,
        nozzle_mm: tuple[float, float] | None,
        side_nozzle_mm: tuple[float, float] | None,
    ) -> EtchingKeyframe:
        assert self._etch is not None
        return EtchingKeyframe(
            time_s=time_s,
            rpm=rpm,
            nozzle_pos_wafer_mm=nozzle_mm,
            etch_amount=self._etch.astype(np.float32),
            mean_etch_amount=self._mean_etch,
            side_nozzle_pos_wafer_mm=side_nozzle_mm,
        )

    def _ensure_initialized(
        self,
        grid: WaferGrid,
        kin_state: KinematicsState,
        sim_config_si: SimConfigSI,
    ) -> None:
        if self._etch is not None:
            return
        n = grid.resolution
        self._etch = np.zeros((n, n), dtype=np.float64)
        self._mean_history = [0.0]
        self._cadence.start(kin_state, sim_config_si, self._make_keyframe)

    def on_step(
        self,
        dt_s: float,
        film_state: FilmSolverState,
        kin_state: KinematicsState,
        grid: WaferGrid,
        sim_config_si: SimConfigSI,
    ) -> None:
        """Advance cumulative etching amount over sub-step dt_s using continuum film fields."""
        if dt_s <= 0.0:
            return
        self._ensure_initialized(grid, kin_state, sim_config_si)
        assert self._etch is not None

        eff_scale = sim_config_si.etching_global_scale

        if not self._has_active_chemistry:
            if (kin_state.fluid is not None and kin_state.fluid.etch_activity > 0.0) or (
                film_state.c.size > 0 and float(np.max(film_state.c)) > 0.0
            ):
                self._has_active_chemistry = True

        if eff_scale > 0.0 and self._has_active_chemistry:
            nozzle_m = kin_state.nozzle_pos_wafer_m
            has_nozzle = (kin_state.flow_rate_m3_s > 0.0) and (nozzle_m is not None)
            nx = float(nozzle_m[0]) if nozzle_m is not None else 0.0
            ny = float(nozzle_m[1]) if nozzle_m is not None else 0.0
            side_nozzle_m = kin_state.side_nozzle_pos_wafer_m
            has_side_nozzle = (kin_state.side_flow_rate_m3_s > 0.0) and (side_nozzle_m is not None)
            snx = float(side_nozzle_m[0]) if side_nozzle_m is not None else 0.0
            sny = float(side_nozzle_m[1]) if side_nozzle_m is not None else 0.0
            sigma_m = resolve_nozzle_footprint_m(
                sim_config_si.nozzle_impact_radius_m, self._machine_si
            )

            auto_temp = (
                kin_state.fluid.auto_temp_scaling if kin_state.fluid is not None else True
            )
            has_t_film = auto_temp and (film_state.t_film_k is not None)
            if auto_temp and film_state.t_film_k is None and kin_state.fluid is not None:
                raw_t_k = getattr(kin_state.fluid, "temperature_k", None)
                if raw_t_k is None:
                    raw_t_k = float(kin_state.fluid.temperature_c) + 273.15
                t_fluid_k = max(250.0, float(raw_t_k))
                eff_scale *= math.exp(
                    ARRHENIUS_B_ETCH_K * ((1.0 / REF_TEMP_K) - (1.0 / t_fluid_k))
                )
            t_film_arr = (
                film_state.t_film_k if film_state.t_film_k is not None else film_state.h_m
            )

            self._mean_etch = float(
                self._native.accumulate_etching(
                    self._etch,
                    film_state.h_m,
                    film_state.tau_w_pa,
                    film_state.c,
                    t_film_arr,
                    grid.x_m,
                    grid.y_m,
                    grid.wafer_mask,
                    float(dt_s),
                    eff_scale,
                    sim_config_si.etching_saturation_thickness_m,
                    sim_config_si.etching_shear_coeff,
                    sim_config_si.etching_impingement_bonus,
                    sigma_m,
                    has_nozzle,
                    nx,
                    ny,
                    has_side_nozzle,
                    snx,
                    sny,
                    has_t_film,
                    ARRHENIUS_B_ETCH_K,
                    REF_TEMP_K,
                )
            )
        if self._cadence.record_step(dt_s, kin_state, sim_config_si, self._make_keyframe):
            self._mean_history.append(self._mean_etch)

    def finalize(self, grid: WaferGrid, sim_config_si: SimConfigSI) -> EtchingResult:
        """Compute final radial profile and scalar Etching Amount summary."""
        if self._etch is None:
            self._etch = np.zeros((grid.resolution, grid.resolution), dtype=np.float64)

        wafer_vals = self._etch[grid.wafer_mask]
        mean_val = float(np.mean(wafer_vals)) if wafer_vals.size > 0 else 0.0
        max_val = float(np.max(wafer_vals)) if wafer_vals.size > 0 else 0.0
        self._mean_etch = mean_val

        if self._cadence.finalize(self._make_keyframe):
            self._mean_history.append(mean_val)

        radial_etch = compute_radial_profile(
            self._etch,
            grid,
            interval_mm=m_to_mm(sim_config_si.report_interval_m),
            edge_exclusion_mm=resolve_edge_exclusion_mm(self._wafer_si),
        )
        return EtchingResult(
            final_etch_amount=self._etch.copy(),
            radial_etch_amount=radial_etch,
            mean_etch_amount=mean_val,
            max_etch_amount=max_val,
            time_s=np.asarray(self._cadence.time_history, dtype=np.float64),
            mean_etch_history=np.asarray(self._mean_history, dtype=np.float64),
            keyframes=tuple(self._cadence.keyframes),
        )
