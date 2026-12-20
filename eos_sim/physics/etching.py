"""Coupled 2D Etching Amount module driven directly by continuum thin-film fields."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from numba import njit, prange  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfigSI
from eos_sim.core.kinematics import KinematicsState
from eos_sim.core.models import (
    ARRHENIUS_B_ETCH_K,
    REF_TEMP_K,
    EnvironmentPropertiesSI,
    MachineConfigSI,
    WaferGeometrySI,
)
from eos_sim.core.runtime import numba_cache_enabled
from eos_sim.core.units import m_to_mm
from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.film_solver import (
    FilmSolverState,
    resolve_edge_exclusion_mm,
    resolve_nozzle_footprint_m,
)
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile

_DRY_EPS_M = 1.0e-12
_NUMBA_CACHE = numba_cache_enabled(__file__)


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


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _accumulate_etching_kernel(
    etch: NDArray[np.float64],
    h_m: NDArray[np.float64],
    tau_w_pa: NDArray[np.float64],
    c: NDArray[np.float64],
    t_film_k: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dt_s: float,
    global_scale: float,
    sat_h_m: float,
    shear_coeff: float,
    imp_bonus: float,
    sigma_m: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
    has_side_nozzle: bool,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
    has_t_film: bool,
    arrhenius_b_k: float,
    ref_temp_k: float,
) -> float:
    """Accumulate continuum-coupled etching amount across all wafer cells in parallel."""
    n = etch.shape[0]
    inv_sat_h = (1.0 / sat_h_m) if sat_h_m > 0.0 else 0.0
    imp_excess = imp_bonus - 1.0
    if imp_excess < 0.0:
        imp_excess = 0.0
    use_imp = (has_nozzle or has_side_nozzle) and (imp_excess > 0.0) and (sigma_m > 0.0)
    inv_two_sig2 = (1.0 / (2.0 * sigma_m * sigma_m)) if use_imp else 0.0
    cutoff_r2 = (4.5 * sigma_m) ** 2 if use_imp else 0.0

    row_sums = np.zeros(n, dtype=np.float64)
    row_counts = np.zeros(n, dtype=np.int64)

    for i in prange(n):
        rsum = 0.0
        rcnt = 0
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            rcnt += 1
            hij = h_m[i, j]
            if hij > _DRY_EPS_M:
                cij = c[i, j]
                if cij > 0.0:
                    sat_factor = math.tanh(hij * inv_sat_h) if inv_sat_h > 0.0 else 1.0
                    tau_ij = tau_w_pa[i, j]
                    shear_factor = 1.0 + shear_coeff * (tau_ij ** (1.0 / 3.0)) if tau_ij > 0.0 else 1.0
                    temp_factor = 1.0
                    if has_t_film:
                        t_ij = t_film_k[i, j]
                        if t_ij > 0.0:
                            temp_factor = math.exp(arrhenius_b_k * (1.0 / ref_temp_k - 1.0 / t_ij))
                    imp_factor = 1.0
                    if use_imp:
                        # Binary active-nozzle footprint (flow > 0) preserves legacy single-nozzle
                        # etching scale; only PREModule weights impingement by jet dynamic pressure.
                        imp_sum = 0.0
                        if has_nozzle:
                            dx_n = x_m[i, j] - nozzle_x_m
                            dy_n = y_m[i, j] - nozzle_y_m
                            r2 = dx_n * dx_n + dy_n * dy_n
                            if r2 <= cutoff_r2:
                                imp_sum += math.exp(-r2 * inv_two_sig2)
                        if has_side_nozzle:
                            dx_s = x_m[i, j] - side_nozzle_x_m
                            dy_s = y_m[i, j] - side_nozzle_y_m
                            r2_s = dx_s * dx_s + dy_s * dy_s
                            if r2_s <= cutoff_r2:
                                imp_sum += math.exp(-r2_s * inv_two_sig2)
                        imp_factor = 1.0 + imp_excess * imp_sum
                    rate = global_scale * cij * temp_factor * sat_factor * shear_factor * imp_factor
                    if rate > 0.0:
                        etch[i, j] += rate * dt_s
            rsum += etch[i, j]
        row_sums[i] = rsum
        row_counts[i] = rcnt

    total_sum = 0.0
    total_cnt = 0
    for i in range(n):
        total_sum += row_sums[i]
        total_cnt += row_counts[i]
    return (total_sum / float(total_cnt)) if total_cnt > 0 else 0.0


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
                _accumulate_etching_kernel(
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
