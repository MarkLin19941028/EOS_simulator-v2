"""Coupled SI Charging (KPFM Surface Potential) module driven by continuum thin-film fields."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

from numba import njit, prange  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfigSI
from eos_sim.core.kinematics import KinematicsState
from eos_sim.core.models import MachineConfigSI, WaferGeometrySI
from eos_sim.core.runtime import numba_cache_enabled
from eos_sim.core.units import m_to_mm, rpm_to_rad_per_s
from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.film_solver import (
    CriticalThicknessCache,
    FilmSolverState,
    resolve_edge_exclusion_mm,
    resolve_nozzle_footprint_m,
)
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile

_VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
_DRY_EPS_M = 1.0e-12
_OMEGA_REF_RAD_S = rpm_to_rad_per_s(1000.0)
_DEFAULT_CONDUCTIVITY_S_M = 5.0e-12
_DEFAULT_REL_PERMITTIVITY = 80.0
_DEFAULT_KPFM_CAP_F_M2 = float(PARAMETER_REGISTRY["kpfm_capacitance"].default)
_SURFACE_DIFFUSIVITY_SCALE_M2_S = 1.0e-6  # maps dimensionless SimConfig.surface_diffusion_coeff to m^2/s
_NUMBA_CACHE = numba_cache_enabled(__file__)


@njit(inline="always")  # type: ignore[untyped-decorator]
def _phi1_neg(x: float) -> float:
    """Compute (1 - exp(-x)) / x accurately for all x >= 0."""
    if x < 1.0e-6:
        return 1.0 - 0.5 * x + (x * x) / 6.0
    return (1.0 - math.exp(-x)) / x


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


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _evolve_charging_kernel(
    sigma_s: NDArray[np.float64],
    sigma_l: NDArray[np.float64],
    h_m: NDArray[np.float64],
    ux_m_s: NDArray[np.float64],
    uy_m_s: NDArray[np.float64],
    tau_w_pa: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    r_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    wafer_radius_m: float,
    h_crit_m: float,
    dt_s: float,
    omega_rad_s: float,
    eff_base: float,
    rpm_factor: float,
    base_spin_decay_per_s: float,
    spray_radius_m: float,
    conductivity_s_m: float,
    rel_permittivity: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
) -> None:
    """Evolve charge separation, dielectric relaxation, and liquid spin-off in SI units."""
    n = sigma_s.shape[0]
    omega_abs = abs(omega_rad_s)
    omega_ratio = omega_abs / _OMEGA_REF_RAD_S
    dynamic_eff = eff_base * (1.0 + rpm_factor * omega_ratio * omega_ratio)

    eps = max(1.0, rel_permittivity) * _VACUUM_PERMITTIVITY_F_M
    cond = max(conductivity_s_m, 1.0e-16)
    k_relax = cond / eps
    relax_factor = math.exp(-k_relax * dt_s)
    phi1_relax = _phi1_neg(k_relax * dt_s)

    use_spray = has_nozzle and (spray_radius_m > 0.0)
    inv_two_sig2 = (1.0 / (2.0 * spray_radius_m * spray_radius_m)) if use_spray else 0.0
    cutoff_r2 = (4.5 * spray_radius_m) ** 2 if use_spray else 0.0
    inv_r_wafer = 1.0 / max(1.0e-6, wafer_radius_m)

    for i in prange(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                sigma_s[i, j] = 0.0
                sigma_l[i, j] = 0.0
                continue

            hij = h_m[i, j]
            qs = sigma_s[i, j]
            ql = sigma_l[i, j]

            if hij > _DRY_EPS_M:
                u_mag = math.hypot(ux_m_s[i, j], uy_m_s[i, j])
                imp = 1.0
                if use_spray:
                    dx_n = x_m[i, j] - nozzle_x_m
                    dy_n = y_m[i, j] - nozzle_y_m
                    r2 = dx_n * dx_n + dy_n * dy_n
                    if r2 <= cutoff_r2:
                        imp = 1.0 + math.exp(-r2 * inv_two_sig2)

                j_sep = dynamic_eff * tau_w_pa[i, j] * u_mag * imp
                if hij >= h_crit_m:
                    qs = qs * relax_factor + j_sep * dt_s * phi1_relax
                else:
                    qs = qs + j_sep * dt_s

                k_spin = (
                    base_spin_decay_per_s * (1.0 + r_m[i, j] * inv_r_wafer) * (1.0 + omega_ratio)
                    + u_mag * inv_r_wafer
                )
                k_l = k_relax + k_spin
                x_l = k_l * dt_s
                ql = ql * math.exp(-x_l) - j_sep * dt_s * _phi1_neg(x_l)
            else:
                ql = 0.0

            sigma_s[i, j] = qs
            sigma_l[i, j] = ql


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _diffuse_surface_charge_kernel(
    sigma_s: NDArray[np.float64],
    sigma_s_buf: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx_m: float,
    dt_s: float,
    diff_coeff: float,
    alpha_limit: float,
) -> None:
    """Diffuse surface charge inside wafer_mask with adaptive CFL-safe sub-stepping."""
    if diff_coeff <= 0.0 or dt_s <= 0.0:
        return

    n = sigma_s.shape[0]
    diffusivity_m2_s = diff_coeff * _SURFACE_DIFFUSIVITY_SCALE_M2_S
    alpha_cap = min(0.24, max(1.0e-3, alpha_limit))
    dx2 = dx_m * dx_m
    fo_total = diffusivity_m2_s * dt_s / dx2
    if fo_total <= 0.0:
        return

    n_sub = max(1, int(math.ceil(fo_total / alpha_cap)))
    alpha = fo_total / float(n_sub)

    for _ in range(n_sub):
        for i in prange(n):
            for j in range(n):
                if not wafer_mask[i, j]:
                    sigma_s_buf[i, j] = 0.0
                    continue
                center = sigma_s[i, j]
                lap = 0.0
                if j + 1 < n and wafer_mask[i, j + 1]:
                    lap += sigma_s[i, j + 1] - center
                if j - 1 >= 0 and wafer_mask[i, j - 1]:
                    lap += sigma_s[i, j - 1] - center
                if i + 1 < n and wafer_mask[i + 1, j]:
                    lap += sigma_s[i + 1, j] - center
                if i - 1 >= 0 and wafer_mask[i - 1, j]:
                    lap += sigma_s[i - 1, j] - center
                sigma_s_buf[i, j] = center + alpha * lap

        for i in prange(n):
            for j in range(n):
                sigma_s[i, j] = sigma_s_buf[i, j]


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _compute_potential_kernel(
    sigma_s: NDArray[np.float64],
    sigma_l: NDArray[np.float64],
    potential_v: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    inv_cap: float,
) -> tuple[float, float, float, float]:
    """Compute KPFM potential V = (sigma_s + sigma_l) / C_kpfm and charge-share percentages."""
    n = potential_v.shape[0]
    row_sums = np.zeros(n, dtype=np.float64)
    row_counts = np.zeros(n, dtype=np.int64)
    row_max_abs = np.zeros(n, dtype=np.float64)
    row_abs_s = np.zeros(n, dtype=np.float64)
    row_abs_l = np.zeros(n, dtype=np.float64)

    for i in prange(n):
        rsum = 0.0
        rcnt = 0
        rmax = 0.0
        rabs_s = 0.0
        rabs_l = 0.0
        for j in range(n):
            if not wafer_mask[i, j]:
                potential_v[i, j] = 0.0
                continue
            qs = sigma_s[i, j]
            ql = sigma_l[i, j]
            v = (qs + ql) * inv_cap
            potential_v[i, j] = v
            rsum += v
            rcnt += 1
            av = abs(v)
            if av > rmax:
                rmax = av
            rabs_s += abs(qs)
            rabs_l += abs(ql)
        row_sums[i] = rsum
        row_counts[i] = rcnt
        row_max_abs[i] = rmax
        row_abs_s[i] = rabs_s
        row_abs_l[i] = rabs_l

    total_sum = 0.0
    total_cnt = 0
    max_abs = 0.0
    total_abs_s = 0.0
    total_abs_l = 0.0
    for i in range(n):
        total_sum += row_sums[i]
        total_cnt += row_counts[i]
        if row_max_abs[i] > max_abs:
            max_abs = row_max_abs[i]
        total_abs_s += row_abs_s[i]
        total_abs_l += row_abs_l[i]
    mean_v = (total_sum / float(total_cnt)) if total_cnt > 0 else 0.0
    total_abs = total_abs_s + total_abs_l
    if total_abs > 1.0e-30:
        surf_pct = 100.0 * total_abs_s / total_abs
        liq_pct = 100.0 * total_abs_l / total_abs
    else:
        surf_pct = 0.0
        liq_pct = 0.0
    return mean_v, max_abs, surf_pct, liq_pct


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
    ) -> None:
        self._cadence = StepCadenceRecorder[ChargingKeyframe](
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
        )
        self._wafer_si = wafer_si
        self._machine_si = machine_si
        self._h_crit_cache = CriticalThicknessCache()

        self._sigma_s: NDArray[np.float64] | None = None
        self._sigma_s_buf: NDArray[np.float64] | None = None
        self._sigma_l: NDArray[np.float64] | None = None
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
    ) -> None:
        """Bind Wafer and Tool SI properties before simulation stepping."""
        if wafer_si is not None:
            self._wafer_si = wafer_si
        if machine_si is not None:
            self._machine_si = machine_si

    def _make_keyframe(
        self,
        time_s: float,
        rpm: float,
        nozzle_mm: tuple[float, float] | None,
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
        )

    def _alloc_arrays(self, resolution: int) -> None:
        self._sigma_s = np.zeros((resolution, resolution), dtype=np.float64)
        self._sigma_s_buf = np.zeros((resolution, resolution), dtype=np.float64)
        self._sigma_l = np.zeros((resolution, resolution), dtype=np.float64)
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
        assert self._potential_v is not None

        nozzle_m = kin_state.nozzle_pos_wafer_m
        has_nozzle = (kin_state.flow_rate_m3_s > 0.0) and (nozzle_m is not None)
        nx = float(nozzle_m[0]) if nozzle_m is not None else 0.0
        ny = float(nozzle_m[1]) if nozzle_m is not None else 0.0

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
        spray_radius_m = resolve_nozzle_footprint_m(
            sim_config_si.charging_spray_radius_m, self._machine_si
        )
        # Sign convention: legacy charging_efficiency > 0 corresponds to the default wafer polarity
        # of -1, so the effective efficiency is -efficiency * polarity (unchanged for the default).
        eff_base = (
            -sim_config_si.charging_efficiency * self._wafer_si.surface_charge_polarity
            if self._wafer_si is not None
            else sim_config_si.charging_efficiency
        )
        # Wafer oxide stack sets the physical C_kpfm; the SimConfig value acts only as a relative
        # AutoTuner scale (cfg / registry default), so the default config reproduces C_kpfm exactly.
        eff_cap = (
            self._wafer_si.kpfm_capacitance_f_m2
            * (sim_config_si.kpfm_capacitance / _DEFAULT_KPFM_CAP_F_M2)
            if self._wafer_si is not None
            else sim_config_si.kpfm_capacitance
        )

        _evolve_charging_kernel(
            self._sigma_s,
            self._sigma_l,
            film_state.h_m,
            film_state.ux_m_s,
            film_state.uy_m_s,
            film_state.tau_w_pa,
            grid.x_m,
            grid.y_m,
            grid.r_m,
            grid.wafer_mask,
            grid.wafer_radius_m,
            h_crit_m,
            float(dt_s),
            kin_state.omega_rad_s,
            eff_base,
            sim_config_si.charging_rpm_factor,
            sim_config_si.charging_base_spin_decay_per_s,
            spray_radius_m,
            cond,
            rel_perm,
            has_nozzle,
            nx,
            ny,
        )

        _diffuse_surface_charge_kernel(
            self._sigma_s,
            self._sigma_s_buf,
            grid.wafer_mask,
            grid.dx_m,
            float(dt_s),
            sim_config_si.surface_diffusion_coeff,
            sim_config_si.charging_diffusion_stability_limit,
        )

        inv_cap = 1.0 / max(1.0e-18, eff_cap)
        mean_v, max_abs_v, surf_pct, liq_pct = _compute_potential_kernel(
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
            edge_exclusion_mm=resolve_edge_exclusion_mm(sim_config_si, self._wafer_si),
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
