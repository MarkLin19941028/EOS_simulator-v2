"""Coupled SI Charging (KPFM Surface Potential) module driven by continuum thin-film fields."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

from numba import njit, prange  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfigSI
from eos_sim.core.kinematics import KinematicsState
from eos_sim.core.models import (
    EnvironmentPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    WaferGeometry,
    WaferGeometrySI,
)
from eos_sim.core.runtime import numba_cache_enabled
from eos_sim.core.units import m_to_mm
from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.film_solver import (
    CriticalThicknessCache,
    FilmSolverState,
    resolve_edge_exclusion_mm,
)
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile

_VACUUM_PERMITTIVITY_F_M = 8.8541878128e-12
_DRY_EPS_M = 1.0e-12
_DEFAULT_CONDUCTIVITY_S_M = 5.5e-6
_DEFAULT_REL_PERMITTIVITY = 80.0
_DEFAULT_IMPINGEMENT_BASE_M = MachineConfig.eos().to_si().impingement_radius_m()
_DEFAULT_WAFER_KPFM_CAP_F_M2 = WaferGeometry().to_si().kpfm_capacitance_f_m2
_MAX_TRANSPORT_SUBSTEPS = 256
_REF_RH_FRAC = 0.45
_RH_DIFFUSION_BETA = 6.0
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


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _evolve_charging_kernel(
    sigma_s: NDArray[np.float64],
    sigma_l: NDArray[np.float64],
    h_m: NDArray[np.float64],
    tau_w_pa: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    h_crit_m: float,
    dt_s: float,
    eff_base: float,
    interfacial_relax_coeff: float,
    spray_radius_m: float,
    conductivity_s_m: float,
    rel_permittivity: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
    has_side_nozzle: bool,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
) -> None:
    """Evolve charge separation and separated bulk vs. interfacial relaxation in SI units."""
    n = sigma_s.shape[0]

    eps = max(1.0, rel_permittivity) * _VACUUM_PERMITTIVITY_F_M
    cond = max(conductivity_s_m, 1.0e-16)
    k_bulk = cond / eps
    x_bulk = k_bulk * dt_s
    relax_bulk = math.exp(-x_bulk)
    phi1_bulk = _phi1_neg(x_bulk)

    k_int = max(0.0, interfacial_relax_coeff) * k_bulk
    x_int = k_int * dt_s
    relax_int = math.exp(-x_int)
    phi1_int = _phi1_neg(x_int)

    use_spray = (has_nozzle or has_side_nozzle) and (spray_radius_m > 0.0)
    inv_two_sig2 = (1.0 / (2.0 * spray_radius_m * spray_radius_m)) if use_spray else 0.0
    cutoff_r2 = (4.5 * spray_radius_m) ** 2 if use_spray else 0.0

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
                imp = 1.0
                if use_spray:
                    # Binary active-nozzle footprint (flow > 0) preserves legacy single-nozzle
                    # charging amplitude; only PREModule weights impingement by jet dynamic pressure.
                    if has_nozzle:
                        dx_n = x_m[i, j] - nozzle_x_m
                        dy_n = y_m[i, j] - nozzle_y_m
                        r2 = dx_n * dx_n + dy_n * dy_n
                        if r2 <= cutoff_r2:
                            imp += math.exp(-r2 * inv_two_sig2)
                    if has_side_nozzle:
                        dx_s = x_m[i, j] - side_nozzle_x_m
                        dy_s = y_m[i, j] - side_nozzle_y_m
                        r2_s = dx_s * dx_s + dy_s * dy_s
                        if r2_s <= cutoff_r2:
                            imp += math.exp(-r2_s * inv_two_sig2)

                j_sep = eff_base * tau_w_pa[i, j] * imp
                if hij >= h_crit_m:
                    qs = qs * relax_int + j_sep * dt_s * phi1_int
                else:
                    qs = qs + j_sep * dt_s

                ql = ql * relax_bulk - j_sep * dt_s * phi1_bulk
            else:
                ql = 0.0

            sigma_s[i, j] = qs
            sigma_l[i, j] = ql


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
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
    """Advect liquid charge sigma_l with 2D conservative first-order upwind and wafer-rim outflow."""
    if dt_s <= 0.0 or dx_m <= 0.0:
        return

    n = sigma_l.shape[0]
    row_max_u = np.zeros(n, dtype=np.float64)
    row_max_q = np.zeros(n, dtype=np.float64)
    for i in prange(n):
        mu = 0.0
        mq = 0.0
        for j in range(n):
            if wafer_mask[i, j] and h_m[i, j] > _DRY_EPS_M:
                u_sum = abs(ux_m_s[i, j]) + abs(uy_m_s[i, j])
                if u_sum > mu:
                    mu = u_sum
                aq = abs(sigma_l[i, j])
                if aq > mq:
                    mq = aq
        row_max_u[i] = mu
        row_max_q[i] = mq

    max_u = 0.0
    max_q = 0.0
    for i in range(n):
        if row_max_u[i] > max_u:
            max_u = row_max_u[i]
        if row_max_q[i] > max_q:
            max_q = row_max_q[i]

    if max_u <= 1.0e-15 or max_q <= 1.0e-30:
        return

    cfl_cap = min(0.45, max(0.05, cfl_max))
    n_sub = min(_MAX_TRANSPORT_SUBSTEPS, max(1, math.ceil(max_u * dt_s / (cfl_cap * dx_m))))
    sub_dt = dt_s / float(n_sub)
    inv_dx = 1.0 / dx_m

    src = sigma_l
    dst = sigma_l_buf
    for _ in range(n_sub):
        for i in prange(n):
            for j in range(n):
                if not wafer_mask[i, j] or h_m[i, j] <= _DRY_EPS_M:
                    dst[i, j] = 0.0
                    continue

                q_c = src[i, j]
                u_x = ux_m_s[i, j]
                u_y = uy_m_s[i, j]

                # East face (i, j + 1/2)
                if j + 1 < n and wafer_mask[i, j + 1]:
                    if h_m[i, j + 1] > _DRY_EPS_M:
                        ue = 0.5 * (u_x + ux_m_s[i, j + 1])
                        fe = ue * q_c if ue >= 0.0 else ue * src[i, j + 1]
                    else:
                        fe = 0.0
                else:
                    fe = u_x * q_c if u_x > 0.0 else 0.0

                # West face (i, j - 1/2)
                if j - 1 >= 0 and wafer_mask[i, j - 1]:
                    if h_m[i, j - 1] > _DRY_EPS_M:
                        uw = 0.5 * (ux_m_s[i, j - 1] + u_x)
                        fw = uw * src[i, j - 1] if uw >= 0.0 else uw * q_c
                    else:
                        fw = 0.0
                else:
                    fw = u_x * q_c if u_x < 0.0 else 0.0

                # North face (i + 1/2, j)
                if i + 1 < n and wafer_mask[i + 1, j]:
                    if h_m[i + 1, j] > _DRY_EPS_M:
                        un = 0.5 * (u_y + uy_m_s[i + 1, j])
                        fn = un * q_c if un >= 0.0 else un * src[i + 1, j]
                    else:
                        fn = 0.0
                else:
                    fn = u_y * q_c if u_y > 0.0 else 0.0

                # South face (i - 1/2, j)
                if i - 1 >= 0 and wafer_mask[i - 1, j]:
                    if h_m[i - 1, j] > _DRY_EPS_M:
                        us = 0.5 * (uy_m_s[i - 1, j] + u_y)
                        fs = us * src[i - 1, j] if us >= 0.0 else us * q_c
                    else:
                        fs = 0.0
                else:
                    fs = u_y * q_c if u_y < 0.0 else 0.0

                dst[i, j] = q_c - sub_dt * inv_dx * ((fe - fw) + (fn - fs))

        src, dst = dst, src

    if n_sub % 2 == 1:
        for i in prange(n):
            for j in range(n):
                sigma_l[i, j] = src[i, j]


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _diffuse_surface_charge_kernel(
    sigma_s: NDArray[np.float64],
    sigma_s_buf: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx_m: float,
    dt_s: float,
    diffusivity_m2_s: float,
    alpha_limit: float,
) -> None:
    """Diffuse surface charge inside wafer_mask with adaptive CFL-safe sub-stepping."""
    if diffusivity_m2_s <= 0.0 or dt_s <= 0.0:
        return

    n = sigma_s.shape[0]
    alpha_cap = min(0.24, max(1.0e-3, alpha_limit))
    dx2 = dx_m * dx_m
    fo_total = diffusivity_m2_s * dt_s / dx2
    if fo_total <= 0.0:
        return

    n_sub = min(_MAX_TRANSPORT_SUBSTEPS, max(1, math.ceil(fo_total / alpha_cap)))
    alpha = min(alpha_cap, fo_total / float(n_sub))

    src = sigma_s
    dst = sigma_s_buf
    for _ in range(n_sub):
        for i in prange(n):
            for j in range(n):
                if not wafer_mask[i, j]:
                    dst[i, j] = 0.0
                    continue
                center = src[i, j]
                lap = 0.0
                if j + 1 < n and wafer_mask[i, j + 1]:
                    lap += src[i, j + 1] - center
                if j - 1 >= 0 and wafer_mask[i, j - 1]:
                    lap += src[i, j - 1] - center
                if i + 1 < n and wafer_mask[i + 1, j]:
                    lap += src[i + 1, j] - center
                if i - 1 >= 0 and wafer_mask[i - 1, j]:
                    lap += src[i - 1, j] - center
                dst[i, j] = center + alpha * lap

        src, dst = dst, src

    if n_sub % 2 == 1:
        for i in prange(n):
            for j in range(n):
                sigma_s[i, j] = src[i, j]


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

        _evolve_charging_kernel(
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

        _advect_liquid_charge_kernel(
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
        _diffuse_surface_charge_kernel(
            self._sigma_s,
            self._sigma_s_buf,
            grid.wafer_mask,
            grid.dx_m,
            float(dt_s),
            eff_diffusivity_m2_s,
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
