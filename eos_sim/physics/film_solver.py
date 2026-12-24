"""2D mass-conserving continuum thin-film lubrication solver backed by eos_sim._native."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import os
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from eos_sim._native_loader import get_native_module
from eos_sim.core.config import PARAMETER_REGISTRY, SimConfigSI
from eos_sim.core.models import (
    ANDRADE_B_MU_K,
    EOTVOS_DSIGMA_DT_MN_M_K,
    REF_TEMP_K,
    EnvironmentPropertiesSI,
    FluidPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    SolventType,
    WaferGeometry,
    WaferGeometrySI,
    vapor_pressure_driving_factor,
)
from eos_sim.core.units import um_to_m
from eos_sim.physics.radial import WaferGrid

_GRAVITY_M_S2 = 9.80665
_CAPILLARY_LENGTH_M = 0.01
_DRY_EPS_M = 1.0e-12
_AIRFLOW_EVAP_COEFF = 0.25
_WETTING_H_REF_M = 3.6e-3
_MIN_H_CRIT_M = 1.0e-8
_NOZZLE_WALL_JET_COEFF = 0.15
_CP_J_KG_K: dict[SolventType, float] = {
    "aqueous": 4184.0,
    "organic": 2500.0,
}
_DEFAULT_CRIT_DEWETTING_M = um_to_m(
    float(PARAMETER_REGISTRY["critical_dewetting_thickness_um"].default)
)
_DEFAULT_EDGE_EXCLUSION_MM = float(WaferGeometry().edge_exclusion_mm)
_DEFAULT_EOS_SI = MachineConfig.eos().to_si()
_LOGGER = logging.getLogger(__name__)
ExecutionMode = Literal["auto", "serial", "parallel_soa"]
_VALID_EXECUTION_MODES: tuple[str, ...] = ("auto", "serial", "parallel_soa")


def resolve_eos_sim_threads(default_min: int = 4, default_max: int = 6) -> int:
    """Resolve effective worker/thread count from ``EOS_SIM_THREADS`` with safe P-core fallback."""
    cpu_n = os.cpu_count() or default_min
    fallback = max(default_min, min(default_max, cpu_n))
    raw = os.environ.get("EOS_SIM_THREADS")
    if raw is None:
        return fallback
    stripped = raw.strip()
    try:
        parsed = int(stripped)
        if parsed > 0:
            return parsed
    except ValueError:
        pass
    _LOGGER.warning(
        "Invalid EOS_SIM_THREADS=%r; falling back to default thread count %d",
        raw,
        fallback,
    )
    return fallback
_DEFAULT_IMPINGEMENT_BASE_M = _DEFAULT_EOS_SI.impingement_radius_m()
_DEFAULT_NOZZLE_RADIUS_M = _DEFAULT_EOS_SI.nozzle_radius_m
_DEFAULT_DIW_RHO_KG_M3 = 998.0
_DEFAULT_DIW_SIGMA_N_M = 72.3e-3


@dataclass(frozen=True)
class FilmSolverState:
    """Snapshot of continuum thin-film fields in strict SI units."""

    h_m: NDArray[np.float64]
    ux_m_s: NDArray[np.float64]
    uy_m_s: NDArray[np.float64]
    tau_w_pa: NDArray[np.float64]
    c: NDArray[np.float64]
    wet_mask: NDArray[np.bool_]
    wet_coverage_pct: float
    remaining_volume_m3: float
    t_film_k: NDArray[np.float64] | None = None


def effective_surface_tension_n_m(fluid_si: FluidPropertiesSI) -> float:
    """Return surface tension (N/m), applying linear Eotvos thermal scaling when enabled."""
    sigma = float(fluid_si.surface_tension_n_m)
    if not fluid_si.auto_temp_scaling:
        return max(0.0, sigma)
    slope_n_m_k = EOTVOS_DSIGMA_DT_MN_M_K[fluid_si.solvent_type] * 1.0e-3
    return max(0.0, sigma - slope_n_m_k * (float(fluid_si.temperature_k) - REF_TEMP_K))


def _effective_leveling_gravity(fluid_si: FluidPropertiesSI) -> float:
    """Combine hydrostatic gravity and effective capillary pressure spreading."""
    capillary_term = effective_surface_tension_n_m(fluid_si) / (
        fluid_si.density_kg_m3 * _CAPILLARY_LENGTH_M * _CAPILLARY_LENGTH_M
    )
    return _GRAVITY_M_S2 + capillary_term


def effective_viscosity_pa_s(fluid_si: FluidPropertiesSI) -> float:
    """Return dynamic viscosity (Pa*s), applying Andrade thermal scaling when enabled."""
    mu = float(fluid_si.viscosity_pa_s)
    if not fluid_si.auto_temp_scaling:
        return mu
    b_mu = ANDRADE_B_MU_K[fluid_si.solvent_type]
    return mu * math.exp(b_mu * (1.0 / fluid_si.temperature_k - 1.0 / REF_TEMP_K))


def _nozzle_jet_accel_scale(
    active_flow: float, nozzle_radius_m: float, sigma_m: float
) -> float:
    """Return radial wall-jet acceleration scale (1/s^2) inside the nozzle footprint."""
    if active_flow <= 0.0 or nozzle_radius_m <= 0.0 or sigma_m <= 0.0:
        return 0.0
    v_jet = active_flow / (math.pi * nozzle_radius_m * nozzle_radius_m)
    return _NOZZLE_WALL_JET_COEFF * (v_jet * v_jet) / (2.0 * sigma_m * sigma_m)


def effective_evaporation_rate_m_s(
    fluid_si: FluidPropertiesSI,
    omega_rad_s: float,
    rpm_evap_coeff: float,
    env_si: EnvironmentPropertiesSI | None = None,
) -> float:
    """Return convective evaporation rate (m/s) via vapor-pressure driving force, airflow, and sqrt(|omega|)."""
    evap = float(fluid_si.evaporation_rate_m_s)
    if evap <= 0.0:
        return 0.0
    v_air = max(0.0, float(env_si.exhaust_airflow_m_s)) if env_si is not None else 0.0
    driving = vapor_pressure_driving_factor(
        fluid_si.solvent_type,
        fluid_si.temperature_k,
        fluid_si.auto_temp_scaling,
        ambient_temp_k=env_si.ambient_temp_k if env_si is not None else None,
        relative_humidity_frac=env_si.relative_humidity_frac if env_si is not None else None,
    )
    conv_factor = (
        1.0
        + float(rpm_evap_coeff) * math.sqrt(abs(float(omega_rad_s)))
        + _AIRFLOW_EVAP_COEFF * v_air
    )
    return max(0.0, evap * driving * conv_factor)


def derive_effective_contact_angle_rad(
    wafer_si: WaferGeometrySI, fluid_si: FluidPropertiesSI | None = None
) -> float:
    """Derive effective contact angle (rad) from Water Contact Angle via Girifalco-Good."""
    if fluid_si is None:
        return wafer_si.contact_angle_rad
    sigma = effective_surface_tension_n_m(fluid_si)
    if sigma <= 0.0:
        return 0.0
    cos_w = math.cos(wafer_si.contact_angle_rad)
    cos_eff = (1.0 + cos_w) * math.sqrt(_DEFAULT_DIW_SIGMA_N_M / sigma) - 1.0
    return math.acos(max(-1.0, min(1.0, cos_eff)))


def derive_critical_dewetting_thickness_m(
    wafer_si: WaferGeometrySI, fluid_si: FluidPropertiesSI | None = None
) -> float:
    """Derive baseline h_crit (m) from effective contact angle and capillary length."""
    sigma = effective_surface_tension_n_m(fluid_si) if fluid_si is not None else _DEFAULT_DIW_SIGMA_N_M
    rho = fluid_si.density_kg_m3 if fluid_si is not None else _DEFAULT_DIW_RHO_KG_M3
    l_cap = math.sqrt(max(0.0, sigma) / (max(1.0, rho) * _GRAVITY_M_S2))
    theta_eff = derive_effective_contact_angle_rad(wafer_si, fluid_si)
    sin_half = math.sqrt(max(0.0, 1.0 - math.cos(theta_eff)))
    return max(_MIN_H_CRIT_M, _WETTING_H_REF_M * l_cap * sin_half)


def resolve_critical_dewetting_thickness_m(
    sim_config_si: SimConfigSI,
    wafer_si: WaferGeometrySI | None,
    fluid_si: FluidPropertiesSI | None = None,
) -> float:
    """Resolve h_crit (m), preferring explicit SimConfig overrides over wafer-derived baseline."""
    cfg_h_crit = float(sim_config_si.critical_dewetting_thickness_m)
    explicit = sim_config_si.critical_dewetting_override or (
        abs(cfg_h_crit - _DEFAULT_CRIT_DEWETTING_M) > 1.0e-12
    )
    if wafer_si is None or explicit:
        return cfg_h_crit
    return derive_critical_dewetting_thickness_m(wafer_si, fluid_si)


class CriticalThicknessCache:
    """Memoizes resolved h_crit per fluid so per-step modules avoid redundant to_si()/derivation."""

    def __init__(self) -> None:
        self._cfg_si: SimConfigSI | None = None
        self._wafer_si: WaferGeometrySI | None = None
        self._by_fluid: dict[Any, float] = {}

    def get(
        self,
        sim_config_si: SimConfigSI,
        wafer_si: WaferGeometrySI | None,
        fluid: Any | None,
    ) -> float:
        """Return h_crit (m) for a FluidProperties (or None) under the given config/wafer."""
        if sim_config_si is not self._cfg_si or wafer_si is not self._wafer_si:
            self._cfg_si = sim_config_si
            self._wafer_si = wafer_si
            self._by_fluid.clear()
        key = fluid.cache_key() if fluid is not None else None
        cached = self._by_fluid.get(key)
        if cached is None:
            fluid_si = fluid.to_si() if fluid is not None else None
            cached = resolve_critical_dewetting_thickness_m(sim_config_si, wafer_si, fluid_si)
            self._by_fluid[key] = cached
        return cached


def resolve_edge_exclusion_mm(
    wafer_si: WaferGeometrySI | None,
) -> float:
    """Resolve edge exclusion (mm) from WaferGeometry (single source of truth)."""
    if wafer_si is not None:
        return float(wafer_si.edge_exclusion_m) * 1000.0
    return _DEFAULT_EDGE_EXCLUSION_MM


def resolve_nozzle_footprint_m(
    configured_radius_m: float, machine_si: MachineConfigSI | None
) -> float:
    """Scale a module's configured nozzle radius by the Tool's impingement footprint ratio."""
    if machine_si is None:
        return float(configured_radius_m)
    scale = float(configured_radius_m) / _DEFAULT_IMPINGEMENT_BASE_M
    return max(1.0e-6, machine_si.impingement_radius_m() * scale)


class ContinuumFilmSolver:
    """2D Eulerian continuum thin-film lubrication solver on the wafer frame."""

    def __init__(
        self,
        grid: WaferGrid,
        sim_config_si: SimConfigSI,
        initial_thickness_m: float = 0.0,
        initial_freshness: float = 0.0,
        *,
        wafer_si: WaferGeometrySI | None = None,
        environment_si: EnvironmentPropertiesSI | None = None,
        machine_si: MachineConfigSI | None = None,
        execution_mode: ExecutionMode = "auto",
    ) -> None:
        if initial_thickness_m < 0.0:
            raise ValueError(f"initial_thickness_m must be >= 0, got {initial_thickness_m}")
        if not (0.0 <= initial_freshness <= 1.0):
            raise ValueError(f"initial_freshness must be in [0, 1], got {initial_freshness}")
        if execution_mode not in _VALID_EXECUTION_MODES:
            raise ValueError(
                f"execution_mode must be one of {_VALID_EXECUTION_MODES}, got {execution_mode!r}"
            )

        self.grid = grid
        self.cfg_si = sim_config_si
        self.wafer_si = wafer_si
        self.environment_si = environment_si
        self.machine_si = machine_si
        self._execution_mode: ExecutionMode = execution_mode
        self._last_fluid_si: FluidPropertiesSI | None = None
        n = grid.resolution

        self._native = get_native_module()
        self._kernel = self._native.FilmKernel(
            grid.x_m, grid.y_m, grid.wafer_mask, grid.dx_m
        )

        self.h: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self.c: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        if initial_thickness_m > 0.0:
            self.h[grid.wafer_mask] = float(initial_thickness_m)
            self.c[grid.wafer_mask] = float(initial_freshness)

        self.ux: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self.uy: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self.tau_w: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        t_amb = environment_si.ambient_temp_k if environment_si is not None else REF_TEMP_K
        self.t_film_k: NDArray[np.float64] = np.full((n, n), t_amb, dtype=np.float64)
        self._mobility: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self._t_film_initialized: bool = False
        self._isothermal_uniform: bool = False

        self.initial_volume_m3: float = float(np.sum(self.h) * grid.cell_area_m2)
        self.injected_volume_m3: float = 0.0
        self.spun_off_volume_m3: float = 0.0
        self.evaporated_volume_m3: float = 0.0
        self.substeps_taken: int = 0

    @property
    def remaining_volume_m3(self) -> float:
        """Current integrated liquid volume on the wafer (m^3)."""
        return float(np.sum(self.h[self.grid.wafer_mask]) * self.grid.cell_area_m2)

    def _update_thermal_and_viscosity(
        self,
        dt_s: float,
        omega_rad_s: float,
        fluid_si: FluidPropertiesSI,
        active_flow: float,
        nx: float,
        ny: float,
        active_side_flow: float = 0.0,
        snx: float = 0.0,
        sny: float = 0.0,
    ) -> None:
        t_amb = self.environment_si.ambient_temp_k if self.environment_si is not None else REF_TEMP_K
        is_isothermal = abs(fluid_si.temperature_k - t_amb) <= 1.0e-9
        if (
            self._t_film_initialized
            and is_isothermal
            and self._isothermal_uniform
            and self._last_fluid_si is fluid_si
        ):
            return
        v_air = (
            max(0.0, float(self.environment_si.exhaust_airflow_m_s))
            if self.environment_si is not None
            else 0.0
        )
        b_mu = ANDRADE_B_MU_K[fluid_si.solvent_type]
        cp = _CP_J_KG_K[fluid_si.solvent_type]
        self._native.update_thermal_and_viscosity(
            self.h,
            self.t_film_k,
            self._mobility,
            self.grid.x_m,
            self.grid.y_m,
            self.grid.wafer_mask,
            self.grid.wafer_radius_m,
            dt_s,
            fluid_si.density_kg_m3,
            fluid_si.viscosity_pa_s,
            b_mu,
            fluid_si.auto_temp_scaling,
            fluid_si.temperature_k,
            t_amb,
            cp,
            v_air,
            float(omega_rad_s),
            active_flow,
            nx,
            ny,
            self._t_film_initialized,
            active_side_flow,
            snx,
            sny,
        )
        was_initialized = self._t_film_initialized
        self._t_film_initialized = True
        self._isothermal_uniform = is_isothermal and (self._isothermal_uniform or not was_initialized)

    def update_derived_fields(self, omega_rad_s: float, fluid_si: FluidPropertiesSI) -> None:
        """Recompute depth-averaged velocity (ux, uy) and wall shear stress tau_w."""
        if (not self._t_film_initialized) or (self._last_fluid_si is not fluid_si):
            self._update_thermal_and_viscosity(0.0, omega_rad_s, fluid_si, 0.0, 0.0, 0.0)
        self._last_fluid_si = fluid_si
        self._native.compute_derived_fields(
            self.h,
            self.ux,
            self.uy,
            self.tau_w,
            self._mobility,
            self.grid.x_m,
            self.grid.y_m,
            self.grid.wafer_mask,
            self.grid.dx_m,
            fluid_si.density_kg_m3,
            float(omega_rad_s),
            _effective_leveling_gravity(fluid_si),
            self.cfg_si.leveling_coeff,
        )

    def step(
        self,
        dt_s: float,
        omega_rad_s: float,
        fluid_si: FluidPropertiesSI,
        flow_rate_m3_s: float = 0.0,
        nozzle_pos_wafer_m: NDArray[np.float64] | None = None,
        *,
        side_flow_rate_m3_s: float = 0.0,
        side_nozzle_pos_wafer_m: NDArray[np.float64] | None = None,
        track_chemistry: bool = True,
        update_derived: bool = True,
    ) -> None:
        """Advance the thin-film state by dt_s using adaptive CFL sub-stepping."""
        if dt_s <= 0.0:
            return

        eff_evap = effective_evaporation_rate_m_s(
            fluid_si,
            omega_rad_s=omega_rad_s,
            rpm_evap_coeff=self.cfg_si.rpm_evap_coeff,
            env_si=self.environment_si,
        )
        sigma_m = resolve_nozzle_footprint_m(self.cfg_si.nozzle_impact_radius_m, self.machine_si)
        nx = float(nozzle_pos_wafer_m[0]) if nozzle_pos_wafer_m is not None else 0.0
        ny = float(nozzle_pos_wafer_m[1]) if nozzle_pos_wafer_m is not None else 0.0
        active_flow = (
            float(flow_rate_m3_s)
            if (flow_rate_m3_s > 0.0 and nozzle_pos_wafer_m is not None)
            else 0.0
        )
        snx = float(side_nozzle_pos_wafer_m[0]) if side_nozzle_pos_wafer_m is not None else 0.0
        sny = float(side_nozzle_pos_wafer_m[1]) if side_nozzle_pos_wafer_m is not None else 0.0
        active_side_flow = (
            float(side_flow_rate_m3_s)
            if (side_flow_rate_m3_s > 0.0 and side_nozzle_pos_wafer_m is not None)
            else 0.0
        )
        nozzle_radius_m = (
            self.machine_si.nozzle_radius_m
            if self.machine_si is not None
            else _DEFAULT_NOZZLE_RADIUS_M
        )
        jet_accel_scale = _nozzle_jet_accel_scale(active_flow, nozzle_radius_m, sigma_m)
        side_jet_accel_scale = _nozzle_jet_accel_scale(active_side_flow, nozzle_radius_m, sigma_m)
        any_flow = (active_flow > 0.0) or (active_side_flow > 0.0)

        self._update_thermal_and_viscosity(
            0.0 if any_flow else float(dt_s),
            omega_rad_s,
            fluid_si,
            active_flow,
            nx,
            ny,
            active_side_flow,
            snx,
            sny,
        )

        g_eff = _effective_leveling_gravity(fluid_si)
        inj_vol, spun_vol, evap_vol, steps = self._kernel.advance_cfl(
            self.h,
            self.c,
            self._mobility,
            float(dt_s),
            self.cfg_si.cfl_max,
            float(omega_rad_s),
            g_eff,
            self.cfg_si.leveling_coeff,
            eff_evap,
            self.cfg_si.etching_tau_s,
            active_flow,
            nx,
            ny,
            sigma_m,
            jet_accel_scale,
            max(0.0, float(fluid_si.etch_activity)),
            active_side_flow,
            snx,
            sny,
            side_jet_accel_scale,
            track_chemistry,
            self._execution_mode,
        )
        self.injected_volume_m3 += inj_vol
        self.spun_off_volume_m3 += spun_vol
        self.evaporated_volume_m3 += evap_vol
        self.substeps_taken += steps

        t_amb = self.environment_si.ambient_temp_k if self.environment_si is not None else REF_TEMP_K
        if any_flow and abs(fluid_si.temperature_k - t_amb) > 1.0e-9:
            self._update_thermal_and_viscosity(
                0.0,
                omega_rad_s,
                fluid_si,
                active_flow,
                nx,
                ny,
                active_side_flow,
                snx,
                sny,
            )
        self._last_fluid_si = fluid_si

        if update_derived:
            self.update_derived_fields(omega_rad_s=omega_rad_s, fluid_si=fluid_si)

    def state(self) -> FilmSolverState:
        """Return current thin-film fields, wet/dry mask, and coverage summary."""
        h_crit = resolve_critical_dewetting_thickness_m(
            self.cfg_si, self.wafer_si, self._last_fluid_si
        )
        wet_mask = self.grid.wafer_mask & (self.h >= h_crit)
        n_wet = int(np.count_nonzero(wet_mask))
        wet_pct = (
            (100.0 * n_wet / self.grid.n_wafer_cells) if self.grid.n_wafer_cells > 0 else 0.0
        )
        return FilmSolverState(
            h_m=self.h,
            ux_m_s=self.ux,
            uy_m_s=self.uy,
            tau_w_pa=self.tau_w,
            c=self.c,
            wet_mask=wet_mask,
            wet_coverage_pct=wet_pct,
            remaining_volume_m3=self.remaining_volume_m3,
            t_film_k=self.t_film_k,
        )
