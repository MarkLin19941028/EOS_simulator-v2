"""Coupled 2D Particle Removal Efficiency (PRE) and reproducible Defect Map module."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

from numba import njit, prange  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfigSI
from eos_sim.core.kinematics import KinematicsState
from eos_sim.core.models import EnvironmentPropertiesSI, MachineConfigSI, WaferGeometrySI
from eos_sim.core.runtime import numba_cache_enabled
from eos_sim.core.units import m_to_mm
from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.film_solver import (
    CriticalThicknessCache,
    FilmSolverState,
    resolve_edge_exclusion_mm,
    resolve_nozzle_footprint_m,
)
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile

_DRY_EPS_M = 1.0e-12
_REF_SURFACE_TENSION_MN_M = 72.3
_PARTICLE_SLIP_FACTOR = 0.6
_REF_PARTICLE_SIZE_NM = 30.0
_DEFAULT_NOZZLE_RADIUS_M = 0.002
_DLVO_SUPPRESSION_WEIGHT = 0.85
_NUMBA_CACHE = numba_cache_enabled(__file__)


@dataclass(frozen=True)
class PREKeyframe:
    """Lightweight cleaning-dose and defect-state snapshot for Time Scrubber and MP4."""

    time_s: float
    rpm: float
    nozzle_pos_wafer_mm: tuple[float, float] | None
    cleaning_dose: NDArray[np.float32]
    defect_x_mm: NDArray[np.float32]
    defect_y_mm: NDArray[np.float32]
    defect_state: NDArray[np.int8]
    pre_pct: float
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None


@dataclass(frozen=True)
class PREResult:
    """Final coupled PRE and Defect Map output returned via SimulationResult.module_outputs."""

    final_cleaning_dose: NDArray[np.float64]
    radial_cleaning_dose: RadialProfile
    initial_defect_count: int
    remaining_defect_count: int
    removed_defect_count: int
    overall_pre_pct: float
    final_defect_x_mm: NDArray[np.float64]
    final_defect_y_mm: NDArray[np.float64]
    final_defect_dp_nm: NDArray[np.float64]
    final_defect_state: NDArray[np.int8]
    time_s: NDArray[np.float64]
    pre_pct_history: NDArray[np.float64]
    keyframes: tuple[PREKeyframe, ...]
    seed: int
    initial_defect_r_mm: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )


@njit(inline="always")  # type: ignore[untyped-decorator]
def _coord_to_grid_idx(
    coord_m: float, wafer_radius_m: float, inv_dx: float, n_grid: int
) -> int:
    idx = math.floor((coord_m + wafer_radius_m) * inv_dx)
    if idx < 0:
        return 0
    if idx >= n_grid:
        return n_grid - 1
    return idx


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _accumulate_cleaning_dose_kernel(
    dose: NDArray[np.float64],
    instant_rate: NDArray[np.float64],
    h_m: NDArray[np.float64],
    tau_w_pa: NDArray[np.float64],
    c: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dt_s: float,
    pre_alpha: float,
    pre_beta: float,
    pre_undercut_coeff: float,
    p_jet_pa: float,
    sigma_m: float,
    has_nozzle: bool,
    nozzle_x_m: float,
    nozzle_y_m: float,
    p_jet_side_pa: float,
    has_side_nozzle: bool,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
) -> None:
    """Compute instantaneous hydrodynamic, jet-impingement, and undercut rate and accumulate dose."""
    n = dose.shape[0]
    use_main_imp = has_nozzle and (pre_beta > 0.0) and (p_jet_pa > 0.0) and (sigma_m > 0.0)
    use_side_imp = (
        has_side_nozzle and (pre_beta > 0.0) and (p_jet_side_pa > 0.0) and (sigma_m > 0.0)
    )
    use_imp = use_main_imp or use_side_imp
    inv_two_sig2 = (1.0 / (2.0 * sigma_m * sigma_m)) if use_imp else 0.0
    cutoff_r2 = (4.5 * sigma_m) ** 2 if use_imp else 0.0
    use_undercut = pre_undercut_coeff > 0.0

    for i in prange(n):
        for j in range(n):
            if (not wafer_mask[i, j]) or (h_m[i, j] <= _DRY_EPS_M):
                instant_rate[i, j] = 0.0
                continue

            r_shear = pre_alpha * tau_w_pa[i, j]
            r_imp = 0.0
            if use_imp:
                if use_main_imp:
                    dx_n = x_m[i, j] - nozzle_x_m
                    dy_n = y_m[i, j] - nozzle_y_m
                    r2 = dx_n * dx_n + dy_n * dy_n
                    if r2 <= cutoff_r2:
                        r_imp += pre_beta * p_jet_pa * math.exp(-r2 * inv_two_sig2)
                if use_side_imp:
                    dx_s = x_m[i, j] - side_nozzle_x_m
                    dy_s = y_m[i, j] - side_nozzle_y_m
                    r2_s = dx_s * dx_s + dy_s * dy_s
                    if r2_s <= cutoff_r2:
                        r_imp += pre_beta * p_jet_side_pa * math.exp(-r2_s * inv_two_sig2)

            r_undercut = 0.0
            if use_undercut:
                cij = c[i, j]
                if cij > 0.0:
                    r_undercut = pre_undercut_coeff * cij

            r_total = r_shear + r_imp + r_undercut
            if r_total < 0.0:
                r_total = 0.0
            instant_rate[i, j] = r_total
            dose[i, j] += r_total * dt_s


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _update_defects_kernel(
    px_m: NDArray[np.float64],
    py_m: NDArray[np.float64],
    adhesion_resistance: NDArray[np.float64],
    state: NDArray[np.int8],
    u_rand: NDArray[np.float64],
    instant_rate: NDArray[np.float64],
    h_m: NDArray[np.float64],
    ux_m_s: NDArray[np.float64],
    uy_m_s: NDArray[np.float64],
    wafer_radius_m: float,
    dx_m: float,
    h_crit_m: float,
    dt_s: float,
    redep_coeff: float,
    redep_factor: float,
) -> int:
    """Advance particle detachment, near-wall slip transport, and re-deposition."""
    n_particles = state.shape[0]
    n_grid = instant_rate.shape[0]
    inv_dx = 1.0 / dx_m
    r2_wafer = wafer_radius_m * wafer_radius_m
    removed_count = 0

    for p in prange(n_particles):
        st = state[p]
        if st >= 2:
            removed_count += 1
            continue

        x = px_m[p]
        y = py_m[p]
        col_j = _coord_to_grid_idx(x, wafer_radius_m, inv_dx, n_grid)
        row_i = _coord_to_grid_idx(y, wafer_radius_m, inv_dx, n_grid)
        local_rate = instant_rate[row_i, col_j]

        if st == 0:
            if local_rate > 0.0:
                k_desorp = local_rate / adhesion_resistance[p]
                p_desorp = 1.0 - math.exp(-k_desorp * dt_s)
                if u_rand[p] < p_desorp:
                    state[p] = 1
        elif st == 1:
            x_new = x + _PARTICLE_SLIP_FACTOR * ux_m_s[row_i, col_j] * dt_s
            y_new = y + _PARTICLE_SLIP_FACTOR * uy_m_s[row_i, col_j] * dt_s
            if (x_new * x_new + y_new * y_new) > r2_wafer:
                px_m[p] = x_new
                py_m[p] = y_new
                state[p] = 2
                removed_count += 1
                continue

            px_m[p] = x_new
            py_m[p] = y_new
            col_new = _coord_to_grid_idx(x_new, wafer_radius_m, inv_dx, n_grid)
            row_new = _coord_to_grid_idx(y_new, wafer_radius_m, inv_dx, n_grid)

            if h_m[row_new, col_new] < h_crit_m:
                state[p] = 0
            elif redep_coeff > 0.0:
                rate_new = instant_rate[row_new, col_new]
                k_redep = redep_coeff * redep_factor * math.exp(-rate_new)
                p_redep = 1.0 - math.exp(-k_redep * dt_s)
                if u_rand[p] < p_redep:
                    state[p] = 0

    return removed_count


class PREModule:
    """CoupledPhysicsModule predicting dt-invariant PRE% and reproducible Defect Maps."""

    name: str = "pre"

    def __init__(
        self,
        *,
        record_keyframes: bool = True,
        frame_callback: Callable[[PREKeyframe], None] | None = None,
        frame_callback_fps: float | None = None,
        wafer_si: WaferGeometrySI | None = None,
        machine_si: MachineConfigSI | None = None,
    ) -> None:
        self._cadence = StepCadenceRecorder[PREKeyframe](
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
        )
        self._wafer_si = wafer_si
        self._machine_si = machine_si
        self._h_crit_cache = CriticalThicknessCache()

        self._dose: NDArray[np.float64] | None = None
        self._instant_rate: NDArray[np.float64] | None = None
        self._px_m: NDArray[np.float64] | None = None
        self._py_m: NDArray[np.float64] | None = None
        self._init_r_mm: NDArray[np.float64] | None = None
        self._dp_nm: NDArray[np.float64] | None = None
        self._adhesion_resistance: NDArray[np.float64] | None = None
        self._state: NDArray[np.int8] | None = None
        self._rng: np.random.Generator | None = None
        self._seed: int = 0

        self._pre_pct: float = 0.0
        self._removed_count: int = 0
        self._pre_history: list[float] = []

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
    ) -> PREKeyframe:
        assert self._dose is not None
        assert self._px_m is not None
        assert self._py_m is not None
        assert self._state is not None
        scale_mm = m_to_mm(1.0)
        return PREKeyframe(
            time_s=time_s,
            rpm=rpm,
            nozzle_pos_wafer_mm=nozzle_mm,
            cleaning_dose=self._dose.astype(np.float32),
            defect_x_mm=(self._px_m * scale_mm).astype(np.float32),
            defect_y_mm=(self._py_m * scale_mm).astype(np.float32),
            defect_state=self._state.copy(),
            pre_pct=self._pre_pct,
            side_nozzle_pos_wafer_mm=side_nozzle_mm,
        )

    def _init_particles(self, grid: WaferGrid, sim_config_si: SimConfigSI) -> None:
        self._seed = sim_config_si.pre_seed
        rng = np.random.default_rng(self._seed)
        self._rng = rng

        count = sim_config_si.pre_defect_count
        phis = rng.uniform(0.0, 2.0 * math.pi, size=count)
        radii_m = grid.wafer_radius_m * np.sqrt(rng.uniform(0.0, 1.0, size=count))
        self._px_m = (radii_m * np.cos(phis)).astype(np.float64)
        self._py_m = (radii_m * np.sin(phis)).astype(np.float64)
        self._init_r_mm = (radii_m * m_to_mm(1.0)).astype(np.float64)

        median_dp_nm = max(1.0, float(sim_config_si.pre_defect_size_m) * 1.0e9)
        dp_nm = rng.lognormal(mean=math.log(median_dp_nm), sigma=0.4, size=count).astype(
            np.float64
        )
        self._dp_nm = dp_nm
        self._adhesion_resistance = np.clip(
            _REF_PARTICLE_SIZE_NM / np.maximum(dp_nm, 1.0), 0.05, 20.0
        ).astype(np.float64)
        self._state = np.zeros(count, dtype=np.int8)

    def _ensure_initialized(
        self,
        grid: WaferGrid,
        kin_state: KinematicsState,
        sim_config_si: SimConfigSI,
    ) -> None:
        if self._dose is not None:
            return
        n = grid.resolution
        self._dose = np.zeros((n, n), dtype=np.float64)
        self._instant_rate = np.zeros((n, n), dtype=np.float64)
        self._init_particles(grid, sim_config_si)
        self._pre_history = [0.0]
        self._cadence.start(kin_state, sim_config_si, self._make_keyframe)

    def on_step(
        self,
        dt_s: float,
        film_state: FilmSolverState,
        kin_state: KinematicsState,
        grid: WaferGrid,
        sim_config_si: SimConfigSI,
    ) -> None:
        """Advance cleaning dose and particle detachment/transport over sub-step dt_s."""
        if dt_s <= 0.0:
            return
        self._ensure_initialized(grid, kin_state, sim_config_si)
        assert self._dose is not None
        assert self._instant_rate is not None
        assert self._px_m is not None
        assert self._py_m is not None
        assert self._adhesion_resistance is not None
        assert self._state is not None
        assert self._rng is not None

        nozzle_m = kin_state.nozzle_pos_wafer_m
        has_nozzle = (kin_state.flow_rate_m3_s > 0.0) and (nozzle_m is not None)
        side_nozzle_m = kin_state.side_nozzle_pos_wafer_m
        has_side_nozzle = (kin_state.side_flow_rate_m3_s > 0.0) and (side_nozzle_m is not None)
        nozzle_radius_m = (
            self._machine_si.nozzle_radius_m
            if self._machine_si is not None
            else _DEFAULT_NOZZLE_RADIUS_M
        )
        rho_kg_m3 = kin_state.fluid.density_kg_m3 if kin_state.fluid is not None else 998.0
        if has_nozzle and nozzle_radius_m > 0.0:
            v_jet = float(kin_state.flow_rate_m3_s) / (math.pi * nozzle_radius_m * nozzle_radius_m)
            p_jet_pa = 0.5 * rho_kg_m3 * v_jet * v_jet
        else:
            p_jet_pa = 0.0
        if has_side_nozzle and nozzle_radius_m > 0.0:
            v_jet_side = float(kin_state.side_flow_rate_m3_s) / (
                math.pi * nozzle_radius_m * nozzle_radius_m
            )
            p_jet_side_pa = 0.5 * rho_kg_m3 * v_jet_side * v_jet_side
        else:
            p_jet_side_pa = 0.0
        nx = float(nozzle_m[0]) if nozzle_m is not None else 0.0
        ny = float(nozzle_m[1]) if nozzle_m is not None else 0.0
        snx = float(side_nozzle_m[0]) if side_nozzle_m is not None else 0.0
        sny = float(side_nozzle_m[1]) if side_nozzle_m is not None else 0.0

        sigma_m = resolve_nozzle_footprint_m(sim_config_si.nozzle_impact_radius_m, self._machine_si)
        _accumulate_cleaning_dose_kernel(
            self._dose,
            self._instant_rate,
            film_state.h_m,
            film_state.tau_w_pa,
            film_state.c,
            grid.x_m,
            grid.y_m,
            grid.wafer_mask,
            float(dt_s),
            sim_config_si.pre_alpha,
            sim_config_si.pre_beta,
            sim_config_si.pre_undercut_coeff,
            p_jet_pa,
            max(1.0e-6, sigma_m),
            has_nozzle,
            nx,
            ny,
            p_jet_side_pa,
            has_side_nozzle,
            snx,
            sny,
        )

        h_crit_m = self._h_crit_cache.get(sim_config_si, self._wafer_si, kin_state.fluid)

        if kin_state.fluid is not None:
            st_eff_mn_m = kin_state.fluid.effective_surface_tension_mn_m()
            dlvo = kin_state.fluid.dlvo_repulsion_factor()
        else:
            st_eff_mn_m = _REF_SURFACE_TENSION_MN_M
            dlvo = 0.5
        st_factor = max(st_eff_mn_m, 0.0) / _REF_SURFACE_TENSION_MN_M
        redep_factor = st_factor * (1.0 - _DLVO_SUPPRESSION_WEIGHT * dlvo)

        u_rand = self._rng.random((self._state.shape[0],))
        removed = _update_defects_kernel(
                self._px_m,
                self._py_m,
                self._adhesion_resistance,
                self._state,
                u_rand,
                self._instant_rate,
                film_state.h_m,
                film_state.ux_m_s,
                film_state.uy_m_s,
                grid.wafer_radius_m,
                grid.dx_m,
                h_crit_m,
                float(dt_s),
                sim_config_si.pre_redep_coeff,
                redep_factor,
        )
        self._removed_count = removed
        total_n = self._state.shape[0]
        self._pre_pct = (100.0 * removed / float(total_n)) if total_n > 0 else 0.0

        if self._cadence.record_step(dt_s, kin_state, sim_config_si, self._make_keyframe):
            self._pre_history.append(self._pre_pct)

    def finalize(self, grid: WaferGrid, sim_config_si: SimConfigSI) -> PREResult:
        """Compute final radial cleaning dose profile and defect statistics."""
        if self._dose is None:
            self._dose = np.zeros((grid.resolution, grid.resolution), dtype=np.float64)
            self._instant_rate = np.zeros((grid.resolution, grid.resolution), dtype=np.float64)
            self._init_particles(grid, sim_config_si)

        assert self._px_m is not None
        assert self._py_m is not None
        assert self._init_r_mm is not None
        assert self._dp_nm is not None
        assert self._state is not None

        initial_n = int(self._state.shape[0])
        removed_n = int(np.count_nonzero(self._state >= 2))
        remaining_n = initial_n - removed_n
        pre_pct = (100.0 * removed_n / float(initial_n)) if initial_n > 0 else 0.0
        self._removed_count = removed_n
        self._pre_pct = pre_pct

        if self._cadence.finalize(self._make_keyframe):
            self._pre_history.append(pre_pct)

        radial_dose = compute_radial_profile(
            self._dose,
            grid,
            interval_mm=m_to_mm(sim_config_si.report_interval_m),
            edge_exclusion_mm=resolve_edge_exclusion_mm(self._wafer_si),
        )
        scale_mm = m_to_mm(1.0)
        return PREResult(
            final_cleaning_dose=self._dose.copy(),
            radial_cleaning_dose=radial_dose,
            initial_defect_count=initial_n,
            remaining_defect_count=remaining_n,
            removed_defect_count=removed_n,
            overall_pre_pct=pre_pct,
            final_defect_x_mm=(self._px_m * scale_mm).astype(np.float64),
            final_defect_y_mm=(self._py_m * scale_mm).astype(np.float64),
            final_defect_dp_nm=self._dp_nm.copy(),
            final_defect_state=self._state.copy(),
            time_s=np.asarray(self._cadence.time_history, dtype=np.float64),
            pre_pct_history=np.asarray(self._pre_history, dtype=np.float64),
            keyframes=tuple(self._cadence.keyframes),
            seed=self._seed,
            initial_defect_r_mm=self._init_r_mm.copy(),
        )
