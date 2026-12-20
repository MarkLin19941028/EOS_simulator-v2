"""2D mass-conserving continuum thin-film lubrication solver in Numba."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from numba import njit, prange  # type: ignore[import-untyped]
import numpy as np
from numpy.typing import NDArray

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
from eos_sim.core.runtime import numba_cache_enabled
from eos_sim.core.units import um_to_m
from eos_sim.physics.radial import WaferGrid

_NUMBA_CACHE = numba_cache_enabled(__file__)

_GRAVITY_M_S2 = 9.80665
_CAPILLARY_LENGTH_M = 0.01
_DRY_EPS_M = 1.0e-12
_MIN_CFL_DT_S = 1.0e-9
_INITIAL_WETTING_MAX_DT_S = 0.01
# Empirical first-order evaporation coefficients (engineering tuning, not literature values):
# - _AMBIENT_TEMP_B_K [K]: Clausius-Clapeyron-style exponent b in exp(b*(1/T_ref - 1/T_amb))
#   for ambient (gas-side) temperature influence on evaporation.
# - _AIRFLOW_EVAP_COEFF [s/m]: dimensionless-per-(m/s) gain; evap *= 1 + coeff * v_exhaust.
# - _WETTING_H_REF_M [m]: reference film thickness scale in h_crit = H_ref * l_cap * sqrt(1-cos(theta)),
#   empirically chosen so the default wafer/fluid lands near the legacy default h_crit.
# - _MIN_H_CRIT_M [m]: numerical floor so the wet/dry mask never degenerates.
_AIRFLOW_EVAP_COEFF = 0.25
_WETTING_H_REF_M = 3.6e-3
_MIN_H_CRIT_M = 1.0e-8
_NOZZLE_WALL_JET_COEFF = 0.15
_THERMAL_H0_W_M2K = 80.0
_THERMAL_AIRFLOW_COEFF = 0.5
_THERMAL_OMEGA_COEFF = 0.05
_THERMAL_H_MIN_M = 1.0e-6
_THERMAL_H_MEAN_FLOOR_M = 20.0e-6
_THERMAL_U_CHAR_MIN_M_S = 0.05
_CP_J_KG_K: dict[SolventType, float] = {
    "aqueous": 4184.0,
    "organic": 2500.0,
}
_DEFAULT_CRIT_DEWETTING_M = um_to_m(
    float(PARAMETER_REGISTRY["critical_dewetting_thickness_um"].default)
)
_DEFAULT_EDGE_EXCLUSION_MM = float(WaferGeometry().edge_exclusion_mm)
# Footprint of the default EOS tool; module radii are scaled by (tool r_imp / this base) so the
# default machine reproduces legacy results exactly (derived, not hard-coded).
_DEFAULT_EOS_SI = MachineConfig.eos().to_si()
_DEFAULT_IMPINGEMENT_BASE_M = _DEFAULT_EOS_SI.impingement_radius_m()
_DEFAULT_NOZZLE_RADIUS_M = _DEFAULT_EOS_SI.nozzle_radius_m
_DEFAULT_DIW_RHO_KG_M3 = 998.0
_DEFAULT_DIW_SIGMA_N_M = 72.3e-3
# Crossover thresholds measured for 9-point isotropic FVM stencil (2000mL/min@100RPM & 300RPM@50um):
# - H+C parallel kernel (2 prange barriers/substep) crosses over around N=76-86 -> keep serial <= 84.
# - H-only parallel kernel (1 prange barrier/substep) crosses over around N=70-84 -> keep serial <= 80.
_SERIAL_KERNEL_MAX_RESOLUTION = 84
_SERIAL_H_ONLY_MAX_RESOLUTION = 80
# 9-point isotropic FVM stencil weights (2/3 axial + 1/3 diagonal) cancel O(dx^2)
# 4-fold grid anisotropy on square Cartesian grids while preserving exact mass conservation.
_AXIAL_STENCIL_WEIGHT = 2.0 / 3.0
_DIAG_STENCIL_WEIGHT = 1.0 / 3.0
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_DIAG_DIV_WEIGHT = _DIAG_STENCIL_WEIGHT * _INV_SQRT2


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


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _van_leer(a: float, b: float) -> float:
    """Symmetric van Leer TVD slope limiter."""
    if a * b <= 0.0:
        return 0.0
    return (2.0 * a * b) / (a + b)


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _dual_injection_factors(
    active_flow: float,
    active_side_flow: float,
    total_w_main: float,
    total_w_side: float,
    dt_sub: float,
    cell_area: float,
) -> tuple[float, float, bool, bool, float, float]:
    """Compute per-substep injected/off-wafer volumes and thickness scaling factors."""
    inj_vol_main = active_flow * dt_sub if active_flow > 0.0 else 0.0
    inj_vol_side = active_side_flow * dt_sub if active_side_flow > 0.0 else 0.0
    injected_delta = inj_vol_main + inj_vol_side
    use_main = active_flow > 0.0 and total_w_main > 1.0e-30
    use_side = active_side_flow > 0.0 and total_w_side > 1.0e-30
    spun_off_delta = 0.0
    if active_flow > 0.0 and not use_main:
        spun_off_delta += inj_vol_main
    if active_side_flow > 0.0 and not use_side:
        spun_off_delta += inj_vol_side
    dh_main_factor = (inj_vol_main / cell_area) / total_w_main if use_main else 0.0
    dh_side_factor = (inj_vol_side / cell_area) / total_w_side if use_side else 0.0
    return injected_delta, spun_off_delta, use_main, use_side, dh_main_factor, dh_side_factor


@njit(nogil=True)  # type: ignore[untyped-decorator]
def _fill_gaussian_weights_serial(
    weights_buf: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
) -> float:
    """Fill truncated Gaussian footprint weights into weights_buf and return total weight."""
    n = weights_buf.shape[0]
    inv_two_sig2 = 1.0 / (2.0 * sigma_m * sigma_m)
    cutoff_r2 = (4.5 * sigma_m) ** 2
    total_w = 0.0
    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                weights_buf[i, j] = 0.0
                continue
            dx_n = x_m[i, j] - nozzle_x_m
            dy_n = y_m[i, j] - nozzle_y_m
            r2 = dx_n * dx_n + dy_n * dy_n
            if r2 <= cutoff_r2:
                w = math.exp(-r2 * inv_two_sig2)
                weights_buf[i, j] = w
                total_w += w
            else:
                weights_buf[i, j] = 0.0
    return total_w


@njit(parallel=True, nogil=True)  # type: ignore[untyped-decorator]
def _fill_gaussian_weights_parallel(
    weights_buf: NDArray[np.float64],
    row_w_sums: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
) -> float:
    """Fill truncated Gaussian footprint weights in parallel and return total weight."""
    n = weights_buf.shape[0]
    inv_two_sig2 = 1.0 / (2.0 * sigma_m * sigma_m)
    cutoff_r2 = (4.5 * sigma_m) ** 2
    for i in prange(n):
        rsum = 0.0
        for j in range(n):
            if not wafer_mask[i, j]:
                weights_buf[i, j] = 0.0
                continue
            dx_n = x_m[i, j] - nozzle_x_m
            dy_n = y_m[i, j] - nozzle_y_m
            r2 = dx_n * dx_n + dy_n * dy_n
            if r2 <= cutoff_r2:
                w = math.exp(-r2 * inv_two_sig2)
                weights_buf[i, j] = w
                rsum += w
            else:
                weights_buf[i, j] = 0.0
        row_w_sums[i] = rsum
    total_w = 0.0
    for i in range(n):
        total_w += row_w_sums[i]
    return total_w


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _face_accel(
    omega2: float,
    coord_face: float,
    has_jet: bool,
    jet_accel_scale: float,
    nozzle_coord: float,
    w_face: float,
    has_side_jet: bool = False,
    side_jet_accel_scale: float = 0.0,
    side_nozzle_coord: float = 0.0,
    w_side_face: float = 0.0,
) -> float:
    """Compute effective radial/wall-jet acceleration at a cell face."""
    acc = omega2 * coord_face
    if has_jet:
        acc += jet_accel_scale * (coord_face - nozzle_coord) * w_face
    if has_side_jet:
        acc += side_jet_accel_scale * (coord_face - side_nozzle_coord) * w_side_face
    return acc


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _diag_face_accel(
    omega2: float,
    x_face: float,
    y_face: float,
    sx: float,
    sy: float,
    has_jet: bool,
    jet_accel_scale: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    w_face: float,
    has_side_jet: bool = False,
    side_jet_accel_scale: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
    w_side_face: float = 0.0,
) -> float:
    """Compute effective acceleration projected onto unit diagonal direction (sx, sy) / sqrt(2)."""
    acc = omega2 * (sx * x_face + sy * y_face)
    if has_jet:
        acc += jet_accel_scale * (sx * (x_face - nozzle_x_m) + sy * (y_face - nozzle_y_m)) * w_face
    if has_side_jet:
        acc += (
            side_jet_accel_scale
            * (sx * (x_face - side_nozzle_x_m) + sy * (y_face - side_nozzle_y_m))
            * w_side_face
        )
    return acc * _INV_SQRT2


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _cell_wave_diff(
    hij: float,
    mob_ij: float,
    omega2: float,
    lg: float,
    x_ij: float,
    y_ij: float,
    half_dx: float,
    has_jet: bool,
    eff_jet_scale: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    w_ij: float,
    has_side_jet: bool = False,
    eff_side_jet_scale: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
    w_side_ij: float = 0.0,
) -> tuple[float, float]:
    """Compute conservative CFL wave speed and leveling diffusivity for cell (i, j)."""
    h2 = hij * hij
    ax_mag = abs(omega2 * x_ij)
    ay_mag = abs(omega2 * y_ij)
    if has_jet:
        dx_eff = abs(x_ij - nozzle_x_m)
        if dx_eff < half_dx:
            dx_eff = half_dx
        dy_eff = abs(y_ij - nozzle_y_m)
        if dy_eff < half_dx:
            dy_eff = half_dx
        ax_mag += eff_jet_scale * dx_eff * w_ij
        ay_mag += eff_jet_scale * dy_eff * w_ij
    if has_side_jet:
        sdx_eff = abs(x_ij - side_nozzle_x_m)
        if sdx_eff < half_dx:
            sdx_eff = half_dx
        sdy_eff = abs(y_ij - side_nozzle_y_m)
        if sdy_eff < half_dx:
            sdy_eff = half_dx
        ax_mag += eff_side_jet_scale * sdx_eff * w_side_ij
        ay_mag += eff_side_jet_scale * sdy_eff * w_side_ij
    return 3.0 * mob_ij * (ax_mag + ay_mag) * h2, mob_ij * lg * h2 * hij


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _local_mobility(
    rho: float,
    mu_base: float,
    b_mu: float,
    auto_temp_scaling: bool,
    t_loc: float,
) -> float:
    """Compute local lubrication mobility rho / (3 * mu(T_loc))."""
    if auto_temp_scaling:
        mu_loc = mu_base * math.exp(b_mu * (1.0 / t_loc - 1.0 / REF_TEMP_K))
    else:
        mu_loc = mu_base
    return (rho / 3.0) / mu_loc


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _interior_face_h_flux(
    h_ll: float,
    h_left: float,
    h_right: float,
    h_rr: float,
    a_face: float,
    mob_f: float,
    lg: float,
    inv_dx: float,
) -> float:
    """Compute 2nd-order MUSCL-TVD volume flux across an interior cell face."""
    if a_face >= 0.0:
        slope = _van_leer(h_left - h_ll, h_right - h_left)
        h_up = h_left + 0.5 * slope
    else:
        slope = _van_leer(h_right - h_rr, h_left - h_right)
        h_up = h_right + 0.5 * slope
    if h_up < 0.0:
        h_up = 0.0
    q_adv = mob_f * a_face * (h_up * h_up * h_up)
    h_face = 0.5 * (h_left + h_right)
    q_lvl = -mob_f * lg * (h_face * h_face * h_face) * (h_right - h_left) * inv_dx
    return q_adv + q_lvl


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _interior_face_flux(
    h_ll: float,
    h_left: float,
    h_right: float,
    h_rr: float,
    c_left: float,
    c_right: float,
    a_face: float,
    mob_f: float,
    lg: float,
    inv_dx: float,
) -> tuple[float, float]:
    """Compute 2nd-order MUSCL-TVD volume flux and upwind chemical flux across an interior cell face."""
    flux = _interior_face_h_flux(
        h_ll, h_left, h_right, h_rr, a_face, mob_f, lg, inv_dx
    )
    c_up = c_left if flux >= 0.0 else c_right
    return flux, flux * c_up


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _rim_outflow_flux(
    hij: float,
    cij: float,
    a_face: float,
    outward_sign: float,
    mob_ij: float,
    dx: float,
    dt_flux: float,
) -> tuple[float, float, float]:
    """Compute outward centrifugal/jet volume flux and rim spill volume at a wafer edge face."""
    q_out = outward_sign * mob_ij * a_face * (hij * hij * hij)
    if q_out < 0.0:
        q_out = 0.0
    return q_out, q_out * cij, q_out * dx * dt_flux


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _cell_flux_balance(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    mobility: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    side_weights_buf: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    i: int,
    j: int,
    n: int,
    dx: float,
    inv_dx: float,
    omega2: float,
    lg: float,
    jet_accel_scale: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    side_jet_accel_scale: float,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
    dt_flux: float,
) -> tuple[float, float, float]:
    """Compute net outward volume flux, chemical flux, and rim spill for cell (i, j)."""
    hij = h[i, j]
    cij = c[i, j]
    mob_ij = mobility[i, j]
    x_ij = x_m[i, j]
    y_ij = y_m[i, j]
    has_jet = jet_accel_scale > 0.0
    has_side_jet = side_jet_accel_scale > 0.0
    w_ij = weights_buf[i, j] if has_jet else 0.0
    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

    net_flux = 0.0
    net_c_flux = 0.0
    spun = 0.0

    # East face (j + 1/2)
    x_e = x_ij + 0.5 * dx
    if j + 1 < n and wafer_mask[i, j + 1]:
        h_ll = h[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
        h_rr = h[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h[i, j + 1]
        w_e = 0.5 * (w_ij + weights_buf[i, j + 1]) if has_jet else 0.0
        w_side_e = 0.5 * (w_side_ij + side_weights_buf[i, j + 1]) if has_side_jet else 0.0
        a_e = _face_accel(omega2, x_e, has_jet, jet_accel_scale, nozzle_x_m, w_e, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_e)
        mob_e = 0.5 * (mob_ij + mobility[i, j + 1])
        fe, fce = _interior_face_flux(
            h_ll, hij, h[i, j + 1], h_rr, cij, c[i, j + 1], a_e, mob_e, lg, inv_dx
        )
        net_flux += fe
        net_c_flux += fce
    else:
        a_e = _face_accel(omega2, x_e, has_jet, jet_accel_scale, nozzle_x_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_ij)
        fe, fce, spill_e = _rim_outflow_flux(hij, cij, a_e, 1.0, mob_ij, dx, dt_flux)
        net_flux += fe
        net_c_flux += fce
        spun += spill_e

    # West face (j - 1/2)
    x_w = x_ij - 0.5 * dx
    if j - 1 >= 0 and wafer_mask[i, j - 1]:
        h_ll = h[i, j - 2] if (j - 2 >= 0 and wafer_mask[i, j - 2]) else h[i, j - 1]
        h_rr = h[i, j + 1] if (j + 1 < n and wafer_mask[i, j + 1]) else hij
        w_w = 0.5 * (weights_buf[i, j - 1] + w_ij) if has_jet else 0.0
        w_side_w = 0.5 * (side_weights_buf[i, j - 1] + w_side_ij) if has_side_jet else 0.0
        a_w = _face_accel(omega2, x_w, has_jet, jet_accel_scale, nozzle_x_m, w_w, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_w)
        mob_w = 0.5 * (mobility[i, j - 1] + mob_ij)
        fw, fcw = _interior_face_flux(
            h_ll, h[i, j - 1], hij, h_rr, c[i, j - 1], cij, a_w, mob_w, lg, inv_dx
        )
        net_flux -= fw
        net_c_flux -= fcw
    else:
        a_w = _face_accel(omega2, x_w, has_jet, jet_accel_scale, nozzle_x_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_ij)
        fw, fcw, spill_w = _rim_outflow_flux(hij, cij, a_w, -1.0, mob_ij, dx, dt_flux)
        net_flux += fw
        net_c_flux += fcw
        spun += spill_w

    # North face (i + 1/2)
    y_n = y_ij + 0.5 * dx
    if i + 1 < n and wafer_mask[i + 1, j]:
        h_ll = h[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
        h_rr = h[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h[i + 1, j]
        w_n = 0.5 * (w_ij + weights_buf[i + 1, j]) if has_jet else 0.0
        w_side_n = 0.5 * (w_side_ij + side_weights_buf[i + 1, j]) if has_side_jet else 0.0
        a_n = _face_accel(omega2, y_n, has_jet, jet_accel_scale, nozzle_y_m, w_n, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_n)
        mob_n = 0.5 * (mob_ij + mobility[i + 1, j])
        fn, fcn = _interior_face_flux(
            h_ll, hij, h[i + 1, j], h_rr, cij, c[i + 1, j], a_n, mob_n, lg, inv_dx
        )
        net_flux += fn
        net_c_flux += fcn
    else:
        a_n = _face_accel(omega2, y_n, has_jet, jet_accel_scale, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_ij)
        fn, fcn, spill_n = _rim_outflow_flux(hij, cij, a_n, 1.0, mob_ij, dx, dt_flux)
        net_flux += fn
        net_c_flux += fcn
        spun += spill_n

    # South face (i - 1/2)
    y_s = y_ij - 0.5 * dx
    if i - 1 >= 0 and wafer_mask[i - 1, j]:
        h_ll = h[i - 2, j] if (i - 2 >= 0 and wafer_mask[i - 2, j]) else h[i - 1, j]
        h_rr = h[i + 1, j] if (i + 1 < n and wafer_mask[i + 1, j]) else hij
        w_s = 0.5 * (weights_buf[i - 1, j] + w_ij) if has_jet else 0.0
        w_side_s = 0.5 * (side_weights_buf[i - 1, j] + w_side_ij) if has_side_jet else 0.0
        a_s = _face_accel(omega2, y_s, has_jet, jet_accel_scale, nozzle_y_m, w_s, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_s)
        mob_s = 0.5 * (mobility[i - 1, j] + mob_ij)
        fs, fcs = _interior_face_flux(
            h_ll, h[i - 1, j], hij, h_rr, c[i - 1, j], cij, a_s, mob_s, lg, inv_dx
        )
        net_flux -= fs
        net_c_flux -= fcs
    else:
        a_s = _face_accel(omega2, y_s, has_jet, jet_accel_scale, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_ij)
        fs, fcs, spill_s = _rim_outflow_flux(hij, cij, a_s, -1.0, mob_ij, dx, dt_flux)
        net_flux += fs
        net_c_flux += fcs
        spun += spill_s

    net_flux *= _AXIAL_STENCIL_WEIGHT
    net_c_flux *= _AXIAL_STENCIL_WEIGHT
    spun *= _AXIAL_STENCIL_WEIGHT

    half_dx = 0.5 * dx
    inv_d_diag = inv_dx * _INV_SQRT2
    diag_flux = 0.0
    diag_c_flux = 0.0
    diag_spun = 0.0

    # Northeast face (i + 1/2, j + 1/2)
    x_ne = x_ij + half_dx
    y_ne = y_ij + half_dx
    if i + 1 < n and j + 1 < n and wafer_mask[i + 1, j + 1]:
        h_ll = h[i - 1, j - 1] if (i - 1 >= 0 and j - 1 >= 0 and wafer_mask[i - 1, j - 1]) else hij
        h_rr = h[i + 2, j + 2] if (i + 2 < n and j + 2 < n and wafer_mask[i + 2, j + 2]) else h[i + 1, j + 1]
        w_ne = 0.5 * (w_ij + weights_buf[i + 1, j + 1]) if has_jet else 0.0
        w_side_ne = 0.5 * (w_side_ij + side_weights_buf[i + 1, j + 1]) if has_side_jet else 0.0
        a_ne = _diag_face_accel(omega2, x_ne, y_ne, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ne, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ne)
        mob_ne = 0.5 * (mob_ij + mobility[i + 1, j + 1])
        fne, fcne = _interior_face_flux(
            h_ll, hij, h[i + 1, j + 1], h_rr, cij, c[i + 1, j + 1], a_ne, mob_ne, lg, inv_d_diag
        )
        diag_flux += fne
        diag_c_flux += fcne
    else:
        a_ne = _diag_face_accel(omega2, x_ne, y_ne, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        fne, fcne, spill_ne = _rim_outflow_flux(hij, cij, a_ne, 1.0, mob_ij, dx, dt_flux)
        diag_flux += fne
        diag_c_flux += fcne
        diag_spun += spill_ne

    # Southwest face (i - 1/2, j - 1/2)
    x_sw = x_ij - half_dx
    y_sw = y_ij - half_dx
    if i - 1 >= 0 and j - 1 >= 0 and wafer_mask[i - 1, j - 1]:
        h_ll = h[i - 2, j - 2] if (i - 2 >= 0 and j - 2 >= 0 and wafer_mask[i - 2, j - 2]) else h[i - 1, j - 1]
        h_rr = h[i + 1, j + 1] if (i + 1 < n and j + 1 < n and wafer_mask[i + 1, j + 1]) else hij
        w_sw = 0.5 * (weights_buf[i - 1, j - 1] + w_ij) if has_jet else 0.0
        w_side_sw = 0.5 * (side_weights_buf[i - 1, j - 1] + w_side_ij) if has_side_jet else 0.0
        a_sw = _diag_face_accel(omega2, x_sw, y_sw, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_sw, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_sw)
        mob_sw = 0.5 * (mobility[i - 1, j - 1] + mob_ij)
        fsw, fcsw = _interior_face_flux(
            h_ll, h[i - 1, j - 1], hij, h_rr, c[i - 1, j - 1], cij, a_sw, mob_sw, lg, inv_d_diag
        )
        diag_flux -= fsw
        diag_c_flux -= fcsw
    else:
        a_sw = _diag_face_accel(omega2, x_sw, y_sw, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        fsw, fcsw, spill_sw = _rim_outflow_flux(hij, cij, a_sw, -1.0, mob_ij, dx, dt_flux)
        diag_flux += fsw
        diag_c_flux += fcsw
        diag_spun += spill_sw

    # Northwest face (i + 1/2, j - 1/2)
    x_nw = x_ij - half_dx
    y_nw = y_ij + half_dx
    if i + 1 < n and j - 1 >= 0 and wafer_mask[i + 1, j - 1]:
        h_ll = h[i - 1, j + 1] if (i - 1 >= 0 and j + 1 < n and wafer_mask[i - 1, j + 1]) else hij
        h_rr = h[i + 2, j - 2] if (i + 2 < n and j - 2 >= 0 and wafer_mask[i + 2, j - 2]) else h[i + 1, j - 1]
        w_nw = 0.5 * (w_ij + weights_buf[i + 1, j - 1]) if has_jet else 0.0
        w_side_nw = 0.5 * (w_side_ij + side_weights_buf[i + 1, j - 1]) if has_side_jet else 0.0
        a_nw = _diag_face_accel(omega2, x_nw, y_nw, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_nw, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_nw)
        mob_nw = 0.5 * (mob_ij + mobility[i + 1, j - 1])
        fnw, fcnw = _interior_face_flux(
            h_ll, hij, h[i + 1, j - 1], h_rr, cij, c[i + 1, j - 1], a_nw, mob_nw, lg, inv_d_diag
        )
        diag_flux += fnw
        diag_c_flux += fcnw
    else:
        a_nw = _diag_face_accel(omega2, x_nw, y_nw, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        fnw, fcnw, spill_nw = _rim_outflow_flux(hij, cij, a_nw, 1.0, mob_ij, dx, dt_flux)
        diag_flux += fnw
        diag_c_flux += fcnw
        diag_spun += spill_nw

    # Southeast face (i - 1/2, j + 1/2)
    x_se = x_ij + half_dx
    y_se = y_ij - half_dx
    if i - 1 >= 0 and j + 1 < n and wafer_mask[i - 1, j + 1]:
        h_ll = h[i - 2, j + 2] if (i - 2 >= 0 and j + 2 < n and wafer_mask[i - 2, j + 2]) else h[i - 1, j + 1]
        h_rr = h[i + 1, j - 1] if (i + 1 < n and j - 1 >= 0 and wafer_mask[i + 1, j - 1]) else hij
        w_se = 0.5 * (weights_buf[i - 1, j + 1] + w_ij) if has_jet else 0.0
        w_side_se = 0.5 * (side_weights_buf[i - 1, j + 1] + w_side_ij) if has_side_jet else 0.0
        a_se = _diag_face_accel(omega2, x_se, y_se, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_se, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_se)
        mob_se = 0.5 * (mobility[i - 1, j + 1] + mob_ij)
        fse, fcse = _interior_face_flux(
            h_ll, h[i - 1, j + 1], hij, h_rr, c[i - 1, j + 1], cij, a_se, mob_se, lg, inv_d_diag
        )
        diag_flux -= fse
        diag_c_flux -= fcse
    else:
        a_se = _diag_face_accel(omega2, x_se, y_se, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        fse, fcse, spill_se = _rim_outflow_flux(hij, cij, a_se, -1.0, mob_ij, dx, dt_flux)
        diag_flux += fse
        diag_c_flux += fcse
        diag_spun += spill_se

    net_flux += _DIAG_DIV_WEIGHT * diag_flux
    net_c_flux += _DIAG_DIV_WEIGHT * diag_c_flux
    spun += _DIAG_DIV_WEIGHT * diag_spun

    return net_flux, net_c_flux, spun


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _cell_h_flux_balance(
    h: NDArray[np.float64],
    mobility: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    side_weights_buf: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    i: int,
    j: int,
    n: int,
    dx: float,
    inv_dx: float,
    omega2: float,
    lg: float,
    jet_accel_scale: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    side_jet_accel_scale: float,
    side_nozzle_x_m: float,
    side_nozzle_y_m: float,
    dt_flux: float,
) -> tuple[float, float]:
    """Compute net outward volume flux and rim spill for cell (i, j) without chemistry."""
    hij = h[i, j]
    mob_ij = mobility[i, j]
    x_ij = x_m[i, j]
    y_ij = y_m[i, j]
    has_jet = jet_accel_scale > 0.0
    has_side_jet = side_jet_accel_scale > 0.0
    w_ij = weights_buf[i, j] if has_jet else 0.0
    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

    net_flux = 0.0
    spun = 0.0

    # East face (j + 1/2)
    x_e = x_ij + 0.5 * dx
    if j + 1 < n and wafer_mask[i, j + 1]:
        h_ll = h[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
        h_rr = h[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h[i, j + 1]
        w_e = 0.5 * (w_ij + weights_buf[i, j + 1]) if has_jet else 0.0
        w_side_e = 0.5 * (w_side_ij + side_weights_buf[i, j + 1]) if has_side_jet else 0.0
        a_e = _face_accel(omega2, x_e, has_jet, jet_accel_scale, nozzle_x_m, w_e, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_e)
        mob_e = 0.5 * (mob_ij + mobility[i, j + 1])
        net_flux += _interior_face_h_flux(
            h_ll, hij, h[i, j + 1], h_rr, a_e, mob_e, lg, inv_dx
        )
    else:
        a_e = _face_accel(omega2, x_e, has_jet, jet_accel_scale, nozzle_x_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_ij)
        q_e = mob_ij * a_e * (hij * hij * hij)
        if q_e > 0.0:
            net_flux += q_e
            spun += q_e * dx * dt_flux

    # West face (j - 1/2)
    x_w = x_ij - 0.5 * dx
    if j - 1 >= 0 and wafer_mask[i, j - 1]:
        h_ll = h[i, j - 2] if (j - 2 >= 0 and wafer_mask[i, j - 2]) else h[i, j - 1]
        h_rr = h[i, j + 1] if (j + 1 < n and wafer_mask[i, j + 1]) else hij
        w_w = 0.5 * (weights_buf[i, j - 1] + w_ij) if has_jet else 0.0
        w_side_w = 0.5 * (side_weights_buf[i, j - 1] + w_side_ij) if has_side_jet else 0.0
        a_w = _face_accel(omega2, x_w, has_jet, jet_accel_scale, nozzle_x_m, w_w, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_w)
        mob_w = 0.5 * (mobility[i, j - 1] + mob_ij)
        net_flux -= _interior_face_h_flux(
            h_ll, h[i, j - 1], hij, h_rr, a_w, mob_w, lg, inv_dx
        )
    else:
        a_w = _face_accel(omega2, x_w, has_jet, jet_accel_scale, nozzle_x_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, w_side_ij)
        q_w = -mob_ij * a_w * (hij * hij * hij)
        if q_w > 0.0:
            net_flux += q_w
            spun += q_w * dx * dt_flux

    # North face (i + 1/2)
    y_n = y_ij + 0.5 * dx
    if i + 1 < n and wafer_mask[i + 1, j]:
        h_ll = h[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
        h_rr = h[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h[i + 1, j]
        w_n = 0.5 * (w_ij + weights_buf[i + 1, j]) if has_jet else 0.0
        w_side_n = 0.5 * (w_side_ij + side_weights_buf[i + 1, j]) if has_side_jet else 0.0
        a_n = _face_accel(omega2, y_n, has_jet, jet_accel_scale, nozzle_y_m, w_n, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_n)
        mob_n = 0.5 * (mob_ij + mobility[i + 1, j])
        net_flux += _interior_face_h_flux(
            h_ll, hij, h[i + 1, j], h_rr, a_n, mob_n, lg, inv_dx
        )
    else:
        a_n = _face_accel(omega2, y_n, has_jet, jet_accel_scale, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_ij)
        q_n = mob_ij * a_n * (hij * hij * hij)
        if q_n > 0.0:
            net_flux += q_n
            spun += q_n * dx * dt_flux

    # South face (i - 1/2)
    y_s = y_ij - 0.5 * dx
    if i - 1 >= 0 and wafer_mask[i - 1, j]:
        h_ll = h[i - 2, j] if (i - 2 >= 0 and wafer_mask[i - 2, j]) else h[i - 1, j]
        h_rr = h[i + 1, j] if (i + 1 < n and wafer_mask[i + 1, j]) else hij
        w_s = 0.5 * (weights_buf[i - 1, j] + w_ij) if has_jet else 0.0
        w_side_s = 0.5 * (side_weights_buf[i - 1, j] + w_side_ij) if has_side_jet else 0.0
        a_s = _face_accel(omega2, y_s, has_jet, jet_accel_scale, nozzle_y_m, w_s, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_s)
        mob_s = 0.5 * (mobility[i - 1, j] + mob_ij)
        net_flux -= _interior_face_h_flux(
            h_ll, h[i - 1, j], hij, h_rr, a_s, mob_s, lg, inv_dx
        )
    else:
        a_s = _face_accel(omega2, y_s, has_jet, jet_accel_scale, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_y_m, w_side_ij)
        q_s = -mob_ij * a_s * (hij * hij * hij)
        if q_s > 0.0:
            net_flux += q_s
            spun += q_s * dx * dt_flux

    net_flux *= _AXIAL_STENCIL_WEIGHT
    spun *= _AXIAL_STENCIL_WEIGHT

    half_dx = 0.5 * dx
    inv_d_diag = inv_dx * _INV_SQRT2
    diag_flux = 0.0
    diag_spun = 0.0

    # Northeast face (i + 1/2, j + 1/2)
    x_ne = x_ij + half_dx
    y_ne = y_ij + half_dx
    if i + 1 < n and j + 1 < n and wafer_mask[i + 1, j + 1]:
        h_ll = h[i - 1, j - 1] if (i - 1 >= 0 and j - 1 >= 0 and wafer_mask[i - 1, j - 1]) else hij
        h_rr = h[i + 2, j + 2] if (i + 2 < n and j + 2 < n and wafer_mask[i + 2, j + 2]) else h[i + 1, j + 1]
        w_ne = 0.5 * (w_ij + weights_buf[i + 1, j + 1]) if has_jet else 0.0
        w_side_ne = 0.5 * (w_side_ij + side_weights_buf[i + 1, j + 1]) if has_side_jet else 0.0
        a_ne = _diag_face_accel(omega2, x_ne, y_ne, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ne, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ne)
        mob_ne = 0.5 * (mob_ij + mobility[i + 1, j + 1])
        diag_flux += _interior_face_h_flux(
            h_ll, hij, h[i + 1, j + 1], h_rr, a_ne, mob_ne, lg, inv_d_diag
        )
    else:
        a_ne = _diag_face_accel(omega2, x_ne, y_ne, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        q_ne = mob_ij * a_ne * (hij * hij * hij)
        if q_ne > 0.0:
            diag_flux += q_ne
            diag_spun += q_ne * dx * dt_flux

    # Southwest face (i - 1/2, j - 1/2)
    x_sw = x_ij - half_dx
    y_sw = y_ij - half_dx
    if i - 1 >= 0 and j - 1 >= 0 and wafer_mask[i - 1, j - 1]:
        h_ll = h[i - 2, j - 2] if (i - 2 >= 0 and j - 2 >= 0 and wafer_mask[i - 2, j - 2]) else h[i - 1, j - 1]
        h_rr = h[i + 1, j + 1] if (i + 1 < n and j + 1 < n and wafer_mask[i + 1, j + 1]) else hij
        w_sw = 0.5 * (weights_buf[i - 1, j - 1] + w_ij) if has_jet else 0.0
        w_side_sw = 0.5 * (side_weights_buf[i - 1, j - 1] + w_side_ij) if has_side_jet else 0.0
        a_sw = _diag_face_accel(omega2, x_sw, y_sw, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_sw, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_sw)
        mob_sw = 0.5 * (mobility[i - 1, j - 1] + mob_ij)
        diag_flux -= _interior_face_h_flux(
            h_ll, h[i - 1, j - 1], hij, h_rr, a_sw, mob_sw, lg, inv_d_diag
        )
    else:
        a_sw = _diag_face_accel(omega2, x_sw, y_sw, 1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        q_sw = -mob_ij * a_sw * (hij * hij * hij)
        if q_sw > 0.0:
            diag_flux += q_sw
            diag_spun += q_sw * dx * dt_flux

    # Northwest face (i + 1/2, j - 1/2)
    x_nw = x_ij - half_dx
    y_nw = y_ij + half_dx
    if i + 1 < n and j - 1 >= 0 and wafer_mask[i + 1, j - 1]:
        h_ll = h[i - 1, j + 1] if (i - 1 >= 0 and j + 1 < n and wafer_mask[i - 1, j + 1]) else hij
        h_rr = h[i + 2, j - 2] if (i + 2 < n and j - 2 >= 0 and wafer_mask[i + 2, j - 2]) else h[i + 1, j - 1]
        w_nw = 0.5 * (w_ij + weights_buf[i + 1, j - 1]) if has_jet else 0.0
        w_side_nw = 0.5 * (w_side_ij + side_weights_buf[i + 1, j - 1]) if has_side_jet else 0.0
        a_nw = _diag_face_accel(omega2, x_nw, y_nw, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_nw, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_nw)
        mob_nw = 0.5 * (mob_ij + mobility[i + 1, j - 1])
        diag_flux += _interior_face_h_flux(
            h_ll, hij, h[i + 1, j - 1], h_rr, a_nw, mob_nw, lg, inv_d_diag
        )
    else:
        a_nw = _diag_face_accel(omega2, x_nw, y_nw, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        q_nw = mob_ij * a_nw * (hij * hij * hij)
        if q_nw > 0.0:
            diag_flux += q_nw
            diag_spun += q_nw * dx * dt_flux

    # Southeast face (i - 1/2, j + 1/2)
    x_se = x_ij + half_dx
    y_se = y_ij - half_dx
    if i - 1 >= 0 and j + 1 < n and wafer_mask[i - 1, j + 1]:
        h_ll = h[i - 2, j + 2] if (i - 2 >= 0 and j + 2 < n and wafer_mask[i - 2, j + 2]) else h[i - 1, j + 1]
        h_rr = h[i + 1, j - 1] if (i + 1 < n and j - 1 >= 0 and wafer_mask[i + 1, j - 1]) else hij
        w_se = 0.5 * (weights_buf[i - 1, j + 1] + w_ij) if has_jet else 0.0
        w_side_se = 0.5 * (side_weights_buf[i - 1, j + 1] + w_side_ij) if has_side_jet else 0.0
        a_se = _diag_face_accel(omega2, x_se, y_se, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_se, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_se)
        mob_se = 0.5 * (mobility[i - 1, j + 1] + mob_ij)
        diag_flux -= _interior_face_h_flux(
            h_ll, h[i - 1, j + 1], hij, h_rr, a_se, mob_se, lg, inv_d_diag
        )
    else:
        a_se = _diag_face_accel(omega2, x_se, y_se, -1.0, 1.0, has_jet, jet_accel_scale, nozzle_x_m, nozzle_y_m, w_ij, has_side_jet, side_jet_accel_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij)
        q_se = -mob_ij * a_se * (hij * hij * hij)
        if q_se > 0.0:
            diag_flux += q_se
            diag_spun += q_se * dx * dt_flux

    net_flux += _DIAG_DIV_WEIGHT * diag_flux
    spun += _DIAG_DIV_WEIGHT * diag_spun

    return net_flux, spun


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _advance_film_cfl_kernel(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    h_buf: NDArray[np.float64],
    c_buf: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    side_weights_buf: NDArray[np.float64],
    mobility: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    tau_chem_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
    jet_accel_scale: float,
    inlet_activity: float = 1.0,
    active_side_flow: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
    side_jet_accel_scale: float = 0.0,
) -> tuple[float, float, float, int]:
    """Advance thin-film PDE by dt_total inside parallel Numba with adaptive CFL."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    half_dx = 0.5 * dx
    omega2 = omega * omega
    lg = leveling_coeff * g_eff
    has_jet = (active_flow > 0.0) and (jet_accel_scale > 0.0)
    has_side_jet = (active_side_flow > 0.0) and (side_jet_accel_scale > 0.0)
    any_flow = (active_flow > 0.0) or (active_side_flow > 0.0)
    eff_jet_scale = jet_accel_scale if has_jet else 0.0
    eff_side_jet_scale = side_jet_accel_scale if has_side_jet else 0.0

    row_wave_max = np.zeros(n, dtype=np.float64)
    row_diff_max = np.zeros(n, dtype=np.float64)
    row_spun_off = np.zeros(n, dtype=np.float64)
    row_evap = np.zeros(n, dtype=np.float64)
    row_w_sums = np.zeros(n, dtype=np.float64)

    total_w = 0.0
    if active_flow > 0.0:
        total_w = _fill_gaussian_weights_parallel(
            weights_buf, row_w_sums, x_m, y_m, wafer_mask, nozzle_x_m, nozzle_y_m, sigma_m
        )

    total_w_side = 0.0
    if active_side_flow > 0.0:
        total_w_side = _fill_gaussian_weights_parallel(
            side_weights_buf,
            row_w_sums,
            x_m,
            y_m,
            wafer_mask,
            side_nozzle_x_m,
            side_nozzle_y_m,
            sigma_m,
        )

    for i in prange(n):
        w_row = 0.0
        d_row = 0.0
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            w_ij = weights_buf[i, j] if has_jet else 0.0
            w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
            wave, diff = _cell_wave_diff(
                hij,
                mobility[i, j],
                omega2,
                lg,
                x_m[i, j],
                y_m[i, j],
                half_dx,
                has_jet,
                eff_jet_scale,
                nozzle_x_m,
                nozzle_y_m,
                w_ij,
                has_side_jet,
                eff_side_jet_scale,
                side_nozzle_x_m,
                side_nozzle_y_m,
                w_side_ij,
            )
            if wave > w_row:
                w_row = wave
            if diff > d_row:
                d_row = diff
        row_wave_max[i] = w_row
        row_diff_max[i] = d_row

    wave_max = 0.0
    diff_max = 0.0
    for i in range(n):
        if row_wave_max[i] > wave_max:
            wave_max = row_wave_max[i]
        if row_diff_max[i] > diff_max:
            diff_max = row_diff_max[i]

    injected_total = 0.0
    spun_off_total = 0.0
    evap_total = 0.0
    substeps = 0

    remaining_dt = dt_total
    while remaining_dt > 1.0e-12:
        rate_max = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
        if rate_max > 0.0:
            dt_sub = min(remaining_dt, max(_MIN_CFL_DT_S, cfl_max / rate_max))
        elif any_flow:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if any_flow:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_delta, spun_delta, use_main, use_side, dh_main_factor, dh_side_factor = (
                _dual_injection_factors(
                    active_flow, active_side_flow, total_w, total_w_side, dt_sub, cell_area
                )
            )
            injected_total += inj_delta
            spun_off_total += spun_delta
            if use_main or use_side:
                for i in prange(n):
                    w_row = 0.0
                    d_row = 0.0
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j] if use_main else 0.0
                        w_side = side_weights_buf[i, j] if use_side else 0.0
                        hij = h[i, j]
                        dh = (dh_main_factor * w if w > 0.0 else 0.0) + (
                            dh_side_factor * w_side if w_side > 0.0 else 0.0
                        )
                        if dh > 0.0:
                            h_next = hij + dh
                            c_val = (hij * c[i, j] + dh * inlet_activity) / h_next
                            if c_val < 0.0:
                                c_val = 0.0
                            h[i, j] = h_next
                            c[i, j] = c_val
                            hij = h_next
                        if hij > _DRY_EPS_M:
                            wave, diff = _cell_wave_diff(
                                hij,
                                mobility[i, j],
                                omega2,
                                lg,
                                x_m[i, j],
                                y_m[i, j],
                                half_dx,
                                has_jet,
                                eff_jet_scale,
                                nozzle_x_m,
                                nozzle_y_m,
                                w if has_jet else 0.0,
                                has_side_jet,
                                eff_side_jet_scale,
                                side_nozzle_x_m,
                                side_nozzle_y_m,
                                w_side if has_side_jet else 0.0,
                            )
                            if wave > w_row:
                                w_row = wave
                            if diff > d_row:
                                d_row = diff
                    row_wave_max[i] = w_row
                    row_diff_max[i] = d_row

                wave_max = 0.0
                diff_max = 0.0
                for i in range(n):
                    if row_wave_max[i] > wave_max:
                        wave_max = row_wave_max[i]
                    if row_diff_max[i] > diff_max:
                        diff_max = row_diff_max[i]

        flux_rem = dt_sub
        while flux_rem > 1.0e-12:
            rate_post = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
            if rate_post > 0.0:
                dt_flux = min(flux_rem, max(_MIN_CFL_DT_S, cfl_max / rate_post))
            else:
                dt_flux = flux_rem

            dt_over_dx = dt_flux * inv_dx
            evap_max = eff_evap_m_s * dt_flux
            age_decay = math.exp(-dt_flux / tau_chem_s) if tau_chem_s > 0.0 else 0.0

            for i in prange(n):
                spun_i = 0.0
                evap_i = 0.0
                for j in range(n):
                    if not wafer_mask[i, j]:
                        h_buf[i, j] = 0.0
                        c_buf[i, j] = 0.0
                        continue

                    hij = h[i, j]
                    cij = c[i, j]
                    net_flux, net_c_flux, spill_ij = _cell_flux_balance(
                        h,
                        c,
                        mobility,
                        weights_buf,
                        side_weights_buf,
                        x_m,
                        y_m,
                        wafer_mask,
                        i,
                        j,
                        n,
                        dx,
                        inv_dx,
                        omega2,
                        lg,
                        eff_jet_scale,
                        nozzle_x_m,
                        nozzle_y_m,
                        eff_side_jet_scale,
                        side_nozzle_x_m,
                        side_nozzle_y_m,
                        dt_flux,
                    )
                    spun_i += spill_ij

                    h_post = hij - dt_over_dx * net_flux
                    if h_post < 0.0:
                        h_post = 0.0

                    dh_evap = evap_max if evap_max < h_post else h_post
                    h_final = h_post - dh_evap
                    evap_i += dh_evap * cell_area
                    h_buf[i, j] = h_final

                    if h_final > _DRY_EPS_M and h_post > _DRY_EPS_M:
                        m_c_post = hij * cij - dt_over_dx * net_c_flux
                        c_aged = (m_c_post / h_post) * age_decay
                        if c_aged < 0.0:
                            c_aged = 0.0
                        c_buf[i, j] = c_aged
                    else:
                        c_buf[i, j] = 0.0

                row_spun_off[i] = spun_i
                row_evap[i] = evap_i

            for i in prange(n):
                w_row = 0.0
                d_row = 0.0
                for j in range(n):
                    h_val = h_buf[i, j]
                    h[i, j] = h_val
                    c[i, j] = c_buf[i, j]
                    if wafer_mask[i, j] and h_val > _DRY_EPS_M:
                        w_ij = weights_buf[i, j] if has_jet else 0.0
                        w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
                        wave, diff = _cell_wave_diff(
                            h_val,
                            mobility[i, j],
                            omega2,
                            lg,
                            x_m[i, j],
                            y_m[i, j],
                            half_dx,
                            has_jet,
                            eff_jet_scale,
                            nozzle_x_m,
                            nozzle_y_m,
                            w_ij,
                            has_side_jet,
                            eff_side_jet_scale,
                            side_nozzle_x_m,
                            side_nozzle_y_m,
                            w_side_ij,
                        )
                        if wave > w_row:
                            w_row = wave
                        if diff > d_row:
                            d_row = diff
                row_wave_max[i] = w_row
                row_diff_max[i] = d_row

            wave_max = 0.0
            diff_max = 0.0
            for i in range(n):
                spun_off_total += row_spun_off[i]
                evap_total += row_evap[i]
                if row_wave_max[i] > wave_max:
                    wave_max = row_wave_max[i]
                if row_diff_max[i] > diff_max:
                    diff_max = row_diff_max[i]

            substeps += 1
            flux_rem -= dt_flux

        remaining_dt -= dt_sub

    return injected_total, spun_off_total, evap_total, substeps


@njit(cache=_NUMBA_CACHE, nogil=True)  # type: ignore[untyped-decorator]
def _advance_film_cfl_kernel_serial(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    h_buf: NDArray[np.float64],
    c_buf: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    side_weights_buf: NDArray[np.float64],
    mobility: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    tau_chem_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
    jet_accel_scale: float,
    inlet_activity: float = 1.0,
    active_side_flow: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
    side_jet_accel_scale: float = 0.0,
) -> tuple[float, float, float, int]:
    """Face-based serial Numba CFL kernel avoiding duplicate interior face work on small grids."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    half_dx = 0.5 * dx
    omega2 = omega * omega
    lg = leveling_coeff * g_eff
    has_jet = (active_flow > 0.0) and (jet_accel_scale > 0.0)
    has_side_jet = (active_side_flow > 0.0) and (side_jet_accel_scale > 0.0)
    any_flow = (active_flow > 0.0) or (active_side_flow > 0.0)
    eff_jet_scale = jet_accel_scale if has_jet else 0.0
    eff_side_jet_scale = side_jet_accel_scale if has_side_jet else 0.0

    total_w = 0.0
    if active_flow > 0.0:
        total_w = _fill_gaussian_weights_serial(
            weights_buf, x_m, y_m, wafer_mask, nozzle_x_m, nozzle_y_m, sigma_m
        )

    total_w_side = 0.0
    if active_side_flow > 0.0:
        total_w_side = _fill_gaussian_weights_serial(
            side_weights_buf, x_m, y_m, wafer_mask, side_nozzle_x_m, side_nozzle_y_m, sigma_m
        )

    wave_max = 0.0
    diff_max = 0.0
    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            w_ij = weights_buf[i, j] if has_jet else 0.0
            w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
            wave, diff = _cell_wave_diff(
                hij,
                mobility[i, j],
                omega2,
                lg,
                x_m[i, j],
                y_m[i, j],
                half_dx,
                has_jet,
                eff_jet_scale,
                nozzle_x_m,
                nozzle_y_m,
                w_ij,
                has_side_jet,
                eff_side_jet_scale,
                side_nozzle_x_m,
                side_nozzle_y_m,
                w_side_ij,
            )
            if wave > wave_max:
                wave_max = wave
            if diff > diff_max:
                diff_max = diff

    injected_total = 0.0
    spun_off_total = 0.0
    evap_total = 0.0
    substeps = 0

    remaining_dt = dt_total
    while remaining_dt > 1.0e-12:
        rate_max = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
        if rate_max > 0.0:
            dt_sub = min(remaining_dt, max(_MIN_CFL_DT_S, cfl_max / rate_max))
        elif any_flow:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if any_flow:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_delta, spun_delta, use_main, use_side, dh_main_factor, dh_side_factor = (
                _dual_injection_factors(
                    active_flow, active_side_flow, total_w, total_w_side, dt_sub, cell_area
                )
            )
            injected_total += inj_delta
            spun_off_total += spun_delta
            if use_main or use_side:
                wave_max = 0.0
                diff_max = 0.0
                for i in range(n):
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j] if use_main else 0.0
                        w_side = side_weights_buf[i, j] if use_side else 0.0
                        hij = h[i, j]
                        dh = (dh_main_factor * w if w > 0.0 else 0.0) + (
                            dh_side_factor * w_side if w_side > 0.0 else 0.0
                        )
                        if dh > 0.0:
                            h_next = hij + dh
                            c_val = (hij * c[i, j] + dh * inlet_activity) / h_next
                            if c_val < 0.0:
                                c_val = 0.0
                            h[i, j] = h_next
                            c[i, j] = c_val
                            hij = h_next
                        if hij > _DRY_EPS_M:
                            wave, diff = _cell_wave_diff(
                                hij,
                                mobility[i, j],
                                omega2,
                                lg,
                                x_m[i, j],
                                y_m[i, j],
                                half_dx,
                                has_jet,
                                eff_jet_scale,
                                nozzle_x_m,
                                nozzle_y_m,
                                w if has_jet else 0.0,
                                has_side_jet,
                                eff_side_jet_scale,
                                side_nozzle_x_m,
                                side_nozzle_y_m,
                                w_side if has_side_jet else 0.0,
                            )
                            if wave > wave_max:
                                wave_max = wave
                            if diff > diff_max:
                                diff_max = diff

        h_cur = h
        c_cur = c
        h_nxt = h_buf
        c_nxt = c_buf
        swapped = False

        flux_rem = dt_sub
        while flux_rem > 1.0e-12:
            rate_post = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
            if rate_post > 0.0:
                dt_flux = min(flux_rem, max(_MIN_CFL_DT_S, cfl_max / rate_post))
            else:
                dt_flux = flux_rem

            dt_over_dx = dt_flux * inv_dx
            dt_ax_over_dx = dt_over_dx * _AXIAL_STENCIL_WEIGHT
            dt_diag_over_dx = dt_over_dx * _DIAG_DIV_WEIGHT
            inv_d_diag = inv_dx * _INV_SQRT2
            evap_max = eff_evap_m_s * dt_flux
            age_decay = math.exp(-dt_flux / tau_chem_s) if tau_chem_s > 0.0 else 0.0

            for i in range(n):
                for j in range(n):
                    if wafer_mask[i, j]:
                        hij = h_cur[i, j]
                        h_nxt[i, j] = hij
                        c_nxt[i, j] = hij * c_cur[i, j]
                    else:
                        h_nxt[i, j] = 0.0
                        c_nxt[i, j] = 0.0

            # Horizontal faces (computed once per interior face)
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    cij = c_cur[i, j]
                    mob_ij = mobility[i, j]
                    x_ij = x_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if j == 0 or not wafer_mask[i, j - 1]:
                        x_w = x_ij - half_dx
                        a_w = _face_accel(omega2, x_w, has_jet, eff_jet_scale, nozzle_x_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_x_m, w_side_ij)
                        fw, fcw, spill_w = _rim_outflow_flux(
                            hij, cij, a_w, -1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_ax_over_dx * fw
                        c_nxt[i, j] -= dt_ax_over_dx * fcw
                        spun_off_total += _AXIAL_STENCIL_WEIGHT * spill_w

                    x_e = x_ij + half_dx
                    if j + 1 < n and wafer_mask[i, j + 1]:
                        h_r = h_cur[i, j + 1]
                        h_ll = h_cur[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
                        h_rr = h_cur[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h_r
                        w_e = 0.5 * (w_ij + weights_buf[i, j + 1]) if has_jet else 0.0
                        w_side_e = 0.5 * (w_side_ij + side_weights_buf[i, j + 1]) if has_side_jet else 0.0
                        a_e = _face_accel(omega2, x_e, has_jet, eff_jet_scale, nozzle_x_m, w_e, has_side_jet, eff_side_jet_scale, side_nozzle_x_m, w_side_e)
                        mob_e = 0.5 * (mob_ij + mobility[i, j + 1])
                        fe, fce = _interior_face_flux(
                            h_ll, hij, h_r, h_rr, cij, c_cur[i, j + 1], a_e, mob_e, lg, inv_dx
                        )
                        df = dt_ax_over_dx * fe
                        dfc = dt_ax_over_dx * fce
                        h_nxt[i, j] -= df
                        h_nxt[i, j + 1] += df
                        c_nxt[i, j] -= dfc
                        c_nxt[i, j + 1] += dfc
                    else:
                        a_e = _face_accel(omega2, x_e, has_jet, eff_jet_scale, nozzle_x_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_x_m, w_side_ij)
                        fe, fce, spill_e = _rim_outflow_flux(
                            hij, cij, a_e, 1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_ax_over_dx * fe
                        c_nxt[i, j] -= dt_ax_over_dx * fce
                        spun_off_total += _AXIAL_STENCIL_WEIGHT * spill_e

            # Vertical faces (computed once per interior face)
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    cij = c_cur[i, j]
                    mob_ij = mobility[i, j]
                    y_ij = y_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if i == 0 or not wafer_mask[i - 1, j]:
                        y_s = y_ij - half_dx
                        a_s = _face_accel(omega2, y_s, has_jet, eff_jet_scale, nozzle_y_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_y_m, w_side_ij)
                        fs, fcs, spill_s = _rim_outflow_flux(
                            hij, cij, a_s, -1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_ax_over_dx * fs
                        c_nxt[i, j] -= dt_ax_over_dx * fcs
                        spun_off_total += _AXIAL_STENCIL_WEIGHT * spill_s

                    y_n = y_ij + half_dx
                    if i + 1 < n and wafer_mask[i + 1, j]:
                        h_u = h_cur[i + 1, j]
                        h_ll = h_cur[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
                        h_rr = h_cur[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h_u
                        w_n = 0.5 * (w_ij + weights_buf[i + 1, j]) if has_jet else 0.0
                        w_side_n = 0.5 * (w_side_ij + side_weights_buf[i + 1, j]) if has_side_jet else 0.0
                        a_n = _face_accel(omega2, y_n, has_jet, eff_jet_scale, nozzle_y_m, w_n, has_side_jet, eff_side_jet_scale, side_nozzle_y_m, w_side_n)
                        mob_n = 0.5 * (mob_ij + mobility[i + 1, j])
                        fn, fcn = _interior_face_flux(
                            h_ll, hij, h_u, h_rr, cij, c_cur[i + 1, j], a_n, mob_n, lg, inv_dx
                        )
                        df = dt_ax_over_dx * fn
                        dfc = dt_ax_over_dx * fcn
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j] += df
                        c_nxt[i, j] -= dfc
                        c_nxt[i + 1, j] += dfc
                    else:
                        a_n = _face_accel(omega2, y_n, has_jet, eff_jet_scale, nozzle_y_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_y_m, w_side_ij)
                        fn, fcn, spill_n = _rim_outflow_flux(
                            hij, cij, a_n, 1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_ax_over_dx * fn
                        c_nxt[i, j] -= dt_ax_over_dx * fcn
                        spun_off_total += _AXIAL_STENCIL_WEIGHT * spill_n

            # Diagonal NE/SW faces (computed once per interior face)
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    cij = c_cur[i, j]
                    mob_ij = mobility[i, j]
                    x_ij = x_m[i, j]
                    y_ij = y_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if i == 0 or j == 0 or not wafer_mask[i - 1, j - 1]:
                        a_sw = _diag_face_accel(
                            omega2, x_ij - half_dx, y_ij - half_dx, 1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        fsw, fcsw, spill_sw = _rim_outflow_flux(
                            hij, cij, a_sw, -1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_diag_over_dx * fsw
                        c_nxt[i, j] -= dt_diag_over_dx * fcsw
                        spun_off_total += _DIAG_DIV_WEIGHT * spill_sw

                    x_ne = x_ij + half_dx
                    y_ne = y_ij + half_dx
                    if i + 1 < n and j + 1 < n and wafer_mask[i + 1, j + 1]:
                        h_ne = h_cur[i + 1, j + 1]
                        h_ll = h_cur[i - 1, j - 1] if (i - 1 >= 0 and j - 1 >= 0 and wafer_mask[i - 1, j - 1]) else hij
                        h_rr = h_cur[i + 2, j + 2] if (i + 2 < n and j + 2 < n and wafer_mask[i + 2, j + 2]) else h_ne
                        w_ne = 0.5 * (w_ij + weights_buf[i + 1, j + 1]) if has_jet else 0.0
                        w_side_ne = 0.5 * (w_side_ij + side_weights_buf[i + 1, j + 1]) if has_side_jet else 0.0
                        a_ne = _diag_face_accel(
                            omega2, x_ne, y_ne, 1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ne,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ne
                        )
                        mob_ne = 0.5 * (mob_ij + mobility[i + 1, j + 1])
                        fne, fcne = _interior_face_flux(
                            h_ll, hij, h_ne, h_rr, cij, c_cur[i + 1, j + 1], a_ne, mob_ne, lg, inv_d_diag
                        )
                        df = dt_diag_over_dx * fne
                        dfc = dt_diag_over_dx * fcne
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j + 1] += df
                        c_nxt[i, j] -= dfc
                        c_nxt[i + 1, j + 1] += dfc
                    else:
                        a_ne = _diag_face_accel(
                            omega2, x_ne, y_ne, 1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        fne, fcne, spill_ne = _rim_outflow_flux(
                            hij, cij, a_ne, 1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_diag_over_dx * fne
                        c_nxt[i, j] -= dt_diag_over_dx * fcne
                        spun_off_total += _DIAG_DIV_WEIGHT * spill_ne

            # Diagonal NW/SE faces (computed once per interior face)
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    cij = c_cur[i, j]
                    mob_ij = mobility[i, j]
                    x_ij = x_m[i, j]
                    y_ij = y_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if i == 0 or j + 1 >= n or not wafer_mask[i - 1, j + 1]:
                        a_se = _diag_face_accel(
                            omega2, x_ij + half_dx, y_ij - half_dx, -1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        fse, fcse, spill_se = _rim_outflow_flux(
                            hij, cij, a_se, -1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_diag_over_dx * fse
                        c_nxt[i, j] -= dt_diag_over_dx * fcse
                        spun_off_total += _DIAG_DIV_WEIGHT * spill_se

                    x_nw = x_ij - half_dx
                    y_nw = y_ij + half_dx
                    if i + 1 < n and j - 1 >= 0 and wafer_mask[i + 1, j - 1]:
                        h_nw = h_cur[i + 1, j - 1]
                        h_ll = h_cur[i - 1, j + 1] if (i - 1 >= 0 and j + 1 < n and wafer_mask[i - 1, j + 1]) else hij
                        h_rr = h_cur[i + 2, j - 2] if (i + 2 < n and j - 2 >= 0 and wafer_mask[i + 2, j - 2]) else h_nw
                        w_nw = 0.5 * (w_ij + weights_buf[i + 1, j - 1]) if has_jet else 0.0
                        w_side_nw = 0.5 * (w_side_ij + side_weights_buf[i + 1, j - 1]) if has_side_jet else 0.0
                        a_nw = _diag_face_accel(
                            omega2, x_nw, y_nw, -1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_nw,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_nw
                        )
                        mob_nw = 0.5 * (mob_ij + mobility[i + 1, j - 1])
                        fnw, fcnw = _interior_face_flux(
                            h_ll, hij, h_nw, h_rr, cij, c_cur[i + 1, j - 1], a_nw, mob_nw, lg, inv_d_diag
                        )
                        df = dt_diag_over_dx * fnw
                        dfc = dt_diag_over_dx * fcnw
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j - 1] += df
                        c_nxt[i, j] -= dfc
                        c_nxt[i + 1, j - 1] += dfc
                    else:
                        a_nw = _diag_face_accel(
                            omega2, x_nw, y_nw, -1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        fnw, fcnw, spill_nw = _rim_outflow_flux(
                            hij, cij, a_nw, 1.0, mob_ij, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_diag_over_dx * fnw
                        c_nxt[i, j] -= dt_diag_over_dx * fcnw
                        spun_off_total += _DIAG_DIV_WEIGHT * spill_nw

            # Finalize evap, chemistry aging, and next CFL rates
            wave_max = 0.0
            diff_max = 0.0
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    h_post = h_nxt[i, j]
                    if h_post < 0.0:
                        h_post = 0.0
                    dh_evap = evap_max if evap_max < h_post else h_post
                    h_final = h_post - dh_evap
                    evap_total += dh_evap * cell_area
                    h_nxt[i, j] = h_final

                    if h_final > _DRY_EPS_M and h_post > _DRY_EPS_M:
                        c_aged = (c_nxt[i, j] / h_post) * age_decay
                        if c_aged < 0.0:
                            c_aged = 0.0
                        c_nxt[i, j] = c_aged
                    else:
                        c_nxt[i, j] = 0.0

                    if h_final > _DRY_EPS_M:
                        w_ij = weights_buf[i, j] if has_jet else 0.0
                        w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
                        wave, diff = _cell_wave_diff(
                            h_final,
                            mobility[i, j],
                            omega2,
                            lg,
                            x_m[i, j],
                            y_m[i, j],
                            half_dx,
                            has_jet,
                            eff_jet_scale,
                            nozzle_x_m,
                            nozzle_y_m,
                            w_ij,
                            has_side_jet,
                            eff_side_jet_scale,
                            side_nozzle_x_m,
                            side_nozzle_y_m,
                            w_side_ij,
                        )
                        if wave > wave_max:
                            wave_max = wave
                        if diff > diff_max:
                            diff_max = diff

            h_cur, h_nxt = h_nxt, h_cur
            c_cur, c_nxt = c_nxt, c_cur
            swapped = not swapped
            substeps += 1
            flux_rem -= dt_flux

        if swapped:
            for i in range(n):
                for j in range(n):
                    h[i, j] = h_cur[i, j]
                    c[i, j] = c_cur[i, j]

        remaining_dt -= dt_sub

    return injected_total, spun_off_total, evap_total, substeps


@njit(cache=_NUMBA_CACHE, nogil=True)  # type: ignore[untyped-decorator]
def _advance_film_h_only_cfl_kernel_serial(
    h: NDArray[np.float64],
    h_buf: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    side_weights_buf: NDArray[np.float64],
    mobility: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
    jet_accel_scale: float,
    active_side_flow: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
    side_jet_accel_scale: float = 0.0,
) -> tuple[float, float, float, int]:
    """Height-only face-based serial Numba CFL kernel for fast preview (identical h physics)."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    half_dx = 0.5 * dx
    omega2 = omega * omega
    lg = leveling_coeff * g_eff
    has_jet = (active_flow > 0.0) and (jet_accel_scale > 0.0)
    has_side_jet = (active_side_flow > 0.0) and (side_jet_accel_scale > 0.0)
    any_flow = (active_flow > 0.0) or (active_side_flow > 0.0)
    eff_jet_scale = jet_accel_scale if has_jet else 0.0
    eff_side_jet_scale = side_jet_accel_scale if has_side_jet else 0.0

    total_w = 0.0
    if active_flow > 0.0:
        total_w = _fill_gaussian_weights_serial(
            weights_buf, x_m, y_m, wafer_mask, nozzle_x_m, nozzle_y_m, sigma_m
        )

    total_w_side = 0.0
    if active_side_flow > 0.0:
        total_w_side = _fill_gaussian_weights_serial(
            side_weights_buf, x_m, y_m, wafer_mask, side_nozzle_x_m, side_nozzle_y_m, sigma_m
        )

    wave_max = 0.0
    diff_max = 0.0
    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            w_ij = weights_buf[i, j] if has_jet else 0.0
            w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
            wave, diff = _cell_wave_diff(
                hij,
                mobility[i, j],
                omega2,
                lg,
                x_m[i, j],
                y_m[i, j],
                half_dx,
                has_jet,
                eff_jet_scale,
                nozzle_x_m,
                nozzle_y_m,
                w_ij,
                has_side_jet,
                eff_side_jet_scale,
                side_nozzle_x_m,
                side_nozzle_y_m,
                w_side_ij,
            )
            if wave > wave_max:
                wave_max = wave
            if diff > diff_max:
                diff_max = diff

    injected_total = 0.0
    spun_off_total = 0.0
    evap_total = 0.0
    substeps = 0

    remaining_dt = dt_total
    while remaining_dt > 1.0e-12:
        rate_max = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
        if rate_max > 0.0:
            dt_sub = min(remaining_dt, max(_MIN_CFL_DT_S, cfl_max / rate_max))
        elif any_flow:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if any_flow:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_delta, spun_delta, use_main, use_side, dh_main_factor, dh_side_factor = (
                _dual_injection_factors(
                    active_flow, active_side_flow, total_w, total_w_side, dt_sub, cell_area
                )
            )
            injected_total += inj_delta
            spun_off_total += spun_delta
            if use_main or use_side:
                wave_max = 0.0
                diff_max = 0.0
                for i in range(n):
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j] if use_main else 0.0
                        w_side = side_weights_buf[i, j] if use_side else 0.0
                        hij = h[i, j]
                        dh = (dh_main_factor * w if w > 0.0 else 0.0) + (
                            dh_side_factor * w_side if w_side > 0.0 else 0.0
                        )
                        if dh > 0.0:
                            hij += dh
                            h[i, j] = hij
                        if hij > _DRY_EPS_M:
                            wave, diff = _cell_wave_diff(
                                hij,
                                mobility[i, j],
                                omega2,
                                lg,
                                x_m[i, j],
                                y_m[i, j],
                                half_dx,
                                has_jet,
                                eff_jet_scale,
                                nozzle_x_m,
                                nozzle_y_m,
                                w if has_jet else 0.0,
                                has_side_jet,
                                eff_side_jet_scale,
                                side_nozzle_x_m,
                                side_nozzle_y_m,
                                w_side if has_side_jet else 0.0,
                            )
                            if wave > wave_max:
                                wave_max = wave
                            if diff > diff_max:
                                diff_max = diff

        h_cur = h
        h_nxt = h_buf
        swapped = False

        flux_rem = dt_sub
        while flux_rem > 1.0e-12:
            rate_post = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
            if rate_post > 0.0:
                dt_flux = min(flux_rem, max(_MIN_CFL_DT_S, cfl_max / rate_post))
            else:
                dt_flux = flux_rem

            dt_over_dx = dt_flux * inv_dx
            dt_ax_over_dx = dt_over_dx * _AXIAL_STENCIL_WEIGHT
            dt_diag_over_dx = dt_over_dx * _DIAG_DIV_WEIGHT
            inv_d_diag = inv_dx * _INV_SQRT2
            evap_max = eff_evap_m_s * dt_flux

            for i in range(n):
                for j in range(n):
                    h_nxt[i, j] = h_cur[i, j] if wafer_mask[i, j] else 0.0

            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    mob_ij = mobility[i, j]
                    x_ij = x_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if j == 0 or not wafer_mask[i, j - 1]:
                        x_w = x_ij - half_dx
                        a_w = _face_accel(omega2, x_w, has_jet, eff_jet_scale, nozzle_x_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_x_m, w_side_ij)
                        q_w = -mob_ij * a_w * (hij * hij * hij)
                        if q_w > 0.0:
                            h_nxt[i, j] -= dt_ax_over_dx * q_w
                            spun_off_total += _AXIAL_STENCIL_WEIGHT * q_w * dx * dt_flux

                    x_e = x_ij + half_dx
                    if j + 1 < n and wafer_mask[i, j + 1]:
                        h_r = h_cur[i, j + 1]
                        h_ll = h_cur[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
                        h_rr = h_cur[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h_r
                        w_e = 0.5 * (w_ij + weights_buf[i, j + 1]) if has_jet else 0.0
                        w_side_e = 0.5 * (w_side_ij + side_weights_buf[i, j + 1]) if has_side_jet else 0.0
                        a_e = _face_accel(omega2, x_e, has_jet, eff_jet_scale, nozzle_x_m, w_e, has_side_jet, eff_side_jet_scale, side_nozzle_x_m, w_side_e)
                        mob_e = 0.5 * (mob_ij + mobility[i, j + 1])
                        fe = _interior_face_h_flux(
                            h_ll, hij, h_r, h_rr, a_e, mob_e, lg, inv_dx
                        )
                        df = dt_ax_over_dx * fe
                        h_nxt[i, j] -= df
                        h_nxt[i, j + 1] += df
                    else:
                        a_e = _face_accel(omega2, x_e, has_jet, eff_jet_scale, nozzle_x_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_x_m, w_side_ij)
                        q_e = mob_ij * a_e * (hij * hij * hij)
                        if q_e > 0.0:
                            h_nxt[i, j] -= dt_ax_over_dx * q_e
                            spun_off_total += _AXIAL_STENCIL_WEIGHT * q_e * dx * dt_flux

            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    mob_ij = mobility[i, j]
                    y_ij = y_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if i == 0 or not wafer_mask[i - 1, j]:
                        y_s = y_ij - half_dx
                        a_s = _face_accel(omega2, y_s, has_jet, eff_jet_scale, nozzle_y_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_y_m, w_side_ij)
                        q_s = -mob_ij * a_s * (hij * hij * hij)
                        if q_s > 0.0:
                            h_nxt[i, j] -= dt_ax_over_dx * q_s
                            spun_off_total += _AXIAL_STENCIL_WEIGHT * q_s * dx * dt_flux

                    y_n = y_ij + half_dx
                    if i + 1 < n and wafer_mask[i + 1, j]:
                        h_u = h_cur[i + 1, j]
                        h_ll = h_cur[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
                        h_rr = h_cur[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h_u
                        w_n = 0.5 * (w_ij + weights_buf[i + 1, j]) if has_jet else 0.0
                        w_side_n = 0.5 * (w_side_ij + side_weights_buf[i + 1, j]) if has_side_jet else 0.0
                        a_n = _face_accel(omega2, y_n, has_jet, eff_jet_scale, nozzle_y_m, w_n, has_side_jet, eff_side_jet_scale, side_nozzle_y_m, w_side_n)
                        mob_n = 0.5 * (mob_ij + mobility[i + 1, j])
                        fn = _interior_face_h_flux(
                            h_ll, hij, h_u, h_rr, a_n, mob_n, lg, inv_dx
                        )
                        df = dt_ax_over_dx * fn
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j] += df
                    else:
                        a_n = _face_accel(omega2, y_n, has_jet, eff_jet_scale, nozzle_y_m, w_ij, has_side_jet, eff_side_jet_scale, side_nozzle_y_m, w_side_ij)
                        q_n = mob_ij * a_n * (hij * hij * hij)
                        if q_n > 0.0:
                            h_nxt[i, j] -= dt_ax_over_dx * q_n
                            spun_off_total += _AXIAL_STENCIL_WEIGHT * q_n * dx * dt_flux

            # Diagonal NE/SW faces
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    mob_ij = mobility[i, j]
                    x_ij = x_m[i, j]
                    y_ij = y_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if i == 0 or j == 0 or not wafer_mask[i - 1, j - 1]:
                        a_sw = _diag_face_accel(
                            omega2, x_ij - half_dx, y_ij - half_dx, 1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        q_sw = -mob_ij * a_sw * (hij * hij * hij)
                        if q_sw > 0.0:
                            h_nxt[i, j] -= dt_diag_over_dx * q_sw
                            spun_off_total += _DIAG_DIV_WEIGHT * q_sw * dx * dt_flux

                    x_ne = x_ij + half_dx
                    y_ne = y_ij + half_dx
                    if i + 1 < n and j + 1 < n and wafer_mask[i + 1, j + 1]:
                        h_ne = h_cur[i + 1, j + 1]
                        h_ll = h_cur[i - 1, j - 1] if (i - 1 >= 0 and j - 1 >= 0 and wafer_mask[i - 1, j - 1]) else hij
                        h_rr = h_cur[i + 2, j + 2] if (i + 2 < n and j + 2 < n and wafer_mask[i + 2, j + 2]) else h_ne
                        w_ne = 0.5 * (w_ij + weights_buf[i + 1, j + 1]) if has_jet else 0.0
                        w_side_ne = 0.5 * (w_side_ij + side_weights_buf[i + 1, j + 1]) if has_side_jet else 0.0
                        a_ne = _diag_face_accel(
                            omega2, x_ne, y_ne, 1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ne,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ne
                        )
                        mob_ne = 0.5 * (mob_ij + mobility[i + 1, j + 1])
                        fne = _interior_face_h_flux(
                            h_ll, hij, h_ne, h_rr, a_ne, mob_ne, lg, inv_d_diag
                        )
                        df = dt_diag_over_dx * fne
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j + 1] += df
                    else:
                        a_ne = _diag_face_accel(
                            omega2, x_ne, y_ne, 1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        q_ne = mob_ij * a_ne * (hij * hij * hij)
                        if q_ne > 0.0:
                            h_nxt[i, j] -= dt_diag_over_dx * q_ne
                            spun_off_total += _DIAG_DIV_WEIGHT * q_ne * dx * dt_flux

            # Diagonal NW/SE faces
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    mob_ij = mobility[i, j]
                    x_ij = x_m[i, j]
                    y_ij = y_m[i, j]
                    w_ij = weights_buf[i, j] if has_jet else 0.0
                    w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0

                    if i == 0 or j + 1 >= n or not wafer_mask[i - 1, j + 1]:
                        a_se = _diag_face_accel(
                            omega2, x_ij + half_dx, y_ij - half_dx, -1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        q_se = -mob_ij * a_se * (hij * hij * hij)
                        if q_se > 0.0:
                            h_nxt[i, j] -= dt_diag_over_dx * q_se
                            spun_off_total += _DIAG_DIV_WEIGHT * q_se * dx * dt_flux

                    x_nw = x_ij - half_dx
                    y_nw = y_ij + half_dx
                    if i + 1 < n and j - 1 >= 0 and wafer_mask[i + 1, j - 1]:
                        h_nw = h_cur[i + 1, j - 1]
                        h_ll = h_cur[i - 1, j + 1] if (i - 1 >= 0 and j + 1 < n and wafer_mask[i - 1, j + 1]) else hij
                        h_rr = h_cur[i + 2, j - 2] if (i + 2 < n and j - 2 >= 0 and wafer_mask[i + 2, j - 2]) else h_nw
                        w_nw = 0.5 * (w_ij + weights_buf[i + 1, j - 1]) if has_jet else 0.0
                        w_side_nw = 0.5 * (w_side_ij + side_weights_buf[i + 1, j - 1]) if has_side_jet else 0.0
                        a_nw = _diag_face_accel(
                            omega2, x_nw, y_nw, -1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_nw,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_nw
                        )
                        mob_nw = 0.5 * (mob_ij + mobility[i + 1, j - 1])
                        fnw = _interior_face_h_flux(
                            h_ll, hij, h_nw, h_rr, a_nw, mob_nw, lg, inv_d_diag
                        )
                        df = dt_diag_over_dx * fnw
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j - 1] += df
                    else:
                        a_nw = _diag_face_accel(
                            omega2, x_nw, y_nw, -1.0, 1.0,
                            has_jet, eff_jet_scale, nozzle_x_m, nozzle_y_m, w_ij,
                            has_side_jet, eff_side_jet_scale, side_nozzle_x_m, side_nozzle_y_m, w_side_ij
                        )
                        q_nw = mob_ij * a_nw * (hij * hij * hij)
                        if q_nw > 0.0:
                            h_nxt[i, j] -= dt_diag_over_dx * q_nw
                            spun_off_total += _DIAG_DIV_WEIGHT * q_nw * dx * dt_flux

            wave_max = 0.0
            diff_max = 0.0
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    h_post = h_nxt[i, j]
                    if h_post < 0.0:
                        h_post = 0.0
                    dh_evap = evap_max if evap_max < h_post else h_post
                    h_final = h_post - dh_evap
                    evap_total += dh_evap * cell_area
                    h_nxt[i, j] = h_final

                    if h_final > _DRY_EPS_M:
                        w_ij = weights_buf[i, j] if has_jet else 0.0
                        w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
                        wave, diff = _cell_wave_diff(
                            h_final,
                            mobility[i, j],
                            omega2,
                            lg,
                            x_m[i, j],
                            y_m[i, j],
                            half_dx,
                            has_jet,
                            eff_jet_scale,
                            nozzle_x_m,
                            nozzle_y_m,
                            w_ij,
                            has_side_jet,
                            eff_side_jet_scale,
                            side_nozzle_x_m,
                            side_nozzle_y_m,
                            w_side_ij,
                        )
                        if wave > wave_max:
                            wave_max = wave
                        if diff > diff_max:
                            diff_max = diff

            h_cur, h_nxt = h_nxt, h_cur
            swapped = not swapped
            substeps += 1
            flux_rem -= dt_flux

        if swapped:
            for i in range(n):
                for j in range(n):
                    h[i, j] = h_cur[i, j]

        remaining_dt -= dt_sub

    return injected_total, spun_off_total, evap_total, substeps


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _advance_film_h_only_cfl_kernel(
    h: NDArray[np.float64],
    h_buf: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    side_weights_buf: NDArray[np.float64],
    mobility: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
    jet_accel_scale: float,
    active_side_flow: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
    side_jet_accel_scale: float = 0.0,
) -> tuple[float, float, float, int]:
    """Advance height-only thin-film PDE by dt_total in parallel Numba with adaptive CFL."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    half_dx = 0.5 * dx
    omega2 = omega * omega
    lg = leveling_coeff * g_eff
    has_jet = (active_flow > 0.0) and (jet_accel_scale > 0.0)
    has_side_jet = (active_side_flow > 0.0) and (side_jet_accel_scale > 0.0)
    any_flow = (active_flow > 0.0) or (active_side_flow > 0.0)
    eff_jet_scale = jet_accel_scale if has_jet else 0.0
    eff_side_jet_scale = side_jet_accel_scale if has_side_jet else 0.0

    row_wave_max = np.zeros(n, dtype=np.float64)
    row_diff_max = np.zeros(n, dtype=np.float64)
    row_spun_off = np.zeros(n, dtype=np.float64)
    row_evap = np.zeros(n, dtype=np.float64)
    row_w_sums = np.zeros(n, dtype=np.float64)

    total_w = 0.0
    if active_flow > 0.0:
        total_w = _fill_gaussian_weights_parallel(
            weights_buf, row_w_sums, x_m, y_m, wafer_mask, nozzle_x_m, nozzle_y_m, sigma_m
        )

    total_w_side = 0.0
    if active_side_flow > 0.0:
        total_w_side = _fill_gaussian_weights_parallel(
            side_weights_buf,
            row_w_sums,
            x_m,
            y_m,
            wafer_mask,
            side_nozzle_x_m,
            side_nozzle_y_m,
            sigma_m,
        )

    for i in prange(n):
        w_row = 0.0
        d_row = 0.0
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            w_ij = weights_buf[i, j] if has_jet else 0.0
            w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
            wave, diff = _cell_wave_diff(
                hij,
                mobility[i, j],
                omega2,
                lg,
                x_m[i, j],
                y_m[i, j],
                half_dx,
                has_jet,
                eff_jet_scale,
                nozzle_x_m,
                nozzle_y_m,
                w_ij,
                has_side_jet,
                eff_side_jet_scale,
                side_nozzle_x_m,
                side_nozzle_y_m,
                w_side_ij,
            )
            if wave > w_row:
                w_row = wave
            if diff > d_row:
                d_row = diff
        row_wave_max[i] = w_row
        row_diff_max[i] = d_row

    wave_max = 0.0
    diff_max = 0.0
    for i in range(n):
        if row_wave_max[i] > wave_max:
            wave_max = row_wave_max[i]
        if row_diff_max[i] > diff_max:
            diff_max = row_diff_max[i]

    injected_total = 0.0
    spun_off_total = 0.0
    evap_total = 0.0
    substeps = 0

    remaining_dt = dt_total
    while remaining_dt > 1.0e-12:
        rate_max = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
        if rate_max > 0.0:
            dt_sub = min(remaining_dt, max(_MIN_CFL_DT_S, cfl_max / rate_max))
        elif any_flow:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if any_flow:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_delta, spun_delta, use_main, use_side, dh_main_factor, dh_side_factor = (
                _dual_injection_factors(
                    active_flow, active_side_flow, total_w, total_w_side, dt_sub, cell_area
                )
            )
            injected_total += inj_delta
            spun_off_total += spun_delta
            if use_main or use_side:
                for i in prange(n):
                    w_row = 0.0
                    d_row = 0.0
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j] if use_main else 0.0
                        w_side = side_weights_buf[i, j] if use_side else 0.0
                        hij = h[i, j]
                        dh = (dh_main_factor * w if w > 0.0 else 0.0) + (
                            dh_side_factor * w_side if w_side > 0.0 else 0.0
                        )
                        if dh > 0.0:
                            hij += dh
                            h[i, j] = hij
                        if hij > _DRY_EPS_M:
                            wave, diff = _cell_wave_diff(
                                hij,
                                mobility[i, j],
                                omega2,
                                lg,
                                x_m[i, j],
                                y_m[i, j],
                                half_dx,
                                has_jet,
                                eff_jet_scale,
                                nozzle_x_m,
                                nozzle_y_m,
                                w if has_jet else 0.0,
                                has_side_jet,
                                eff_side_jet_scale,
                                side_nozzle_x_m,
                                side_nozzle_y_m,
                                w_side if has_side_jet else 0.0,
                            )
                            if wave > w_row:
                                w_row = wave
                            if diff > d_row:
                                d_row = diff
                    row_wave_max[i] = w_row
                    row_diff_max[i] = d_row

                wave_max = 0.0
                diff_max = 0.0
                for i in range(n):
                    if row_wave_max[i] > wave_max:
                        wave_max = row_wave_max[i]
                    if row_diff_max[i] > diff_max:
                        diff_max = row_diff_max[i]

        h_cur = h
        h_nxt = h_buf
        swapped = False

        flux_rem = dt_sub
        while flux_rem > 1.0e-12:
            rate_post = (wave_max * inv_dx) + (4.0 * diff_max * inv_dx * inv_dx)
            if rate_post > 0.0:
                dt_flux = min(flux_rem, max(_MIN_CFL_DT_S, cfl_max / rate_post))
            else:
                dt_flux = flux_rem

            dt_over_dx = dt_flux * inv_dx
            evap_max = eff_evap_m_s * dt_flux

            for i in prange(n):
                spun_i = 0.0
                evap_i = 0.0
                w_row = 0.0
                d_row = 0.0
                for j in range(n):
                    if not wafer_mask[i, j]:
                        h_nxt[i, j] = 0.0
                        continue

                    hij = h_cur[i, j]
                    net_flux, spill_ij = _cell_h_flux_balance(
                        h_cur,
                        mobility,
                        weights_buf,
                        side_weights_buf,
                        x_m,
                        y_m,
                        wafer_mask,
                        i,
                        j,
                        n,
                        dx,
                        inv_dx,
                        omega2,
                        lg,
                        eff_jet_scale,
                        nozzle_x_m,
                        nozzle_y_m,
                        eff_side_jet_scale,
                        side_nozzle_x_m,
                        side_nozzle_y_m,
                        dt_flux,
                    )
                    spun_i += spill_ij

                    h_post = hij - dt_over_dx * net_flux
                    if h_post < 0.0:
                        h_post = 0.0

                    dh_evap = evap_max if evap_max < h_post else h_post
                    h_final = h_post - dh_evap
                    evap_i += dh_evap * cell_area
                    h_nxt[i, j] = h_final

                    if h_final > _DRY_EPS_M:
                        w_ij = weights_buf[i, j] if has_jet else 0.0
                        w_side_ij = side_weights_buf[i, j] if has_side_jet else 0.0
                        wave, diff = _cell_wave_diff(
                            h_final,
                            mobility[i, j],
                            omega2,
                            lg,
                            x_m[i, j],
                            y_m[i, j],
                            half_dx,
                            has_jet,
                            eff_jet_scale,
                            nozzle_x_m,
                            nozzle_y_m,
                            w_ij,
                            has_side_jet,
                            eff_side_jet_scale,
                            side_nozzle_x_m,
                            side_nozzle_y_m,
                            w_side_ij,
                        )
                        if wave > w_row:
                            w_row = wave
                        if diff > d_row:
                            d_row = diff

                row_spun_off[i] = spun_i
                row_evap[i] = evap_i
                row_wave_max[i] = w_row
                row_diff_max[i] = d_row

            wave_max = 0.0
            diff_max = 0.0
            for i in range(n):
                spun_off_total += row_spun_off[i]
                evap_total += row_evap[i]
                if row_wave_max[i] > wave_max:
                    wave_max = row_wave_max[i]
                if row_diff_max[i] > diff_max:
                    diff_max = row_diff_max[i]

            h_cur, h_nxt = h_nxt, h_cur
            swapped = not swapped
            substeps += 1
            flux_rem -= dt_flux

        if swapped:
            for i in prange(n):
                for j in range(n):
                    h[i, j] = h_cur[i, j]

        remaining_dt -= dt_sub

    return injected_total, spun_off_total, evap_total, substeps


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _compute_derived_fields_kernel(
    h: NDArray[np.float64],
    ux: NDArray[np.float64],
    uy: NDArray[np.float64],
    tau_w: NDArray[np.float64],
    mobility: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    rho: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
) -> None:
    n = h.shape[0]
    inv_2dx = 1.0 / (2.0 * dx)
    inv_dx = 1.0 / dx
    omega2 = omega * omega
    lg = leveling_coeff * g_eff

    for i in prange(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                ux[i, j] = 0.0
                uy[i, j] = 0.0
                tau_w[i, j] = 0.0
                continue

            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                ux[i, j] = 0.0
                uy[i, j] = 0.0
                tau_w[i, j] = 0.0
                continue

            has_e = (j + 1 < n) and wafer_mask[i, j + 1]
            has_w = (j - 1 >= 0) and wafer_mask[i, j - 1]
            if has_e and has_w:
                dh_dx = (h[i, j + 1] - h[i, j - 1]) * inv_2dx
            elif has_e:
                dh_dx = (h[i, j + 1] - hij) * inv_dx
            elif has_w:
                dh_dx = (hij - h[i, j - 1]) * inv_dx
            else:
                dh_dx = 0.0

            has_n = (i + 1 < n) and wafer_mask[i + 1, j]
            has_s = (i - 1 >= 0) and wafer_mask[i - 1, j]
            if has_n and has_s:
                dh_dy = (h[i + 1, j] - h[i - 1, j]) * inv_2dx
            elif has_n:
                dh_dy = (h[i + 1, j] - hij) * inv_dx
            elif has_s:
                dh_dy = (hij - h[i - 1, j]) * inv_dx
            else:
                dh_dy = 0.0

            ax = omega2 * x_m[i, j] - lg * dh_dx
            ay = omega2 * y_m[i, j] - lg * dh_dy

            vel_factor = mobility[i, j] * (hij * hij)
            ux[i, j] = vel_factor * ax
            uy[i, j] = vel_factor * ay
            tau_w[i, j] = rho * hij * math.hypot(ax, ay)


@njit(cache=_NUMBA_CACHE, nogil=True)  # type: ignore[untyped-decorator]
def _update_thermal_and_viscosity_kernel(
    h: NDArray[np.float64],
    t_film_k: NDArray[np.float64],
    mobility: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    wafer_radius_m: float,
    dt_s: float,
    rho: float,
    mu_base: float,
    b_mu: float,
    auto_temp_scaling: bool,
    t_f: float,
    t_amb: float,
    cp: float,
    v_air: float,
    omega: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    initialized: bool,
    active_side_flow: float = 0.0,
    side_nozzle_x_m: float = 0.0,
    side_nozzle_y_m: float = 0.0,
) -> None:
    """Update local film temperature T_film(x, y) and local advection mobility rho/(3*mu(T_film))."""
    n = h.shape[0]
    h_eff = _THERMAL_H0_W_M2K * (
        1.0 + _THERMAL_AIRFLOW_COEFF * v_air + _THERMAL_OMEGA_COEFF * math.sqrt(abs(omega))
    )

    has_main = active_flow > 0.0
    has_side = active_side_flow > 0.0
    any_flow = has_main or has_side
    inv_u_main = 0.0
    inv_u_side = 0.0
    delta_t_f = t_f - t_amb
    if any_flow:
        h_sum = 0.0
        n_wet = 0
        for i in range(n):
            for j in range(n):
                if wafer_mask[i, j] and h[i, j] > _DRY_EPS_M:
                    h_sum += h[i, j]
                    n_wet += 1
        h_mean = (h_sum / n_wet) if n_wet > 0 else _THERMAL_H_MEAN_FLOOR_M
        if h_mean < _THERMAL_H_MEAN_FLOOR_M:
            h_mean = _THERMAL_H_MEAN_FLOOR_M
        annulus_area = 2.0 * math.pi * wafer_radius_m * h_mean
        if has_main:
            u_main = active_flow / annulus_area
            if u_main < _THERMAL_U_CHAR_MIN_M_S:
                u_main = _THERMAL_U_CHAR_MIN_M_S
            inv_u_main = 1.0 / u_main
        if has_side:
            u_side = active_side_flow / annulus_area
            if u_side < _THERMAL_U_CHAR_MIN_M_S:
                u_side = _THERMAL_U_CHAR_MIN_M_S
            inv_u_side = 1.0 / u_side

    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                t_film_k[i, j] = t_amb
                mobility[i, j] = 0.0
                continue
            hij = h[i, j]
            if hij > _DRY_EPS_M:
                h_th = hij if hij > _THERMAL_H_MIN_M else _THERMAL_H_MIN_M
                tau_th = (rho * cp * h_th) / h_eff
                if any_flow:
                    decay = 0.0
                    if has_main:
                        d_main = math.hypot(x_m[i, j] - nozzle_x_m, y_m[i, j] - nozzle_y_m)
                        decay = math.exp(-(d_main * inv_u_main) / tau_th)
                    if has_side:
                        d_side = math.hypot(
                            x_m[i, j] - side_nozzle_x_m, y_m[i, j] - side_nozzle_y_m
                        )
                        side_decay = math.exp(-(d_side * inv_u_side) / tau_th)
                        if side_decay > decay:
                            decay = side_decay
                    t_loc = t_amb + delta_t_f * decay
                else:
                    t_cur = t_film_k[i, j] if initialized else t_f
                    if dt_s > 0.0:
                        t_loc = t_amb + (t_cur - t_amb) * math.exp(-dt_s / tau_th)
                    else:
                        t_loc = t_cur
            else:
                t_loc = t_amb
            t_film_k[i, j] = t_loc
            mobility[i, j] = _local_mobility(rho, mu_base, b_mu, auto_temp_scaling, t_loc)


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
    ) -> None:
        if initial_thickness_m < 0.0:
            raise ValueError(f"initial_thickness_m must be >= 0, got {initial_thickness_m}")
        if not (0.0 <= initial_freshness <= 1.0):
            raise ValueError(f"initial_freshness must be in [0, 1], got {initial_freshness}")

        self.grid = grid
        self.cfg_si = sim_config_si
        self.wafer_si = wafer_si
        self.environment_si = environment_si
        self.machine_si = machine_si
        self._last_fluid_si: FluidPropertiesSI | None = None
        n = grid.resolution

        self.h: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self.c: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        if initial_thickness_m > 0.0:
            self.h[grid.wafer_mask] = float(initial_thickness_m)
            self.c[grid.wafer_mask] = float(initial_freshness)

        self._h_buf: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self._c_buf: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self._weights_buf: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self._side_weights_buf: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)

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
        _update_thermal_and_viscosity_kernel(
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
        _compute_derived_fields_kernel(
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
        if not track_chemistry:
            kernel_h = (
                _advance_film_h_only_cfl_kernel_serial
                if self.grid.resolution <= _SERIAL_H_ONLY_MAX_RESOLUTION
                else _advance_film_h_only_cfl_kernel
            )
            inj_vol, spun_vol, evap_vol, steps = kernel_h(
                self.h,
                self._h_buf,
                self._weights_buf,
                self._side_weights_buf,
                self._mobility,
                self.grid.x_m,
                self.grid.y_m,
                self.grid.wafer_mask,
                self.grid.dx_m,
                float(dt_s),
                self.cfg_si.cfl_max,
                float(omega_rad_s),
                g_eff,
                self.cfg_si.leveling_coeff,
                eff_evap,
                active_flow,
                nx,
                ny,
                sigma_m,
                jet_accel_scale,
                active_side_flow,
                snx,
                sny,
                side_jet_accel_scale,
            )
        else:
            kernel = (
                _advance_film_cfl_kernel_serial
                if self.grid.resolution <= _SERIAL_KERNEL_MAX_RESOLUTION
                else _advance_film_cfl_kernel
            )
            inj_vol, spun_vol, evap_vol, steps = kernel(
                self.h,
                self.c,
                self._h_buf,
                self._c_buf,
                self._weights_buf,
                self._side_weights_buf,
                self._mobility,
                self.grid.x_m,
                self.grid.y_m,
                self.grid.wafer_mask,
                self.grid.dx_m,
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
