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
    CLAUSIUS_B_VAP_K,
    REF_HUMIDITY_PCT,
    REF_TEMP_K,
    EnvironmentPropertiesSI,
    FluidPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    WaferGeometrySI,
)
from eos_sim.core.runtime import numba_cache_enabled
from eos_sim.core.units import mm_to_m, um_to_m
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
_AMBIENT_TEMP_B_K = 1500.0
_AIRFLOW_EVAP_COEFF = 0.25
_WETTING_H_REF_M = 3.6e-3
_MIN_H_CRIT_M = 1.0e-8
_DEFAULT_CRIT_DEWETTING_M = um_to_m(
    float(PARAMETER_REGISTRY["critical_dewetting_thickness_um"].default)
)
_DEFAULT_EDGE_EXCLUSION_M = mm_to_m(float(PARAMETER_REGISTRY["edge_exclusion_mm"].default))
# Footprint of the default EOS tool; module radii are scaled by (tool r_imp / this base) so the
# default machine reproduces legacy results exactly (derived, not hard-coded).
_DEFAULT_IMPINGEMENT_BASE_M = MachineConfig.eos().to_si().impingement_radius_m()
_DEFAULT_DIW_RHO_KG_M3 = 998.0
_DEFAULT_DIW_SIGMA_N_M = 72.3e-3
# Crossover thresholds measured at dt=0.05s, 300 RPM, 50um DIW:
# - H+C parallel kernel (2 prange barriers/substep) crosses over around N=136 -> keep serial <= 132.
# - H-only parallel kernel (1 prange barrier/substep) crosses over around N=118 -> keep serial <= 116.
_SERIAL_KERNEL_MAX_RESOLUTION = 132
_SERIAL_H_ONLY_MAX_RESOLUTION = 116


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


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _van_leer(a: float, b: float) -> float:
    """Symmetric van Leer TVD slope limiter."""
    if a * b <= 0.0:
        return 0.0
    return (2.0 * a * b) / (a + b)


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _interior_face_h_flux(
    h_ll: float,
    h_left: float,
    h_right: float,
    h_rr: float,
    coord_face: float,
    cent_coeff: float,
    diff_factor: float,
    inv_dx: float,
) -> float:
    """Compute 2nd-order MUSCL-TVD volume flux across an interior cell face."""
    if coord_face >= 0.0:
        slope = _van_leer(h_left - h_ll, h_right - h_left)
        h_up = h_left + 0.5 * slope
    else:
        slope = _van_leer(h_right - h_rr, h_left - h_right)
        h_up = h_right + 0.5 * slope
    if h_up < 0.0:
        h_up = 0.0
    q_cent = cent_coeff * coord_face * (h_up * h_up * h_up)
    h_face = 0.5 * (h_left + h_right)
    q_lvl = -diff_factor * (h_face * h_face * h_face) * (h_right - h_left) * inv_dx
    return q_cent + q_lvl


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _interior_face_flux(
    h_ll: float,
    h_left: float,
    h_right: float,
    h_rr: float,
    c_left: float,
    c_right: float,
    coord_face: float,
    cent_coeff: float,
    diff_factor: float,
    inv_dx: float,
) -> tuple[float, float]:
    """Compute 2nd-order MUSCL-TVD volume flux and upwind chemical flux across an interior cell face."""
    flux = _interior_face_h_flux(
        h_ll, h_left, h_right, h_rr, coord_face, cent_coeff, diff_factor, inv_dx
    )
    c_up = c_left if flux >= 0.0 else c_right
    return flux, flux * c_up


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _rim_outflow_flux(
    hij: float,
    cij: float,
    coord_face: float,
    outward_sign: float,
    cent_coeff: float,
    dx: float,
    dt_flux: float,
) -> tuple[float, float, float]:
    """Compute outward centrifugal volume flux and rim spill volume at a wafer edge face."""
    q_out = outward_sign * cent_coeff * coord_face * (hij * hij * hij)
    if q_out < 0.0:
        q_out = 0.0
    return q_out, q_out * cij, q_out * dx * dt_flux


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _cell_flux_balance(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    i: int,
    j: int,
    n: int,
    dx: float,
    inv_dx: float,
    cent_coeff: float,
    diff_factor: float,
    dt_flux: float,
) -> tuple[float, float, float]:
    """Compute net outward volume flux, chemical flux, and rim spill for cell (i, j)."""
    hij = h[i, j]
    cij = c[i, j]
    x_ij = x_m[i, j]
    y_ij = y_m[i, j]

    net_flux = 0.0
    net_c_flux = 0.0
    spun = 0.0

    # East face (j + 1/2)
    x_e = x_ij + 0.5 * dx
    if j + 1 < n and wafer_mask[i, j + 1]:
        h_ll = h[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
        h_rr = h[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h[i, j + 1]
        fe, fce = _interior_face_flux(
            h_ll, hij, h[i, j + 1], h_rr, cij, c[i, j + 1], x_e, cent_coeff, diff_factor, inv_dx
        )
        net_flux += fe
        net_c_flux += fce
    else:
        fe, fce, spill_e = _rim_outflow_flux(hij, cij, x_e, 1.0, cent_coeff, dx, dt_flux)
        net_flux += fe
        net_c_flux += fce
        spun += spill_e

    # West face (j - 1/2)
    x_w = x_ij - 0.5 * dx
    if j - 1 >= 0 and wafer_mask[i, j - 1]:
        h_ll = h[i, j - 2] if (j - 2 >= 0 and wafer_mask[i, j - 2]) else h[i, j - 1]
        h_rr = h[i, j + 1] if (j + 1 < n and wafer_mask[i, j + 1]) else hij
        fw, fcw = _interior_face_flux(
            h_ll, h[i, j - 1], hij, h_rr, c[i, j - 1], cij, x_w, cent_coeff, diff_factor, inv_dx
        )
        net_flux -= fw
        net_c_flux -= fcw
    else:
        fw, fcw, spill_w = _rim_outflow_flux(hij, cij, x_w, -1.0, cent_coeff, dx, dt_flux)
        net_flux += fw
        net_c_flux += fcw
        spun += spill_w

    # North face (i + 1/2)
    y_n = y_ij + 0.5 * dx
    if i + 1 < n and wafer_mask[i + 1, j]:
        h_ll = h[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
        h_rr = h[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h[i + 1, j]
        fn, fcn = _interior_face_flux(
            h_ll, hij, h[i + 1, j], h_rr, cij, c[i + 1, j], y_n, cent_coeff, diff_factor, inv_dx
        )
        net_flux += fn
        net_c_flux += fcn
    else:
        fn, fcn, spill_n = _rim_outflow_flux(hij, cij, y_n, 1.0, cent_coeff, dx, dt_flux)
        net_flux += fn
        net_c_flux += fcn
        spun += spill_n

    # South face (i - 1/2)
    y_s = y_ij - 0.5 * dx
    if i - 1 >= 0 and wafer_mask[i - 1, j]:
        h_ll = h[i - 2, j] if (i - 2 >= 0 and wafer_mask[i - 2, j]) else h[i - 1, j]
        h_rr = h[i + 1, j] if (i + 1 < n and wafer_mask[i + 1, j]) else hij
        fs, fcs = _interior_face_flux(
            h_ll, h[i - 1, j], hij, h_rr, c[i - 1, j], cij, y_s, cent_coeff, diff_factor, inv_dx
        )
        net_flux -= fs
        net_c_flux -= fcs
    else:
        fs, fcs, spill_s = _rim_outflow_flux(hij, cij, y_s, -1.0, cent_coeff, dx, dt_flux)
        net_flux += fs
        net_c_flux += fcs
        spun += spill_s

    return net_flux, net_c_flux, spun


@njit(inline="always", nogil=True)  # type: ignore[untyped-decorator]
def _cell_h_flux_balance(
    h: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    i: int,
    j: int,
    n: int,
    dx: float,
    inv_dx: float,
    cent_coeff: float,
    diff_factor: float,
    dt_flux: float,
) -> tuple[float, float]:
    """Compute net outward volume flux and rim spill for cell (i, j) without chemistry."""
    hij = h[i, j]
    x_ij = x_m[i, j]
    y_ij = y_m[i, j]

    net_flux = 0.0
    spun = 0.0

    # East face (j + 1/2)
    x_e = x_ij + 0.5 * dx
    if j + 1 < n and wafer_mask[i, j + 1]:
        h_ll = h[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
        h_rr = h[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h[i, j + 1]
        net_flux += _interior_face_h_flux(
            h_ll, hij, h[i, j + 1], h_rr, x_e, cent_coeff, diff_factor, inv_dx
        )
    else:
        q_e = cent_coeff * x_e * (hij * hij * hij)
        if q_e > 0.0:
            net_flux += q_e
            spun += q_e * dx * dt_flux

    # West face (j - 1/2)
    x_w = x_ij - 0.5 * dx
    if j - 1 >= 0 and wafer_mask[i, j - 1]:
        h_ll = h[i, j - 2] if (j - 2 >= 0 and wafer_mask[i, j - 2]) else h[i, j - 1]
        h_rr = h[i, j + 1] if (j + 1 < n and wafer_mask[i, j + 1]) else hij
        net_flux -= _interior_face_h_flux(
            h_ll, h[i, j - 1], hij, h_rr, x_w, cent_coeff, diff_factor, inv_dx
        )
    else:
        q_w = -cent_coeff * x_w * (hij * hij * hij)
        if q_w > 0.0:
            net_flux += q_w
            spun += q_w * dx * dt_flux

    # North face (i + 1/2)
    y_n = y_ij + 0.5 * dx
    if i + 1 < n and wafer_mask[i + 1, j]:
        h_ll = h[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
        h_rr = h[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h[i + 1, j]
        net_flux += _interior_face_h_flux(
            h_ll, hij, h[i + 1, j], h_rr, y_n, cent_coeff, diff_factor, inv_dx
        )
    else:
        q_n = cent_coeff * y_n * (hij * hij * hij)
        if q_n > 0.0:
            net_flux += q_n
            spun += q_n * dx * dt_flux

    # South face (i - 1/2)
    y_s = y_ij - 0.5 * dx
    if i - 1 >= 0 and wafer_mask[i - 1, j]:
        h_ll = h[i - 2, j] if (i - 2 >= 0 and wafer_mask[i - 2, j]) else h[i - 1, j]
        h_rr = h[i + 1, j] if (i + 1 < n and wafer_mask[i + 1, j]) else hij
        net_flux -= _interior_face_h_flux(
            h_ll, h[i - 1, j], hij, h_rr, y_s, cent_coeff, diff_factor, inv_dx
        )
    else:
        q_s = -cent_coeff * y_s * (hij * hij * hij)
        if q_s > 0.0:
            net_flux += q_s
            spun += q_s * dx * dt_flux

    return net_flux, spun


@njit(parallel=True, cache=_NUMBA_CACHE)  # type: ignore[untyped-decorator]
def _advance_film_cfl_kernel(
    h: NDArray[np.float64],
    c: NDArray[np.float64],
    h_buf: NDArray[np.float64],
    c_buf: NDArray[np.float64],
    weights_buf: NDArray[np.float64],
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    rho: float,
    mu: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    tau_chem_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
) -> tuple[float, float, float, int]:
    """Advance thin-film PDE by dt_total inside parallel Numba with adaptive CFL."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    cent_wave_factor = (rho * omega * omega) / mu
    cent_coeff = (rho * omega * omega) / (3.0 * mu)
    diff_factor = leveling_coeff * (rho * g_eff) / (3.0 * mu)

    row_wave_max = np.zeros(n, dtype=np.float64)
    row_diff_max = np.zeros(n, dtype=np.float64)
    row_spun_off = np.zeros(n, dtype=np.float64)
    row_evap = np.zeros(n, dtype=np.float64)
    row_w_sums = np.zeros(n, dtype=np.float64)

    total_w = 0.0
    if active_flow > 0.0:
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
        for i in range(n):
            total_w += row_w_sums[i]

    for i in prange(n):
        w_row = 0.0
        d_row = 0.0
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            h2 = hij * hij
            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
            diff = diff_factor * h2 * hij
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
        elif active_flow > 0.0:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if active_flow > 0.0:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_vol = active_flow * dt_sub
            injected_total += inj_vol
            if total_w <= 1.0e-30:
                spun_off_total += inj_vol
            else:
                dh_total = inj_vol / cell_area
                inv_total_w = 1.0 / total_w
                for i in prange(n):
                    w_row = 0.0
                    d_row = 0.0
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j]
                        hij = h[i, j]
                        if w > 0.0:
                            dh = dh_total * (w * inv_total_w)
                            h_next = hij + dh
                            c_val = (hij * c[i, j] + dh) / h_next
                            if c_val > 1.0:
                                c_val = 1.0
                            elif c_val < 0.0:
                                c_val = 0.0
                            h[i, j] = h_next
                            c[i, j] = c_val
                            hij = h_next
                        if hij > _DRY_EPS_M:
                            h2 = hij * hij
                            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                            diff = diff_factor * h2 * hij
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
                        h, c, x_m, y_m, wafer_mask, i, j, n, dx, inv_dx, cent_coeff, diff_factor, dt_flux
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
                        elif c_aged > 1.0:
                            c_aged = 1.0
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
                        h2 = h_val * h_val
                        wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                        diff = diff_factor * h2 * h_val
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
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    rho: float,
    mu: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    tau_chem_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
) -> tuple[float, float, float, int]:
    """Face-based serial Numba CFL kernel avoiding duplicate interior face work on small grids."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    half_dx = 0.5 * dx
    cent_wave_factor = (rho * omega * omega) / mu
    cent_coeff = (rho * omega * omega) / (3.0 * mu)
    diff_factor = leveling_coeff * (rho * g_eff) / (3.0 * mu)

    total_w = 0.0
    if active_flow > 0.0:
        inv_two_sig2 = 1.0 / (2.0 * sigma_m * sigma_m)
        cutoff_r2 = (4.5 * sigma_m) ** 2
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

    wave_max = 0.0
    diff_max = 0.0
    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            h2 = hij * hij
            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
            diff = diff_factor * h2 * hij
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
        elif active_flow > 0.0:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if active_flow > 0.0:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_vol = active_flow * dt_sub
            injected_total += inj_vol
            if total_w <= 1.0e-30:
                spun_off_total += inj_vol
            else:
                dh_total = inj_vol / cell_area
                inv_total_w = 1.0 / total_w
                wave_max = 0.0
                diff_max = 0.0
                for i in range(n):
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j]
                        hij = h[i, j]
                        if w > 0.0:
                            dh = dh_total * (w * inv_total_w)
                            h_next = hij + dh
                            c_val = (hij * c[i, j] + dh) / h_next
                            if c_val > 1.0:
                                c_val = 1.0
                            elif c_val < 0.0:
                                c_val = 0.0
                            h[i, j] = h_next
                            c[i, j] = c_val
                            hij = h_next
                        if hij > _DRY_EPS_M:
                            h2 = hij * hij
                            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                            diff = diff_factor * h2 * hij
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
                    x_ij = x_m[i, j]

                    if j == 0 or not wafer_mask[i, j - 1]:
                        fw, fcw, spill_w = _rim_outflow_flux(
                            hij, cij, x_ij - half_dx, -1.0, cent_coeff, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_over_dx * fw
                        c_nxt[i, j] -= dt_over_dx * fcw
                        spun_off_total += spill_w

                    x_e = x_ij + half_dx
                    if j + 1 < n and wafer_mask[i, j + 1]:
                        h_r = h_cur[i, j + 1]
                        h_ll = h_cur[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
                        h_rr = h_cur[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h_r
                        fe, fce = _interior_face_flux(
                            h_ll, hij, h_r, h_rr, cij, c_cur[i, j + 1], x_e, cent_coeff, diff_factor, inv_dx
                        )
                        df = dt_over_dx * fe
                        dfc = dt_over_dx * fce
                        h_nxt[i, j] -= df
                        h_nxt[i, j + 1] += df
                        c_nxt[i, j] -= dfc
                        c_nxt[i, j + 1] += dfc
                    else:
                        fe, fce, spill_e = _rim_outflow_flux(
                            hij, cij, x_e, 1.0, cent_coeff, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_over_dx * fe
                        c_nxt[i, j] -= dt_over_dx * fce
                        spun_off_total += spill_e

            # Vertical faces (computed once per interior face)
            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    cij = c_cur[i, j]
                    y_ij = y_m[i, j]

                    if i == 0 or not wafer_mask[i - 1, j]:
                        fs, fcs, spill_s = _rim_outflow_flux(
                            hij, cij, y_ij - half_dx, -1.0, cent_coeff, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_over_dx * fs
                        c_nxt[i, j] -= dt_over_dx * fcs
                        spun_off_total += spill_s

                    y_n = y_ij + half_dx
                    if i + 1 < n and wafer_mask[i + 1, j]:
                        h_u = h_cur[i + 1, j]
                        h_ll = h_cur[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
                        h_rr = h_cur[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h_u
                        fn, fcn = _interior_face_flux(
                            h_ll, hij, h_u, h_rr, cij, c_cur[i + 1, j], y_n, cent_coeff, diff_factor, inv_dx
                        )
                        df = dt_over_dx * fn
                        dfc = dt_over_dx * fcn
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j] += df
                        c_nxt[i, j] -= dfc
                        c_nxt[i + 1, j] += dfc
                    else:
                        fn, fcn, spill_n = _rim_outflow_flux(
                            hij, cij, y_n, 1.0, cent_coeff, dx, dt_flux
                        )
                        h_nxt[i, j] -= dt_over_dx * fn
                        c_nxt[i, j] -= dt_over_dx * fcn
                        spun_off_total += spill_n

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
                        elif c_aged > 1.0:
                            c_aged = 1.0
                        c_nxt[i, j] = c_aged
                    else:
                        c_nxt[i, j] = 0.0

                    if h_final > _DRY_EPS_M:
                        h2 = h_final * h_final
                        wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                        diff = diff_factor * h2 * h_final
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
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    rho: float,
    mu: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
) -> tuple[float, float, float, int]:
    """Height-only face-based serial Numba CFL kernel for fast preview (identical h physics)."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    half_dx = 0.5 * dx
    cent_wave_factor = (rho * omega * omega) / mu
    cent_coeff = (rho * omega * omega) / (3.0 * mu)
    diff_factor = leveling_coeff * (rho * g_eff) / (3.0 * mu)

    total_w = 0.0
    if active_flow > 0.0:
        inv_two_sig2 = 1.0 / (2.0 * sigma_m * sigma_m)
        cutoff_r2 = (4.5 * sigma_m) ** 2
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

    wave_max = 0.0
    diff_max = 0.0
    for i in range(n):
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            h2 = hij * hij
            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
            diff = diff_factor * h2 * hij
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
        elif active_flow > 0.0:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if active_flow > 0.0:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_vol = active_flow * dt_sub
            injected_total += inj_vol
            if total_w <= 1.0e-30:
                spun_off_total += inj_vol
            else:
                dh_total = inj_vol / cell_area
                inv_total_w = 1.0 / total_w
                wave_max = 0.0
                diff_max = 0.0
                for i in range(n):
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j]
                        hij = h[i, j]
                        if w > 0.0:
                            hij += dh_total * (w * inv_total_w)
                            h[i, j] = hij
                        if hij > _DRY_EPS_M:
                            h2 = hij * hij
                            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                            diff = diff_factor * h2 * hij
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
            evap_max = eff_evap_m_s * dt_flux

            for i in range(n):
                for j in range(n):
                    h_nxt[i, j] = h_cur[i, j] if wafer_mask[i, j] else 0.0

            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    x_ij = x_m[i, j]

                    if j == 0 or not wafer_mask[i, j - 1]:
                        q_w = -cent_coeff * (x_ij - half_dx) * (hij * hij * hij)
                        if q_w > 0.0:
                            h_nxt[i, j] -= dt_over_dx * q_w
                            spun_off_total += q_w * dx * dt_flux

                    x_e = x_ij + half_dx
                    if j + 1 < n and wafer_mask[i, j + 1]:
                        h_r = h_cur[i, j + 1]
                        h_ll = h_cur[i, j - 1] if (j - 1 >= 0 and wafer_mask[i, j - 1]) else hij
                        h_rr = h_cur[i, j + 2] if (j + 2 < n and wafer_mask[i, j + 2]) else h_r
                        fe = _interior_face_h_flux(
                            h_ll, hij, h_r, h_rr, x_e, cent_coeff, diff_factor, inv_dx
                        )
                        df = dt_over_dx * fe
                        h_nxt[i, j] -= df
                        h_nxt[i, j + 1] += df
                    else:
                        q_e = cent_coeff * x_e * (hij * hij * hij)
                        if q_e > 0.0:
                            h_nxt[i, j] -= dt_over_dx * q_e
                            spun_off_total += q_e * dx * dt_flux

            for i in range(n):
                for j in range(n):
                    if not wafer_mask[i, j]:
                        continue
                    hij = h_cur[i, j]
                    y_ij = y_m[i, j]

                    if i == 0 or not wafer_mask[i - 1, j]:
                        q_s = -cent_coeff * (y_ij - half_dx) * (hij * hij * hij)
                        if q_s > 0.0:
                            h_nxt[i, j] -= dt_over_dx * q_s
                            spun_off_total += q_s * dx * dt_flux

                    y_n = y_ij + half_dx
                    if i + 1 < n and wafer_mask[i + 1, j]:
                        h_u = h_cur[i + 1, j]
                        h_ll = h_cur[i - 1, j] if (i - 1 >= 0 and wafer_mask[i - 1, j]) else hij
                        h_rr = h_cur[i + 2, j] if (i + 2 < n and wafer_mask[i + 2, j]) else h_u
                        fn = _interior_face_h_flux(
                            h_ll, hij, h_u, h_rr, y_n, cent_coeff, diff_factor, inv_dx
                        )
                        df = dt_over_dx * fn
                        h_nxt[i, j] -= df
                        h_nxt[i + 1, j] += df
                    else:
                        q_n = cent_coeff * y_n * (hij * hij * hij)
                        if q_n > 0.0:
                            h_nxt[i, j] -= dt_over_dx * q_n
                            spun_off_total += q_n * dx * dt_flux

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
                        h2 = h_final * h_final
                        wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                        diff = diff_factor * h2 * h_final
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
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    dt_total: float,
    cfl_max: float,
    rho: float,
    mu: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
    eff_evap_m_s: float,
    active_flow: float,
    nozzle_x_m: float,
    nozzle_y_m: float,
    sigma_m: float,
) -> tuple[float, float, float, int]:
    """Advance height-only thin-film PDE by dt_total in parallel Numba with adaptive CFL."""
    n = h.shape[0]
    cell_area = dx * dx
    inv_dx = 1.0 / dx
    cent_wave_factor = (rho * omega * omega) / mu
    cent_coeff = (rho * omega * omega) / (3.0 * mu)
    diff_factor = leveling_coeff * (rho * g_eff) / (3.0 * mu)

    row_wave_max = np.zeros(n, dtype=np.float64)
    row_diff_max = np.zeros(n, dtype=np.float64)
    row_spun_off = np.zeros(n, dtype=np.float64)
    row_evap = np.zeros(n, dtype=np.float64)
    row_w_sums = np.zeros(n, dtype=np.float64)

    total_w = 0.0
    if active_flow > 0.0:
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
        for i in range(n):
            total_w += row_w_sums[i]

    for i in prange(n):
        w_row = 0.0
        d_row = 0.0
        for j in range(n):
            if not wafer_mask[i, j]:
                continue
            hij = h[i, j]
            if hij <= _DRY_EPS_M:
                continue
            h2 = hij * hij
            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
            diff = diff_factor * h2 * hij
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
        elif active_flow > 0.0:
            dt_sub = min(remaining_dt, _INITIAL_WETTING_MAX_DT_S)
        else:
            dt_sub = remaining_dt

        if active_flow > 0.0:
            if dt_sub > _INITIAL_WETTING_MAX_DT_S:
                dt_sub = _INITIAL_WETTING_MAX_DT_S
            inj_vol = active_flow * dt_sub
            injected_total += inj_vol
            if total_w <= 1.0e-30:
                spun_off_total += inj_vol
            else:
                dh_total = inj_vol / cell_area
                inv_total_w = 1.0 / total_w
                for i in prange(n):
                    w_row = 0.0
                    d_row = 0.0
                    for j in range(n):
                        if not wafer_mask[i, j]:
                            continue
                        w = weights_buf[i, j]
                        hij = h[i, j]
                        if w > 0.0:
                            hij += dh_total * (w * inv_total_w)
                            h[i, j] = hij
                        if hij > _DRY_EPS_M:
                            h2 = hij * hij
                            wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                            diff = diff_factor * h2 * hij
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
                        h_cur, x_m, y_m, wafer_mask, i, j, n, dx, inv_dx, cent_coeff, diff_factor, dt_flux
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
                        h2 = h_final * h_final
                        wave = cent_wave_factor * (abs(x_m[i, j]) + abs(y_m[i, j])) * h2
                        diff = diff_factor * h2 * h_final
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
    x_m: NDArray[np.float64],
    y_m: NDArray[np.float64],
    wafer_mask: NDArray[np.bool_],
    dx: float,
    rho: float,
    mu: float,
    omega: float,
    g_eff: float,
    leveling_coeff: float,
) -> None:
    n = h.shape[0]
    inv_2dx = 1.0 / (2.0 * dx)
    inv_dx = 1.0 / dx
    inv_3mu = 1.0 / (3.0 * mu)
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

            vel_factor = rho * (hij * hij) * inv_3mu
            ux[i, j] = vel_factor * ax
            uy[i, j] = vel_factor * ay
            tau_w[i, j] = rho * hij * math.hypot(ax, ay)


def _effective_leveling_gravity(fluid_si: FluidPropertiesSI) -> float:
    """Combine hydrostatic gravity and effective capillary pressure spreading."""
    capillary_term = fluid_si.surface_tension_n_m / (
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


def effective_evaporation_rate_m_s(
    fluid_si: FluidPropertiesSI,
    omega_rad_s: float,
    rpm_evap_coeff: float,
    env_si: EnvironmentPropertiesSI | None = None,
) -> float:
    """Return convective evaporation rate (m/s) with thermal, aqueous RH%, airflow, and sqrt(|omega|)."""
    evap = float(fluid_si.evaporation_rate_m_s)
    if evap <= 0.0:
        return 0.0
    if fluid_si.auto_temp_scaling:
        b_vap = CLAUSIUS_B_VAP_K[fluid_si.solvent_type]
        evap *= math.exp(b_vap * (1.0 / REF_TEMP_K - 1.0 / fluid_si.temperature_k))
    v_air = 0.0
    if env_si is not None:
        evap *= math.exp(_AMBIENT_TEMP_B_K * (1.0 / REF_TEMP_K - 1.0 / env_si.ambient_temp_k))
        if fluid_si.solvent_type == "aqueous":
            rh_denom = 1.0 - REF_HUMIDITY_PCT / 100.0
            rh_factor = max(0.0, (1.0 - env_si.relative_humidity_frac) / rh_denom)
            evap *= rh_factor
        v_air = max(0.0, float(env_si.exhaust_airflow_m_s))
    conv_factor = (
        1.0
        + float(rpm_evap_coeff) * math.sqrt(abs(float(omega_rad_s)))
        + _AIRFLOW_EVAP_COEFF * v_air
    )
    return max(0.0, evap * conv_factor)


def derive_critical_dewetting_thickness_m(
    wafer_si: WaferGeometrySI, fluid_si: FluidPropertiesSI | None = None
) -> float:
    """Derive baseline h_crit (m) from wafer contact angle and capillary length."""
    sigma = fluid_si.surface_tension_n_m if fluid_si is not None else _DEFAULT_DIW_SIGMA_N_M
    rho = fluid_si.density_kg_m3 if fluid_si is not None else _DEFAULT_DIW_RHO_KG_M3
    l_cap = math.sqrt(max(0.0, sigma) / (max(1.0, rho) * _GRAVITY_M_S2))
    sin_half = math.sqrt(max(0.0, 1.0 - math.cos(wafer_si.contact_angle_rad)))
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
    sim_config_si: SimConfigSI, wafer_si: WaferGeometrySI | None
) -> float:
    """Resolve edge exclusion (mm), preferring explicit SimConfig overrides over wafer default."""
    cfg_ee_m = float(sim_config_si.edge_exclusion_m)
    explicit = sim_config_si.edge_exclusion_override or (
        abs(cfg_ee_m - _DEFAULT_EDGE_EXCLUSION_M) > 1.0e-12
    )
    if wafer_si is None or explicit:
        return cfg_ee_m * 1000.0
    return float(wafer_si.edge_exclusion_m) * 1000.0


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

        self.ux: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self.uy: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)
        self.tau_w: NDArray[np.float64] = np.zeros((n, n), dtype=np.float64)

        self.initial_volume_m3: float = float(np.sum(self.h) * grid.cell_area_m2)
        self.injected_volume_m3: float = 0.0
        self.spun_off_volume_m3: float = 0.0
        self.evaporated_volume_m3: float = 0.0
        self.substeps_taken: int = 0

    @property
    def remaining_volume_m3(self) -> float:
        """Current integrated liquid volume on the wafer (m^3)."""
        return float(np.sum(self.h[self.grid.wafer_mask]) * self.grid.cell_area_m2)

    def update_derived_fields(self, omega_rad_s: float, fluid_si: FluidPropertiesSI) -> None:
        """Recompute depth-averaged velocity (ux, uy) and wall shear stress tau_w."""
        self._last_fluid_si = fluid_si
        mu_eff = effective_viscosity_pa_s(fluid_si)
        _compute_derived_fields_kernel(
            self.h,
            self.ux,
            self.uy,
            self.tau_w,
            self.grid.x_m,
            self.grid.y_m,
            self.grid.wafer_mask,
            self.grid.dx_m,
            fluid_si.density_kg_m3,
            mu_eff,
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
        track_chemistry: bool = True,
        update_derived: bool = True,
    ) -> None:
        """Advance the thin-film state by dt_s using adaptive CFL sub-stepping."""
        if dt_s <= 0.0:
            return

        self._last_fluid_si = fluid_si
        mu_eff = effective_viscosity_pa_s(fluid_si)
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
                self.grid.x_m,
                self.grid.y_m,
                self.grid.wafer_mask,
                self.grid.dx_m,
                float(dt_s),
                self.cfg_si.cfl_max,
                fluid_si.density_kg_m3,
                mu_eff,
                float(omega_rad_s),
                g_eff,
                self.cfg_si.leveling_coeff,
                eff_evap,
                active_flow,
                nx,
                ny,
                sigma_m,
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
                self.grid.x_m,
                self.grid.y_m,
                self.grid.wafer_mask,
                self.grid.dx_m,
                float(dt_s),
                self.cfg_si.cfl_max,
                fluid_si.density_kg_m3,
                mu_eff,
                float(omega_rad_s),
                g_eff,
                self.cfg_si.leveling_coeff,
                eff_evap,
                self.cfg_si.etching_tau_s,
                active_flow,
                nx,
                ny,
                sigma_m,
            )
        self.injected_volume_m3 += inj_vol
        self.spun_off_volume_m3 += spun_vol
        self.evaporated_volume_m3 += evap_vol
        self.substeps_taken += int(steps)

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
        )
