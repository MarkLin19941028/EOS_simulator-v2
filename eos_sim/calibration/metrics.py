"""Scale-invariant radial curve normalization, edge exclusion, and fit metrics."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.calibration.models import (
    DatasetSplit,
    EntryCalibrationEvaluation,
    NormalizationMode,
)
from eos_sim.physics.radial import RadialProfile

_ZERO_EPS = 1.0e-12


def should_use_log_scale(low: float, high: float, meta_log_scale: bool = False) -> bool:
    """Return True when bounds span >= 2 orders of magnitude or metadata requests log scale.

    Optuna raises ValueError for ``log=True`` whenever ``low <= 0``, so non-positive
    lower bounds always return ``False``.
    """
    if low <= 0.0 or high <= low:
        return False
    if (high / low) >= 100.0:
        return True
    return bool(meta_log_scale)


def apply_edge_exclusion_mask(
    r_mm: NDArray[np.float64],
    values: NDArray[np.float64],
    wafer_radius_mm: float,
    edge_exclusion_mm: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Filter out non-finite points and outer edge-exclusion points beyond valid radius."""
    if edge_exclusion_mm < 0.0:
        raise ValueError(f"edge_exclusion_mm must be >= 0, got {edge_exclusion_mm}")
    if wafer_radius_mm <= 0.0:
        raise ValueError(f"wafer_radius_mm must be > 0, got {wafer_radius_mm}")

    valid_radius_mm = max(0.0, float(wafer_radius_mm) - float(edge_exclusion_mm))
    finite_mask = np.isfinite(r_mm) & np.isfinite(values)
    radial_mask = (r_mm >= -1.0e-9) & (r_mm <= valid_radius_mm + 1.0e-9)
    keep = finite_mask & radial_mask

    excluded_count = int(r_mm.size - np.count_nonzero(keep))
    valid_r = np.asarray(r_mm[keep], dtype=np.float64)
    valid_vals = np.asarray(values[keep], dtype=np.float64)
    if valid_r.size < 2:
        raise ValueError(
            f"Fewer than 2 valid radial points remain after edge exclusion "
            f"(valid_radius_mm={valid_radius_mm:.2f}, kept={valid_r.size})"
        )
    return valid_r, valid_vals, excluded_count


def normalize_curve(values: NDArray[np.float64], mode: NormalizationMode) -> NDArray[np.float64]:
    """Normalize a 1D radial curve for scale-invariant shape comparison."""
    arr = np.asarray(values, dtype=np.float64)
    if mode in ("none", "global_scale"):
        return arr.copy()
    if mode == "mean":
        scale = float(np.mean(np.abs(arr)))
        if scale <= _ZERO_EPS:
            return np.zeros_like(arr, dtype=np.float64)
        return arr / scale
    if mode == "minmax":
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        span = vmax - vmin
        if span <= _ZERO_EPS:
            return np.zeros_like(arr, dtype=np.float64)
        return (arr - vmin) / span
    raise ValueError(f"Unsupported normalization mode: {mode!r}")


def solve_global_scale_factor(
    pairs: Sequence[tuple[NDArray[np.float64], NDArray[np.float64], float]],
) -> float:
    """Solve shared least-squares scale factor K* across weighted (exp, pred, weight) entries."""
    numer = 0.0
    denom = 0.0
    for exp_arr, pred_arr, weight in pairs:
        w = float(weight)
        exp_f = np.asarray(exp_arr, dtype=np.float64)
        pred_f = np.asarray(pred_arr, dtype=np.float64)
        numer += w * float(np.mean(pred_f * exp_f))
        denom += w * float(np.mean(pred_f * pred_f))
    if denom <= _ZERO_EPS:
        return 1.0
    k_star = numer / denom
    if not math.isfinite(k_star) or k_star <= _ZERO_EPS:
        return 1.0
    return float(k_star)


def prepare_radial_comparison(
    r_exp_mm: NDArray[np.float64],
    y_exp_raw: NDArray[np.float64],
    sim_profile: RadialProfile,
    wafer_radius_mm: float,
    edge_exclusion_mm: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], int]:
    """Apply edge exclusion to experimental data and interpolate simulated profile onto valid radii."""
    valid_r, exp_raw, excluded_count = apply_edge_exclusion_mask(
        np.asarray(r_exp_mm, dtype=np.float64),
        np.asarray(y_exp_raw, dtype=np.float64),
        wafer_radius_mm=wafer_radius_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )

    sim_r = np.asarray(sim_profile.r_centers_mm, dtype=np.float64)
    sim_m = np.asarray(sim_profile.mean, dtype=np.float64)
    sim_finite = np.isfinite(sim_r) & np.isfinite(sim_m)
    if np.count_nonzero(sim_finite) < 2:
        raise ValueError("Simulated RadialProfile has fewer than 2 finite points")

    order = np.argsort(sim_r[sim_finite])
    sim_r_sorted = sim_r[sim_finite][order]
    sim_m_sorted = sim_m[sim_finite][order]
    pred_raw = np.asarray(np.interp(valid_r, sim_r_sorted, sim_m_sorted), dtype=np.float64)
    return valid_r, exp_raw, pred_raw, excluded_count


def evaluate_radial_fit(
    r_exp_mm: NDArray[np.float64],
    y_exp_raw: NDArray[np.float64],
    sim_profile: RadialProfile,
    wafer_radius_mm: float,
    edge_exclusion_mm: float,
    normalization: NormalizationMode,
    *,
    entry_name: str = "entry",
    split: DatasetSplit = "train",
    weight: float = 1.0,
    scale_factor: float | None = None,
) -> EntryCalibrationEvaluation:
    """Evaluate radial fit between an experimental curve and a simulated RadialProfile."""
    valid_r, exp_raw, pred_raw, excluded_count = prepare_radial_comparison(
        r_exp_mm=r_exp_mm,
        y_exp_raw=y_exp_raw,
        sim_profile=sim_profile,
        wafer_radius_mm=wafer_radius_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )

    if normalization == "global_scale":
        eff_scale = (
            solve_global_scale_factor([(exp_raw, pred_raw, weight)])
            if scale_factor is None
            else float(scale_factor)
        )
        exp_eval = exp_raw.copy()
        pred_eval = pred_raw * eff_scale
    else:
        exp_eval = normalize_curve(exp_raw, normalization)
        pred_eval = normalize_curve(pred_raw, normalization)

    residuals = pred_eval - exp_eval
    rmse = float(math.sqrt(float(np.mean(residuals * residuals))))
    mae = float(np.mean(np.abs(residuals)))

    if normalization in ("mean", "minmax"):
        nrmse = rmse
    else:
        denom = max(float(np.mean(np.abs(exp_raw))), float(np.std(exp_raw)), _ZERO_EPS)
        nrmse = rmse / denom

    ss_res = float(np.sum(residuals * residuals))
    exp_centered = exp_eval - float(np.mean(exp_eval))
    ss_tot = float(np.sum(exp_centered * exp_centered))
    if ss_tot <= _ZERO_EPS:
        r2 = 1.0 if ss_res <= _ZERO_EPS else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)

    return EntryCalibrationEvaluation(
        entry_name=entry_name,
        split=split,
        weight=float(weight),
        r_mm=valid_r,
        exp_raw=exp_raw,
        pred_raw=pred_raw,
        exp_eval=exp_eval,
        pred_eval=pred_eval,
        residuals=residuals,
        rmse=rmse,
        nrmse=nrmse,
        mae=mae,
        r2=r2,
        excluded_point_count=excluded_count,
    )


def parse_experimental_curve_csv(csv_text: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Parse a 2-column experimental radial CSV (radius_mm, value), sorted ascending."""
    radii: list[float] = []
    values: list[float] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            r_val = float(parts[0])
            y_val = float(parts[1])
        except ValueError:
            # Skip header row or non-numeric labels
            if not radii:
                continue
            raise ValueError(f"Non-numeric CSV row encountered: {raw_line!r}")
        radii.append(r_val)
        values.append(y_val)

    if len(radii) < 2:
        raise ValueError("Experimental curve CSV must contain at least 2 numeric rows")

    r_arr = np.asarray(radii, dtype=np.float64)
    y_arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(r_arr)
    return r_arr[order], y_arr[order]
