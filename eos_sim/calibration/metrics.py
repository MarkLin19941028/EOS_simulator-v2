"""Scale-invariant radial curve normalization, edge exclusion, and fit metrics."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.calibration.models import (
    BoundaryHitWarning,
    DEFAULT_SPATIAL_WEIGHTING_MODE,
    DatasetSplit,
    EntryCalibrationEvaluation,
    NormalizationMode,
    ParameterIdentifiability,
    ResolvedParameterSpec,
    SpatialWeightingMode,
    TrialRecord,
    VALID_SPATIAL_WEIGHTING_MODES,
    ZoneErrorMetric,
    ZoneName,
)
from eos_sim.physics.radial import RadialProfile

_ZERO_EPS = 1.0e-12
_SQ_ZERO_EPS = 1.0e-30


def _validate_positive_finite(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite and strictly positive."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")
    return val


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


def compute_spatial_weights(
    r_mm: NDArray[np.float64],
    mode: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
) -> NDArray[np.float64]:
    """Compute normalized radial weights for 'area' (annular r dr) or 'uniform' mode."""
    if mode not in VALID_SPATIAL_WEIGHTING_MODES:
        raise ValueError(f"Unsupported spatial weighting mode: {mode!r}")
    r_arr = np.asarray(r_mm, dtype=np.float64)
    if r_arr.ndim != 1 or r_arr.size == 0:
        raise ValueError(f"r_mm must be a non-empty 1D array, got shape {r_arr.shape}")
    n = r_arr.size
    if mode == "uniform" or n == 1:
        return np.full(n, 1.0 / float(n), dtype=np.float64)

    uniq_r, inv_idx, counts = np.unique(r_arr, return_inverse=True, return_counts=True)
    if uniq_r.size == 1:
        return np.full(n, 1.0 / float(n), dtype=np.float64)

    mids = 0.5 * (uniq_r[:-1] + uniq_r[1:])
    r_left = np.empty(uniq_r.size, dtype=np.float64)
    r_left[0] = max(0.0, uniq_r[0] - 0.5 * (uniq_r[1] - uniq_r[0]))
    r_left[1:] = mids
    r_right = np.empty(uniq_r.size, dtype=np.float64)
    r_right[:-1] = mids
    r_right[-1] = uniq_r[-1] + 0.5 * (uniq_r[-1] - uniq_r[-2])
    w_uniq = np.maximum(0.0, r_right * r_right - r_left * r_left)
    total = float(np.sum(w_uniq))
    if not math.isfinite(total) or total <= _ZERO_EPS:
        return np.full(n, 1.0 / float(n), dtype=np.float64)
    w_uniq /= total
    return (w_uniq / counts.astype(np.float64))[inv_idx]


def apply_bin_count_weighting(
    spatial_weights: NDArray[np.float64],
    valid_r: NDArray[np.float64],
    sim_profile: RadialProfile,
    *,
    spatial_weighting: SpatialWeightingMode = "uniform",
    min_reliable_count: float = 10.0,
) -> NDArray[np.float64]:
    """Scale spatial weights by bin sample reliability to suppress low-N MC noise.

    When ``spatial_weighting == "area"``, ``spatial_weights`` already scales with
    annular area (proportional to r * dr, matching uniform-area particle counts).
    Use a saturating reliability factor ``n / (n + min_reliable_count)`` to
    suppress 0-3 particle center bins without introducing r^2 double-area weighting.
    """
    if spatial_weighting not in VALID_SPATIAL_WEIGHTING_MODES:
        raise ValueError(
            f"spatial_weighting must be one of {VALID_SPATIAL_WEIGHTING_MODES}, "
            f"got {spatial_weighting!r}"
        )
    c0 = _validate_positive_finite(min_reliable_count, "min_reliable_count")
    sw = np.asarray(spatial_weights, dtype=np.float64)
    r_arr = np.asarray(valid_r, dtype=np.float64)
    sim_r = np.asarray(sim_profile.r_centers_mm, dtype=np.float64)
    sim_m = np.asarray(sim_profile.mean, dtype=np.float64)
    sim_c = np.asarray(sim_profile.counts, dtype=np.float64)
    sim_finite = np.isfinite(sim_r) & np.isfinite(sim_m) & np.isfinite(sim_c)
    if np.count_nonzero(sim_finite) < 2:
        return sw.copy()
    order = np.argsort(sim_r[sim_finite])
    sim_r_sorted = sim_r[sim_finite][order]
    sim_c_sorted = np.maximum(0.0, sim_c[sim_finite][order])
    interp_counts = np.maximum(0.0, np.interp(r_arr, sim_r_sorted, sim_c_sorted))
    if spatial_weighting == "area":
        reliability = interp_counts / (interp_counts + c0)
    else:
        reliability = interp_counts
    weighted = sw * reliability
    total = float(np.sum(weighted))
    if not math.isfinite(total) or total <= _ZERO_EPS:
        return sw.copy()
    return weighted / total


def compute_wiwnu_pct(values: NDArray[np.float64]) -> float:
    """Compute Within-Wafer Non-Uniformity (%) as (max - min) / (2 * |mean|) * 100."""
    arr = np.asarray(values, dtype=np.float64)
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return math.nan
    mean_val = float(np.mean(vals))
    range_val = float(np.max(vals) - np.min(vals))
    if range_val <= _ZERO_EPS:
        return 0.0
    if abs(mean_val) <= _ZERO_EPS:
        return math.nan
    return float((range_val / (2.0 * abs(mean_val))) * 100.0)


def compute_zone_error_metrics(
    r_mm: NDArray[np.float64],
    residuals: NDArray[np.float64],
    denom: float,
    wafer_radius_mm: float,
    edge_exclusion_mm: float,
    normalization: NormalizationMode,
    spatial_weights: NDArray[np.float64],
) -> tuple[ZoneErrorMetric, ...]:
    """Compute Center / Mid / Edge radial zone NRMSE and signed mean bias."""
    valid_radius_mm = max(0.0, float(wafer_radius_mm) - float(edge_exclusion_mm))
    r_third = valid_radius_mm / 3.0
    zone_defs: tuple[tuple[ZoneName, float, float, NDArray[np.bool_]], ...] = (
        ("center", 0.0, r_third, r_mm <= r_third + 1.0e-9),
        ("mid", r_third, 2.0 * r_third, (r_mm > r_third + 1.0e-9) & (r_mm <= 2.0 * r_third + 1.0e-9)),
        ("edge", 2.0 * r_third, valid_radius_mm, r_mm > 2.0 * r_third + 1.0e-9),
    )
    metrics: list[ZoneErrorMetric] = []
    for zone_name, r_min, r_max, mask in zone_defs:
        count = int(np.count_nonzero(mask))
        if count == 0:
            metrics.append(
                ZoneErrorMetric(
                    zone=zone_name,
                    r_min_mm=r_min,
                    r_max_mm=r_max,
                    point_count=0,
                    nrmse=math.nan,
                    mean_bias=math.nan,
                )
            )
            continue
        res_z = residuals[mask]
        sw_raw = spatial_weights[mask]
        sw_sum = float(np.sum(sw_raw))
        sw_z = sw_raw / sw_sum if sw_sum > _ZERO_EPS else np.full(count, 1.0 / float(count), dtype=np.float64)
        zone_rmse = float(math.sqrt(float(np.sum(sw_z * (res_z * res_z)))))
        zone_nrmse = zone_rmse if normalization in ("mean", "minmax") else zone_rmse / denom
        mean_bias = float(np.sum(sw_z * res_z))
        metrics.append(
            ZoneErrorMetric(
                zone=zone_name,
                r_min_mm=r_min,
                r_max_mm=r_max,
                point_count=count,
                nrmse=zone_nrmse,
                mean_bias=mean_bias,
            )
        )
    return tuple(metrics)


def _normalize_param_position(spec: ResolvedParameterSpec, value: float) -> float:
    """Return normalized [0, 1] position of value within spec bounds (log10 or linear)."""
    val = float(value)
    if spec.use_log_scale and spec.low > 0.0 and spec.high > spec.low and val > 0.0:
        log_lo = math.log10(spec.low)
        log_hi = math.log10(spec.high)
        return (math.log10(val) - log_lo) / (log_hi - log_lo)
    return (val - spec.low) / (spec.high - spec.low)


def detect_boundary_hits(
    resolved_parameters: Sequence[ResolvedParameterSpec],
    best_params: dict[str, float],
    *,
    tolerance_frac: float = 0.02,
) -> tuple[BoundaryHitWarning, ...]:
    """Flag calibrated parameters lying within tolerance_frac of low or high search bounds."""
    if tolerance_frac < 0.0 or tolerance_frac >= 0.5:
        raise ValueError(f"tolerance_frac must be in [0, 0.5), got {tolerance_frac}")
    warnings: list[BoundaryHitWarning] = []
    for spec in resolved_parameters:
        if spec.name not in best_params:
            continue
        val = float(best_params[spec.name])
        if not math.isfinite(val):
            continue
        pos = _normalize_param_position(spec, val)
        dist_low = max(0.0, pos)
        dist_high = max(0.0, 1.0 - pos)
        if dist_low <= tolerance_frac:
            warnings.append(
                BoundaryHitWarning(
                    parameter_name=spec.name,
                    value=val,
                    bound_side="low",
                    bound_value=spec.low,
                    relative_distance=float(dist_low),
                )
            )
        elif dist_high <= tolerance_frac:
            warnings.append(
                BoundaryHitWarning(
                    parameter_name=spec.name,
                    value=val,
                    bound_side="high",
                    bound_value=spec.high,
                    relative_distance=float(dist_high),
                )
            )
    return tuple(warnings)


def compute_parameter_identifiability(
    resolved_parameters: Sequence[ResolvedParameterSpec],
    trial_history: Sequence[TrialRecord],
    *,
    top_fraction: float = 0.10,
    tight_iqr_threshold: float = 0.15,
    loose_iqr_threshold: float = 0.35,
) -> tuple[ParameterIdentifiability, ...]:
    """Quantify per-parameter Top-10% trials normalized range & IQR identifiability spread."""
    if top_fraction <= 0.0 or top_fraction > 1.0:
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
    valid_trials = [t for t in trial_history if math.isfinite(t.train_loss)]
    if len(valid_trials) < 2:
        n_valid = len(valid_trials)
        return tuple(
            ParameterIdentifiability(
                parameter_name=spec.name,
                top_trial_count=n_valid,
                normalized_range=math.nan,
                normalized_iqr=math.nan,
                status="insufficient_trials",
            )
            for spec in resolved_parameters
        )

    valid_trials.sort(key=lambda t: (t.train_loss, t.trial_number))
    k = min(len(valid_trials), max(2, math.ceil(len(valid_trials) * top_fraction)))
    top_trials = valid_trials[:k]

    diagnostics: list[ParameterIdentifiability] = []
    for spec in resolved_parameters:
        positions: list[float] = []
        for t in top_trials:
            if spec.name not in t.params:
                continue
            val = float(t.params[spec.name])
            if math.isfinite(val):
                positions.append(_normalize_param_position(spec, val))

        if len(positions) < 2:
            diagnostics.append(
                ParameterIdentifiability(
                    parameter_name=spec.name,
                    top_trial_count=len(positions),
                    normalized_range=math.nan,
                    normalized_iqr=math.nan,
                    status="insufficient_trials",
                )
            )
            continue

        u_arr = np.asarray(positions, dtype=np.float64)
        norm_range = float(np.max(u_arr) - np.min(u_arr))
        q75, q25 = np.percentile(u_arr, [75.0, 25.0])
        norm_iqr = float(q75 - q25)
        if norm_iqr <= tight_iqr_threshold and norm_range <= 0.30:
            status = "tightly_constrained"
        elif norm_iqr >= loose_iqr_threshold or norm_range >= 0.60:
            status = "loosely_determined"
        else:
            status = "moderately_constrained"

        diagnostics.append(
            ParameterIdentifiability(
                parameter_name=spec.name,
                top_trial_count=len(positions),
                normalized_range=norm_range,
                normalized_iqr=norm_iqr,
                status=status,  # type: ignore[arg-type]
            )
        )
    return tuple(diagnostics)


def solve_global_scale_factor(
    pairs: Sequence[tuple[NDArray[np.float64], NDArray[np.float64], float]],
    *,
    spatial_weights: Sequence[NDArray[np.float64] | None] | None = None,
) -> float:
    """Solve shared least-squares scale factor K* across weighted (exp, pred, weight) entries."""
    if spatial_weights is not None and len(spatial_weights) != len(pairs):
        raise ValueError(
            f"spatial_weights length ({len(spatial_weights)}) must match pairs ({len(pairs)})"
        )
    numer = 0.0
    denom = 0.0
    for idx, (exp_arr, pred_arr, weight) in enumerate(pairs):
        w = _validate_positive_finite(weight, "weight")
        exp_f = np.asarray(exp_arr, dtype=np.float64)
        pred_f = np.asarray(pred_arr, dtype=np.float64)
        if exp_f.ndim != 1 or pred_f.ndim != 1 or exp_f.shape != pred_f.shape or exp_f.size == 0:
            raise ValueError(
                f"exp and pred must be non-empty 1D arrays of matching shape, "
                f"got {exp_f.shape} and {pred_f.shape}"
            )
        finite = np.isfinite(exp_f) & np.isfinite(pred_f)
        if not np.any(finite):
            continue
        exp_valid = exp_f[finite]
        pred_valid = pred_f[finite]
        sw_entry = spatial_weights[idx] if spatial_weights is not None else None
        if sw_entry is not None:
            sw_arr = np.asarray(sw_entry, dtype=np.float64)
            if sw_arr.shape != exp_f.shape:
                raise ValueError(
                    f"spatial_weights[{idx}] shape {sw_arr.shape} does not match exp shape {exp_f.shape}"
                )
            sw_valid = np.maximum(0.0, sw_arr[finite])
            sw_sum = float(np.sum(sw_valid))
            if sw_sum > _ZERO_EPS:
                sw_norm = sw_valid / sw_sum
                numer += w * float(np.sum(sw_norm * pred_valid * exp_valid))
                denom += w * float(np.sum(sw_norm * pred_valid * pred_valid))
                continue
        numer += w * float(np.mean(pred_valid * exp_valid))
        denom += w * float(np.mean(pred_valid * pred_valid))
    if denom <= _SQ_ZERO_EPS:
        return 1.0
    k_star = numer / denom
    if not math.isfinite(k_star) or k_star <= 0.0:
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
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
    bin_count_weighting: bool = False,
) -> EntryCalibrationEvaluation:
    """Evaluate radial fit between an experimental curve and a simulated RadialProfile."""
    valid_r, exp_raw, pred_raw, excluded_count = prepare_radial_comparison(
        r_exp_mm=r_exp_mm,
        y_exp_raw=y_exp_raw,
        sim_profile=sim_profile,
        wafer_radius_mm=wafer_radius_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )
    sw = compute_spatial_weights(valid_r, mode=spatial_weighting)
    if bin_count_weighting:
        sw = apply_bin_count_weighting(
            sw, valid_r, sim_profile, spatial_weighting=spatial_weighting
        )

    if normalization == "global_scale":
        eff_scale = (
            solve_global_scale_factor([(exp_raw, pred_raw, weight)], spatial_weights=[sw])
            if scale_factor is None
            else _validate_positive_finite(scale_factor, "scale_factor")
        )
        exp_eval = exp_raw.copy()
        pred_eval = pred_raw * eff_scale
    else:
        exp_eval = normalize_curve(exp_raw, normalization)
        pred_eval = normalize_curve(pred_raw, normalization)

    residuals = pred_eval - exp_eval
    rmse = float(math.sqrt(float(np.sum(sw * (residuals * residuals)))))
    mae = float(np.sum(sw * np.abs(residuals)))

    if normalization in ("mean", "minmax"):
        denom = 1.0
        nrmse = rmse
    else:
        w_abs_mean = float(np.sum(sw * np.abs(exp_raw)))
        w_mean_raw = float(np.sum(sw * exp_raw))
        w_std = float(math.sqrt(max(0.0, float(np.sum(sw * ((exp_raw - w_mean_raw) ** 2))))))
        denom = max(w_abs_mean, w_std, _ZERO_EPS)
        nrmse = rmse / denom

    ss_res = float(np.sum(sw * (residuals * residuals)))
    exp_w_mean = float(np.sum(sw * exp_eval))
    exp_centered = exp_eval - exp_w_mean
    ss_tot = float(np.sum(sw * (exp_centered * exp_centered)))
    if ss_tot <= _ZERO_EPS:
        r2 = 1.0 if ss_res <= _ZERO_EPS else 0.0
    else:
        r2 = 1.0 - (ss_res / ss_tot)

    exp_wiwnu_pct = compute_wiwnu_pct(exp_raw)
    pred_wiwnu_pct = compute_wiwnu_pct(pred_raw)
    wiwnu_delta_pct = (
        pred_wiwnu_pct - exp_wiwnu_pct
        if math.isfinite(exp_wiwnu_pct) and math.isfinite(pred_wiwnu_pct)
        else math.nan
    )
    zone_metrics = compute_zone_error_metrics(
        valid_r,
        residuals,
        denom,
        wafer_radius_mm=wafer_radius_mm,
        edge_exclusion_mm=edge_exclusion_mm,
        normalization=normalization,
        spatial_weights=sw,
    )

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
        spatial_weighting=spatial_weighting,
        exp_wiwnu_pct=exp_wiwnu_pct,
        pred_wiwnu_pct=pred_wiwnu_pct,
        wiwnu_delta_pct=wiwnu_delta_pct,
        zone_metrics=zone_metrics,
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
