"""Headless POR relative comparison, uniformity metrics, and 2D spatial diff analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.units import m_to_mm, mm_to_m
from eos_sim.physics.radial import RadialProfile, WaferGrid, compute_radial_profile
from eos_sim.physics.runner import SimulationResult

_ZERO_EPS = 1.0e-12


@dataclass(frozen=True)
class MetricSpec:
    """Metadata describing a comparable 2D simulation field."""

    key: str
    label: str
    unit: str


@dataclass(frozen=True)
class _MetricAccessor:
    spec: MetricSpec
    extractor: Callable[[SimulationResult], NDArray[np.float64]]
    is_available: Callable[[SimulationResult], bool]


def _extract_etching_field(result: SimulationResult) -> NDArray[np.float64]:
    etch_res = result.module_outputs.get("etching")
    if etch_res is None:
        raise ValueError("SimulationResult does not include 'etching' module output")
    return np.asarray(etch_res.final_etch_amount, dtype=np.float64)


def _extract_cleaning_dose_field(result: SimulationResult) -> NDArray[np.float64]:
    pre_res = result.module_outputs.get("pre")
    if pre_res is None:
        raise ValueError("SimulationResult does not include 'pre' module output")
    return np.asarray(pre_res.final_cleaning_dose, dtype=np.float64)


def _extract_surface_potential_field(result: SimulationResult) -> NDArray[np.float64]:
    chg_res = result.module_outputs.get("charging")
    if chg_res is None:
        raise ValueError("SimulationResult does not include 'charging' module output")
    return np.asarray(chg_res.final_surface_potential_v, dtype=np.float64)


_METRIC_ACCESSORS: dict[str, _MetricAccessor] = {
    "film_thickness_um": _MetricAccessor(
        spec=MetricSpec(key="film_thickness_um", label="Liquid Film Thickness", unit="um"),
        extractor=lambda r: np.asarray(r.final_film_thickness_um, dtype=np.float64),
        is_available=lambda _r: True,
    ),
    "wall_shear_pa": _MetricAccessor(
        spec=MetricSpec(key="wall_shear_pa", label="Wall Shear Stress", unit="Pa"),
        extractor=lambda r: np.asarray(r.final_wall_shear_pa, dtype=np.float64),
        is_available=lambda _r: True,
    ),
    "chemical_freshness": _MetricAccessor(
        spec=MetricSpec(key="chemical_freshness", label="Chemical Freshness", unit="-"),
        extractor=lambda r: np.asarray(r.final_chemical_freshness, dtype=np.float64),
        is_available=lambda _r: True,
    ),
    "velocity_mag_m_s": _MetricAccessor(
        spec=MetricSpec(key="velocity_mag_m_s", label="Velocity Magnitude", unit="m/s"),
        extractor=lambda r: np.asarray(r.final_velocity_mag_m_s, dtype=np.float64),
        is_available=lambda _r: True,
    ),
    "etching_amount": _MetricAccessor(
        spec=MetricSpec(key="etching_amount", label="Etching Amount", unit="a.u."),
        extractor=_extract_etching_field,
        is_available=lambda r: "etching" in r.module_outputs,
    ),
    "cleaning_dose": _MetricAccessor(
        spec=MetricSpec(key="cleaning_dose", label="Cleaning Dose", unit="a.u."),
        extractor=_extract_cleaning_dose_field,
        is_available=lambda r: "pre" in r.module_outputs,
    ),
    "surface_potential_v": _MetricAccessor(
        spec=MetricSpec(key="surface_potential_v", label="Surface Potential (KPFM)", unit="V"),
        extractor=_extract_surface_potential_field,
        is_available=lambda r: "charging" in r.module_outputs,
    ),
}

SUPPORTED_METRICS: dict[str, MetricSpec] = {
    key: acc.spec for key, acc in _METRIC_ACCESSORS.items()
}


def available_metrics_for_results(results: Sequence[SimulationResult]) -> list[str]:
    """Return metric keys available across every SimulationResult in results."""
    return [
        key
        for key, acc in _METRIC_ACCESSORS.items()
        if all(acc.is_available(res) for res in results)
    ]


def extract_result_field(
    result: SimulationResult, metric_key: str
) -> tuple[NDArray[np.float64], MetricSpec]:
    """Extract a named 2D output field and its metadata from a SimulationResult."""
    acc = _METRIC_ACCESSORS.get(metric_key)
    if acc is None:
        supported = ", ".join(sorted(SUPPORTED_METRICS))
        raise ValueError(f"Unknown metric_key {metric_key!r}; expected one of: {supported}")
    return acc.extractor(result), acc.spec


@dataclass(frozen=True)
class FieldUniformityStats:
    """Scalar uniformity and radial-zone statistics inside the valid wafer mask."""

    mean: float
    std: float
    min_val: float
    max_val: float
    range_val: float
    nu_pct: float
    three_sigma_pct: float
    center_mean: float
    middle_mean: float
    edge_mean: float
    valid_cell_count: int


@dataclass(frozen=True)
class CandidateComparison:
    """Comparison metrics, radial curves, and 2D spatial diff relative to a POR baseline."""

    recipe_name: str
    is_por: bool
    stats: FieldUniformityStats
    radial_profile: RadialProfile
    normalized_radial_to_por: NDArray[np.float64]
    relative_radial_delta_pct: NDArray[np.float64]
    mean_ratio_to_por: float
    mean_delta_pct: float
    center_delta_pct: float
    middle_delta_pct: float
    edge_delta_pct: float
    nu_pct_delta: float
    three_sigma_pct_delta: float
    diff_map_2d: NDArray[np.float64]
    diff_radial_profile: RadialProfile
    diff_abs_max: float
    diff_rmse: float
    diff_mae: float


@dataclass(frozen=True)
class PORComparisonReport:
    """Complete POR-referenced comparison report across one or more recipes."""

    metric_key: str
    metric_label: str
    metric_unit: str
    por_name: str
    grid: WaferGrid
    edge_exclusion_mm: float
    interval_mm: float
    por_stats: FieldUniformityStats
    por_radial_profile: RadialProfile
    por_field_2d: NDArray[np.float64]
    candidates: tuple[CandidateComparison, ...]

    def get_candidate(self, name: str) -> CandidateComparison:
        """Retrieve a comparison entry by recipe name."""
        for comp in self.candidates:
            if comp.recipe_name == name:
                return comp
        raise KeyError(f"Recipe {name!r} not found in comparison report")

    def summary_rows(self) -> list[dict[str, Any]]:
        """Return tabular summary rows suitable for CSV export or UI DataFrames."""
        rows: list[dict[str, Any]] = []
        for comp in self.candidates:
            st = comp.stats
            rows.append(
                {
                    "recipe_name": comp.recipe_name,
                    "is_por": comp.is_por,
                    "mean": st.mean,
                    "std": st.std,
                    "min": st.min_val,
                    "max": st.max_val,
                    "nu_pct": st.nu_pct,
                    "three_sigma_pct": st.three_sigma_pct,
                    "center_mean": st.center_mean,
                    "middle_mean": st.middle_mean,
                    "edge_mean": st.edge_mean,
                    "mean_ratio_to_por": comp.mean_ratio_to_por,
                    "mean_delta_pct": comp.mean_delta_pct,
                    "center_delta_pct": comp.center_delta_pct,
                    "middle_delta_pct": comp.middle_delta_pct,
                    "edge_delta_pct": comp.edge_delta_pct,
                    "nu_pct_delta": comp.nu_pct_delta,
                    "three_sigma_pct_delta": comp.three_sigma_pct_delta,
                    "diff_rmse": comp.diff_rmse,
                    "diff_mae": comp.diff_mae,
                    "diff_abs_max": comp.diff_abs_max,
                    "valid_cell_count": st.valid_cell_count,
                }
            )
        return rows


def build_valid_wafer_mask(grid: WaferGrid, edge_exclusion_mm: float = 0.0) -> NDArray[np.bool_]:
    """Return boolean mask of wafer cells strictly inside R - edge_exclusion_mm."""
    if edge_exclusion_mm < 0.0:
        raise ValueError(f"edge_exclusion_mm must be >= 0, got {edge_exclusion_mm}")
    ee_m = mm_to_m(edge_exclusion_mm)
    if ee_m >= grid.wafer_radius_m:
        raise ValueError(
            f"edge_exclusion_mm ({edge_exclusion_mm}) must be smaller than wafer radius "
            f"({m_to_mm(grid.wafer_radius_m):.2f} mm)"
        )
    return grid.valid_mask(edge_exclusion_mm)


def validate_grid_alignment(por_grid: WaferGrid, candidate_grid: WaferGrid) -> None:
    """Verify two WaferGrids share identical resolution, wafer radius, and coordinates."""
    if por_grid.resolution != candidate_grid.resolution:
        raise ValueError(
            f"Grid resolution mismatch: POR={por_grid.resolution}, "
            f"candidate={candidate_grid.resolution}"
        )
    if not math.isclose(por_grid.wafer_radius_m, candidate_grid.wafer_radius_m, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(
            f"Grid wafer_radius_m mismatch: POR={por_grid.wafer_radius_m}, "
            f"candidate={candidate_grid.wafer_radius_m}"
        )
    if not (
        np.allclose(por_grid.x_m, candidate_grid.x_m, atol=1e-12)
        and np.allclose(por_grid.y_m, candidate_grid.y_m, atol=1e-12)
    ):
        raise ValueError("Grid cell-center coordinates do not align with POR grid")


def _safe_masked_mean(field_2d: NDArray[np.float64], mask: NDArray[np.bool_]) -> float:
    if not np.any(mask):
        return math.nan
    vals = field_2d[mask]
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return math.nan
    return float(np.mean(finite))


def _safe_ratio(cand_val: float, por_val: float) -> float:
    if not (math.isfinite(cand_val) and math.isfinite(por_val)) or abs(por_val) <= _ZERO_EPS:
        return math.nan
    return cand_val / por_val


def _safe_delta_pct(cand_val: float, por_val: float) -> float:
    if not (math.isfinite(cand_val) and math.isfinite(por_val)) or abs(por_val) <= _ZERO_EPS:
        return math.nan
    return ((cand_val - por_val) / abs(por_val)) * 100.0


def compute_uniformity_stats(
    field_2d: NDArray[np.float64],
    grid: WaferGrid,
    *,
    edge_exclusion_mm: float = 0.0,
) -> FieldUniformityStats:
    """Compute NU%, 3-sigma%, min/max/mean, and Center/Middle/Edge zone means."""
    arr = np.asarray(field_2d, dtype=np.float64)
    if arr.shape != (grid.resolution, grid.resolution):
        raise ValueError(
            f"field_2d shape {arr.shape} does not match grid {(grid.resolution, grid.resolution)}"
        )

    valid_mask = build_valid_wafer_mask(grid, edge_exclusion_mm=edge_exclusion_mm)
    vals = arr[valid_mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("No finite cells available inside valid wafer mask")

    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals))
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))
    range_val = max_val - min_val

    if range_val == 0.0:
        nu_pct = 0.0
    elif abs(mean_val) <= _ZERO_EPS:
        nu_pct = math.nan
    else:
        nu_pct = (range_val / (2.0 * abs(mean_val))) * 100.0

    if std_val == 0.0:
        three_sigma_pct = 0.0
    elif abs(mean_val) <= _ZERO_EPS:
        three_sigma_pct = math.nan
    else:
        three_sigma_pct = (3.0 * std_val / abs(mean_val)) * 100.0

    valid_radius_m = grid.wafer_radius_m - mm_to_m(edge_exclusion_mm)
    r_third_m = valid_radius_m / 3.0
    center_mask = valid_mask & (grid.r_m <= r_third_m + 1.0e-12)
    middle_mask = valid_mask & (grid.r_m > r_third_m + 1.0e-12) & (grid.r_m <= 2.0 * r_third_m + 1.0e-12)
    edge_mask = valid_mask & (grid.r_m > 2.0 * r_third_m + 1.0e-12)

    return FieldUniformityStats(
        mean=mean_val,
        std=std_val,
        min_val=min_val,
        max_val=max_val,
        range_val=range_val,
        nu_pct=nu_pct,
        three_sigma_pct=three_sigma_pct,
        center_mean=_safe_masked_mean(arr, center_mask),
        middle_mean=_safe_masked_mean(arr, middle_mask),
        edge_mean=_safe_masked_mean(arr, edge_mask),
        valid_cell_count=int(vals.size),
    )


def _build_candidate_comparison(
    name: str,
    field_2d: NDArray[np.float64],
    is_por: bool,
    por_field_2d: NDArray[np.float64],
    por_stats: FieldUniformityStats,
    por_radial: RadialProfile,
    grid: WaferGrid,
    valid_mask: NDArray[np.bool_],
    edge_exclusion_mm: float,
    interval_mm: float,
) -> CandidateComparison:
    stats = compute_uniformity_stats(field_2d, grid, edge_exclusion_mm=edge_exclusion_mm)
    radial = compute_radial_profile(
        field_2d, grid, interval_mm=interval_mm, edge_exclusion_mm=edge_exclusion_mm
    )

    por_r = por_radial.mean
    cand_r = radial.mean
    valid_por_r = np.isfinite(por_r) & np.isfinite(cand_r) & (np.abs(por_r) > _ZERO_EPS)

    norm_radial = np.full_like(cand_r, np.nan, dtype=np.float64)
    delta_radial_pct = np.full_like(cand_r, np.nan, dtype=np.float64)
    np.divide(cand_r, por_r, out=norm_radial, where=valid_por_r)
    np.divide((cand_r - por_r) * 100.0, np.abs(por_r), out=delta_radial_pct, where=valid_por_r)

    raw_diff = field_2d - por_field_2d
    diff_map_2d = np.where(valid_mask, raw_diff, np.nan)
    diff_radial = compute_radial_profile(
        raw_diff, grid, interval_mm=interval_mm, edge_exclusion_mm=edge_exclusion_mm
    )

    valid_diffs = raw_diff[valid_mask]
    valid_diffs = valid_diffs[np.isfinite(valid_diffs)]
    if valid_diffs.size > 0:
        diff_abs_max = float(np.max(np.abs(valid_diffs)))
        diff_rmse = float(np.sqrt(np.mean(valid_diffs * valid_diffs)))
        diff_mae = float(np.mean(np.abs(valid_diffs)))
    else:
        diff_abs_max = math.nan
        diff_rmse = math.nan
        diff_mae = math.nan

    return CandidateComparison(
        recipe_name=name,
        is_por=is_por,
        stats=stats,
        radial_profile=radial,
        normalized_radial_to_por=norm_radial,
        relative_radial_delta_pct=delta_radial_pct,
        mean_ratio_to_por=_safe_ratio(stats.mean, por_stats.mean),
        mean_delta_pct=_safe_delta_pct(stats.mean, por_stats.mean),
        center_delta_pct=_safe_delta_pct(stats.center_mean, por_stats.center_mean),
        middle_delta_pct=_safe_delta_pct(stats.middle_mean, por_stats.middle_mean),
        edge_delta_pct=_safe_delta_pct(stats.edge_mean, por_stats.edge_mean),
        nu_pct_delta=stats.nu_pct - por_stats.nu_pct,
        three_sigma_pct_delta=stats.three_sigma_pct - por_stats.three_sigma_pct,
        diff_map_2d=diff_map_2d,
        diff_radial_profile=diff_radial,
        diff_abs_max=diff_abs_max,
        diff_rmse=diff_rmse,
        diff_mae=diff_mae,
    )


def compare_fields_against_por(
    por_name: str,
    por_field_2d: NDArray[np.float64],
    por_grid: WaferGrid,
    candidates: Sequence[tuple[str, NDArray[np.float64], WaferGrid]],
    *,
    metric_key: str = "custom",
    metric_label: str = "Field",
    metric_unit: str = "-",
    edge_exclusion_mm: float = 3.0,
    interval_mm: float = 2.0,
) -> PORComparisonReport:
    """Compare aligned 2D wafer fields against a designated POR baseline field."""
    por_arr = np.asarray(por_field_2d, dtype=np.float64)
    valid_mask = build_valid_wafer_mask(por_grid, edge_exclusion_mm=edge_exclusion_mm)
    por_stats = compute_uniformity_stats(por_arr, por_grid, edge_exclusion_mm=edge_exclusion_mm)
    por_radial = compute_radial_profile(
        por_arr, por_grid, interval_mm=interval_mm, edge_exclusion_mm=edge_exclusion_mm
    )

    seen_names: set[str] = {por_name}
    entries: list[CandidateComparison] = [
        _build_candidate_comparison(
            name=por_name,
            field_2d=por_arr,
            is_por=True,
            por_field_2d=por_arr,
            por_stats=por_stats,
            por_radial=por_radial,
            grid=por_grid,
            valid_mask=valid_mask,
            edge_exclusion_mm=edge_exclusion_mm,
            interval_mm=interval_mm,
        )
    ]

    for cand_name, cand_field, cand_grid in candidates:
        if cand_name in seen_names:
            raise ValueError(f"Duplicate recipe name in comparison: {cand_name!r}")
        seen_names.add(cand_name)
        validate_grid_alignment(por_grid, cand_grid)
        cand_arr = np.asarray(cand_field, dtype=np.float64)
        entries.append(
            _build_candidate_comparison(
                name=cand_name,
                field_2d=cand_arr,
                is_por=False,
                por_field_2d=por_arr,
                por_stats=por_stats,
                por_radial=por_radial,
                grid=por_grid,
                valid_mask=valid_mask,
                edge_exclusion_mm=edge_exclusion_mm,
                interval_mm=interval_mm,
            )
        )

    return PORComparisonReport(
        metric_key=metric_key,
        metric_label=metric_label,
        metric_unit=metric_unit,
        por_name=por_name,
        grid=por_grid,
        edge_exclusion_mm=float(edge_exclusion_mm),
        interval_mm=float(interval_mm),
        por_stats=por_stats,
        por_radial_profile=por_radial,
        por_field_2d=por_arr.copy(),
        candidates=tuple(entries),
    )


def compare_simulation_results(
    results: Sequence[SimulationResult],
    por_name: str,
    *,
    metric_key: str = "film_thickness_um",
    edge_exclusion_mm: float = 3.0,
    interval_mm: float = 2.0,
) -> PORComparisonReport:
    """Compare multiple SimulationResult runs against a chosen POR baseline."""
    if not results:
        raise ValueError("results must contain at least one SimulationResult")

    seen: set[str] = set()
    por_result: SimulationResult | None = None
    other_results: list[SimulationResult] = []
    for res in results:
        if res.recipe_name in seen:
            raise ValueError(f"Duplicate recipe_name in results: {res.recipe_name!r}")
        seen.add(res.recipe_name)
        if res.recipe_name == por_name:
            por_result = res
        else:
            other_results.append(res)

    if por_result is None:
        raise ValueError(f"POR recipe {por_name!r} not found among results: {sorted(seen)}")

    por_field, spec = extract_result_field(por_result, metric_key)
    cand_tuples = [
        (res.recipe_name, extract_result_field(res, metric_key)[0], res.grid)
        for res in other_results
    ]
    return compare_fields_against_por(
        por_name=por_result.recipe_name,
        por_field_2d=por_field,
        por_grid=por_result.grid,
        candidates=cand_tuples,
        metric_key=spec.key,
        metric_label=spec.label,
        metric_unit=spec.unit,
        edge_exclusion_mm=edge_exclusion_mm,
        interval_mm=interval_mm,
    )
