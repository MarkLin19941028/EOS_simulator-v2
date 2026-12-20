"""Interactive Plotly figure builders for Film Explorer and Spin-Dry diagnostics."""

from __future__ import annotations

from typing import Callable, Literal, Sequence

import numpy as np
import plotly.graph_objects as go  # type: ignore[import-untyped]
from plotly.subplots import make_subplots  # type: ignore[import-untyped]

from eos_sim.calibration.models import CalibrationResult, SensitivityReport
from eos_sim.core.models import Step
from eos_sim.core.units import m_to_mm
from eos_sim.physics.charging import ChargingResult
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.pre import PREResult
from eos_sim.physics.radial import RadialProfile, WaferGrid
from eos_sim.physics.runner import FilmKeyframe, TimeSeriesDiagnostics
from eos_sim.reporting.comparison import CandidateComparison, PORComparisonReport

_PALETTE = (
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
)


def _add_nozzle_marker(
    fig: go.Figure,
    pos_wafer_mm: tuple[float, float] | None,
    *,
    name: str,
    hover_label: str,
    color: str,
    size: int = 11,
) -> None:
    """Add a single wafer-frame nozzle position marker trace when present."""
    if pos_wafer_mm is None:
        return
    nx, ny = pos_wafer_mm
    fig.add_trace(
        go.Scatter(
            x=[nx],
            y=[ny],
            mode="markers",
            marker={"size": size, "color": color, "line": {"color": "#ffffff", "width": 2}},
            name=name,
            hovertemplate=f"{hover_label}<br>x: %{{x:.1f}} mm<br>y: %{{y:.1f}} mm<extra></extra>",
        )
    )


def build_film_heatmap_figure(
    keyframe: FilmKeyframe,
    grid: WaferGrid,
    *,
    vmax_um: float | None = None,
    nozzle_trail_wafer_mm: Sequence[tuple[float, float]] | None = None,
) -> go.Figure:
    """Build an interactive 2D wafer film thickness heatmap with Dry-out Front & nozzle overlay."""
    z_masked = np.where(grid.wafer_mask, keyframe.film_thickness_um.astype(np.float64), np.nan)
    x_mm = grid.x_1d_mm
    y_mm = grid.y_1d_mm
    r_mm = m_to_mm(grid.wafer_radius_m)

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=x_mm,
            y=y_mm,
            z=z_masked,
            colorscale="Viridis",
            zmin=0.0,
            zmax=vmax_um,
            colorbar={"title": "Thickness (um)"},
            hovertemplate="x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>h: %{z:.2f} um<extra></extra>",
            name="Film Thickness",
        )
    )

    if 0.0 < keyframe.wet_coverage_pct < 100.0:
        wet_z = np.where(grid.wafer_mask, keyframe.wet_mask.astype(np.float64), np.nan)
        fig.add_trace(
            go.Contour(
                x=x_mm,
                y=y_mm,
                z=wet_z,
                contours={"start": 0.5, "end": 0.5, "size": 1.0, "coloring": "none"},
                line={"color": "#ff3b30", "width": 2.5},
                showscale=False,
                hoverinfo="skip",
                name="Dry-out Front",
            )
        )

    # Wafer perimeter circle
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    fig.add_trace(
        go.Scatter(
            x=r_mm * np.cos(theta),
            y=r_mm * np.sin(theta),
            mode="lines",
            line={"color": "rgba(220, 225, 235, 0.7)", "width": 1.5},
            hoverinfo="skip",
            name="Wafer Edge",
        )
    )

    if nozzle_trail_wafer_mm:
        tx = [pt[0] for pt in nozzle_trail_wafer_mm]
        ty = [pt[1] for pt in nozzle_trail_wafer_mm]
        fig.add_trace(
            go.Scatter(
                x=tx,
                y=ty,
                mode="lines",
                line={"color": "rgba(255, 165, 0, 0.6)", "width": 1.5, "dash": "dot"},
                name="Nozzle Trajectory",
            )
        )

    _add_nozzle_marker(
        fig,
        keyframe.nozzle_pos_wafer_mm,
        name="Active Nozzle",
        hover_label="Nozzle (wafer frame)",
        color="#ff9500",
        size=11,
    )
    _add_nozzle_marker(
        fig,
        keyframe.side_nozzle_pos_wafer_mm,
        name="Side Nozzle",
        hover_label="Side Nozzle (wafer frame)",
        color="#f43f5e",
        size=10,
    )

    fig.update_layout(
        title=(
            f"2D Liquid Film Thickness — t = {keyframe.time_s:.2f} s | "
            f"{keyframe.rpm:.0f} RPM | Wet {keyframe.wet_coverage_pct:.1f}%"
        ),
        xaxis={
            "title": "Wafer X (mm)",
            "range": [-r_mm * 1.05, r_mm * 1.05],
            "constrain": "domain",
        },
        yaxis={
            "title": "Wafer Y (mm)",
            "range": [-r_mm * 1.05, r_mm * 1.05],
            "scaleanchor": "x",
            "scaleratio": 1.0,
        },
        height=540,
        margin={"l": 50, "r": 30, "t": 55, "b": 50},
    )
    return fig


def build_radial_profile_figure(
    profile: RadialProfile,
    *,
    title: str = "1D Radial Film Thickness Profile",
    y_label: str = "Film Thickness (um)",
    clamp_lower_zero: bool = True,
) -> go.Figure:
    """Build an interactive 1D radial profile plot with +/- 1 sigma shaded band."""
    valid = ~np.isnan(profile.mean)
    r_v = profile.r_centers_mm[valid]
    mean_v = profile.mean[valid]
    std_v = profile.std[valid]
    upper = mean_v + std_v
    lower = np.maximum(0.0, mean_v - std_v) if clamp_lower_zero else (mean_v - std_v)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([r_v, r_v[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(31, 119, 180, 0.18)",
            line={"color": "rgba(255,255,255,0)"},
            hoverinfo="skip",
            name="±1 Std Dev",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=r_v,
            y=mean_v,
            mode="lines+markers",
            line={"color": "#1f77b4", "width": 2.5},
            marker={"size": 4},
            name="Radial Mean",
            hovertemplate="r: %{x:.1f} mm<br>mean: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Radius (mm)",
        yaxis_title=y_label,
        height=380,
        margin={"l": 50, "r": 25, "t": 45, "b": 45},
    )
    return fig


def build_spin_dry_timeseries_figure(ts: TimeSeriesDiagnostics) -> go.Figure:
    """Build an interactive time-series plot of Wet Coverage Ratio and Dry-out Front Radius."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.wet_coverage_pct,
            mode="lines",
            line={"color": "#2ca02c", "width": 2.5},
            name="Wet Coverage (%)",
            yaxis="y1",
            hovertemplate="t: %{x:.2f} s<br>Wet: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts.time_s,
            y=ts.dry_out_front_radius_mm,
            mode="lines",
            line={"color": "#d62728", "width": 2.0, "dash": "dash"},
            name="Dry-out Front Radius (mm)",
            yaxis="y2",
            hovertemplate="t: %{x:.2f} s<br>Front r: %{y:.1f} mm<extra></extra>",
        )
    )

    if ts.dry_out_timestamp_s is not None:
        fig.add_vline(
            x=ts.dry_out_timestamp_s,
            line_dash="dot",
            line_color="#666666",
            annotation_text=(
                f"Dry-out: {ts.dry_out_time_s:.2f}s"
                if ts.dry_out_time_s is not None
                else "Dry-out"
            ),
            annotation_position="top right",
        )

    r_max = (
        float(np.nanmax(ts.dry_out_front_radius_mm))
        if ts.dry_out_front_radius_mm.size > 0 and not np.all(np.isnan(ts.dry_out_front_radius_mm))
        else 150.0
    )
    yaxis2_max = max(10.0, r_max * 1.07)

    fig.update_layout(
        title="Spin-Dry Wet Coverage & Dry-out Front Evolution",
        xaxis_title="Time (s)",
        yaxis={"title": "Wet Coverage (%)", "range": [-2.0, 105.0]},
        yaxis2={
            "title": "Dry-out Front Radius (mm)",
            "overlaying": "y",
            "side": "right",
            "range": [0.0, yaxis2_max],
        },
        height=380,
        margin={"l": 50, "r": 55, "t": 45, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


_RADIAL_MODE_SPECS: dict[
    Literal["absolute", "normalized_to_por", "delta_pct", "diff"],
    tuple[
        Callable[[PORComparisonReport], str],
        Callable[[PORComparisonReport], str],
        float | None,
        Callable[[CandidateComparison], np.ndarray],
    ],
] = {
    "absolute": (
        lambda r: f"1D Radial {r.metric_label} Comparison",
        lambda r: f"{r.metric_label} ({r.metric_unit})",
        None,
        lambda c: c.radial_profile.mean,
    ),
    "normalized_to_por": (
        lambda r: f"1D Radial {r.metric_label} — Normalized to POR ({r.por_name})",
        lambda _r: "Normalized to POR (Ratio)",
        1.0,
        lambda c: c.normalized_radial_to_por,
    ),
    "delta_pct": (
        lambda r: f"1D Radial {r.metric_label} — Relative Delta vs POR ({r.por_name})",
        lambda _r: "Relative Delta vs POR (%)",
        0.0,
        lambda c: c.relative_radial_delta_pct,
    ),
    "diff": (
        lambda r: f"1D Radial {r.metric_label} — Diff (Candidate - POR)",
        lambda r: f"Difference vs POR ({r.metric_unit})",
        0.0,
        lambda c: c.diff_radial_profile.mean,
    ),
}


def build_multi_recipe_radial_figure(
    report: PORComparisonReport,
    *,
    mode: Literal["absolute", "normalized_to_por", "delta_pct", "diff"] = "absolute",
    selected_recipes: Sequence[str] | None = None,
) -> go.Figure:
    """Build an interactive multi-recipe 1D radial comparison chart anchored to POR."""
    spec = _RADIAL_MODE_SPECS.get(mode)
    if spec is None:
        raise ValueError(f"Unsupported radial comparison mode: {mode!r}")
    title_fn, y_label_fn, baseline_y, y_getter = spec
    title = title_fn(report)
    y_label = y_label_fn(report)

    selected_set = set(selected_recipes) if selected_recipes is not None else None
    fig = go.Figure()

    cand_color_idx = 0
    for comp in report.candidates:
        if selected_set is not None and (not comp.is_por) and (comp.recipe_name not in selected_set):
            continue

        y_vals = y_getter(comp)
        r_vals = comp.radial_profile.r_centers_mm
        valid = np.isfinite(y_vals)

        if comp.is_por:
            trace_name = f"{comp.recipe_name} (POR)"
            line_style = {"color": "#111827", "width": 3.0}
            marker_size = 5
        else:
            trace_name = comp.recipe_name
            color = _PALETTE[cand_color_idx % len(_PALETTE)]
            cand_color_idx += 1
            line_style = {"color": color, "width": 2.2}
            marker_size = 4

        fig.add_trace(
            go.Scatter(
                x=r_vals[valid],
                y=y_vals[valid],
                mode="lines+markers",
                line=line_style,
                marker={"size": marker_size},
                name=trace_name,
                hovertemplate=(
                    f"{trace_name}<br>r: %{{x:.1f}} mm<br>val: %{{y:.4g}}<extra></extra>"
                ),
            )
        )

    if baseline_y is not None:
        fig.add_hline(
            y=baseline_y,
            line_dash="dash",
            line_color="#6b7280",
            line_width=1.3,
        )

    valid_r_mm = max(0.0, m_to_mm(report.grid.wafer_radius_m) - report.edge_exclusion_mm)
    if valid_r_mm > 0.0:
        for frac, label in ((1.0 / 3.0, "Middle"), (2.0 / 3.0, "Edge")):
            fig.add_vline(
                x=valid_r_mm * frac,
                line_dash="dot",
                line_color="rgba(107, 114, 128, 0.45)",
                annotation_text=label,
                annotation_position="top right",
            )

    fig.update_layout(
        title=title,
        xaxis_title="Radius (mm)",
        yaxis_title=y_label,
        height=420,
        margin={"l": 55, "r": 25, "t": 55, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def _add_wafer_overlays_and_layout(
    fig: go.Figure,
    grid: WaferGrid,
    *,
    title: str,
    nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    edge_exclusion_mm: float = 0.0,
    ee_line_color: str = "rgba(255, 165, 0, 0.85)",
    nozzle_color: str = "#00d4ff",
    side_nozzle_color: str = "#f43f5e",
    height: int = 520,
) -> None:
    """Add wafer perimeter, optional edge-exclusion ring, nozzle marker, and square axes."""
    r_mm = m_to_mm(grid.wafer_radius_m)
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    fig.add_trace(
        go.Scatter(
            x=r_mm * np.cos(theta),
            y=r_mm * np.sin(theta),
            mode="lines",
            line={"color": "rgba(220, 225, 235, 0.75)", "width": 1.5},
            hoverinfo="skip",
            name="Wafer Edge",
        )
    )

    if edge_exclusion_mm > 0.0:
        valid_r_mm = max(0.0, r_mm - edge_exclusion_mm)
        fig.add_trace(
            go.Scatter(
                x=valid_r_mm * np.cos(theta),
                y=valid_r_mm * np.sin(theta),
                mode="lines",
                line={"color": ee_line_color, "width": 1.5, "dash": "dash"},
                hoverinfo="skip",
                name=f"Edge Exclusion ({edge_exclusion_mm:.1f} mm)",
            )
        )

    _add_nozzle_marker(
        fig,
        nozzle_pos_wafer_mm,
        name="Active Nozzle",
        hover_label="Nozzle (wafer frame)",
        color=nozzle_color,
        size=11,
    )
    _add_nozzle_marker(
        fig,
        side_nozzle_pos_wafer_mm,
        name="Side Nozzle",
        hover_label="Side Nozzle (wafer frame)",
        color=side_nozzle_color,
        size=10,
    )

    fig.update_layout(
        title=title,
        xaxis={
            "title": "Wafer X (mm)",
            "range": [-r_mm * 1.05, r_mm * 1.05],
            "constrain": "domain",
        },
        yaxis={
            "title": "Wafer Y (mm)",
            "range": [-r_mm * 1.05, r_mm * 1.05],
            "scaleanchor": "x",
            "scaleratio": 1.0,
        },
        height=height,
        margin={"l": 50, "r": 30, "t": 55, "b": 50},
    )


def build_diff_map_2d_figure(
    report: PORComparisonReport,
    candidate_name: str,
    *,
    symmetric_scale: bool = True,
    zmax_abs: float | None = None,
) -> go.Figure:
    """Build an interactive diverging 2D spatial diff heatmap (Candidate - POR)."""
    comp = report.get_candidate(candidate_name)
    grid = report.grid
    x_mm = grid.x_1d_mm
    y_mm = grid.y_1d_mm

    zmin: float | None = None
    zmax: float | None = None
    if zmax_abs is not None:
        bound = max(1.0e-12, abs(float(zmax_abs)))
        zmin, zmax = -bound, bound
    elif symmetric_scale:
        finite = comp.diff_map_2d[np.isfinite(comp.diff_map_2d)]
        raw_max = float(np.max(np.abs(finite))) if finite.size > 0 else 0.0
        bound = raw_max if raw_max > 0.0 else 1.0
        zmin, zmax = -bound, bound

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=x_mm,
            y=y_mm,
            z=comp.diff_map_2d,
            colorscale="RdBu_r",
            zmid=0.0,
            zmin=zmin,
            zmax=zmax,
            colorbar={"title": f"Diff ({report.metric_unit})"},
            hovertemplate=(
                "x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>"
                f"Δ ({report.metric_unit}): %{{z:+.4g}}<extra></extra>"
            ),
            name=f"{comp.recipe_name} - {report.por_name}",
        )
    )
    _add_wafer_overlays_and_layout(
        fig,
        grid,
        title=(
            f"2D Spatial Diff: {comp.recipe_name} − {report.por_name} "
            f"({report.metric_label})"
        ),
        edge_exclusion_mm=report.edge_exclusion_mm,
        ee_line_color="rgba(234, 88, 12, 0.85)",
    )
    return fig


def build_etching_heatmap_figure(
    field_2d: np.ndarray,
    grid: WaferGrid,
    *,
    title: str = "2D Etching Amount",
    vmax: float | None = None,
    nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    edge_exclusion_mm: float = 0.0,
) -> go.Figure:
    """Build an interactive 2D Etching Amount wafer heatmap with edge/nozzle overlays."""
    z_masked = np.where(grid.wafer_mask, np.asarray(field_2d, dtype=np.float64), np.nan)
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=grid.x_1d_mm,
            y=grid.y_1d_mm,
            z=z_masked,
            colorscale="Plasma",
            zmin=0.0,
            zmax=vmax,
            colorbar={"title": "Etching (a.u.)"},
            hovertemplate="x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>etch: %{z:.4g}<extra></extra>",
            name="Etching Amount",
        )
    )
    _add_wafer_overlays_and_layout(
        fig,
        grid,
        title=title,
        nozzle_pos_wafer_mm=nozzle_pos_wafer_mm,
        side_nozzle_pos_wafer_mm=side_nozzle_pos_wafer_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )
    return fig


def build_etching_evolution_figure(etch_result: EtchingResult) -> go.Figure:
    """Build an interactive time-series plot of cumulative mean Etching Amount."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=etch_result.time_s,
            y=etch_result.mean_etch_history,
            mode="lines",
            line={"color": "#d97706", "width": 2.5},
            name="Mean Etching Amount",
            hovertemplate="t: %{x:.2f} s<br>Mean Etch: %{y:.4g}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Cumulative Mean Etching Evolution",
        xaxis_title="Time (s)",
        yaxis_title="Mean Etching Amount (a.u.)",
        height=380,
        margin={"l": 50, "r": 25, "t": 45, "b": 45},
    )
    return fig


def build_pre_defect_map_figure(
    dose_2d: np.ndarray,
    defect_x_mm: np.ndarray,
    defect_y_mm: np.ndarray,
    defect_state: np.ndarray,
    grid: WaferGrid,
    *,
    title: str = "2D Cleaning Dose & Defect Map",
    vmax_dose: float | None = None,
    nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    edge_exclusion_mm: float = 0.0,
    max_scatter_points: int | None = None,
) -> go.Figure:
    """Build an interactive 2D Cleaning Dose heatmap overlaid with remaining defect states."""
    z_masked = np.where(grid.wafer_mask, np.asarray(dose_2d, dtype=np.float64), np.nan)
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=grid.x_1d_mm,
            y=grid.y_1d_mm,
            z=z_masked,
            colorscale="Viridis",
            zmin=0.0,
            zmax=vmax_dose,
            colorbar={"title": "Cleaning Dose (a.u.)"},
            hovertemplate="x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>dose: %{z:.4g}<extra></extra>",
            name="Cleaning Dose",
        )
    )

    states = np.asarray(defect_state)
    xs = np.asarray(defect_x_mm)
    ys = np.asarray(defect_y_mm)
    for st_val, st_label, color in (
        (0, "Attached Defects", "#ef4444"),
        (1, "Suspended Defects", "#38bdf8"),
    ):
        idx = np.nonzero(states == st_val)[0]
        if idx.size == 0:
            continue
        if max_scatter_points is not None and idx.size > max_scatter_points:
            step = max(1, idx.size // max_scatter_points)
            idx = idx[::step]
        fig.add_trace(
            go.Scattergl(
                x=xs[idx],
                y=ys[idx],
                mode="markers",
                marker={"size": 4, "color": color, "opacity": 0.78},
                name=f"{st_label} ({int(np.count_nonzero(states == st_val))})",
                hovertemplate=(
                    f"{st_label}<br>x: %{{x:.1f}} mm<br>y: %{{y:.1f}} mm<extra></extra>"
                ),
            )
        )

    _add_wafer_overlays_and_layout(
        fig,
        grid,
        title=title,
        nozzle_pos_wafer_mm=nozzle_pos_wafer_mm,
        side_nozzle_pos_wafer_mm=side_nozzle_pos_wafer_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )
    return fig


def build_pre_evolution_figure(pre_result: PREResult) -> go.Figure:
    """Build an interactive time-series plot of Particle Removal Efficiency (PRE%)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pre_result.time_s,
            y=pre_result.pre_pct_history,
            mode="lines",
            line={"color": "#2563eb", "width": 2.5},
            name="PRE (%)",
            hovertemplate="t: %{x:.2f} s<br>PRE: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Cumulative Particle Removal Efficiency (PRE%)",
        xaxis_title="Time (s)",
        yaxis={"title": "PRE (%)", "range": [-2.0, 105.0]},
        height=380,
        margin={"l": 50, "r": 25, "t": 45, "b": 45},
    )
    return fig


def build_charging_heatmap_figure(
    potential_v_2d: np.ndarray,
    grid: WaferGrid,
    *,
    title: str = "2D Surface Potential (KPFM)",
    vmax_abs_v: float | None = None,
    nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None,
    edge_exclusion_mm: float = 0.0,
) -> go.Figure:
    """Build an interactive diverging 2D KPFM Surface Potential heatmap centered at 0 V."""
    arr = np.asarray(potential_v_2d, dtype=np.float64)
    z_masked = np.where(grid.wafer_mask, arr, np.nan)
    if vmax_abs_v is not None:
        bound = max(1.0e-6, abs(float(vmax_abs_v)))
    else:
        finite = z_masked[np.isfinite(z_masked)]
        raw_max = float(np.max(np.abs(finite))) if finite.size > 0 else 0.0
        bound = raw_max if raw_max > 0.0 else 1.0

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=grid.x_1d_mm,
            y=grid.y_1d_mm,
            z=z_masked,
            colorscale="RdBu_r",
            zmid=0.0,
            zmin=-bound,
            zmax=bound,
            colorbar={"title": "Potential (V)"},
            hovertemplate="x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>V: %{z:+.3g} V<extra></extra>",
            name="Surface Potential (V)",
        )
    )
    _add_wafer_overlays_and_layout(
        fig,
        grid,
        title=title,
        nozzle_pos_wafer_mm=nozzle_pos_wafer_mm,
        side_nozzle_pos_wafer_mm=side_nozzle_pos_wafer_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    )
    return fig


def build_charging_evolution_figure(charging_result: ChargingResult) -> go.Figure:
    """Build an interactive time-series plot of Mean and Max |V| Surface Potential."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=charging_result.time_s,
            y=charging_result.mean_potential_history_v,
            mode="lines",
            line={"color": "#1d4ed8", "width": 2.5},
            name="Mean Potential (V)",
            hovertemplate="t: %{x:.2f} s<br>Mean: %{y:+.3g} V<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=charging_result.time_s,
            y=charging_result.max_abs_potential_history_v,
            mode="lines",
            line={"color": "#dc2626", "width": 2.0, "dash": "dash"},
            name="Max |Potential| (V)",
            hovertemplate="t: %{x:.2f} s<br>Max |V|: %{y:.3g} V<extra></extra>",
        )
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6b7280", line_width=1.0)
    fig.update_layout(
        title="Surface Potential (KPFM) Evolution",
        xaxis_title="Time (s)",
        yaxis_title="Surface Potential (V)",
        height=380,
        margin={"l": 50, "r": 25, "t": 45, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_calibration_history_figure(result: CalibrationResult) -> go.Figure:
    """Build Optuna optimization history plot (trial NRMSE, running best, and baseline)."""
    fig = go.Figure()
    trials = [rec.trial_number + 1 for rec in result.trial_history]
    losses = [rec.train_loss for rec in result.trial_history]
    bests = [rec.best_so_far for rec in result.trial_history]

    fig.add_trace(
        go.Scatter(
            x=trials,
            y=losses,
            mode="markers",
            marker={"size": 8, "color": "#60a5fa", "opacity": 0.75},
            name="Trial Train NRMSE",
            hovertemplate="Trial %{x}<br>Train NRMSE: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trials,
            y=bests,
            mode="lines+markers",
            line={"color": "#2563eb", "width": 2.5},
            marker={"size": 5},
            name="Best-so-far NRMSE",
            hovertemplate="Trial %{x}<br>Best NRMSE: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=result.baseline_train_nrmse,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Baseline ({result.baseline_train_nrmse:.4f})",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Optuna Calibration History ({result.target}, norm={result.normalization})",
        xaxis_title="Trial",
        yaxis_title="Weighted Train NRMSE",
        height=360,
        margin={"l": 55, "r": 25, "t": 50, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
    )
    return fig


def build_sensitivity_bar_figure(report: SensitivityReport) -> go.Figure:
    """Build a horizontal bar chart ranking OAT parameter sensitivity scores."""
    items_asc = sorted(report.items, key=lambda item: item.sensitivity_score)
    labels = [
        f"#{item.rank} {item.label}" + (" [log]" if item.use_log_scale else "")
        for item in items_asc
    ]
    scores = [item.sensitivity_score for item in items_asc]
    deltas = [item.delta_loss for item in items_asc]
    shifts = [item.profile_shift for item in items_asc]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker={"color": "#0284c7"},
            customdata=np.column_stack([deltas, shifts]) if items_asc else None,
            hovertemplate=(
                "%{y}<br>Score: %{x:.4f}<br>"
                "Max |ΔNRMSE|: %{customdata[0]:.4f}<br>"
                "Profile Shift: %{customdata[1]:.4f}<extra></extra>"
            ),
            name="OAT Sensitivity",
        )
    )
    fig.update_layout(
        title=(
            f"OAT Parameter Sensitivity Ranking ({report.target}, "
            f"norm={report.normalization}, edge_excl={report.edge_exclusion_mm:.1f} mm)"
        ),
        xaxis_title="Sensitivity Score (|ΔNRMSE| + 0.5 × Profile Shift)",
        yaxis_title="Parameter",
        height=max(300, 65 * len(items_asc) + 110),
        margin={"l": 210, "r": 25, "t": 50, "b": 45},
    )
    return fig


def build_calibration_fit_figure(
    result: CalibrationResult, *, use_normalized: bool = True
) -> go.Figure:
    """Build 1D radial comparison of Experimental vs Calibrated & Baseline predictions."""
    fig = go.Figure()
    all_pairs = [
        (ev, base_ev)
        for ev, base_ev in zip(result.train_evaluations, result.baseline_train_evaluations)
    ] + [
        (ev, base_ev)
        for ev, base_ev in zip(
            result.validation_evaluations, result.baseline_validation_evaluations
        )
    ]

    for idx, (ev, base_ev) in enumerate(all_pairs):
        color = _PALETTE[idx % len(_PALETTE)]
        tag = f"{ev.entry_name} [{ev.split}]"
        exp_y = ev.exp_eval if use_normalized else ev.exp_raw
        pred_y = ev.pred_eval if use_normalized else ev.pred_raw
        base_y = base_ev.pred_eval if use_normalized else base_ev.pred_raw

        fig.add_trace(
            go.Scatter(
                x=ev.r_mm,
                y=exp_y,
                mode="markers",
                marker={"size": 7, "color": color, "symbol": "circle-open" if ev.split == "validation" else "circle"},
                name=f"{tag} Exp",
                hovertemplate=f"{tag} Exp<br>r: %{{x:.1f}} mm<br>y: %{{y:.4g}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ev.r_mm,
                y=pred_y,
                mode="lines",
                line={"color": color, "width": 2.5},
                name=f"{tag} Calibrated (NRMSE={ev.nrmse:.3f})",
                hovertemplate=f"{tag} Calibrated<br>r: %{{x:.1f}} mm<br>y: %{{y:.4g}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=base_ev.r_mm,
                y=base_y,
                mode="lines",
                line={"color": color, "width": 1.5, "dash": "dot"},
                name=f"{tag} Baseline",
                hovertemplate=f"{tag} Baseline<br>r: %{{x:.1f}} mm<br>y: %{{y:.4g}}<extra></extra>",
            )
        )

    y_label = (
        f"Normalized Value ({result.normalization})"
        if (use_normalized and result.normalization != "none")
        else "Predicted / Experimental Value"
    )
    fig.update_layout(
        title=f"Calibration Radial Fit ({result.target}, Edge Exclusion = {result.edge_exclusion_mm:.1f} mm)",
        xaxis_title="Wafer Radius r (mm)",
        yaxis_title=y_label,
        height=430,
        margin={"l": 55, "r": 25, "t": 50, "b": 45},
    )
    return fig


def build_calibration_residual_figure(
    result: CalibrationResult, *, wafer_radius_mm: float = 150.0
) -> go.Figure:
    """Build 2-panel residual diagnostic figure (Predicted vs Exp, and Radial Residuals)."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Predicted vs Experimental (Calibrated)",
            "Radial Residuals (Pred − Exp)",
        ),
        horizontal_spacing=0.12,
    )

    all_evals = list(result.train_evaluations) + list(result.validation_evaluations)
    all_vals: list[float] = []
    for idx, ev in enumerate(all_evals):
        color = "#2563eb" if ev.split == "train" else "#ea580c"
        symbol = "circle" if ev.split == "train" else "diamond"
        label = f"{ev.entry_name} [{ev.split}]"
        all_vals.extend(ev.exp_eval.tolist())
        all_vals.extend(ev.pred_eval.tolist())

        fig.add_trace(
            go.Scatter(
                x=ev.exp_eval,
                y=ev.pred_eval,
                mode="markers",
                marker={"size": 7, "color": color, "symbol": symbol},
                name=label,
                legendgroup=label,
                hovertemplate=f"{label}<br>Exp: %{{x:.4g}}<br>Pred: %{{y:.4g}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ev.r_mm,
                y=ev.residuals,
                mode="lines+markers",
                line={"color": color, "width": 1.8, "dash": "solid" if ev.split == "train" else "dash"},
                marker={"size": 6, "color": color, "symbol": symbol},
                name=label,
                legendgroup=label,
                showlegend=False,
                hovertemplate=f"{label}<br>r: %{{x:.1f}} mm<br>Residual: %{{y:+.4g}}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    if all_vals:
        lo = min(all_vals)
        hi = max(all_vals)
        if lo == hi:
            lo -= 0.5
            hi += 0.5
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line={"color": "#6b7280", "width": 1.5, "dash": "dash"},
                name="Ideal y = x",
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=0.0, line_dash="dash", line_color="#6b7280", line_width=1.2, row=1, col=2)
    if result.edge_exclusion_mm > 0.0:
        valid_r = max(0.0, wafer_radius_mm - result.edge_exclusion_mm)
        fig.add_vrect(
            x0=valid_r,
            x1=wafer_radius_mm,
            fillcolor="rgba(220, 38, 38, 0.12)",
            line_width=0,
            annotation_text="Edge Exclusion",
            annotation_position="top left",
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Experimental", row=1, col=1)
    fig.update_yaxes(title_text="Predicted", row=1, col=1)
    fig.update_xaxes(title_text="Wafer Radius r (mm)", range=[0.0, wafer_radius_mm], row=1, col=2)
    fig.update_yaxes(title_text="Residual (Pred − Exp)", row=1, col=2)
    fig.update_layout(
        title=f"Calibration Residual Diagnostics (Train NRMSE={result.best_train_nrmse:.4f})",
        height=420,
        margin={"l": 55, "r": 25, "t": 65, "b": 45},
    )
    return fig


def build_sweep_steps_figure(
    steps: Sequence[Step],
    *,
    process_index: int | None = None,
) -> go.Figure:
    """Build a real-time line chart of Nozzle Sweep Steps (Pos vs. Speed)."""
    x = [float(s.pos) for s in steps]
    y = [float(s.speed) for s in steps]
    labels = [str(i + 1) for i in range(len(steps))]

    fig = go.Figure()
    if steps:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                text=labels,
                textposition="top center",
                mode="lines+markers+text",
                line={"color": "#4ce8ff", "width": 2.5},
                marker={"size": 8, "color": "#ff9500", "line": {"color": "#ffffff", "width": 1.5}},
                name="Sweep Profile",
                hovertemplate="Step %{text}<br>Pos: %{x:.1f}%<br>Speed: %{y:.1f}%<extra></extra>",
            )
        )

    title = (
        f"Process {process_index + 1} Sweep Profile"
        if process_index is not None
        else "Nozzle Sweep Profile"
    )
    fig.update_layout(
        title=title,
        xaxis={
            "title": "Pos (%)",
            "range": [-100.0, 100.0],
            "dtick": 25,
            "zeroline": True,
            "zerolinecolor": "rgba(200, 200, 200, 0.4)",
        },
        yaxis={
            "title": "Speed (%)",
            "range": [0.0, 100.0],
            "fixedrange": True,
            "dtick": 20,
        },
        height=240,
        margin={"l": 45, "r": 16, "t": 34, "b": 40},
        showlegend=False,
    )
    return fig
