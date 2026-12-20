"""Headless CSV and pure OO Matplotlib PNG report exporters."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import KinematicsState, build_kinematics_timeline
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.core.units import m_to_mm
from eos_sim.physics.charging import ChargingResult
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.pre import PREResult
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.comparison import PORComparisonReport


def export_preview_radial_csv(
    filepath: str | Path,
    *,
    r_centers_mm: Sequence[float],
    mean_um: Sequence[float],
    std_um: Sequence[float],
    time_s: float = 0.0,
    time_label: str | None = None,
    counts: Sequence[int] | None = None,
) -> Path:
    """Write a 1D radial film profile (snapshot or process average) from live preview to CSV."""
    del counts  # Kept for signature compatibility; cell_count is omitted from output.
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "radius_mm",
                "film_thickness_mean_um",
                "film_thickness_std_um",
            ]
        )
        t_str = time_label if time_label is not None else f"{float(time_s):.4f}"
        n = min(len(r_centers_mm), len(mean_um), len(std_um))
        for idx in range(n):
            writer.writerow(
                [
                    t_str,
                    f"{float(r_centers_mm[idx]):.4f}",
                    f"{float(mean_um[idx]):.6g}",
                    f"{float(std_um[idx]):.6g}",
                ]
            )
    return path


def export_explorer_radial_csv(
    filepath: str | Path,
    *,
    r_centers_mm: Sequence[float],
    mean_vals: Sequence[float],
    std_vals: Sequence[float],
    value_col_prefix: str,
    time_s: float = 0.0,
    time_label: str | None = None,
) -> Path:
    """Write a 1D radial distribution snapshot or final profile from an explorer to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "radius_mm",
                f"{value_col_prefix}_mean",
                f"{value_col_prefix}_std",
            ]
        )
        t_str = time_label if time_label is not None else f"{float(time_s):.4f}"
        n = min(len(r_centers_mm), len(mean_vals), len(std_vals))
        for idx in range(n):
            writer.writerow(
                [
                    t_str,
                    f"{float(r_centers_mm[idx]):.4f}",
                    f"{float(mean_vals[idx]):.6g}",
                    f"{float(std_vals[idx]):.6g}",
                ]
            )
    return path


def export_explorer_cumulative_csv(
    filepath: str | Path,
    *,
    times_s: Sequence[float],
    primary_vals: Sequence[float],
    primary_col: str,
    secondary_vals: Sequence[float] | None = None,
    secondary_col: str | None = None,
    extra_columns: Sequence[tuple[str, Sequence[float]]] | None = None,
    max_time_s: float | None = None,
) -> Path:
    """Write cumulative / time-evolution series to CSV, optionally truncated at max_time_s."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    has_sec = secondary_vals is not None and secondary_col is not None
    extras = [(name, seq) for name, seq in (extra_columns or ()) if seq is not None]
    n = min(len(times_s), len(primary_vals))
    if has_sec and secondary_vals is not None:
        n = min(n, len(secondary_vals))
    for _, seq in extras:
        n = min(n, len(seq))

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        header = ["time_s", primary_col]
        if has_sec and secondary_col is not None:
            header.append(secondary_col)
        for col_name, _ in extras:
            header.append(col_name)
        writer.writerow(header)

        wrote_any = False
        for idx in range(n):
            t_val = float(times_s[idx])
            if max_time_s is not None and wrote_any and t_val > float(max_time_s) + 1.0e-9:
                break
            row = [f"{t_val:.4f}", f"{float(primary_vals[idx]):.6g}"]
            if has_sec and secondary_vals is not None:
                row.append(f"{float(secondary_vals[idx]):.6g}")
            for _, seq in extras:
                row.append(f"{float(seq[idx]):.6g}")
            writer.writerow(row)
            wrote_any = True
    return path


def export_radial_profile_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write radially binned film, shear, and freshness statistics to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof_h = result.radial_film_thickness_um
    prof_tau = result.radial_wall_shear_pa
    prof_c = result.radial_chemical_freshness

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "radius_mm",
                "film_thickness_mean_um",
                "film_thickness_std_um",
                "wall_shear_mean_pa",
                "chemical_freshness_mean",
                "cell_count",
            ]
        )
        for idx, r_mm in enumerate(prof_h.r_centers_mm):
            writer.writerow(
                [
                    f"{float(r_mm):.4f}",
                    f"{float(prof_h.mean[idx]):.6g}",
                    f"{float(prof_h.std[idx]):.6g}",
                    f"{float(prof_tau.mean[idx]):.6g}",
                    f"{float(prof_c.mean[idx]):.6g}",
                    int(prof_h.counts[idx]),
                ]
            )
    return path


def export_time_series_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write transient RPM, wet coverage, dry-out front radius, and thickness to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    ts = result.time_series
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "rpm",
                "wet_coverage_pct",
                "dry_out_front_radius_mm",
                "mean_thickness_um",
            ]
        )
        for idx, t_s in enumerate(ts.time_s):
            writer.writerow(
                [
                    f"{float(t_s):.6f}",
                    f"{float(ts.rpm[idx]):.3f}",
                    f"{float(ts.wet_coverage_pct[idx]):.4f}",
                    f"{float(ts.dry_out_front_radius_mm[idx]):.4f}",
                    f"{float(ts.mean_thickness_um[idx]):.6g}",
                ]
            )
    return path


def render_film_summary_png(
    filepath: str | Path,
    result: SimulationResult,
    *,
    dpi: int = 150,
) -> Path:
    """Render a 4-panel summary chart using OO Matplotlib (Figure + FigureCanvasAgg)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.0, 9.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_mm = m_to_mm(result.grid.wafer_radius_m)
    extent = (-r_mm, r_mm, -r_mm, r_mm)

    # Panel 1: 2D Film Thickness + Dry-out Front
    ax1 = fig.add_subplot(2, 2, 1)
    h_masked = np.where(result.grid.wafer_mask, result.final_film_thickness_um, np.nan)
    im = ax1.imshow(h_masked, origin="lower", extent=extent, cmap="viridis", aspect="equal")
    fig.colorbar(im, ax=ax1, label="Film Thickness (um)")
    if np.any(result.final_dry_out_front_mask):
        wet_z = np.where(result.grid.wafer_mask, result.final_wet_mask.astype(np.float64), np.nan)
        ax1.contour(
            result.grid.x_1d_mm,
            result.grid.y_1d_mm,
            wet_z,
            levels=[0.5],
            colors="red",
            linewidths=1.2,
        )
    ax1.set_title(f"{result.recipe_name} — Final Film (Wet {result.final_wet_coverage_pct:.1f}%)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")

    # Panel 2: 1D Radial Film Thickness
    ax2 = fig.add_subplot(2, 2, 2)
    prof_h = result.radial_film_thickness_um
    valid = ~np.isnan(prof_h.mean)
    r_v = prof_h.r_centers_mm[valid]
    m_v = prof_h.mean[valid]
    s_v = prof_h.std[valid]
    ax2.plot(r_v, m_v, color="#1f77b4", linewidth=2.0, label="Mean")
    ax2.fill_between(r_v, np.maximum(0.0, m_v - s_v), m_v + s_v, alpha=0.2, color="#1f77b4")
    ax2.set_title("Radial Film Thickness Profile")
    ax2.set_xlabel("Radius (mm)")
    ax2.set_ylabel("Thickness (um)")
    ax2.grid(True, alpha=0.3)

    # Panel 3: Wet Coverage & Dry-out Front vs Time
    ax3 = fig.add_subplot(2, 2, 3)
    ts = result.time_series
    ax3.plot(ts.time_s, ts.wet_coverage_pct, color="#2ca02c", linewidth=2.0, label="Wet Coverage (%)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Wet Coverage (%)", color="#2ca02c")
    ax3.set_ylim(-2.0, 105.0)
    ax3.grid(True, alpha=0.3)
    ax3_r = ax3.twinx()
    ax3_r.plot(
        ts.time_s,
        ts.dry_out_front_radius_mm,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label="Front Radius (mm)",
    )
    ax3_r.set_ylabel("Dry-out Front Radius (mm)", color="#d62728")
    if ts.dry_out_timestamp_s is not None:
        ax3.axvline(ts.dry_out_timestamp_s, color="#555555", linestyle=":", linewidth=1.3)
    ax3.set_title(
        "Spin-Dry Kinetics"
        + (f" (Dry-out: {ts.dry_out_time_s:.2f}s)" if ts.dry_out_time_s is not None else "")
    )

    # Panel 4: Radial Wall Shear Stress
    ax4 = fig.add_subplot(2, 2, 4)
    prof_tau = result.radial_wall_shear_pa
    valid_t = ~np.isnan(prof_tau.mean)
    ax4.plot(prof_tau.r_centers_mm[valid_t], prof_tau.mean[valid_t], color="#9467bd", linewidth=2.0)
    ax4.set_title("Radial Wall Shear Stress")
    ax4.set_xlabel("Radius (mm)")
    ax4.set_ylabel("Wall Shear Stress (Pa)")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    canvas.print_png(str(path))
    return path


def export_comparison_summary_csv(
    filepath: str | Path, report: PORComparisonReport
) -> Path:
    """Write per-recipe uniformity and POR-relative comparison summary to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = report.summary_rows()
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def export_comparison_radial_csv(
    filepath: str | Path, report: PORComparisonReport
) -> Path:
    """Write radial profiles, POR-normalized ratios, and radial diffs to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    r_centers = report.por_radial_profile.r_centers_mm
    header: list[str] = ["radius_mm"]
    for comp in report.candidates:
        header.extend(
            [
                f"{comp.recipe_name}_mean",
                f"{comp.recipe_name}_norm_to_por",
                f"{comp.recipe_name}_diff",
            ]
        )

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, r_mm in enumerate(r_centers):
            row: list[str] = [f"{float(r_mm):.4f}"]
            for comp in report.candidates:
                row.extend(
                    [
                        f"{float(comp.radial_profile.mean[idx]):.6g}",
                        f"{float(comp.normalized_radial_to_por[idx]):.6g}",
                        f"{float(comp.diff_radial_profile.mean[idx]):.6g}",
                    ]
                )
            writer.writerow(row)
    return path


def _require_etching_result(result: SimulationResult) -> EtchingResult:
    etch_res = result.module_outputs.get("etching")
    if not isinstance(etch_res, EtchingResult):
        raise ValueError("SimulationResult does not contain an EtchingResult under 'etching'")
    return etch_res


def export_etching_radial_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write radially binned Etching Amount statistics to CSV."""
    etch_res = _require_etching_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof = etch_res.radial_etch_amount
    prof_c = result.radial_chemical_freshness
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "radius_mm",
                "etch_amount_mean",
                "etch_amount_std",
                "etch_amount_min",
                "etch_amount_max",
                "chemical_freshness_mean",
                "cell_count",
            ]
        )
        for idx, r_mm in enumerate(prof.r_centers_mm):
            writer.writerow(
                [
                    f"{float(r_mm):.4f}",
                    f"{float(prof.mean[idx]):.6g}",
                    f"{float(prof.std[idx]):.6g}",
                    f"{float(prof.min[idx]):.6g}",
                    f"{float(prof.max[idx]):.6g}",
                    f"{float(prof_c.mean[idx]):.6g}",
                    int(prof.counts[idx]),
                ]
            )
    return path


def render_etching_summary_png(
    filepath: str | Path,
    result: SimulationResult,
    *,
    dpi: int = 150,
) -> Path:
    """Render a 4-panel Etching Amount summary PNG using OO Matplotlib."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    etch_res = _require_etching_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.0, 9.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_mm = m_to_mm(result.grid.wafer_radius_m)
    extent = (-r_mm, r_mm, -r_mm, r_mm)

    ax1 = fig.add_subplot(2, 2, 1)
    e_masked = np.where(result.grid.wafer_mask, etch_res.final_etch_amount, np.nan)
    im = ax1.imshow(e_masked, origin="lower", extent=extent, cmap="plasma", aspect="equal")
    fig.colorbar(im, ax=ax1, label="Etching Amount (a.u.)")
    ax1.set_title(f"{result.recipe_name} — Etching Amount (Mean {etch_res.mean_etch_amount:.3g})")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")

    ax2 = fig.add_subplot(2, 2, 2)
    prof = etch_res.radial_etch_amount
    valid = ~np.isnan(prof.mean)
    r_v = prof.r_centers_mm[valid]
    m_v = prof.mean[valid]
    s_v = prof.std[valid]
    ax2.plot(r_v, m_v, color="#d97706", linewidth=2.0, label="Mean")
    ax2.fill_between(r_v, np.maximum(0.0, m_v - s_v), m_v + s_v, alpha=0.2, color="#d97706")
    ax2.set_title("Radial Etching Profile")
    ax2.set_xlabel("Radius (mm)")
    ax2.set_ylabel("Etching Amount (a.u.)")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(etch_res.time_s, etch_res.mean_etch_history, color="#2563eb", linewidth=2.0)
    ax3.set_title("Cumulative Mean Etching vs Time")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Mean Etching Amount (a.u.)")
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    prof_c = result.radial_chemical_freshness
    valid_c = ~np.isnan(prof_c.mean)
    ax4.plot(prof_c.r_centers_mm[valid_c], prof_c.mean[valid_c], color="#059669", linewidth=2.0)
    ax4.set_title("Final Radial Chemical Freshness")
    ax4.set_xlabel("Radius (mm)")
    ax4.set_ylabel("Chemical Freshness (-)")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    canvas.print_png(str(path))
    return path


def _require_pre_result(result: SimulationResult) -> PREResult:
    pre_res = result.module_outputs.get("pre")
    if not isinstance(pre_res, PREResult):
        raise ValueError("SimulationResult does not contain a PREResult under 'pre'")
    return pre_res


def export_pre_radial_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write radially binned Cleaning Dose statistics to CSV."""
    pre_res = _require_pre_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof = pre_res.radial_cleaning_dose
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "radius_mm",
                "cleaning_dose_mean",
                "cleaning_dose_std",
                "cleaning_dose_min",
                "cleaning_dose_max",
                "cell_count",
            ]
        )
        for idx, r_mm in enumerate(prof.r_centers_mm):
            writer.writerow(
                [
                    f"{float(r_mm):.4f}",
                    f"{float(prof.mean[idx]):.6g}",
                    f"{float(prof.std[idx]):.6g}",
                    f"{float(prof.min[idx]):.6g}",
                    f"{float(prof.max[idx]):.6g}",
                    int(prof.counts[idx]),
                ]
            )
    return path


def export_defect_map_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write per-particle Defect Map coordinates, diameters, and states to CSV."""
    pre_res = _require_pre_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    state_labels = {0: "Attached", 1: "Suspended", 2: "Removed"}
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x_mm", "y_mm", "dp_nm", "state", "state_label"])
        for x_mm, y_mm, dp_nm, st in zip(
            pre_res.final_defect_x_mm,
            pre_res.final_defect_y_mm,
            pre_res.final_defect_dp_nm,
            pre_res.final_defect_state,
            strict=True,
        ):
            st_int = int(st)
            writer.writerow(
                [
                    f"{float(x_mm):.4f}",
                    f"{float(y_mm):.4f}",
                    f"{float(dp_nm):.4f}",
                    st_int,
                    state_labels.get(st_int, "Unknown"),
                ]
            )
    return path


def render_pre_summary_png(
    filepath: str | Path,
    result: SimulationResult,
    *,
    dpi: int = 150,
) -> Path:
    """Render a 4-panel PRE & Defect Map summary PNG using OO Matplotlib."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pre_res = _require_pre_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.0, 9.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_mm = m_to_mm(result.grid.wafer_radius_m)
    extent = (-r_mm, r_mm, -r_mm, r_mm)

    ax1 = fig.add_subplot(2, 2, 1)
    d_masked = np.where(result.grid.wafer_mask, pre_res.final_cleaning_dose, np.nan)
    im = ax1.imshow(d_masked, origin="lower", extent=extent, cmap="viridis", aspect="equal")
    fig.colorbar(im, ax=ax1, label="Cleaning Dose (a.u.)")
    rem_mask = pre_res.final_defect_state < 2
    if np.any(rem_mask):
        ax1.scatter(
            pre_res.final_defect_x_mm[rem_mask],
            pre_res.final_defect_y_mm[rem_mask],
            s=4,
            c="#ef4444",
            alpha=0.6,
            linewidths=0.0,
        )
    ax1.set_title(
        f"{result.recipe_name} — PRE {pre_res.overall_pre_pct:.1f}% "
        f"(Rem {pre_res.remaining_defect_count}/{pre_res.initial_defect_count})"
    )
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")

    ax2 = fig.add_subplot(2, 2, 2)
    prof = pre_res.radial_cleaning_dose
    valid = ~np.isnan(prof.mean)
    r_v = prof.r_centers_mm[valid]
    m_v = prof.mean[valid]
    s_v = prof.std[valid]
    ax2.plot(r_v, m_v, color="#0d9488", linewidth=2.0)
    ax2.fill_between(r_v, np.maximum(0.0, m_v - s_v), m_v + s_v, alpha=0.2, color="#0d9488")
    ax2.set_title("Radial Cleaning Dose Profile")
    ax2.set_xlabel("Radius (mm)")
    ax2.set_ylabel("Cleaning Dose (a.u.)")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(pre_res.time_s, pre_res.pre_pct_history, color="#2563eb", linewidth=2.0)
    ax3.set_title("Cumulative PRE (%) vs Time")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("PRE (%)")
    ax3.set_ylim(-2.0, 105.0)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    ax4.plot(r_mm * np.cos(theta), r_mm * np.sin(theta), color="#64748b", linewidth=1.2)
    att = pre_res.final_defect_state == 0
    susp = pre_res.final_defect_state == 1
    if np.any(att):
        ax4.scatter(
            pre_res.final_defect_x_mm[att],
            pre_res.final_defect_y_mm[att],
            s=6,
            c="#dc2626",
            alpha=0.7,
            label="Attached",
        )
    if np.any(susp):
        ax4.scatter(
            pre_res.final_defect_x_mm[susp],
            pre_res.final_defect_y_mm[susp],
            s=6,
            c="#0284c7",
            alpha=0.7,
            label="Suspended",
        )
    ax4.set_aspect("equal")
    ax4.set_xlim(-r_mm * 1.05, r_mm * 1.05)
    ax4.set_ylim(-r_mm * 1.05, r_mm * 1.05)
    ax4.set_title("Final Remaining Defect Map")
    ax4.set_xlabel("X (mm)")
    ax4.set_ylabel("Y (mm)")
    if np.any(att) or np.any(susp):
        ax4.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    canvas.print_png(str(path))
    return path


def _require_charging_result(result: SimulationResult) -> ChargingResult:
    chg_res = result.module_outputs.get("charging")
    if not isinstance(chg_res, ChargingResult):
        raise ValueError("SimulationResult does not contain a ChargingResult under 'charging'")
    return chg_res


def export_charging_radial_csv(filepath: str | Path, result: SimulationResult) -> Path:
    """Write radially binned KPFM Surface Potential statistics to CSV."""
    chg_res = _require_charging_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    prof = chg_res.radial_surface_potential_v
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "radius_mm",
                "surface_potential_mean_v",
                "surface_potential_std_v",
                "surface_potential_min_v",
                "surface_potential_max_v",
                "cell_count",
            ]
        )
        for idx, r_mm in enumerate(prof.r_centers_mm):
            writer.writerow(
                [
                    f"{float(r_mm):.4f}",
                    f"{float(prof.mean[idx]):.6g}",
                    f"{float(prof.std[idx]):.6g}",
                    f"{float(prof.min[idx]):.6g}",
                    f"{float(prof.max[idx]):.6g}",
                    int(prof.counts[idx]),
                ]
            )
    return path


def render_charging_summary_png(
    filepath: str | Path,
    result: SimulationResult,
    *,
    dpi: int = 150,
) -> Path:
    """Render a 4-panel Charging (KPFM) summary PNG using OO Matplotlib."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    chg_res = _require_charging_result(result)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.0, 9.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_mm = m_to_mm(result.grid.wafer_radius_m)
    extent = (-r_mm, r_mm, -r_mm, r_mm)

    ax1 = fig.add_subplot(2, 2, 1)
    v_masked = np.where(result.grid.wafer_mask, chg_res.final_surface_potential_v, np.nan)
    v_bound = max(1.0e-6, chg_res.max_abs_potential_v)
    im = ax1.imshow(
        v_masked,
        origin="lower",
        extent=extent,
        cmap="RdBu_r",
        vmin=-v_bound,
        vmax=v_bound,
        aspect="equal",
    )
    fig.colorbar(im, ax=ax1, label="Surface Potential (V)")
    ax1.set_title(
        f"{result.recipe_name} — Surface Potential (Mean {chg_res.mean_potential_v:+.3g} V)"
    )
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")

    ax2 = fig.add_subplot(2, 2, 2)
    prof = chg_res.radial_surface_potential_v
    valid = ~np.isnan(prof.mean)
    r_v = prof.r_centers_mm[valid]
    m_v = prof.mean[valid]
    s_v = prof.std[valid]
    ax2.plot(r_v, m_v, color="#1d4ed8", linewidth=2.0)
    ax2.fill_between(r_v, m_v - s_v, m_v + s_v, alpha=0.2, color="#1d4ed8")
    ax2.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax2.set_title("Radial Surface Potential Profile")
    ax2.set_xlabel("Radius (mm)")
    ax2.set_ylabel("Surface Potential (V)")
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(chg_res.time_s, chg_res.mean_potential_history_v, color="#1d4ed8", linewidth=2.0, label="Mean (V)")
    ax3.plot(chg_res.time_s, chg_res.max_abs_potential_history_v, color="#dc2626", linestyle="--", linewidth=1.6, label="Max |V|")
    ax3.set_title("Surface Potential Evolution")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Potential (V)")
    ax3.legend(loc="best", fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax4 = fig.add_subplot(2, 2, 4)
    prof_tau = result.radial_wall_shear_pa
    valid_t = ~np.isnan(prof_tau.mean)
    ax4.plot(prof_tau.r_centers_mm[valid_t], prof_tau.mean[valid_t], color="#9467bd", linewidth=2.0)
    ax4.set_title("Final Radial Wall Shear Stress")
    ax4.set_xlabel("Radius (mm)")
    ax4.set_ylabel("Wall Shear Stress (Pa)")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    canvas.print_png(str(path))
    return path


def _sample_moving_pattern(
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    *,
    sample_fps: float = 30.0,
) -> list[KinematicsState]:
    if sample_fps <= 0.0:
        raise ValueError(f"sample_fps must be > 0, got {sample_fps}")
    timeline = build_kinematics_timeline(recipe, machine_config, sim_config)
    total_t = max(0.0, float(timeline.total_duration_s))
    n_samples = max(2, math.ceil(total_t * float(sample_fps)) + 1)
    times = np.linspace(0.0, total_t, n_samples, dtype=np.float64)
    return [timeline.sample(float(t)) for t in times]


def export_moving_pattern_csv(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    *,
    sample_fps: float = 30.0,
) -> Path:
    """Export sampled nozzle kinematics trajectory in Chamber and Wafer frames to CSV."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    states = _sample_moving_pattern(
        recipe, machine_config, sim_config, sample_fps=sample_fps
    )

    def _pair_or_nan(
        pos: tuple[float, float] | NDArray[np.float64] | None,
    ) -> tuple[float, float]:
        return (float(pos[0]), float(pos[1])) if pos is not None else (math.nan, math.nan)

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "time_s",
                "process_index",
                "active_arm_id",
                "rpm",
                "flow_rate_ml_min",
                "nozzle_chamber_x_mm",
                "nozzle_chamber_y_mm",
                "nozzle_wafer_x_mm",
                "nozzle_wafer_y_mm",
                "nozzle_radius_mm",
                "side_flow_rate_ml_min",
                "side_nozzle_chamber_x_mm",
                "side_nozzle_chamber_y_mm",
                "side_nozzle_wafer_x_mm",
                "side_nozzle_wafer_y_mm",
                "side_nozzle_radius_mm",
            ]
        )
        for st in states:
            cx, cy = _pair_or_nan(st.nozzle_pos_chamber_mm)
            wx, wy = _pair_or_nan(st.nozzle_pos_wafer_mm)
            wr = math.hypot(wx, wy) if not math.isnan(wx) else math.nan
            scx, scy = _pair_or_nan(st.side_nozzle_pos_chamber_mm)
            swx, swy = _pair_or_nan(st.side_nozzle_pos_wafer_mm)
            swr = math.hypot(swx, swy) if not math.isnan(swx) else math.nan
            writer.writerow(
                [
                    f"{st.time_s:.6f}",
                    st.process_index,
                    st.active_arm_id,
                    f"{st.rpm:.3f}",
                    f"{st.flow_rate_ml_min:.3f}",
                    f"{cx:.4f}" if not math.isnan(cx) else "",
                    f"{cy:.4f}" if not math.isnan(cy) else "",
                    f"{wx:.4f}" if not math.isnan(wx) else "",
                    f"{wy:.4f}" if not math.isnan(wy) else "",
                    f"{wr:.4f}" if not math.isnan(wr) else "",
                    f"{st.side_flow_rate_ml_min:.3f}",
                    f"{scx:.4f}" if not math.isnan(scx) else "",
                    f"{scy:.4f}" if not math.isnan(scy) else "",
                    f"{swx:.4f}" if not math.isnan(swx) else "",
                    f"{swy:.4f}" if not math.isnan(swy) else "",
                    f"{swr:.4f}" if not math.isnan(swr) else "",
                ]
            )
    return path


def render_moving_pattern_png(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    *,
    sample_fps: float = 30.0,
    dpi: int = 150,
) -> Path:
    """Render a 2-panel Moving Pattern PNG (Wafer-frame trajectory & r(t)/RPM) via OO Matplotlib."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    states = _sample_moving_pattern(
        recipe, machine_config, sim_config, sample_fps=sample_fps
    )

    fig = Figure(figsize=(11.0, 5.0), dpi=dpi)
    canvas = FigureCanvasAgg(fig)

    r_wafer_mm = float(machine_config.wafer.radius_mm)
    ax1 = fig.add_subplot(1, 2, 1)
    theta = np.linspace(0.0, 2.0 * np.pi, 181)
    ax1.plot(
        r_wafer_mm * np.cos(theta),
        r_wafer_mm * np.sin(theta),
        color="#374151",
        linewidth=1.5,
        label="Wafer Edge",
    )

    times = np.array([st.time_s for st in states], dtype=np.float64)
    rpms = np.array([st.rpm for st in states], dtype=np.float64)
    wx_list: list[float] = []
    wy_list: list[float] = []
    wr_list: list[float] = []
    t_noz_list: list[float] = []
    swx_list: list[float] = []
    swy_list: list[float] = []
    swr_list: list[float] = []
    t_side_list: list[float] = []
    def _append_active_point(
        is_active: bool,
        pos: tuple[float, float] | NDArray[np.float64] | None,
        t_val: float,
        xs: list[float],
        ys: list[float],
        rs: list[float],
        ts: list[float],
    ) -> None:
        if not (is_active and pos is not None):
            return
        px = float(pos[0])
        py = float(pos[1])
        pr = math.hypot(px, py)
        if pr <= r_wafer_mm + 1e-9:
            xs.append(px)
            ys.append(py)
            rs.append(pr)
            ts.append(t_val)

    for st in states:
        _append_active_point(
            st.is_spraying and st.flow_rate_ml_min > 0.0,
            st.nozzle_pos_wafer_mm,
            st.time_s,
            wx_list,
            wy_list,
            wr_list,
            t_noz_list,
        )
        _append_active_point(
            st.is_spraying and st.side_flow_rate_ml_min > 0.0,
            st.side_nozzle_pos_wafer_mm,
            st.time_s,
            swx_list,
            swy_list,
            swr_list,
            t_side_list,
        )

    if wx_list:
        sc = ax1.scatter(
            wx_list,
            wy_list,
            c=t_noz_list,
            cmap="plasma",
            s=10,
            label="Main Nozzle",
        )
        fig.colorbar(sc, ax=ax1, label="Time (s)")
    if swx_list:
        ax1.scatter(
            swx_list,
            swy_list,
            c="#f43f5e",
            s=8,
            marker="x",
            label="Side Nozzle",
        )
    if wx_list or swx_list:
        ax1.legend(loc="upper right", fontsize=8)

    ax1.set_xlim(-r_wafer_mm * 1.08, r_wafer_mm * 1.08)
    ax1.set_ylim(-r_wafer_mm * 1.08, r_wafer_mm * 1.08)
    ax1.set_aspect("equal")
    ax1.set_title(f"{recipe.name} — Moving Pattern (Wafer Frame)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    if t_noz_list:
        ax2.plot(t_noz_list, wr_list, color="#1d4ed8", linewidth=2.0, label="Main Radius (mm)")
    if t_side_list:
        ax2.plot(
            t_side_list,
            swr_list,
            color="#f43f5e",
            linewidth=1.8,
            linestyle="-.",
            label="Side Radius (mm)",
        )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Nozzle Radius (mm)", color="#1d4ed8")
    ax2.set_ylim(0.0, r_wafer_mm * 1.1)
    ax2.grid(True, alpha=0.3)

    ax2_rpm = ax2.twinx()
    ax2_rpm.plot(times, rpms, color="#dc2626", linestyle="--", linewidth=1.5, label="Spin Speed (RPM)")
    ax2_rpm.set_ylabel("Spin Speed (RPM)", color="#dc2626")
    ax2.set_title("Nozzle Radial Position & RPM Schedule")

    fig.tight_layout()
    canvas.print_png(str(path))
    return path
