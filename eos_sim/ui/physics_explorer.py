"""Spec-driven coupled-physics explorer UI and SimConfig-bound parameter controls."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence
import uuid

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.models import (
    EnvironmentProperties,
    MachineConfig,
    Recipe,
    resolve_physics_context,
)
from eos_sim.physics.charging import ChargingResult
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.explorer_bundle import (
    ExplorerJobState,
    ExplorerPlaybackBundle,
    UnifiedSimulationManager,
    build_explorer_playback_bundle,
    compute_explorer_cache_key,
)
from eos_sim.physics.pre import PREResult
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.batch import sanitize_output_name
from eos_sim.reporting.comparison import compute_uniformity_stats
from eos_sim.reporting.export import (
    export_charging_radial_csv,
    export_defect_map_csv,
    export_etching_radial_csv,
    export_explorer_cumulative_csv,
    export_explorer_radial_csv,
    export_pre_radial_csv,
    render_charging_summary_png,
    render_etching_summary_png,
    render_pre_summary_png,
)
from eos_sim.reporting.jobs import BackgroundJobManager
from eos_sim.reporting.live_export import render_explorer_video_mp4
from eos_sim.ui.explorer_canvas import render_explorer_canvas_component
from eos_sim.ui.plots import (
    build_charging_evolution_figure,
    build_charging_heatmap_figure,
    build_etching_evolution_figure,
    build_etching_heatmap_figure,
    build_pre_defect_map_figure,
    build_pre_evolution_figure,
    build_radial_profile_figure,
)


@dataclass(frozen=True)
class ParamFieldSpec:
    """UI layout metadata for a single SimConfig parameter backed by PARAMETER_REGISTRY."""

    param_name: str
    label: str
    widget_key: str
    col_index: int
    number_format: str | None = "%.4g"
    step: int | float | None = None


@dataclass(frozen=True)
class ExportArtifactSpec:
    """Downloadable artifact definition for a coupled-physics explorer."""

    key: str
    button_label: str
    file_suffix: str
    mime: str
    cache_filename: str
    exporter: Callable[[Path, SimulationResult], Path]


@dataclass(frozen=True)
class PhysicsExplorerSpec:
    """Declarative specification driving an Etching, PRE, or Charging explorer page."""

    module_name: Literal["etching", "pre", "charging"]
    header: str
    params_expander_title: str
    n_param_columns: int
    param_fields: tuple[ParamFieldSpec, ...]
    stream_checkbox_label: str
    stream_checkbox_key: str
    run_button_label: str
    stream_now_button_label: str
    download_mp4_label: str
    job_label: str
    empty_info_markdown: str
    scrubber_subheader: str
    scrubber_slider_label: str
    scrubber_slider_key: str
    exports_subheader: str
    result_type: type[Any]
    kpi_builder: Callable[[Any, SimulationResult], tuple[tuple[str, str], ...]]
    figure_2d_builder: Callable[[Any, SimulationResult, int | None], go.Figure]
    figure_1d_builder: Callable[[Any], go.Figure]
    figure_evolution_builder: Callable[[Any], go.Figure]
    artifacts: tuple[ExportArtifactSpec, ...]
    preview_button_label: str = "Refresh Preview"
    video_button_label: str = "Generate Video (.mp4)"
    radial_csv_button_label: str = "Export CSV (.csv)"
    cumulative_csv_button_label: str = "Export CSV (.csv)"
    canvas_2d_title: str = "2D Wafer Map"
    canvas_1d_title: str = "Radial Distribution"
    canvas_cum_title: str = "Cumulative Evolution"
    y_label_1d: str = "Value"
    radial_col_prefix: str = "value"
    cumulative_primary_col: str = "value"
    cumulative_secondary_col: str | None = None
    kpi_help_builder: Callable[[float], tuple[str | None, ...]] | None = None


def resolve_param_input_kwargs(cfg: SimConfig, field_spec: ParamFieldSpec) -> dict[str, Any]:
    """Build st.number_input kwargs using bounds and type metadata from PARAMETER_REGISTRY."""
    meta = PARAMETER_REGISTRY[field_spec.param_name]
    raw_val = getattr(cfg, field_spec.param_name)
    is_int = meta.param_type == "int"
    caster = int if is_int else float

    val = caster(raw_val)
    kwargs: dict[str, Any] = {
        "label": field_spec.label,
        "value": val,
        "key": field_spec.widget_key,
        "help": meta.description,
    }
    if meta.bounds is not None:
        lo = caster(meta.bounds[0])
        hi = caster(meta.bounds[1])
        val = max(lo, min(hi, val))
        kwargs["value"] = val
        kwargs["min_value"] = lo
        kwargs["max_value"] = hi
    if field_spec.step is not None:
        kwargs["step"] = caster(field_spec.step)
    if not is_int and field_spec.number_format is not None:
        kwargs["format"] = field_spec.number_format
    return kwargs


def render_param_input(cfg: SimConfig, field_spec: ParamFieldSpec) -> None:
    """Render a SimConfig parameter input bound to PARAMETER_REGISTRY and write back."""
    meta = PARAMETER_REGISTRY[field_spec.param_name]
    kwargs = resolve_param_input_kwargs(cfg, field_spec)
    entered = st.number_input(**kwargs)
    setattr(cfg, field_spec.param_name, int(entered) if meta.param_type == "int" else float(entered))


# --- Etching spec builders ---


def _format_u_pct(three_sigma_pct: float) -> str:
    if np.isnan(three_sigma_pct):
        return "N/A"
    return f"{100.0 - float(three_sigma_pct):.2f}%"


def _etching_kpis(
    etch_res: EtchingResult, result: SimulationResult
) -> tuple[tuple[str, str], ...]:
    stats = compute_uniformity_stats(
        etch_res.final_etch_amount,
        result.grid,
        edge_exclusion_mm=result.edge_exclusion_mm,
    )
    return (
        ("Mean Etching", f"{stats.mean:.4g} a.u."),
        ("Max Etching", f"{stats.max_val:.4g} a.u."),
        ("Uniformity (U%)", _format_u_pct(stats.three_sigma_pct)),
        ("3-Sigma (%)", "N/A" if np.isnan(stats.three_sigma_pct) else f"{stats.three_sigma_pct:.2f}%"),
    )


def _etching_kpi_helps(edge_exclusion_mm: float) -> tuple[str | None, ...]:
    ee = float(edge_exclusion_mm)
    valid_note = f"Valid wafer region (excluding outer {ee:.1f} mm Edge Exclusion)."
    return (
        valid_note,
        valid_note,
        f"Uniformity (%) = (1 - 3σ / μ) × 100%, computed over the {valid_note}",
        f"3σ / μ × 100%, computed over the {valid_note}",
    )


def _etching_figure_2d(
    etch_res: EtchingResult, result: SimulationResult, kf_idx: int | None
) -> go.Figure:
    if kf_idx is not None and etch_res.keyframes:
        kf = etch_res.keyframes[kf_idx]
        vmax_global = max(
            1.0e-6, float(max(np.max(k.etch_amount) for k in etch_res.keyframes))
        )
        return build_etching_heatmap_figure(
            kf.etch_amount,
            result.grid,
            title=(
                f"2D Etching Amount — t = {kf.time_s:.2f} s | "
                f"{kf.rpm:.0f} RPM | Mean {kf.mean_etch_amount:.4g}"
            ),
            vmax=vmax_global,
            nozzle_pos_wafer_mm=kf.nozzle_pos_wafer_mm,
            side_nozzle_pos_wafer_mm=kf.side_nozzle_pos_wafer_mm,
            edge_exclusion_mm=result.edge_exclusion_mm,
        )
    return build_etching_heatmap_figure(
        etch_res.final_etch_amount,
        result.grid,
        title=f"2D Etching Amount — {result.recipe_name}",
        edge_exclusion_mm=result.edge_exclusion_mm,
    )


def _etching_figure_1d(etch_res: EtchingResult) -> go.Figure:
    return build_radial_profile_figure(
        etch_res.radial_etch_amount,
        title="1D Radial Etching Amount Profile",
        y_label="Etching Amount (a.u.)",
    )


# --- PRE spec builders ---


def _pre_kpis(
    pre_res: PREResult, result: SimulationResult
) -> tuple[tuple[str, str], ...]:
    dose_stats = compute_uniformity_stats(
        pre_res.final_cleaning_dose,
        result.grid,
        edge_exclusion_mm=result.edge_exclusion_mm,
    )
    return (
        ("Overall PRE (%)", f"{pre_res.overall_pre_pct:.2f}%"),
        ("Remaining Defects", f"{pre_res.remaining_defect_count} / {pre_res.initial_defect_count}"),
        ("Mean Cleaning Dose", f"{dose_stats.mean:.4g} a.u."),
        ("1-sigma (a.u.)", f"{dose_stats.std:.4g} a.u."),
    )


def _pre_kpi_helps(edge_exclusion_mm: float) -> tuple[str | None, ...]:
    ee = float(edge_exclusion_mm)
    valid_note = f"Valid wafer region (excluding outer {ee:.1f} mm Edge Exclusion)."
    return (
        "Percentage of initial surface defects removed (spun off the wafer).",
        "Remaining / Initial defect particle count on the wafer.",
        f"Mean cumulative cleaning dose over the {valid_note}",
        f"1-sigma standard deviation (σ) of cleaning dose over the {valid_note}",
    )


def _pre_figure_2d(
    pre_res: PREResult, result: SimulationResult, kf_idx: int | None
) -> go.Figure:
    if kf_idx is not None and pre_res.keyframes:
        kf = pre_res.keyframes[kf_idx]
        vmax_dose = max(
            1.0e-6, float(max(np.max(k.cleaning_dose) for k in pre_res.keyframes))
        )
        return build_pre_defect_map_figure(
            kf.cleaning_dose,
            kf.defect_x_mm,
            kf.defect_y_mm,
            kf.defect_state,
            result.grid,
            title=(
                f"2D Cleaning Dose & Defect Map — t = {kf.time_s:.2f} s | "
                f"{kf.rpm:.0f} RPM | PRE {kf.pre_pct:.1f}%"
            ),
            vmax_dose=vmax_dose,
            nozzle_pos_wafer_mm=kf.nozzle_pos_wafer_mm,
            side_nozzle_pos_wafer_mm=kf.side_nozzle_pos_wafer_mm,
            edge_exclusion_mm=result.edge_exclusion_mm,
        )
    return build_pre_defect_map_figure(
        pre_res.final_cleaning_dose,
        pre_res.final_defect_x_mm,
        pre_res.final_defect_y_mm,
        pre_res.final_defect_state,
        result.grid,
        title=f"2D Cleaning Dose & Defect Map — {result.recipe_name}",
        edge_exclusion_mm=result.edge_exclusion_mm,
    )


def _pre_figure_1d(pre_res: PREResult) -> go.Figure:
    return build_radial_profile_figure(
        pre_res.radial_cleaning_dose,
        title="1D Radial Cleaning Dose Profile",
        y_label="Cleaning Dose (a.u.)",
    )


# --- Charging spec builders ---


def _charging_kpis(
    chg_res: ChargingResult, result: SimulationResult
) -> tuple[tuple[str, str], ...]:
    stats = compute_uniformity_stats(
        chg_res.final_surface_potential_v,
        result.grid,
        edge_exclusion_mm=result.edge_exclusion_mm,
    )
    return (
        ("Mean Potential", f"{stats.mean:+.3g} V"),
        ("Min Potential", f"{stats.min_val:+.3g} V"),
        ("Max Potential", f"{stats.max_val:+.3g} V"),
        ("Range (Max − Min)", f"{stats.range_val:.3g} V"),
    )


def _charging_kpi_helps(edge_exclusion_mm: float) -> tuple[str | None, ...]:
    ee = float(edge_exclusion_mm)
    valid_note = f"Valid wafer region (excluding outer {ee:.1f} mm Edge Exclusion)."
    return (
        f"Signed mean KPFM surface potential over the {valid_note}",
        f"Minimum (most negative) KPFM potential over the {valid_note}",
        f"Maximum (most positive) KPFM potential over the {valid_note}",
        f"Peak-to-peak voltage range (Max − Min) over the {valid_note}; directly reflects lateral ESD arcing risk.",
    )


def _charging_figure_2d(
    chg_res: ChargingResult, result: SimulationResult, kf_idx: int | None
) -> go.Figure:
    if kf_idx is not None and chg_res.keyframes:
        kf = chg_res.keyframes[kf_idx]
        vmax_global = max(
            1.0e-3, float(max(k.max_abs_potential_v for k in chg_res.keyframes))
        )
        return build_charging_heatmap_figure(
            kf.surface_potential_v,
            result.grid,
            title=(
                f"2D Surface Potential (KPFM) — t = {kf.time_s:.2f} s | "
                f"{kf.rpm:.0f} RPM | Mean {kf.mean_potential_v:+.3g} V"
            ),
            vmax_abs_v=vmax_global,
            nozzle_pos_wafer_mm=kf.nozzle_pos_wafer_mm,
            side_nozzle_pos_wafer_mm=kf.side_nozzle_pos_wafer_mm,
            edge_exclusion_mm=result.edge_exclusion_mm,
        )
    return build_charging_heatmap_figure(
        chg_res.final_surface_potential_v,
        result.grid,
        title=f"2D Surface Potential (KPFM) — {result.recipe_name}",
        edge_exclusion_mm=result.edge_exclusion_mm,
    )


def _charging_figure_1d(chg_res: ChargingResult) -> go.Figure:
    return build_radial_profile_figure(
        chg_res.radial_surface_potential_v,
        title="1D Radial Surface Potential Profile",
        y_label="Surface Potential (V)",
        clamp_lower_zero=False,
    )


EXPLORER_SPECS: dict[str, PhysicsExplorerSpec] = {
    "etching": PhysicsExplorerSpec(
        module_name="etching",
        header="Etching Amount Explorer",
        params_expander_title="Etching Core Physical Parameters (5 Master Controls)",
        n_param_columns=5,
        param_fields=(
            ParamFieldSpec("etching_global_scale", "Global Scale", "etch_global_scale", 0),
            ParamFieldSpec("etching_tau_s", "Chem Aging Tau (s)", "etch_tau_s", 1),
            ParamFieldSpec(
                "etching_saturation_thickness_um", "Saturation h (um)", "etch_sat_h", 2
            ),
            ParamFieldSpec("etching_shear_coeff", "Shear Coeff (Pa^-1/3)", "etch_shear_coeff", 3),
            ParamFieldSpec("etching_impingement_bonus", "Impingement Bonus", "etch_imp_bonus", 4),
        ),
        stream_checkbox_label="Stream Etching MP4",
        stream_checkbox_key="etch_stream_mp4",
        run_button_label="Run Etching Simulation",
        stream_now_button_label="Stream Etching MP4 Now",
        download_mp4_label="Download Etching MP4",
        job_label="Etching",
        empty_info_markdown="Configure your recipe & Etching parameters and click **Run Etching Simulation**.",
        scrubber_subheader="Interactive Time Scrubber & 2D Etching Amount",
        scrubber_slider_label="Etching Time Scrubber (Keyframe Index)",
        scrubber_slider_key="etch_kf_slider",
        exports_subheader="Etching Exports (CSV / OO PNG / Streaming MP4)",
        result_type=EtchingResult,
        kpi_builder=_etching_kpis,
        figure_2d_builder=_etching_figure_2d,
        figure_1d_builder=_etching_figure_1d,
        figure_evolution_builder=build_etching_evolution_figure,
        artifacts=(
            ExportArtifactSpec(
                key="etch_csv",
                button_label="Download Etching Radial CSV",
                file_suffix="etching_radial.csv",
                mime="text/csv",
                cache_filename="etching_radial.csv",
                exporter=export_etching_radial_csv,
            ),
            ExportArtifactSpec(
                key="etch_png",
                button_label="Download Etching Summary PNG",
                file_suffix="etching_summary.png",
                mime="image/png",
                cache_filename="etching_summary.png",
                exporter=render_etching_summary_png,
            ),
        ),
        video_button_label="Generate Etching Video (.mp4)",
        radial_csv_button_label="Export CSV (.csv)",
        cumulative_csv_button_label="Export CSV (.csv)",
        canvas_2d_title="2D Etching Amount",
        canvas_1d_title="Radial Etching Distribution",
        canvas_cum_title="Cumulative Etching & Uniformity (U%)",
        y_label_1d="Etching Amount (a.u.)",
        radial_col_prefix="etch_amount_au",
        cumulative_primary_col="mean_etch_amount_au",
        cumulative_secondary_col="uniformity_u_pct",
        kpi_help_builder=_etching_kpi_helps,
    ),
    "pre": PhysicsExplorerSpec(
        module_name="pre",
        header="PRE & Reproducible Defect Map Explorer",
        params_expander_title="PRE & Defect Map Parameters",
        n_param_columns=4,
        param_fields=(
            ParamFieldSpec("pre_alpha", "Alpha (Shear, 1/(Pa*s))", "pre_ui_alpha", 0),
            ParamFieldSpec(
                "pre_beta",
                "Beta (Jet Pressure, 1/(Pa*s))",
                "pre_ui_beta",
                0,
                number_format="%.4g",
            ),
            ParamFieldSpec("pre_redep_coeff", "Re-deposition Coeff (1/s)", "pre_ui_redep", 1),
            ParamFieldSpec("pre_undercut_coeff", "Undercut Coeff (1/s)", "pre_ui_undercut", 1),
            ParamFieldSpec(
                "pre_defect_size_nm",
                "Median Defect Size (nm)",
                "pre_ui_size_nm",
                2,
                number_format="%.1f",
                step=5.0,
            ),
            ParamFieldSpec(
                "pre_defect_count",
                "Initial Defect Count",
                "pre_ui_count",
                3,
                number_format=None,
                step=500,
            ),
            ParamFieldSpec(
                "pre_seed",
                "Fixed Random Seed",
                "pre_ui_seed",
                3,
                number_format=None,
                step=1,
            ),
        ),
        stream_checkbox_label="Stream PRE MP4",
        stream_checkbox_key="pre_stream_mp4",
        run_button_label="Run PRE Simulation",
        stream_now_button_label="Stream PRE MP4 Now",
        download_mp4_label="Download PRE MP4",
        job_label="PRE",
        empty_info_markdown="Configure your recipe & PRE parameters and click **Run PRE Simulation**.",
        scrubber_subheader="Interactive Time Scrubber & 2D Cleaning Dose / Defect Map",
        scrubber_slider_label="PRE Time Scrubber (Keyframe Index)",
        scrubber_slider_key="pre_kf_slider",
        exports_subheader="PRE Exports (CSV / OO PNG / Streaming MP4)",
        result_type=PREResult,
        kpi_builder=_pre_kpis,
        figure_2d_builder=_pre_figure_2d,
        figure_1d_builder=_pre_figure_1d,
        figure_evolution_builder=build_pre_evolution_figure,
        artifacts=(
            ExportArtifactSpec(
                key="pre_radial_csv",
                button_label="Download Dose Radial CSV",
                file_suffix="pre_radial.csv",
                mime="text/csv",
                cache_filename="pre_radial.csv",
                exporter=export_pre_radial_csv,
            ),
            ExportArtifactSpec(
                key="defect_csv",
                button_label="Download Defect Map CSV",
                file_suffix="defect_map.csv",
                mime="text/csv",
                cache_filename="defect_map.csv",
                exporter=export_defect_map_csv,
            ),
            ExportArtifactSpec(
                key="pre_png",
                button_label="Download PRE Summary PNG",
                file_suffix="pre_summary.png",
                mime="image/png",
                cache_filename="pre_summary.png",
                exporter=render_pre_summary_png,
            ),
        ),
        video_button_label="Generate PRE Video (.mp4)",
        radial_csv_button_label="Export CSV (.csv)",
        cumulative_csv_button_label="Export CSV (.csv)",
        canvas_2d_title="2D Cleaning Dose & Defect Map",
        canvas_1d_title="Radial Cleaning Dose Distribution",
        canvas_cum_title="Mean Cleaning Dose & Cumulative PRE (%)",
        y_label_1d="Cleaning Dose (a.u.)",
        radial_col_prefix="cleaning_dose_au",
        cumulative_primary_col="mean_cleaning_dose_au",
        cumulative_secondary_col="pre_pct",
        kpi_help_builder=_pre_kpi_helps,
    ),
    "charging": PhysicsExplorerSpec(
        module_name="charging",
        header="Charging (KPFM Surface Potential) Explorer",
        params_expander_title="Charging (KPFM) SI Parameters",
        n_param_columns=3,
        param_fields=(
            ParamFieldSpec(
                "charging_efficiency",
                "Charging Efficiency (A/(m^2*Pa))",
                "chg_ui_eff",
                0,
                number_format="%.3e",
            ),
            ParamFieldSpec(
                "charging_interfacial_relax_coeff",
                "Interfacial Relax Coeff",
                "chg_ui_int_relax",
                1,
                number_format="%.3e",
            ),
            ParamFieldSpec(
                "surface_diffusion_coeff",
                "Surface Diffusion (mm^2/s @ 45% RH)",
                "chg_ui_diff",
                2,
            ),
        ),
        stream_checkbox_label="Stream Charging MP4",
        stream_checkbox_key="chg_stream_mp4",
        run_button_label="Run Charging Simulation",
        stream_now_button_label="Stream Charging MP4 Now",
        download_mp4_label="Download Charging MP4",
        job_label="Charging",
        empty_info_markdown="Configure your recipe & Charging parameters and click **Run Charging Simulation**.",
        scrubber_subheader="Interactive Time Scrubber & 2D Surface Potential (KPFM)",
        scrubber_slider_label="Charging Time Scrubber (Keyframe Index)",
        scrubber_slider_key="chg_kf_slider",
        exports_subheader="Charging Exports (CSV / OO PNG / Streaming MP4)",
        result_type=ChargingResult,
        kpi_builder=_charging_kpis,
        figure_2d_builder=_charging_figure_2d,
        figure_1d_builder=_charging_figure_1d,
        figure_evolution_builder=build_charging_evolution_figure,
        artifacts=(
            ExportArtifactSpec(
                key="chg_csv",
                button_label="Download Charging Radial CSV",
                file_suffix="charging_radial.csv",
                mime="text/csv",
                cache_filename="charging_radial.csv",
                exporter=export_charging_radial_csv,
            ),
            ExportArtifactSpec(
                key="chg_png",
                button_label="Download Charging Summary PNG",
                file_suffix="charging_summary.png",
                mime="image/png",
                cache_filename="charging_summary.png",
                exporter=render_charging_summary_png,
            ),
        ),
        video_button_label="Generate Charging Video (.mp4)",
        radial_csv_button_label="Export CSV (.csv)",
        cumulative_csv_button_label="Export CSV (.csv)",
        canvas_2d_title="2D Surface Potential (KPFM)",
        canvas_1d_title="Radial Surface Potential Distribution",
        canvas_cum_title="Cumulative Charging Potential Evolution",
        y_label_1d="Surface Potential (V)",
        radial_col_prefix="surface_potential_v",
        cumulative_primary_col="mean_potential_v",
        cumulative_secondary_col=None,
        kpi_help_builder=_charging_kpi_helps,
    ),
}


def _consume_explorer_nonce(session_key: str, payload: dict[str, Any]) -> bool:
    nonce = payload.get("nonce")
    if nonce is not None and nonce == st.session_state.get(session_key):
        return False
    st.session_state[session_key] = nonce
    return True


def resolve_session_physics_context(state: Any) -> tuple[MachineConfig, EnvironmentProperties]:
    """Return effective (MachineConfig with active Wafer, active EnvironmentProperties) from state."""
    raw_machine: MachineConfig = state.machine_config
    return resolve_physics_context(
        raw_machine,
        wafer=state.get("active_wafer"),
        environment=state.get("active_environment"),
    )


def render_physics_explorer(
    spec: PhysicsExplorerSpec,
    *,
    unified_mgr: UnifiedSimulationManager | None = None,
    mgr: BackgroundJobManager | None = None,
    register_library_result: Callable[[SimulationResult], str],
    prompt_save_fn: Callable[..., tuple[str, Path | None]] | None = None,
) -> None:
    """Render a unified Preview + Simulation physics explorer with 60 FPS HTML5 Canvas."""
    del mgr  # Legacy parameter kept optional for signature compatibility
    if unified_mgr is None:
        unified_mgr = UnifiedSimulationManager()

    mod = spec.module_name
    st.header(spec.header)
    recipe: Recipe = st.session_state.recipe
    machine, env = resolve_session_physics_context(st.session_state)
    cfg: SimConfig = st.session_state.sim_config
    init_film_um = float(st.session_state.get("initial_film_um", 0.0))
    session_id = str(st.session_state.get("live_preview_session_id", "default"))

    with st.expander(spec.params_expander_title, expanded=True):
        cols = st.columns(spec.n_param_columns)
        for field_spec in spec.param_fields:
            with cols[field_spec.col_index]:
                render_param_input(cfg, field_spec)
        st.session_state.sim_config = cfg

    fast_res = max(24, min(64, cfg.grid_resolution))
    sim_res = cfg.grid_resolution
    fast_key = compute_explorer_cache_key(
        mod,
        "preview",
        recipe,
        machine,
        cfg,
        grid_resolution=fast_res,
        initial_film_thickness_um=init_film_um,
        environment=env,
    )
    sim_key = compute_explorer_cache_key(
        mod,
        "simulation",
        recipe,
        machine,
        cfg,
        grid_resolution=sim_res,
        initial_film_thickness_um=init_film_um,
        environment=env,
    )

    btn_prev_key = f"btn_{mod}_refresh_preview"
    btn_sim_key = f"btn_{mod}_run_simulation"
    header_row_key = f"{mod}_sim_header_row"
    st.markdown(
        f"""
        <style>
        .st-key-{btn_prev_key} button {{
            background-color: #175d73 !important;
            border-color: #4ce8ff !important;
            color: #ffffff !important;
            white-space: nowrap !important;
        }}
        .st-key-{btn_prev_key} button:hover {{
            background-color: #1e7894 !important;
            border-color: #4ce8ff !important;
            color: #ffffff !important;
        }}
        .st-key-{btn_sim_key} button {{
            background-color: #1e3a5f !important;
            border-color: #60a5fa !important;
            color: #ffffff !important;
            white-space: nowrap !important;
        }}
        .st-key-{btn_sim_key} button:hover {{
            background-color: #274c7d !important;
            border-color: #93c5fd !important;
            color: #ffffff !important;
        }}
        .st-key-{header_row_key} h3 {{
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.2 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key=header_row_key):
        h_title, h_prev, h_run, h_status = st.columns(
            [1.0, 1.05, 1.4, 2.55], vertical_alignment="center"
        )
        with h_title:
            st.subheader("Simulator")
        with h_prev:
            refresh_clicked = st.button(
                spec.preview_button_label, key=btn_prev_key, type="primary"
            )
        with h_run:
            run_sim_clicked = st.button(
                spec.run_button_label,
                key=btn_sim_key,
                help=f"Run full {sim_res}×{sim_res} {spec.job_label} simulation.",
            )

    if run_sim_clicked:
        unified_mgr.submit_explorer(
            sim_key,
            module_name=mod,
            mode="simulation",
            recipe=recipe,
            machine_config=machine,
            sim_config=cfg,
            grid_resolution=sim_res,
            initial_film_thickness_um=init_film_um,
            session_id=session_id,
            force=True,
            environment=env,
        )
    elif refresh_clicked:
        unified_mgr.submit_explorer(
            fast_key,
            module_name=mod,
            mode="preview",
            recipe=recipe,
            machine_config=machine,
            sim_config=cfg,
            grid_resolution=fast_res,
            initial_film_thickness_um=init_film_um,
            session_id=session_id,
            force=True,
            environment=env,
        )

    cached_sim = unified_mgr.get_cached_explorer(sim_key)
    cached_fast = unified_mgr.get_cached_explorer(fast_key)
    active_pair = cached_sim if cached_sim is not None else cached_fast

    bundle_key = f"latest_{mod}_bundle"
    bundle_res_id_key = f"{mod}_bundle_res_id"
    res_key = f"latest_{mod}_result"
    reg_key = f"{mod}_registered_sim_key"
    if active_pair is not None:
        st.session_state[bundle_key] = active_pair[0]
        st.session_state[res_key] = active_pair[1]
        st.session_state[bundle_res_id_key] = id(active_pair[1])
    if cached_sim is not None and st.session_state.get(reg_key) != sim_key:
        register_library_result(cached_sim[1])
        st.session_state[reg_key] = sim_key

    @st.fragment(run_every="0.5s")
    def _poll_explorer() -> None:
        sim_st = unified_mgr.status_explorer(sim_key)
        fast_st = unified_mgr.status_explorer(fast_key)
        if sim_st.state == ExplorerJobState.RUNNING:
            st.progress(
                max(0.0, min(1.0, sim_st.progress)),
                text=f"{sim_st.stage_label} ({int(sim_st.progress * 100)}%)...",
            )
        elif sim_st.state == ExplorerJobState.READY and cached_sim is None:
            st.rerun()
        elif fast_st.state == ExplorerJobState.RUNNING:
            st.progress(
                max(0.0, min(1.0, fast_st.progress)),
                text=f"{fast_st.stage_label} ({int(fast_st.progress * 100)}%)...",
            )
        elif fast_st.state == ExplorerJobState.READY and active_pair is None:
            st.rerun()
        elif sim_st.state == ExplorerJobState.ERROR:
            st.warning(f"{spec.job_label} simulation error: {sim_st.error}")
        elif fast_st.state == ExplorerJobState.ERROR:
            st.warning(f"{spec.job_label} preview error: {fast_st.error}")
        else:
            st.caption(
                f'Click "{spec.preview_button_label}" or "{spec.run_button_label}"'
            )

    with h_status:
        sim_st_now = unified_mgr.status_explorer(sim_key)
        fast_st_now = unified_mgr.status_explorer(fast_key)
        if sim_st_now.state == ExplorerJobState.RUNNING:
            _poll_explorer()
        elif active_pair is not None and fast_st_now.state != ExplorerJobState.RUNNING:
            b_now = active_pair[0]
            mode_lbl = "Simulation" if b_now.mode == "simulation" else "Preview"
            st.caption(f"{mode_lbl}({b_now.gn}x{b_now.gn}) — {b_now.compute_ms / 1000.0:.2f}s")
        elif refresh_clicked or run_sim_clicked or fast_st_now.state == ExplorerJobState.RUNNING:
            _poll_explorer()
        elif sim_st_now.state == ExplorerJobState.ERROR:
            st.warning(f"{spec.job_label} simulation error: {sim_st_now.error}")
        elif fast_st_now.state == ExplorerJobState.ERROR:
            st.warning(f"{spec.job_label} preview error: {fast_st_now.error}")
        else:
            has_sim_liq = unified_mgr.has_liquid_cache(
                recipe,
                machine,
                cfg,
                grid_resolution=sim_res,
                initial_film_thickness_um=init_film_um,
                environment=env,
            )
            has_fast_liq = unified_mgr.has_liquid_cache(
                recipe,
                machine,
                cfg,
                grid_resolution=fast_res,
                initial_film_thickness_um=init_film_um,
                environment=env,
            )
            if has_sim_liq or has_fast_liq:
                st.caption(
                    f'Liquid cache ready — click "{spec.preview_button_label}" or "{spec.run_button_label}" for fast replay'
                )
            else:
                st.caption(
                    f'Click "{spec.preview_button_label}" or "{spec.run_button_label}"'
                )

    bundle: ExplorerPlaybackBundle | None = (
        active_pair[0] if active_pair is not None else st.session_state.get(bundle_key)
    )
    result: SimulationResult | None = (
        active_pair[1] if active_pair is not None else st.session_state.get(res_key)
    )
    mod_res = result.module_outputs.get(mod) if result is not None else None
    if (
        result is not None
        and isinstance(mod_res, spec.result_type)
        and (bundle is None or st.session_state.get(bundle_res_id_key) != id(result))
    ):
        bundle = build_explorer_playback_bundle(mod, result, cfg, mode="simulation")
        st.session_state[bundle_key] = bundle
        st.session_state[bundle_res_id_key] = id(result)
    if bundle is None or result is None or not isinstance(mod_res, spec.result_type):
        st.info(
            f'Configure your recipe & {spec.job_label} parameters and click **{spec.preview_button_label}** or **{spec.run_button_label}**.'
        )
        return

    kpis = spec.kpi_builder(mod_res, result)
    kpi_helps = (
        spec.kpi_help_builder(float(result.edge_exclusion_mm))
        if spec.kpi_help_builder is not None
        else (None,) * len(kpis)
    )
    kpi_cols = st.columns(len(kpis))
    for col, (k_label, k_val), k_help in zip(kpi_cols, kpis, kpi_helps):
        col.metric(k_label, k_val, help=k_help)

    speed_key = f"{mod}_canvas_speed"
    rad_chk_key = f"{mod}_canvas_radial_current"
    cum_chk_key = f"{mod}_canvas_cum_current"
    share_chk_key = f"{mod}_canvas_share_current"
    dl_key = f"{mod}_canvas_pending_download"
    nonce_key = f"{mod}_canvas_last_nonce"

    pending_dl = st.session_state.get(dl_key)
    if pending_dl is not None:
        st.session_state[dl_key] = None

    action = render_explorer_canvas_component(
        bundle,
        title_2d=spec.canvas_2d_title,
        title_1d=spec.canvas_1d_title,
        title_cum=spec.canvas_cum_title,
        y_label_1d=spec.y_label_1d,
        video_button_label=spec.video_button_label,
        radial_csv_button_label=spec.radial_csv_button_label,
        cumulative_csv_button_label=spec.cumulative_csv_button_label,
        initial_speed=float(st.session_state.get(speed_key, 1.0)),
        initial_radial_current_time=bool(st.session_state.get(rad_chk_key, False)),
        initial_cumulative_current_time=bool(st.session_state.get(cum_chk_key, False)),
        initial_charge_share_current_time=bool(st.session_state.get(share_chk_key, False)),
        pending_download=pending_dl,
        key=f"{mod}_explorer_canvas_widget",
    )

    if isinstance(action, dict) and _consume_explorer_nonce(nonce_key, action):
        speed = float(action.get("speed", 1.0))
        st.session_state[speed_key] = speed
        if "radial_current_time" in action:
            st.session_state[rad_chk_key] = bool(action["radial_current_time"])
        if "cumulative_current_time" in action:
            st.session_state[cum_chk_key] = bool(action["cumulative_current_time"])
        if "charge_share_current_time" in action:
            st.session_state[share_chk_key] = bool(action["charge_share_current_time"])

        out_dir: Path = st.session_state.export_dir
        safe_name = sanitize_output_name(bundle.recipe_name)
        act_type = action.get("type")
        speed_tag = f"{speed:g}".replace(".", "p")
        export_spec: tuple[str, str, str, str, Callable[[Path], None]] | None = None

        if act_type == "generate_video":
            default_name = f"{safe_name}_{mod}_video_{speed_tag}x.mp4"

            def _render_vid(target: Path) -> None:
                with st.spinner(f"Generating {spec.job_label} video (.mp4)..."):
                    render_explorer_video_mp4(target, bundle, playback_speed=speed)

            export_spec = (
                default_name,
                f"Save {spec.job_label} Video (.mp4)",
                ".mp4",
                "video/mp4",
                _render_vid,
            )
        elif act_type == "export_radial_csv":
            rad_cur = bool(action.get("radial_current_time", False))
            if rad_cur:
                f_idx = int(action.get("frame_idx", 0))
                t_val, r_mm, means, stds = bundle.radial_frame(f_idx)
                t_tag = f"{t_val:.2f}s".replace(".", "p")
                default_name = f"{safe_name}_{mod}_radial_t{t_tag}.csv"

                def _export_rad(target: Path) -> None:
                    export_explorer_radial_csv(
                        target,
                        r_centers_mm=r_mm,
                        mean_vals=means,
                        std_vals=stds,
                        value_col_prefix=spec.radial_col_prefix,
                        time_s=t_val,
                    )
            else:
                t_end, r_mm, means, stds = bundle.final_radial()
                default_name = f"{safe_name}_{mod}_radial_final.csv"

                def _export_rad(target: Path) -> None:
                    export_explorer_radial_csv(
                        target,
                        r_centers_mm=r_mm,
                        mean_vals=means,
                        std_vals=stds,
                        value_col_prefix=spec.radial_col_prefix,
                        time_label=f"final({t_end:.2f}s)",
                    )

            export_spec = (
                default_name,
                f"Save {spec.job_label} Radial CSV (.csv)",
                ".csv",
                "text/csv",
                _export_rad,
            )
        elif act_type == "export_cumulative_csv":
            cum_cur = bool(action.get("cumulative_current_time", False))
            t_cur = float(action.get("time_s", bundle.total_duration_s))
            if cum_cur:
                t_tag = f"{t_cur:.2f}s".replace(".", "p")
                default_name = f"{safe_name}_{mod}_cumulative_to_{t_tag}.csv"
            else:
                default_name = f"{safe_name}_{mod}_cumulative_full.csv"

            def _export_cum(target: Path) -> None:
                extra_cols: list[tuple[str, Sequence[float]]] = []
                if bundle.cumulative_primary_std is not None and len(bundle.cumulative_primary_std) > 0:
                    extra_cols.append((f"{spec.cumulative_primary_col}_std", bundle.cumulative_primary_std))
                if bundle.cumulative_min is not None and len(bundle.cumulative_min) > 0:
                    extra_cols.append(("min_potential_v", bundle.cumulative_min))
                if bundle.cumulative_max is not None and len(bundle.cumulative_max) > 0:
                    extra_cols.append(("max_potential_v", bundle.cumulative_max))
                export_explorer_cumulative_csv(
                    target,
                    times_s=bundle.cumulative_times,
                    primary_vals=bundle.cumulative_primary,
                    primary_col=spec.cumulative_primary_col,
                    secondary_vals=bundle.cumulative_secondary,
                    secondary_col=spec.cumulative_secondary_col,
                    extra_columns=extra_cols or None,
                    max_time_s=t_cur if cum_cur else None,
                )

            export_spec = (
                default_name,
                f"Save {spec.job_label} Cumulative CSV (.csv)",
                ".csv",
                "text/csv",
                _export_cum,
            )
        elif act_type == "export_charge_share_csv" and bundle.charge_share:
            share_cur = bool(action.get("charge_share_current_time", False))
            t_cur = float(action.get("time_s", bundle.total_duration_s))
            if share_cur:
                t_tag = f"{t_cur:.2f}s".replace(".", "p")
                default_name = f"{safe_name}_charge_share_to_{t_tag}.csv"
            else:
                default_name = f"{safe_name}_charge_share_full.csv"

            def _export_share(target: Path) -> None:
                assert bundle.charge_share is not None
                export_explorer_cumulative_csv(
                    target,
                    times_s=bundle.charge_share["times"],
                    primary_vals=bundle.charge_share["surface_pct"],
                    primary_col="surface_charge_share_pct",
                    secondary_vals=bundle.charge_share["liquid_pct"],
                    secondary_col="liquid_charge_share_pct",
                    max_time_s=t_cur if share_cur else None,
                )

            export_spec = (
                default_name,
                "Save Surface vs Liquid Charge Share CSV (.csv)",
                ".csv",
                "text/csv",
                _export_share,
            )

        if export_spec is not None:
            default_name, dialog_prompt, default_ext, mime, render_fn = export_spec
            if prompt_save_fn is not None:
                save_status, target_path = prompt_save_fn(
                    default_name,
                    prompt=dialog_prompt,
                    default_ext=default_ext,
                )
            else:
                save_status, target_path = "unavailable", None

            if save_status == "canceled":
                st.rerun()
            else:
                render_target = (
                    target_path
                    if (save_status == "selected" and target_path is not None)
                    else (out_dir / default_name)
                )
                render_fn(render_target)
                if not (save_status == "selected" and target_path is not None):
                    st.session_state[dl_key] = {
                        "filename": default_name,
                        "mime": mime,
                        "data_b64": base64.b64encode(render_target.read_bytes()).decode("ascii"),
                        "nonce": uuid.uuid4().hex,
                    }
                st.rerun()
