"""Spec-driven coupled-physics explorer UI and SimConfig-bound parameter controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.physics.charging import ChargingResult
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.pre import PREResult
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.batch import sanitize_output_name
from eos_sim.reporting.comparison import compute_uniformity_stats
from eos_sim.reporting.export import (
    export_charging_radial_csv,
    export_defect_map_csv,
    export_etching_radial_csv,
    export_pre_radial_csv,
    render_charging_summary_png,
    render_etching_summary_png,
    render_pre_summary_png,
)
from eos_sim.reporting.jobs import BackgroundJobManager, JobStatus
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
    kpi_builder: Callable[[Any, SimulationResult, SimConfig], tuple[tuple[str, str], ...]]
    figure_2d_builder: Callable[[Any, SimulationResult, SimConfig, int | None], go.Figure]
    figure_1d_builder: Callable[[Any], go.Figure]
    figure_evolution_builder: Callable[[Any], go.Figure]
    artifacts: tuple[ExportArtifactSpec, ...]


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


def _etching_kpis(
    etch_res: EtchingResult, result: SimulationResult, cfg: SimConfig
) -> tuple[tuple[str, str], ...]:
    stats = compute_uniformity_stats(
        etch_res.final_etch_amount,
        result.grid,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    return (
        ("Mean Etching (Valid)", f"{stats.mean:.4g} a.u."),
        ("Max Etching (Valid)", f"{stats.max_val:.4g} a.u."),
        ("Non-Uniformity (NU%)", "N/A" if np.isnan(stats.nu_pct) else f"{stats.nu_pct:.2f}%"),
        ("3-Sigma (%)", "N/A" if np.isnan(stats.three_sigma_pct) else f"{stats.three_sigma_pct:.2f}%"),
    )


def _etching_figure_2d(
    etch_res: EtchingResult, result: SimulationResult, cfg: SimConfig, kf_idx: int | None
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
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    return build_etching_heatmap_figure(
        etch_res.final_etch_amount,
        result.grid,
        title=f"2D Etching Amount — {result.recipe_name}",
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )


def _etching_figure_1d(etch_res: EtchingResult) -> go.Figure:
    return build_radial_profile_figure(
        etch_res.radial_etch_amount,
        title="1D Radial Etching Amount Profile",
        y_label="Etching Amount (a.u.)",
    )


# --- PRE spec builders ---


def _pre_kpis(
    pre_res: PREResult, result: SimulationResult, cfg: SimConfig
) -> tuple[tuple[str, str], ...]:
    dose_stats = compute_uniformity_stats(
        pre_res.final_cleaning_dose,
        result.grid,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    return (
        ("Overall PRE (%)", f"{pre_res.overall_pre_pct:.2f}%"),
        ("Remaining Defects", f"{pre_res.remaining_defect_count} / {pre_res.initial_defect_count}"),
        ("Seed", f"{pre_res.seed}"),
        ("Cleaning Dose NU%", "N/A" if np.isnan(dose_stats.nu_pct) else f"{dose_stats.nu_pct:.2f}%"),
    )


def _pre_figure_2d(
    pre_res: PREResult, result: SimulationResult, cfg: SimConfig, kf_idx: int | None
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
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    return build_pre_defect_map_figure(
        pre_res.final_cleaning_dose,
        pre_res.final_defect_x_mm,
        pre_res.final_defect_y_mm,
        pre_res.final_defect_state,
        result.grid,
        title=f"2D Cleaning Dose & Defect Map — {result.recipe_name}",
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )


def _pre_figure_1d(pre_res: PREResult) -> go.Figure:
    return build_radial_profile_figure(
        pre_res.radial_cleaning_dose,
        title="1D Radial Cleaning Dose Profile",
        y_label="Cleaning Dose (a.u.)",
    )


# --- Charging spec builders ---


def _charging_kpis(
    chg_res: ChargingResult, result: SimulationResult, cfg: SimConfig
) -> tuple[tuple[str, str], ...]:
    stats = compute_uniformity_stats(
        chg_res.final_surface_potential_v,
        result.grid,
        edge_exclusion_mm=cfg.edge_exclusion_mm,
    )
    return (
        ("Mean Potential (Valid)", f"{stats.mean:+.3g} V"),
        ("Min Potential (Valid)", f"{stats.min_val:+.3g} V"),
        ("Max Potential (Valid)", f"{stats.max_val:+.3g} V"),
        ("Max |Potential|", f"{chg_res.max_abs_potential_v:.3g} V"),
    )


def _charging_figure_2d(
    chg_res: ChargingResult, result: SimulationResult, cfg: SimConfig, kf_idx: int | None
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
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
    return build_charging_heatmap_figure(
        chg_res.final_surface_potential_v,
        result.grid,
        title=f"2D Surface Potential (KPFM) — {result.recipe_name}",
        edge_exclusion_mm=cfg.edge_exclusion_mm,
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
            ParamFieldSpec("etching_shear_coeff", "Shear Coeff (1/Pa)", "etch_shear_coeff", 3),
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
    ),
    "pre": PhysicsExplorerSpec(
        module_name="pre",
        header="PRE & Reproducible Defect Map Explorer",
        params_expander_title="PRE & Defect Map Parameters",
        n_param_columns=4,
        param_fields=(
            ParamFieldSpec("pre_alpha", "Alpha (Shear)", "pre_ui_alpha", 0),
            ParamFieldSpec("pre_beta", "Beta (Impact)", "pre_ui_beta", 0),
            ParamFieldSpec("pre_defect_cali", "Defect Map Cali", "pre_ui_cali", 1),
            ParamFieldSpec("pre_trans_sensitivity", "Transport Sensitivity", "pre_ui_trans", 1),
            ParamFieldSpec("pre_redep_coeff", "Re-deposition Coeff (1/s)", "pre_ui_redep", 2),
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
    ),
    "charging": PhysicsExplorerSpec(
        module_name="charging",
        header="Charging (KPFM Surface Potential) Explorer",
        params_expander_title="Charging (KPFM) SI Parameters",
        n_param_columns=3,
        param_fields=(
            ParamFieldSpec(
                "charging_efficiency",
                "Charging Efficiency (C/(m^3*Pa))",
                "chg_ui_eff",
                0,
                number_format="%.3e",
            ),
            ParamFieldSpec("charging_rpm_factor", "RPM Scaling Factor", "chg_ui_rpm_fac", 0),
            ParamFieldSpec("surface_diffusion_coeff", "Surface Diffusion Coeff", "chg_ui_diff", 1),
            ParamFieldSpec(
                "charging_base_spin_decay_per_s",
                "Liquid Spin Decay (1/s)",
                "chg_ui_spin_dec",
                1,
            ),
            ParamFieldSpec(
                "kpfm_capacitance",
                "KPFM Equiv. Capacitance (F/m^2)",
                "chg_ui_cap",
                2,
                number_format="%.3e",
            ),
            ParamFieldSpec(
                "charging_spray_radius_mm",
                "Spray Impact Radius (mm)",
                "chg_ui_spray_r",
                2,
                number_format="%.3g",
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
    ),
}


def _ensure_cached_exports(
    spec: PhysicsExplorerSpec, result: SimulationResult, out_dir: Path
) -> dict[str, Path]:
    mod = spec.module_name
    key_name = f"{mod}_exported_key"
    files_name = f"{mod}_exported_files"
    res_key = id(result)
    cached_files = st.session_state.get(files_name)
    if st.session_state.get(key_name) == res_key and cached_files:
        return dict(cached_files)
    files = {
        art.key: art.exporter(out_dir / art.cache_filename, result)
        for art in spec.artifacts
    }
    st.session_state[key_name] = res_key
    st.session_state[files_name] = files
    return files


def _submit_explorer_job(
    spec: PhysicsExplorerSpec,
    mgr: BackgroundJobManager,
    recipe: Recipe,
    machine: MachineConfig,
    cfg: SimConfig,
    mp4_target: Path | None,
) -> None:
    mod = spec.module_name
    st.session_state[f"{mod}_job_error"] = None
    kwargs: dict[str, Any] = {
        "initial_film_thickness_um": float(st.session_state.initial_film_um),
        f"enable_{mod}": True,
        f"output_{mod}_video_path": mp4_target,
    }
    job_id = mgr.submit_simulation(recipe, machine, cfg, **kwargs)
    st.session_state[f"{mod}_job_id"] = job_id
    st.rerun()


def render_physics_explorer(
    spec: PhysicsExplorerSpec,
    *,
    mgr: BackgroundJobManager,
    register_library_result: Callable[[SimulationResult], str],
) -> None:
    """Render a coupled-physics explorer workspace from its declarative PhysicsExplorerSpec."""
    mod = spec.module_name
    job_id_key = f"{mod}_job_id"
    job_err_key = f"{mod}_job_error"
    res_key = f"latest_{mod}_result"
    vid_key = f"latest_{mod}_video_path"
    exp_key = f"{mod}_exported_key"

    st.header(spec.header)
    recipe: Recipe = st.session_state.recipe
    machine: MachineConfig = st.session_state.machine_config
    cfg: SimConfig = st.session_state.sim_config

    with st.expander(spec.params_expander_title, expanded=True):
        cols = st.columns(spec.n_param_columns)
        for field_spec in spec.param_fields:
            with cols[field_spec.col_index]:
                render_param_input(cfg, field_spec)
        st.session_state.sim_config = cfg

    active_id: str | None = st.session_state[job_id_key]
    active_snap = mgr.get_status(active_id) if active_id is not None else None
    is_running = active_snap is not None and active_snap.status in (
        JobStatus.PENDING,
        JobStatus.RUNNING,
    )

    c_stream, c_run, c_stat = st.columns([1.2, 1.4, 2.4])
    with c_stream:
        stream_mp4 = st.checkbox(spec.stream_checkbox_label, value=True, key=spec.stream_checkbox_key)
    with c_run:
        if st.button(spec.run_button_label, type="primary", disabled=is_running):
            out_dir: Path = st.session_state.export_dir
            safe_name = sanitize_output_name(recipe.name)
            mp4_target = out_dir / f"{safe_name}_{mod}.mp4" if stream_mp4 else None
            _submit_explorer_job(spec, mgr, recipe, machine, cfg, mp4_target)

    @st.fragment(run_every="1s")
    def _poll_job() -> None:
        jid: str | None = st.session_state[job_id_key]
        if jid is None:
            return
        snap = mgr.get_status(jid)
        if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
            st.progress(
                snap.progress,
                text=f"{spec.job_label} Job `{jid}` ({snap.recipe_name}): {snap.status.value}",
            )
        elif snap.status == JobStatus.COMPLETED:
            res = mgr.get_result(jid)
            if res is not None and st.session_state[res_key] is not res:
                st.session_state[res_key] = res
                st.session_state[vid_key] = getattr(snap, f"{mod}_video_path")
                st.session_state[exp_key] = None
                st.session_state[job_id_key] = None
                register_library_result(res)
                st.rerun()
        elif snap.status in (JobStatus.FAILED, JobStatus.CANCELLED):
            st.session_state[job_err_key] = f"{spec.job_label} job `{jid}` failed: {snap.error}"
            st.session_state[job_id_key] = None
            st.rerun()

    with c_stat:
        _poll_job()

    if st.session_state[job_err_key]:
        st.error(st.session_state[job_err_key])

    result: SimulationResult | None = st.session_state[res_key]
    mod_res = result.module_outputs.get(mod) if result is not None else None
    if result is None or not isinstance(mod_res, spec.result_type):
        st.info(spec.empty_info_markdown)
        return

    kpis = spec.kpi_builder(mod_res, result, cfg)
    kpi_cols = st.columns(len(kpis))
    for col, (k_label, k_val) in zip(kpi_cols, kpis):
        col.metric(k_label, k_val)

    st.subheader(spec.scrubber_subheader)
    keyframes = getattr(mod_res, "keyframes", ())
    if keyframes:
        max_idx = len(keyframes) - 1
        kf_idx: int | None = (
            st.slider(
                spec.scrubber_slider_label,
                min_value=0,
                max_value=max_idx,
                value=max_idx,
                key=spec.scrubber_slider_key,
            )
            if max_idx > 0
            else 0
        )
    else:
        kf_idx = None
    fig_2d = spec.figure_2d_builder(mod_res, result, cfg, kf_idx)
    st.plotly_chart(fig_2d, use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        st.plotly_chart(spec.figure_1d_builder(mod_res), use_container_width=True)
    with p2:
        st.plotly_chart(spec.figure_evolution_builder(mod_res), use_container_width=True)

    st.divider()
    st.subheader(spec.exports_subheader)
    out_dir = st.session_state.export_dir
    files = _ensure_cached_exports(spec, result, out_dir)
    safe_res_name = sanitize_output_name(result.recipe_name)

    exp_cols = st.columns(len(spec.artifacts) + 1)
    for col, art in zip(exp_cols[:-1], spec.artifacts):
        with col:
            st.download_button(
                art.button_label,
                data=files[art.key].read_bytes(),
                file_name=f"{safe_res_name}_{art.file_suffix}",
                mime=art.mime,
            )
    with exp_cols[-1]:
        vid_path: Path | None = st.session_state[vid_key]
        if vid_path is not None and vid_path.exists():
            st.download_button(
                spec.download_mp4_label,
                data=vid_path.read_bytes(),
                file_name=vid_path.name,
                mime="video/mp4",
            )
        elif st.button(spec.stream_now_button_label, disabled=is_running):
            mp4_target = out_dir / f"{safe_res_name}_{mod}.mp4"
            _submit_explorer_job(spec, mgr, recipe, machine, cfg, mp4_target)

    saved_vid = st.session_state[vid_key]
    if saved_vid is not None and Path(saved_vid).exists():
        st.video(str(saved_vid))
