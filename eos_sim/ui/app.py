"""Multi-page Streamlit UI for Recipe Editor and Film / Spin-Dry Explorer."""

from __future__ import annotations

import base64
from collections.abc import MutableMapping
from dataclasses import replace
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Literal, cast
import uuid
import zipfile

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import streamlit as st

from eos_sim.calibration import (
    CORE_PARAMETERS_BY_TARGET,
    UPSTREAM_THIN_FILM_PARAMETERS,
    CalibrationDatasetEntry,
    CalibrationJobManager,
    CalibrationJobStatus,
    CalibrationResult,
    CalibrationTarget,
    DatasetSplit,
    NormalizationMode,
    SensitivityReport,
    SpatialWeightingMode,
    TuningParameterSpec,
    build_synthetic_dataset_entry,
    default_tuning_parameters,
    parse_experimental_curve_csv,
    should_use_log_scale,
)
from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.kinematics import find_incompatible_process_arms
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
    WaferGeometry,
    resolve_physics_context,
)
from eos_sim.core.presets import PresetCategory, PresetLibrary
from eos_sim.core.recipe_io import (
    load_recipe_bundle,
    parse_recipe_bytes,
    serialize_recipe_json,
)
from eos_sim.core.runtime import is_frozen, resolve_por_path
from eos_sim.physics.explorer_bundle import UnifiedSimulationManager
from eos_sim.physics.pre import PREResult
from eos_sim.physics.preview import (
    LivePreviewFilmManager,
    PreviewJobState,
    build_live_preview_bundle,
    compute_live_preview_film_data,
)
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.batch import (
    BatchExportOptions,
    BatchExportReport,
    BatchJobManager,
    BatchJobStatus,
    BatchRecipeInput,
    sanitize_output_name,
)
from eos_sim.reporting.comparison import (
    SUPPORTED_METRICS,
    available_metrics_for_results,
    compare_simulation_results,
    validate_grid_alignment,
)
from eos_sim.reporting.export import (
    export_comparison_radial_csv,
    export_comparison_summary_csv,
    export_explorer_cumulative_csv,
    export_preview_radial_csv,
)
from eos_sim.reporting.jobs import BackgroundJobManager, JobStatus
from eos_sim.reporting.live_export import (
    render_live_liquid_film_video_mp4,
    render_live_moving_pattern_png,
    render_live_preview_video_mp4,
)
from eos_sim.ui.live_preview import render_live_preview_component
from eos_sim.ui.physics_setup import apply_active_selection, render_physics_setup_page
from eos_sim.ui.physics_explorer import (
    EXPLORER_SPECS,
    render_physics_explorer,
    resolve_session_physics_context,
)
from eos_sim.ui.process_strip import (
    apply_process_strip_action,
    render_process_strip,
)
from eos_sim.ui.sweep_steps_editor import (
    apply_sweep_steps_update,
    render_sweep_steps_editor,
)
from eos_sim.ui.plots import (
    build_calibration_fit_figure,
    build_calibration_history_figure,
    build_calibration_residual_figure,
    build_diff_map_2d_figure,
    build_multi_recipe_radial_figure,
    build_sensitivity_bar_figure,
)

@st.cache_resource
def get_job_manager() -> BackgroundJobManager:
    """Persistent process-pool manager surviving Streamlit reruns."""
    return BackgroundJobManager(max_workers=2)


@st.cache_resource
def get_calibration_manager() -> CalibrationJobManager:
    """Persistent background calibration manager surviving Streamlit reruns."""
    return CalibrationJobManager()


@st.cache_resource
def get_batch_manager() -> BatchJobManager:
    """Persistent background batch export manager surviving Streamlit reruns."""
    return BatchJobManager()


@st.cache_resource
def get_unified_sim_manager() -> UnifiedSimulationManager:
    """Persistent shared-cache manager coordinating Liquid, Etching, PRE, and Charging."""
    return UnifiedSimulationManager(max_trajectory_entries=4, max_workers=2)


@st.cache_resource
def get_live_preview_manager() -> LivePreviewFilmManager:
    """Persistent daemon-thread background film preview manager sharing Liquid cache."""
    return get_unified_sim_manager().liquid_manager


def _consume_component_nonce(session_key: str, payload: dict[str, Any]) -> bool:
    """Return True once per unique component trigger nonce and record it in session state."""
    nonce = payload.get("nonce")
    if nonce is not None and nonce == st.session_state.get(session_key):
        return False
    st.session_state[session_key] = nonce
    return True


def _default_bundle() -> tuple[Recipe, MachineConfig, SimConfig]:
    por_path = resolve_por_path()
    if por_path.exists():
        bundle = load_recipe_bundle(por_path)
        return bundle.recipe, bundle.machine_config, bundle.sim_config
    default_recipe = Recipe(
        name="Default_Rinse",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=5.0,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-80.0, speed=20.0), Step(pos=10.0, speed=20.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )
    return default_recipe, MachineConfig.eos(), SimConfig()


def _set_active_bundle(recipe: Recipe, machine: MachineConfig, cfg: SimConfig) -> None:
    st.session_state.recipe = recipe
    st.session_state.machine_config = machine
    st.session_state.sim_config = cfg
    st.session_state.active_tool = machine
    st.session_state.active_wafer = machine.wafer
    st.session_state.selected_process_idx = 0
    st.session_state.recipe_editor_rev = int(st.session_state.get("recipe_editor_rev", 0)) + 1


def _resolve_active_context() -> tuple[MachineConfig, EnvironmentProperties]:
    """Return effective (MachineConfig with active Wafer, active EnvironmentProperties)."""
    return resolve_session_physics_context(st.session_state)


def _init_session_state() -> None:
    if "recipe_editor_rev" not in st.session_state:
        st.session_state.recipe_editor_rev = 0
    if "preset_library" not in st.session_state:
        st.session_state.preset_library = PresetLibrary()
    if "recipe" not in st.session_state:
        _set_active_bundle(*_default_bundle())
    lib: PresetLibrary = st.session_state.preset_library
    state_map = cast(MutableMapping[str, Any], st.session_state)
    if "active_wafer" not in st.session_state:
        wafer_names = lib.list_preset_names("wafer")
        cur_w = st.session_state.machine_config.wafer.name
        w_name = cur_w if cur_w in wafer_names else wafer_names[0]
        apply_active_selection(state_map, "wafer", lib.get_preset("wafer", w_name))
    if "active_tool" not in st.session_state:
        tool_names = lib.list_preset_names("tool")
        cur_m = st.session_state.machine_config

        def _tool_speed(name: str) -> float:
            tool = lib.get_preset("tool", name)
            assert isinstance(tool, MachineConfig)
            return tool.max_nozzle_speed_mms

        t_name = cur_m.name if cur_m.name in tool_names else next(
            (n for n in tool_names if abs(_tool_speed(n) - cur_m.max_nozzle_speed_mms) < 0.5),
            tool_names[0],
        )
        apply_active_selection(state_map, "tool", lib.get_preset("tool", t_name))
    if "active_environment" not in st.session_state:
        env_names = lib.list_preset_names("environment")
        apply_active_selection(state_map, "environment", lib.get_preset("environment", env_names[0]))
    # Temporarily force dry wafer start (0.0 um) across all pages/sessions.
    st.session_state.initial_film_um = 0.0
    if "active_job_id" not in st.session_state:
        st.session_state.active_job_id = None
    if "last_job_error" not in st.session_state:
        st.session_state.last_job_error = None
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "latest_video_path" not in st.session_state:
        st.session_state.latest_video_path = None
    if "exported_result_key" not in st.session_state:
        st.session_state.exported_result_key = None
    if "exported_files" not in st.session_state:
        st.session_state.exported_files = {}
    if "export_dir" not in st.session_state:
        st.session_state.export_dir = Path(tempfile.mkdtemp(prefix="eos_sim_ui_"))
    if "simulation_library" not in st.session_state:
        st.session_state.simulation_library = {}
    if "por_recipe_name" not in st.session_state:
        st.session_state.por_recipe_name = None
    if "comparison_pending_jobs" not in st.session_state:
        st.session_state.comparison_pending_jobs = {}
    if "comparison_job_errors" not in st.session_state:
        st.session_state.comparison_job_errors = []
    if "etching_job_id" not in st.session_state:
        st.session_state.etching_job_id = None
    if "etching_job_error" not in st.session_state:
        st.session_state.etching_job_error = None
    if "latest_etching_result" not in st.session_state:
        st.session_state.latest_etching_result = None
    if "latest_etching_video_path" not in st.session_state:
        st.session_state.latest_etching_video_path = None
    if "etching_exported_key" not in st.session_state:
        st.session_state.etching_exported_key = None
    if "etching_exported_files" not in st.session_state:
        st.session_state.etching_exported_files = {}
    if "pre_job_id" not in st.session_state:
        st.session_state.pre_job_id = None
    if "pre_job_error" not in st.session_state:
        st.session_state.pre_job_error = None
    if "latest_pre_result" not in st.session_state:
        st.session_state.latest_pre_result = None
    if "latest_pre_video_path" not in st.session_state:
        st.session_state.latest_pre_video_path = None
    if "pre_exported_key" not in st.session_state:
        st.session_state.pre_exported_key = None
    if "pre_exported_files" not in st.session_state:
        st.session_state.pre_exported_files = {}
    if "charging_job_id" not in st.session_state:
        st.session_state.charging_job_id = None
    if "charging_job_error" not in st.session_state:
        st.session_state.charging_job_error = None
    if "latest_charging_result" not in st.session_state:
        st.session_state.latest_charging_result = None
    if "latest_charging_video_path" not in st.session_state:
        st.session_state.latest_charging_video_path = None
    if "charging_exported_key" not in st.session_state:
        st.session_state.charging_exported_key = None
    if "charging_exported_files" not in st.session_state:
        st.session_state.charging_exported_files = {}
    if "cal_dataset" not in st.session_state:
        st.session_state.cal_dataset = []
    if "cal_job_id" not in st.session_state:
        st.session_state.cal_job_id = None
    if "cal_result" not in st.session_state:
        st.session_state.cal_result = None
    if "cal_sensitivity_report" not in st.session_state:
        st.session_state.cal_sensitivity_report = None
    if "cal_error" not in st.session_state:
        st.session_state.cal_error = None
    if "batch_queue" not in st.session_state:
        st.session_state.batch_queue = []
    if "batch_job_id" not in st.session_state:
        st.session_state.batch_job_id = None
    if "batch_report" not in st.session_state:
        st.session_state.batch_report = None
    if "batch_error" not in st.session_state:
        st.session_state.batch_error = None
    if "mp_preview_key" not in st.session_state:
        st.session_state.mp_preview_key = None
    if "mp_preview_files" not in st.session_state:
        st.session_state.mp_preview_files = {}
    if "live_preview_auto_update" not in st.session_state:
        st.session_state.live_preview_auto_update = True
    if "live_preview_session_id" not in st.session_state:
        st.session_state.live_preview_session_id = uuid.uuid4().hex
    if "last_live_preview_nonce" not in st.session_state:
        st.session_state.last_live_preview_nonce = None
    if "live_preview_show_film" not in st.session_state:
        st.session_state.live_preview_show_film = True
    if "live_preview_speed" not in st.session_state:
        st.session_state.live_preview_speed = 1.0
    if "live_preview_radial_current_time" not in st.session_state:
        st.session_state.live_preview_radial_current_time = False
    if "live_preview_cumulative_current_time" not in st.session_state:
        st.session_state.live_preview_cumulative_current_time = False
    if "live_preview_pending_download" not in st.session_state:
        st.session_state.live_preview_pending_download = None
    if "selected_process_idx" not in st.session_state:
        st.session_state.selected_process_idx = 0
    if "last_process_strip_nonce" not in st.session_state:
        st.session_state.last_process_strip_nonce = None
    if "last_sweep_steps_nonce" not in st.session_state:
        st.session_state.last_sweep_steps_nonce = None


def _register_library_result(res: SimulationResult) -> str:
    """Store a SimulationResult in the comparison library, disambiguating duplicate names."""
    library: dict[str, SimulationResult] = st.session_state.simulation_library
    base_name = res.recipe_name or "recipe"
    unique_name = base_name
    suffix = 2
    while unique_name in library:
        unique_name = f"{base_name} ({suffix})"
        suffix += 1
    stored = res if unique_name == res.recipe_name else replace(res, recipe_name=unique_name)
    library[unique_name] = stored
    if st.session_state.por_recipe_name is None:
        st.session_state.por_recipe_name = unique_name
    return unique_name


def _prompt_save_file_path(
    default_name: str,
    *,
    prompt: str,
    default_ext: str,
) -> tuple[Literal["selected", "canceled", "unavailable"], Path | None]:
    """Open an OS-native Save As dialog and return (status, chosen_path)."""
    ext = default_ext if default_ext.startswith(".") else f".{default_ext}"

    def _normalize_path(raw_path: str) -> Path:
        chosen = Path(raw_path.strip())
        if chosen.suffix.lower() != ext.lower():
            chosen = Path(f"{chosen}{ext}")
        return chosen

    if sys.platform == "darwin":
        script = (
            "on run argv\n"
            "    set promptText to item 1 of argv\n"
            "    set defaultName to item 2 of argv\n"
            "    activate\n"
            "    set chosenFile to choose file name with prompt promptText default name defaultName\n"
            "    return POSIX path of chosenFile\n"
            "end run"
        )
        try:
            proc = subprocess.run(
                ["osascript", "-e", script, "--", prompt, default_name],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception:
            return "unavailable", None

        if proc.returncode == 0 and proc.stdout.strip():
            return "selected", _normalize_path(proc.stdout)
        err_lower = (proc.stderr or "").lower()
        if "user canceled" in err_lower or "-128" in err_lower:
            return "canceled", None
        return "unavailable", None

    if is_frozen():
        cmd = [sys.executable, "--_eos-save-dialog", prompt, default_name, ext]
    else:
        tk_code = (
            "import sys, tkinter as tk\n"
            "from tkinter import filedialog\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "root.attributes('-topmost', True)\n"
            "p = filedialog.asksaveasfilename(\n"
            "    title=sys.argv[1],\n"
            "    initialfile=sys.argv[2],\n"
            "    defaultextension=sys.argv[3],\n"
            ")\n"
            "root.destroy()\n"
            "print(p or '')\n"
        )
        cmd = [sys.executable, "-c", tk_code, prompt, default_name, ext]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return "unavailable", None

    if proc.returncode != 0:
        return "unavailable", None
    if proc.stdout.strip():
        return "selected", _normalize_path(proc.stdout)
    return "canceled", None


def _render_live_preview_section(
    recipe: Recipe,
    machine: MachineConfig,
    cfg: SimConfig,
    environment: EnvironmentProperties | None = None,
) -> None:
    """Render 60 FPS HTML5 live recipe simulation, Moving Pattern, and Water Film Analysis."""
    st.markdown(
        """
        <style>
        .st-key-btn_refresh_live_preview button {
            background-color: #175d73 !important;
            border-color: #4ce8ff !important;
            color: #ffffff !important;
            white-space: nowrap !important;
        }
        .st-key-btn_refresh_live_preview button:hover {
            background-color: #1e7894 !important;
            border-color: #4ce8ff !important;
            color: #ffffff !important;
        }
        .st-key-btn_run_film_simulation button {
            background-color: #1e3a5f !important;
            border-color: #60a5fa !important;
            color: #ffffff !important;
            white-space: nowrap !important;
        }
        .st-key-btn_run_film_simulation button:hover {
            background-color: #274c7d !important;
            border-color: #93c5fd !important;
            color: #ffffff !important;
        }
        .st-key-sim_header_row h3 {
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.2 !important;
        }
        .st-key-sim_header_row [data-testid="stCaptionContainer"],
        .st-key-sim_header_row [data-testid="stCaptionContainer"] p {
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1.2 !important;
        }
        .st-key-sim_header_row [data-testid="stElementContainer"] {
            margin-bottom: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    _, eff_env = resolve_physics_context(machine, environment=environment)
    base_key = json.dumps(
        {
            "recipe": recipe.to_dict(),
            "machine": machine.to_dict(),
            "environment": eff_env.to_dict(),
            "cfg": cfg.to_dict(),
        },
        sort_keys=True,
    )
    fast_res = min(64, cfg.grid_resolution)
    sim_res = cfg.grid_resolution
    fast_key = f"{base_key}|res={fast_res}"
    sim_key = f"{base_key}|res={sim_res}"

    incompatible_arms = find_incompatible_process_arms(recipe, machine)
    has_incompatible_arms = bool(incompatible_arms)

    with st.container(key="sim_header_row"):
        h_title, h_btn, h_run, h_status = st.columns(
            [0.9, 1.05, 1.35, 2.7], vertical_alignment="center"
        )
        with h_title:
            st.subheader("Simulator")
        with h_btn:
            refresh_clicked = st.button(
                "Refresh Preview",
                key="btn_refresh_live_preview",
                type="primary",
                disabled=has_incompatible_arms,
            )
        with h_run:
            run_sim_clicked = st.button(
                "Run Liquid Simulation",
                key="btn_run_film_simulation",
                help=f"Run high-resolution {sim_res}×{sim_res} continuum film simulation using Rendor Settings.",
                disabled=has_incompatible_arms,
            )

    if has_incompatible_arms:
        details = _format_incompatible_arms(incompatible_arms)
        st.error(
            f"Simulation blocked: active Tool '{machine.name}' is missing {details}. "
            "Switch Tools or update the affected Dispense Arm(s)."
        )
        return

    auto_update = bool(st.session_state.live_preview_auto_update)

    mgr = get_live_preview_manager()
    session_id = str(st.session_state.live_preview_session_id)
    if run_sim_clicked:
        mgr.submit(
            sim_key,
            recipe,
            machine,
            cfg,
            session_id=session_id,
            force=True,
            preview_grid_resolution=sim_res,
            environment=eff_env,
        )
    elif refresh_clicked:
        mgr.submit(
            fast_key,
            recipe,
            machine,
            cfg,
            session_id=session_id,
            force=True,
            preview_grid_resolution=fast_res,
            environment=eff_env,
        )
    elif auto_update and mgr.get_cached(sim_key) is None and mgr.get_cached(fast_key) is None:
        mgr.submit(
            fast_key,
            recipe,
            machine,
            cfg,
            session_id=session_id,
            force=False,
            preview_grid_resolution=fast_res,
            environment=eff_env,
        )

    cached_sim = mgr.get_cached_data(sim_key)
    cached_fast = mgr.get_cached_data(fast_key)
    cached_film = cached_sim if cached_sim is not None else cached_fast

    @st.fragment(run_every="0.25s")
    def _poll_live_preview_film() -> None:
        sim_st = mgr.status(sim_key, session_id=session_id)
        fast_st = mgr.status(fast_key, session_id=session_id)
        if sim_st.state == PreviewJobState.RUNNING:
            st.progress(
                max(0.0, min(1.0, sim_st.progress)),
                text=f"Simulating {sim_res}×{sim_res} ({int(sim_st.progress * 100)}%)...",
            )
        elif sim_st.state == PreviewJobState.READY and sim_st.data is not None and cached_sim is None:
            st.rerun(scope="app")
        elif fast_st.state == PreviewJobState.RUNNING:
            st.progress(
                max(0.0, min(1.0, fast_st.progress)),
                text=f"Preview {fast_res}×{fast_res} ({int(fast_st.progress * 100)}%)...",
            )
        elif fast_st.state == PreviewJobState.READY and fast_st.data is not None and cached_film is None:
            st.rerun(scope="app")
        elif sim_st.state == PreviewJobState.ERROR:
            st.warning(f"Simulation error: {sim_st.error}")
        elif fast_st.state == PreviewJobState.ERROR:
            st.warning(f"Film preview error: {fast_st.error}")
        else:
            st.caption('Click "Refresh Preview" or "Run Liquid Simulation" to compute liquid film')

    with h_status:
        sim_st_now = mgr.status(sim_key, session_id=session_id)
        fast_st_now = mgr.status(fast_key, session_id=session_id)
        if sim_st_now.state == PreviewJobState.RUNNING:
            _poll_live_preview_film()
        elif cached_film is not None and fast_st_now.state != PreviewJobState.RUNNING:
            mode_lbl = "Simulation" if cached_sim is not None else "Preview"
            st.caption(f"{mode_lbl}({cached_film.gn}x{cached_film.gn})")
        elif auto_update or refresh_clicked or run_sim_clicked:
            _poll_live_preview_film()
        else:
            if sim_st_now.state == PreviewJobState.ERROR:
                st.warning(f"Simulation error: {sim_st_now.error}")
            elif fast_st_now.state == PreviewJobState.ERROR:
                st.warning(f"Film preview error: {fast_st_now.error}")
            else:
                st.caption('Click "Refresh Preview" or "Run Liquid Simulation" to compute liquid film')

    try:
        bundle = build_live_preview_bundle(
            recipe,
            machine,
            cfg,
            include_film=False,
            film_data=cached_film,
            environment=eff_env,
        )
    except Exception as exc:
        st.warning(f"Unable to build live preview: {exc}")
        return

    pending_dl = st.session_state.live_preview_pending_download
    if pending_dl is not None:
        st.session_state.live_preview_pending_download = None

    preview_action = render_live_preview_component(
        bundle,
        initial_show_film=bool(st.session_state.live_preview_show_film),
        initial_speed=float(st.session_state.live_preview_speed),
        initial_radial_current_time=bool(st.session_state.live_preview_radial_current_time),
        initial_cumulative_current_time=bool(st.session_state.live_preview_cumulative_current_time),
        pending_download=pending_dl,
        key="live_preview_widget",
    )

    if isinstance(preview_action, dict) and _consume_component_nonce(
        "last_live_preview_nonce", preview_action
    ):
        show_film = bool(preview_action.get("show_film", True))
        speed = float(preview_action.get("speed", 1.0))
        st.session_state.live_preview_show_film = show_film
        st.session_state.live_preview_speed = speed
        if "radial_current_time" in preview_action:
            st.session_state.live_preview_radial_current_time = bool(
                preview_action["radial_current_time"]
            )
        if "cumulative_current_time" in preview_action:
            st.session_state.live_preview_cumulative_current_time = bool(
                preview_action["cumulative_current_time"]
            )
        out_dir: Path = st.session_state.export_dir
        safe_name = sanitize_output_name(recipe.name)
        act_type = preview_action.get("type")

        def _ensure_preview_film(spinner_text: str) -> Any:
            if bundle.film is not None:
                return bundle
            with st.spinner(spinner_text):
                film_data = compute_live_preview_film_data(
                    recipe,
                    machine,
                    cfg,
                    preview_grid_resolution=fast_res,
                    trajectory_cache=get_unified_sim_manager().trajectory_cache,
                    environment=eff_env,
                )
            return bundle.with_film(film_data)

        export_spec: tuple[str, str, str, str, Callable[[Path], None]] | None = None
        speed_tag = f"{speed:g}".replace(".", "p")

        if act_type == "export_radial_csv":
            if cached_film is None or not cached_film.radial_r_mm:
                st.warning("No computed film data available to export Radial CSV.")
                return
            radial_mode: Literal["process_avg", "current"] = (
                "current"
                if preview_action.get("radial_mode") == "current"
                else "process_avg"
            )
            st.session_state.live_preview_radial_current_time = radial_mode == "current"
            if radial_mode == "process_avg":
                default_name = f"{safe_name}_radial_process_avg.csv"
                dialog_prompt = "Save Process-Average Radial Profile CSV (.csv)"

                def _export_csv(target: Path) -> None:
                    assert cached_film is not None
                    rf = cached_film.radial_time_average()
                    t_start = float(cached_film.times[0]) if cached_film.times else 0.0
                    export_preview_radial_csv(
                        target,
                        r_centers_mm=list(rf.r_centers_mm),
                        mean_um=list(rf.mean_um),
                        std_um=list(rf.std_um),
                        time_label=f"avg({t_start:.2f}-{rf.time_s:.2f}s)",
                    )
            else:
                n_film = max(1, len(cached_film.times))
                f_idx = max(0, min(n_film - 1, int(preview_action.get("film_frame_idx", 0))))
                t_val = float(cached_film.times[f_idx]) if cached_film.times else 0.0
                t_tag = f"{t_val:.2f}s".replace(".", "p")
                default_name = f"{safe_name}_radial_t{t_tag}.csv"
                dialog_prompt = "Save Radial Profile CSV (.csv)"

                def _export_csv(target: Path) -> None:
                    assert cached_film is not None
                    rf = cached_film.radial_frame(f_idx)
                    export_preview_radial_csv(
                        target,
                        r_centers_mm=list(rf.r_centers_mm),
                        mean_um=list(rf.mean_um),
                        std_um=list(rf.std_um),
                        time_s=rf.time_s,
                    )

            export_spec = (default_name, dialog_prompt, ".csv", "text/csv", _export_csv)
        elif act_type == "export_cumulative_csv":
            if cached_film is None or not cached_film.times:
                st.warning("No computed film data available to export Cumulative CSV.")
                return
            cum_cur = bool(preview_action.get("cumulative_current_time", False))
            t_cur = float(preview_action.get("time_s", cached_film.times[-1]))
            if cum_cur:
                t_tag = f"{t_cur:.2f}s".replace(".", "p")
                default_name = f"{safe_name}_liquid_cumulative_to_{t_tag}.csv"
            else:
                default_name = f"{safe_name}_liquid_cumulative_full.csv"

            def _export_cum_csv(target: Path) -> None:
                assert cached_film is not None
                extra_cols = (
                    [("std_film_thickness_um", cached_film.std_thickness_um)]
                    if len(cached_film.std_thickness_um) > 0
                    else None
                )
                export_explorer_cumulative_csv(
                    target,
                    times_s=cached_film.times,
                    primary_vals=cached_film.mean_thickness_um,
                    primary_col="mean_film_thickness_um",
                    secondary_vals=cached_film.wet_coverage_pct,
                    secondary_col="wet_coverage_pct",
                    extra_columns=extra_cols,
                    max_time_s=t_cur if cum_cur else None,
                )

            export_spec = (
                default_name,
                "Save Liquid Cumulative Evolution CSV (.csv)",
                ".csv",
                "text/csv",
                _export_cum_csv,
            )
        elif act_type == "generate_video":
            film_tag = "film" if show_film else "nofilm"
            default_name = f"{safe_name}_process_video_{film_tag}_{speed_tag}x.mp4"

            def _export_process_video(target: Path) -> None:
                export_bundle = (
                    _ensure_preview_film("Computing liquid film & rendering process video (.mp4)...")
                    if show_film
                    else bundle
                )
                with st.spinner("Generating process video (.mp4)..."):
                    render_live_preview_video_mp4(
                        target,
                        export_bundle,
                        show_film=show_film,
                        playback_speed=speed,
                    )

            export_spec = (
                default_name,
                "Save Process Video (.mp4)",
                ".mp4",
                "video/mp4",
                _export_process_video,
            )
        elif act_type == "generate_liquid_video":
            default_name = f"{safe_name}_liquid_video_{speed_tag}x.mp4"

            def _export_liquid_video(target: Path) -> None:
                export_bundle = _ensure_preview_film(
                    "Computing liquid film & rendering liquid video (.mp4)..."
                )
                with st.spinner("Generating liquid film video (.mp4)..."):
                    render_live_liquid_film_video_mp4(
                        target,
                        export_bundle,
                        playback_speed=speed,
                    )

            export_spec = (
                default_name,
                "Save Liquid Film Video (.mp4)",
                ".mp4",
                "video/mp4",
                _export_liquid_video,
            )
        elif act_type == "generate_pattern_png":
            default_name = f"{safe_name}_moving_pattern.png"

            def _export_pattern_png(target: Path) -> None:
                with st.spinner("Generating moving pattern (.png)..."):
                    render_live_moving_pattern_png(target, bundle)

            export_spec = (
                default_name,
                "Save Moving Pattern (.png)",
                ".png",
                "image/png",
                _export_pattern_png,
            )

        if export_spec is not None:
            default_name, dialog_prompt, default_ext, mime, render_fn = export_spec
            save_status, target_path = _prompt_save_file_path(
                default_name,
                prompt=dialog_prompt,
                default_ext=default_ext,
            )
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
                    st.session_state.live_preview_pending_download = {
                        "filename": default_name,
                        "mime": mime,
                        "data_b64": base64.b64encode(render_target.read_bytes()).decode("ascii"),
                        "nonce": uuid.uuid4().hex,
                    }
                st.rerun()


def _format_fluid_option(
    fluid_name: str, library: PresetLibrary, fallback: FluidProperties
) -> str:
    """Format a Fluid dropdown label with temperature and etch status."""
    raw_item = (
        library.get_preset("fluid", fluid_name)
        if fluid_name in library.list_preset_names("fluid")
        else fallback
    )
    assert isinstance(raw_item, FluidProperties)
    etch_tag = f"Etch {raw_item.etch_activity:g}" if raw_item.etch_activity > 0.0 else "Non-etch"
    return f"{raw_item.name} ({raw_item.temperature_c:g}°C, {etch_tag})"


DEFAULT_DUAL_MAIN_FLOW_ML_MIN: float = 1000.0
DEFAULT_DUAL_SIDE_FLOW_ML_MIN: float = 500.0


def _format_incompatible_arms(incompatible_arms: list[tuple[int, int]]) -> str:
    return ", ".join(f"Process {i + 1} (Arm {a})" for i, a in incompatible_arms)


def apply_arm_change(
    proc: Process,
    prev_arm_id: int,
    new_arm_id: int,
    machine: MachineConfig,
) -> bool:
    """Apply an arm selection change to ``proc``.

    Initializes a default static step when transitioning from Dry Spin (0) to a
    wet arm, and applies default Main/Side flows when switching onto a
    dual-nozzle arm. Returns True when default flows were applied.
    """
    proc.arm_id = int(new_arm_id)
    if proc.arm_id == prev_arm_id:
        return False
    if prev_arm_id == 0 and proc.arm_id != 0 and not proc.steps:
        proc.steps = [Step(pos=0.0, speed=0.0)]
    chosen_arm = machine.arms.get(proc.arm_id)
    if chosen_arm is not None and chosen_arm.has_side_nozzle:
        proc.flow_rate_ml_min = DEFAULT_DUAL_MAIN_FLOW_ML_MIN
        proc.side_flow_rate_ml_min = DEFAULT_DUAL_SIDE_FLOW_ML_MIN
        return True
    return False


def _render_process_controls(
    idx: int,
    proc: Process,
    *,
    rev: int,
    library: PresetLibrary | None = None,
    machine: MachineConfig | None = None,
) -> None:
    """Render process kinematics, fluid preset, and spin controls in a 4-row aligned layout."""
    lib = library or st.session_state.get("preset_library") or PresetLibrary()
    tool = machine or st.session_state.get("active_tool") or MachineConfig.eos()

    arm_options = [0, *sorted(tool.arms.keys())]
    if proc.arm_id not in arm_options:
        arm_options.append(proc.arm_id)
    prev_arm_id = proc.arm_id

    if proc.arm_id != 0 and proc.arm_id not in tool.arms:
        st.warning(
            f"Arm {proc.arm_id} is not available on active Tool '{tool.name}'. "
            "Simulation is blocked until you switch Tools or choose an available Dispense Arm."
        )

    # Row 1: Dispense Arm | Fluid
    r1_c1, r1_c2 = st.columns([1.0, 1.0], gap="small")
    with r1_c1:
        def _fmt_arm(a: int) -> str:
            if a == 0:
                return "None (Dry Spin)"
            if a not in tool.arms:
                return f"Arm {a} (missing)"
            return f"Arm {a}"

        selected_arm_id = int(
            st.selectbox(
                "Dispense Arm",
                options=arm_options,
                index=arm_options.index(proc.arm_id),
                format_func=_fmt_arm,
                key=f"arm_{rev}_{idx}",
            )
        )
        if apply_arm_change(proc, prev_arm_id, selected_arm_id, tool):
            st.session_state[f"flow_{rev}_{idx}"] = DEFAULT_DUAL_MAIN_FLOW_ML_MIN
            st.session_state[f"side_flow_{rev}_{idx}"] = DEFAULT_DUAL_SIDE_FLOW_ML_MIN
            st.rerun()
    with r1_c2:
        fluid_names = lib.list_preset_names("fluid")
        fluid_options = (
            fluid_names if proc.fluid.name in fluid_names else [proc.fluid.name, *fluid_names]
        )
        selected_fluid = st.selectbox(
            "Fluid",
            options=fluid_options,
            index=fluid_options.index(proc.fluid.name),
            format_func=lambda n: _format_fluid_option(n, lib, proc.fluid),
            key=f"fpreset_{rev}_{idx}",
        )
        if selected_fluid in fluid_names and selected_fluid != proc.fluid.name:
            chosen_fluid = lib.get_preset("fluid", selected_fluid)
            assert isinstance(chosen_fluid, FluidProperties)
            proc.fluid = chosen_fluid

    # Row 2: Flow Rate (single/Dry Spin) or Main | Side Flow Rate (dual-nozzle arm)
    active_arm = tool.arms.get(proc.arm_id) if proc.arm_id != 0 else None
    is_dual = active_arm is not None and active_arm.has_side_nozzle
    r2_c1, r2_c2 = st.columns([1.0, 1.0], gap="small")
    if is_dual:
        with r2_c1:
            proc.flow_rate_ml_min = float(
                st.number_input(
                    "Main Flow Rate (mL/min)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(proc.flow_rate_ml_min),
                    key=f"flow_{rev}_{idx}",
                )
            )
        with r2_c2:
            proc.side_flow_rate_ml_min = float(
                st.number_input(
                    "Side Flow Rate (mL/min)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(proc.side_flow_rate_ml_min),
                    key=f"side_flow_{rev}_{idx}",
                )
            )
    else:
        with r2_c1:
            proc.flow_rate_ml_min = float(
                st.number_input(
                    "Flow Rate (mL/min)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=float(proc.flow_rate_ml_min if proc.arm_id != 0 else 0.0),
                    disabled=(proc.arm_id == 0),
                    key=f"flow_{rev}_{idx}",
                )
            )

    # Row 3: Spin Mode | RPM (or Start RPM | End RPM in Speed Ramp mode)
    if proc.spin_params.mode == "Simple":
        r3_c1, r3_c2 = st.columns([1.0, 1.0], gap="small")
        r3_c3 = None
    else:
        r3_c1, r3_c2, r3_c3 = st.columns([1.0, 0.5, 0.5], gap="small")
    with r3_c1:
        spin_mode = st.selectbox(
            "Spin Mode",
            options=["Simple", "Speed Ramp"],
            index=0 if proc.spin_params.mode == "Simple" else 1,
            key=f"spin_mode_{rev}_{idx}",
        )
    if spin_mode == "Simple":
        with r3_c2:
            rpm_val = float(
                st.number_input(
                    "RPM",
                    min_value=0.0,
                    max_value=4000.0,
                    value=float(proc.spin_params.rpm),
                    key=f"rpm_{rev}_{idx}",
                )
            )
        proc.spin_params = SpinParams(mode="Simple", rpm=rpm_val)
    else:
        with r3_c2:
            sr_val = float(
                st.number_input(
                    "Start RPM",
                    min_value=0.0,
                    max_value=4000.0,
                    value=float(proc.spin_params.start_rpm),
                    key=f"srpm_{rev}_{idx}",
                )
            )
        end_col = r3_c3 if r3_c3 is not None else r3_c2
        with end_col:
            er_val = float(
                st.number_input(
                    "End RPM",
                    min_value=0.0,
                    max_value=4000.0,
                    value=float(proc.spin_params.end_rpm),
                    key=f"erpm_{rev}_{idx}",
                )
            )
        proc.spin_params = SpinParams(mode="Speed Ramp", start_rpm=sr_val, end_rpm=er_val)

    # Row 4: Process Time (s)
    r4_c1, _ = st.columns([1.0, 1.0], gap="small")
    with r4_c1:
        proc.total_duration_s = float(
            st.number_input(
                "Process Time (s)",
                min_value=0.1,
                max_value=300.0,
                value=float(proc.total_duration_s),
                key=f"dur_{rev}_{idx}",
            )
        )


def _render_preset_selector(
    label: str,
    category: PresetCategory,
    library: PresetLibrary,
    widget_key: str,
    sync_key: str,
) -> None:
    """Render a preset selectbox synchronized bidirectionally with active session state."""
    active_key = f"active_{category}"
    names = library.list_preset_names(category)
    active_item = st.session_state.get(active_key)
    cur_name = getattr(active_item, "name", names[0])
    options = names if cur_name in names else [cur_name, *names]
    if st.session_state.get(sync_key) != cur_name:
        st.session_state[widget_key] = cur_name
        st.session_state[sync_key] = cur_name
    elif st.session_state.get(widget_key) not in options:
        st.session_state[widget_key] = cur_name
    selected = st.selectbox(label, options=options, key=widget_key)
    if selected in names and selected != cur_name:
        apply_active_selection(
            cast(MutableMapping[str, Any], st.session_state),
            category,
            library.get_preset(category, selected),
        )
        st.session_state[sync_key] = selected


def _render_active_setup_bar(recipe: Recipe, library: PresetLibrary, rev: int) -> None:
    """Render the single-row Active Setup bar (Tool, Wafer, Environment, Spin Direction)."""
    with st.container(key="active_setup_bar"):
        c_tool, c_wafer, c_env, c_spin = st.columns([1.0, 1.4, 1.2, 0.8], gap="small")
        with c_tool:
            _render_preset_selector("Tool", "tool", library, "active_bar_tool", "_synced_active_tool")
        with c_wafer:
            _render_preset_selector("Wafer", "wafer", library, "active_bar_wafer", "_synced_active_wafer")
        with c_env:
            _render_preset_selector(
                "Environment", "environment", library, "active_bar_env", "_synced_active_env"
            )
        with c_spin:
            spin_dir_choice = st.selectbox(
                "Spin Direction",
                options=["ccw", "cw"],
                index=0 if recipe.spin_dir != "cw" else 1,
                key=f"spin_dir_{rev}",
            )
            recipe.spin_dir = "cw" if spin_dir_choice == "cw" else "ccw"


def _render_recipe_editor_page() -> None:
    st.header("Recipe Editor")

    recipe: Recipe = st.session_state.recipe
    cfg: SimConfig = st.session_state.sim_config
    library: PresetLibrary = st.session_state.preset_library
    rev = int(st.session_state.get("recipe_editor_rev", 0))
    # Temporarily force dry wafer start (0.0 um) for all simulations.
    st.session_state.initial_film_um = 0.0

    st.markdown(
        """
        <style>
        .st-key-settings_row [data-testid="stExpander"] summary {
            padding-top: 0.35rem !important;
            padding-bottom: 0.35rem !important;
        }
        .st-key-settings_row details[open] {
            min-height: 165px;
        }
        .st-key-active_setup_bar [data-testid="stElementContainer"] {
            margin-bottom: 0.25rem !important;
        }
        .st-key-recipe_file_uploader [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        .st-key-recipe_file_uploader [data-testid="stFileUploaderDropzone"] {
            padding: 0.25rem 0.5rem !important;
            min-height: 2.5rem !important;
        }
        .st-key-recipe_file_uploader [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p {
            font-size: 0 !important;
            line-height: 0 !important;
        }
        .st-key-recipe_file_uploader [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p::after {
            content: "Import";
            font-size: 0.875rem;
            line-height: 1.4;
        }
        .st-key-arm_profile_header {
            margin-bottom: -0.75rem !important;
        }
        .st-key-arm_profile_header [data-testid="stElementContainer"] {
            margin-bottom: 0 !important;
        }
        .st-key-arm_profile_header .arm-profile-label {
            font-size: 0.875rem;
            font-weight: 400;
            line-height: 1.6;
            min-height: 1.5rem;
            display: flex;
            align-items: center;
            white-space: nowrap;
            margin: 0;
        }
        .st-key-arm_profile_header [data-testid="stCheckbox"] {
            min-height: 1.5rem !important;
            height: 1.5rem !important;
            margin: 0 !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
            transform: translateY(-2px);
        }
        .st-key-arm_profile_header [data-testid="stCheckbox"] label {
            min-height: 1.5rem !important;
            margin: 0 !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
        }
        .st-key-arm_profile_header [data-testid="stCheckbox"] p {
            margin: 0 !important;
            line-height: 1.6 !important;
            font-size: 0.875rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="settings_row"):
        col_ie, col_render = st.columns(2, gap="small")
        with col_ie:
            with st.expander("Import / Export Recipe", expanded=False):
                col_up, col_apply = st.columns(
                    [2.2, 1.0], gap="small", vertical_alignment="bottom"
                )
                with col_up:
                    uploaded = st.file_uploader(
                        "Import Recipe",
                        type=["txt", "csv", "json"],
                        key="recipe_file_uploader",
                    )
                with col_apply:
                    if uploaded is not None and st.button(
                        "Apply", key="btn_apply_uploaded_recipe", use_container_width=True
                    ):
                        bundle = parse_recipe_bytes(uploaded.name, uploaded.getvalue())
                        _set_active_bundle(
                            bundle.recipe, bundle.machine_config, bundle.sim_config
                        )
                        st.success(f"Imported {uploaded.name}")
                        st.rerun()

                col_exp_name, col_exp_btn = st.columns(
                    [2.2, 1.0], gap="small", vertical_alignment="bottom"
                )
                with col_exp_name:
                    export_name_input = st.text_input(
                        "Export Recipe",
                        value="",
                        placeholder="Enter recipe name...",
                        key=f"export_recipe_name_{rev}",
                    )
                    if export_name_input.strip():
                        recipe.name = export_name_input.strip()
                with col_exp_btn:
                    export_slot = st.container()

        with col_render:
            with st.expander("Render Settings", expanded=False):
                r_c1, r_c2, r_c3 = st.columns(3, gap="small")
                with r_c1:
                    cfg.grid_resolution = st.number_input(
                        "Grid Resolution (N x N)",
                        min_value=30,
                        max_value=600,
                        value=cfg.grid_resolution,
                        step=10,
                        key=f"grid_res_{rev}",
                    )
                with r_c2:
                    cfg.output_fps = float(
                        st.number_input(
                            "Output FPS",
                            min_value=1.0,
                            max_value=240.0,
                            value=float(cfg.output_fps),
                            step=5.0,
                            key=f"output_fps_{rev}",
                        )
                    )
                with r_c3:
                    cfg.keyframe_fps = float(
                        st.number_input(
                            "Keyframe FPS",
                            min_value=1.0,
                            max_value=60.0,
                            value=float(cfg.keyframe_fps),
                            step=1.0,
                            key=f"keyframe_fps_{rev}",
                        )
                    )
                st.session_state.sim_config = cfg

    _render_active_setup_bar(recipe, library, rev)
    machine, env = _resolve_active_context()

    st.subheader(f"Process Flow ({len(recipe.processes)})")
    process_strip_slot = st.container()

    selected_idx = (
        0
        if not recipe.processes
        else max(0, min(int(st.session_state.get("selected_process_idx", 0)), len(recipe.processes) - 1))
    )
    st.session_state.selected_process_idx = selected_idx

    if recipe.processes:
        proc = recipe.processes[selected_idx]
        arm_txt = "Dry Spin" if proc.arm_id == 0 else f"Arm {proc.arm_id}"
        with st.expander(
            f"Process {selected_idx + 1} Details — {arm_txt} · {proc.fluid.name} · {proc.total_duration_s:.1f}s",
            expanded=True,
        ):
            prev_arm_id = proc.arm_id
            if proc.arm_id != 0:
                left_col, right_col = st.columns([1.0, 1.55], gap="medium")
                with left_col:
                    _render_process_controls(
                        selected_idx, proc, rev=rev, library=library, machine=machine
                    )
                if proc.arm_id == 0:
                    st.rerun()
                with right_col:
                    with st.container(key="arm_profile_header"):
                        ap_c1, ap_c2 = st.columns([0.24, 1.0], gap="small", vertical_alignment="top")
                        with ap_c1:
                            st.markdown(
                                '<div class="arm-profile-label">Arm Profile</div>',
                                unsafe_allow_html=True,
                            )
                        with ap_c2:
                            proc.start_from_center = st.checkbox(
                                "Start from Center",
                                value=proc.start_from_center,
                                key=f"sfc_{rev}_{selected_idx}",
                            )
                    sweep_update = render_sweep_steps_editor(
                        proc.steps,
                        selected_idx,
                        key=f"sweep_ed_{rev}_{selected_idx}",
                    )
                    if isinstance(sweep_update, dict) and _consume_component_nonce(
                        "last_sweep_steps_nonce", sweep_update
                    ):
                        if apply_sweep_steps_update(proc, sweep_update):
                            st.rerun()
            else:
                _render_process_controls(
                    selected_idx, proc, rev=rev, library=library, machine=machine
                )
                if prev_arm_id == 0 and proc.arm_id != 0:
                    if not proc.steps:
                        proc.steps = [Step(pos=0.0, speed=0.0)]
                    st.rerun()

    with process_strip_slot:
        strip_action = render_process_strip(
            recipe.processes,
            selected_idx,
            available_arm_ids=machine.arms.keys(),
        )
        if isinstance(strip_action, dict) and _consume_component_nonce(
            "last_process_strip_nonce", strip_action
        ):
            new_sel, mutated = apply_process_strip_action(
                recipe.processes, selected_idx, strip_action
            )
            st.session_state.selected_process_idx = new_sel
            if mutated:
                st.session_state.recipe_editor_rev = (
                    int(st.session_state.get("recipe_editor_rev", 0)) + 1
                )
            st.rerun()

    with export_slot:
        safe_recipe_name = sanitize_output_name(recipe.name)
        st.download_button(
            "Export",
            data=serialize_recipe_json(recipe, machine_config=machine, sim_config=cfg).encode("utf-8"),
            file_name=f"{safe_recipe_name}.json",
            mime="application/json",
            key="btn_export_recipe_json",
            width="stretch",
        )

    _render_live_preview_section(recipe, machine, cfg, env)


def _render_etching_explorer_page() -> None:
    render_physics_explorer(
        EXPLORER_SPECS["etching"],
        unified_mgr=get_unified_sim_manager(),
        register_library_result=_register_library_result,
        prompt_save_fn=_prompt_save_file_path,
    )


def _render_pre_explorer_page() -> None:
    render_physics_explorer(
        EXPLORER_SPECS["pre"],
        unified_mgr=get_unified_sim_manager(),
        register_library_result=_register_library_result,
        prompt_save_fn=_prompt_save_file_path,
    )


def _render_charging_explorer_page() -> None:
    render_physics_explorer(
        EXPLORER_SPECS["charging"],
        unified_mgr=get_unified_sim_manager(),
        register_library_result=_register_library_result,
        prompt_save_fn=_prompt_save_file_path,
    )


def _format_pct_delta(val: float) -> str:
    if np.isnan(val):
        return "N/A"
    return f"{val:+.2f}%"


def _render_por_comparison_page() -> None:
    st.header("POR Relative Comparison & 2D Diff Dashboard :gray[（待完成）]")
    mgr = get_job_manager()
    recipe: Recipe = st.session_state.recipe
    machine, env = _resolve_active_context()
    cfg: SimConfig = st.session_state.sim_config

    with st.expander("Run or Load Recipes into Comparison Library", expanded=True):
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            include_etching = st.checkbox(
                "Include Coupled Etching Module for runs",
                value=True,
                key="cmp_include_etching",
            )
        with m_col2:
            include_pre = st.checkbox(
                "Include Coupled PRE Module for runs",
                value=False,
                key="cmp_include_pre",
            )
        with m_col3:
            include_charging = st.checkbox(
                "Include Coupled Charging (KPFM) Module",
                value=False,
                key="cmp_include_charging",
            )
        c_cur, c_up = st.columns([1.2, 2.0])
        cur_incompat = find_incompatible_process_arms(recipe, machine)
        with c_cur:
            if cur_incompat:
                details = _format_incompatible_arms(cur_incompat)
                st.warning(f"Active Tool '{machine.name}' is missing {details}.")
            if st.button(
                "Run Current Editor Recipe & Add",
                type="primary",
                disabled=bool(cur_incompat),
            ):
                st.session_state.comparison_job_errors = []
                jid = mgr.submit_simulation(
                    recipe,
                    machine,
                    cfg,
                    initial_film_thickness_um=float(st.session_state.initial_film_um),
                    record_keyframes=False,
                    enable_etching=include_etching,
                    enable_pre=include_pre,
                    enable_charging=include_charging,
                    environment=env,
                )
                st.session_state.comparison_pending_jobs[jid] = recipe.name
                st.rerun()
        with c_up:
            uploaded_list = st.file_uploader(
                "Upload Candidate Recipes (.txt / .csv / .json) — uses active Tool & Grid",
                type=["txt", "csv", "json"],
                accept_multiple_files=True,
                key="cmp_multi_uploader",
            )
            if uploaded_list and st.button("Run Uploaded Recipes (Background)"):
                st.session_state.comparison_job_errors = []
                for uf in uploaded_list:
                    try:
                        bundle = parse_recipe_bytes(uf.name, uf.getvalue())
                        up_incompat = find_incompatible_process_arms(bundle.recipe, machine)
                        if up_incompat:
                            details = _format_incompatible_arms(up_incompat)
                            st.session_state.comparison_job_errors.append(
                                f"Cannot run {uf.name}: active Tool '{machine.name}' is missing {details}."
                            )
                            continue
                        jid = mgr.submit_simulation(
                            bundle.recipe,
                            machine,
                            cfg,
                            initial_film_thickness_um=float(st.session_state.initial_film_um),
                            record_keyframes=False,
                            enable_etching=include_etching,
                            enable_pre=include_pre,
                            enable_charging=include_charging,
                            environment=env,
                        )
                        st.session_state.comparison_pending_jobs[jid] = bundle.recipe.name
                    except Exception as exc:  # noqa: BLE001
                        st.session_state.comparison_job_errors.append(
                            f"Failed to parse {uf.name}: {exc}"
                        )
                st.rerun()

    @st.fragment(run_every="1s")
    def _poll_comparison_jobs() -> None:
        pending: dict[str, str] = st.session_state.comparison_pending_jobs
        if not pending:
            return
        changed = False
        for jid, r_name in list(pending.items()):
            snap = mgr.get_status(jid)
            if snap.status in (JobStatus.PENDING, JobStatus.RUNNING):
                st.progress(
                    snap.progress,
                    text=f"Running `{r_name}` ({snap.status.value})",
                )
            elif snap.status == JobStatus.COMPLETED:
                res = mgr.get_result(jid)
                if res is not None:
                    _register_library_result(res)
                pending.pop(jid, None)
                changed = True
            elif snap.status in (JobStatus.FAILED, JobStatus.CANCELLED):
                st.session_state.comparison_job_errors.append(
                    f"Recipe `{r_name}` ({jid}) {snap.status.value}: {snap.error}"
                )
                pending.pop(jid, None)
                changed = True
        if changed:
            st.rerun()

    _poll_comparison_jobs()

    for err_msg in st.session_state.comparison_job_errors:
        st.error(err_msg)

    library: dict[str, SimulationResult] = st.session_state.simulation_library
    if not library:
        st.info(
            "No simulated recipes in library yet. Run the active editor recipe or upload "
            "candidate recipes above."
        )
        return

    lib_names = list(library.keys())
    c_lib1, c_lib2, c_lib3 = st.columns([2.2, 1.0, 0.8])
    with c_lib1:
        st.caption(f"Loaded recipes ({len(lib_names)}): " + ", ".join(lib_names))
    with c_lib2:
        rem_target = st.selectbox(
            "Remove Recipe",
            options=lib_names,
            label_visibility="collapsed",
            key="cmp_remove_select",
        )
    with c_lib3:
        if st.button("Remove", key="cmp_remove_btn"):
            library.pop(rem_target, None)
            if st.session_state.por_recipe_name == rem_target:
                st.session_state.por_recipe_name = next(iter(library), None)
            st.rerun()

    st.divider()
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.4, 0.8, 0.8])
    default_por_idx = (
        lib_names.index(st.session_state.por_recipe_name)
        if st.session_state.por_recipe_name in lib_names
        else 0
    )
    with ctrl1:
        por_name = st.selectbox("POR Baseline Recipe", options=lib_names, index=default_por_idx)
        st.session_state.por_recipe_name = por_name

    por_result = library[por_name]
    aligned_candidates: list[str] = []
    mismatched_names: list[str] = []
    for name, res in library.items():
        if name == por_name:
            continue
        try:
            validate_grid_alignment(por_result.grid, res.grid)
            aligned_candidates.append(name)
        except ValueError:
            mismatched_names.append(name)

    if mismatched_names:
        st.warning(
            "Excluded recipes with mismatched grid resolution or wafer radius relative to "
            f"POR `{por_name}`: {', '.join(mismatched_names)}"
        )

    selected_cands = st.multiselect(
        "Candidate Recipes to Compare",
        options=aligned_candidates,
        default=aligned_candidates,
    )

    results_for_report = [por_result] + [library[name] for name in selected_cands]
    metric_keys = available_metrics_for_results(results_for_report)

    with ctrl2:
        metric_key = st.selectbox(
            "Comparison Metric",
            options=metric_keys,
            format_func=lambda k: f"{SUPPORTED_METRICS[k].label} ({SUPPORTED_METRICS[k].unit})",
        )
    with ctrl3:
        src_ee_mm = float(por_result.edge_exclusion_mm)
        prev_src_ee = st.session_state.get("_cmp_ee_mm_src")
        if prev_src_ee is None or not math.isclose(float(prev_src_ee), src_ee_mm):
            st.session_state["cmp_ee_mm"] = src_ee_mm
            st.session_state["_cmp_ee_mm_src"] = src_ee_mm
        ee_mm = float(
            st.number_input(
                "Edge Exclusion (mm)",
                min_value=0.0,
                max_value=50.0,
                value=src_ee_mm,
                step=0.5,
                key="cmp_ee_mm",
            )
        )
    with ctrl4:
        interval_mm = float(
            st.number_input(
                "Radial Bin (mm)",
                min_value=0.5,
                max_value=25.0,
                value=float(cfg.report_interval_mm),
                step=0.5,
                key="cmp_interval_mm",
            )
        )

    report = compare_simulation_results(
        results_for_report,
        por_name=por_name,
        metric_key=metric_key,
        edge_exclusion_mm=ee_mm,
        interval_mm=interval_mm,
    )

    st.subheader("Uniformity & POR-Normalized Summary")
    summary_df = pd.DataFrame(report.summary_rows())
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if all("pre" in res.module_outputs for res in results_for_report):
        por_pre: PREResult = por_result.module_outputs["pre"]
        pre_rows: list[dict[str, object]] = []
        for res in results_for_report:
            p_out: PREResult = res.module_outputs["pre"]
            pre_rows.append(
                {
                    "recipe_name": res.recipe_name,
                    "is_por": res.recipe_name == por_name,
                    "overall_pre_pct": round(p_out.overall_pre_pct, 2),
                    "pre_delta_vs_por_pp": round(
                        p_out.overall_pre_pct - por_pre.overall_pre_pct, 2
                    ),
                    "remaining_defects": p_out.remaining_defect_count,
                    "removed_defects": p_out.removed_defect_count,
                    "seed": p_out.seed,
                }
            )
        st.subheader("PRE% & Defect Removal vs POR")
        st.dataframe(pd.DataFrame(pre_rows), use_container_width=True, hide_index=True)

    st.subheader("Multi-Recipe 1D Radial Comparison")
    rad_modes: dict[str, Literal["absolute", "normalized_to_por", "delta_pct", "diff"]] = {
        "Absolute Values": "absolute",
        "Normalized to POR (Ratio)": "normalized_to_por",
        "Relative Delta vs POR (%)": "delta_pct",
        "Difference (Candidate − POR)": "diff",
    }
    rad_mode_label = st.radio(
        "1D Curve Mode",
        options=list(rad_modes.keys()),
        horizontal=True,
    )
    rad_fig = build_multi_recipe_radial_figure(
        report,
        mode=rad_modes[rad_mode_label],
        selected_recipes=[por_name] + list(selected_cands),
    )
    st.plotly_chart(rad_fig, use_container_width=True)

    st.subheader("2D Spatial Diff Map (Candidate − POR)")
    diff_options = list(selected_cands) if selected_cands else [por_name]
    diff_target = st.selectbox("Select Recipe for 2D Diff Map", options=diff_options)
    diff_comp = report.get_candidate(diff_target)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Mean Δ vs POR", _format_pct_delta(diff_comp.mean_delta_pct))
    m2.metric("Center Δ%", _format_pct_delta(diff_comp.center_delta_pct))
    m3.metric("Middle Δ%", _format_pct_delta(diff_comp.middle_delta_pct))
    m4.metric("Edge Δ%", _format_pct_delta(diff_comp.edge_delta_pct))
    m5.metric(
        "Δ NU%",
        "N/A" if np.isnan(diff_comp.nu_pct_delta) else f"{diff_comp.nu_pct_delta:+.2f} pp",
    )
    m6.metric(
        "2D Diff RMSE",
        "N/A"
        if np.isnan(diff_comp.diff_rmse)
        else f"{diff_comp.diff_rmse:.3g} {report.metric_unit}",
    )

    st.plotly_chart(
        build_diff_map_2d_figure(report, diff_target),
        use_container_width=True,
    )

    st.divider()
    out_dir: Path = st.session_state.export_dir
    safe_por = sanitize_output_name(por_name)
    sum_csv = export_comparison_summary_csv(out_dir / f"{safe_por}_comparison_summary.csv", report)
    rad_csv = export_comparison_radial_csv(out_dir / f"{safe_por}_comparison_radial.csv", report)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Comparison Summary CSV",
            data=sum_csv.read_bytes(),
            file_name=sum_csv.name,
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            "Download Radial Comparison CSV",
            data=rad_csv.read_bytes(),
            file_name=rad_csv.name,
            mime="text/csv",
        )


def _render_autotuner_page() -> None:
    st.header("AutoTuner v2 — DOE & Normalized Shape Calibration")
    st.caption(
        "Calibrate core physical parameters across multiple Train/Validation recipes using "
        "Global Scale-Invariant (K*) or Normalized Shape Calibration, automatic log-scale search spaces, "
        "hierarchical upstream/downstream tuning, multi-fidelity Top-K verification, and multi-worker Optuna."
    )

    cfg: SimConfig = st.session_state.sim_config
    recipe: Recipe = st.session_state.recipe
    machine, active_env = _resolve_active_context()
    initial_film_um = float(st.session_state.initial_film_um)
    cal_mgr = get_calibration_manager()

    # 1. Calibration Settings Bar
    c1, c2, c3, c4, c5 = st.columns(5)
    target_labels: dict[str, CalibrationTarget] = {
        "Etching Amount": "etching",
        "Particle Removal (PRE%)": "pre",
        "Charging (KPFM Potential)": "charging",
    }
    with c1:
        target_label = st.selectbox("Target Physics Module", options=list(target_labels.keys()), index=0)
        target = target_labels[target_label]
    with c2:
        norm_labels: dict[str, NormalizationMode] = {
            "Global Scale-Invariant (K*)": "global_scale",
            "Normalized Shape (Mean)": "mean",
            "Normalized Shape (Min-Max)": "minmax",
            "Absolute Values (None)": "none",
        }
        norm_label = st.selectbox("Curve Normalization", options=list(norm_labels.keys()), index=0)
        normalization = norm_labels[norm_label]
    with c3:
        sw_labels: dict[str, SpatialWeightingMode] = {
            "Area-Weighted (r dr)": "area",
            "Uniform (Point-by-Point)": "uniform",
        }
        sw_label = st.selectbox("Spatial Weighting", options=list(sw_labels.keys()), index=0)
        spatial_weighting = sw_labels[sw_label]
    with c4:
        edge_excl_mm = float(
            st.number_input(
                "Edge Exclusion (mm)",
                min_value=0.0,
                max_value=50.0,
                value=float(machine.wafer.edge_exclusion_mm),
                step=0.5,
            )
        )
    with c5:
        cal_grid_res = st.number_input(
            "Calibration Grid Resolution",
            min_value=24,
            max_value=300,
            value=min(80, cfg.grid_resolution),
            step=10,
        )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        n_trials = st.number_input("Optuna Trials", min_value=2, max_value=500, value=20, step=5)
    with s2:
        n_workers = st.number_input("Parallel Workers (ProcessPool)", min_value=1, max_value=16, value=2, step=1)
    with s3:
        optuna_seed = st.number_input("Optuna Sampler Seed", min_value=0, max_value=100000, value=42, step=1)
    with s4:
        if target == "pre":
            fixed_pre_seed: int | None = st.number_input(
                "Fixed PRE Seed (Noise-Free)",
                min_value=0,
                max_value=2_000_000_000,
                value=cfg.pre_seed,
                step=1,
            )
        else:
            st.text_input("PRE Seed", value="N/A (Etching/Charging)", disabled=True)
            fixed_pre_seed = None

    mf1, mf2, mf3, mf4, mf5 = st.columns(5)
    with mf1:
        include_upstream = st.checkbox(
            "Include Upstream Thin Film Parameters",
            value=False,
            key=f"cal_include_upstream_{target}",
            help="Expose nozzle/fluid Thin Film parameters for joint or hierarchical calibration.",
        )
    with mf2:
        hierarchical_mode = st.checkbox(
            "Two-Stage Hierarchical Mode",
            value=False,
            disabled=not include_upstream,
            key="cal_hierarchical_mode",
            help="Stage 1 tunes upstream fluid/nozzle params; Stage 2 replays cached liquid trajectories for downstream kinetics.",
        )
    with mf3:
        verify_top_k = st.number_input(
            "Multi-Fidelity Top-K Verification",
            min_value=0,
            max_value=10,
            value=3,
            step=1,
            help="Re-evaluate Top-K coarse candidates at target grid_resolution (0 disables).",
        )
    with mf4:
        drift_threshold_pct = float(
            st.number_input(
                "Mesh Drift Warning Threshold (%)",
                min_value=0.0,
                max_value=200.0,
                value=15.0,
                step=5.0,
                help="Emit a mesh convergence warning when coarse-to-fine NRMSE drift exceeds this percentage.",
            )
        )
    with mf5:
        verify_local_refinement_trials = st.number_input(
            "Local Refinement Trials",
            min_value=0,
            max_value=50,
            value=0,
            step=1,
            help="Optional high-resolution local refinement trials around the best Top-K candidate (0 disables).",
        )

    st.divider()

    # 2. Multi-Recipe DOE Dataset Builder
    st.subheader("1. Multi-Recipe DOE Dataset (Train / Validation)")
    with st.expander("Add Experimental Radial Curve Entry", expanded=True):
        d1, d2, d3 = st.columns([1.4, 1.0, 1.0])
        with d1:
            entry_name = st.text_input(
                "Entry Name",
                value=f"{recipe.name}_{len(st.session_state.cal_dataset) + 1}",
                key="cal_entry_name",
            )
            exp_csv_file = st.file_uploader(
                "Experimental Radial CSV (radius_mm, value)",
                type=["csv", "txt"],
                key="cal_exp_csv",
            )
        with d2:
            split_choice: DatasetSplit = st.selectbox(  # type: ignore[assignment]
                "Split", options=["train", "validation"], index=0, key="cal_split"
            )
            entry_weight = float(
                st.number_input(
                    "Weight", min_value=0.1, max_value=100.0, value=1.0, step=0.5, key="cal_weight"
                )
            )
        with d3:
            rec_file = st.file_uploader(
                "Optional Recipe Override (.json/.txt/.csv)",
                type=["json", "txt", "csv"],
                key="cal_recipe_override",
            )

        b_add, b_demo = st.columns(2)
        with b_add:
            if st.button("Add Dataset Entry", type="primary"):
                if exp_csv_file is None:
                    st.error("Please upload an experimental radial CSV file (radius_mm, value).")
                else:
                    try:
                        r_arr, v_arr = parse_experimental_curve_csv(
                            exp_csv_file.getvalue().decode("utf-8-sig", errors="replace")
                        )
                        entry_recipe = recipe
                        entry_machine = machine
                        if rec_file is not None:
                            bundle = parse_recipe_bytes(rec_file.name, rec_file.getvalue())
                            entry_recipe = bundle.recipe
                            entry_machine = bundle.machine_config
                        st.session_state.cal_dataset.append(
                            CalibrationDatasetEntry(
                                name=entry_name.strip() or f"entry_{len(st.session_state.cal_dataset) + 1}",
                                recipe=entry_recipe,
                                exp_radius_mm=r_arr,
                                exp_values=v_arr,
                                split=split_choice,
                                weight=entry_weight,
                                machine_config=entry_machine,
                                wafer=entry_machine.wafer,
                                environment=active_env,
                            )
                        )
                        st.success(f"Added `{entry_name}` ({len(r_arr)} pts, split={split_choice}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed to parse entry: {exc}")
        with b_demo:
            if st.button("Add Synthetic Demo Entry (Active Recipe)"):
                demo_entry = build_synthetic_dataset_entry(
                    name=f"{recipe.name}_demo_{len(st.session_state.cal_dataset) + 1}",
                    target=target,
                    recipe=recipe,
                    machine_config=machine,
                    sim_config=cfg,
                    split=split_choice,
                    initial_film_thickness_um=initial_film_um,
                    wafer=machine.wafer,
                    environment=active_env,
                )
                st.session_state.cal_dataset.append(demo_entry)
                st.rerun()

    dataset: list[CalibrationDatasetEntry] = st.session_state.cal_dataset
    if dataset:
        ds_rows = [
            {
                "Name": e.name,
                "Recipe": e.recipe.name,
                "Split": e.split,
                "Weight": e.weight,
                "Points": e.exp_radius_mm.size,
                "Radius Range (mm)": f"{float(e.exp_radius_mm.min()):.1f} – {float(e.exp_radius_mm.max()):.1f}",
            }
            for e in dataset
        ]
        st.dataframe(pd.DataFrame(ds_rows), use_container_width=True, hide_index=True)
        rm1, rm2 = st.columns([2, 1])
        with rm1:
            rem_idx = st.selectbox(
                "Select Entry to Remove",
                options=list(range(len(dataset))),
                format_func=lambda i: f"{dataset[i].name} [{dataset[i].split}]",
                key="cal_remove_idx",
            )
        with rm2:
            b_rem, b_clr = st.columns(2)
            with b_rem:
                if st.button("Remove Entry"):
                    dataset.pop(rem_idx)
                    st.rerun()
            with b_clr:
                if st.button("Clear All"):
                    st.session_state.cal_dataset = []
                    st.rerun()
    else:
        st.info("No DOE dataset entries loaded yet. Add an experimental CSV or synthetic demo entry above.")

    st.divider()

    # 3. Core Physics Parameters & Bounds
    st.subheader("2. Core Shape Parameters & Search Space")
    candidate_names = list(CORE_PARAMETERS_BY_TARGET[target])
    if include_upstream:
        for up_name in UPSTREAM_THIN_FILM_PARAMETERS:
            if up_name not in candidate_names:
                candidate_names.append(up_name)
    default_enabled_names = {
        spec.name
        for spec in default_tuning_parameters(
            target, normalization=normalization, include_upstream=include_upstream
        )
    }
    selected_specs: list[TuningParameterSpec] = []
    for pname in candidate_names:
        meta = PARAMETER_REGISTRY[pname]
        default_enabled = pname in default_enabled_names
        p1, p2, p3, p4 = st.columns([1.6, 1.0, 1.0, 0.9])
        with p1:
            enabled = st.checkbox(
                f"{meta.label} ({pname})",
                value=default_enabled,
                key=f"cal_en_{target}_{normalization}_{pname}",
                help=meta.description,
            )
        with p2:
            p_low = float(
                st.number_input(
                    "Low",
                    value=float(meta.bounds[0]),
                    format="%.6g",
                    key=f"cal_lo_{target}_{pname}",
                )
            )
        with p3:
            p_high = float(
                st.number_input(
                    "High",
                    value=float(meta.bounds[1]),
                    format="%.6g",
                    key=f"cal_hi_{target}_{pname}",
                )
            )
        auto_log = should_use_log_scale(p_low, p_high, meta_log_scale=meta.log_scale)
        with p4:
            st.caption(f"Scale: **{'log' if auto_log else 'linear'}** ({meta.unit})")
        if enabled and p_low < p_high:
            selected_specs.append(TuningParameterSpec(name=pname, low=p_low, high=p_high))

    # 4. Run OAT Sensitivity or Full Calibration
    has_train = any(e.split == "train" for e in dataset)
    act1, act2 = st.columns(2)
    active_job_id: str | None = st.session_state.cal_job_id
    is_running = False
    if active_job_id is not None:
        snap_now = cal_mgr.get_snapshot(active_job_id)
        is_running = snap_now.status in (CalibrationJobStatus.PENDING, CalibrationJobStatus.RUNNING)

    with act1:
        if st.button(
            "Run OAT Sensitivity Screening",
            disabled=(not has_train or not selected_specs or is_running),
        ):
            st.session_state.cal_error = None
            st.session_state.cal_job_id = cal_mgr.submit_sensitivity(
                dataset,
                cfg,
                target=target,
                parameters=selected_specs,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                edge_exclusion_mm=edge_excl_mm,
                default_machine=machine,
                default_environment=active_env,
                n_workers=n_workers,
                calibration_grid_resolution=cal_grid_res,
                initial_film_thickness_um=initial_film_um,
                pre_seed=fixed_pre_seed,
            )
            st.rerun()

    with act2:
        if st.button(
            "Run DOE Calibration (Optuna)",
            type="primary",
            disabled=(not has_train or not selected_specs or is_running),
        ):
            st.session_state.cal_error = None
            st.session_state.cal_job_id = cal_mgr.submit_calibration(
                dataset,
                cfg,
                target=target,
                parameters=selected_specs,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                edge_exclusion_mm=edge_excl_mm,
                default_machine=machine,
                default_environment=active_env,
                n_trials=n_trials,
                n_workers=n_workers,
                calibration_grid_resolution=cal_grid_res,
                initial_film_thickness_um=initial_film_um,
                seed=optuna_seed,
                pre_seed=fixed_pre_seed,
                hierarchical=include_upstream and hierarchical_mode,
                verify_top_k=verify_top_k,
                drift_warning_threshold=drift_threshold_pct / 100.0,
                verify_local_refinement_trials=verify_local_refinement_trials,
            )
            st.rerun()

    @st.fragment(run_every="1s")
    def _poll_calibration_job() -> None:
        jid: str | None = st.session_state.cal_job_id
        if jid is None:
            return
        snap = cal_mgr.get_snapshot(jid)
        if snap.status in (CalibrationJobStatus.PENDING, CalibrationJobStatus.RUNNING):
            frac = (
                snap.completed_trials / float(max(1, snap.total_trials))
                if snap.job_kind == "calibration"
                else 0.5
            )
            best_txt = f" | best NRMSE = {snap.best_loss:.4f}" if snap.best_loss is not None else ""
            st.progress(
                min(1.0, max(0.0, frac)),
                text=(
                    f"Running {snap.job_kind}: {snap.completed_trials}/{snap.total_trials}"
                    f"{best_txt}"
                ),
            )
        elif snap.status == CalibrationJobStatus.COMPLETED:
            if snap.job_kind == "calibration":
                st.session_state.cal_result = cal_mgr.get_calibration_result(jid)
            else:
                st.session_state.cal_sensitivity_report = cal_mgr.get_sensitivity_report(jid)
            st.session_state.cal_job_id = None
            st.rerun()
        elif snap.status == CalibrationJobStatus.FAILED:
            st.session_state.cal_error = snap.error
            st.session_state.cal_job_id = None
            st.rerun()

    _poll_calibration_job()

    if st.session_state.cal_error:
        st.error(f"Calibration failed: {st.session_state.cal_error}")

    # 5. OAT Sensitivity Results
    sens_report: SensitivityReport | None = st.session_state.cal_sensitivity_report
    if sens_report is not None:
        st.divider()
        st.subheader("OAT Parameter Sensitivity Screening")
        st.plotly_chart(build_sensitivity_bar_figure(sens_report), use_container_width=True)
        sens_rows = [
            {
                "Rank": item.rank,
                "Parameter": item.name,
                "Scale": "log" if item.use_log_scale else "linear",
                "Low Probe": item.low_value,
                "High Probe": item.high_value,
                "Max |ΔNRMSE|": item.delta_loss,
                "Profile Shift": item.profile_shift,
                "Sensitivity Score": item.sensitivity_score,
            }
            for item in sens_report.items
        ]
        st.dataframe(pd.DataFrame(sens_rows), use_container_width=True, hide_index=True)

    # 6. Calibration Results & One-Click Apply
    cal_result: CalibrationResult | None = st.session_state.cal_result
    if cal_result is not None:
        st.divider()
        st.subheader("3. Calibration Diagnostics & Best Parameters")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Baseline Train NRMSE", f"{cal_result.baseline_train_nrmse:.4f}")
        delta_train = cal_result.best_train_nrmse - cal_result.baseline_train_nrmse
        k2.metric(
            "Calibrated Train NRMSE",
            f"{cal_result.best_train_nrmse:.4f}",
            delta=f"{delta_train:+.4f}",
            delta_color="inverse",
        )
        if cal_result.best_val_nrmse is not None and cal_result.baseline_val_nrmse is not None:
            delta_val = cal_result.best_val_nrmse - cal_result.baseline_val_nrmse
            k3.metric(
                "Validation NRMSE",
                f"{cal_result.best_val_nrmse:.4f}",
                delta=f"{delta_val:+.4f}",
                delta_color="inverse",
            )
        else:
            k3.metric("Validation NRMSE", "N/A (No Val Split)")
        mean_r2 = float(np.mean([ev.r2 for ev in cal_result.train_evaluations]))
        k4.metric("Train Mean R²", f"{mean_r2:.4f}")

        if cal_result.is_underdetermined and cal_result.underdetermined_warning:
            st.warning(cal_result.underdetermined_warning)

        if cal_result.used_hierarchical:
            st.info(
                f"Hierarchical two-stage calibration: Stage 1 (upstream) = "
                f"{', '.join(cal_result.stage1_param_names) or 'none'}; "
                f"Stage 2 (cached downstream) = "
                f"{', '.join(cal_result.stage2_param_names) or 'none'}."
            )

        if cal_result.multi_fidelity is not None and cal_result.multi_fidelity.drift_warning:
            st.warning(cal_result.multi_fidelity.drift_warning)

        if cal_result.boundary_warnings:
            for bw in cal_result.boundary_warnings:
                st.warning(
                    f"Parameter `{bw.parameter_name}` hit its {bw.bound_side} search bound "
                    f"(value={bw.value:.4g}, bound={bw.bound_value:.4g}, "
                    f"distance={bw.relative_distance * 100.0:.2f}%)."
                )

        ident_map = {
            item.parameter_name: item for item in cal_result.parameter_identifiability
        }
        loose_params = [
            item.parameter_name
            for item in cal_result.parameter_identifiability
            if item.status == "loosely_determined"
        ]
        if loose_params:
            st.warning(
                "Loosely determined parameter(s) across Top-10% trials (DOE may not "
                f"constrain them tightly): {', '.join(f'`{p}`' for p in loose_params)}."
            )

        if st.button("Apply Best Parameters to Active Config", type="primary"):
            st.session_state.sim_config = cal_result.apply_to_config(st.session_state.sim_config)
            st.success("Applied calibrated best parameters to active SimConfig!")

        _ident_labels = {
            "tightly_constrained": "Tightly Constrained",
            "moderately_constrained": "Moderately Constrained",
            "loosely_determined": "Loosely Determined",
            "insufficient_trials": "Insufficient Trials",
        }
        param_rows = []
        for spec in cal_result.resolved_parameters:
            ident = ident_map.get(spec.name)
            param_rows.append(
                {
                    "Parameter": spec.name,
                    "Label": spec.label,
                    "Unit": spec.unit,
                    "Sampling": "log=True" if spec.use_log_scale else "linear",
                    "Baseline": cal_result.baseline_params[spec.name],
                    "Calibrated": cal_result.best_params[spec.name],
                    "Bounds": f"[{spec.low:.4g}, {spec.high:.4g}]",
                    "Top-10% Range": (
                        f"{ident.normalized_range * 100.0:.1f}%"
                        if ident is not None and np.isfinite(ident.normalized_range)
                        else "N/A"
                    ),
                    "Top-10% IQR": (
                        f"{ident.normalized_iqr * 100.0:.1f}%"
                        if ident is not None and np.isfinite(ident.normalized_iqr)
                        else "N/A"
                    ),
                    "Identifiability": (
                        _ident_labels.get(ident.status, ident.status)
                        if ident is not None
                        else "N/A"
                    ),
                }
            )
        st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)

        all_evals = list(cal_result.train_evaluations) + list(cal_result.validation_evaluations)
        eval_rows = [
            {
                "Entry": ev.entry_name,
                "Split": ev.split,
                "Weight": ev.weight,
                "Valid Points": ev.r_mm.size,
                "Edge Excluded": ev.excluded_point_count,
                "NRMSE": ev.nrmse,
                "R²": ev.r2,
                "Exp WIWNU%": ev.exp_wiwnu_pct,
                "Pred WIWNU%": ev.pred_wiwnu_pct,
                "ΔWIWNU (pp)": ev.wiwnu_delta_pct,
            }
            for ev in all_evals
        ]
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True, hide_index=True)

        zone_rows = [
            {
                "Entry": ev.entry_name,
                "Split": ev.split,
                "Zone": zm.zone.capitalize(),
                "Radius (mm)": f"{zm.r_min_mm:.1f}–{zm.r_max_mm:.1f}",
                "Points": zm.point_count,
                "Zone NRMSE": zm.nrmse,
                "Mean Bias": zm.mean_bias,
            }
            for ev in all_evals
            for zm in ev.zone_metrics
        ]
        if zone_rows:
            st.markdown("**Center / Mid / Edge Zone Error Breakdown**")
            st.dataframe(pd.DataFrame(zone_rows), use_container_width=True, hide_index=True)

        if cal_result.multi_fidelity is not None:
            mf = cal_result.multi_fidelity
            st.markdown(
                f"**Multi-Fidelity Coarse-to-Fine Verification** "
                f"(Grid `{mf.coarse_grid_resolution}` → `{mf.fine_grid_resolution}`, "
                f"Selected Coarse Rank #{mf.selected_rank_coarse} / Trial #{mf.selected_trial_number}, "
                f"Drift = `{mf.relative_drift * 100.0:.2f}%`)"
            )
            mf_rows = [
                {
                    "Coarse Rank": c.rank_coarse,
                    "Trial #": c.trial_number,
                    "Coarse NRMSE": c.coarse_nrmse,
                    "Fine NRMSE": c.fine_nrmse,
                    "Abs Drift": c.abs_drift,
                    "Rel Drift (%)": c.relative_drift * 100.0,
                }
                for c in mf.candidates
            ]
            st.dataframe(pd.DataFrame(mf_rows), use_container_width=True, hide_index=True)

        t_fit, t_res, t_hist = st.tabs(
            ["Radial Fit (Exp vs Pred)", "Residual Diagnostics", "Optimization History"]
        )
        with t_fit:
            use_norm = (
                st.radio(
                    "Display Scale",
                    options=["Normalized Shape", "Raw Scale"],
                    horizontal=True,
                )
                == "Normalized Shape"
            )
            st.plotly_chart(
                build_calibration_fit_figure(cal_result, use_normalized=use_norm),
                use_container_width=True,
            )
        with t_res:
            st.plotly_chart(
                build_calibration_residual_figure(
                    cal_result, wafer_radius_mm=machine.wafer.radius_mm
                ),
                use_container_width=True,
            )
        with t_hist:
            st.plotly_chart(
                build_calibration_history_figure(cal_result),
                use_container_width=True,
            )


def _build_batch_zip_bytes(report: BatchExportReport) -> bytes:
    """Package all exported batch artifacts and POR comparison CSVs into an in-memory ZIP."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for outcome in report.outcomes:
            for path in outcome.output_files.values():
                if path.exists():
                    zf.write(path, arcname=f"{outcome.recipe_name}/{path.name}")
        for path in report.comparison_files.values():
            if path.exists():
                zf.write(path, arcname=f"por_comparison/{path.name}")
    buf.seek(0)
    return buf.getvalue()


def _render_batch_export_page() -> None:
    st.header("Multi-Core Batch Export Console :gray[（待完成）]")
    st.caption(
        "Execute multiple recipes in parallel via ProcessPoolExecutor with per-recipe error "
        "isolation, mid-run cancellation, streaming MP4 output, and automatic POR comparison."
    )

    cfg: SimConfig = st.session_state.sim_config
    recipe: Recipe = st.session_state.recipe
    machine, active_env = _resolve_active_context()
    initial_film_um = float(st.session_state.initial_film_um)
    batch_mgr = get_batch_manager()
    queue: list[BatchRecipeInput] = st.session_state.batch_queue

    # 1. Queue Recipes
    st.subheader("1. Batch Recipe Queue")
    up_files = st.file_uploader(
        "Upload Recipe Files (.json, .txt, .csv)",
        type=["json", "txt", "csv"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("Add Uploaded Recipes", disabled=not up_files):
            tmp_in = st.session_state.export_dir / "batch_inputs"
            tmp_in.mkdir(parents=True, exist_ok=True)
            added = 0
            for uf in up_files or []:
                dst = tmp_in / f"{len(queue) + added + 1}_{sanitize_output_name(uf.name)}"
                dst.write_bytes(uf.getvalue())
                queue.append(BatchRecipeInput(name=Path(uf.name).stem, recipe_path=dst))
                added += 1
            st.success(f"Added {added} uploaded recipe(s) to queue.")
            st.rerun()
    with q2:
        if st.button("Add Active Editor Recipe"):
            queue.append(
                BatchRecipeInput(
                    name=recipe.name or f"active_{len(queue) + 1}",
                    recipe=recipe,
                    machine_config=machine,
                    sim_config=cfg,
                    environment=active_env,
                )
            )
            st.rerun()
    with q3:
        por_path = resolve_por_path()
        if por_path.exists() and st.button(f"Add {por_path.name}"):
            queue.append(BatchRecipeInput(name="POR", recipe_path=por_path))
            st.rerun()
    with q4:
        if st.button("Clear Queue", disabled=not queue):
            st.session_state.batch_queue = []
            st.rerun()

    if queue:
        q_rows = [
            {
                "#": idx + 1,
                "Recipe Name": item.name,
                "Source": item.recipe_path.name if item.recipe_path else "Active Editor",
            }
            for idx, item in enumerate(queue)
        ]
        st.dataframe(pd.DataFrame(q_rows), use_container_width=True, hide_index=True)
        rm1, rm2 = st.columns([2, 1])
        with rm1:
            rem_idx = st.selectbox(
                "Remove Queued Recipe",
                options=list(range(len(queue))),
                format_func=lambda i: f"#{i + 1}: {queue[i].name}",
                key="batch_rm_idx",
            )
        with rm2:
            if st.button("Remove Selected"):
                queue.pop(rem_idx)
                st.rerun()
    else:
        st.info("Queue is empty. Upload recipes or add the Active Editor Recipe / POR above.")

    st.divider()

    # 2. Export Options & Parallelism
    st.subheader("2. Export Modules & Multi-Core Options")
    m1, m2, m3 = st.columns(3)
    with m1:
        inc_film = st.checkbox("Film & Spin-Dry (CSV + PNG)", value=True, key="batch_film")
        inc_etching = st.checkbox("Etching Amount (CSV + PNG)", value=True, key="batch_etch")
    with m2:
        inc_pre = st.checkbox("PRE & Defect Map (CSV + PNG)", value=False, key="batch_pre")
        inc_charging = st.checkbox("Charging (KPFM) (CSV + PNG)", value=False, key="batch_chg")
    with m3:
        inc_mp = st.checkbox("Moving Pattern (CSV + PNG)", value=True, key="batch_mp")
        inc_video = st.checkbox("Streaming MP4 Video", value=False, key="batch_vid")

    o1, o2, o3, o4 = st.columns(4)
    with o1:
        max_workers = st.number_input("Worker Processes", min_value=1, max_value=16, value=2, step=1)
    with o2:
        grid_override = st.number_input(
            "Grid Resolution",
            min_value=24,
            max_value=400,
            value=cfg.grid_resolution,
            step=10,
        )
    with o3:
        gen_por = st.checkbox("POR Comparison Summary", value=True, key="batch_por_cmp")
    with o4:
        por_options = [item.name for item in queue] if queue else ["POR"]
        por_choice = st.selectbox("POR Baseline Name", options=por_options, index=0, disabled=not gen_por)

    active_jid: str | None = st.session_state.batch_job_id
    is_running = False
    if active_jid is not None:
        snap_now = batch_mgr.get_snapshot(active_jid)
        is_running = snap_now.status in (BatchJobStatus.PENDING, BatchJobStatus.RUNNING)

    has_outputs = any([inc_film, inc_etching, inc_pre, inc_charging, inc_mp])
    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            "Start Batch Export",
            type="primary",
            disabled=(not queue or not has_outputs or is_running),
        ):
            st.session_state.batch_error = None
            batch_out_dir = Path(
                tempfile.mkdtemp(dir=st.session_state.export_dir, prefix="batch_run_")
            )
            opts = BatchExportOptions(
                include_film=inc_film,
                include_etching=inc_etching,
                include_pre=inc_pre,
                include_charging=inc_charging,
                include_moving_pattern=inc_mp,
                include_video=inc_video,
                por_recipe_name=por_choice if queue else None,
                generate_por_comparison=gen_por,
                max_workers=max_workers,
                initial_film_thickness_um=initial_film_um,
                grid_resolution_override=grid_override,
                environment=active_env,
            )
            st.session_state.batch_job_id = batch_mgr.submit_batch(
                queue,
                batch_out_dir,
                machine_config=machine,
                sim_config=cfg,
                options=opts,
            )
            st.rerun()
    with b2:
        if st.button("Cancel Batch", disabled=(not is_running or active_jid is None)):
            if active_jid is not None:
                batch_mgr.cancel(active_jid)
            st.rerun()

    @st.fragment(run_every="1s")
    def _poll_batch_job() -> None:
        jid: str | None = st.session_state.batch_job_id
        if jid is None:
            return
        snap = batch_mgr.get_snapshot(jid)
        if snap.status in (BatchJobStatus.PENDING, BatchJobStatus.RUNNING):
            frac = snap.completed_recipes / float(max(1, snap.total_recipes))
            cur_txt = f" | last: `{snap.current_recipe}`" if snap.current_recipe else ""
            st.progress(
                min(1.0, max(0.0, frac)),
                text=f"Batch Export: {snap.completed_recipes}/{snap.total_recipes}{cur_txt}",
            )
            live_rows = [
                {"Recipe": r_name, "Status": r_status}
                for r_name, r_status in snap.recipe_statuses.items()
            ]
            st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)
        elif snap.status in (BatchJobStatus.COMPLETED, BatchJobStatus.CANCELLED):
            st.session_state.batch_report = batch_mgr.get_report(jid)
            st.session_state.batch_job_id = None
            st.rerun()
        elif snap.status == BatchJobStatus.FAILED:
            st.session_state.batch_error = snap.error
            st.session_state.batch_job_id = None
            st.rerun()

    _poll_batch_job()

    if st.session_state.batch_error:
        st.error(f"Batch export error: {st.session_state.batch_error}")

    # 3. Results & POR Summary
    report: BatchExportReport | None = st.session_state.batch_report
    if report is not None:
        st.divider()
        st.subheader("3. Batch Outcomes & POR Summary")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Completed", report.succeeded_count)
        k2.metric("Failed (Isolated)", report.failed_count)
        k3.metric("Cancelled", report.cancelled_count)
        k4.metric("Elapsed", f"{report.total_duration_s:.2f} s")

        if report.cancelled:
            st.warning("Batch export was cancelled before all recipes completed.")

        out_rows = [
            {
                "Recipe": o.recipe_name,
                "Status": o.status,
                "Duration (s)": round(o.duration_s, 3),
                "Generated Files": len(o.output_files),
                "Error": o.error or "",
            }
            for o in report.outcomes
        ]
        st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)

        if report.comparison_reports:
            st.subheader(f"POR Relative Comparison Summary (POR = {report.por_recipe_name})")
            metric_keys = list(report.comparison_reports.keys())
            sel_metric = st.selectbox("Summary Metric", options=metric_keys, key="batch_cmp_metric")
            cmp_rep = report.comparison_reports[sel_metric]
            cmp_rows = [
                {
                    "Recipe": c.recipe_name,
                    "POR": "Yes" if c.is_por else "No",
                    f"Mean ({cmp_rep.metric_unit})": c.stats.mean,
                    "NU%": c.stats.nu_pct,
                    "Mean Δ vs POR (%)": c.mean_delta_pct,
                    "2D Diff RMSE": c.diff_rmse,
                }
                for c in cmp_rep.candidates
            ]
            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

        zip_bytes = _build_batch_zip_bytes(report)
        st.download_button(
            "Download All Batch Outputs (.zip)",
            data=zip_bytes,
            file_name="eos_sim_batch_outputs.zip",
            mime="application/zip",
        )


WORKSPACE_PAGES: list[str] = [
    "Physics Setup",
    "Recipe Editor",
    "Etching Amount Explorer",
    "PRE & Defect Map Explorer",
    "Charging (KPFM) Explorer",
    "POR Comparison & 2D Diff（待完成）",
    "AutoTuner v2 (DOE Calibration)",
    "Batch Export Console（待完成）",
]


def _render_physics_setup_page() -> None:
    render_physics_setup_page(st)


def main() -> None:
    st.set_page_config(page_title="EOS Simulator v2", layout="wide")
    _init_session_state()

    st.sidebar.markdown(
        """
        <style>
        [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:nth-child(n+6) p {
            color: #8b949e !important;
            opacity: 0.68 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title("EOS Simulator v2")
    page = st.sidebar.radio(
        "Workspace",
        options=WORKSPACE_PAGES,
        index=WORKSPACE_PAGES.index("Recipe Editor"),
    )

    if page == "Physics Setup":
        _render_physics_setup_page()
    elif page == "Recipe Editor":
        _render_recipe_editor_page()
    elif page == "Etching Amount Explorer":
        _render_etching_explorer_page()
    elif page == "PRE & Defect Map Explorer":
        _render_pre_explorer_page()
    elif page == "Charging (KPFM) Explorer":
        _render_charging_explorer_page()
    elif page.startswith("POR Comparison"):
        _render_por_comparison_page()
    elif page.startswith("AutoTuner v2"):
        _render_autotuner_page()
    else:
        _render_batch_export_page()


if __name__ == "__main__":
    main()
