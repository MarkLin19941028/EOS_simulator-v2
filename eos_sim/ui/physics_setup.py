"""Streamlit-free view-model for the Physics Setup page."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, replace
from typing import Any

from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    WaferGeometry,
)
from eos_sim.core.presets import PresetCategory, PresetItem, PresetLibrary
from eos_sim.physics.film_solver import derive_critical_dewetting_thickness_m


def derive_readouts(category: PresetCategory, item: PresetItem) -> dict[str, float]:
    """Return live derived physical values for the given preset item."""
    if category == "wafer":
        assert isinstance(item, WaferGeometry)
        return {
            "h_crit_m": derive_critical_dewetting_thickness_m(item.to_si()),
            "c_kpfm_f_m2": item.kpfm_capacitance_f_m2,
        }
    if category == "fluid":
        assert isinstance(item, FluidProperties)
        return {
            "mu_mpa_s": item.effective_viscosity_mpa_s(),
            "e0_um_s": item.effective_evaporation_rate_um_s(),
            "a_eff": item.effective_etch_activity(),
        }
    if category == "tool":
        assert isinstance(item, MachineConfig)
        return {"r_imp_mm": item.impingement_radius_mm()}
    return {}


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    message: str
    active_name: str | None


def new_preset(
    library: PresetLibrary, category: PresetCategory, base_name: str | None = None
) -> ActionResult:
    """Create a uniquely named copy of ``base_name`` (or the first preset)."""
    names = library.list_preset_names(category)
    base = library.get_preset(category, base_name if base_name in names else names[0])
    n = 1
    while f"{base.name} (copy {n})" in names:
        n += 1
    new_name = f"{base.name} (copy {n})"
    library.upsert_preset(category, replace(base, name=new_name))
    return ActionResult(True, f"Created {new_name!r}", new_name)


def save_preset(
    library: PresetLibrary,
    category: PresetCategory,
    item: PresetItem,
    previous_name: str | None = None,
) -> ActionResult:
    try:
        saved = library.upsert_preset(category, item, previous_name=previous_name)
    except (ValueError, KeyError, TypeError) as exc:
        return ActionResult(False, str(exc), previous_name)
    return ActionResult(True, f"Saved {saved.name!r}", saved.name)


def delete_preset(
    library: PresetLibrary, category: PresetCategory, name: str
) -> ActionResult:
    names = library.list_preset_names(category)
    try:
        library.delete_preset(category, name)
    except (ValueError, KeyError) as exc:
        return ActionResult(False, str(exc), name if name in names else names[0])
    remaining = library.list_preset_names(category)
    idx = min(names.index(name), len(remaining) - 1)
    return ActionResult(True, f"Deleted {name!r}", remaining[idx])


def reset_category(
    library: PresetLibrary, category: PresetCategory, confirmed: bool
) -> ActionResult:
    if not confirmed:
        return ActionResult(False, "Reset requires confirmation", None)
    restored = library.reset_category(category)
    return ActionResult(True, f"Restored {len(restored)} original presets", restored[0].name)


_ACTIVE_KEYS: dict[str, str] = {
    "wafer": "active_wafer",
    "fluid": "active_fluid",
    "tool": "active_tool",
    "environment": "active_environment",
}


def apply_active_selection(
    state: MutableMapping[str, Any], category: PresetCategory, item: PresetItem
) -> None:
    """Publish the active preset into session state for all downstream pages."""
    state[_ACTIVE_KEYS[category]] = item
    if category == "tool":
        assert isinstance(item, MachineConfig)
        wafer = state.get("active_wafer")
        state["machine_config"] = replace(item, wafer=wafer) if wafer is not None else item
    elif category == "wafer":
        assert isinstance(item, WaferGeometry)
        if state.get("machine_config") is not None:
            state["machine_config"] = replace(state["machine_config"], wafer=item)


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

_TAB_LABELS: dict[PresetCategory, str] = {
    "wafer": "Wafer",
    "fluid": "Fluid",
    "tool": "Tool",
    "environment": "Environment",
}
_SOLVENTS = ("aqueous", "organic")
_READOUT_LABELS: dict[str, tuple[str, str]] = {
    "h_crit_m": ("h_crit (nm)", "{:.2f}"),
    "c_kpfm_f_m2": ("C_kpfm (mF/m²)", "{:.3f}"),
    "mu_mpa_s": ("μ(T) (mPa·s)", "{:.4f}"),
    "e0_um_s": ("E₀(T) (µm/s)", "{:.4f}"),
    "a_eff": ("A_eff(T)", "{:.4f}"),
    "r_imp_mm": ("r_imp (mm)", "{:.2f}"),
}
_READOUT_SCALE = {"h_crit_m": 1e9, "c_kpfm_f_m2": 1e3}


def _num(st: Any, label: str, value: float, key: str, **kw: Any) -> float:
    return float(st.number_input(label, value=float(value), key=key, format="%.6g", **kw))


def _edit_wafer(st: Any, item: WaferGeometry, k: str) -> WaferGeometry:
    return replace(
        item,
        diameter_mm=_num(st, "diameter_mm", item.diameter_mm, f"{k}_dia"),
        edge_exclusion_mm=_num(st, "edge_exclusion_mm", item.edge_exclusion_mm, f"{k}_edge"),
        contact_angle_deg=_num(st, "contact_angle_deg", item.contact_angle_deg, f"{k}_ca"),
        oxide_thickness_nm=_num(st, "oxide_thickness_nm", item.oxide_thickness_nm, f"{k}_tox"),
        oxide_rel_permittivity=_num(st, "oxide_rel_permittivity", item.oxide_rel_permittivity, f"{k}_eps"),
        surface_charge_polarity=_num(st, "surface_charge_polarity", item.surface_charge_polarity, f"{k}_pol"),
    )


def _edit_fluid(st: Any, item: FluidProperties, k: str) -> FluidProperties:
    solvent = st.selectbox(
        "solvent_type", _SOLVENTS, index=_SOLVENTS.index(item.solvent_type), key=f"{k}_solv"
    )
    return replace(
        item,
        solvent_type=solvent,
        temperature_c=_num(st, "temperature_c", item.temperature_c, f"{k}_temp"),
        auto_temp_scaling=bool(st.checkbox("auto_temp_scaling", value=item.auto_temp_scaling, key=f"{k}_auto")),
        etch_activity=_num(st, "etch_activity", item.etch_activity, f"{k}_etch"),
        density_kg_m3=_num(st, "density_kg_m3", item.density_kg_m3, f"{k}_rho"),
        viscosity_mpa_s=_num(st, "viscosity_mpa_s", item.viscosity_mpa_s, f"{k}_mu"),
        surface_tension_mn_m=_num(st, "surface_tension_mn_m", item.surface_tension_mn_m, f"{k}_sig"),
        evaporation_rate_um_s=_num(st, "evaporation_rate_um_s", item.evaporation_rate_um_s, f"{k}_evap"),
        conductivity_s_m=_num(st, "conductivity_s_m", item.conductivity_s_m, f"{k}_cond"),
        relative_permittivity=_num(st, "relative_permittivity", item.relative_permittivity, f"{k}_epsr"),
    )


def _edit_tool(st: Any, item: MachineConfig, k: str) -> MachineConfig:
    edited = replace(
        item,
        max_nozzle_speed_mms=_num(st, "max_nozzle_speed_mms", item.max_nozzle_speed_mms, f"{k}_vmax"),
        transition_arm_speed_ratio=_num(st, "transition_arm_speed_ratio", item.transition_arm_speed_ratio, f"{k}_ratio"),
        arm_change_pause_s=_num(st, "arm_change_pause_s", item.arm_change_pause_s, f"{k}_armp"),
        center_pause_s=_num(st, "center_pause_s", item.center_pause_s, f"{k}_cenp"),
        nozzle_radius_mm=_num(st, "nozzle_radius_mm", item.nozzle_radius_mm, f"{k}_nr"),
        nozzle_z_height_mm=_num(st, "nozzle_z_height_mm", item.nozzle_z_height_mm, f"{k}_nz"),
    )
    arms = dict(edited.arms)
    for arm_id, arm in sorted(item.arms.items()):
        with st.expander(f"Arm Geometry (Arm {arm_id})"):
            length = _num(st, "arm_length_mm", arm.arm_length_mm, f"{k}_a{arm_id}_len")
            pts: dict[str, Any] = {}
            for fld in ("pivot_mm", "home_mm", "p_start_mm", "p_end_mm"):
                cx, cy = st.columns(2)
                x0, y0 = getattr(arm, fld)
                with cx:
                    x = _num(st, f"{fld} x", x0, f"{k}_a{arm_id}_{fld}_x")
                with cy:
                    y = _num(st, f"{fld} y", y0, f"{k}_a{arm_id}_{fld}_y")
                pts[fld] = (x, y)
            arms[arm_id] = replace(arm, arm_length_mm=length, **pts)
    return replace(edited, arms=arms)


def _edit_environment(st: Any, item: EnvironmentProperties, k: str) -> EnvironmentProperties:
    return replace(
        item,
        ambient_temp_c=_num(st, "ambient_temp_c", item.ambient_temp_c, f"{k}_ta"),
        relative_humidity_pct=_num(st, "relative_humidity_pct", item.relative_humidity_pct, f"{k}_rh"),
        exhaust_airflow_m_s=_num(st, "exhaust_airflow_m_s", item.exhaust_airflow_m_s, f"{k}_air"),
    )


_EDITORS: dict[str, Callable[[Any, Any, str], PresetItem]] = {
    "wafer": _edit_wafer,
    "fluid": _edit_fluid,
    "tool": _edit_tool,
    "environment": _edit_environment,
}


def _render_category_tab(st: Any, library: PresetLibrary, category: PresetCategory) -> None:
    state = st.session_state
    sel_key = f"ps_sel_{category}"
    names = library.list_preset_names(category)
    if state.get(sel_key) not in names:
        state[sel_key] = names[0]
    name = st.selectbox("Preset", names, key=sel_key)
    base = library.get_preset(category, name)
    k = f"ps_{category}_{name}"

    new_name = st.text_input("Name", value=base.name, key=f"{k}_name")
    try:
        edited = replace(_EDITORS[category](st, base, k), name=new_name)
    except ValueError as exc:
        st.error(str(exc))
        edited = None

    if edited is not None:
        readouts = derive_readouts(category, edited)
        if readouts:
            cols = st.columns(len(readouts))
            for col, (key, val) in zip(cols, readouts.items()):
                label, fmt = _READOUT_LABELS[key]
                col.metric(label, fmt.format(val * _READOUT_SCALE.get(key, 1.0)))

    def _apply_action_result(res: ActionResult) -> None:
        if res.ok:
            state[sel_key] = res.active_name
            st.rerun()
        else:
            st.error(res.message)

    c_new, c_save, c_del = st.columns(3)
    if c_new.button("+ New", key=f"{k}_btn_new"):
        _apply_action_result(new_preset(library, category, base_name=name))
    if c_save.button("Save", key=f"{k}_btn_save", disabled=edited is None):
        assert edited is not None
        res = save_preset(library, category, edited, previous_name=name)
        if res.ok:
            cur_active = state.get(_ACTIVE_KEYS[category])
            if cur_active is None or getattr(cur_active, "name", None) in (name, edited.name):
                apply_active_selection(state, category, edited)
        _apply_action_result(res)
    if c_del.button("Delete", key=f"{k}_btn_del"):
        _apply_action_result(delete_preset(library, category, name))

    confirm = st.checkbox("Confirm reset", key=f"ps_confirm_{category}")
    if st.button("Reset to Original Presets", key=f"ps_reset_{category}"):
        _apply_action_result(reset_category(library, category, confirmed=confirm))


def _render_import_export(st: Any, library: PresetLibrary) -> None:
    with st.expander("Export / Import Preset Library (JSON)"):
        st.download_button(
            "Export", data=library.export_library_json(), file_name="presets.json",
            mime="application/json", key="ps_export",
        )
        mode = st.radio("Import mode", ["merge", "replace"], horizontal=True, key="ps_import_mode")
        upload = st.file_uploader("Import JSON", type=["json"], key="ps_import_file")
        if upload is not None and st.button("Import", key="ps_import_btn"):
            try:
                library.import_library_json(upload.getvalue().decode("utf-8"), mode=mode)
            except (ValueError, UnicodeDecodeError) as exc:
                st.error(str(exc))
            else:
                st.rerun()


def render_physics_setup_page(st: Any) -> None:
    """Render the Physics Setup page (4 preset tabs + import/export)."""
    st.header("Physics Setup")
    if "preset_library" not in st.session_state:
        st.session_state.preset_library = PresetLibrary()
    library: PresetLibrary = st.session_state.preset_library
    tabs = st.tabs([_TAB_LABELS[c] for c in _TAB_LABELS])
    for tab, category in zip(tabs, _TAB_LABELS):
        with tab:
            _render_category_tab(st, library, category)
    _render_import_export(st, library)
