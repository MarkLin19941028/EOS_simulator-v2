"""Streamlit-free view-model for the Physics Setup page."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, replace
from typing import Any

from eos_sim.core.models import (
    DEFAULT_SIDE_NOZZLE_ANGLE_OFFSET_DEG,
    DEFAULT_SIDE_NOZZLE_BRANCH_DIST_MM,
    DEFAULT_SIDE_NOZZLE_LENGTH_MM,
    DispenseArm,
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    WaferGeometry,
    make_default_dispense_arm,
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
            "sigma_mn_m": item.effective_surface_tension_mn_m(),
            "e0_um_s": item.effective_evaporation_rate_um_s(),
            "a_eff": item.effective_etch_activity(),
            "dlvo_repulsion": item.dlvo_repulsion_factor(),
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


def _unique_preset_name(base_name: str, existing_names: list[str] | set[str]) -> str:
    """Return ``base_name`` if unused, otherwise ``{base_name}_{n}`` for smallest n >= 1."""
    existing = set(existing_names)
    clean = base_name.strip() or "Preset"
    if clean not in existing:
        return clean
    n = 1
    while f"{clean}_{n}" in existing:
        n += 1
    return f"{clean}_{n}"


def new_preset(
    library: PresetLibrary,
    category: PresetCategory,
    base_name: str | None = None,
    item: PresetItem | None = None,
) -> ActionResult:
    """Create a uniquely named preset in ``category`` (using ``_{n}`` suffix on collision)."""
    names = library.list_preset_names(category)
    if item is None:
        base = library.get_preset(category, base_name if base_name in names else names[0])
    else:
        base = item
    new_name = _unique_preset_name(base.name, names)
    library.upsert_preset(category, replace(base, name=new_name))
    return ActionResult(True, f"Created {new_name!r}", new_name)


def save_preset(
    library: PresetLibrary,
    category: PresetCategory,
    item: PresetItem,
    previous_name: str | None = None,
    *,
    auto_rename: bool = False,
) -> ActionResult:
    if auto_rename:
        names = library.list_preset_names(category)
        safe_name = _unique_preset_name(item.name, names)
        item = replace(item, name=safe_name)
        previous_name = None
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


def add_tool_arm(tool: MachineConfig) -> MachineConfig:
    """Return a copy of ``tool`` with one new default dispense arm appended."""
    next_id = max(tool.arms.keys(), default=0) + 1
    arms = dict(tool.arms)
    arms[next_id] = make_default_dispense_arm(next_id)
    return replace(tool, arms=arms)


def remove_tool_arm(tool: MachineConfig, arm_id: int) -> MachineConfig:
    """Return a copy of ``tool`` without ``arm_id``, enforcing at least 1 arm remains."""
    if arm_id not in tool.arms:
        raise KeyError(f"Arm {arm_id} not found on tool {tool.name!r}")
    if len(tool.arms) <= 1:
        raise ValueError("Tool must keep at least 1 dispense arm")
    arms = {aid: arm for aid, arm in tool.arms.items() if aid != arm_id}
    return replace(tool, arms=arms)


def set_arm_side_nozzle(
    arm: DispenseArm,
    enabled: bool,
    *,
    length_mm: float = DEFAULT_SIDE_NOZZLE_LENGTH_MM,
    angle_offset_deg: float = DEFAULT_SIDE_NOZZLE_ANGLE_OFFSET_DEG,
    branch_dist_mm: float = DEFAULT_SIDE_NOZZLE_BRANCH_DIST_MM,
) -> DispenseArm:
    """Return a copy of ``arm`` with side-nozzle geometry enabled or cleared."""
    if not enabled:
        return replace(
            arm,
            side_arm_length_mm=None,
            side_arm_angle_offset_deg=None,
            side_arm_branch_dist_mm=None,
        )
    return replace(
        arm,
        side_arm_length_mm=float(length_mm),
        side_arm_angle_offset_deg=float(angle_offset_deg),
        side_arm_branch_dist_mm=float(branch_dist_mm),
    )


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
_READOUT_LABELS: dict[str, tuple[str, str, str]] = {
    "h_crit_m": (
        "h_crit (nm)",
        "{:.2f}",
        "Baseline critical dewetting film thickness (assuming DIW: σ=72.3 mN/m, ρ=998 kg/m³). "
        "Formula: h_crit = max(10 nm, H_ref · l_cap · √(1 - cos θ)), "
        "where l_cap = √(σ / (ρ·g)), H_ref = 3.6×10⁻³, θ = contact angle.",
    ),
    "c_kpfm_f_m2": (
        "C_kpfm (mF/m²)",
        "{:.3f}",
        "Equivalent areal oxide capacitance for KPFM surface charging. "
        "Formula: C_kpfm = ε₀ · ε_ox / d_ox, "
        "where ε₀ = 8.854×10⁻¹² F/m, ε_ox = oxide_rel_permittivity, d_ox = oxide_thickness.",
    ),
    "mu_mpa_s": (
        "μ(T) (mPa·s)",
        "{:.4f}",
        "Effective dynamic viscosity at temperature_c. "
        "With auto_temp_scaling: μ(T) = μ_ref · exp(B_μ · (1/T - 1/T_ref)), "
        "T_ref = 296.15 K (23 °C), B_μ = 1950 K (aqueous) or 2650 K (organic). "
        "Without scaling: μ(T) = viscosity_mpa_s.",
    ),
    "sigma_mn_m": (
        "σ(T) (mN/m)",
        "{:.2f}",
        "Effective surface tension at temperature_c. "
        "With auto_temp_scaling: linear Eötvös scaling σ(T) = max(0, σ_ref - k_σ · (T - 23 °C)), "
        "k_σ = 0.155 mN/(m·K) (aqueous) or 0.080 mN/(m·K) (organic). "
        "Without scaling: σ(T) = surface_tension_mn_m.",
    ),
    "e0_um_s": (
        "E₀(T) (µm/s)",
        "{:.4f}",
        "Effective baseline evaporation rate at temperature_c (before chamber RH% / spin / airflow). "
        "With auto_temp_scaling: E₀(T) = E₀_ref · exp(B_vap · (1/T_ref - 1/T)), "
        "T_ref = 296.15 K (23 °C), B_vap = 5200 K (aqueous) or 5400 K (organic). "
        "Without scaling: E₀(T) = evaporation_rate_um_s.",
    ),
    "a_eff": (
        "A_eff(T)",
        "{:.4f}",
        "Effective chemical etch activity at temperature_c. "
        "With auto_temp_scaling (and etch_activity > 0): "
        "A_eff(T) = A₀ · exp(B_etch · (1/T_ref - 1/T)), "
        "T_ref = 296.15 K (23 °C), B_etch = 4000 K. "
        "Without scaling: A_eff(T) = etch_activity.",
    ),
    "dlvo_repulsion": (
        "DLVO Repulsion",
        "{:.3f}",
        "Aqueous pH-driven electrostatic double-layer anti-redeposition factor in [0, 1]. "
        "Higher pH increases negative zeta-potential repulsion; organic solvents return 0.",
    ),
    "r_imp_mm": (
        "r_imp (mm)",
        "{:.2f}",
        "First-order jet impingement footprint radius on the wafer surface. "
        "Formula: r_imp = nozzle_radius_mm + k_spread · nozzle_z_height_mm (k_spread = 0.2).",
    ),
}
_READOUT_SCALE = {"h_crit_m": 1e9, "c_kpfm_f_m2": 1e3}


def _num(st: Any, label: str, value: float, key: str, help_text: str | None = None, **kw: Any) -> float:
    return float(
        st.number_input(label, value=float(value), key=key, format="%.6g", help=help_text, **kw)
    )


def _edit_wafer(st: Any, item: WaferGeometry, k: str) -> WaferGeometry:
    c1, c2, c3 = st.columns(3)
    with c1:
        diameter_mm = _num(
            st, "diameter_mm", item.diameter_mm, f"{k}_dia",
            "Wafer outer diameter in mm. Valid: > 0.",
        )
        oxide_thickness_nm = _num(
            st, "oxide_thickness_nm", item.oxide_thickness_nm, f"{k}_tox",
            "Surface dielectric/oxide thickness in nm. Valid: > 0.",
        )
    with c2:
        edge_exclusion_mm = _num(
            st, "edge_exclusion_mm", item.edge_exclusion_mm, f"{k}_edge",
            "Radial margin excluded from active wafer area at the rim (mm). Valid: [0, diameter_mm / 2).",
        )
        oxide_rel_permittivity = _num(
            st, "oxide_rel_permittivity", item.oxide_rel_permittivity, f"{k}_eps",
            "Relative permittivity (dielectric constant) of the surface oxide (e.g., 3.9 for SiO₂). Valid: >= 1.0.",
        )
    with c3:
        contact_angle_deg = _num(
            st, "Water Contact Angle (deg)", item.contact_angle_deg, f"{k}_ca",
            "Water Contact Angle (deg) measured with 23 °C DIW (σ_w = 72.3 mN/m; 0° = hydrophilic, 180° = superhydrophobic). "
            "Effective contact angle θ_eff for any fluid is derived via Girifalco-Good. Valid: [0, 180].",
        )
        surface_charge_polarity = _num(
            st, "surface_charge_polarity", item.surface_charge_polarity, f"{k}_pol",
            "Normalized surface charge polarity factor (-1 = negative, 0 = neutral, +1 = positive). Valid: [-1, 1].",
        )
    return replace(
        item,
        diameter_mm=diameter_mm,
        edge_exclusion_mm=edge_exclusion_mm,
        contact_angle_deg=contact_angle_deg,
        oxide_thickness_nm=oxide_thickness_nm,
        oxide_rel_permittivity=oxide_rel_permittivity,
        surface_charge_polarity=surface_charge_polarity,
    )


def _edit_fluid(st: Any, item: FluidProperties, k: str) -> FluidProperties:
    c1, c2, c3 = st.columns(3)
    with c1:
        solvent = st.selectbox(
            "solvent_type",
            _SOLVENTS,
            index=_SOLVENTS.index(item.solvent_type),
            key=f"{k}_solv",
            help="Solvent class ('aqueous' or 'organic'); selects thermal scaling constants and RH% evaporation coupling.",
        )
        density_kg_m3 = _num(
            st, "density_kg_m3", item.density_kg_m3, f"{k}_rho",
            "Fluid mass density in kg/m³. Valid: > 0.",
        )
        evaporation_rate_um_s = _num(
            st, "evaporation_rate_um_s", item.evaporation_rate_um_s, f"{k}_evap",
            "Reference baseline evaporation rate at 23 °C (and 45% RH) in µm/s. Valid: >= 0.",
        )
    with c2:
        temperature_c = _num(
            st, "temperature_c", item.temperature_c, f"{k}_temp",
            "Fluid dispense temperature in °C (reference T_ref = 23 °C). Valid: > -273.15.",
        )
        viscosity_mpa_s = _num(
            st, "viscosity_mpa_s", item.viscosity_mpa_s, f"{k}_mu",
            "Reference dynamic viscosity at 23 °C in mPa·s (cP). Valid: > 0.",
        )
        conductivity_s_m = _num(
            st, "conductivity_s_m", item.conductivity_s_m, f"{k}_cond",
            "Electrical conductivity in S/m (governs charge relaxation). Valid: >= 0.",
        )
    with c3:
        etch_activity = _num(
            st, "etch_activity", item.etch_activity, f"{k}_etch",
            "Baseline dimensionless chemical etch activity at 23 °C (0 = non-etching). Valid: >= 0.",
        )
        surface_tension_mn_m = _num(
            st, "surface_tension_mn_m", item.surface_tension_mn_m, f"{k}_sig",
            "Liquid-gas surface tension in mN/m. Valid: >= 0.",
        )
        relative_permittivity = _num(
            st, "relative_permittivity", item.relative_permittivity, f"{k}_epsr",
            "Static relative permittivity (dielectric constant) of the fluid. Valid: >= 1.0.",
        )
        ph = _num(
            st, "ph", item.ph, f"{k}_ph",
            "Fluid pH in [0.0, 14.0] (aqueous DLVO anti-redeposition & etching; organic solvents default to 7.0).",
            min_value=0.0,
            max_value=14.0,
        )
    auto_temp_scaling = bool(
        st.checkbox(
            "auto_temp_scaling",
            value=item.auto_temp_scaling,
            key=f"{k}_auto",
            help="Automatically scale viscosity (Andrade), surface tension (Eötvös), evaporation (Clausius-Clapeyron), and etch activity (Arrhenius) with temperature_c.",
        )
    )
    return replace(
        item,
        solvent_type=solvent,
        temperature_c=temperature_c,
        auto_temp_scaling=auto_temp_scaling,
        etch_activity=etch_activity,
        density_kg_m3=density_kg_m3,
        viscosity_mpa_s=viscosity_mpa_s,
        surface_tension_mn_m=surface_tension_mn_m,
        evaporation_rate_um_s=evaporation_rate_um_s,
        conductivity_s_m=conductivity_s_m,
        relative_permittivity=relative_permittivity,
        ph=ph,
    )


def _edit_tool(st: Any, item: MachineConfig, k: str) -> MachineConfig:
    c1, c2, c3 = st.columns(3)
    with c1:
        max_nozzle_speed_mms = _num(
            st, "max_nozzle_speed_mms", item.max_nozzle_speed_mms, f"{k}_vmax",
            "Maximum linear nozzle sweep speed in mm/s. Valid: > 0.",
        )
        center_pause_s = _num(
            st, "center_pause_s", item.center_pause_s, f"{k}_cenp",
            "Dwell time when pausing at wafer center in seconds. Valid: >= 0.",
        )
    with c2:
        transition_arm_speed_ratio = _num(
            st, "transition_arm_speed_ratio", item.transition_arm_speed_ratio, f"{k}_ratio",
            "Speed multiplier applied during arm transition moves. Valid: > 0 (typically <= 1.0).",
        )
        nozzle_radius_mm = _num(
            st, "nozzle_radius_mm", item.nozzle_radius_mm, f"{k}_nr",
            "Inner orifice radius of the dispense nozzle in mm. Valid: > 0.",
        )
    with c3:
        arm_change_pause_s = _num(
            st, "arm_change_pause_s", item.arm_change_pause_s, f"{k}_armp",
            "Dwell time when switching between dispense arms in seconds. Valid: >= 0.",
        )
        nozzle_z_height_mm = _num(
            st, "nozzle_z_height_mm", item.nozzle_z_height_mm, f"{k}_nz",
            "Vertical standoff height of nozzle tip above the wafer in mm. Valid: >= 0.",
        )
    edited = replace(
        item,
        max_nozzle_speed_mms=max_nozzle_speed_mms,
        transition_arm_speed_ratio=transition_arm_speed_ratio,
        arm_change_pause_s=arm_change_pause_s,
        center_pause_s=center_pause_s,
        nozzle_radius_mm=nozzle_radius_mm,
        nozzle_z_height_mm=nozzle_z_height_mm,
    )
    draft_key = f"_ps_tool_arms_draft_{k}"
    state = st.session_state
    source_arms = state.get(draft_key)
    if not isinstance(source_arms, dict) or not source_arms:
        source_arms = dict(edited.arms)
    arms: dict[int, DispenseArm] = {}
    _ARM_PT_HELP = {
        "pivot_mm": "Chamber (X, Y) coordinates of the arm pivot axis in mm. Valid: finite real numbers.",
        "home_mm": "Chamber (X, Y) coordinates of the arm home/park position in mm. Valid: finite real numbers.",
        "p_start_mm": "Chamber (X, Y) coordinates of the sweep arc start (-100%) in mm. Valid: finite real numbers.",
        "p_end_mm": "Chamber (X, Y) coordinates of the sweep arc end (+100%) in mm. Valid: finite real numbers.",
    }
    can_delete_arm = len(source_arms) > 1
    for arm_id, arm in sorted(source_arms.items()):
        with st.expander(f"Arm Geometry (Arm {arm_id})"):
            ca, _, c_del = st.columns([2, 2, 1])
            with ca:
                length = _num(
                    st, "arm_length_mm", arm.arm_length_mm, f"{k}_a{arm_id}_len",
                    "Rigid arm radius from pivot to nozzle tip in mm. Valid: > 0.",
                )
            with c_del:
                if st.button(
                    "Delete Arm",
                    key=f"{k}_a{arm_id}_del",
                    disabled=not can_delete_arm,
                    use_container_width=True,
                ):
                    updated = remove_tool_arm(replace(edited, arms=source_arms), arm_id)
                    state[draft_key] = dict(updated.arms)
                    st.rerun()
            pts: dict[str, Any] = {}
            pt_fields = ("pivot_mm", "home_mm", "p_start_mm", "p_end_mm")
            for row_start in (0, 2):
                cols = st.columns(4)
                for pair_idx, fld in enumerate(pt_fields[row_start : row_start + 2]):
                    x0, y0 = getattr(arm, fld)
                    h_txt = _ARM_PT_HELP[fld]
                    with cols[pair_idx * 2]:
                        x = _num(st, f"{fld} x", x0, f"{k}_a{arm_id}_{fld}_x", h_txt)
                    with cols[pair_idx * 2 + 1]:
                        y = _num(st, f"{fld} y", y0, f"{k}_a{arm_id}_{fld}_y", h_txt)
                    pts[fld] = (x, y)
            has_side = bool(
                st.checkbox(
                    "Has Side Nozzle",
                    value=arm.has_side_nozzle,
                    key=f"{k}_a{arm_id}_has_side",
                    help="Enable optional secondary side-nozzle arm branching off the main dispense arm.",
                )
            )
            updated_arm = replace(arm, arm_length_mm=length, **pts)
            if has_side:
                cs1, cs2, cs3 = st.columns(3)
                with cs1:
                    s_len = _num(
                        st,
                        "side_arm_length_mm",
                        arm.side_arm_length_mm
                        if arm.side_arm_length_mm is not None
                        else DEFAULT_SIDE_NOZZLE_LENGTH_MM,
                        f"{k}_a{arm_id}_side_len",
                        "Length of the secondary side arm from branch point to side nozzle tip (mm). Valid: > 0.",
                    )
                with cs2:
                    s_off = _num(
                        st,
                        "side_arm_angle_offset_deg",
                        arm.side_arm_angle_offset_deg
                        if arm.side_arm_angle_offset_deg is not None
                        else DEFAULT_SIDE_NOZZLE_ANGLE_OFFSET_DEG,
                        f"{k}_a{arm_id}_side_off",
                        "Angle offset of the side arm relative to the main arm direction (degrees).",
                    )
                with cs3:
                    s_br = _num(
                        st,
                        "side_arm_branch_dist_mm",
                        arm.side_arm_branch_dist_mm
                        if arm.side_arm_branch_dist_mm is not None
                        else min(DEFAULT_SIDE_NOZZLE_BRANCH_DIST_MM, length),
                        f"{k}_a{arm_id}_side_br",
                        "Distance from the main arm pivot to the side arm branch point (mm). Valid: [0, arm_length_mm].",
                    )
                updated_arm = set_arm_side_nozzle(
                    updated_arm,
                    True,
                    length_mm=s_len,
                    angle_offset_deg=s_off,
                    branch_dist_mm=s_br,
                )
            else:
                updated_arm = set_arm_side_nozzle(updated_arm, False)
            arms[arm_id] = updated_arm
    if st.button("+ Add Arm", key=f"{k}_add_arm"):
        updated = add_tool_arm(replace(edited, arms=arms))
        state[draft_key] = dict(updated.arms)
        st.rerun()
    return replace(edited, arms=arms)


def _edit_environment(st: Any, item: EnvironmentProperties, k: str) -> EnvironmentProperties:
    c1, c2, c3 = st.columns(3)
    with c1:
        ambient_temp_c = _num(
            st, "ambient_temp_c", item.ambient_temp_c, f"{k}_ta",
            "Chamber ambient gas temperature in °C. Valid: > -273.15.",
        )
    with c2:
        relative_humidity_pct = _num(
            st, "relative_humidity_pct", item.relative_humidity_pct, f"{k}_rh",
            "Chamber relative humidity in % (scales aqueous evaporation). Valid: [0, 100].",
        )
    with c3:
        exhaust_airflow_m_s = _num(
            st, "exhaust_airflow_m_s", item.exhaust_airflow_m_s, f"{k}_air",
            "Chamber exhaust/downward airflow velocity in m/s. Valid: >= 0.",
        )
    return replace(
        item,
        ambient_temp_c=ambient_temp_c,
        relative_humidity_pct=relative_humidity_pct,
        exhaust_airflow_m_s=exhaust_airflow_m_s,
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
    pending_sel_key = f"_ps_pending_sel_{category}"
    pending_confirm_key = f"_ps_pending_confirm_{category}"
    flash_key = f"_ps_flash_{category}"

    names = library.list_preset_names(category)
    if pending_sel_key in state:
        pending_name = state.pop(pending_sel_key)
        if pending_name in names:
            state[sel_key] = pending_name
    if pending_confirm_key in state:
        state[f"ps_confirm_{category}"] = bool(state.pop(pending_confirm_key))

    if state.get(sel_key) not in names:
        state[sel_key] = names[0]

    c_sel, c_name = st.columns(2)
    with c_sel:
        name = st.selectbox(
            "Preset",
            names,
            key=sel_key,
            help="Select a saved preset in this category to inspect, edit, or duplicate.",
        )
    base = library.get_preset(category, name)
    k = f"ps_{category}_{name}"
    with c_name:
        new_name = st.text_input(
            "Name",
            value=base.name,
            key=f"{k}_name",
            help="Preset name (must be non-empty and unique within this category when saving).",
        )

    if flash_key in state:
        st.success(state.pop(flash_key))

    try:
        edited = replace(_EDITORS[category](st, base, k), name=new_name)
    except ValueError as exc:
        st.error(str(exc))
        edited = None

    dirty_map = state.setdefault("ps_dirty_categories", {})
    dirty_map[category] = edited is None or edited != base

    if edited is not None:
        readouts = derive_readouts(category, edited)
        if readouts:
            cols = st.columns(len(readouts))
            for col, (key, val) in zip(cols, readouts.items()):
                label, fmt, help_txt = _READOUT_LABELS[key]
                col.metric(label, fmt.format(val * _READOUT_SCALE.get(key, 1.0)), help=help_txt)

    def _apply_action_result(res: ActionResult, *, reset_confirm: bool = False) -> None:
        if res.ok:
            if category == "tool":
                state.pop(f"_ps_tool_arms_draft_{k}", None)
            if res.active_name is not None:
                state[pending_sel_key] = res.active_name
            if reset_confirm:
                state[pending_confirm_key] = False
            dirty_map[category] = False
            state[flash_key] = res.message
            st.rerun()
        else:
            st.error(res.message)

    c_new, c_save, c_del, _spacer = st.columns([1, 1, 1, 3])
    if c_new.button("+ New", key=f"{k}_btn_new", use_container_width=True):
        _apply_action_result(new_preset(library, category, base_name=name, item=edited))
    if c_save.button("Save", key=f"{k}_btn_save", disabled=edited is None, use_container_width=True):
        assert edited is not None
        res = save_preset(library, category, edited, auto_rename=True)
        if res.ok and res.active_name is not None:
            saved_item = library.get_preset(category, res.active_name)
            cur_active = state.get(_ACTIVE_KEYS[category])
            if cur_active is None or getattr(cur_active, "name", None) in (name, res.active_name):
                apply_active_selection(state, category, saved_item)
        _apply_action_result(res)
    if c_del.button("Delete", key=f"{k}_btn_del", use_container_width=True):
        _apply_action_result(delete_preset(library, category, name))

    c_chk, c_rst, _rst_spacer = st.columns([1.2, 1.8, 3])
    confirm = c_chk.checkbox(
        "Confirm reset",
        key=f"ps_confirm_{category}",
        help="Check to confirm restoring this category to its built-in default presets.",
    )
    if c_rst.button("Reset to Original Presets", key=f"ps_reset_{category}", use_container_width=True):
        _apply_action_result(reset_category(library, category, confirmed=confirm), reset_confirm=True)


def _render_import_export(st: Any, library: PresetLibrary) -> None:
    state = st.session_state
    st.markdown(
        """
        <style>
        .st-key-ps_import_export [data-testid="stExpander"] summary {
            padding-top: 0.35rem !important;
            padding-bottom: 0.35rem !important;
        }
        .st-key-ps_import_file [data-testid="stFileUploaderDropzoneInstructions"] {
            display: none !important;
        }
        .st-key-ps_import_file [data-testid="stFileUploaderDropzone"] {
            padding: 0.25rem 0.5rem !important;
            min-height: 2.5rem !important;
        }
        .st-key-ps_import_file [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p {
            font-size: 0 !important;
            line-height: 0 !important;
        }
        .st-key-ps_import_file [data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"] p::after {
            content: "Import";
            font-size: 0.875rem;
            line-height: 1.4;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    def _run_replace_import(payload: str, filename: str) -> None:
        try:
            library.import_library_json(payload, mode="replace")
        except ValueError as exc:
            st.error(str(exc))
            return
        state.pop("ps_pending_import", None)
        state["ps_dirty_categories"] = {}
        state["_ps_import_flash"] = f"Imported {filename} (replace)"
        st.rerun()

    with st.container(key="ps_import_export"):
        with st.expander("Export / Import Preset Library (JSON)", expanded=False):
            if "_ps_import_flash" in state:
                st.success(state.pop("_ps_import_flash"))

            col_up, col_apply = st.columns([2.2, 1.0], gap="small", vertical_alignment="bottom")
            with col_up:
                upload = st.file_uploader(
                    "Import Preset Library",
                    type=["json"],
                    key="ps_import_file",
                )
            with col_apply:
                if upload is not None and st.button(
                    "Apply", key="ps_import_btn", use_container_width=True
                ):
                    try:
                        payload = upload.getvalue().decode("utf-8")
                    except UnicodeDecodeError as exc:
                        st.error(str(exc))
                    else:
                        dirty_map = state.get("ps_dirty_categories", {})
                        dirty_labels = [
                            _TAB_LABELS[c] for c in _TAB_LABELS if dirty_map.get(c, False)
                        ]
                        if dirty_labels:
                            state["ps_pending_import"] = {
                                "payload": payload,
                                "filename": upload.name,
                                "dirty": dirty_labels,
                            }
                        else:
                            _run_replace_import(payload, upload.name)

            pending = state.get("ps_pending_import")
            if isinstance(pending, dict):
                dirty_str = ", ".join(pending.get("dirty", ()))
                st.warning(
                    f"Unsaved changes detected in: {dirty_str}. "
                    "Importing will replace the entire preset library. "
                    "Do you want to export/save your current library first?"
                )
                c_exp_cur, c_proc, c_cancel = st.columns(3, gap="small")
                with c_exp_cur:
                    st.download_button(
                        "Export Current Library",
                        data=library.export_library_json(),
                        file_name="presets_backup.json",
                        mime="application/json",
                        key="ps_export_backup",
                        use_container_width=True,
                    )
                with c_proc:
                    if st.button(
                        "Replace Anyway", key="ps_import_confirm_replace", use_container_width=True
                    ):
                        _run_replace_import(pending["payload"], pending["filename"])
                with c_cancel:
                    if st.button("Cancel", key="ps_import_cancel", use_container_width=True):
                        state.pop("ps_pending_import", None)
                        st.rerun()

            col_exp_name, col_exp_btn = st.columns(
                [2.2, 1.0], gap="small", vertical_alignment="bottom"
            )
            with col_exp_name:
                export_name = st.text_input(
                    "Export Preset Library",
                    value="",
                    placeholder="Enter preset library name...",
                    key="ps_export_name",
                )
            clean_export = export_name.strip()
            file_name = (
                f"{clean_export if clean_export.endswith('.json') else clean_export + '.json'}"
                if clean_export
                else "presets.json"
            )
            with col_exp_btn:
                st.download_button(
                    "Export",
                    data=library.export_library_json(),
                    file_name=file_name,
                    mime="application/json",
                    key="ps_export",
                    use_container_width=True,
                )


def render_physics_setup_page(st: Any) -> None:
    """Render the Physics Setup page (import/export + 4 preset tabs)."""
    st.header("Physics Setup")
    if "preset_library" not in st.session_state:
        st.session_state.preset_library = PresetLibrary()
    library: PresetLibrary = st.session_state.preset_library
    _render_import_export(st, library)
    tabs = st.tabs([_TAB_LABELS[c] for c in _TAB_LABELS])
    for tab, category in zip(tabs, _TAB_LABELS):
        with tab:
            _render_category_tab(st, library, category)
