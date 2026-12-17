"""Legacy v1 (.txt / .csv / POR.txt) recipe importer and v2 JSON serialization."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal

from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    DispenseArm,
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SolventType,
    SpinMode,
    SpinParams,
    Step,
    WaferGeometry,
)
from eos_sim.core.units import SpinDirection

_FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "big5")

# Mapping from v1 [PHYSICS_SYSTEM] / [TUNING_PARAMETERS] keys to (SimConfig field, transform).
_LEGACY_CONFIG_KEY_MAP: dict[str, tuple[str, Callable[[float], float | int]]] = {
    "REPORT_INTERVAL_MM": ("report_interval_mm", float),
    "REPORT_LOG_INTERVAL": ("report_log_interval_s", float),
    "GRID_SIZE": ("nozzle_impact_radius_mm", float),
    "PHYSICS_RPM_EVAP_COEFF": ("rpm_evap_coeff", float),
    "ETCHING_GLOBAL_SCALE": ("etching_global_scale", float),
    "ETCHING_TAU": ("etching_tau_s", float),
    "ETCHING_SATURATION_THICKNESS": ("etching_saturation_thickness_um", lambda v: v * 1000.0),
    "ETCHING_IMPINGEMENT_BONUS": ("etching_impingement_bonus", float),
    "ETCHING_SHEAR_COEFF": ("etching_shear_coeff", float),
    "PRE_ALPHA": ("pre_alpha", float),
    "PRE_BETA": ("pre_beta", float),
    "PRE_DEFECT_COUNT": ("pre_defect_count", lambda v: round(v)),
    "PRE_REDEP_COEFF": ("pre_redep_coeff", float),
    "CHARGING_EFFICIENCY": ("charging_efficiency", lambda v: abs(float(v))),
    "SURFACE_DIFFUSION_COEFF": ("surface_diffusion_coeff", float),
    "DIFFUSION_STABILITY_LIMIT": ("charging_diffusion_stability_limit", float),
}


@dataclass(frozen=True)
class LoadedRecipeBundle:
    """Complete simulation inputs extracted from a v1 legacy file or v2 JSON file."""

    recipe: Recipe
    machine_config: MachineConfig
    sim_config: SimConfig
    wafer: WaferGeometry = field(default_factory=WaferGeometry)
    environment: EnvironmentProperties = field(default_factory=EnvironmentProperties.cleanroom_air)


RecipeBundle = LoadedRecipeBundle


def _read_text_with_fallback(filepath: Path) -> str:
    raw_bytes = filepath.read_bytes()
    for enc in _FALLBACK_ENCODINGS:
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(
        "utf-8",
        raw_bytes,
        0,
        len(raw_bytes),
        f"Failed to decode {filepath} with any of {_FALLBACK_ENCODINGS}",
    )


def _parse_arm_id(raw_value: str) -> int:
    text = raw_value.strip()
    lowered = text.lower()
    if lowered in ("none", "", "0", "dry"):
        return 0
    if lowered.startswith("arm"):
        suffix = lowered.replace("arm", "", 1).strip()
        return int(suffix)
    return int(text)


def _detect_format(
    text: str,
    format_hint: Literal["auto", "csv", "txt"],
    fallback_fmt: Literal["csv", "txt"] = "txt",
) -> Literal["csv", "txt"]:
    if format_hint != "auto":
        return format_hint
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("["):
            continue
        if "=" in stripped:
            return "txt"
        if "," in stripped:
            return "csv"
    return fallback_fmt


def _iter_legacy_kv_rows(
    text: str, fmt: Literal["csv", "txt"]
) -> list[tuple[str | None, str, str]]:
    """Return list of (section_name, key, value) from legacy CSV or INI-style TXT text."""
    records: list[tuple[str | None, str, str]] = []
    current_section: str | None = None

    if fmt == "csv":
        reader = csv.reader(io.StringIO(text))
        for raw_row in reader:
            row = [col.strip() for col in raw_row if col.strip() != ""]
            if not row:
                continue
            first = row[0]
            if first.startswith("[") and first.endswith("]"):
                current_section = first[1:-1].strip()
                records.append((current_section, "__SECTION__", ""))
                continue
            if len(row) >= 2:
                records.append((current_section, first, row[1]))
    else:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current_section = line[1:-1].strip()
                records.append((current_section, "__SECTION__", ""))
                continue
            if "=" not in line:
                continue
            key, value = (part.strip() for part in line.split("=", 1))
            records.append((current_section, key, value))

    return records


def _parse_bool(raw_value: Any, default: bool = False) -> bool:
    if isinstance(raw_value, bool):
        return raw_value
    if raw_value is None:
        return default
    text = str(raw_value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return default


def _machine_from_legacy_speed(merged_params: dict[str, str]) -> MachineConfig:
    if "MAX_NOZZLE_SPEED_MMS" not in merged_params:
        return MachineConfig.eos()
    speed = float(merged_params["MAX_NOZZLE_SPEED_MMS"])
    if math.isclose(speed, 250.0, abs_tol=0.5):
        return MachineConfig.eos()
    if math.isclose(speed, 366.0, abs_tol=0.5):
        return MachineConfig.dns()
    return MachineConfig.eos().with_max_nozzle_speed(speed, name="Custom")


def _wafer_from_legacy(wafer_params: dict[str, str]) -> WaferGeometry:
    if not wafer_params:
        return WaferGeometry()
    defaults = WaferGeometry()
    return WaferGeometry(
        name=wafer_params.get("name", defaults.name),
        diameter_mm=float(wafer_params.get("diameter_mm", defaults.diameter_mm)),
        edge_exclusion_mm=float(wafer_params.get("edge_exclusion_mm", defaults.edge_exclusion_mm)),
        notch_depth_mm=float(wafer_params.get("notch_depth_mm", defaults.notch_depth_mm)),
        notch_half_width_mm=float(
            wafer_params.get("notch_half_width_mm", defaults.notch_half_width_mm)
        ),
        contact_angle_deg=float(wafer_params.get("contact_angle_deg", defaults.contact_angle_deg)),
        oxide_thickness_nm=float(
            wafer_params.get("oxide_thickness_nm", defaults.oxide_thickness_nm)
        ),
        oxide_rel_permittivity=float(
            wafer_params.get("oxide_rel_permittivity", defaults.oxide_rel_permittivity)
        ),
        surface_charge_polarity=float(
            wafer_params.get("surface_charge_polarity", defaults.surface_charge_polarity)
        ),
    )


def _environment_from_legacy(env_params: dict[str, str]) -> EnvironmentProperties:
    if not env_params:
        return EnvironmentProperties.cleanroom_air()
    defaults = EnvironmentProperties.cleanroom_air()
    return EnvironmentProperties(
        name=env_params.get("name", defaults.name),
        ambient_temp_c=float(env_params.get("ambient_temp_c", defaults.ambient_temp_c)),
        relative_humidity_pct=float(
            env_params.get("relative_humidity_pct", defaults.relative_humidity_pct)
        ),
        exhaust_airflow_m_s=float(
            env_params.get("exhaust_airflow_m_s", defaults.exhaust_airflow_m_s)
        ),
    )


def _parse_legacy_float(params: dict[str, str], key: str, default: float) -> float:
    if key not in params:
        return default
    try:
        return float(params[key])
    except (TypeError, ValueError):
        return default


def _tool_from_legacy(
    tool_params: dict[str, str],
    merged_params: dict[str, str],
    wafer: WaferGeometry,
) -> MachineConfig:
    if not tool_params:
        machine = _machine_from_legacy_speed(merged_params)
        speed_ratio = _parse_legacy_float(
            merged_params, "TRANSITION_ARM_SPEED_RATIO", machine.transition_arm_speed_ratio
        )
        arm_pause = _parse_legacy_float(
            merged_params, "ARM_CHANGE_PAUSE_TIME", machine.arm_change_pause_s
        )
        center_pause = _parse_legacy_float(
            merged_params, "CENTER_PAUSE_TIME", machine.center_pause_s
        )
        if (
            wafer != machine.wafer
            or not math.isclose(speed_ratio, machine.transition_arm_speed_ratio)
            or not math.isclose(arm_pause, machine.arm_change_pause_s)
            or not math.isclose(center_pause, machine.center_pause_s)
        ):
            return MachineConfig(
                name=machine.name,
                max_nozzle_speed_mms=machine.max_nozzle_speed_mms,
                wafer=wafer,
                arms=machine.arms,
                nozzle_radius_mm=machine.nozzle_radius_mm,
                nozzle_z_height_mm=machine.nozzle_z_height_mm,
                transition_arm_speed_ratio=speed_ratio,
                arm_change_pause_s=arm_pause,
                center_pause_s=center_pause,
            )
        return machine

    defaults = MachineConfig.eos()
    arms: dict[int, DispenseArm] = {}
    for arm_id, default_arm in defaults.arms.items():
        prefix = f"arm_{arm_id}_"
        if any(k.startswith(prefix) for k in tool_params):
            arms[arm_id] = DispenseArm(
                arm_id=arm_id,
                pivot_mm=(
                    float(tool_params.get(f"{prefix}pivot_x", default_arm.pivot_mm[0])),
                    float(tool_params.get(f"{prefix}pivot_y", default_arm.pivot_mm[1])),
                ),
                home_mm=(
                    float(tool_params.get(f"{prefix}home_x", default_arm.home_mm[0])),
                    float(tool_params.get(f"{prefix}home_y", default_arm.home_mm[1])),
                ),
                arm_length_mm=float(
                    tool_params.get(f"{prefix}length_mm", default_arm.arm_length_mm)
                ),
                p_start_mm=(
                    float(tool_params.get(f"{prefix}p_start_x", default_arm.p_start_mm[0])),
                    float(tool_params.get(f"{prefix}p_start_y", default_arm.p_start_mm[1])),
                ),
                p_end_mm=(
                    float(tool_params.get(f"{prefix}p_end_x", default_arm.p_end_mm[0])),
                    float(tool_params.get(f"{prefix}p_end_y", default_arm.p_end_mm[1])),
                ),
            )
        else:
            arms[arm_id] = default_arm

    return MachineConfig(
        name=tool_params.get("name", defaults.name),
        max_nozzle_speed_mms=float(
            tool_params.get("max_nozzle_speed_mms", defaults.max_nozzle_speed_mms)
        ),
        wafer=wafer,
        arms=arms,
        nozzle_radius_mm=float(tool_params.get("nozzle_radius_mm", defaults.nozzle_radius_mm)),
        nozzle_z_height_mm=float(
            tool_params.get("nozzle_z_height_mm", defaults.nozzle_z_height_mm)
        ),
        transition_arm_speed_ratio=float(
            tool_params.get("transition_arm_speed_ratio", defaults.transition_arm_speed_ratio)
        ),
        arm_change_pause_s=float(
            tool_params.get("arm_change_pause_s", defaults.arm_change_pause_s)
        ),
        center_pause_s=float(tool_params.get("center_pause_s", defaults.center_pause_s)),
    )


def _sim_config_from_legacy(merged_params: dict[str, str]) -> SimConfig:
    config_kwargs: dict[str, Any] = {}
    for legacy_key, value_str in merged_params.items():
        mapping = _LEGACY_CONFIG_KEY_MAP.get(legacy_key)
        if mapping is None:
            continue
        field_name, converter = mapping
        try:
            config_kwargs[field_name] = converter(float(value_str))
        except ValueError:
            continue
    return SimConfig.from_dict(config_kwargs)


def _base_fluid_from_legacy(
    global_params: dict[str, str], merged_params: dict[str, str]
) -> FluidProperties:
    mode = global_params.get("water_setting_mode", "Auto").strip().lower()
    etch_activity = (
        float(merged_params["FLUID_ETCH_ACTIVITY"])
        if "FLUID_ETCH_ACTIVITY" in merged_params
        else 1.0
    )
    if mode == "manual":
        fluid = FluidProperties(
            name="Custom",
            viscosity_mpa_s=float(global_params.get("viscosity", 1.0)),
            surface_tension_mn_m=float(global_params.get("surface_tension", 72.8)),
            evaporation_rate_um_s=float(global_params.get("evaporation_rate", 0.0)),
            etch_activity=etch_activity,
        )
    else:
        fluid = FluidProperties.diw()
        fluid.etch_activity = etch_activity

    if "FLUID_CONDUCTIVITY" in merged_params:
        fluid.conductivity_s_m = float(merged_params["FLUID_CONDUCTIVITY"])
    if "FLUID_RELATIVE_PERMITTIVITY" in merged_params:
        fluid.relative_permittivity = float(merged_params["FLUID_RELATIVE_PERMITTIVITY"])
    return fluid


def _process_fluid_from_legacy(
    proc_dict: dict[str, Any], base_fluid: FluidProperties
) -> FluidProperties:
    if not any(k.startswith("fluid_") for k in proc_dict):
        return base_fluid.copy()

    raw_solvent = str(proc_dict.get("fluid_solvent_type", base_fluid.solvent_type)).strip().lower()
    if raw_solvent not in ("aqueous", "organic"):
        raise ValueError(f"solvent_type must be 'aqueous' or 'organic', got {raw_solvent!r}")
    solvent: SolventType = "organic" if raw_solvent == "organic" else "aqueous"

    return FluidProperties(
        name=str(proc_dict.get("fluid_name", base_fluid.name)),
        density_kg_m3=float(proc_dict.get("fluid_density_kg_m3", base_fluid.density_kg_m3)),
        viscosity_mpa_s=float(
            proc_dict.get("fluid_viscosity_mpa_s", base_fluid.viscosity_mpa_s)
        ),
        surface_tension_mn_m=float(
            proc_dict.get("fluid_surface_tension_mn_m", base_fluid.surface_tension_mn_m)
        ),
        evaporation_rate_um_s=float(
            proc_dict.get("fluid_evaporation_rate_um_s", base_fluid.evaporation_rate_um_s)
        ),
        conductivity_s_m=float(
            proc_dict.get("fluid_conductivity_s_m", base_fluid.conductivity_s_m)
        ),
        relative_permittivity=float(
            proc_dict.get("fluid_relative_permittivity", base_fluid.relative_permittivity)
        ),
        temperature_c=float(proc_dict.get("fluid_temperature_c", base_fluid.temperature_c)),
        solvent_type=solvent,
        auto_temp_scaling=_parse_bool(
            proc_dict.get("fluid_auto_temp_scaling"), default=base_fluid.auto_temp_scaling
        ),
        etch_activity=float(proc_dict.get("fluid_etch_activity", base_fluid.etch_activity)),
    )


def _build_legacy_process(
    proc_dict: dict[str, Any],
    arm_flow_fallbacks: dict[int, float],
    base_fluid: FluidProperties,
) -> Process:
    arm_id = _parse_arm_id(str(proc_dict.get("dispense_arm", "Arm 1")))
    if "flow_rate" in proc_dict:
        flow_rate = float(proc_dict["flow_rate"])
    elif arm_id == 0:
        flow_rate = 0.0
    else:
        flow_rate = arm_flow_fallbacks.get(arm_id, 500.0)

    total_duration = float(proc_dict.get("total_duration", 10.0))
    start_from_center = str(proc_dict.get("start_from_center", "False")).strip().lower() == "true"

    raw_spin_mode = str(proc_dict.get("spin_mode", "Simple")).strip()
    spin_mode: SpinMode = "Speed Ramp" if raw_spin_mode == "Speed Ramp" else "Simple"
    if spin_mode == "Simple":
        spin_params = SpinParams(mode="Simple", rpm=float(proc_dict.get("simple_rpm", 200.0)))
    else:
        spin_params = SpinParams(
            mode="Speed Ramp",
            start_rpm=float(proc_dict.get("start_rpm", 0.0)),
            end_rpm=float(proc_dict.get("end_rpm", 200.0)),
        )

    steps: list[Step] = []
    if arm_id != 0:
        steps_data: dict[int, dict[str, str]] = proc_dict.get("steps_data", {})
        num_steps = int(proc_dict.get("steps", len(steps_data)))
        for idx in range(1, num_steps + 1):
            step_raw = steps_data.get(idx, {})
            pos = float(step_raw.get("pos", 0.0))
            speed = float(step_raw.get("speed", 0.0))
            steps.append(Step(pos=pos, speed=speed))

    return Process(
        arm_id=arm_id,
        flow_rate_ml_min=flow_rate,
        total_duration_s=total_duration,
        spin_params=spin_params,
        start_from_center=start_from_center,
        steps=steps,
        fluid=_process_fluid_from_legacy(proc_dict, base_fluid),
    )


def parse_legacy_recipe_text(
    text: str,
    format_hint: Literal["auto", "csv", "txt"] = "auto",
    name: str = "Untitled",
    fallback_fmt: Literal["csv", "txt"] = "txt",
) -> LoadedRecipeBundle:
    """Parse a v1 .txt / .csv recipe string into v2 Recipe, MachineConfig, and SimConfig."""
    fmt = _detect_format(text, format_hint, fallback_fmt=fallback_fmt)
    records = _iter_legacy_kv_rows(text, fmt)

    global_params: dict[str, str] = {}
    physics_params: dict[str, str] = {}
    tuning_params_raw: dict[str, str] = {}
    wafer_params: dict[str, str] = {}
    env_params: dict[str, str] = {}
    tool_params: dict[str, str] = {}
    arm_flow_fallbacks: dict[int, float] = {}
    raw_processes: list[dict[str, Any]] = []
    current_proc: dict[str, Any] | None = None
    current_section: str | None = None

    for section, key, value in records:
        if key == "__SECTION__":
            current_section = section
            if section is not None and section.startswith("PROCESS_"):
                current_proc = {"steps_data": {}}
                raw_processes.append(current_proc)
            else:
                current_proc = None
            continue

        if section == "TUNING_PARAMETERS":
            tuning_params_raw[key] = value
        elif current_proc is not None:
            if key.startswith("step_"):
                parts = key.split("_")
                if len(parts) >= 3:
                    step_num = int(parts[1])
                    step_field = parts[2]
                    steps_map = current_proc["steps_data"]
                    if step_num not in steps_map:
                        steps_map[step_num] = {}
                    steps_map[step_num][step_field] = value
            else:
                current_proc[key] = value
        elif section == "PHYSICS_SYSTEM":
            physics_params[key] = value
        elif current_section == "WAFER":
            wafer_params[key] = value
        elif current_section == "ENVIRONMENT":
            env_params[key] = value
        elif current_section == "TOOL":
            tool_params[key] = value
        else:
            global_params[key] = value
            if key.startswith("flow_rate_arm_"):
                try:
                    arm_idx = int(key.split("_")[-1])
                    arm_flow_fallbacks[arm_idx] = float(value)
                except ValueError:
                    pass

    if not raw_processes:
        raise ValueError("No [PROCESS_*] sections found in legacy recipe.")

    raw_spin_dir = global_params.get("spin_direction", "ccw").strip().lower()
    spin_dir: SpinDirection = "cw" if raw_spin_dir == "cw" else "ccw"

    merged_params = {**global_params, **physics_params, **tuning_params_raw}
    wafer = _wafer_from_legacy(wafer_params)
    environment = _environment_from_legacy(env_params)
    machine_config = _tool_from_legacy(tool_params, merged_params, wafer)
    sim_config = _sim_config_from_legacy(merged_params)
    base_fluid = _base_fluid_from_legacy(global_params, merged_params)

    processes = [
        _build_legacy_process(proc_dict, arm_flow_fallbacks, base_fluid)
        for proc_dict in raw_processes
    ]
    recipe = Recipe(name=name, spin_dir=spin_dir, processes=processes)
    return LoadedRecipeBundle(
        recipe=recipe,
        machine_config=machine_config,
        sim_config=sim_config,
        wafer=wafer,
        environment=environment,
    )


def load_legacy_recipe(filepath: str | Path) -> LoadedRecipeBundle:
    """Load a v1 .txt or .csv recipe file (including POR.txt) into v2 domain models."""
    path = Path(filepath)
    text = _read_text_with_fallback(path)
    fallback: Literal["csv", "txt"] = "csv" if path.suffix.lower() == ".csv" else "txt"
    return parse_legacy_recipe_text(
        text, format_hint="auto", name=path.stem, fallback_fmt=fallback
    )


def save_machine_config_json(filepath: str | Path, machine_config: MachineConfig) -> Path:
    """Serialize a MachineConfig preset or custom hardware geometry as JSON."""
    path = Path(filepath)
    path.write_text(json.dumps(machine_config.to_dict(), indent=2), encoding="utf-8")
    return path


def load_machine_config_json(filepath: str | Path) -> MachineConfig:
    """Load a custom MachineConfig profile from JSON."""
    path = Path(filepath)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return MachineConfig.from_dict(payload)


def serialize_recipe_json(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> str:
    """Serialize a v2 Recipe (plus optional 4-domain snapshots and SimConfig) as JSON text."""
    machine = machine_config or MachineConfig.eos()
    active_wafer = wafer if wafer is not None else machine.wafer
    active_env = environment if environment is not None else EnvironmentProperties.cleanroom_air()
    payload: dict[str, Any] = {
        "schema_version": 2,
        "recipe": recipe.to_dict(),
        "machine_config": machine.to_dict(),
        "wafer": active_wafer.to_dict(),
        "environment": active_env.to_dict(),
        "sim_config": (sim_config or SimConfig()).to_dict(),
    }
    return json.dumps(payload, indent=2)


def save_recipe_json(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> Path:
    """Serialize a v2 Recipe (plus optional 4-domain snapshots and SimConfig) as JSON."""
    path = Path(filepath)
    path.write_text(
        serialize_recipe_json(
            recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            wafer=wafer,
            environment=environment,
        ),
        encoding="utf-8",
    )
    return path


def _build_legacy_recipe_rows(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> list[tuple[str, str | None]]:
    """Build ordered section/key-value rows for TXT and CSV recipe exports."""
    machine = machine_config or MachineConfig.eos()
    cfg = sim_config or SimConfig()
    active_wafer = wafer if wafer is not None else machine.wafer
    active_env = environment if environment is not None else EnvironmentProperties.cleanroom_air()
    base_fluid = recipe.processes[0].fluid if recipe.processes else FluidProperties.diw()

    rows: list[tuple[str, str | None]] = [
        ("[GLOBAL]", None),
        ("spin_direction", str(recipe.spin_dir)),
        ("water_setting_mode", "Manual"),
        ("viscosity", str(base_fluid.viscosity_mpa_s)),
        ("surface_tension", str(base_fluid.surface_tension_mn_m)),
        ("evaporation_rate", str(base_fluid.evaporation_rate_um_s)),
        ("", None),
        ("[WAFER]", None),
        ("name", active_wafer.name),
        ("diameter_mm", str(active_wafer.diameter_mm)),
        ("edge_exclusion_mm", str(active_wafer.edge_exclusion_mm)),
        ("notch_depth_mm", str(active_wafer.notch_depth_mm)),
        ("notch_half_width_mm", str(active_wafer.notch_half_width_mm)),
        ("contact_angle_deg", str(active_wafer.contact_angle_deg)),
        ("oxide_thickness_nm", str(active_wafer.oxide_thickness_nm)),
        ("oxide_rel_permittivity", str(active_wafer.oxide_rel_permittivity)),
        ("surface_charge_polarity", str(active_wafer.surface_charge_polarity)),
        ("", None),
        ("[ENVIRONMENT]", None),
        ("name", active_env.name),
        ("ambient_temp_c", str(active_env.ambient_temp_c)),
        ("relative_humidity_pct", str(active_env.relative_humidity_pct)),
        ("exhaust_airflow_m_s", str(active_env.exhaust_airflow_m_s)),
        ("", None),
        ("[TOOL]", None),
        ("name", machine.name),
        ("max_nozzle_speed_mms", str(machine.max_nozzle_speed_mms)),
        ("nozzle_radius_mm", str(machine.nozzle_radius_mm)),
        ("nozzle_z_height_mm", str(machine.nozzle_z_height_mm)),
        ("transition_arm_speed_ratio", str(machine.transition_arm_speed_ratio)),
        ("arm_change_pause_s", str(machine.arm_change_pause_s)),
        ("center_pause_s", str(machine.center_pause_s)),
    ]

    for arm_id in sorted(machine.arms):
        arm = machine.arms[arm_id]
        prefix = f"arm_{arm_id}_"
        rows.extend(
            [
                (f"{prefix}pivot_x", str(arm.pivot_mm[0])),
                (f"{prefix}pivot_y", str(arm.pivot_mm[1])),
                (f"{prefix}home_x", str(arm.home_mm[0])),
                (f"{prefix}home_y", str(arm.home_mm[1])),
                (f"{prefix}length_mm", str(arm.arm_length_mm)),
                (f"{prefix}p_start_x", str(arm.p_start_mm[0])),
                (f"{prefix}p_start_y", str(arm.p_start_mm[1])),
                (f"{prefix}p_end_x", str(arm.p_end_mm[0])),
                (f"{prefix}p_end_y", str(arm.p_end_mm[1])),
            ]
        )

    rows.extend(
        [
            ("", None),
            ("[PHYSICS_SYSTEM]", None),
            ("MAX_NOZZLE_SPEED_MMS", str(machine.max_nozzle_speed_mms)),
            ("FLUID_CONDUCTIVITY", str(base_fluid.conductivity_s_m)),
            ("FLUID_RELATIVE_PERMITTIVITY", str(base_fluid.relative_permittivity)),
            ("FLUID_ETCH_ACTIVITY", str(base_fluid.etch_activity)),
        ]
    )

    for legacy_key, (field_name, _) in _LEGACY_CONFIG_KEY_MAP.items():
        val = getattr(cfg, field_name)
        if legacy_key == "ETCHING_SATURATION_THICKNESS":
            formatted_val: Any = float(val) / 1000.0
        elif legacy_key == "PRE_DEFECT_COUNT":
            formatted_val = round(float(val))
        else:
            formatted_val = val
        rows.append((legacy_key, str(formatted_val)))

    for proc_idx, proc in enumerate(recipe.processes, start=1):
        arm_str = "None" if proc.arm_id == 0 else f"Arm {proc.arm_id}"
        rows.extend(
            [
                ("", None),
                (f"[PROCESS_{proc_idx}]", None),
                ("dispense_arm", arm_str),
                ("flow_rate", str(proc.flow_rate_ml_min)),
                ("total_duration", str(proc.total_duration_s)),
                ("start_from_center", str(proc.start_from_center)),
                ("spin_mode", proc.spin_params.mode),
            ]
        )
        if proc.spin_params.mode == "Speed Ramp":
            rows.append(("start_rpm", str(proc.spin_params.start_rpm)))
            rows.append(("end_rpm", str(proc.spin_params.end_rpm)))
        else:
            rows.append(("simple_rpm", str(proc.spin_params.rpm)))
        rows.extend(
            [
                ("fluid_name", proc.fluid.name),
                ("fluid_density_kg_m3", str(proc.fluid.density_kg_m3)),
                ("fluid_viscosity_mpa_s", str(proc.fluid.viscosity_mpa_s)),
                ("fluid_surface_tension_mn_m", str(proc.fluid.surface_tension_mn_m)),
                ("fluid_evaporation_rate_um_s", str(proc.fluid.evaporation_rate_um_s)),
                ("fluid_conductivity_s_m", str(proc.fluid.conductivity_s_m)),
                ("fluid_relative_permittivity", str(proc.fluid.relative_permittivity)),
                ("fluid_temperature_c", str(proc.fluid.temperature_c)),
                ("fluid_solvent_type", proc.fluid.solvent_type),
                ("fluid_auto_temp_scaling", str(proc.fluid.auto_temp_scaling)),
                ("fluid_etch_activity", str(proc.fluid.etch_activity)),
            ]
        )
        if proc.arm_id != 0:
            rows.append(("steps", str(len(proc.steps))))
            for step_idx, step in enumerate(proc.steps, start=1):
                rows.append((f"step_{step_idx}_pos", str(step.pos)))
                rows.append((f"step_{step_idx}_speed", str(step.speed)))

    return rows


def format_legacy_recipe_text(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> str:
    """Format a v2 Recipe, 4-domain snapshots, and SimConfig into INI-style .txt text."""
    rows = _build_legacy_recipe_rows(
        recipe,
        machine_config=machine_config,
        sim_config=sim_config,
        wafer=wafer,
        environment=environment,
    )
    lines = [key if value is None else f"{key} = {value}" for key, value in rows]
    return "\n".join(lines) + "\n"


def save_legacy_recipe_txt(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> Path:
    """Write a v2 Recipe (plus optional 4-domain snapshots and SimConfig) as a .txt file."""
    path = Path(filepath)
    path.write_text(
        format_legacy_recipe_text(
            recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            wafer=wafer,
            environment=environment,
        ),
        encoding="utf-8",
    )
    return path


def format_legacy_recipe_csv(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> str:
    """Format a v2 Recipe, 4-domain snapshots, and SimConfig into .csv text."""
    rows = _build_legacy_recipe_rows(
        recipe,
        machine_config=machine_config,
        sim_config=sim_config,
        wafer=wafer,
        environment=environment,
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for key, value in rows:
        if value is None:
            writer.writerow([key] if key else [])
        else:
            writer.writerow([key, value])
    return buf.getvalue()


def save_legacy_recipe_csv(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> Path:
    """Write a v2 Recipe (plus optional 4-domain snapshots and SimConfig) as a .csv file."""
    path = Path(filepath)
    path.write_text(
        format_legacy_recipe_csv(
            recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            wafer=wafer,
            environment=environment,
        ),
        encoding="utf-8",
    )
    return path


def _normalize_legacy_json_recipe(raw_recipe: dict[str, Any]) -> dict[str, Any]:
    recipe_data = dict(raw_recipe)
    raw_processes = recipe_data.get("processes", [])
    normalized_processes: list[Any] = []
    for proc in raw_processes:
        if not isinstance(proc, dict):
            normalized_processes.append(proc)
            continue
        proc_copy = dict(proc)
        raw_fluid = proc_copy.get("fluid")
        if isinstance(raw_fluid, dict):
            fluid_copy = dict(raw_fluid)
            if "etch_activity" not in fluid_copy:
                fluid_copy["etch_activity"] = 1.0
            proc_copy["fluid"] = fluid_copy
        elif raw_fluid is None:
            fluid_copy = FluidProperties.diw().to_dict()
            fluid_copy["etch_activity"] = 1.0
            proc_copy["fluid"] = fluid_copy
        normalized_processes.append(proc_copy)
    recipe_data["processes"] = normalized_processes
    return recipe_data


def parse_recipe_json_text(text: str) -> LoadedRecipeBundle:
    """Parse a v2 JSON recipe string into Recipe, 4-domain snapshots, and SimConfig."""
    payload = json.loads(text)
    recipe_dict = _normalize_legacy_json_recipe(payload["recipe"])
    machine_config = MachineConfig.from_dict(payload.get("machine_config", {}))
    wafer = (
        WaferGeometry.from_dict(payload["wafer"])
        if "wafer" in payload
        else machine_config.wafer
    )
    environment = (
        EnvironmentProperties.from_dict(payload["environment"])
        if "environment" in payload
        else EnvironmentProperties.cleanroom_air()
    )
    raw_sim_config = payload.get("sim_config", {})
    if isinstance(raw_sim_config, dict) and "charging_efficiency" in raw_sim_config:
        raw_sim_config = dict(raw_sim_config)
        raw_sim_config["charging_efficiency"] = abs(float(raw_sim_config["charging_efficiency"]))
    return LoadedRecipeBundle(
        recipe=Recipe.from_dict(recipe_dict),
        machine_config=machine_config,
        sim_config=SimConfig.from_dict(raw_sim_config if isinstance(raw_sim_config, dict) else {}),
        wafer=wafer,
        environment=environment,
    )


def load_recipe_json(filepath: str | Path) -> LoadedRecipeBundle:
    """Load a v2 JSON recipe bundle back into Recipe, MachineConfig, and SimConfig."""
    path = Path(filepath)
    return parse_recipe_json_text(path.read_text(encoding="utf-8-sig"))


def load_recipe_bundle(filepath: str | Path) -> LoadedRecipeBundle:
    """Load a v2 JSON or legacy v1 .txt/.csv recipe bundle from disk."""
    path = Path(filepath)
    if path.suffix.lower() == ".json":
        return load_recipe_json(path)
    return load_legacy_recipe(path)


def parse_recipe_bytes(filename: str, raw_bytes: bytes) -> LoadedRecipeBundle:
    """Parse in-memory uploaded v2 JSON or legacy .txt/.csv recipe bytes."""
    raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
    if filename.lower().endswith(".json"):
        return parse_recipe_json_text(raw_text)
    fmt_fallback: Literal["txt", "csv"] = "csv" if filename.lower().endswith(".csv") else "txt"
    return parse_legacy_recipe_text(
        raw_text,
        format_hint="auto",
        name=Path(filename).stem,
        fallback_fmt=fmt_fallback,
    )
