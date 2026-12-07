"""Legacy v1 (.txt / .csv / POR.txt) recipe importer and v2 JSON serialization."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal

from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinMode,
    SpinParams,
    Step,
)
from eos_sim.core.units import SpinDirection

_FALLBACK_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "big5")

# Mapping from v1 [PHYSICS_SYSTEM] / [TUNING_PARAMETERS] keys to (SimConfig field, transform).
_LEGACY_CONFIG_KEY_MAP: dict[str, tuple[str, Callable[[float], float | int]]] = {
    "TRANSITION_ARM_SPEED_RATIO": ("transition_arm_speed_ratio", float),
    "ARM_CHANGE_PAUSE_TIME": ("arm_change_pause_s", float),
    "CENTER_PAUSE_TIME": ("center_pause_s", float),
    "REPORT_INTERVAL_MM": ("report_interval_mm", float),
    "REPORT_LOG_INTERVAL": ("report_log_interval_s", float),
    "GRID_SIZE": ("nozzle_impact_radius_mm", float),
    "PHYSICS_RPM_EVAP_COEFF": ("rpm_evap_coeff", float),
    "ETCHING_GLOBAL_SCALE": ("etching_global_scale", float),
    "ETCHING_TAU": ("etching_tau_s", float),
    "ETCHING_SATURATION_THICKNESS": ("etching_saturation_thickness_um", lambda v: v * 1000.0),
    "ETCHING_BASE_SPIN_DECAY": ("etching_base_spin_decay_per_s", float),
    "ETCHING_IMPINGEMENT_BONUS": ("etching_impingement_bonus", float),
    "ETCHING_GEO_SMOOTHING": ("etching_geo_smoothing", float),
    "ETCHING_SATURATION_THRESHOLD": ("etching_saturation_threshold", float),
    "ETCHING_SHEAR_COEFF": ("etching_shear_coeff", float),
    "PRE_ALPHA": ("pre_alpha", float),
    "PRE_BETA": ("pre_beta", float),
    "PRE_GRID_SIZE": ("pre_grid_size_mm", float),
    "PRE_Q_REF": ("pre_q_ref_ml_min", float),
    "PRE_GAMMA_BASE": ("pre_gamma_base", float),
    "PRE_DEFECT_COUNT": ("pre_defect_count", lambda v: int(round(v))),
    "PRE_DEFECT_CALI": ("pre_defect_cali", float),
    "PRE_TRANS_SENSITIVITY": ("pre_trans_sensitivity", float),
    "PRE_REDEP_COEFF": ("pre_redep_coeff", float),
    "CHARGING_EFFICIENCY": ("charging_efficiency", float),
    "CHARGING_RPM_FACTOR": ("charging_rpm_factor", float),
    "SURFACE_DIFFUSION_COEFF": ("surface_diffusion_coeff", float),
    "DIFFUSION_STABILITY_LIMIT": ("charging_diffusion_stability_limit", float),
    "CHARGING_SPRAY_RADIUS": ("charging_spray_radius_mm", float),
    "CHARGING_BASE_SPIN_DECAY": ("charging_base_spin_decay_per_s", float),
    "KPFM_CAPACITANCE": ("kpfm_capacitance", float),
}


@dataclass(frozen=True)
class LoadedRecipeBundle:
    """Complete simulation inputs extracted from a v1 legacy file or v2 JSON file."""

    recipe: Recipe
    machine_config: MachineConfig
    sim_config: SimConfig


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


def _machine_from_legacy_speed(merged_params: dict[str, str]) -> MachineConfig:
    if "MAX_NOZZLE_SPEED_MMS" not in merged_params:
        return MachineConfig.eos()
    speed = float(merged_params["MAX_NOZZLE_SPEED_MMS"])
    if math.isclose(speed, 250.0, abs_tol=0.5):
        return MachineConfig.eos()
    if math.isclose(speed, 366.0, abs_tol=0.5):
        return MachineConfig.dns()
    return MachineConfig.eos().with_max_nozzle_speed(speed, name="Custom")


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
    return SimConfig(**config_kwargs)


def _base_fluid_from_legacy(
    global_params: dict[str, str], merged_params: dict[str, str]
) -> FluidProperties:
    mode = global_params.get("water_setting_mode", "Auto").strip().lower()
    if mode == "manual":
        fluid = FluidProperties(
            name="Custom",
            viscosity_mpa_s=float(global_params.get("viscosity", 1.0)),
            surface_tension_mn_m=float(global_params.get("surface_tension", 72.8)),
            evaporation_rate_um_s=float(global_params.get("evaporation_rate", 0.0)),
        )
    else:
        fluid = FluidProperties.diw()

    if "FLUID_CONDUCTIVITY" in merged_params:
        fluid.conductivity_s_m = float(merged_params["FLUID_CONDUCTIVITY"])
    if "FLUID_RELATIVE_PERMITTIVITY" in merged_params:
        fluid.relative_permittivity = float(merged_params["FLUID_RELATIVE_PERMITTIVITY"])
    return fluid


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
        fluid=base_fluid.copy(),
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
    arm_flow_fallbacks: dict[int, float] = {}
    raw_processes: list[dict[str, Any]] = []
    current_proc: dict[str, Any] | None = None

    for section, key, value in records:
        if key == "__SECTION__":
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
    machine_config = _machine_from_legacy_speed(merged_params)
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
) -> str:
    """Serialize a v2 Recipe (plus optional MachineConfig and SimConfig) as JSON text."""
    payload: dict[str, Any] = {
        "schema_version": 2,
        "recipe": recipe.to_dict(),
        "machine_config": (machine_config or MachineConfig.eos()).to_dict(),
        "sim_config": (sim_config or SimConfig()).to_dict(),
    }
    return json.dumps(payload, indent=2)


def save_recipe_json(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
) -> Path:
    """Serialize a v2 Recipe (plus optional MachineConfig and SimConfig) as JSON."""
    path = Path(filepath)
    path.write_text(
        serialize_recipe_json(recipe, machine_config=machine_config, sim_config=sim_config),
        encoding="utf-8",
    )
    return path


def format_legacy_recipe_text(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
) -> str:
    """Format a v2 Recipe, MachineConfig, and SimConfig into legacy INI-style .txt text."""
    machine = machine_config or MachineConfig.eos()
    cfg = sim_config or SimConfig()
    base_fluid = recipe.processes[0].fluid if recipe.processes else FluidProperties.diw()

    lines: list[str] = [
        "[GLOBAL]",
        f"spin_direction = {recipe.spin_dir}",
        "water_setting_mode = Manual",
        f"viscosity = {base_fluid.viscosity_mpa_s}",
        f"surface_tension = {base_fluid.surface_tension_mn_m}",
        f"evaporation_rate = {base_fluid.evaporation_rate_um_s}",
        "",
        "[PHYSICS_SYSTEM]",
        f"MAX_NOZZLE_SPEED_MMS = {machine.max_nozzle_speed_mms}",
        f"FLUID_CONDUCTIVITY = {base_fluid.conductivity_s_m}",
        f"FLUID_RELATIVE_PERMITTIVITY = {base_fluid.relative_permittivity}",
    ]

    for legacy_key, (field_name, _) in _LEGACY_CONFIG_KEY_MAP.items():
        val = getattr(cfg, field_name)
        if legacy_key == "ETCHING_SATURATION_THICKNESS":
            formatted_val: Any = float(val) / 1000.0
        elif legacy_key == "PRE_DEFECT_COUNT":
            formatted_val = int(round(float(val)))
        else:
            formatted_val = val
        lines.append(f"{legacy_key} = {formatted_val}")

    for proc_idx, proc in enumerate(recipe.processes, start=1):
        arm_str = "None" if proc.arm_id == 0 else f"Arm {proc.arm_id}"
        lines.extend(
            [
                "",
                f"[PROCESS_{proc_idx}]",
                f"dispense_arm = {arm_str}",
                f"flow_rate = {proc.flow_rate_ml_min}",
                f"total_duration = {proc.total_duration_s}",
                f"start_from_center = {proc.start_from_center}",
                f"spin_mode = {proc.spin_params.mode}",
            ]
        )
        if proc.spin_params.mode == "Speed Ramp":
            lines.append(f"start_rpm = {proc.spin_params.start_rpm}")
            lines.append(f"end_rpm = {proc.spin_params.end_rpm}")
        else:
            lines.append(f"simple_rpm = {proc.spin_params.rpm}")
        if proc.arm_id != 0:
            lines.append(f"steps = {len(proc.steps)}")
            for step_idx, step in enumerate(proc.steps, start=1):
                lines.append(f"step_{step_idx}_pos = {step.pos}")
                lines.append(f"step_{step_idx}_speed = {step.speed}")

    return "\n".join(lines) + "\n"


def save_legacy_recipe_txt(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
) -> Path:
    """Write a v2 Recipe (plus optional MachineConfig and SimConfig) as a legacy .txt file."""
    path = Path(filepath)
    path.write_text(
        format_legacy_recipe_text(recipe, machine_config=machine_config, sim_config=sim_config),
        encoding="utf-8",
    )
    return path


def parse_recipe_json_text(text: str) -> LoadedRecipeBundle:
    """Parse a v2 JSON recipe string into Recipe, MachineConfig, and SimConfig."""
    payload = json.loads(text)
    return LoadedRecipeBundle(
        recipe=Recipe.from_dict(payload["recipe"]),
        machine_config=MachineConfig.from_dict(payload.get("machine_config", {})),
        sim_config=SimConfig.from_dict(payload.get("sim_config", {})),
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
