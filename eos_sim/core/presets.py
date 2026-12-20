"""Immutable factory preset catalogs and file-backed PresetLibrary manager."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Literal

from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    WaferGeometry,
)

PresetCategory = Literal["wafer", "fluid", "tool", "environment"]
PresetItem = WaferGeometry | FluidProperties | MachineConfig | EnvironmentProperties
ImportMode = Literal["merge", "replace"]

PRESET_CATEGORIES: tuple[PresetCategory, ...] = ("wafer", "fluid", "tool", "environment")
PRESET_SCHEMA_VERSION: int = 1
DEFAULT_PRESETS_PATH: Path = Path.home() / ".eos_sim" / "presets.json"

DEFAULT_WAFER_PRESETS: MappingProxyType[str, WaferGeometry] = MappingProxyType(
    {
        "Bare Si (HF-last, 75°)": WaferGeometry(
            name="Bare Si (HF-last, 75°)",
            contact_angle_deg=75.0,
            oxide_thickness_nm=1.0,
            oxide_rel_permittivity=3.9,
            surface_charge_polarity=-0.5,
        ),
        "Hydrophilic Si (ChemOx, 10°)": WaferGeometry(
            name="Hydrophilic Si (ChemOx, 10°)",
            contact_angle_deg=10.0,
            oxide_thickness_nm=1.5,
            oxide_rel_permittivity=3.9,
            surface_charge_polarity=-0.8,
        ),
        "Thermal SiO2 / TEOS (100nm, 25°)": WaferGeometry(
            name="Thermal SiO2 / TEOS (100nm, 25°)",
            contact_angle_deg=25.0,
            oxide_thickness_nm=100.0,
            oxide_rel_permittivity=3.9,
            surface_charge_polarity=-1.0,
        ),
        "SiN (100nm, 45°)": WaferGeometry(
            name="SiN (100nm, 45°)",
            contact_angle_deg=45.0,
            oxide_thickness_nm=100.0,
            oxide_rel_permittivity=7.5,
            surface_charge_polarity=0.6,
        ),
    }
)

DEFAULT_FLUID_PRESETS: MappingProxyType[str, FluidProperties] = MappingProxyType(
    {
        "DIW": FluidProperties(
            name="DIW",
            temperature_c=23.0,
            solvent_type="aqueous",
            density_kg_m3=998.0,
            viscosity_mpa_s=0.93,
            surface_tension_mn_m=72.3,
            evaporation_rate_um_s=0.30,
            conductivity_s_m=5.5e-6,
            relative_permittivity=80.0,
            auto_temp_scaling=True,
            etch_activity=0.0,
            ph=7.0,
        ),
        "DI-NH3": FluidProperties(
            name="DI-NH3",
            temperature_c=23.0,
            solvent_type="aqueous",
            density_kg_m3=998.0,
            viscosity_mpa_s=0.93,
            surface_tension_mn_m=72.3,
            evaporation_rate_um_s=0.30,
            conductivity_s_m=1.0e-3,
            relative_permittivity=80.0,
            auto_temp_scaling=True,
            etch_activity=0.0,
            ph=9.5,
        ),
        "IPA": FluidProperties(
            name="IPA",
            temperature_c=23.0,
            solvent_type="organic",
            density_kg_m3=786.0,
            viscosity_mpa_s=2.20,
            surface_tension_mn_m=21.7,
            evaporation_rate_um_s=3.00,
            conductivity_s_m=6.0e-6,
            relative_permittivity=18.0,
            auto_temp_scaling=True,
            etch_activity=0.0,
            ph=7.0,
        ),
        "DHF (1:500)": FluidProperties(
            name="DHF (1:500)",
            temperature_c=23.0,
            solvent_type="aqueous",
            density_kg_m3=1000.0,
            viscosity_mpa_s=0.94,
            surface_tension_mn_m=72.2,
            evaporation_rate_um_s=0.30,
            conductivity_s_m=5.0e-3,
            relative_permittivity=80.0,
            auto_temp_scaling=True,
            etch_activity=1.0,
            ph=2.5,
        ),
        "SC1": FluidProperties(
            name="SC1",
            temperature_c=60.0,
            solvent_type="aqueous",
            density_kg_m3=995.0,
            viscosity_mpa_s=0.95,
            surface_tension_mn_m=70.0,
            evaporation_rate_um_s=0.30,
            conductivity_s_m=2.0e-2,
            relative_permittivity=78.0,
            auto_temp_scaling=True,
            etch_activity=0.4,
            ph=10.5,
        ),
        "SC2": FluidProperties(
            name="SC2",
            temperature_c=60.0,
            solvent_type="aqueous",
            density_kg_m3=1010.0,
            viscosity_mpa_s=0.98,
            surface_tension_mn_m=71.0,
            evaporation_rate_um_s=0.30,
            conductivity_s_m=1.0e-1,
            relative_permittivity=78.0,
            auto_temp_scaling=True,
            etch_activity=0.05,
            ph=1.5,
        ),
    }
)

DEFAULT_TOOL_PRESETS: MappingProxyType[str, MachineConfig] = MappingProxyType(
    {
        "EOS": MachineConfig.eos(),
        "DNS": MachineConfig.dns(),
        "TREOS": MachineConfig.treos(),
    }
)

DEFAULT_ENVIRONMENT_PRESETS: MappingProxyType[str, EnvironmentProperties] = MappingProxyType(
    {
        "Cleanroom Air": EnvironmentProperties.cleanroom_air(),
        "Dry N2 Purge": EnvironmentProperties.dry_n2_purge(),
        "High Humidity Rinse": EnvironmentProperties.high_humidity_rinse(),
    }
)

_CATEGORY_REGISTRY: dict[
    PresetCategory, tuple[type[PresetItem], MappingProxyType[str, Any]]
] = {
    "wafer": (WaferGeometry, DEFAULT_WAFER_PRESETS),
    "fluid": (FluidProperties, DEFAULT_FLUID_PRESETS),
    "tool": (MachineConfig, DEFAULT_TOOL_PRESETS),
    "environment": (EnvironmentProperties, DEFAULT_ENVIRONMENT_PRESETS),
}


def _validate_category(category: str) -> PresetCategory:
    if category not in _CATEGORY_REGISTRY:
        raise ValueError(
            f"Unknown preset category {category!r}; expected one of {PRESET_CATEGORIES}"
        )
    return category  # type: ignore[return-value]


def _clone_item(category: PresetCategory, item: PresetItem) -> PresetItem:
    model_cls, _ = _CATEGORY_REGISTRY[category]
    return model_cls.from_dict(item.to_dict())


def _seed_category_dict(category: PresetCategory) -> dict[str, PresetItem]:
    _, defaults = _CATEGORY_REGISTRY[category]
    return {name: _clone_item(category, item) for name, item in defaults.items()}


def _seed_all_categories() -> dict[PresetCategory, dict[str, PresetItem]]:
    return {cat: _seed_category_dict(cat) for cat in PRESET_CATEGORIES}


def _deserialize_category(
    category: PresetCategory, raw_mapping: Any
) -> dict[str, PresetItem]:
    if not isinstance(raw_mapping, dict) or not raw_mapping:
        raise ValueError(f"Category {category!r} must be a non-empty JSON object")
    model_cls, _ = _CATEGORY_REGISTRY[category]
    result: dict[str, PresetItem] = {}
    for key, raw_item in raw_mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Preset name in {category!r} must be a non-blank string")
        if not isinstance(raw_item, dict):
            raise ValueError(f"Preset {key!r} in {category!r} must be a JSON object")
        payload = dict(raw_item)
        payload.setdefault("name", key)
        item = model_cls.from_dict(payload)
        if item.name != key:
            item = replace(item, name=key)
        result[key] = item
    return result


def _serialize_store(store: dict[PresetCategory, dict[str, PresetItem]]) -> str:
    payload: dict[str, Any] = {"schema_version": PRESET_SCHEMA_VERSION}
    for cat in PRESET_CATEGORIES:
        payload[cat] = {name: item.to_dict() for name, item in store[cat].items()}
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _backup_corrupt_file(path: Path) -> Path:
    base = path.with_name(f"{path.name}.corrupt.bak")
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.corrupt.bak.{counter}")
        counter += 1
    os.replace(path, candidate)
    return candidate


class PresetLibrary:
    """File-backed manager for editable Wafer, Fluid, Tool, and Environment presets."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path: Path = (
            Path(path).expanduser() if path is not None else Path.home() / ".eos_sim" / "presets.json"
        )
        self.last_corrupt_backup: Path | None = None
        self._store: dict[PresetCategory, dict[str, PresetItem]] = {}
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if not self.path.exists():
            self._store = _seed_all_categories()
            self._persist()
            return

        try:
            raw_text = self.path.read_text(encoding="utf-8")
            raw_data = json.loads(raw_text)
            if not isinstance(raw_data, dict):
                raise ValueError("Preset library root must be a JSON object")

            loaded: dict[PresetCategory, dict[str, PresetItem]] = {}
            needs_persist = False
            for cat in PRESET_CATEGORIES:
                if cat in raw_data:
                    loaded[cat] = _deserialize_category(cat, raw_data[cat])
                else:
                    loaded[cat] = _seed_category_dict(cat)
                    needs_persist = True

            if "TREOS" not in loaded["tool"] and "TREOS" in DEFAULT_TOOL_PRESETS:
                loaded["tool"]["TREOS"] = _clone_item("tool", DEFAULT_TOOL_PRESETS["TREOS"])
                needs_persist = True

            self._store = loaded
            if needs_persist:
                self._persist()
        except Exception:
            self.last_corrupt_backup = _backup_corrupt_file(self.path)
            self._store = _seed_all_categories()
            self._persist()

    def _persist(self) -> None:
        _atomic_write_text(self.path, _serialize_store(self._store))

    def list_presets(self, category: PresetCategory) -> list[PresetItem]:
        cat = _validate_category(category)
        return [_clone_item(cat, item) for item in self._store[cat].values()]

    def list_preset_names(self, category: PresetCategory) -> list[str]:
        cat = _validate_category(category)
        return list(self._store[cat].keys())

    def get_preset(self, category: PresetCategory, name: str) -> PresetItem:
        cat = _validate_category(category)
        if name not in self._store[cat]:
            raise KeyError(f"Preset {name!r} not found in category {cat!r}")
        return _clone_item(cat, self._store[cat][name])

    def upsert_preset(
        self,
        category: PresetCategory,
        item: PresetItem,
        *,
        previous_name: str | None = None,
    ) -> PresetItem:
        cat = _validate_category(category)
        expected_cls, _ = _CATEGORY_REGISTRY[cat]
        if not isinstance(item, expected_cls):
            raise TypeError(
                f"Expected {expected_cls.__name__} for category {cat!r}, got {type(item).__name__}"
            )
        if not isinstance(item.name, str) or not item.name.strip():
            raise ValueError("Preset name cannot be blank")

        bucket = self._store[cat]
        cloned = _clone_item(cat, item)

        if previous_name is not None:
            if previous_name not in bucket:
                raise KeyError(f"Preset {previous_name!r} not found in category {cat!r}")
            if previous_name != cloned.name and cloned.name in bucket:
                raise ValueError(
                    f"Preset {cloned.name!r} already exists in category {cat!r}"
                )
            rebuilt: dict[str, PresetItem] = {}
            for existing_name, existing_item in bucket.items():
                if existing_name == previous_name:
                    rebuilt[cloned.name] = cloned
                else:
                    rebuilt[existing_name] = existing_item
            self._store[cat] = rebuilt
        else:
            bucket[cloned.name] = cloned

        self._persist()
        return _clone_item(cat, cloned)

    def rename_preset(self, category: PresetCategory, old_name: str, new_name: str) -> PresetItem:
        cat = _validate_category(category)
        if old_name not in self._store[cat]:
            raise KeyError(f"Preset {old_name!r} not found in category {cat!r}")
        if not isinstance(new_name, str) or not new_name.strip():
            raise ValueError("Preset name cannot be blank")
        renamed = replace(self._store[cat][old_name], name=new_name)
        return self.upsert_preset(cat, renamed, previous_name=old_name)

    def delete_preset(self, category: PresetCategory, name: str) -> None:
        cat = _validate_category(category)
        bucket = self._store[cat]
        if name not in bucket:
            raise KeyError(f"Preset {name!r} not found in category {cat!r}")
        if len(bucket) <= 1:
            raise ValueError(
                f"Cannot delete {name!r}: category {cat!r} must keep at least one preset"
            )
        del bucket[name]
        self._persist()

    def reset_category(self, category: PresetCategory) -> list[PresetItem]:
        cat = _validate_category(category)
        self._store[cat] = _seed_category_dict(cat)
        self._persist()
        return self.list_presets(cat)

    def reset_all(self) -> None:
        self._store = _seed_all_categories()
        self._persist()

    def export_library_json(self) -> str:
        return _serialize_store(self._store)

    def import_library_json(
        self, data: str | dict[str, Any], mode: ImportMode = "merge"
    ) -> None:
        if mode not in ("merge", "replace"):
            raise ValueError(f"Unsupported import mode {mode!r}; expected 'merge' or 'replace'")

        if isinstance(data, str):
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON preset library payload: {exc}") from exc
        else:
            parsed = data

        if not isinstance(parsed, dict):
            raise ValueError("Preset library payload must be a JSON object")

        if mode == "replace":
            missing = [cat for cat in PRESET_CATEGORIES if cat not in parsed]
            if missing:
                raise ValueError(
                    f"Import in 'replace' mode is missing required categories: {missing}"
                )
            next_store: dict[PresetCategory, dict[str, PresetItem]] = {
                cat: _deserialize_category(cat, parsed[cat]) for cat in PRESET_CATEGORIES
            }
            self._store = next_store
            self._persist()
            return

        present_cats = [cat for cat in PRESET_CATEGORIES if cat in parsed]
        if not present_cats:
            raise ValueError(
                "Import in 'merge' mode must include at least one preset category"
            )
        incoming: dict[PresetCategory, dict[str, PresetItem]] = {
            cat: _deserialize_category(cat, parsed[cat]) for cat in present_cats
        }
        for cat, items in incoming.items():
            self._store[cat].update(items)
        self._persist()

    def resolve_process_fluid(self, process: Process) -> FluidProperties:
        """Resolve a Process's selected Fluid against the active library, with snapshot fallback."""
        fluid_name = process.fluid.name
        bucket = self._store["fluid"]
        if fluid_name in bucket:
            resolved = _clone_item("fluid", bucket[fluid_name])
            assert isinstance(resolved, FluidProperties)
            return resolved
        return process.fluid.copy()


def resolve_process_fluid(
    process: Process, library: PresetLibrary | None = None
) -> FluidProperties:
    """Resolve a Process's Fluid from a PresetLibrary, or fall back to its embedded snapshot."""
    if library is None:
        return process.fluid.copy()
    return library.resolve_process_fluid(process)
