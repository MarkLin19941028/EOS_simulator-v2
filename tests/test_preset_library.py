"""Unit tests for file-backed PresetLibrary persistence, CRUD guards, reset, and import/export."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from eos_sim.core import (
    DEFAULT_ENVIRONMENT_PRESETS,
    DEFAULT_FLUID_PRESETS,
    DEFAULT_PRESETS_PATH,
    DEFAULT_TOOL_PRESETS,
    DEFAULT_WAFER_PRESETS,
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    PRESET_CATEGORIES,
    PRESET_SCHEMA_VERSION,
    PresetLibrary,
    Process,
    WaferGeometry,
    resolve_process_fluid,
)


class TestFirstRunInitializationAndCorruptRecovery:
    def test_first_run_creates_presets_json_with_all_factory_presets(self, tmp_path: Path) -> None:
        presets_path = tmp_path / "nested" / "config" / "presets.json"
        assert not presets_path.exists()

        lib = PresetLibrary(presets_path)

        assert presets_path.exists()
        assert lib.last_corrupt_backup is None
        assert DEFAULT_PRESETS_PATH == Path.home() / ".eos_sim" / "presets.json"
        assert PRESET_CATEGORIES == ("wafer", "fluid", "tool", "environment")

        assert lib.list_preset_names("wafer") == list(DEFAULT_WAFER_PRESETS.keys())
        assert lib.list_preset_names("fluid") == list(DEFAULT_FLUID_PRESETS.keys())
        assert lib.list_preset_names("tool") == list(DEFAULT_TOOL_PRESETS.keys())
        assert lib.list_preset_names("environment") == list(DEFAULT_ENVIRONMENT_PRESETS.keys())

        assert len(lib.list_presets("wafer")) == 4
        assert len(lib.list_presets("fluid")) == 6
        assert len(lib.list_presets("tool")) == 3
        assert len(lib.list_presets("environment")) == 3

        raw = json.loads(presets_path.read_text(encoding="utf-8"))
        assert raw["schema_version"] == PRESET_SCHEMA_VERSION
        assert set(raw["wafer"].keys()) == set(DEFAULT_WAFER_PRESETS.keys())
        assert set(raw["fluid"].keys()) == set(DEFAULT_FLUID_PRESETS.keys())
        assert set(raw["tool"].keys()) == set(DEFAULT_TOOL_PRESETS.keys())
        assert set(raw["environment"].keys()) == set(DEFAULT_ENVIRONMENT_PRESETS.keys())

    @pytest.mark.parametrize(
        "corrupt_content",
        [
            "{not valid json!!!",
            "[]",
            json.dumps({"schema_version": 1, "wafer": []}),
            json.dumps({"schema_version": 1, "fluid": {}}),
            json.dumps(
                {
                    "schema_version": 1,
                    "wafer": {"BadWafer": {"name": "BadWafer", "contact_angle_deg": 999.0}},
                }
            ),
        ],
    )
    def test_corrupt_file_is_backed_up_and_reseeded(
        self, tmp_path: Path, corrupt_content: str
    ) -> None:
        presets_path = tmp_path / "presets.json"
        presets_path.write_text(corrupt_content, encoding="utf-8")

        lib = PresetLibrary(presets_path)

        assert lib.last_corrupt_backup is not None
        assert lib.last_corrupt_backup.exists()
        assert lib.last_corrupt_backup.read_text(encoding="utf-8") == corrupt_content
        assert len(lib.list_presets("wafer")) == 4
        assert len(lib.list_presets("fluid")) == 6
        assert len(lib.list_presets("tool")) == 3
        assert len(lib.list_presets("environment")) == 3

    def test_missing_category_in_valid_json_is_seeded_without_dropping_existing(
        self, tmp_path: Path
    ) -> None:
        presets_path = tmp_path / "presets.json"
        custom_env = EnvironmentProperties(
            name="Custom Chamber",
            ambient_temp_c=30.0,
            relative_humidity_pct=20.0,
            exhaust_airflow_m_s=1.2,
        )
        presets_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "environment": {"Custom Chamber": custom_env.to_dict()},
                }
            ),
            encoding="utf-8",
        )

        lib = PresetLibrary(presets_path)

        assert lib.last_corrupt_backup is None
        assert lib.list_preset_names("environment") == ["Custom Chamber"]
        assert len(lib.list_presets("wafer")) == 4
        assert len(lib.list_presets("fluid")) == 6
        assert len(lib.list_presets("tool")) == 3

    def test_existing_presets_json_auto_seeds_missing_treos_without_overwriting_custom(
        self, tmp_path: Path
    ) -> None:
        presets_path = tmp_path / "presets.json"
        custom_eos = MachineConfig.eos().with_max_nozzle_speed(299.0, name="EOS")
        custom_tool = MachineConfig.eos().with_max_nozzle_speed(410.0, name="MyTool")
        payload = {
            "schema_version": PRESET_SCHEMA_VERSION,
            "wafer": {k: v.to_dict() for k, v in DEFAULT_WAFER_PRESETS.items()},
            "fluid": {k: v.to_dict() for k, v in DEFAULT_FLUID_PRESETS.items()},
            "tool": {
                "EOS": custom_eos.to_dict(),
                "MyTool": custom_tool.to_dict(),
            },
            "environment": {k: v.to_dict() for k, v in DEFAULT_ENVIRONMENT_PRESETS.items()},
        }
        presets_path.write_text(json.dumps(payload), encoding="utf-8")

        lib = PresetLibrary(presets_path)
        assert lib.last_corrupt_backup is None
        assert set(lib.list_preset_names("tool")) == {"EOS", "MyTool", "TREOS"}
        assert lib.get_preset("tool", "EOS").max_nozzle_speed_mms == pytest.approx(299.0)
        assert lib.get_preset("tool", "MyTool").max_nozzle_speed_mms == pytest.approx(410.0)
        assert lib.get_preset("tool", "TREOS") == MachineConfig.treos()

        # Persisted on disk
        raw_after = json.loads(presets_path.read_text(encoding="utf-8"))
        assert "TREOS" in raw_after["tool"]

        # Existing customized TREOS is NOT overwritten on reload
        custom_treos = MachineConfig.treos().with_max_nozzle_speed(333.0, name="TREOS")
        lib.upsert_preset("tool", custom_treos)
        reloaded = PresetLibrary(presets_path)
        assert reloaded.get_preset("tool", "TREOS").max_nozzle_speed_mms == pytest.approx(333.0)


class TestPresetCRUDAndGuards:
    def test_create_edit_rename_delete_persists_across_reloads(self, tmp_path: Path) -> None:
        presets_path = tmp_path / "presets.json"
        lib = PresetLibrary(presets_path)

        # Create
        custom_fluid = FluidProperties(
            name="Hot IPA",
            temperature_c=45.0,
            solvent_type="organic",
            density_kg_m3=786.0,
            viscosity_mpa_s=2.2,
            surface_tension_mn_m=21.7,
            evaporation_rate_um_s=3.0,
            conductivity_s_m=6.0e-6,
            relative_permittivity=18.0,
            etch_activity=0.0,
        )
        lib.upsert_preset("fluid", custom_fluid)

        # Edit existing
        edited_wafer = WaferGeometry(
            name="Bare Si (HF-last, 75°)",
            contact_angle_deg=80.0,
            oxide_thickness_nm=1.2,
            oxide_rel_permittivity=3.9,
            surface_charge_polarity=-0.4,
        )
        lib.upsert_preset("wafer", edited_wafer)

        # Rename
        lib.rename_preset("environment", "Dry N2 Purge", "Ultra Dry N2")

        # Delete
        lib.delete_preset("fluid", "SC2")

        # Reload from disk
        reloaded = PresetLibrary(presets_path)
        assert reloaded.get_preset("fluid", "Hot IPA") == custom_fluid
        assert "SC2" not in reloaded.list_preset_names("fluid")
        wafer = reloaded.get_preset("wafer", "Bare Si (HF-last, 75°)")
        assert isinstance(wafer, WaferGeometry)
        assert wafer.contact_angle_deg == pytest.approx(80.0)
        assert "Dry N2 Purge" not in reloaded.list_preset_names("environment")
        assert "Ultra Dry N2" in reloaded.list_preset_names("environment")

    def test_upsert_with_previous_name_preserves_order_and_guards_collision(
        self, tmp_path: Path
    ) -> None:
        lib = PresetLibrary(tmp_path / "presets.json")
        original_names = lib.list_preset_names("fluid")
        assert original_names[1] == "DI-NH3"

        renamed = FluidProperties(name="Dilute NH3", conductivity_s_m=1.0e-3)
        lib.upsert_preset("fluid", renamed, previous_name="DI-NH3")

        new_names = lib.list_preset_names("fluid")
        assert new_names[1] == "Dilute NH3"
        assert len(new_names) == len(original_names)

        with pytest.raises(ValueError, match="already exists"):
            lib.upsert_preset(
                "fluid",
                FluidProperties(name="IPA"),
                previous_name="Dilute NH3",
            )

    def test_returned_items_are_deep_copies_and_do_not_mutate_store_or_defaults(
        self, tmp_path: Path
    ) -> None:
        lib = PresetLibrary(tmp_path / "presets.json")

        diw = lib.get_preset("fluid", "DIW")
        assert isinstance(diw, FluidProperties)
        diw.temperature_c = 95.0

        fresh_diw = lib.get_preset("fluid", "DIW")
        assert isinstance(fresh_diw, FluidProperties)
        assert fresh_diw.temperature_c == pytest.approx(23.0)
        assert DEFAULT_FLUID_PRESETS["DIW"].temperature_c == pytest.approx(23.0)

        # Tool has mutable arms dict internally
        eos = lib.get_preset("tool", "EOS")
        assert isinstance(eos, MachineConfig)
        eos.arms[1] = eos.arms[2]  # type: ignore[assignment]
        fresh_eos = lib.get_preset("tool", "EOS")
        assert isinstance(fresh_eos, MachineConfig)
        assert fresh_eos.arms[1].arm_id == 1

    @pytest.mark.parametrize("category", ["wafer", "fluid", "tool", "environment"])
    def test_delete_last_remaining_preset_raises_validation_error(
        self, tmp_path: Path, category: str
    ) -> None:
        lib = PresetLibrary(tmp_path / "presets.json")
        names = lib.list_preset_names(category)  # type: ignore[arg-type]
        for name in names[:-1]:
            lib.delete_preset(category, name)  # type: ignore[arg-type]

        last_name = names[-1]
        with pytest.raises(ValueError, match="at least one"):
            lib.delete_preset(category, last_name)  # type: ignore[arg-type]

        assert lib.list_preset_names(category) == [last_name]  # type: ignore[arg-type]

    def test_validation_errors_for_bad_category_type_missing_and_blank_name(
        self, tmp_path: Path
    ) -> None:
        lib = PresetLibrary(tmp_path / "presets.json")

        with pytest.raises(ValueError, match="Unknown preset category"):
            lib.list_presets("recipe")  # type: ignore[arg-type]

        with pytest.raises(KeyError):
            lib.get_preset("fluid", "NonExistent")

        with pytest.raises(KeyError):
            lib.delete_preset("fluid", "NonExistent")

        with pytest.raises(TypeError):
            lib.upsert_preset("fluid", WaferGeometry(name="WrongType"))  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="blank"):
            lib.upsert_preset("fluid", FluidProperties(name="   "))

        with pytest.raises(KeyError):
            lib.rename_preset("fluid", "Missing", "NewName")


class TestCategoryResetAndResetAll:
    def test_reset_category_fluid_restores_6_presets_without_touching_other_categories(
        self, tmp_path: Path
    ) -> None:
        presets_path = tmp_path / "presets.json"
        lib = PresetLibrary(presets_path)

        # Modify all 4 categories
        lib.upsert_preset("wafer", WaferGeometry(name="Custom Wafer", contact_angle_deg=55.0))
        lib.upsert_preset("tool", MachineConfig.eos().with_max_nozzle_speed(400.0, name="Custom Tool"))
        lib.delete_preset("environment", "High Humidity Rinse")
        lib.delete_preset("fluid", "SC1")
        lib.upsert_preset("fluid", FluidProperties(name="Custom Acid", etch_activity=2.0))

        restored = lib.reset_category("fluid")

        assert len(restored) == 6
        assert lib.list_preset_names("fluid") == list(DEFAULT_FLUID_PRESETS.keys())
        assert "Custom Wafer" in lib.list_preset_names("wafer")
        assert "Custom Tool" in lib.list_preset_names("tool")
        assert "High Humidity Rinse" not in lib.list_preset_names("environment")

        reloaded = PresetLibrary(presets_path)
        assert reloaded.list_preset_names("fluid") == list(DEFAULT_FLUID_PRESETS.keys())
        assert "Custom Wafer" in reloaded.list_preset_names("wafer")
        assert "Custom Tool" in reloaded.list_preset_names("tool")
        assert "High Humidity Rinse" not in reloaded.list_preset_names("environment")

    def test_reset_all_restores_every_category(self, tmp_path: Path) -> None:
        presets_path = tmp_path / "presets.json"
        lib = PresetLibrary(presets_path)

        lib.upsert_preset("wafer", WaferGeometry(name="Custom Wafer"))
        lib.upsert_preset("fluid", FluidProperties(name="Custom Fluid"))
        lib.upsert_preset("tool", MachineConfig.eos().with_max_nozzle_speed(300.0, name="Custom Tool"))
        lib.upsert_preset("environment", EnvironmentProperties(name="Custom Env"))

        lib.reset_all()

        reloaded = PresetLibrary(presets_path)
        assert reloaded.list_preset_names("wafer") == list(DEFAULT_WAFER_PRESETS.keys())
        assert reloaded.list_preset_names("fluid") == list(DEFAULT_FLUID_PRESETS.keys())
        assert reloaded.list_preset_names("tool") == list(DEFAULT_TOOL_PRESETS.keys())
        assert reloaded.list_preset_names("environment") == list(
            DEFAULT_ENVIRONMENT_PRESETS.keys()
        )


class TestImportExportAndFluidLookup:
    def test_export_import_roundtrip_replace_and_merge(self, tmp_path: Path) -> None:
        source = PresetLibrary(tmp_path / "source.json")
        custom_fluid = FluidProperties(name="Custom Etchant", temperature_c=50.0, etch_activity=0.9)
        custom_wafer = WaferGeometry(name="Custom Oxide", oxide_thickness_nm=250.0)
        source.upsert_preset("fluid", custom_fluid)
        source.upsert_preset("wafer", custom_wafer)

        exported_json = source.export_library_json()

        # Replace mode on a fresh target library
        target_replace = PresetLibrary(tmp_path / "target_replace.json")
        target_replace.upsert_preset("environment", EnvironmentProperties(name="TargetOnlyEnv"))
        target_replace.import_library_json(exported_json, mode="replace")

        reloaded_replace = PresetLibrary(tmp_path / "target_replace.json")
        assert reloaded_replace.get_preset("fluid", "Custom Etchant") == custom_fluid
        assert reloaded_replace.get_preset("wafer", "Custom Oxide") == custom_wafer
        assert "TargetOnlyEnv" not in reloaded_replace.list_preset_names("environment")

        # Merge mode preserves existing non-conflicting presets
        target_merge = PresetLibrary(tmp_path / "target_merge.json")
        target_merge.upsert_preset("environment", EnvironmentProperties(name="LocalChamber"))
        target_merge.import_library_json(exported_json, mode="merge")

        assert "LocalChamber" in target_merge.list_preset_names("environment")
        assert target_merge.get_preset("fluid", "Custom Etchant") == custom_fluid

    def test_import_validation_is_atomic_on_error(self, tmp_path: Path) -> None:
        presets_path = tmp_path / "presets.json"
        lib = PresetLibrary(presets_path)
        before_json = presets_path.read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="mode"):
            lib.import_library_json("{}", mode="overwrite")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Invalid JSON"):
            lib.import_library_json("{bad json", mode="merge")

        with pytest.raises(ValueError, match="missing required categories"):
            lib.import_library_json(json.dumps({"wafer": {}}), mode="replace")

        with pytest.raises(ValueError, match="at least one"):
            lib.import_library_json(json.dumps({"schema_version": 1}), mode="merge")

        assert presets_path.read_text(encoding="utf-8") == before_json

    def test_resolve_process_fluid_uses_active_library_and_falls_back_to_snapshot(
        self, tmp_path: Path
    ) -> None:
        lib = PresetLibrary(tmp_path / "presets.json")
        embedded = FluidProperties(name="DIW", temperature_c=23.0, conductivity_s_m=5.0e-12)
        process = Process(
            arm_id=1,
            flow_rate_ml_min=1000.0,
            total_duration_s=10.0,
            fluid=embedded,
        )

        # Edit DIW in library -> helper returns updated library version
        updated_diw = FluidProperties(name="DIW", temperature_c=40.0, conductivity_s_m=5.0e-12)
        lib.upsert_preset("fluid", updated_diw)
        resolved = lib.resolve_process_fluid(process)
        assert resolved.temperature_c == pytest.approx(40.0)
        assert resolve_process_fluid(process, lib).temperature_c == pytest.approx(40.0)

        # Delete DIW from library -> falls back to embedded snapshot
        lib.delete_preset("fluid", "DIW")
        fallback = resolve_process_fluid(process, lib)
        assert fallback == embedded
        assert fallback is not process.fluid

        # None library -> returns copy of embedded snapshot
        no_lib_fallback = resolve_process_fluid(process, None)
        assert no_lib_fallback == embedded
        assert no_lib_fallback is not process.fluid
