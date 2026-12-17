"""Tests for 4-domain RecipeBundle snapshots and legacy backward compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eos_sim import RecipeBundle as TopLevelRecipeBundle
from eos_sim.core import (
    DEFAULT_ENVIRONMENT_PRESETS,
    DEFAULT_WAFER_PRESETS,
    DispenseArm,
    EnvironmentProperties,
    FluidProperties,
    LoadedRecipeBundle,
    MachineConfig,
    PresetLibrary,
    Process,
    Recipe,
    RecipeBundle as CoreRecipeBundle,
    SimConfig,
    SpinParams,
    Step,
    WaferGeometry,
    format_legacy_recipe_csv,
    format_legacy_recipe_text,
    load_legacy_recipe,
    load_recipe_bundle,
    load_recipe_json,
    parse_legacy_recipe_text,
    parse_recipe_bytes,
    parse_recipe_json_text,
    save_legacy_recipe_csv,
    save_legacy_recipe_txt,
    save_recipe_json,
    serialize_recipe_json,
)
from eos_sim.core.recipe_io import RecipeBundle

REPO_ROOT = Path(__file__).resolve().parent.parent


def _build_rich_4domain_bundle() -> tuple[
    Recipe, MachineConfig, SimConfig, WaferGeometry, EnvironmentProperties
]:
    wafer = WaferGeometry(
        name="Thermal SiO2 / TEOS (100nm, 25°)",
        diameter_mm=300.0,
        edge_exclusion_mm=4.5,
        notch_depth_mm=12.0,
        notch_half_width_mm=6.0,
        contact_angle_deg=32.5,
        oxide_thickness_nm=120.0,
        oxide_rel_permittivity=4.1,
        surface_charge_polarity=-0.75,
    )
    environment = EnvironmentProperties(
        name="Dry N2 Purge (Custom)",
        ambient_temp_c=24.5,
        relative_humidity_pct=8.0,
        exhaust_airflow_m_s=1.4,
    )
    custom_arm_1 = DispenseArm(
        arm_id=1,
        pivot_mm=(-280.0, -218.0),
        home_mm=(-245.0, 130.0),
        arm_length_mm=355.0,
        p_start_mm=(-115.0, 94.0),
        p_end_mm=(65.0, -135.0),
    )
    machine = MachineConfig(
        name="FabTool-DNS",
        max_nozzle_speed_mms=340.0,
        wafer=wafer,
        arms={
            1: custom_arm_1,
            2: MachineConfig.dns().arms[2],
            3: MachineConfig.dns().arms[3],
        },
        nozzle_radius_mm=1.75,
        nozzle_z_height_mm=12.5,
        transition_arm_speed_ratio=0.72,
        arm_change_pause_s=1.25,
        center_pause_s=0.65,
    )
    sc1_hot = FluidProperties(
        name="SC1",
        density_kg_m3=995.0,
        viscosity_mpa_s=0.95,
        surface_tension_mn_m=70.0,
        evaporation_rate_um_s=0.30,
        conductivity_s_m=2.0e-2,
        relative_permittivity=78.0,
        temperature_c=60.0,
        solvent_type="aqueous",
        auto_temp_scaling=True,
        etch_activity=0.4,
    )
    diw_rinse = FluidProperties(
        name="DIW",
        density_kg_m3=998.0,
        viscosity_mpa_s=0.93,
        surface_tension_mn_m=72.3,
        evaporation_rate_um_s=0.30,
        conductivity_s_m=5.0e-12,
        relative_permittivity=80.0,
        temperature_c=23.0,
        solvent_type="aqueous",
        auto_temp_scaling=True,
        etch_activity=0.0,
    )
    ipa_dry = FluidProperties(
        name="IPA",
        density_kg_m3=786.0,
        viscosity_mpa_s=2.20,
        surface_tension_mn_m=21.7,
        evaporation_rate_um_s=3.00,
        conductivity_s_m=6.0e-6,
        relative_permittivity=18.0,
        temperature_c=28.0,
        solvent_type="organic",
        auto_temp_scaling=False,
        etch_activity=0.0,
    )
    recipe = Recipe(
        name="sc1_diw_ipa_snapshot",
        spin_dir="cw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1400.0,
                total_duration_s=9.0,
                spin_params=SpinParams(mode="Simple", rpm=420.0),
                start_from_center=True,
                steps=[Step(pos=-80.0, speed=40.0), Step(pos=15.0, speed=70.0)],
                fluid=sc1_hot,
            ),
            Process(
                arm_id=2,
                flow_rate_ml_min=1600.0,
                total_duration_s=6.0,
                spin_params=SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=900.0),
                start_from_center=False,
                steps=[Step(pos=-30.0, speed=55.0)],
                fluid=diw_rinse,
            ),
            Process(
                arm_id=3,
                flow_rate_ml_min=400.0,
                total_duration_s=5.0,
                spin_params=SpinParams(mode="Simple", rpm=1500.0),
                start_from_center=False,
                steps=[Step(pos=0.0, speed=25.0)],
                fluid=ipa_dry,
            ),
        ],
    )
    sim_cfg = SimConfig(grid_resolution=160, etching_global_scale=1.75)
    return recipe, machine, sim_cfg, wafer, environment


class TestRecipeBundleSchema:
    def test_recipe_bundle_alias_and_defaults(self) -> None:
        assert RecipeBundle is LoadedRecipeBundle
        assert CoreRecipeBundle is LoadedRecipeBundle
        assert TopLevelRecipeBundle is LoadedRecipeBundle

        recipe = Recipe(
            name="minimal",
            processes=[Process(arm_id=1, flow_rate_ml_min=1000.0, total_duration_s=5.0)],
        )
        bundle = RecipeBundle(
            recipe=recipe,
            machine_config=MachineConfig.eos(),
            sim_config=SimConfig(),
        )
        assert bundle.wafer == DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]
        assert bundle.environment == DEFAULT_ENVIRONMENT_PRESETS["Cleanroom Air"]


class TestJsonSnapshotRoundTrip:
    def test_json_snapshot_survives_preset_library_edits_and_reset(self, tmp_path: Path) -> None:
        library = PresetLibrary(tmp_path / "presets.json")
        recipe, machine, sim_cfg, wafer, environment = _build_rich_4domain_bundle()

        json_path = tmp_path / "snapshot.json"
        save_recipe_json(
            json_path,
            recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            wafer=wafer,
            environment=environment,
        )
        json_text = serialize_recipe_json(
            recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            wafer=wafer,
            environment=environment,
        )
        assert json_path.read_text(encoding="utf-8") == json_text

        # Mutate and reset PresetLibrary after export; snapshot must remain isolated.
        library.upsert_preset(
            "fluid",
            FluidProperties(name="SC1", temperature_c=23.0, etch_activity=9.9),
        )
        library.upsert_preset(
            "wafer",
            WaferGeometry(name="Thermal SiO2 / TEOS (100nm, 25°)", contact_angle_deg=89.0),
        )
        library.reset_all()

        for loaded in (
            load_recipe_json(json_path),
            parse_recipe_json_text(json_text),
            load_recipe_bundle(json_path),
            parse_recipe_bytes("snapshot.json", json_text.encode("utf-8")),
        ):
            assert loaded.wafer == wafer
            assert loaded.environment == environment
            assert loaded.machine_config == machine
            assert loaded.recipe == recipe
            assert loaded.recipe.spin_dir == "cw"
            assert loaded.recipe.processes[0].fluid.temperature_c == pytest.approx(60.0)
            assert loaded.recipe.processes[0].fluid.etch_activity == pytest.approx(0.4)
            assert loaded.recipe.processes[1].fluid.etch_activity == pytest.approx(0.0)
            assert loaded.recipe.processes[2].fluid.auto_temp_scaling is False
            assert loaded.recipe.processes[2].fluid.solvent_type == "organic"
            assert loaded.sim_config.etching_global_scale == pytest.approx(
                sim_cfg.etching_global_scale
            )


class TestTextAndCsvSnapshotRoundTrip:
    def test_txt_and_csv_exports_embed_and_restore_all_4_domains(self, tmp_path: Path) -> None:
        library = PresetLibrary(tmp_path / "presets.json")
        recipe, machine, sim_cfg, wafer, environment = _build_rich_4domain_bundle()

        txt_path = tmp_path / "snapshot.txt"
        csv_path = tmp_path / "snapshot.csv"

        txt_text = format_legacy_recipe_text(
            recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            wafer=wafer,
            environment=environment,
        )
        save_legacy_recipe_txt(
            txt_path,
            recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            wafer=wafer,
            environment=environment,
        )
        csv_text = format_legacy_recipe_csv(
            recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            wafer=wafer,
            environment=environment,
        )
        save_legacy_recipe_csv(
            csv_path,
            recipe,
            machine_config=machine,
            sim_config=sim_cfg,
            wafer=wafer,
            environment=environment,
        )

        # Mutate & reset PresetLibrary after export
        library.upsert_preset(
            "fluid",
            FluidProperties(name="SC1", temperature_c=23.0, etch_activity=0.0),
        )
        library.reset_all()

        candidates = [
            parse_legacy_recipe_text(txt_text, format_hint="txt", name="sc1_diw_ipa_snapshot"),
            load_legacy_recipe(txt_path),
            load_recipe_bundle(txt_path),
            parse_recipe_bytes("sc1_diw_ipa_snapshot.txt", txt_text.encode("utf-8")),
            parse_legacy_recipe_text(csv_text, format_hint="csv", name="sc1_diw_ipa_snapshot"),
            load_legacy_recipe(csv_path),
            load_recipe_bundle(csv_path),
            parse_recipe_bytes("sc1_diw_ipa_snapshot.csv", csv_text.encode("utf-8")),
        ]
        for loaded in candidates:
            assert loaded.wafer == wafer
            assert loaded.environment == environment
            assert loaded.machine_config == machine
            assert loaded.recipe.spin_dir == "cw"
            assert loaded.recipe.processes == recipe.processes
            assert loaded.recipe.processes[0].fluid.temperature_c == pytest.approx(60.0)
            assert loaded.recipe.processes[0].fluid.etch_activity == pytest.approx(0.4)
            assert loaded.recipe.processes[1].fluid.etch_activity == pytest.approx(0.0)
            assert loaded.recipe.processes[2].fluid.auto_temp_scaling is False
            assert loaded.recipe.processes[2].fluid.solvent_type == "organic"
            assert loaded.sim_config.etching_global_scale == pytest.approx(
                sim_cfg.etching_global_scale
            )


class TestLegacyBackwardCompatibility:
    def test_real_por_txt_populates_defaults_and_etch_activity_one(self) -> None:
        bundle = load_legacy_recipe(REPO_ROOT / "POR.txt")
        assert bundle.wafer == DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]
        assert bundle.environment == DEFAULT_ENVIRONMENT_PRESETS["Cleanroom Air"]
        assert bundle.recipe.processes[0].fluid.etch_activity == pytest.approx(1.0)

    def test_legacy_csv_without_new_domains_or_etch_activity_and_with_ghost_params(
        self, tmp_path: Path
    ) -> None:
        csv_content = "\n".join(
            [
                "[GLOBAL],,,",
                "spin_direction,ccw,,",
                "water_setting_mode,Manual,,",
                "viscosity,1.1,,",
                "surface_tension,71.5,,",
                "evaporation_rate,0.25,,",
                "",
                "[PHYSICS_SYSTEM],,,",
                "MAX_NOZZLE_SPEED_MMS,250.0,,",
                "ETCHING_BASE_SPIN_DECAY,2.0,,",
                "ETCHING_GEO_SMOOTHING,0.1,,",
                "ETCHING_SATURATION_THRESHOLD,0.5,,",
                "",
                "[PROCESS_1],,,",
                "dispense_arm,Arm 1,,",
                "flow_rate,1200,,",
                "total_duration,10.0,,",
                "spin_mode,Simple,,",
                "simple_rpm,300,,",
                "steps,1,,",
                "step_1_pos,0,,",
                "step_1_speed,0,,",
            ]
        )
        csv_path = tmp_path / "legacy_v1.csv"
        csv_path.write_text(csv_content, encoding="utf-8")

        bundle = load_legacy_recipe(csv_path)
        assert bundle.wafer == DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]
        assert bundle.environment == DEFAULT_ENVIRONMENT_PRESETS["Cleanroom Air"]
        assert bundle.recipe.processes[0].fluid.etch_activity == pytest.approx(1.0)
        assert bundle.recipe.processes[0].fluid.viscosity_mpa_s == pytest.approx(1.1)

    def test_legacy_json_without_wafer_env_etch_activity_and_with_ghost_params(self) -> None:
        legacy_payload = {
            "schema_version": 2,
            "recipe": {
                "name": "legacy_json_recipe",
                "spin_dir": "cw",
                "processes": [
                    {
                        "arm_id": 1,
                        "flow_rate_ml_min": 1200.0,
                        "total_duration_s": 8.0,
                        "spin_params": {"mode": "Simple", "rpm": 350.0},
                        "start_from_center": False,
                        "steps": [{"pos": 0.0, "speed": 0.0}],
                        "fluid": {
                            "name": "LegacyEtch",
                            "density_kg_m3": 1000.0,
                            "viscosity_mpa_s": 1.0,
                            "surface_tension_mn_m": 72.0,
                            "evaporation_rate_um_s": 0.3,
                            "conductivity_s_m": 1.0e-3,
                            "relative_permittivity": 80.0,
                        },
                    },
                    {
                        "arm_id": 2,
                        "flow_rate_ml_min": 1500.0,
                        "total_duration_s": 5.0,
                        "spin_params": {"mode": "Simple", "rpm": 500.0},
                        "start_from_center": False,
                        "steps": [],
                        "fluid": {
                            "name": "ExplicitNonEtch",
                            "etch_activity": 0.0,
                        },
                    },
                ],
            },
            "machine_config": {"name": "EOS", "max_nozzle_speed_mms": 250.0},
            "sim_config": {
                "grid_resolution": 128,
                "edge_exclusion_mm": 5.0,
                "transition_arm_speed_ratio": 0.7,
                "arm_change_pause_s": 1.5,
                "center_pause_s": 0.9,
                "etching_base_spin_decay_per_s": 2.0,
                "etching_geo_smoothing": 0.1,
                "etching_saturation_threshold": 0.5,
                "pre_grid_size_mm": 5.0,
                "pre_q_ref_ml_min": 1000.0,
                "pre_gamma_base": 0.001,
                "pre_defect_cali": 5.0,
                "pre_trans_sensitivity": 100.0,
                "charging_efficiency": -5e-5,
                "charging_rpm_factor": 5.0,
                "charging_spray_radius_mm": 2.0,
                "charging_base_spin_decay_per_s": 2.0,
                "kpfm_capacitance": 1e-10,
            },
        }
        bundle = parse_recipe_json_text(json.dumps(legacy_payload))
        assert bundle.wafer == DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]
        assert bundle.environment == DEFAULT_ENVIRONMENT_PRESETS["Cleanroom Air"]
        assert bundle.recipe.spin_dir == "cw"
        assert bundle.recipe.processes[0].fluid.etch_activity == pytest.approx(1.0)
        assert bundle.recipe.processes[1].fluid.etch_activity == pytest.approx(0.0)
        assert bundle.sim_config.grid_resolution == 128
        assert bundle.sim_config.charging_efficiency == pytest.approx(5e-5)
