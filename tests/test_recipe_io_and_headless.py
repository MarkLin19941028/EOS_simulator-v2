"""Tests for v1 legacy recipe import (POR.txt / CSV), v2 JSON I/O, and headless isolation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import build_kinematics_timeline
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.core.recipe_io import (
    LoadedRecipeBundle,
    format_legacy_recipe_text,
    load_legacy_recipe,
    load_machine_config_json,
    load_recipe_bundle,
    load_recipe_json,
    parse_legacy_recipe_text,
    parse_recipe_bytes,
    parse_recipe_json_text,
    save_legacy_recipe_txt,
    save_machine_config_json,
    save_recipe_json,
    serialize_recipe_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestLegacyPORImport:
    def test_import_real_por_txt(self) -> None:
        por_path = REPO_ROOT / "POR.txt"
        bundle = load_legacy_recipe(por_path)
        assert isinstance(bundle, LoadedRecipeBundle)

        recipe = bundle.recipe
        machine = bundle.machine_config
        cfg = bundle.sim_config

        assert recipe.spin_dir == "ccw"
        assert len(recipe.processes) == 1

        proc = recipe.processes[0]
        assert proc.arm_id == 1
        assert proc.flow_rate_ml_min == pytest.approx(1500.0)
        assert proc.total_duration_s == pytest.approx(10.0)
        assert proc.start_from_center is False
        assert proc.spin_params == SpinParams(mode="Simple", rpm=300.0)
        assert proc.steps == [
            Step(pos=-85.0, speed=0.0),
            Step(pos=-75.0, speed=20.0),
            Step(pos=-65.0, speed=80.0),
            Step(pos=-10.0, speed=80.0),
            Step(pos=0.0, speed=20.0),
            Step(pos=10.0, speed=0.0),
        ]

        assert proc.fluid.viscosity_mpa_s == pytest.approx(1.0)
        assert proc.fluid.surface_tension_mn_m == pytest.approx(72.3)
        assert proc.fluid.evaporation_rate_um_s == pytest.approx(0.3)
        assert proc.fluid.conductivity_s_m == pytest.approx(5e-9)
        assert proc.fluid.relative_permittivity == pytest.approx(80.0)

        assert machine.name == "EOS"
        assert machine.max_nozzle_speed_mms == pytest.approx(250.0)
        assert machine.transition_arm_speed_ratio == pytest.approx(0.8)
        assert machine.arm_change_pause_s == pytest.approx(1.0)
        assert machine.center_pause_s == pytest.approx(0.8)

        assert cfg.nozzle_impact_radius_mm == pytest.approx(5.0)
        assert cfg.etching_tau_s == pytest.approx(0.3)

        # Verify imported POR recipe drives KinematicsTimeline cleanly
        timeline = build_kinematics_timeline(recipe, machine, cfg)
        assert timeline.total_duration_s > 10.0

    def test_legacy_por_timing_maps_to_machine_when_tool_absent(self) -> None:
        from eos_sim.core.recipe_io import parse_legacy_recipe_text

        txt = """
[GLOBAL]
spin_direction = ccw
[PHYSICS_SYSTEM]
TRANSITION_ARM_SPEED_RATIO = 0.65
ARM_CHANGE_PAUSE_TIME = 1.75
CENTER_PAUSE_TIME = 0.45
PRE_GRID_SIZE = 8.0
PRE_Q_REF = 1200.0
PRE_GAMMA_BASE = 0.002
PRE_DEFECT_CALI = 12.0
PRE_TRANS_SENSITIVITY = 80.0
CHARGING_RPM_FACTOR = 9.0
CHARGING_SPRAY_RADIUS = 3.5
CHARGING_BASE_SPIN_DECAY = 4.0
KPFM_CAPACITANCE = 2.0e-10
CHARGING_EFFICIENCY = -2.5e-4
[PROCESS_1]
dispense_arm = Arm 1
flow_rate = 1000
total_duration = 5.0
start_from_center = False
spin_mode = Simple
simple_rpm = 300
steps = 1
step_1_pos = 0
step_1_speed = 0
"""
        bundle = parse_legacy_recipe_text(txt)
        assert bundle.machine_config.transition_arm_speed_ratio == pytest.approx(0.65)
        assert bundle.machine_config.arm_change_pause_s == pytest.approx(1.75)
        assert bundle.machine_config.center_pause_s == pytest.approx(0.45)
        assert bundle.sim_config.charging_efficiency == pytest.approx(2.5e-4)


class TestLegacyCSVAndCompatibility:
    def test_import_legacy_csv_with_excel_padding_dns_and_all_arms(self, tmp_path: Path) -> None:
        csv_content = "\n".join(
            [
                "[GLOBAL],,,",
                "spin_direction,cw,,",
                "water_setting_mode,Manual,,",
                "viscosity,2.4,,",
                "surface_tension,21.7,,",
                "evaporation_rate,5.0,,",
                "flow_rate_arm_2,900,,",
                "",
                "[PHYSICS_SYSTEM],,,",
                "MAX_NOZZLE_SPEED_MMS,366.0,,",
                "FLUID_CONDUCTIVITY,6.0e-6,,",
                "FLUID_RELATIVE_PERMITTIVITY,18.0,,",
                "PRE_ALPHA,0.0,,",
                "",
                "[PROCESS_1],,,",
                "dispense_arm,Arm 3,,",
                "flow_rate,1200,,",
                "total_duration,8.0,,",
                "start_from_center,True,,",
                "spin_mode,Speed Ramp,,",
                "start_rpm,200,,",
                "end_rpm,800,,",
                "steps,2,,",
                "step_1_pos,-40,,",
                "step_1_speed,50,,",
                "step_2_pos,30,,",
                "step_2_speed,50,,",
                "",
                "[PROCESS_2],,,",
                "dispense_arm,Arm 2,,",
                "total_duration,5.0,,",
                "start_from_center,False,,",
                "spin_mode,Simple,,",
                "simple_rpm,500,,",
                "steps,1,,",
                "step_1_pos,0,,",
                "step_1_speed,0,,",
                "",
                "[PROCESS_3],,,",
                "dispense_arm,None,,",
                "flow_rate,0,,",
                "total_duration,10.0,,",
                "start_from_center,False,,",
                "spin_mode,Simple,,",
                "simple_rpm,1500,,",
                "",
                "[TUNING_PARAMETERS],,,",
                "ETCHING_GLOBAL_SCALE,2.5,,",
            ]
        )
        csv_path = tmp_path / "legacy_dns.csv"
        csv_path.write_text(csv_content, encoding="utf-8-sig")

        bundle = load_legacy_recipe(csv_path)
        assert bundle.machine_config.name == "DNS"
        assert bundle.machine_config.max_nozzle_speed_mms == pytest.approx(366.0)
        assert bundle.recipe.spin_dir == "cw"
        assert bundle.sim_config.etching_global_scale == pytest.approx(2.5)
        assert bundle.sim_config.pre_alpha == pytest.approx(0.0)
        assert len(bundle.recipe.processes) == 3

        p1, p2, p3 = bundle.recipe.processes
        assert p1.arm_id == 3
        assert p1.start_from_center is True
        assert p1.spin_params == SpinParams(mode="Speed Ramp", start_rpm=200.0, end_rpm=800.0)
        assert p1.fluid.viscosity_mpa_s == pytest.approx(2.4)
        assert p1.fluid.surface_tension_mn_m == pytest.approx(21.7)
        assert p1.fluid.evaporation_rate_um_s == pytest.approx(5.0)
        assert p1.fluid.conductivity_s_m == pytest.approx(6.0e-6)
        assert p1.fluid.relative_permittivity == pytest.approx(18.0)

        # Legacy flow_rate_arm_2 fallback works when per-process flow_rate is omitted
        assert p2.arm_id == 2
        assert p2.flow_rate_ml_min == pytest.approx(900.0)
        assert p2.steps == [Step(pos=0.0, speed=0.0)]

        # Independent FluidProperties per Process
        p1.fluid.viscosity_mpa_s = 9.9
        assert p2.fluid.viscosity_mpa_s == pytest.approx(2.4)

        # Dry spin process
        assert p3.arm_id == 0
        assert p3.flow_rate_ml_min == pytest.approx(0.0)
        assert p3.steps == []

    def test_auto_water_mode_ignores_manual_fields(self) -> None:
        txt = "\n".join(
            [
                "[GLOBAL]",
                "spin_direction = ccw",
                "water_setting_mode = Auto",
                "viscosity = 99.0",
                "surface_tension = 10.0",
                "evaporation_rate = 50.0",
                "[PROCESS_1]",
                "dispense_arm = Arm 1",
                "flow_rate = 1000",
                "total_duration = 5",
                "steps = 1",
                "step_1_pos = 0",
                "step_1_speed = 0",
            ]
        )
        bundle = parse_legacy_recipe_text(txt, format_hint="txt", name="auto_test")
        fluid = bundle.recipe.processes[0].fluid
        assert fluid.viscosity_mpa_s == pytest.approx(1.0)
        assert fluid.surface_tension_mn_m == pytest.approx(72.3)
        assert fluid.evaporation_rate_um_s == pytest.approx(0.3)


class TestV2JsonRoundTripAndHeadlessIsolation:
    def test_v2_json_preserves_per_process_fluids(self, tmp_path: Path) -> None:
        recipe = Recipe(
            name="dhf_diw_ipa",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=10.0,
                    steps=[Step(pos=-80.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                    fluid=FluidProperties.dhf(),
                ),
                Process(
                    arm_id=2,
                    flow_rate_ml_min=1800.0,
                    total_duration_s=8.0,
                    steps=[Step(pos=-50.0, speed=80.0), Step(pos=20.0, speed=80.0)],
                    fluid=FluidProperties.diw(),
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=12.0,
                    spin_params=SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=1500.0),
                    fluid=FluidProperties.ipa(),
                ),
            ],
        )
        machine = MachineConfig.dns()
        cfg = SimConfig(grid_resolution=300)

        out_path = tmp_path / "recipe_v2.json"
        save_recipe_json(out_path, recipe, machine_config=machine, sim_config=cfg)
        loaded = load_recipe_json(out_path)

        assert loaded.recipe == recipe
        assert loaded.machine_config == machine
        assert loaded.sim_config == cfg

    def test_standalone_machine_config_json_roundtrip(self, tmp_path: Path) -> None:
        custom = MachineConfig.dns().with_max_nozzle_speed(320.0, name="FabTool")
        path = tmp_path / "machine_custom.json"
        save_machine_config_json(path, custom)
        restored = load_machine_config_json(path)
        assert restored == custom

    def test_headless_core_imports_zero_gui_frameworks(self) -> None:
        code = (
            "import sys, eos_sim, eos_sim.core, eos_sim.core.units, "
            "eos_sim.core.config, eos_sim.core.models, eos_sim.core.kinematics, "
            "eos_sim.core.recipe_io; "
            "forbidden = {'tkinter', '_tkinter', 'streamlit', 'PyQt5', 'PyQt6', 'PySide6', 'matplotlib'}; "
            "found = sorted(forbidden & set(sys.modules)); "
            "assert not found, f'Forbidden GUI imports detected: {found}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout


class TestRecipeExportHelpers:
    def test_serialize_recipe_json_matches_save_recipe_json(self, tmp_path: Path) -> None:
        recipe = Recipe(
            name="export_test",
            spin_dir="cw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=6.0,
                    steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=60.0)],
                    fluid=FluidProperties.ipa(),
                )
            ],
        )
        machine = MachineConfig.dns()
        cfg = SimConfig(grid_resolution=150)

        text = serialize_recipe_json(recipe, machine_config=machine, sim_config=cfg)
        out_path = tmp_path / "out.json"
        save_recipe_json(out_path, recipe, machine_config=machine, sim_config=cfg)

        assert out_path.read_text(encoding="utf-8") == text
        loaded = load_recipe_json(out_path)
        assert loaded.recipe == recipe
        assert loaded.machine_config == machine
        assert loaded.sim_config == cfg

    def test_format_legacy_recipe_text_and_save_roundtrip(self, tmp_path: Path) -> None:
        custom_fluid = FluidProperties(
            name="CustomFluid",
            viscosity_mpa_s=2.2,
            surface_tension_mn_m=24.5,
            evaporation_rate_um_s=4.0,
            conductivity_s_m=1.2e-6,
            relative_permittivity=21.0,
        )
        recipe = Recipe(
            name="legacy_rt",
            spin_dir="cw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1400.0,
                    total_duration_s=8.5,
                    start_from_center=True,
                    spin_params=SpinParams(mode="Simple", rpm=450.0),
                    steps=[Step(pos=-70.0, speed=25.0), Step(pos=15.0, speed=75.0)],
                    fluid=custom_fluid,
                ),
                Process(
                    arm_id=2,
                    flow_rate_ml_min=900.0,
                    total_duration_s=5.0,
                    start_from_center=False,
                    spin_params=SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=1200.0),
                    steps=[Step(pos=-20.0, speed=50.0)],
                    fluid=custom_fluid.copy(),
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=10.0,
                    start_from_center=False,
                    spin_params=SpinParams(mode="Simple", rpm=1800.0),
                    steps=[],
                    fluid=custom_fluid.copy(),
                ),
            ],
        )
        machine = replace(
            MachineConfig.eos().with_max_nozzle_speed(310.0, name="Custom"),
            transition_arm_speed_ratio=0.75,
        )
        cfg = SimConfig(
            etching_saturation_thickness_um=3.5,
            pre_defect_count=5000,
            charging_efficiency=2.5e-5,
        )

        txt = format_legacy_recipe_text(recipe, machine_config=machine, sim_config=cfg)
        parsed = parse_legacy_recipe_text(txt, format_hint="txt", name="legacy_rt")

        assert parsed.recipe.spin_dir == "cw"
        assert parsed.machine_config.name == "Custom"
        assert parsed.machine_config.max_nozzle_speed_mms == pytest.approx(310.0)
        assert parsed.machine_config.transition_arm_speed_ratio == pytest.approx(0.75)
        assert parsed.sim_config.etching_saturation_thickness_um == pytest.approx(3.5)
        assert parsed.sim_config.pre_defect_count == 5000
        assert parsed.sim_config.charging_efficiency == pytest.approx(2.5e-5)

        legacy_neg_txt = txt.replace("CHARGING_EFFICIENCY=2.5e-05", "CHARGING_EFFICIENCY=-2.5e-05")
        parsed_neg = parse_legacy_recipe_text(legacy_neg_txt, format_hint="txt", name="legacy_neg")
        assert parsed_neg.sim_config.charging_efficiency == pytest.approx(2.5e-5)

        assert len(parsed.recipe.processes) == 3
        p1, p2, p3 = parsed.recipe.processes
        assert p1.arm_id == 1
        assert p1.flow_rate_ml_min == pytest.approx(1400.0)
        assert p1.total_duration_s == pytest.approx(8.5)
        assert p1.start_from_center is True
        assert p1.spin_params == SpinParams(mode="Simple", rpm=450.0)
        assert p1.steps == [Step(pos=-70.0, speed=25.0), Step(pos=15.0, speed=75.0)]
        assert p1.fluid.viscosity_mpa_s == pytest.approx(2.2)
        assert p1.fluid.surface_tension_mn_m == pytest.approx(24.5)
        assert p1.fluid.evaporation_rate_um_s == pytest.approx(4.0)
        assert p1.fluid.conductivity_s_m == pytest.approx(1.2e-6)
        assert p1.fluid.relative_permittivity == pytest.approx(21.0)

        assert p2.arm_id == 2
        assert p2.spin_params == SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=1200.0)
        assert p2.steps == [Step(pos=-20.0, speed=50.0)]

        assert p3.arm_id == 0
        assert p3.flow_rate_ml_min == pytest.approx(0.0)
        assert p3.steps == []

        txt_path = tmp_path / "legacy_rt.txt"
        save_legacy_recipe_txt(txt_path, recipe, machine_config=machine, sim_config=cfg)
        loaded = load_legacy_recipe(txt_path)
        assert loaded.recipe.name == "legacy_rt"
        assert loaded.machine_config.max_nozzle_speed_mms == pytest.approx(310.0)
        assert len(loaded.recipe.processes) == 3

        # Unified load_recipe_bundle & in-memory parse_recipe_bytes / parse_recipe_json_text
        json_text = serialize_recipe_json(recipe, machine_config=machine, sim_config=cfg)
        json_path = tmp_path / "bundle.json"
        json_path.write_text(json_text, encoding="utf-8")

        from_json_text = parse_recipe_json_text(json_text)
        from_json_path = load_recipe_bundle(json_path)
        from_txt_path = load_recipe_bundle(txt_path)
        assert from_json_text.recipe.name == from_json_path.recipe.name == recipe.name
        assert from_txt_path.recipe.name == "legacy_rt"

        bom_json_bytes = b"\xef\xbb\xbf" + json_text.encode("utf-8")
        from_json_bytes = parse_recipe_bytes("uploaded.json", bom_json_bytes)
        from_txt_bytes = parse_recipe_bytes("my_upload.txt", txt.encode("utf-8"))
        csv_text = txt.replace(" = ", ",")
        from_csv_bytes = parse_recipe_bytes("my_upload.csv", csv_text.encode("utf-8"))

        assert from_json_bytes.recipe.name == recipe.name
        assert from_json_bytes.sim_config.pre_defect_count == 5000
        assert from_txt_bytes.recipe.name == "my_upload"
        assert from_csv_bytes.recipe.name == "my_upload"
        assert len(from_csv_bytes.recipe.processes) == 3


def test_legacy_por_txt_malformed_timing_values_fall_back_to_defaults() -> None:
    from eos_sim.core.recipe_io import parse_legacy_recipe_text

    txt = "\n".join(
        [
            "TRANSITION_ARM_SPEED_RATIO = not_a_number",
            "ARM_CHANGE_PAUSE_TIME = ",
            "CENTER_PAUSE_TIME = invalid",
            "[PROCESS_1]",
            "arm_id = 1",
            "flow_rate_ml_min = 1000",
            "total_duration_s = 2.0",
            "rpm = 500",
        ]
    )
    bundle = parse_legacy_recipe_text(txt, name="malformed_timing")
    defaults = MachineConfig.eos()
    assert bundle.machine_config.transition_arm_speed_ratio == pytest.approx(
        defaults.transition_arm_speed_ratio
    )
    assert bundle.machine_config.arm_change_pause_s == pytest.approx(defaults.arm_change_pause_s)
    assert bundle.machine_config.center_pause_s == pytest.approx(defaults.center_pause_s)
