"""End-to-end verification and regression tests for the TREOS dual-nozzle workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import build_kinematics_timeline, find_incompatible_process_arms
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SideNozzleSpec,
    SpinParams,
    Step,
)
from eos_sim.core.recipe_io import (
    load_machine_config_json,
    load_recipe_json,
    parse_recipe_json_text,
    save_machine_config_json,
    save_recipe_json,
    serialize_recipe_json,
)
from eos_sim.physics.charging import ChargingModule, ChargingResult
from eos_sim.physics.etching import EtchingModule, EtchingResult
from eos_sim.physics.pre import PREModule, PREResult
from eos_sim.physics.preview import build_live_preview_bundle
from eos_sim.physics.runner import run_simulation
from eos_sim.reporting.export import render_film_summary_png
from eos_sim.reporting.live_export import (
    render_live_liquid_film_video_mp4,
    render_live_moving_pattern_png,
    render_live_preview_video_mp4,
)
from eos_sim.ui.physics_setup import apply_active_selection


def _build_treos_five_stage_recipe() -> Recipe:
    """Arm 1 -> Arm 2 Main only -> Arm 2 Side only -> Arm 2 Both -> Dry Spin."""
    etch_fluid = FluidProperties(
        name="HF Etch",
        density_kg_m3=1010.0,
        viscosity_mpa_s=1.05,
        surface_tension_mn_m=68.0,
        evaporation_rate_um_s=0.05,
        etch_activity=1.0,
        ph=2.5,
        conductivity_s_m=0.05,
    )
    diw = FluidProperties.diw()
    return Recipe(
        name="TREOS_5Stage_E2E",
        spin_dir="ccw",
        processes=[
            # 1. Arm 1 single nozzle
            Process(
                arm_id=1,
                flow_rate_ml_min=900.0,
                side_flow_rate_ml_min=0.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Simple", start_rpm=600.0, end_rpm=600.0),
                steps=[Step(pos=0.0, speed=0.0)],
                fluid=etch_fluid,
            ),
            # 2. Arm 2 Main nozzle only
            Process(
                arm_id=2,
                flow_rate_ml_min=1000.0,
                side_flow_rate_ml_min=0.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Simple", start_rpm=800.0, end_rpm=800.0),
                steps=[Step(pos=0.0, speed=20.0), Step(pos=20.0, speed=20.0)],
                fluid=etch_fluid,
            ),
            # 3. Arm 2 Side nozzle only
            Process(
                arm_id=2,
                flow_rate_ml_min=0.0,
                side_flow_rate_ml_min=500.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Simple", start_rpm=800.0, end_rpm=800.0),
                steps=[Step(pos=0.0, speed=20.0), Step(pos=15.0, speed=20.0)],
                fluid=diw,
            ),
            # 4. Arm 2 Both nozzles (Main + Side)
            Process(
                arm_id=2,
                flow_rate_ml_min=1000.0,
                side_flow_rate_ml_min=500.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Speed Ramp", start_rpm=800.0, end_rpm=1200.0),
                steps=[Step(pos=-10.0, speed=25.0), Step(pos=10.0, speed=25.0)],
                fluid=diw,
            ),
            # 5. Dry Spin
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                side_flow_rate_ml_min=0.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Simple", start_rpm=2000.0, end_rpm=2000.0),
                steps=[],
                fluid=diw,
            ),
        ],
    )


def _fast_sim_config() -> SimConfig:
    return SimConfig(
        grid_resolution=32,
        output_fps=5.0,
    )


def _assert_valid_png(path: Path) -> None:
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 8
    assert data.startswith(b"\x89PNG\r\n\x1a\n")


def _assert_valid_mp4(path: Path) -> None:
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > 12
    assert b"ftyp" in data[:32]


@pytest.fixture(scope="module")
def treos_five_stage_sim_result() -> Any:
    """Run the 5-stage TREOS simulation once for the module's E2E tests."""
    recipe = _build_treos_five_stage_recipe()
    machine = MachineConfig.treos()
    cfg = _fast_sim_config()
    return run_simulation(
        recipe,
        machine_config=machine,
        sim_config=cfg,
        modules=[EtchingModule(), PREModule(), ChargingModule()],
        dt_macro_s=0.2,
    )


class TestTreosEndToEndWorkflow:
    """E2E verification of a 5-stage TREOS recipe across physics, preview, and exports."""

    def test_full_multistage_physics_simulation(
        self, treos_five_stage_sim_result: Any
    ) -> None:
        result = treos_five_stage_sim_result
        cfg = _fast_sim_config()
        expected_shape = (cfg.grid_resolution, cfg.grid_resolution)

        # Liquid output sanity
        assert result.final_film_thickness_um.shape == expected_shape
        assert np.all(np.isfinite(result.final_film_thickness_um))
        assert np.all(result.final_film_thickness_um >= 0.0)
        assert float(np.max(result.final_film_thickness_um)) > 0.0
        assert 0.0 <= result.final_wet_coverage_pct <= 100.0
        assert len(result.time_series.time_s) > 1
        assert len(result.keyframes) > 0

        # Coupled physics outputs present and physically valid
        assert "etching" in result.module_outputs
        assert "pre" in result.module_outputs
        assert "charging" in result.module_outputs

        etch_res = result.module_outputs["etching"]
        assert isinstance(etch_res, EtchingResult)
        assert etch_res.final_etch_amount.shape == expected_shape
        assert np.all(np.isfinite(etch_res.final_etch_amount))
        assert np.all(etch_res.final_etch_amount >= 0.0)
        assert float(np.max(etch_res.final_etch_amount)) > 0.0

        pre_res = result.module_outputs["pre"]
        assert isinstance(pre_res, PREResult)
        assert pre_res.final_cleaning_dose.shape == expected_shape
        assert np.all(np.isfinite(pre_res.final_cleaning_dose))
        assert np.all(pre_res.final_cleaning_dose >= 0.0)
        assert 0.0 <= pre_res.overall_pre_pct <= 100.0

        chg_res = result.module_outputs["charging"]
        assert isinstance(chg_res, ChargingResult)
        assert chg_res.final_surface_potential_v.shape == expected_shape
        assert np.all(np.isfinite(chg_res.final_surface_potential_v))

        # Verify keyframes cover Arm 1, Arm 2 (main/side/both + side tip), and Dry Spin
        arm_ids = {kf.active_arm_id for kf in result.keyframes}
        assert {0, 1, 2}.issubset(arm_ids)
        assert any(kf.side_nozzle_pos_wafer_mm is not None for kf in result.keyframes)
        assert any(
            kf.active_arm_id == 2
            and kf.flow_rate_ml_min == 0.0
            and kf.side_flow_rate_ml_min > 0.0
            for kf in result.keyframes
        )
        assert any(
            kf.active_arm_id == 2
            and kf.flow_rate_ml_min > 0.0
            and kf.side_flow_rate_ml_min > 0.0
            for kf in result.keyframes
        )

    def test_full_multistage_live_preview_and_exports(
        self, tmp_path: Path, treos_five_stage_sim_result: Any
    ) -> None:
        recipe = _build_treos_five_stage_recipe()
        machine = MachineConfig.treos()
        cfg = _fast_sim_config()

        bundle = build_live_preview_bundle(
            recipe,
            machine,
            cfg,
            fps=5.0,
            include_film=True,
            preview_grid_resolution=32,
        )
        payload = bundle.to_js_dict()

        assert payload["total_duration_s"] > 0.0
        assert len(payload["arms"]) == 2
        assert payload["arms"][1]["side_nozzle"] is not None
        assert any(v > 0.0 for v in payload["frames"]["side_flow"])
        assert any(v == 1 for v in payload["frames"]["side_spray"])
        assert any(v == 1 for v in payload["frames"]["main_spray"])

        # Side-only frame exists (main_spray == 0, side_spray == 1)
        side_only_frames = [
            i
            for i, (m, s) in enumerate(
                zip(payload["frames"]["main_spray"], payload["frames"]["side_spray"])
            )
            if m == 0 and s == 1
        ]
        assert len(side_only_frames) > 0

        # Both-nozzle frame exists (main_spray == 1, side_spray == 1)
        both_frames = [
            i
            for i, (m, s) in enumerate(
                zip(payload["frames"]["main_spray"], payload["frames"]["side_spray"])
            )
            if m == 1 and s == 1
        ]
        assert len(both_frames) > 0

        # Export Live Preview MP4
        preview_mp4 = render_live_preview_video_mp4(
            tmp_path / "treos_preview.mp4",
            bundle,
            show_film=True,
            playback_speed=4.0,
            output_fps=5.0,
            frame_size=(320, 240),
        )
        _assert_valid_mp4(preview_mp4)

        # Export Live Liquid Film MP4
        film_mp4 = render_live_liquid_film_video_mp4(
            tmp_path / "treos_film.mp4",
            bundle,
            playback_speed=4.0,
            output_fps=5.0,
            frame_size=(320, 240),
        )
        _assert_valid_mp4(film_mp4)

        # Export Moving Pattern PNG
        moving_png = render_live_moving_pattern_png(
            tmp_path / "treos_moving_pattern.png",
            bundle,
            image_size=(320, 240),
        )
        _assert_valid_png(moving_png)

        # Export Film Summary PNG reusing the module-scoped simulation result
        summary_png = render_film_summary_png(
            tmp_path / "treos_summary.png", treos_five_stage_sim_result
        )
        _assert_valid_png(summary_png)


class TestToolSwitchGuardrails:
    """EOS <-> TREOS tool switching preserves Recipe data and blocks incompatible runs."""

    def test_eos_arm3_recipe_preserved_and_blocked_on_treos(self) -> None:
        eos = MachineConfig.eos()
        treos = MachineConfig.treos()
        recipe = Recipe(
            name="EOS_Arm3",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=800.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", start_rpm=600.0, end_rpm=600.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                ),
                Process(
                    arm_id=3,
                    flow_rate_ml_min=1200.0,
                    side_flow_rate_ml_min=0.0,
                    total_duration_s=1.5,
                    spin_params=SpinParams(mode="Simple", start_rpm=900.0, end_rpm=900.0),
                    steps=[Step(pos=-5.0, speed=15.0), Step(pos=5.0, speed=15.0)],
                ),
            ],
        )

        # Initially valid on EOS
        assert find_incompatible_process_arms(recipe, eos) == []

        session_state: dict[str, Any] = {
            "active_tool": eos,
            "active_wafer": eos.wafer,
            "machine_config": eos,
            "recipe": recipe,
        }

        # Switch to TREOS
        apply_active_selection(session_state, "tool", treos)
        active_machine = session_state["machine_config"]
        assert active_machine.name == "TREOS"

        # Original Recipe data is completely preserved
        assert recipe.processes[1].arm_id == 3
        assert recipe.processes[1].flow_rate_ml_min == pytest.approx(1200.0)
        assert recipe.processes[1].total_duration_s == pytest.approx(1.5)
        assert recipe.processes[1].steps == [Step(pos=-5.0, speed=15.0), Step(pos=5.0, speed=15.0)]

        # Incompatibility detected and simulation blocked
        incompatible = find_incompatible_process_arms(recipe, active_machine)
        assert incompatible == [(1, 3)]

        with pytest.raises(ValueError, match="Arm 3"):
            run_simulation(recipe, machine_config=active_machine, sim_config=_fast_sim_config())

        # Switching back to EOS resolves the block cleanly
        apply_active_selection(session_state, "tool", eos)
        assert find_incompatible_process_arms(recipe, session_state["machine_config"]) == []

    def test_treos_side_flow_preserved_when_switching_to_eos(self) -> None:
        treos = MachineConfig.treos()
        eos = MachineConfig.eos()
        recipe = Recipe(
            name="TREOS_SideFlow",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=2,
                    flow_rate_ml_min=1000.0,
                    side_flow_rate_ml_min=450.0,
                    total_duration_s=0.5,
                    spin_params=SpinParams(mode="Simple", start_rpm=600.0, end_rpm=600.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                )
            ],
        )

        session_state: dict[str, Any] = {
            "active_tool": treos,
            "active_wafer": treos.wafer,
            "machine_config": treos,
            "recipe": recipe,
        }

        apply_active_selection(session_state, "tool", eos)
        assert recipe.processes[0].side_flow_rate_ml_min == pytest.approx(450.0)

        # On EOS (Arm 2 has no side nozzle), kinematics safely zeroes effective side flow
        assert find_incompatible_process_arms(recipe, session_state["machine_config"]) == []
        timeline = build_kinematics_timeline(
            recipe, session_state["machine_config"], _fast_sim_config()
        )
        running_sample = next(
            timeline.sample(iv.t_start_s + 0.5 * iv.duration_s)
            for iv in timeline.intervals
            if iv.state.value == "RUNNING_PROCESS"
        )
        assert running_sample.side_flow_rate_ml_min == pytest.approx(0.0)


class TestTreosRecipeJsonRoundTrip:
    """Recipe JSON export/import preserves side_flow_rate_ml_min and TREOS geometry."""

    def test_recipe_json_roundtrip_preserves_side_flow_and_treos_geometry(
        self, tmp_path: Path
    ) -> None:
        recipe = _build_treos_five_stage_recipe()
        treos = MachineConfig.treos()
        wafer = treos.wafer
        env = EnvironmentProperties.cleanroom_air()
        cfg = _fast_sim_config()

        # In-memory text round-trip
        json_text = serialize_recipe_json(
            recipe, machine_config=treos, sim_config=cfg, wafer=wafer, environment=env
        )
        raw_payload = json.loads(json_text)
        assert raw_payload["machine_config"]["name"] == "TREOS"
        assert raw_payload["machine_config"]["arms"]["2"]["side_arm_length_mm"] is not None

        parsed = parse_recipe_json_text(json_text)
        assert parsed.machine_config.name == "TREOS"
        assert set(parsed.machine_config.arms.keys()) == {1, 2}

        orig_arm2 = treos.arms[2]
        loaded_arm2 = parsed.machine_config.arms[2]
        assert loaded_arm2.pivot_mm == pytest.approx(orig_arm2.pivot_mm)
        assert loaded_arm2.arm_length_mm == pytest.approx(orig_arm2.arm_length_mm)
        assert loaded_arm2.home_mm == pytest.approx(orig_arm2.home_mm)
        assert isinstance(loaded_arm2.side_nozzle, SideNozzleSpec)
        assert orig_arm2.side_nozzle is not None
        assert loaded_arm2.side_nozzle == orig_arm2.side_nozzle

        # Verify every process's side_flow_rate_ml_min survived intact
        assert len(parsed.recipe.processes) == len(recipe.processes)
        for orig_p, loaded_p in zip(recipe.processes, parsed.recipe.processes):
            assert loaded_p.arm_id == orig_p.arm_id
            assert loaded_p.flow_rate_ml_min == pytest.approx(orig_p.flow_rate_ml_min)
            assert loaded_p.side_flow_rate_ml_min == pytest.approx(orig_p.side_flow_rate_ml_min)

        # File round-trip
        recipe_path = save_recipe_json(
            tmp_path / "treos_recipe.json",
            recipe,
            machine_config=treos,
            sim_config=cfg,
            wafer=wafer,
            environment=env,
        )
        loaded_bundle = load_recipe_json(recipe_path)
        assert loaded_bundle.machine_config.arms[2].side_nozzle == orig_arm2.side_nozzle
        assert [p.side_flow_rate_ml_min for p in loaded_bundle.recipe.processes] == pytest.approx(
            [0.0, 0.0, 500.0, 500.0, 0.0]
        )

    def test_machine_config_json_roundtrip_treos(self, tmp_path: Path) -> None:
        treos = MachineConfig.treos()
        out_path = save_machine_config_json(tmp_path / "treos_machine.json", treos)
        loaded = load_machine_config_json(out_path)
        assert loaded.name == "TREOS"
        assert set(loaded.arms.keys()) == {1, 2}
        assert loaded.arms[1].side_nozzle is None
        assert loaded.arms[2].side_nozzle == treos.arms[2].side_nozzle
