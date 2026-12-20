"""Behavior tests for the Physics Setup view-model (no Streamlit)."""

from __future__ import annotations

from pathlib import Path

import pytest

from eos_sim.core import FluidProperties, WaferGeometry
from eos_sim.ui.physics_setup import derive_readouts


class TestDeriveReadouts:
    def test_wafer_readout_reports_kpfm_capacitance_and_positive_hcrit(self) -> None:
        wafer = WaferGeometry(
            name="w", contact_angle_deg=45.0, oxide_thickness_nm=1.0, oxide_rel_permittivity=3.9
        )

        out = derive_readouts("wafer", wafer)

        # eps0 * 3.9 / 1 nm = 8.854187817e-12 * 3.9 / 1e-9 ≈ 0.034531 F/m^2
        assert out["c_kpfm_f_m2"] == pytest.approx(0.034531, rel=1e-3)
        assert out["h_crit_m"] > 0.0

    def test_wafer_hcrit_grows_with_contact_angle(self) -> None:
        hydrophilic = derive_readouts("wafer", WaferGeometry(name="a", contact_angle_deg=10.0))
        hydrophobic = derive_readouts("wafer", WaferGeometry(name="b", contact_angle_deg=90.0))

        assert hydrophobic["h_crit_m"] > hydrophilic["h_crit_m"]

    def test_fluid_readout_at_reference_temperature_equals_base_values(self) -> None:
        ipa = FluidProperties(
            name="ipa", solvent_type="organic", temperature_c=23.0, viscosity_mpa_s=2.2,
            evaporation_rate_um_s=3.0, etch_activity=0.0, auto_temp_scaling=True,
        )

        out = derive_readouts("fluid", ipa)

        assert out["mu_mpa_s"] == pytest.approx(2.2)
        assert out["e0_um_s"] == pytest.approx(3.0)
        assert out["a_eff"] == 0.0
        assert out["sigma_mn_m"] == pytest.approx(ipa.surface_tension_mn_m)
        assert out["dlvo_repulsion"] == pytest.approx(0.0)

    def test_fluid_readout_scales_with_temperature_only_when_auto_scaling_enabled(self) -> None:
        hot = FluidProperties(name="h", temperature_c=60.0, viscosity_mpa_s=0.93,
                              evaporation_rate_um_s=0.3, etch_activity=1.0, auto_temp_scaling=True)
        fixed = FluidProperties(name="f", temperature_c=60.0, viscosity_mpa_s=0.93,
                                evaporation_rate_um_s=0.3, etch_activity=1.0, auto_temp_scaling=False)

        scaled = derive_readouts("fluid", hot)
        unscaled = derive_readouts("fluid", fixed)

        assert scaled["mu_mpa_s"] < 0.93
        assert scaled["e0_um_s"] > 0.3
        assert scaled["a_eff"] > 1.0
        assert scaled["sigma_mn_m"] < hot.surface_tension_mn_m
        assert scaled["dlvo_repulsion"] == pytest.approx(hot.dlvo_repulsion_factor())
        assert unscaled["mu_mpa_s"] == pytest.approx(0.93)
        assert unscaled["e0_um_s"] == pytest.approx(0.3)
        assert unscaled["a_eff"] == pytest.approx(1.0)
        assert unscaled["sigma_mn_m"] == pytest.approx(fixed.surface_tension_mn_m)

    def test_tool_readout_reports_impingement_radius(self) -> None:
        from eos_sim.core import MachineConfig

        tool = MachineConfig(name="t", nozzle_radius_mm=2.0, nozzle_z_height_mm=15.0)

        out = derive_readouts("tool", tool)

        # r_imp = 2.0 + 0.2 * 15.0 = 5.0 mm
        assert out["r_imp_mm"] == pytest.approx(5.0)

    def test_environment_has_no_derived_readouts(self) -> None:
        from eos_sim.core import EnvironmentProperties

        assert derive_readouts("environment", EnvironmentProperties(name="e")) == {}


class TestPresetActions:
    def _lib(self, tmp_path):
        from eos_sim.core import PresetLibrary

        return PresetLibrary(tmp_path / "presets.json")

    def test_new_preset_creates_uniquely_named_copy_of_base(self, tmp_path) -> None:
        from eos_sim.ui.physics_setup import new_preset

        lib = self._lib(tmp_path)
        first = new_preset(lib, "fluid", base_name="IPA")
        second = new_preset(lib, "fluid", base_name="IPA")

        assert first.ok and second.ok
        assert first.active_name != second.active_name
        assert first.active_name in lib.list_preset_names("fluid")
        assert lib.get_preset("fluid", first.active_name).viscosity_mpa_s == pytest.approx(2.2)

    def test_save_preset_with_rename_persists_and_reports_collision_as_error(self, tmp_path) -> None:
        from dataclasses import replace

        from eos_sim.ui.physics_setup import save_preset

        lib = self._lib(tmp_path)
        ipa = lib.get_preset("fluid", "IPA")

        ok = save_preset(lib, "fluid", replace(ipa, name="IPA Hot", temperature_c=40.0), previous_name="IPA")
        assert ok.ok and ok.active_name == "IPA Hot"
        assert "IPA" not in lib.list_preset_names("fluid")

        clash = save_preset(lib, "fluid", replace(ipa, name="DIW"), previous_name="IPA Hot")
        assert not clash.ok
        assert "already exists" in clash.message
        assert "IPA Hot" in lib.list_preset_names("fluid")

    def test_delete_last_preset_returns_error_result_instead_of_raising(self, tmp_path) -> None:
        from eos_sim.ui.physics_setup import delete_preset

        lib = self._lib(tmp_path)
        names = lib.list_preset_names("environment")
        for name in names[:-1]:
            assert delete_preset(lib, "environment", name).ok

        result = delete_preset(lib, "environment", names[-1])

        assert not result.ok
        assert "at least one" in result.message
        assert lib.list_preset_names("environment") == [names[-1]]
        assert result.active_name == names[-1]

    def test_delete_returns_neighbour_as_next_active_preset(self, tmp_path) -> None:
        from eos_sim.ui.physics_setup import delete_preset

        lib = self._lib(tmp_path)
        names = lib.list_preset_names("wafer")

        result = delete_preset(lib, "wafer", names[0])

        assert result.ok
        assert result.active_name == names[1]

    def test_reset_requires_confirmation_and_only_touches_active_category(self, tmp_path) -> None:
        from eos_sim.core import DEFAULT_FLUID_PRESETS, WaferGeometry
        from eos_sim.ui.physics_setup import reset_category

        lib = self._lib(tmp_path)
        lib.upsert_preset("wafer", WaferGeometry(name="Custom Wafer"))
        lib.delete_preset("fluid", "SC1")

        refused = reset_category(lib, "fluid", confirmed=False)
        assert not refused.ok
        assert "SC1" not in lib.list_preset_names("fluid")

        done = reset_category(lib, "fluid", confirmed=True)
        assert done.ok
        assert lib.list_preset_names("fluid") == list(DEFAULT_FLUID_PRESETS.keys())
        assert "Custom Wafer" in lib.list_preset_names("wafer")


class TestApplyActiveSelection:
    def test_selection_updates_active_keys_and_machine_config_wafer(self) -> None:
        from eos_sim.core import EnvironmentProperties, MachineConfig
        from eos_sim.ui.physics_setup import apply_active_selection

        state: dict = {"machine_config": MachineConfig.eos()}
        wafer = WaferGeometry(name="Custom", contact_angle_deg=33.0)
        fluid = FluidProperties(name="F")
        env = EnvironmentProperties(name="E")

        apply_active_selection(state, "wafer", wafer)
        apply_active_selection(state, "fluid", fluid)
        apply_active_selection(state, "environment", env)

        assert state["active_wafer"] == wafer
        assert state["active_fluid"] == fluid
        assert state["active_environment"] == env
        assert state["machine_config"].wafer == wafer

    def test_selecting_tool_keeps_active_wafer_and_sets_machine_config(self) -> None:
        from eos_sim.core import MachineConfig
        from eos_sim.ui.physics_setup import apply_active_selection

        wafer = WaferGeometry(name="Custom", contact_angle_deg=33.0)
        state: dict = {"active_wafer": wafer}
        dns = MachineConfig.dns()

        apply_active_selection(state, "tool", dns)

        assert state["active_tool"] == dns
        assert state["machine_config"].max_nozzle_speed_mms == dns.max_nozzle_speed_mms
        assert state["machine_config"].wafer == wafer


class TestPageRegistryAndRender:
    def test_workspace_pages_list_physics_setup_above_recipe_editor(self) -> None:
        from eos_sim.ui.app import WORKSPACE_PAGES

        assert "Physics Setup" in WORKSPACE_PAGES
        assert WORKSPACE_PAGES.index("Physics Setup") < WORKSPACE_PAGES.index("Recipe Editor")

    def test_physics_setup_page_renders_four_tabs_without_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("HOME", str(tmp_path))
        at = AppTest.from_function(_physics_setup_script, default_timeout=30)
        at.run()

        assert not at.exception
        assert [t.label for t in at.tabs] == ["Wafer", "Fluid", "Tool", "Environment"]

    def test_physics_setup_buttons_do_not_raise_widget_state_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("HOME", str(tmp_path))
        at = AppTest.from_function(_physics_setup_script, default_timeout=30)
        at.run()
        assert not at.exception

        # Click "+ New" on the Wafer tab -> appends _1
        base_name = at.tabs[0].selectbox[0].value
        at.tabs[0].button[0].click().run()
        assert not at.exception
        assert at.tabs[0].selectbox[0].value == f"{base_name}_1"

        # Click "Save" without changing name -> auto-renames to avoid overwrite
        at.tabs[0].button[1].click().run()
        assert not at.exception
        assert at.tabs[0].selectbox[0].value == f"{base_name}_1_1"

        # Click "Delete" on the newly created Wafer preset
        at.tabs[0].button[2].click().run()
        assert not at.exception

        # Check "Confirm reset" and click "Reset to Original Presets"
        at.tabs[0].checkbox[0].check().run()
        at.tabs[0].button[3].click().run()
        assert not at.exception
        assert at.tabs[0].checkbox[0].value is False

    def test_live_preview_bundle_updates_h_crit_um_with_wafer(self) -> None:
        from eos_sim.core import MachineConfig, Process, Recipe, SimConfig, SpinParams, Step, WaferGeometry
        from eos_sim.physics.preview import build_live_preview_bundle

        recipe = Recipe(
            name="test",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-50.0, speed=50.0), Step(pos=50.0, speed=50.0)],
                )
            ],
        )
        cfg = SimConfig()
        m_hydrophilic = MachineConfig.eos()
        m_hydrophobic = MachineConfig(
            name="EOS",
            wafer=WaferGeometry(name="Bare Si", contact_angle_deg=75.0),
        )

        b1 = build_live_preview_bundle(recipe, m_hydrophilic, cfg, include_film=False)
        b2 = build_live_preview_bundle(recipe, m_hydrophobic, cfg, include_film=False)

        assert b2.wafer["h_crit_um"] > b1.wafer["h_crit_um"]
        assert b1.wafer["h_crit_um"] != pytest.approx(3.0)

    def test_physics_setup_inputs_and_readouts_have_help_tooltips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("HOME", str(tmp_path))
        at = AppTest.from_function(_physics_setup_script, default_timeout=30)
        at.run()
        assert not at.exception

        for tab in at.tabs:
            for sb in tab.selectbox:
                assert sb.help, f"Missing help on selectbox {sb.label}"
            for ti in tab.text_input:
                assert ti.help, f"Missing help on text_input {ti.label}"
            for ni in tab.number_input:
                assert ni.help, f"Missing help on number_input {ni.label}"
            for cb in tab.checkbox:
                assert cb.help, f"Missing help on checkbox {cb.label}"
            for mt in tab.metric:
                assert mt.help, f"Missing help on metric {mt.label}"

        wafer_labels = {ni.label for ni in at.tabs[0].number_input}
        assert "Water Contact Angle (deg)" in wafer_labels

        fluid_inputs = {ni.label for ni in at.tabs[1].number_input}
        assert "ph" in fluid_inputs

        fluid_metrics = {mt.label for mt in at.tabs[1].metric}
        assert any("σ(T)" in lbl for lbl in fluid_metrics)
        assert any("DLVO" in lbl for lbl in fluid_metrics)


class TestToolEditorViewModel:
    def test_add_remove_arm_and_enforce_minimum_one(self) -> None:
        from eos_sim.core import MachineConfig
        from eos_sim.ui.physics_setup import add_tool_arm, remove_tool_arm

        treos = MachineConfig.treos()
        assert set(treos.arms.keys()) == {1, 2}

        with_arm3 = add_tool_arm(treos)
        assert set(treos.arms.keys()) == {1, 2}
        assert set(with_arm3.arms.keys()) == {1, 2, 3}
        assert with_arm3.arms[3].arm_id == 3
        assert with_arm3.arms[3].arm_length_mm > 0.0

        eos = MachineConfig.eos()
        with_arm4 = add_tool_arm(eos)
        assert set(with_arm4.arms.keys()) == {1, 2, 3, 4}
        assert with_arm4.arms[4].arm_id == 4

        only_arm1 = remove_tool_arm(treos, 2)
        assert set(only_arm1.arms.keys()) == {1}

        with pytest.raises(KeyError):
            remove_tool_arm(only_arm1, 99)

        with pytest.raises(ValueError, match="at least 1"):
            remove_tool_arm(only_arm1, 1)

    def test_set_arm_side_nozzle_toggle(self) -> None:
        from eos_sim.core import MachineConfig
        from eos_sim.ui.physics_setup import set_arm_side_nozzle

        arm1 = MachineConfig.treos().arms[1]
        assert arm1.has_side_nozzle is False

        enabled = set_arm_side_nozzle(
            arm1,
            enabled=True,
            length_mm=77.8,
            angle_offset_deg=60.0,
            branch_dist_mm=215.5,
        )
        assert enabled.has_side_nozzle is True
        assert enabled.side_arm_length_mm == pytest.approx(77.8)
        assert enabled.side_arm_angle_offset_deg == pytest.approx(60.0)
        assert enabled.side_arm_branch_dist_mm == pytest.approx(215.5)

        disabled = set_arm_side_nozzle(enabled, enabled=False)
        assert disabled.has_side_nozzle is False
        assert disabled.side_arm_length_mm is None
        assert disabled.side_arm_angle_offset_deg is None
        assert disabled.side_arm_branch_dist_mm is None

    def test_tool_tab_add_delete_arm_and_side_nozzle_toggle_render(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from streamlit.testing.v1 import AppTest

        monkeypatch.setenv("HOME", str(tmp_path))
        at = AppTest.from_function(_physics_setup_script, default_timeout=30)
        at.run()
        assert not at.exception

        tool_tab = at.tabs[2]
        assert "TREOS" in tool_tab.selectbox[0].options
        tool_tab.selectbox[0].select("TREOS").run()
        assert not at.exception

        tool_tab = at.tabs[2]
        side_cbs = [cb for cb in tool_tab.checkbox if cb.label == "Has Side Nozzle"]
        assert len(side_cbs) == 2
        assert side_cbs[0].value is False
        assert side_cbs[1].value is True

        # Add Arm -> 3 arms
        add_btn = next(b for b in tool_tab.button if b.label == "+ Add Arm")
        add_btn.click().run()
        assert not at.exception
        tool_tab = at.tabs[2]
        side_cbs = [cb for cb in tool_tab.checkbox if cb.label == "Has Side Nozzle"]
        assert len(side_cbs) == 3

        # Delete arms until 1 remains, then verify Delete Arm is disabled
        for expected_remaining in (2, 1):
            del_btn = next(b for b in at.tabs[2].button if b.label == "Delete Arm")
            del_btn.click().run()
            assert not at.exception
            side_cbs = [cb for cb in at.tabs[2].checkbox if cb.label == "Has Side Nozzle"]
            assert len(side_cbs) == expected_remaining

        last_del_btn = next(b for b in at.tabs[2].button if b.label == "Delete Arm")
        assert last_del_btn.disabled is True


def _physics_setup_script() -> None:
    from eos_sim.ui.app import _init_session_state, _render_physics_setup_page

    _init_session_state()
    _render_physics_setup_page()
