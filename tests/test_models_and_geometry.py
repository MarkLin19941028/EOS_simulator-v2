"""Tests for v2 domain models and dispense arm circular-arc geometry."""

from __future__ import annotations

import math
import numpy as np
import pytest

from eos_sim.core.models import (
    DispenseArm,
    FluidProperties,
    FluidPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    Process,
    Recipe,
    SpinParams,
    Step,
    WaferGeometry,
    WaferGeometrySI,
)


class TestWaferGeometry:
    def test_defaults_and_notch_rotation(self) -> None:
        wafer = WaferGeometry()
        assert wafer.diameter_mm == 300.0
        assert wafer.radius_mm == 150.0
        assert wafer.radius_m == pytest.approx(0.15)
        assert wafer.valid_radius_mm(edge_exclusion_mm=3.0) == pytest.approx(147.0)
        assert wafer.valid_radius_m(edge_exclusion_mm=3.0) == pytest.approx(0.147)

        notch_0 = wafer.notch_coords_mm(0.0)
        assert notch_0.shape == (3, 2)
        assert notch_0[0] == pytest.approx([150.0, 0.0])

        notch_90 = wafer.notch_coords_mm(math.pi / 2.0)
        assert notch_90[0] == pytest.approx([0.0, 150.0], abs=1e-9)

        wafer_si = wafer.to_si()
        assert isinstance(wafer_si, WaferGeometrySI)
        assert wafer_si.diameter_m == pytest.approx(0.30)
        assert wafer_si.radius_m == pytest.approx(0.15)
        assert wafer_si.notch_depth_m == pytest.approx(0.015)
        assert wafer_si.notch_half_width_m == pytest.approx(0.0075)

    def test_invalid_wafer_rejected(self) -> None:
        with pytest.raises(ValueError, match="diameter_mm"):
            WaferGeometry(diameter_mm=0.0)


class TestFluidProperties:
    def test_presets_and_to_si(self) -> None:
        diw = FluidProperties.diw()
        assert diw.name == "DIW"
        assert diw.viscosity_mpa_s == pytest.approx(1.0)
        assert diw.surface_tension_mn_m == pytest.approx(72.3)
        assert diw.evaporation_rate_um_s == pytest.approx(0.3)

        si = diw.to_si()
        assert isinstance(si, FluidPropertiesSI)
        assert si.density_kg_m3 == pytest.approx(998.0)
        assert si.viscosity_pa_s == pytest.approx(1e-3)
        assert si.surface_tension_n_m == pytest.approx(0.0723)
        assert si.evaporation_rate_m_s == pytest.approx(0.3e-6)

        ipa = FluidProperties.ipa()
        assert ipa.surface_tension_mn_m < diw.surface_tension_mn_m
        assert ipa.evaporation_rate_um_s == pytest.approx(3.0)

        dhf = FluidProperties.dhf()
        assert dhf.name == "DHF"
        assert dhf.evaporation_rate_um_s == pytest.approx(0.3)

    def test_independent_instances_per_process(self) -> None:
        p1 = Process(arm_id=1, flow_rate_ml_min=1000.0, total_duration_s=5.0)
        p2 = Process(arm_id=1, flow_rate_ml_min=1000.0, total_duration_s=5.0)
        p1.fluid.viscosity_mpa_s = 2.5
        assert p2.fluid.viscosity_mpa_s == pytest.approx(1.0)


class TestDispenseArmAndMachineConfig:
    def test_all_three_arms_on_circular_arc(self) -> None:
        eos = MachineConfig.eos()
        assert eos.name == "EOS"
        assert eos.max_nozzle_speed_mms == pytest.approx(250.0)
        assert set(eos.arms.keys()) == {1, 2, 3}

        for arm_id in (1, 2, 3):
            arm = eos.arms[arm_id]
            assert isinstance(arm, DispenseArm)
            p_start = arm.percent_to_coords_mm(-100.0)
            p_end = arm.percent_to_coords_mm(100.0)
            assert np.linalg.norm(p_start - arm.pivot_np) == pytest.approx(
                arm.arm_length_mm, abs=1e-9
            )
            assert np.linalg.norm(p_end - arm.pivot_np) == pytest.approx(
                arm.arm_length_mm, abs=1e-9
            )

            # Center percent maps directly back to center_coords_mm along the arc
            center_mapped = arm.percent_to_coords_mm(arm.center_pos_percent)
            assert np.allclose(center_mapped, arm.center_coords_mm, atol=1e-9)
            assert np.linalg.norm(center_mapped) < 0.1

            # Arc interpolation stays strictly on the circle of radius arm_length_mm
            for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                pt = arm.interpolate_angle_coords_mm(arm.home_angle_rad, arm.theta_start_rad, frac)
                assert np.linalg.norm(pt - arm.pivot_np) == pytest.approx(
                    arm.arm_length_mm, abs=1e-9
                )

    def test_eos_vs_dns_speed_limits_and_custom_roundtrip(self) -> None:
        eos = MachineConfig.eos()
        dns = MachineConfig.dns()
        assert dns.name == "DNS"
        assert dns.max_nozzle_speed_mms == pytest.approx(366.0)

        for arm_id in (1, 2, 3):
            ratio = dns.arms[arm_id].max_percent_speed(dns.max_nozzle_speed_mms) / eos.arms[
                arm_id
            ].max_percent_speed(eos.max_nozzle_speed_mms)
            assert ratio == pytest.approx(366.0 / 250.0)

        custom = MachineConfig.eos().with_max_nozzle_speed(310.0, name="CustomTool")
        assert custom.max_nozzle_speed_mms == pytest.approx(310.0)
        restored = MachineConfig.from_dict(custom.to_dict())
        assert restored.name == "CustomTool"
        assert restored.max_nozzle_speed_mms == pytest.approx(310.0)
        assert set(restored.arms.keys()) == {1, 2, 3}
        assert restored.arms[3].pivot_mm == pytest.approx(custom.arms[3].pivot_mm)

        dns_si = dns.to_si()
        assert isinstance(dns_si, MachineConfigSI)
        assert dns_si.max_nozzle_speed_ms == pytest.approx(0.366)
        assert dns_si.nozzle_radius_m == pytest.approx(0.002)
        assert dns_si.nozzle_z_height_m == pytest.approx(0.015)
        assert dns_si.wafer.radius_m == pytest.approx(0.15)

    def test_dispense_arm_flexible_id_and_side_nozzle_roundtrip(self) -> None:
        arm4 = DispenseArm(
            arm_id=4,
            pivot_mm=(264.1, -189.41),
            home_mm=(264.1, 135.59),
            arm_length_mm=325.0,
            p_start_mm=(113.189, 98.428),
            p_end_mm=(-56.931, -138.776),
            side_arm_length_mm=77.8,
            side_arm_angle_offset_deg=60.0,
            side_arm_branch_dist_mm=215.5,
        )
        assert arm4.has_side_nozzle is True
        restored = DispenseArm.from_dict(arm4.to_dict())
        assert restored == arm4

        # Backward compatibility: legacy dict omitting side-nozzle fields defaults to None
        legacy_dict = {
            "arm_id": 1,
            "pivot_mm": [-278.0, -220.5],
            "home_mm": [-248.309, 133.086],
            "arm_length_mm": 354.83,
            "p_start_mm": [-115.948, 95.163],
            "p_end_mm": [66.267, -134.568],
        }
        legacy_arm = DispenseArm.from_dict(legacy_dict)
        assert legacy_arm.has_side_nozzle is False
        assert legacy_arm.side_arm_length_mm is None
        assert legacy_arm.side_arm_angle_offset_deg is None
        assert legacy_arm.side_arm_branch_dist_mm is None
        serialized_legacy = legacy_arm.to_dict()
        assert "side_arm_length_mm" not in serialized_legacy
        assert "side_arm_angle_offset_deg" not in serialized_legacy
        assert "side_arm_branch_dist_mm" not in serialized_legacy

        # arm_id < 1 rejected
        for bad_id in (0, -1):
            with pytest.raises(ValueError, match="arm_id"):
                DispenseArm(
                    arm_id=bad_id,
                    pivot_mm=(0.0, 0.0),
                    home_mm=(0.0, 100.0),
                    arm_length_mm=100.0,
                    p_start_mm=(0.0, 100.0),
                    p_end_mm=(100.0, 0.0),
                )

        # Partial side-nozzle specification rejected
        with pytest.raises(ValueError, match="side"):
            DispenseArm(
                arm_id=2,
                pivot_mm=(264.1, -189.41),
                home_mm=(264.1, 135.59),
                arm_length_mm=325.0,
                p_start_mm=(113.189, 98.428),
                p_end_mm=(-56.931, -138.776),
                side_arm_length_mm=77.8,
            )

        # Invalid side-nozzle parameter values rejected
        with pytest.raises(ValueError, match="side_arm_length_mm"):
            DispenseArm(
                arm_id=2,
                pivot_mm=(264.1, -189.41),
                home_mm=(264.1, 135.59),
                arm_length_mm=325.0,
                p_start_mm=(113.189, 98.428),
                p_end_mm=(-56.931, -138.776),
                side_arm_length_mm=0.0,
                side_arm_angle_offset_deg=60.0,
                side_arm_branch_dist_mm=215.5,
            )
        with pytest.raises(ValueError, match="side_arm_branch_dist_mm"):
            DispenseArm(
                arm_id=2,
                pivot_mm=(264.1, -189.41),
                home_mm=(264.1, 135.59),
                arm_length_mm=325.0,
                p_start_mm=(113.189, 98.428),
                p_end_mm=(-56.931, -138.776),
                side_arm_length_mm=77.8,
                side_arm_angle_offset_deg=60.0,
                side_arm_branch_dist_mm=-1.0,
            )
        with pytest.raises(ValueError, match="side_arm_branch_dist_mm"):
            DispenseArm(
                arm_id=2,
                pivot_mm=(264.1, -189.41),
                home_mm=(264.1, 135.59),
                arm_length_mm=325.0,
                p_start_mm=(113.189, 98.428),
                p_end_mm=(-56.931, -138.776),
                side_arm_length_mm=77.8,
                side_arm_angle_offset_deg=60.0,
                side_arm_branch_dist_mm=400.0,
            )
        with pytest.raises(ValueError, match="side_arm_angle_offset_deg"):
            DispenseArm(
                arm_id=2,
                pivot_mm=(264.1, -189.41),
                home_mm=(264.1, 135.59),
                arm_length_mm=325.0,
                p_start_mm=(113.189, 98.428),
                p_end_mm=(-56.931, -138.776),
                side_arm_length_mm=77.8,
                side_arm_angle_offset_deg=float("nan"),
                side_arm_branch_dist_mm=215.5,
            )

    def test_side_nozzle_geometry_helper_matches_treos_home(self) -> None:
        arm_plain = MachineConfig.eos().arms[1]
        assert arm_plain.side_nozzle_coords_mm(arm_plain.home_angle_rad) is None

        arm2 = DispenseArm(
            arm_id=2,
            pivot_mm=(264.1, -189.41),
            home_mm=(264.1, 135.59),
            arm_length_mm=325.0,
            p_start_mm=(113.189, 98.428),
            p_end_mm=(-56.931, -138.776),
            side_arm_length_mm=77.8,
            side_arm_angle_offset_deg=60.0,
            side_arm_branch_dist_mm=215.5,
        )
        result_home = arm2.side_nozzle_coords_mm(arm2.home_angle_rad)
        assert result_home is not None
        branch_home, tip_home = result_home
        assert branch_home == pytest.approx([264.1, 26.09], abs=1e-2)
        assert tip_home == pytest.approx([196.72, 64.99], abs=1e-2)

        result_zero = arm2.side_nozzle_coords_mm(0.0)
        assert result_zero is not None
        branch_zero, tip_zero = result_zero
        assert np.linalg.norm(branch_zero - arm2.pivot_np) == pytest.approx(215.5, abs=1e-9)
        assert np.linalg.norm(tip_zero - branch_zero) == pytest.approx(77.8, abs=1e-9)
        assert tip_zero == pytest.approx(
            [264.1 + 215.5 + 77.8 * math.cos(math.radians(60.0)),
             -189.41 + 77.8 * math.sin(math.radians(60.0))],
            abs=1e-9,
        )

    def test_treos_preset_geometry_symmetry_and_roundtrip(self) -> None:
        eos = MachineConfig.eos()
        treos = MachineConfig.treos()
        assert treos.name == "TREOS"
        assert treos.max_nozzle_speed_mms == pytest.approx(eos.max_nozzle_speed_mms)
        assert treos.nozzle_radius_mm == pytest.approx(eos.nozzle_radius_mm)
        assert treos.nozzle_z_height_mm == pytest.approx(eos.nozzle_z_height_mm)
        assert treos.transition_arm_speed_ratio == pytest.approx(eos.transition_arm_speed_ratio)
        assert treos.arm_change_pause_s == pytest.approx(eos.arm_change_pause_s)
        assert treos.center_pause_s == pytest.approx(eos.center_pause_s)
        assert set(treos.arms.keys()) == {1, 2}

        a1 = treos.arms[1]
        a2 = treos.arms[2]
        assert a1.pivot_mm == pytest.approx((-264.1, -189.41))
        assert a1.home_mm == pytest.approx((-264.1, 135.59))
        assert a1.arm_length_mm == pytest.approx(325.0)
        assert a1.has_side_nozzle is False

        assert a2.pivot_mm == pytest.approx((264.1, -189.41))
        assert a2.home_mm == pytest.approx((264.1, 135.59))
        assert a2.arm_length_mm == pytest.approx(325.0)
        assert a2.has_side_nozzle is True
        assert a2.side_arm_length_mm == pytest.approx(77.8)
        assert a2.side_arm_angle_offset_deg == pytest.approx(60.0)
        assert a2.side_arm_branch_dist_mm == pytest.approx(215.5)

        # Symmetric wafer-edge endpoints matching EOS convention
        assert a2.p_start_mm[0] == pytest.approx(-a1.p_start_mm[0], abs=1e-9)
        assert a2.p_start_mm[1] == pytest.approx(a1.p_start_mm[1], abs=1e-9)
        assert a2.p_end_mm[0] == pytest.approx(-a1.p_end_mm[0], abs=1e-9)
        assert a2.p_end_mm[1] == pytest.approx(a1.p_end_mm[1], abs=1e-9)

        for arm in (a1, a2):
            p_start = arm.percent_to_coords_mm(-100.0)
            p_end = arm.percent_to_coords_mm(100.0)
            assert np.linalg.norm(p_start) == pytest.approx(150.0, abs=1e-3)
            assert np.linalg.norm(p_end) == pytest.approx(150.0, abs=1e-3)
            assert np.linalg.norm(p_start - arm.pivot_np) == pytest.approx(325.0, abs=1e-3)
            assert np.linalg.norm(p_end - arm.pivot_np) == pytest.approx(325.0, abs=1e-3)
            assert np.linalg.norm(arm.percent_to_coords_mm(arm.center_pos_percent)) < 0.1

        side_home = a2.side_nozzle_coords_mm(a2.home_angle_rad)
        assert side_home is not None
        branch_home, tip_home = side_home
        assert branch_home == pytest.approx([264.1, 26.09], abs=1e-2)
        assert tip_home == pytest.approx([196.72, 64.99], abs=1e-2)

        restored = MachineConfig.from_dict(treos.to_dict())
        assert restored == treos


class TestSpinParamsProcessAndRecipe:
    def test_spin_params_rpm_evaluation(self) -> None:
        simple = SpinParams(mode="Simple", rpm=500.0)
        assert simple.rpm_at_time(0.0, 10.0) == pytest.approx(500.0)
        assert simple.rpm_at_time(7.5, 10.0) == pytest.approx(500.0)

        ramp = SpinParams(mode="Speed Ramp", start_rpm=100.0, end_rpm=900.0)
        assert ramp.rpm_at_time(-1.0, 10.0) == pytest.approx(100.0)
        assert ramp.rpm_at_time(5.0, 10.0) == pytest.approx(500.0)
        assert ramp.rpm_at_time(12.0, 10.0) == pytest.approx(900.0)

    def test_process_and_recipe_validation_and_roundtrip(self) -> None:
        with pytest.raises(ValueError, match="processes"):
            Recipe(processes=[])

        with pytest.raises(ValueError, match="flow_rate_ml_min"):
            Process(arm_id=1, flow_rate_ml_min=-10.0, total_duration_s=5.0)

        with pytest.raises(ValueError, match="total_duration_s"):
            Process(arm_id=1, flow_rate_ml_min=500.0, total_duration_s=0.0)

        with pytest.raises(ValueError, match="arm_id"):
            Process(arm_id=-1, flow_rate_ml_min=500.0, total_duration_s=5.0)

        with pytest.raises(ValueError, match="arm_id"):
            DispenseArm(
                arm_id=True,
                pivot_mm=(0.0, 0.0),
                home_mm=(10.0, 0.0),
                arm_length_mm=10.0,
                p_start_mm=(10.0, 0.0),
                p_end_mm=(0.0, 10.0),
            )

        with pytest.raises(ValueError, match="pos"):
            Step(pos=-120.0, speed=50.0)

        with pytest.raises(ValueError, match="speed"):
            Step(pos=0.0, speed=120.0)

        dry_spin = Process(
            arm_id=0,
            flow_rate_ml_min=0.0,
            total_duration_s=15.0,
            spin_params=SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=1500.0),
            steps=[],
            fluid=FluidProperties.ipa(),
        )
        wet_clean = Process(
            arm_id=1,
            flow_rate_ml_min=1500.0,
            total_duration_s=10.0,
            steps=[Step(pos=-80.0, speed=20.0), Step(pos=10.0, speed=80.0)],
            fluid=FluidProperties.dhf(),
        )
        recipe = Recipe(name="multi_chem", spin_dir="ccw", processes=[wet_clean, dry_spin])
        restored = Recipe.from_dict(recipe.to_dict())
        assert restored == recipe
        assert restored.processes[0].fluid.name == "DHF"
        assert restored.processes[1].fluid.name == "IPA"
