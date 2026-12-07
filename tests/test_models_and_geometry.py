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
        assert diw.surface_tension_mn_m == pytest.approx(72.8)
        assert diw.evaporation_rate_um_s == pytest.approx(0.3)

        si = diw.to_si()
        assert isinstance(si, FluidPropertiesSI)
        assert si.density_kg_m3 == pytest.approx(998.0)
        assert si.viscosity_pa_s == pytest.approx(1e-3)
        assert si.surface_tension_n_m == pytest.approx(0.0728)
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
            Process(arm_id=4, flow_rate_ml_min=500.0, total_duration_s=5.0)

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
