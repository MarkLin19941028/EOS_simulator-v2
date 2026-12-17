"""Tests for engineering-to-SI unit conversions and canonical SimConfig schema."""

from __future__ import annotations

from dataclasses import fields
import math
import pytest

from eos_sim.core.units import (
    m3_per_s_to_ml_per_min,
    m_to_mm,
    m_to_um,
    ml_per_min_to_m3_per_s,
    mm_to_m,
    mms_to_ms,
    mn_per_m_to_n_per_m,
    mpa_s_to_pa_s,
    ms_to_mms,
    n_per_m_to_mn_per_m,
    pa_s_to_mpa_s,
    per_m_to_per_mm,
    per_mm_to_per_m,
    rad_per_s_to_rpm,
    rpm_to_rad_per_s,
    um_to_m,
)
from eos_sim.core.config import PARAMETER_REGISTRY, ParameterMeta, SimConfig, SimConfigSI


class TestUnitConversions:
    def test_length_conversions(self) -> None:
        assert mm_to_m(150.0) == pytest.approx(0.15)
        assert m_to_mm(0.15) == pytest.approx(150.0)
        assert um_to_m(10.0) == pytest.approx(1e-5)
        assert m_to_um(1e-5) == pytest.approx(10.0)
        assert mms_to_ms(250.0) == pytest.approx(0.25)
        assert ms_to_mms(0.366) == pytest.approx(366.0)

    def test_flow_rate_conversions(self) -> None:
        # 1500 mL/min = 1.5e-3 m^3 / 60 s = 2.5e-5 m^3/s
        assert ml_per_min_to_m3_per_s(1500.0) == pytest.approx(2.5e-5)
        assert m3_per_s_to_ml_per_min(2.5e-5) == pytest.approx(1500.0)

    def test_angular_velocity_conversions(self) -> None:
        # 300 RPM = 5 rev/s = 10 * pi rad/s
        assert rpm_to_rad_per_s(300.0, "ccw") == pytest.approx(10.0 * math.pi)
        assert rpm_to_rad_per_s(300.0, "cw") == pytest.approx(-10.0 * math.pi)
        assert rad_per_s_to_rpm(10.0 * math.pi) == pytest.approx(300.0)
        assert rad_per_s_to_rpm(-10.0 * math.pi) == pytest.approx(300.0)

        with pytest.raises(ValueError, match="spin_dir"):
            rpm_to_rad_per_s(300.0, "invalid")

    def test_fluid_property_conversions(self) -> None:
        assert mpa_s_to_pa_s(1.0) == pytest.approx(1e-3)
        assert pa_s_to_mpa_s(1e-3) == pytest.approx(1.0)
        assert mn_per_m_to_n_per_m(72.8) == pytest.approx(0.0728)
        assert n_per_m_to_mn_per_m(0.0728) == pytest.approx(72.8)
        assert per_mm_to_per_m(0.001) == pytest.approx(1.0)
        assert per_m_to_per_mm(1.0) == pytest.approx(0.001)


class TestSimConfigAndRegistry:
    def test_single_source_of_truth_defaults(self) -> None:
        cfg = SimConfig()
        # Explicit-override flags are intentionally not registry parameters.
        override_flags = {"critical_dewetting_override", "edge_exclusion_override"}
        cfg_field_names = {f.name for f in fields(SimConfig)} - override_flags
        assert cfg_field_names == set(PARAMETER_REGISTRY.keys())

        for name, meta in PARAMETER_REGISTRY.items():
            assert isinstance(meta, ParameterMeta)
            assert meta.name == name
            assert getattr(cfg, name) == meta.default

    def test_to_si_conversions(self) -> None:
        cfg = SimConfig()
        si = cfg.to_si()
        assert isinstance(si, SimConfigSI)
        assert si.edge_exclusion_m == pytest.approx(0.003)
        assert si.critical_dewetting_thickness_m == pytest.approx(3e-6)
        assert si.nozzle_impact_radius_m == pytest.approx(0.005)
        assert si.etching_saturation_thickness_m == pytest.approx(2e-5)
        assert si.charging_spray_radius_m == pytest.approx(0.002)
        assert si.report_interval_m == pytest.approx(0.002)
        assert si.pre_gamma_base_per_m == pytest.approx(cfg.pre_gamma_base * 1000.0)
        assert si.charging_base_spin_decay_per_s == pytest.approx(cfg.charging_base_spin_decay_per_s)
        assert si.grid_resolution == cfg.grid_resolution
        assert si.cfl_max == pytest.approx(cfg.cfl_max)
        assert si.pre_alpha == pytest.approx(0.05)
        assert si.pre_beta == pytest.approx(1.0e-3)
        assert si.pre_redep_coeff == pytest.approx(0.2)
        assert si.pre_undercut_coeff == pytest.approx(0.5)
        assert si.pre_defect_size_m == pytest.approx(30.0e-9)
        assert si.surface_diffusion_coeff_m2_s == pytest.approx(cfg.surface_diffusion_coeff * 1.0e-6)

    def test_validation_rejects_invalid_values(self) -> None:
        with pytest.raises(ValueError, match="grid_resolution"):
            SimConfig(grid_resolution=0)

        with pytest.raises(ValueError, match="cfl_max"):
            SimConfig(cfl_max=0.0)

        with pytest.raises(ValueError, match="cfl_max"):
            SimConfig(cfl_max=1.5)

        with pytest.raises(ValueError, match="arm_change_pause_s"):
            SimConfig(arm_change_pause_s=-0.1)

        with pytest.raises(ValueError, match="center_pause_s"):
            SimConfig(center_pause_s=-0.5)

        with pytest.raises(ValueError, match="pre_undercut_coeff"):
            SimConfig(pre_undercut_coeff=-0.1)

        with pytest.raises(ValueError, match="pre_defect_size_nm"):
            SimConfig(pre_defect_size_nm=0.0)

        with pytest.raises(ValueError, match="pre_redep_coeff"):
            SimConfig(pre_redep_coeff=-0.05)

    def test_dict_round_trip(self) -> None:
        custom = SimConfig(grid_resolution=300, edge_exclusion_mm=5.0, etching_tau_s=0.5)
        data = custom.to_dict()
        restored = SimConfig.from_dict(data)
        assert restored == custom
