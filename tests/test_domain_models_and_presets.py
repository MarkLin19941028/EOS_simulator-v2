"""Tests for 4-domain physical models, thermal scaling, factory presets, and ghost-param cleanup."""

from __future__ import annotations

from dataclasses import fields
import math
from types import MappingProxyType
import pytest

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig, SimConfigSI
from eos_sim.core.models import (
    ANDRADE_B_MU_K,
    ARRHENIUS_B_ETCH_K,
    CLAUSIUS_B_VAP_K,
    EPSILON_0,
    EnvironmentProperties,
    EnvironmentPropertiesSI,
    FluidProperties,
    FluidPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    Process,
    WaferGeometry,
    WaferGeometrySI,
    WaferProperties,
    WaferPropertiesSI,
)
from eos_sim.core.presets import (
    DEFAULT_ENVIRONMENT_PRESETS,
    DEFAULT_FLUID_PRESETS,
    DEFAULT_TOOL_PRESETS,
    DEFAULT_WAFER_PRESETS,
)
from eos_sim.core.recipe_io import _LEGACY_CONFIG_KEY_MAP, parse_legacy_recipe_text
from eos_sim.core.units import (
    c_to_k,
    deg_to_rad,
    k_to_c,
    m_to_nm,
    nm_to_m,
    rad_to_deg,
)


class TestExtendedUnitConversions:
    def test_nm_deg_and_kelvin_conversions(self) -> None:
        assert nm_to_m(100.0) == pytest.approx(1e-7)
        assert m_to_nm(1e-7) == pytest.approx(100.0)
        assert deg_to_rad(180.0) == pytest.approx(math.pi)
        assert rad_to_deg(math.pi) == pytest.approx(180.0)
        assert c_to_k(23.0) == pytest.approx(296.15)
        assert k_to_c(296.15) == pytest.approx(23.0)


class TestWaferProperties:
    def test_aliases_and_defaults_and_to_si(self) -> None:
        assert WaferProperties is WaferGeometry
        assert WaferPropertiesSI is WaferGeometrySI

        wafer = WaferGeometry()
        assert wafer.edge_exclusion_mm == pytest.approx(3.0)
        assert wafer.contact_angle_deg == pytest.approx(25.0)
        assert wafer.oxide_thickness_nm == pytest.approx(100.0)
        assert wafer.oxide_rel_permittivity == pytest.approx(3.9)
        assert wafer.surface_charge_polarity == pytest.approx(-1.0)
        assert wafer.valid_radius_mm() == pytest.approx(147.0)
        assert wafer.valid_radius_m() == pytest.approx(0.147)

        expected_ckpfm = EPSILON_0 * 3.9 / 100.0e-9
        assert wafer.kpfm_capacitance_f_m2 == pytest.approx(expected_ckpfm)

        si = wafer.to_si()
        assert isinstance(si, WaferGeometrySI)
        assert si.edge_exclusion_m == pytest.approx(0.003)
        assert si.contact_angle_rad == pytest.approx(math.radians(25.0))
        assert si.oxide_thickness_m == pytest.approx(100.0e-9)
        assert si.oxide_rel_permittivity == pytest.approx(3.9)
        assert si.surface_charge_polarity == pytest.approx(-1.0)
        assert si.kpfm_capacitance_f_m2 == pytest.approx(expected_ckpfm)

    def test_serialization_and_legacy_partial_dict(self) -> None:
        custom = WaferGeometry(
            name="SiN (100nm, 45°)",
            diameter_mm=300.0,
            edge_exclusion_mm=5.0,
            contact_angle_deg=45.0,
            oxide_thickness_nm=100.0,
            oxide_rel_permittivity=7.5,
            surface_charge_polarity=0.6,
        )
        restored = WaferGeometry.from_dict(custom.to_dict())
        assert restored == custom
        assert hash(restored.cache_key()) is not None

        legacy = WaferGeometry.from_dict({"diameter_mm": 200.0})
        assert legacy.diameter_mm == pytest.approx(200.0)
        assert legacy.edge_exclusion_mm == pytest.approx(3.0)
        assert legacy.contact_angle_deg == pytest.approx(25.0)

    def test_validation_rejects_invalid_wafer_fields(self) -> None:
        with pytest.raises(ValueError, match="edge_exclusion_mm"):
            WaferGeometry(edge_exclusion_mm=-1.0)
        with pytest.raises(ValueError, match="edge_exclusion_mm"):
            WaferGeometry(diameter_mm=300.0, edge_exclusion_mm=150.0)
        with pytest.raises(ValueError, match="contact_angle_deg"):
            WaferGeometry(contact_angle_deg=-0.1)
        with pytest.raises(ValueError, match="contact_angle_deg"):
            WaferGeometry(contact_angle_deg=180.1)
        with pytest.raises(ValueError, match="oxide_thickness_nm"):
            WaferGeometry(oxide_thickness_nm=0.0)
        with pytest.raises(ValueError, match="oxide_rel_permittivity"):
            WaferGeometry(oxide_rel_permittivity=0.9)


class TestEnvironmentProperties:
    def test_defaults_roundtrip_and_to_si(self) -> None:
        env = EnvironmentProperties()
        assert env.name == "Cleanroom Air"
        assert env.ambient_temp_c == pytest.approx(23.0)
        assert env.relative_humidity_pct == pytest.approx(45.0)
        assert env.exhaust_airflow_m_s == pytest.approx(0.5)

        restored = EnvironmentProperties.from_dict(env.to_dict())
        assert restored == env
        assert hash(restored.cache_key()) is not None

        si = env.to_si()
        assert isinstance(si, EnvironmentPropertiesSI)
        assert si.ambient_temp_k == pytest.approx(296.15)
        assert si.relative_humidity_frac == pytest.approx(0.45)
        assert si.exhaust_airflow_m_s == pytest.approx(0.5)

    def test_validation_rejects_invalid_environment(self) -> None:
        with pytest.raises(ValueError, match="ambient_temp_c"):
            EnvironmentProperties(ambient_temp_c=-273.15)
        with pytest.raises(ValueError, match="relative_humidity_pct"):
            EnvironmentProperties(relative_humidity_pct=-1.0)
        with pytest.raises(ValueError, match="relative_humidity_pct"):
            EnvironmentProperties(relative_humidity_pct=101.0)
        with pytest.raises(ValueError, match="exhaust_airflow_m_s"):
            EnvironmentProperties(exhaust_airflow_m_s=-0.1)


class TestFluidExpansionAndThermalScaling:
    def test_new_fields_roundtrip_to_si_and_cache_key(self) -> None:
        fluid = FluidProperties(
            name="SC1",
            temperature_c=60.0,
            solvent_type="aqueous",
            auto_temp_scaling=True,
            etch_activity=0.4,
        )
        restored = FluidProperties.from_dict(fluid.to_dict())
        assert restored == fluid

        si = fluid.to_si()
        assert isinstance(si, FluidPropertiesSI)
        assert si.temperature_k == pytest.approx(333.15)
        assert si.solvent_type == "aqueous"
        assert si.auto_temp_scaling is True
        assert si.etch_activity == pytest.approx(0.4)

        other = FluidProperties(
            name="SC1",
            temperature_c=23.0,
            solvent_type="aqueous",
            auto_temp_scaling=True,
            etch_activity=0.4,
        )
        assert fluid.cache_key() != other.cache_key()

    def test_validation_rejects_invalid_fluid_fields(self) -> None:
        with pytest.raises(ValueError, match="temperature_c"):
            FluidProperties(temperature_c=-300.0)
        with pytest.raises(ValueError, match="solvent_type"):
            FluidProperties(solvent_type="supercritical")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="etch_activity"):
            FluidProperties(etch_activity=-0.01)

    @pytest.mark.parametrize("solvent_type", ["aqueous", "organic"])
    def test_thermal_scaling_60c_vs_23c(self, solvent_type: str) -> None:
        f_23 = FluidProperties(
            name="TestFluid",
            temperature_c=23.0,
            solvent_type=solvent_type,  # type: ignore[arg-type]
            auto_temp_scaling=True,
            viscosity_mpa_s=1.0,
            evaporation_rate_um_s=0.3,
            etch_activity=0.5,
        )
        f_60 = FluidProperties(
            name="TestFluid",
            temperature_c=60.0,
            solvent_type=solvent_type,  # type: ignore[arg-type]
            auto_temp_scaling=True,
            viscosity_mpa_s=1.0,
            evaporation_rate_um_s=0.3,
            etch_activity=0.5,
        )

        # Reference 23C equals base values
        assert f_23.effective_viscosity_mpa_s() == pytest.approx(1.0)
        assert f_23.effective_evaporation_rate_um_s() == pytest.approx(0.3)
        assert f_23.effective_etch_activity() == pytest.approx(0.5)

        t_ref = 296.15
        t_hot = 60.0 + 273.15
        expected_mu = 1.0 * math.exp(ANDRADE_B_MU_K[solvent_type] * (1.0 / t_hot - 1.0 / t_ref))
        expected_evap = 0.3 * math.exp(
            CLAUSIUS_B_VAP_K[solvent_type] * (1.0 / t_ref - 1.0 / t_hot)
        )
        expected_etch = 0.5 * math.exp(ARRHENIUS_B_ETCH_K * (1.0 / t_ref - 1.0 / t_hot))

        assert f_60.effective_viscosity_mpa_s() < f_23.effective_viscosity_mpa_s()
        assert f_60.effective_viscosity_mpa_s() == pytest.approx(expected_mu)

        assert f_60.effective_evaporation_rate_um_s() > f_23.effective_evaporation_rate_um_s()
        assert f_60.effective_evaporation_rate_um_s() == pytest.approx(expected_evap)

        assert f_60.effective_etch_activity() > f_23.effective_etch_activity()
        assert f_60.effective_etch_activity() == pytest.approx(expected_etch)

    def test_zero_etch_activity_and_auto_temp_scaling_off(self) -> None:
        rinse_hot = FluidProperties(
            name="HotDIW", temperature_c=60.0, etch_activity=0.0, auto_temp_scaling=True
        )
        assert rinse_hot.effective_etch_activity() == pytest.approx(0.0)

        manual_hot = FluidProperties(
            name="ManualHot",
            temperature_c=60.0,
            viscosity_mpa_s=2.0,
            evaporation_rate_um_s=1.2,
            etch_activity=0.8,
            auto_temp_scaling=False,
        )
        eff = manual_hot.effective_properties(EnvironmentProperties.cleanroom_air())
        assert eff.viscosity_mpa_s == pytest.approx(2.0)
        assert eff.evaporation_rate_um_s == pytest.approx(1.2)
        assert eff.etch_activity == pytest.approx(0.8)

    def test_humidity_modulation_aqueous_vs_organic(self) -> None:
        dry_n2 = EnvironmentProperties.dry_n2_purge()
        wet_air = EnvironmentProperties.high_humidity_rinse()

        diw = DEFAULT_FLUID_PRESETS["DIW"]
        ipa = DEFAULT_FLUID_PRESETS["IPA"]

        assert diw.effective_evaporation_rate_um_s(dry_n2) > diw.effective_evaporation_rate_um_s(
            wet_air
        )
        assert ipa.effective_evaporation_rate_um_s(dry_n2) == pytest.approx(
            ipa.effective_evaporation_rate_um_s(wet_air)
        )


class TestToolConsolidation:
    def test_migrated_timing_fields_and_impingement_radius(self) -> None:
        eos = MachineConfig.eos()
        assert eos.name == "EOS"
        assert eos.transition_arm_speed_ratio == pytest.approx(0.8)
        assert eos.arm_change_pause_s == pytest.approx(1.0)
        assert eos.center_pause_s == pytest.approx(0.8)
        assert eos.impingement_radius_mm(k_spread=0.2) == pytest.approx(2.0 + 0.2 * 15.0)

        custom = MachineConfig(
            name="Custom",
            transition_arm_speed_ratio=0.75,
            arm_change_pause_s=1.5,
            center_pause_s=0.4,
            nozzle_radius_mm=3.0,
            nozzle_z_height_mm=10.0,
        )
        restored = MachineConfig.from_dict(custom.to_dict())
        assert restored.transition_arm_speed_ratio == pytest.approx(0.75)
        assert restored.arm_change_pause_s == pytest.approx(1.5)
        assert restored.center_pause_s == pytest.approx(0.4)

        si = custom.to_si()
        assert isinstance(si, MachineConfigSI)
        assert si.transition_arm_speed_ratio == pytest.approx(0.75)
        assert si.arm_change_pause_s == pytest.approx(1.5)
        assert si.center_pause_s == pytest.approx(0.4)
        assert si.impingement_radius_m(k_spread=0.2) == pytest.approx(0.005)

    def test_tool_validation(self) -> None:
        with pytest.raises(ValueError, match="transition_arm_speed_ratio"):
            MachineConfig(transition_arm_speed_ratio=0.0)
        with pytest.raises(ValueError, match="arm_change_pause_s"):
            MachineConfig(arm_change_pause_s=-0.1)
        with pytest.raises(ValueError, match="center_pause_s"):
            MachineConfig(center_pause_s=-0.1)
        with pytest.raises(ValueError, match="k_spread"):
            MachineConfig.eos().impingement_radius_mm(k_spread=-0.1)


class TestFactoryPresetCatalogs:
    def test_catalog_counts_immutability_and_roundtrips(self) -> None:
        assert len(DEFAULT_WAFER_PRESETS) == 4
        assert len(DEFAULT_FLUID_PRESETS) == 6
        assert len(DEFAULT_TOOL_PRESETS) == 3
        assert len(DEFAULT_ENVIRONMENT_PRESETS) == 3

        assert set(DEFAULT_FLUID_PRESETS.keys()) == {
            "DIW",
            "DI-NH3",
            "IPA",
            "DHF (1:500)",
            "SC1",
            "SC2",
        }
        assert set(DEFAULT_TOOL_PRESETS.keys()) == {"EOS", "DNS", "TREOS"}
        assert set(DEFAULT_ENVIRONMENT_PRESETS.keys()) == {
            "Cleanroom Air",
            "Dry N2 Purge",
            "High Humidity Rinse",
        }

        for catalog in (
            DEFAULT_WAFER_PRESETS,
            DEFAULT_FLUID_PRESETS,
            DEFAULT_TOOL_PRESETS,
            DEFAULT_ENVIRONMENT_PRESETS,
        ):
            assert isinstance(catalog, MappingProxyType)
            with pytest.raises(TypeError):
                catalog["__mutate__"] = None  # type: ignore[index]

        for wafer in DEFAULT_WAFER_PRESETS.values():
            assert WaferGeometry.from_dict(wafer.to_dict()) == wafer
            wafer.to_si()
        for fluid in DEFAULT_FLUID_PRESETS.values():
            assert FluidProperties.from_dict(fluid.to_dict()) == fluid
            fluid.to_si()
        for tool in DEFAULT_TOOL_PRESETS.values():
            restored_tool = MachineConfig.from_dict(tool.to_dict())
            assert restored_tool.name == tool.name
            assert restored_tool.max_nozzle_speed_mms == pytest.approx(tool.max_nozzle_speed_mms)
            tool.to_si()
        for env in DEFAULT_ENVIRONMENT_PRESETS.values():
            assert EnvironmentProperties.from_dict(env.to_dict()) == env
            env.to_si()


class TestDeadParameterCleanup:
    GHOST_PARAMS = (
        "etching_base_spin_decay_per_s",
        "etching_geo_smoothing",
        "etching_saturation_threshold",
    )

    def test_ghost_params_removed_from_config_and_registry(self) -> None:
        cfg_fields = {f.name for f in fields(SimConfig)}
        si_fields = {f.name for f in fields(SimConfigSI)}
        for ghost in self.GHOST_PARAMS:
            assert ghost not in PARAMETER_REGISTRY
            assert ghost not in cfg_fields
            assert ghost not in si_fields

        assert "ETCHING_BASE_SPIN_DECAY" not in _LEGACY_CONFIG_KEY_MAP
        assert "ETCHING_GEO_SMOOTHING" not in _LEGACY_CONFIG_KEY_MAP
        assert "ETCHING_SATURATION_THRESHOLD" not in _LEGACY_CONFIG_KEY_MAP

    def test_legacy_dicts_with_ghost_params_still_load_cleanly(self) -> None:
        legacy_dict = {
            "grid_resolution": 160,
            "etching_base_spin_decay_per_s": 2.5,
            "etching_geo_smoothing": 0.25,
            "etching_saturation_threshold": 1.5,
        }
        cfg = SimConfig.from_dict(legacy_dict)
        assert cfg.grid_resolution == 160

        legacy_txt = "\n".join(
            [
                "[PHYSICS_SYSTEM]",
                "ETCHING_BASE_SPIN_DECAY = 2.5",
                "ETCHING_GEO_SMOOTHING = 0.2",
                "ETCHING_SATURATION_THRESHOLD = 1.0",
                "[PROCESS_1]",
                "dispense_arm = Arm 1",
                "flow_rate = 1000",
                "total_duration = 5",
                "steps = 1",
                "step_1_pos = 0",
                "step_1_speed = 0",
            ]
        )
        bundle = parse_legacy_recipe_text(legacy_txt, format_hint="txt", name="legacy_ghost")
        assert bundle.recipe.processes[0].total_duration_s == pytest.approx(5.0)


class TestFluidPhAndPresets:
    def test_fluid_ph_validation_and_cache_key(self) -> None:
        sc1 = FluidProperties(name="SC1", ph=10.5)
        diw = FluidProperties(name="DIW", ph=7.0)
        assert sc1.ph == pytest.approx(10.5)
        assert sc1.cache_key() != FluidProperties(name="SC1", ph=7.0).cache_key()
        assert diw.to_si().ph == pytest.approx(7.0)

        with pytest.raises(ValueError, match="ph"):
            FluidProperties(ph=-0.1)
        with pytest.raises(ValueError, match="ph"):
            FluidProperties(ph=14.1)

    def test_fluid_ph_roundtrip_and_legacy_deserialization_default(self) -> None:
        custom = FluidProperties(name="Custom", ph=9.2)
        restored = FluidProperties.from_dict(custom.to_dict())
        assert restored.ph == pytest.approx(9.2)

        legacy_dict = {
            "name": "LegacyDIW",
            "density_kg_m3": 998.0,
            "viscosity_mpa_s": 1.0,
            "surface_tension_mn_m": 72.3,
        }
        legacy = FluidProperties.from_dict(legacy_dict)
        assert legacy.ph == pytest.approx(7.0)

    def test_builtin_fluid_presets_have_expected_ph_and_upw_conductivity(self) -> None:
        expected_ph = {
            "DIW": 7.0,
            "DI-NH3": 9.5,
            "SC1": 10.5,
            "DHF (1:500)": 2.5,
            "SC2": 1.5,
            "IPA": 7.0,
        }
        for name, ph in expected_ph.items():
            assert DEFAULT_FLUID_PRESETS[name].ph == pytest.approx(ph)

        assert DEFAULT_FLUID_PRESETS["DIW"].conductivity_s_m == pytest.approx(5.5e-6)
        assert FluidProperties.diw().conductivity_s_m == pytest.approx(5.5e-6)
        assert FluidProperties.diw().ph == pytest.approx(7.0)
        assert FluidProperties.ipa().ph == pytest.approx(7.0)
        assert FluidProperties.dhf().ph == pytest.approx(2.5)


class TestSurfaceTensionAndDlvo:
    @pytest.mark.parametrize("solvent_type", ["aqueous", "organic"])
    def test_effective_surface_tension_eotvos_scaling(self, solvent_type: str) -> None:
        base_sigma = 72.3 if solvent_type == "aqueous" else 21.7
        f_23 = FluidProperties(
            name="Ref23",
            temperature_c=23.0,
            solvent_type=solvent_type,  # type: ignore[arg-type]
            surface_tension_mn_m=base_sigma,
            auto_temp_scaling=True,
        )
        f_60 = FluidProperties(
            name="Hot60",
            temperature_c=60.0,
            solvent_type=solvent_type,  # type: ignore[arg-type]
            surface_tension_mn_m=base_sigma,
            auto_temp_scaling=True,
        )
        f_off = FluidProperties(
            name="Fixed60",
            temperature_c=60.0,
            solvent_type=solvent_type,  # type: ignore[arg-type]
            surface_tension_mn_m=base_sigma,
            auto_temp_scaling=False,
        )

        assert f_23.effective_surface_tension_mn_m() == pytest.approx(base_sigma)
        assert 0.0 < f_60.effective_surface_tension_mn_m() < base_sigma
        assert f_off.effective_surface_tension_mn_m() == pytest.approx(base_sigma)
        assert f_60.effective_properties().surface_tension_mn_m == pytest.approx(
            f_60.effective_surface_tension_mn_m()
        )

    def test_dlvo_repulsion_factor_aqueous_vs_organic(self) -> None:
        sc2 = DEFAULT_FLUID_PRESETS["SC2"]
        dhf = DEFAULT_FLUID_PRESETS["DHF (1:500)"]
        diw = DEFAULT_FLUID_PRESETS["DIW"]
        di_nh3 = DEFAULT_FLUID_PRESETS["DI-NH3"]
        sc1 = DEFAULT_FLUID_PRESETS["SC1"]
        ipa = DEFAULT_FLUID_PRESETS["IPA"]

        assert ipa.dlvo_repulsion_factor() == pytest.approx(0.0)
        assert 0.0 <= sc2.dlvo_repulsion_factor() <= dhf.dlvo_repulsion_factor()
        assert dhf.dlvo_repulsion_factor() < diw.dlvo_repulsion_factor()
        assert diw.dlvo_repulsion_factor() < di_nh3.dlvo_repulsion_factor()
        assert di_nh3.dlvo_repulsion_factor() <= sc1.dlvo_repulsion_factor() <= 1.0

    def test_effective_evaporation_rate_um_s_vapor_pressure_and_symmetry(self) -> None:
        from eos_sim.core.models import EnvironmentProperties

        cold = FluidProperties(
            name="ColdDIW", temperature_c=10.0, evaporation_rate_um_s=1.0, auto_temp_scaling=True
        )
        warm_humid = EnvironmentProperties(
            name="WarmHumid", ambient_temp_c=30.0, relative_humidity_pct=80.0
        )
        assert cold.effective_evaporation_rate_um_s(warm_humid) == pytest.approx(0.0)

        hot = FluidProperties(
            name="HotSC1", temperature_c=60.0, evaporation_rate_um_s=0.5, auto_temp_scaling=True
        )
        saturated_23 = EnvironmentProperties(
            name="Sat23", ambient_temp_c=23.0, relative_humidity_pct=100.0
        )
        assert hot.effective_evaporation_rate_um_s(saturated_23) > 0.0

        fixed = FluidProperties(
            name="Fixed30", temperature_c=30.0, evaporation_rate_um_s=0.4, auto_temp_scaling=False
        )
        warm_ref_rh = EnvironmentProperties(
            name="Warm45", ambient_temp_c=30.0, relative_humidity_pct=45.0
        )
        assert fixed.effective_evaporation_rate_um_s(warm_ref_rh) == pytest.approx(0.4)


class TestProcessDualNozzle:
    def test_arm_id_allows_non_negative_integers_and_rejects_negative(self) -> None:
        p = Process(arm_id=4, flow_rate_ml_min=100.0, total_duration_s=2.0)
        assert p.arm_id == 4
        with pytest.raises(ValueError, match="arm_id"):
            Process(arm_id=-1, flow_rate_ml_min=100.0, total_duration_s=2.0)

    def test_side_flow_rate_default_roundtrip_and_extreme_valid_values(self) -> None:
        p_default = Process(arm_id=2, flow_rate_ml_min=1000.0, total_duration_s=5.0)
        assert p_default.side_flow_rate_ml_min == pytest.approx(0.0)

        p_dual = Process(
            arm_id=2,
            flow_rate_ml_min=5000.0,
            side_flow_rate_ml_min=1e-9,
            total_duration_s=5.0,
        )
        restored = Process.from_dict(p_dual.to_dict())
        assert restored.flow_rate_ml_min == pytest.approx(5000.0)
        assert restored.side_flow_rate_ml_min == pytest.approx(1e-9)

    def test_invalid_flow_rates_raise_value_error(self) -> None:
        for bad in (-0.1, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="side_flow_rate_ml_min"):
                Process(
                    arm_id=2,
                    flow_rate_ml_min=100.0,
                    side_flow_rate_ml_min=bad,
                    total_duration_s=2.0,
                )
            with pytest.raises(ValueError, match="flow_rate_ml_min"):
                Process(
                    arm_id=2,
                    flow_rate_ml_min=bad,
                    side_flow_rate_ml_min=0.0,
                    total_duration_s=2.0,
                )

    def test_legacy_and_corrupt_json_side_flow_rate(self) -> None:
        legacy = {
            "arm_id": 2,
            "flow_rate_ml_min": 800.0,
            "total_duration_s": 5.0,
        }
        p_legacy = Process.from_dict(legacy)
        assert p_legacy.side_flow_rate_ml_min == pytest.approx(0.0)

        for corrupt_val in ("abc", None, -10.0, float("nan"), float("inf")):
            corrupt = {
                "arm_id": 2,
                "flow_rate_ml_min": 800.0,
                "side_flow_rate_ml_min": corrupt_val,
                "total_duration_s": 5.0,
            }
            with pytest.raises(ValueError, match="side_flow_rate_ml_min"):
                Process.from_dict(corrupt)
