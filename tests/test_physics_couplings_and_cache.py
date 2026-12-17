"""Red-Green-Refactor TDD tests for 4-domain first-order physics couplings and cache key."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
    WaferGeometry,
)
from eos_sim.core.presets import DEFAULT_FLUID_PRESETS, DEFAULT_WAFER_PRESETS
from eos_sim.core.units import ml_per_min_to_m3_per_s, rpm_to_rad_per_s, um_to_m
from eos_sim.physics.charging import ChargingModule, ChargingResult
from eos_sim.physics.etching import EtchingModule, EtchingResult
from eos_sim.physics.film_solver import ContinuumFilmSolver
from eos_sim.physics.liquid_cache import (
    LiquidTrajectoryCache,
    compute_liquid_cache_key,
    replay_coupled_modules,
)
from eos_sim.physics.pre import PREModule, PREResult
from eos_sim.physics.radial import build_wafer_grid
from eos_sim.physics.runner import build_coupled_module, run_simulation


def _static_dispense_recipe(
    fluid: FluidProperties,
    *,
    name: str = "dispense",
    rpm: float = 400.0,
    flow_ml_min: float = 1200.0,
    duration_s: float = 0.25,
) -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=flow_ml_min,
                total_duration_s=duration_s,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                steps=[Step(pos=0.0, speed=0.0)],
                fluid=fluid,
            )
        ],
    )


def _spin_dry_recipe(
    fluid: FluidProperties,
    *,
    name: str = "spin_dry",
    rpm: float = 600.0,
    duration_s: float = 0.5,
) -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                total_duration_s=duration_s,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                steps=[],
                fluid=fluid,
            )
        ],
    )


class TestEtchingActivityCoupling:
    def test_multi_step_dhf_diw_ipa_exhibits_rinse_tail_and_decays_to_zero(
        self,
    ) -> None:
        dhf = DEFAULT_FLUID_PRESETS["DHF (1:500)"]
        diw = DEFAULT_FLUID_PRESETS["DIW"]
        ipa = DEFAULT_FLUID_PRESETS["IPA"]
        cfg = SimConfig(grid_resolution=32, output_fps=20.0, keyframe_fps=20.0)
        machine = MachineConfig.eos()

        dhf_proc = Process(
            arm_id=1,
            flow_rate_ml_min=1200.0,
            total_duration_s=0.25,
            spin_params=SpinParams(mode="Simple", rpm=400.0),
            steps=[Step(pos=-30.0, speed=50.0), Step(pos=10.0, speed=50.0)],
            fluid=dhf,
        )
        multi_step = Recipe(
            name="dhf_diw_ipa",
            spin_dir="ccw",
            processes=[
                dhf_proc,
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=0.25,
                    spin_params=SpinParams(mode="Simple", rpm=400.0),
                    steps=[Step(pos=-30.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                    fluid=diw,
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=1200.0),
                    steps=[],
                    fluid=ipa,
                ),
            ],
        )

        res_multi: EtchingResult = run_simulation(
            multi_step,
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=True)],
            dt_macro_s=0.05,
        ).module_outputs["etching"]

        assert res_multi.mean_etch_amount > 0.0
        # Find the timestamp when DIW process starts; residual Rinse-tail etching continues
        # briefly during initial DIW displacement and decays toward zero as DIW dilutes & spins off.
        from eos_sim.core.kinematics import build_kinematics_timeline

        timeline = build_kinematics_timeline(multi_step, machine, cfg)
        t_diw_start = next(iv.t_start_s for iv in timeline.intervals if iv.process_index == 1)
        post_dhf_mask = res_multi.time_s >= t_diw_start
        post_dhf_etch = res_multi.mean_etch_history[post_dhf_mask]
        assert len(post_dhf_etch) >= 3
        increments = np.diff(post_dhf_etch)
        assert increments[0] > 0.0
        assert increments[-1] < increments[0] * 0.25

    @pytest.mark.parametrize("preset_name", ["DIW", "DI-NH3", "IPA"])
    def test_non_etching_fluids_produce_strictly_zero_etching(self, preset_name: str) -> None:
        fluid = DEFAULT_FLUID_PRESETS[preset_name]
        recipe = _static_dispense_recipe(fluid, name=f"no_etch_{preset_name}")
        cfg = SimConfig(grid_resolution=32, output_fps=20.0)
        res: EtchingResult = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["etching"]
        assert res.mean_etch_amount == 0.0
        assert res.max_etch_amount == 0.0


class TestEnvironmentAndSpinEvaporationCoupling:
    def test_dry_n2_purge_dries_aqueous_diw_faster_than_high_humidity_rinse(self) -> None:
        diw = replace(DEFAULT_FLUID_PRESETS["DIW"], evaporation_rate_um_s=2.0)
        recipe = _spin_dry_recipe(diw, name="diw_rh", rpm=500.0, duration_s=1.0)
        cfg = SimConfig(grid_resolution=36, output_fps=20.0, critical_dewetting_thickness_um=3.0)
        machine = MachineConfig.eos()

        res_n2 = run_simulation(
            recipe,
            machine,
            cfg,
            environment=EnvironmentProperties.dry_n2_purge(),
            initial_film_thickness_um=5.0,
            dt_macro_s=0.05,
        )
        res_humid = run_simulation(
            recipe,
            machine,
            cfg,
            environment=EnvironmentProperties.high_humidity_rinse(),
            initial_film_thickness_um=5.0,
            dt_macro_s=0.05,
        )

        assert res_n2.mass_balance.evaporated_volume_ml > res_humid.mass_balance.evaporated_volume_ml
        assert np.mean(res_n2.final_film_thickness_um[res_n2.grid.wafer_mask]) < np.mean(
            res_humid.final_film_thickness_um[res_humid.grid.wafer_mask]
        )
        assert res_n2.final_wet_coverage_pct < res_humid.final_wet_coverage_pct

    def test_organic_ipa_evaporation_is_unaffected_by_relative_humidity(self) -> None:
        ipa = DEFAULT_FLUID_PRESETS["IPA"]
        recipe = _spin_dry_recipe(ipa, name="ipa_rh", rpm=400.0, duration_s=0.5)
        cfg = SimConfig(grid_resolution=32, output_fps=20.0)
        machine = MachineConfig.eos()

        env_dry = EnvironmentProperties(
            name="Dry", ambient_temp_c=23.0, relative_humidity_pct=5.0, exhaust_airflow_m_s=0.5
        )
        env_wet = EnvironmentProperties(
            name="Humid", ambient_temp_c=23.0, relative_humidity_pct=85.0, exhaust_airflow_m_s=0.5
        )

        res_dry = run_simulation(
            recipe,
            machine,
            cfg,
            environment=env_dry,
            initial_film_thickness_um=8.0,
            dt_macro_s=0.05,
        )
        res_wet = run_simulation(
            recipe,
            machine,
            cfg,
            environment=env_wet,
            initial_film_thickness_um=8.0,
            dt_macro_s=0.05,
        )

        assert res_dry.mass_balance.evaporated_volume_ml == pytest.approx(
            res_wet.mass_balance.evaporated_volume_ml, rel=1e-12
        )
        assert np.allclose(
            res_dry.final_film_thickness_um, res_wet.final_film_thickness_um, rtol=1e-12, atol=1e-12
        )

    def test_exhaust_airflow_increases_evaporation_for_aqueous_and_organic(self) -> None:
        for preset_name in ("DIW", "IPA"):
            fluid = replace(DEFAULT_FLUID_PRESETS[preset_name], evaporation_rate_um_s=3.0)
            recipe = _spin_dry_recipe(fluid, name=f"air_{preset_name}", rpm=0.0, duration_s=0.5)
            cfg = SimConfig(grid_resolution=32, output_fps=20.0)
            env_low = EnvironmentProperties(
                name="LowAir", ambient_temp_c=23.0, relative_humidity_pct=45.0, exhaust_airflow_m_s=0.1
            )
            env_high = EnvironmentProperties(
                name="HighAir", ambient_temp_c=23.0, relative_humidity_pct=45.0, exhaust_airflow_m_s=2.0
            )
            res_low = run_simulation(
                recipe,
                MachineConfig.eos(),
                cfg,
                environment=env_low,
                initial_film_thickness_um=10.0,
                dt_macro_s=0.05,
            )
            res_high = run_simulation(
                recipe,
                MachineConfig.eos(),
                cfg,
                environment=env_high,
                initial_film_thickness_um=10.0,
                dt_macro_s=0.05,
            )
            assert (
                res_high.mass_balance.evaporated_volume_ml
                > res_low.mass_balance.evaporated_volume_ml
            )

    def test_spin_evaporation_scales_with_sqrt_omega(self) -> None:
        grid = build_wafer_grid(resolution=28, wafer_radius_m=0.15)
        cfg = SimConfig(grid_resolution=28, leveling_coeff=0.0, rpm_evap_coeff=0.2)
        fluid = FluidProperties(
            name="EvapProbe",
            density_kg_m3=998.0,
            viscosity_mpa_s=100.0,  # high viscosity keeps centrifugal spin-off negligible
            surface_tension_mn_m=72.0,
            evaporation_rate_um_s=2.0,
            auto_temp_scaling=False,
        ).to_si()
        env_si = EnvironmentProperties.cleanroom_air().to_si()

        evap_vols: list[float] = []
        for rpm in (0.0, 400.0, 1600.0):
            solver = ContinuumFilmSolver(
                grid=grid,
                sim_config_si=cfg.to_si(),
                environment_si=env_si,
                initial_thickness_m=um_to_m(20.0),
            )
            solver.step(
                dt_s=0.2,
                omega_rad_s=rpm_to_rad_per_s(rpm, "ccw"),
                fluid_si=fluid,
                flow_rate_m3_s=0.0,
            )
            evap_vols.append(solver.evaporated_volume_m3)

        inc_400 = evap_vols[1] - evap_vols[0]
        inc_1600 = evap_vols[2] - evap_vols[0]
        assert inc_400 > 0.0
        # 4x RPM => 2x sqrt(|omega|) increment (linear |omega| would give ~4x)
        assert (inc_1600 / inc_400) == pytest.approx(2.0, rel=0.02)


class TestFluidThermalScalingCoupling:
    def test_60c_sc1_has_lower_viscosity_faster_evap_and_faster_etch_than_23c(self) -> None:
        sc1_60 = DEFAULT_FLUID_PRESETS["SC1"]
        sc1_23 = replace(sc1_60, temperature_c=23.0)
        cfg = SimConfig(grid_resolution=32, output_fps=20.0)
        machine = MachineConfig.eos()

        # 1. Lower viscosity at 60C => higher radial velocity u for identical initial film
        grid = build_wafer_grid(resolution=32, wafer_radius_m=0.15)
        s23 = ContinuumFilmSolver(grid=grid, sim_config_si=cfg.to_si(), initial_thickness_m=um_to_m(30.0))
        s60 = ContinuumFilmSolver(grid=grid, sim_config_si=cfg.to_si(), initial_thickness_m=um_to_m(30.0))
        omega = rpm_to_rad_per_s(600.0, "ccw")
        s23.update_derived_fields(omega, sc1_23.to_si())
        s60.update_derived_fields(omega, sc1_60.to_si())
        assert np.mean(np.hypot(s60.ux, s60.uy)[grid.wafer_mask]) > np.mean(
            np.hypot(s23.ux, s23.uy)[grid.wafer_mask]
        )

        # 2. Faster evaporation and faster etching at 60C
        res_23 = run_simulation(
            _static_dispense_recipe(sc1_23, name="sc1_23", duration_s=0.25),
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        )
        res_60 = run_simulation(
            _static_dispense_recipe(sc1_60, name="sc1_60", duration_s=0.25),
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        )
        assert res_60.mass_balance.evaporated_volume_ml > res_23.mass_balance.evaporated_volume_ml
        assert (
            res_60.module_outputs["etching"].mean_etch_amount
            > res_23.module_outputs["etching"].mean_etch_amount
        )

    def test_auto_temp_scaling_false_disables_thermal_scaling(self) -> None:
        sc1_23_raw = replace(DEFAULT_FLUID_PRESETS["SC1"], temperature_c=23.0, auto_temp_scaling=False)
        sc1_60_raw = replace(DEFAULT_FLUID_PRESETS["SC1"], temperature_c=60.0, auto_temp_scaling=False)
        cfg = SimConfig(grid_resolution=32, output_fps=20.0)
        machine = MachineConfig.eos()

        res_23 = run_simulation(
            _static_dispense_recipe(sc1_23_raw, name="raw23", duration_s=0.2),
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        )
        res_60 = run_simulation(
            _static_dispense_recipe(sc1_60_raw, name="raw60", duration_s=0.2),
            machine,
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        )
        assert res_60.mass_balance.evaporated_volume_ml == pytest.approx(
            res_23.mass_balance.evaporated_volume_ml, rel=1e-12
        )
        assert res_60.module_outputs["etching"].mean_etch_amount == pytest.approx(
            res_23.module_outputs["etching"].mean_etch_amount, rel=1e-12
        )


class TestWaferWettingDielectricAndFootprintCoupling:
    def test_wafer_contact_angle_drives_h_crit_and_preserves_sim_config_override(self) -> None:
        diw = DEFAULT_FLUID_PRESETS["DIW"]
        recipe = _spin_dry_recipe(diw, name="wetting_check", rpm=200.0, duration_s=0.05)
        cfg_default = SimConfig(grid_resolution=32, output_fps=20.0)

        bare_si = DEFAULT_WAFER_PRESETS["Bare Si (HF-last, 75°)"]
        chemox = DEFAULT_WAFER_PRESETS["Hydrophilic Si (ChemOx, 10°)"]

        # 4 um initial film: between ChemOx h_crit (~1.2 um) and Bare Si h_crit (~8.6 um)
        res_bare = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg_default,
            wafer=bare_si,
            initial_film_thickness_um=4.0,
            dt_macro_s=0.05,
        )
        res_chemox = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg_default,
            wafer=chemox,
            initial_film_thickness_um=4.0,
            dt_macro_s=0.05,
        )
        assert res_bare.final_wet_coverage_pct < res_chemox.final_wet_coverage_pct

        # Explicit SimConfig override must still take precedence for AutoTuner
        cfg_override = replace(cfg_default, critical_dewetting_thickness_um=12.0)
        res_override = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg_override,
            wafer=chemox,
            initial_film_thickness_um=4.0,
            dt_macro_s=0.05,
        )
        assert res_override.final_wet_coverage_pct == pytest.approx(0.0)

    def test_wafer_dielectric_capacitance_and_polarity_couple_into_charging(self) -> None:
        diw = DEFAULT_FLUID_PRESETS["DIW"]
        recipe = _static_dispense_recipe(diw, name="chg_wafer", rpm=900.0, duration_s=0.25)
        cfg = SimConfig(grid_resolution=32, output_fps=20.0)
        machine = MachineConfig.eos()

        teos_100 = DEFAULT_WAFER_PRESETS["Thermal SiO2 / TEOS (100nm, 25°)"]
        teos_200 = replace(teos_100, name="TEOS_200nm", oxide_thickness_nm=200.0)
        sin_pos = DEFAULT_WAFER_PRESETS["SiN (100nm, 45°)"]

        chg_100: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg,
            wafer=teos_100,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        chg_200: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg,
            wafer=teos_200,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        chg_sin: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg,
            wafer=sin_pos,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]

        assert chg_100.mean_potential_v < 0.0
        assert chg_sin.mean_potential_v > 0.0
        # Doubling oxide thickness halves C_kpfm -> doubles potential magnitude
        assert chg_200.mean_potential_v == pytest.approx(2.0 * chg_100.mean_potential_v, rel=1e-6)

        # KPFM capacitance is derived exclusively from Wafer oxide stack; SimConfig.kpfm_capacitance is ignored
        cfg_half_cap = replace(cfg, kpfm_capacitance=cfg.kpfm_capacitance * 0.5)
        chg_unscaled: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg_half_cap,
            wafer=teos_100,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        assert chg_unscaled.mean_potential_v == pytest.approx(chg_100.mean_potential_v, rel=1e-12)

        # Charging efficiency scales potential linearly
        cfg_double_eff = replace(cfg, charging_efficiency=cfg.charging_efficiency * 2.0)
        chg_scaled: ChargingResult = run_simulation(
            recipe,
            machine,
            cfg_double_eff,
            wafer=teos_100,
            modules=[ChargingModule(record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        assert chg_scaled.mean_potential_v == pytest.approx(2.0 * chg_100.mean_potential_v, rel=1e-6)

    def test_tool_nozzle_geometry_drives_unified_footprint_across_all_modules(self) -> None:
        dhf = DEFAULT_FLUID_PRESETS["DHF (1:500)"]
        recipe = _static_dispense_recipe(dhf, name="footprint", rpm=400.0, duration_s=0.2)
        cfg = SimConfig(grid_resolution=36, output_fps=20.0, pre_defect_count=100, pre_seed=7)

        tool_narrow = MachineConfig.eos()
        tool_wide = replace(tool_narrow, nozzle_radius_mm=6.0, nozzle_z_height_mm=45.0)

        mods_narrow = [
            build_coupled_module("etching", record_keyframes=False),
            build_coupled_module("pre", record_keyframes=False),
            build_coupled_module("charging", record_keyframes=False),
        ]
        mods_wide = [
            build_coupled_module("etching", record_keyframes=False),
            build_coupled_module("pre", record_keyframes=False),
            build_coupled_module("charging", record_keyframes=False),
        ]

        res_narrow = run_simulation(recipe, tool_narrow, cfg, modules=mods_narrow, dt_macro_s=0.05)
        res_wide = run_simulation(recipe, tool_wide, cfg, modules=mods_wide, dt_macro_s=0.05)

        # Wider nozzle footprint spreads the same flow over a larger area -> lower peak thickness
        assert np.max(res_wide.final_film_thickness_um) < np.max(res_narrow.final_film_thickness_um)
        # Etching, PRE dose, and Charging all respond to the widened nozzle footprint
        etch_narrow: EtchingResult = res_narrow.module_outputs["etching"]
        etch_wide: EtchingResult = res_wide.module_outputs["etching"]
        assert etch_wide.mean_etch_amount > etch_narrow.mean_etch_amount

        pre_narrow: PREResult = res_narrow.module_outputs["pre"]
        pre_wide: PREResult = res_wide.module_outputs["pre"]
        assert float(np.max(pre_wide.final_cleaning_dose)) != pytest.approx(
            float(np.max(pre_narrow.final_cleaning_dose)), rel=1e-3
        )

        chg_diw_recipe = _static_dispense_recipe(
            DEFAULT_FLUID_PRESETS["DIW"], name="footprint_chg", rpm=900.0, duration_s=0.2
        )
        chg_narrow: ChargingResult = run_simulation(
            chg_diw_recipe,
            tool_narrow,
            cfg,
            modules=[build_coupled_module("charging", record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        chg_wide: ChargingResult = run_simulation(
            chg_diw_recipe,
            tool_wide,
            cfg,
            modules=[build_coupled_module("charging", record_keyframes=False)],
            dt_macro_s=0.05,
        ).module_outputs["charging"]
        assert abs(chg_wide.mean_potential_v) != pytest.approx(
            abs(chg_narrow.mean_potential_v), rel=1e-3, abs=0.0
        )


class TestLiquidCacheKeyAndReplayParity:
    def test_cache_key_invalidates_on_wafer_environment_tool_and_fluid_fields(self) -> None:
        base_fluid = DEFAULT_FLUID_PRESETS["DHF (1:500)"]
        base_recipe = _static_dispense_recipe(base_fluid, name="cache_inv")
        base_tool = MachineConfig.eos()
        base_wafer = WaferGeometry()
        base_env = EnvironmentProperties.cleanroom_air()
        cfg = SimConfig(grid_resolution=32)

        k0 = compute_liquid_cache_key(
            base_recipe,
            base_tool,
            cfg,
            grid_resolution=32,
            wafer=base_wafer,
            environment=base_env,
        )

        # Wafer changes
        assert (
            compute_liquid_cache_key(
                base_recipe,
                base_tool,
                cfg,
                grid_resolution=32,
                wafer=DEFAULT_WAFER_PRESETS["Bare Si (HF-last, 75°)"],
                environment=base_env,
            )
            != k0
        )
        # Environment changes
        assert (
            compute_liquid_cache_key(
                base_recipe,
                base_tool,
                cfg,
                grid_resolution=32,
                wafer=base_wafer,
                environment=EnvironmentProperties.dry_n2_purge(),
            )
            != k0
        )
        # Tool nozzle geometry & timing changes
        assert (
            compute_liquid_cache_key(
                base_recipe,
                replace(base_tool, nozzle_z_height_mm=30.0),
                cfg,
                grid_resolution=32,
                wafer=base_wafer,
                environment=base_env,
            )
            != k0
        )
        assert (
            compute_liquid_cache_key(
                base_recipe,
                replace(base_tool, arm_change_pause_s=2.5),
                cfg,
                grid_resolution=32,
                wafer=base_wafer,
                environment=base_env,
            )
            != k0
        )
        # New Fluid fields: temperature_c, solvent_type, auto_temp_scaling, etch_activity
        for fluid_override in (
            replace(base_fluid, temperature_c=60.0),
            replace(base_fluid, solvent_type="organic"),
            replace(base_fluid, auto_temp_scaling=False),
            replace(base_fluid, etch_activity=0.0),
        ):
            r_mod = _static_dispense_recipe(fluid_override, name="cache_inv")
            assert (
                compute_liquid_cache_key(
                    r_mod,
                    base_tool,
                    cfg,
                    grid_resolution=32,
                    wafer=base_wafer,
                    environment=base_env,
                )
                != k0
            )

    def test_replay_coupled_modules_preserves_wafer_env_tool_parity(self, tmp_path: Path) -> None:
        recipe = _static_dispense_recipe(
            DEFAULT_FLUID_PRESETS["SC1"], name="replay_4d", rpm=600.0, duration_s=0.25
        )
        wafer = DEFAULT_WAFER_PRESETS["SiN (100nm, 45°)"]
        env = EnvironmentProperties.dry_n2_purge()
        tool = replace(MachineConfig.eos(), nozzle_radius_mm=3.5, nozzle_z_height_mm=25.0)
        cfg = SimConfig(grid_resolution=32, pre_defect_count=150, pre_seed=11, keyframe_fps=10.0)

        direct_res = run_simulation(
            recipe,
            tool,
            cfg,
            wafer=wafer,
            environment=env,
            modules=[
                build_coupled_module("etching", record_keyframes=False),
                build_coupled_module("pre", record_keyframes=False),
                build_coupled_module("charging", record_keyframes=False),
            ],
            dt_macro_s=0.05,
        )

        cache = LiquidTrajectoryCache(max_entries=2, cache_dir=tmp_path)
        try:
            traj = cache.get_or_compute(
                recipe,
                tool,
                cfg,
                grid_resolution=32,
                wafer=wafer,
                environment=env,
                dt_macro_s=0.05,
                record_keyframes=False,
            )
            assert traj is not None
            replay_res = replay_coupled_modules(
                traj,
                recipe,
                cfg,
                module_names=("etching", "pre", "charging"),
                record_keyframes=False,
            )
            assert replay_res is not None

            e_dir = direct_res.module_outputs["etching"]
            e_rep = replay_res.module_outputs["etching"]
            assert abs(e_rep.mean_etch_amount - e_dir.mean_etch_amount) / max(
                1e-12, abs(e_dir.mean_etch_amount)
            ) < 1e-3

            c_dir = direct_res.module_outputs["charging"]
            c_rep = replay_res.module_outputs["charging"]
            assert c_rep.mean_potential_v > 0.0
            assert abs(c_rep.mean_potential_v - c_dir.mean_potential_v) / max(
                1e-12, abs(c_dir.mean_potential_v)
            ) < 1e-3
        finally:
            cache.clear()


class TestReviewFollowUps:
    """Regression tests for code-review findings W1-W6 and nitpicks on ticket 03."""

    def test_w1_replay_matches_direct_run_for_non_diw_fluid(self, tmp_path: Path) -> None:
        recipe = _static_dispense_recipe(
            DEFAULT_FLUID_PRESETS["IPA"], name="replay_ipa", rpm=600.0, duration_s=0.25
        )
        tool = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=32, pre_defect_count=150, pre_seed=11, keyframe_fps=10.0)
        direct = run_simulation(
            recipe,
            tool,
            cfg,
            modules=[
                build_coupled_module("pre", record_keyframes=False),
                build_coupled_module("charging", record_keyframes=False),
            ],
            dt_macro_s=0.05,
        )
        cache = LiquidTrajectoryCache(max_entries=2, cache_dir=tmp_path)
        try:
            traj = cache.get_or_compute(
                recipe,
                tool,
                cfg,
                grid_resolution=32,
                dt_macro_s=0.05,
                record_keyframes=False,
            )
            assert traj is not None
            replay = replay_coupled_modules(
                traj, recipe, cfg, module_names=("pre", "charging"), record_keyframes=False
            )
            assert replay is not None
            d = direct.module_outputs["charging"].mean_potential_v
            r = replay.module_outputs["charging"].mean_potential_v
            assert abs(r - d) / max(1e-12, abs(d)) < 1e-3
        finally:
            cache.clear()

    def test_w1_h_crit_depends_on_fluid(self) -> None:
        from eos_sim.physics.film_solver import CriticalThicknessCache

        cfg_si = SimConfig().to_si()
        wafer_si = WaferGeometry().to_si()
        c = CriticalThicknessCache()
        h_diw = c.get(cfg_si, wafer_si, FluidProperties.diw())
        h_ipa = c.get(cfg_si, wafer_si, FluidProperties.ipa())
        assert h_diw != h_ipa
        assert c.get(cfg_si, wafer_si, FluidProperties.diw()) == h_diw  # memoized

    def test_girifalco_good_effective_contact_angle_and_h_crit(self) -> None:
        from eos_sim.core.presets import DEFAULT_FLUID_PRESETS
        from eos_sim.physics.film_solver import (
            derive_critical_dewetting_thickness_m,
            derive_effective_contact_angle_rad,
        )

        bare_si = WaferGeometry(name="Bare Si", contact_angle_deg=75.0).to_si()
        diw_si = DEFAULT_FLUID_PRESETS["DIW"].to_si()
        ipa_si = DEFAULT_FLUID_PRESETS["IPA"].to_si()

        theta_diw = derive_effective_contact_angle_rad(bare_si, diw_si)
        assert theta_diw == pytest.approx(bare_si.contact_angle_rad)

        theta_ipa = derive_effective_contact_angle_rad(bare_si, ipa_si)
        assert theta_ipa == pytest.approx(0.0)

        h_diw = derive_critical_dewetting_thickness_m(bare_si, diw_si)
        h_ipa = derive_critical_dewetting_thickness_m(bare_si, ipa_si)
        assert h_ipa == pytest.approx(1.0e-8)
        assert h_ipa < h_diw

        zero_sigma = replace(ipa_si, surface_tension_n_m=0.0)
        assert derive_effective_contact_angle_rad(bare_si, zero_sigma) == pytest.approx(0.0)

        # W1: FluidProperties.diw() reproduces bare_si.contact_angle_rad identically
        assert derive_effective_contact_angle_rad(
            bare_si, FluidProperties.diw().to_si()
        ) == pytest.approx(bare_si.contact_angle_rad)

        # C1: Heated fluid with auto_temp_scaling=True reduces sigma(T), theta_eff, and h_crit
        from eos_sim.physics.film_solver import effective_surface_tension_n_m

        sc1_scaled = DEFAULT_FLUID_PRESETS["SC1"].to_si()
        sc1_unscaled = replace(sc1_scaled, auto_temp_scaling=False)
        assert effective_surface_tension_n_m(sc1_scaled) < effective_surface_tension_n_m(sc1_unscaled)
        assert derive_effective_contact_angle_rad(bare_si, sc1_scaled) < (
            derive_effective_contact_angle_rad(bare_si, sc1_unscaled)
        )
        assert derive_critical_dewetting_thickness_m(bare_si, sc1_scaled) < (
            derive_critical_dewetting_thickness_m(bare_si, sc1_unscaled)
        )

    def test_w2_explicit_override_equal_to_default_is_respected(self) -> None:
        from eos_sim.physics.film_solver import (
            resolve_critical_dewetting_thickness_m,
            resolve_edge_exclusion_mm,
        )

        wafer_si = replace(WaferGeometry(), contact_angle_deg=80.0, edge_exclusion_mm=7.0).to_si()
        auto = SimConfig().to_si()
        forced = SimConfig(critical_dewetting_override=True, edge_exclusion_override=True).to_si()
        assert resolve_critical_dewetting_thickness_m(
            forced, wafer_si
        ) == pytest.approx(forced.critical_dewetting_thickness_m)
        assert resolve_edge_exclusion_mm(forced, wafer_si) == pytest.approx(
            forced.edge_exclusion_m * 1000.0
        )
        assert resolve_edge_exclusion_mm(auto, wafer_si) == pytest.approx(7.0)

    def test_w2_override_flags_roundtrip_and_invalidate_cache_key(self) -> None:
        cfg = SimConfig(critical_dewetting_override=True)
        assert SimConfig.from_dict(cfg.to_dict()).critical_dewetting_override is True
        recipe = _static_dispense_recipe(FluidProperties.diw())
        tool = MachineConfig.eos()
        k_auto = compute_liquid_cache_key(recipe, tool, SimConfig(), grid_resolution=32)
        k_forced = compute_liquid_cache_key(recipe, tool, cfg, grid_resolution=32)
        assert k_auto != k_forced

    def test_w3_default_tool_footprint_is_identity(self) -> None:
        from eos_sim.physics.film_solver import resolve_nozzle_footprint_m

        machine_si = MachineConfig.eos().to_si()
        assert resolve_nozzle_footprint_m(0.004, machine_si) == pytest.approx(0.004)
        assert resolve_nozzle_footprint_m(0.004, None) == pytest.approx(0.004)

    def test_w6_polarity_validation(self) -> None:
        with pytest.raises(ValueError):
            WaferGeometry(surface_charge_polarity=2.0)
        with pytest.raises(ValueError):
            WaferGeometry(surface_charge_polarity=float("nan"))

    def test_nitpick_modules_satisfy_context_aware_protocol(self) -> None:
        from eos_sim.physics.runner import ContextAwarePhysicsModule

        for name in ("etching", "pre", "charging"):
            assert isinstance(build_coupled_module(name), ContextAwarePhysicsModule)
