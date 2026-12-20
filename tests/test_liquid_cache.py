"""Tests for shared LiquidTrajectoryCache, coupled replay accuracy, and UnifiedSimulationManager."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.explorer_bundle import (
    ExplorerJobState,
    UnifiedSimulationManager,
    compute_explorer_cache_key,
)
from eos_sim.physics.liquid_cache import (
    LiquidTrajectoryCache,
    compute_liquid_cache_key,
    replay_coupled_modules,
)
from eos_sim.physics.runner import build_coupled_module, run_simulation


def _sample_recipe(name: str = "cache_test") -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=0.25,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )


class TestLiquidTrajectoryCache:
    def test_cache_key_invariance_and_invalidation(self) -> None:
        recipe = _sample_recipe()
        machine = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=40)

        base_key = compute_liquid_cache_key(recipe, machine, cfg, grid_resolution=40)

        # Downstream-only parameter changes MUST hit the same Liquid cache key
        cfg_downstream = replace(
            cfg,
            etching_global_scale=5.0,
            etching_saturation_thickness_um=10.0,
            etching_shear_coeff=0.05,
            etching_impingement_bonus=4.0,
            pre_alpha=0.01,
            pre_beta=1.5,
            pre_defect_count=500,
            pre_redep_coeff=0.1,
            pre_undercut_coeff=1.5,
            pre_defect_size_nm=50.0,
            charging_efficiency=1e-5,
            charging_interfacial_relax_coeff=1e-3,
            surface_diffusion_coeff=0.5,
        )
        assert (
            compute_liquid_cache_key(recipe, machine, cfg_downstream, grid_resolution=40)
            == base_key
        )

        # Liquid / Kinematics / etching_tau_s / resolution changes MUST invalidate
        assert (
            compute_liquid_cache_key(recipe, machine, cfg, grid_resolution=56) != base_key
        )
        assert (
            compute_liquid_cache_key(
                recipe, machine, replace(cfg, etching_tau_s=1.2), grid_resolution=40
            )
            != base_key
        )
        assert (
            compute_liquid_cache_key(
                recipe, machine, replace(cfg, leveling_coeff=2.5), grid_resolution=40
            )
            != base_key
        )
        assert (
            compute_liquid_cache_key(_sample_recipe("other"), machine, cfg, grid_resolution=40)
            != base_key
        )
        # WaferGeometry edge_exclusion_mm and MachineConfig timing changes invalidate via SSOT
        assert (
            compute_liquid_cache_key(
                recipe,
                machine,
                cfg,
                grid_resolution=40,
                wafer=replace(machine.wafer, edge_exclusion_mm=6.0),
            )
            != base_key
        )
        assert (
            compute_liquid_cache_key(
                recipe,
                replace(machine, arm_change_pause_s=2.0),
                cfg,
                grid_resolution=40,
            )
            != base_key
        )
        from eos_sim.physics.liquid_cache import LIQUID_CONFIG_FIELDS, _LIQUID_OVERRIDE_FLAGS

        assert {
            "edge_exclusion_mm",
            "transition_arm_speed_ratio",
            "arm_change_pause_s",
            "center_pause_s",
        }.isdisjoint(LIQUID_CONFIG_FIELDS)
        assert _LIQUID_OVERRIDE_FLAGS == ("critical_dewetting_override",)

    def test_lru_eviction_and_disk_cleanup(self, tmp_path: Path) -> None:
        cache = LiquidTrajectoryCache(max_entries=2, cache_dir=tmp_path)
        machine = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=32, output_fps=15.0)

        r1 = _sample_recipe("r1")
        r2 = _sample_recipe("r2")
        r3 = _sample_recipe("r3")

        t1 = cache.get_or_compute(r1, machine, cfg, grid_resolution=32)
        t2 = cache.get_or_compute(r2, machine, cfg, grid_resolution=32)
        assert t1 is not None and t2 is not None
        assert len(cache) == 2
        assert t1.memmap_path.exists()
        assert t2.memmap_path.exists()

        # Touch t1 so t2 becomes LRU, then insert t3 -> t2 should be evicted & unlinked
        assert cache.get(t1.cache_key) is not None
        t3 = cache.get_or_compute(r3, machine, cfg, grid_resolution=32)
        assert t3 is not None
        assert len(cache) == 2
        assert t1.memmap_path.exists()
        assert not t2.memmap_path.exists()
        assert t3.memmap_path.exists()

        cache.clear()
        assert len(cache) == 0
        assert not t1.memmap_path.exists()
        assert not t3.memmap_path.exists()

    def test_replay_coupled_modules_matches_direct_simulation(self, tmp_path: Path) -> None:
        recipe = _sample_recipe()
        machine = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=40, pre_defect_count=200, pre_seed=77, keyframe_fps=10.0)

        direct_mods = [
            build_coupled_module("etching", record_keyframes=True),
            build_coupled_module("pre", record_keyframes=True),
            build_coupled_module("charging", record_keyframes=True),
        ]
        direct_res = run_simulation(recipe, machine, cfg, modules=direct_mods)

        cache = LiquidTrajectoryCache(max_entries=2, cache_dir=tmp_path)
        try:
            traj = cache.get_or_compute(recipe, machine, cfg, grid_resolution=40)
            assert traj is not None
            replay_res = replay_coupled_modules(
                traj,
                recipe,
                cfg,
                module_names=("etching", "pre", "charging"),
                record_keyframes=True,
            )
            assert replay_res is not None

            # Etching fidelity (float32 memmap vs float64)
            e_dir = direct_res.module_outputs["etching"]
            e_rep = replay_res.module_outputs["etching"]
            rel_etch = abs(e_rep.mean_etch_amount - e_dir.mean_etch_amount) / max(
                1e-12, abs(e_dir.mean_etch_amount)
            )
            assert rel_etch < 1e-3

            # PRE fidelity
            p_dir = direct_res.module_outputs["pre"]
            p_rep = replay_res.module_outputs["pre"]
            assert abs(p_rep.overall_pre_pct - p_dir.overall_pre_pct) < 1.5
            rel_dose = float(
                np.max(np.abs(p_rep.final_cleaning_dose - p_dir.final_cleaning_dose))
            ) / max(1e-12, float(np.max(p_dir.final_cleaning_dose)))
            assert rel_dose < 1e-3

            # Charging fidelity
            c_dir = direct_res.module_outputs["charging"]
            c_rep = replay_res.module_outputs["charging"]
            rel_chg = abs(c_rep.max_abs_potential_v - c_dir.max_abs_potential_v) / max(
                1e-12, abs(c_dir.max_abs_potential_v)
            )
            assert rel_chg < 1e-3
        finally:
            cache.clear()


class TestUnifiedSimulationManager:
    def test_cross_module_cache_hit_and_preview_vs_simulation(self) -> None:
        recipe = _sample_recipe("unified_smoke")
        machine = MachineConfig.eos()
        cfg = SimConfig(grid_resolution=40, pre_defect_count=150, keyframe_fps=10.0)

        mgr = UnifiedSimulationManager(max_trajectory_entries=2, max_workers=2)
        try:
            etch_key = compute_explorer_cache_key(
                "etching", "preview", recipe, machine, cfg, grid_resolution=40
            )
            mgr.submit_explorer(
                etch_key,
                module_name="etching",
                mode="preview",
                recipe=recipe,
                machine_config=machine,
                sim_config=cfg,
                grid_resolution=40,
            )

            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = mgr.status_explorer(etch_key)
                if st.state == ExplorerJobState.READY:
                    break
                assert st.state != ExplorerJobState.ERROR, st.error
                time.sleep(0.05)
            assert mgr.status_explorer(etch_key).state == ExplorerJobState.READY
            assert mgr.has_liquid_cache(recipe, machine, cfg, grid_resolution=40)

            # Tweak PRE parameter and run PRE -> Liquid trajectory must remain cached!
            cfg_pre = replace(cfg, pre_alpha=0.005)
            assert mgr.has_liquid_cache(recipe, machine, cfg_pre, grid_resolution=40)
            pre_key = compute_explorer_cache_key(
                "pre", "simulation", recipe, machine, cfg_pre, grid_resolution=40
            )
            mgr.submit_explorer(
                pre_key,
                module_name="pre",
                mode="simulation",
                recipe=recipe,
                machine_config=machine,
                sim_config=cfg_pre,
                grid_resolution=40,
            )
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = mgr.status_explorer(pre_key)
                if st.state == ExplorerJobState.READY:
                    break
                assert st.state != ExplorerJobState.ERROR, st.error
                time.sleep(0.05)
            pre_status = mgr.status_explorer(pre_key)
            assert pre_status.state == ExplorerJobState.READY
            assert pre_status.bundle is not None
            assert pre_status.result is not None
        finally:
            mgr.shutdown(wait=True)

    def test_dual_nozzle_cache_key_sensitivity_and_replay_metadata(
        self, tmp_path: Path
    ) -> None:
        machine = MachineConfig.treos()
        cfg = SimConfig(grid_resolution=32, output_fps=10.0, keyframe_fps=10.0)
        base_recipe = Recipe(
            name="treos_cache",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=2,
                    flow_rate_ml_min=800.0,
                    side_flow_rate_ml_min=400.0,
                    total_duration_s=0.2,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        base_key = compute_liquid_cache_key(base_recipe, machine, cfg, grid_resolution=32)

        # Changing only side_flow_rate_ml_min invalidates cache key
        recipe_diff_side_flow = Recipe(
            name="treos_cache",
            spin_dir="ccw",
            processes=[replace(base_recipe.processes[0], side_flow_rate_ml_min=550.0)],
        )
        assert (
            compute_liquid_cache_key(
                recipe_diff_side_flow, machine, cfg, grid_resolution=32
            )
            != base_key
        )

        # Changing each side-arm geometry parameter invalidates cache key
        arm2 = machine.arms[2]
        for field_name, new_val in (
            ("side_arm_length_mm", (arm2.side_arm_length_mm or 0.0) + 15.0),
            ("side_arm_angle_offset_deg", (arm2.side_arm_angle_offset_deg or 0.0) + 5.0),
            ("side_arm_branch_dist_mm", (arm2.side_arm_branch_dist_mm or 0.0) + 10.0),
        ):
            mod_arms = dict(machine.arms)
            mod_arms[2] = replace(arm2, **{field_name: new_val})
            mod_machine = replace(machine, arms=mod_arms)
            assert (
                compute_liquid_cache_key(
                    base_recipe, mod_machine, cfg, grid_resolution=32
                )
                != base_key
            )

        # Replay preserves dual-nozzle flow rates & coordinates in substep metadata and KinematicsState
        cache = LiquidTrajectoryCache(max_entries=2, cache_dir=tmp_path)
        try:
            traj = cache.get_or_compute(base_recipe, machine, cfg, grid_resolution=32)
            assert traj is not None
            dual_meta = [m for m in traj.substep_meta if m.side_flow_rate_ml_min > 0.0]
            assert len(dual_meta) > 0
            assert all(m.side_nozzle_pos_wafer_mm is not None for m in dual_meta)
            assert all(m.side_nozzle_pos_chamber_mm is not None for m in dual_meta)
            replayed = replay_coupled_modules(
                traj,
                base_recipe,
                cfg,
                module_names=("etching",),
                record_keyframes=False,
            )
            assert replayed is not None
            assert replayed.mass_balance.relative_error < 1e-5
        finally:
            cache.clear()

