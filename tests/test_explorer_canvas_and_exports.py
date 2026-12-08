"""Tests for ExplorerPlaybackBundle serialization and on-demand MP4 / CSV exports."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.explorer_bundle import (
    ExplorerJobState,
    UnifiedSimulationManager,
    build_explorer_playback_bundle,
    compute_explorer_cache_key,
)
from eos_sim.physics.runner import build_coupled_module, run_simulation
from eos_sim.reporting.export import export_explorer_cumulative_csv, export_explorer_radial_csv
from eos_sim.reporting.live_export import render_explorer_video_mp4


def _fast_recipe() -> Recipe:
    return Recipe(
        name="export_smoke",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1500.0,
                total_duration_s=0.3,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                fluid=FluidProperties.diw(),
            )
        ],
    )


class TestExplorerBundleAndOnDemandExports:
    def test_bundle_serialization_and_on_demand_mp4_for_all_modules(self, tmp_path: Path) -> None:
        cfg = SimConfig(grid_resolution=36, pre_defect_count=120, keyframe_fps=10.0)
        modules = [
            build_coupled_module("etching", record_keyframes=True),
            build_coupled_module("pre", record_keyframes=True),
            build_coupled_module("charging", record_keyframes=True),
        ]
        res = run_simulation(_fast_recipe(), MachineConfig.eos(), cfg, modules=modules)

        for mod_name in ("etching", "pre", "charging"):
            bundle = build_explorer_playback_bundle(mod_name, res, cfg, mode="simulation")
            js = bundle.to_js_dict()
            assert js["module_name"] == mod_name
            assert len(js["times"]) >= 2
            assert bundle.decode_frames_u8() is not None
            assert bundle.decode_radial_arrays() is not None

            if mod_name == "etching":
                assert js["cumulative_primary_std"] is not None
                assert js["cumulative_secondary_axis"] == "right"
                assert js["cumulative_secondary_label"] == "Uniformity (U%)"
            elif mod_name == "pre":
                assert js["cumulative_primary_label"] == "Mean Cleaning Dose"
                assert js["cumulative_primary_std"] is not None
                assert js["cumulative_secondary_axis"] == "right"
                assert js["cumulative_secondary_label"] == "Cumulative PRE (%)"
            elif mod_name == "charging":
                assert js["cumulative_primary_std"] is not None
                assert js["cumulative_secondary"] is None
                assert js["cumulative_min"] is not None and js["cumulative_max"] is not None
                assert js["charge_share"] is not None
                s_pct = js["charge_share"]["surface_pct"][-1]
                l_pct = js["charge_share"]["liquid_pct"][-1]
                assert abs((s_pct + l_pct) - 100.0) < 0.2

            t_val, r_mm, means, stds = bundle.radial_frame(0)
            assert len(r_mm) == len(means) == len(stds) > 0
            assert t_val == bundle.times[0]

            mp4_path = tmp_path / f"{mod_name}.mp4"
            out = render_explorer_video_mp4(
                mp4_path, bundle, playback_speed=2.0, frame_size=(320, 240)
            )
            assert out.exists() and out.stat().st_size > 0
            cap = cv2.VideoCapture(str(out))
            try:
                assert cap.isOpened()
                ok, frame = cap.read()
                assert ok and frame is not None
            finally:
                cap.release()

    def test_no_mp4_generated_by_default_during_simulation(self, tmp_path: Path) -> None:
        cfg = SimConfig(grid_resolution=32, keyframe_fps=10.0)
        mgr = UnifiedSimulationManager(max_trajectory_entries=2, max_workers=1)
        try:
            key = compute_explorer_cache_key(
                "etching", "simulation", _fast_recipe(), MachineConfig.eos(), cfg, grid_resolution=32
            )
            mgr.submit_explorer(
                key,
                module_name="etching",
                mode="simulation",
                recipe=_fast_recipe(),
                machine_config=MachineConfig.eos(),
                sim_config=cfg,
                grid_resolution=32,
            )
            import time

            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                st = mgr.status_explorer(key)
                if st.state == ExplorerJobState.READY:
                    break
                time.sleep(0.05)
            assert mgr.status_explorer(key).state == ExplorerJobState.READY
            assert list(tmp_path.rglob("*.mp4")) == []
            assert list(mgr.trajectory_cache.cache_dir.rglob("*.mp4")) == []
        finally:
            mgr.shutdown(wait=True)

    def test_radial_and_cumulative_csv_exports_with_time_filter(self, tmp_path: Path) -> None:
        rad_path = export_explorer_radial_csv(
            tmp_path / "radial.csv",
            r_centers_mm=[10.0, 20.0],
            mean_vals=[1.2, 3.4],
            std_vals=[0.1, 0.2],
            value_col_prefix="etch_amount_au",
            time_s=0.5,
        )
        with rad_path.open("r", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == ["time_s", "radius_mm", "etch_amount_au_mean", "etch_amount_au_std"]
        assert len(rows) == 3

        cum_full = export_explorer_cumulative_csv(
            tmp_path / "cum_full.csv",
            times_s=[0.0, 0.2, 0.4, 0.6],
            primary_vals=[0.0, 1.0, 2.0, 3.0],
            primary_col="mean_potential_v",
            secondary_vals=[0.0, 1.5, 2.5, 3.5],
            secondary_col="max_abs_potential_v",
            max_time_s=None,
        )
        with cum_full.open("r", encoding="utf-8-sig") as fh:
            full_rows = list(csv.reader(fh))
        assert full_rows[0] == ["time_s", "mean_potential_v", "max_abs_potential_v"]
        assert len(full_rows) == 5

        cum_trunc = export_explorer_cumulative_csv(
            tmp_path / "cum_trunc.csv",
            times_s=[0.0, 0.2, 0.4, 0.6],
            primary_vals=[0.0, 1.0, 2.0, 3.0],
            primary_col="mean_potential_v",
            secondary_vals=[0.0, 1.5, 2.5, 3.5],
            secondary_col="max_abs_potential_v",
            max_time_s=0.35,
        )
        with cum_trunc.open("r", encoding="utf-8-sig") as fh:
            trunc_rows = list(csv.reader(fh))
        assert len(trunc_rows) == 3  # header + t=0.0, t=0.2

    def test_cumulative_csv_extra_columns_and_truncation(self, tmp_path: Path) -> None:
        from eos_sim.reporting.export import export_explorer_cumulative_csv

        out = export_explorer_cumulative_csv(
            tmp_path / "cum_extra.csv",
            times_s=[0.0, 0.2, 0.4],
            primary_vals=[1.0, 2.0, 3.0],
            primary_col="mean_potential_v",
            secondary_vals=[10.0, 20.0, 30.0],
            secondary_col="max_abs_potential_v",
            extra_columns=[
                ("mean_potential_v_std", [0.1, 0.2, 0.3]),
                ("min_potential_v", [-5.0, -6.0, -7.0]),
                ("max_potential_v", [5.0, 6.0, 7.0]),
            ],
            max_time_s=0.25,
        )
        with out.open("r", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == [
            "time_s",
            "mean_potential_v",
            "max_abs_potential_v",
            "mean_potential_v_std",
            "min_potential_v",
            "max_potential_v",
        ]
        assert len(rows) == 3  # header + t=0.0, t=0.2
        assert rows[2][3:] == ["0.2", "-6", "6"]
