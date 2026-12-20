"""TDD tests for dual-nozzle Live Preview bundle, coverage, trajectories, and exports."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)
from eos_sim.physics.preview import (
    build_live_preview_bundle,
    build_live_preview_payload,
    compute_nozzle_coverage_series,
    substep_wafer_trajectory,
)
from eos_sim.reporting.export import (
    export_moving_pattern_csv,
    render_moving_pattern_png,
)
from eos_sim.reporting.live_export import (
    _sample_payload_at_time,
    render_live_liquid_film_video_mp4,
    render_live_moving_pattern_png,
    render_live_preview_video_mp4,
)
from eos_sim.ui.live_preview import render_live_preview_html


def _treos_machine() -> MachineConfig:
    return MachineConfig.treos()


def _dual_nozzle_recipe(
    *,
    main_flow_ml_min: float = 1000.0,
    side_flow_ml_min: float = 500.0,
    duration_s: float = 2.0,
    rpm: float = 60.0,
) -> Recipe:
    return Recipe(
        name="TREOS Dual Test",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=2,
                total_duration_s=duration_s,
                flow_rate_ml_min=main_flow_ml_min,
                side_flow_rate_ml_min=side_flow_ml_min,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                start_from_center=False,
                fluid=FluidProperties.diw(),
                steps=[
                    Step(pos=-50.0, speed=50.0),
                    Step(pos=50.0, speed=50.0),
                ],
            )
        ],
    )


def _all_dry_recipe(duration_s: float = 1.0) -> Recipe:
    return Recipe(
        name="All Dry Spin",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=0,
                total_duration_s=duration_s,
                flow_rate_ml_min=0.0,
                side_flow_rate_ml_min=0.0,
                spin_params=SpinParams(mode="Simple", rpm=500.0),
                start_from_center=False,
                fluid=FluidProperties.diw(),
                steps=[],
            )
        ],
    )


class TestDualNozzlePreviewBundleSchema:
    def test_arms_include_side_nozzle_home_geometry_only_for_dual_arm(self) -> None:
        machine = _treos_machine()
        recipe = _dual_nozzle_recipe(duration_s=1.0)
        cfg = SimConfig()

        bundle = build_live_preview_bundle(
            recipe, machine, cfg, fps=10.0, include_film=False
        )
        arms_by_id = {int(a["arm_id"]): a for a in bundle.arms}

        assert 1 in arms_by_id
        assert 2 in arms_by_id
        assert "side_nozzle" not in arms_by_id[1]

        arm2 = machine.arms[2]
        assert arm2.side_nozzle is not None
        theta_home = arm2.coords_to_angle_rad(arm2.home_mm)
        exp_branch, exp_side = arm2.side_nozzle_coords_mm(theta_home)  # type: ignore[misc]

        side_geo = arms_by_id[2]["side_nozzle"]
        assert side_geo["branch_dist_mm"] == pytest.approx(arm2.side_nozzle.branch_dist_mm, abs=0.01)
        assert side_geo["length_mm"] == pytest.approx(arm2.side_nozzle.length_mm, abs=0.01)
        assert side_geo["angle_offset_deg"] == pytest.approx(arm2.side_nozzle.angle_offset_deg, abs=0.01)
        assert side_geo["home_branch_mm"][0] == pytest.approx(float(exp_branch[0]), abs=0.05)
        assert side_geo["home_branch_mm"][1] == pytest.approx(float(exp_branch[1]), abs=0.05)
        assert side_geo["home_side_mm"][0] == pytest.approx(float(exp_side[0]), abs=0.05)
        assert side_geo["home_side_mm"][1] == pytest.approx(float(exp_side[1]), abs=0.05)

    def test_frames_include_independent_main_and_side_nozzle_state(self) -> None:
        machine = _treos_machine()
        recipe = Recipe(
            name="Toggle Modes",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=2,
                    total_duration_s=1.0,
                    flow_rate_ml_min=1000.0,
                    side_flow_rate_ml_min=0.0,
                    spin_params=SpinParams(mode="Simple", rpm=60.0),
                    steps=[Step(pos=0.0, speed=50.0)],
                ),
                Process(
                    arm_id=2,
                    total_duration_s=1.0,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=500.0,
                    spin_params=SpinParams(mode="Simple", rpm=60.0),
                    steps=[Step(pos=0.0, speed=50.0)],
                ),
                Process(
                    arm_id=2,
                    total_duration_s=1.0,
                    flow_rate_ml_min=800.0,
                    side_flow_rate_ml_min=400.0,
                    spin_params=SpinParams(mode="Simple", rpm=60.0),
                    steps=[Step(pos=0.0, speed=50.0)],
                ),
                Process(
                    arm_id=2,
                    total_duration_s=1.0,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=0.0,
                    spin_params=SpinParams(mode="Simple", rpm=60.0),
                    steps=[Step(pos=0.0, speed=50.0)],
                ),
            ],
        )
        cfg = SimConfig()
        payload = build_live_preview_payload(
            recipe, machine, cfg, fps=10.0, include_film=False
        )
        f = payload["frames"]
        n = len(f["t"])

        for key in ("main_spray", "side_spray", "side_flow", "bx", "by", "scx", "scy", "swx", "swy"):
            assert key in f, f"Missing key {key} in frames"
            assert len(f[key]) == n

        p1_main = [i for i in range(n) if f["proc"][i] == 1 and f["state"][i] == "RUNNING_PROCESS"]
        p2_side = [i for i in range(n) if f["proc"][i] == 2 and f["state"][i] == "RUNNING_PROCESS"]
        p3_both = [i for i in range(n) if f["proc"][i] == 3 and f["state"][i] == "RUNNING_PROCESS"]
        p4_off = [i for i in range(n) if f["proc"][i] == 4 and f["state"][i] == "RUNNING_PROCESS"]

        assert p1_main and all(f["main_spray"][i] == 1 and f["side_spray"][i] == 0 for i in p1_main)
        assert p2_side and all(f["main_spray"][i] == 0 and f["side_spray"][i] == 1 for i in p2_side)
        assert p3_both and all(f["main_spray"][i] == 1 and f["side_spray"][i] == 1 for i in p3_both)
        assert p4_off and all(f["main_spray"][i] == 0 and f["side_spray"][i] == 0 for i in p4_off)

        # Dual arm running frames must populate branch and side coordinates
        sample_i = p3_both[0]
        assert f["bx"][sample_i] is not None and f["by"][sample_i] is not None
        assert f["scx"][sample_i] is not None and f["scy"][sample_i] is not None
        assert f["swx"][sample_i] is not None and f["swy"][sample_i] is not None
        assert f["flow"][sample_i] == pytest.approx(800.0, abs=0.1)
        assert f["side_flow"][sample_i] == pytest.approx(400.0, abs=0.1)

    def test_all_dry_recipe_has_zero_coverage_and_no_spray_frames(self) -> None:
        machine = _treos_machine()
        bundle = build_live_preview_bundle(
            _all_dry_recipe(), machine, SimConfig(), fps=10.0, include_film=False
        )
        f = bundle.frames
        assert len(f["t"]) >= 2
        assert all(v == 0 for v in f["main_spray"])
        assert all(v == 0 for v in f["side_spray"])
        assert all(c == 0.0 for c in f["cov"])

    def test_minimum_duration_process_0_1s_builds_cleanly(self) -> None:
        machine = _treos_machine()
        recipe = _dual_nozzle_recipe(duration_s=0.1)
        bundle = build_live_preview_bundle(
            recipe, machine, SimConfig(), fps=10.0, include_film=False
        )
        f = bundle.frames
        assert len(f["t"]) >= 1
        assert len(f["cov"]) == len(f["t"])
        assert len(f["side_spray"]) == len(f["t"])
        assert len(f["main_spray"]) == len(f["t"])


class TestDualNozzleCoverageAndTrajectory:
    def test_combined_coverage_exceeds_single_nozzle_and_clamps_to_100(self) -> None:
        f_proc = [1, 1, 1]
        f_ang = [0.0, 0.5, 1.0]
        f_cx = [30.0, 30.0, 30.0]
        f_cy = [0.0, 0.0, 0.0]
        f_scx = [-80.0, -80.0, -80.0]
        f_scy = [0.0, 0.0, 0.0]

        cov_main_only = compute_nozzle_coverage_series(
            f_proc, [1, 1, 1], f_ang, f_cx, f_cy,
            wafer_radius_mm=150.0, nozzle_radius_mm=15.0,
        )
        cov_both = compute_nozzle_coverage_series(
            f_proc, [1, 1, 1], f_ang, f_cx, f_cy,
            f_side_spray=[1, 1, 1], f_scx=f_scx, f_scy=f_scy,
            wafer_radius_mm=150.0, nozzle_radius_mm=15.0,
        )
        assert cov_both[-1] > cov_main_only[-1]

        # Heavily overlapping giant footprints must never exceed 100.0%
        cov_overlap = compute_nozzle_coverage_series(
            f_proc, [1, 1, 1], f_ang, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            f_side_spray=[1, 1, 1], f_scx=[5.0, 5.0, 5.0], f_scy=[0.0, 0.0, 0.0],
            wafer_radius_mm=150.0, nozzle_radius_mm=300.0,
        )
        assert all(0.0 <= c <= 100.0 for c in cov_overlap)
        assert cov_overlap[-1] == pytest.approx(100.0, abs=0.01)

    def test_off_wafer_and_none_coordinates_are_skipped_safely(self) -> None:
        f_proc = [1, 1, 1, 1]
        f_spray = [1, 1, 1, 1]
        f_ang = [0.0, 0.0, 0.0, 0.0]
        f_cx: list[float | None] = [200.0, None, 0.0, 220.0]
        f_cy: list[float | None] = [0.0, None, 0.0, 0.0]
        f_scx: list[float | None] = [180.0, None, 190.0, None]
        f_scy: list[float | None] = [0.0, None, 0.0, None]

        cov = compute_nozzle_coverage_series(
            f_proc, f_spray, f_ang, f_cx, f_cy,
            f_side_spray=[1, 1, 1, 1], f_scx=f_scx, f_scy=f_scy,
            wafer_radius_mm=150.0, nozzle_radius_mm=10.0,
        )
        assert cov[0] == 0.0
        assert cov[1] == 0.0
        assert cov[2] > 0.0
        assert cov[3] == cov[2]

        px, py, pbrk = substep_wafer_trajectory(
            f_proc, f_spray, f_ang, f_cx, f_cy, wafer_radius_mm=150.0
        )
        assert len(px) == 1
        assert math.hypot(px[0], py[0]) <= 150.0
        assert pbrk == [1]

    def test_nozzle_toggle_inserts_trajectory_breaks(self) -> None:
        f_proc = [1, 1, 1, 1, 1]
        f_spray = [1, 1, 0, 1, 1]
        f_ang = [0.0, 0.1, 0.2, 0.3, 0.4]
        f_cx: list[float | None] = [0.0, 10.0, 50.0, 80.0, 90.0]
        f_cy: list[float | None] = [0.0, 0.0, 0.0, 0.0, 0.0]

        px, py, pbrk = substep_wafer_trajectory(
            f_proc, f_spray, f_ang, f_cx, f_cy, wafer_radius_mm=150.0
        )
        assert len(px) == len(py) == len(pbrk)
        # Exactly two break markers: start of first segment and restart after spray=0 gap
        assert sum(pbrk) == 2

    def test_dual_channel_mode_switches_insert_independent_breaks(self) -> None:
        # Process transitions: Main-only (1) -> Side-only (2) -> Both (3) -> Off (4)
        f_proc = [1, 1, 2, 2, 3, 3, 4, 4]
        f_main = [1, 1, 0, 0, 1, 1, 0, 0]
        f_side = [0, 0, 1, 1, 1, 1, 0, 0]
        f_ang = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        f_cx: list[float | None] = [20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0]
        f_cy: list[float | None] = [0.0] * 8
        f_scx: list[float | None] = [-30.0, -35.0, -40.0, -45.0, -50.0, -55.0, -60.0, -65.0]
        f_scy: list[float | None] = [0.0] * 8

        mpx, mpy, mbrk = substep_wafer_trajectory(
            f_proc, f_main, f_ang, f_cx, f_cy, wafer_radius_mm=150.0
        )
        spx, spy, sbrk = substep_wafer_trajectory(
            f_proc, f_side, f_ang, f_scx, f_scy, wafer_radius_mm=150.0
        )
        assert len(mpx) == len(mpy) == len(mbrk) > 0
        assert len(spx) == len(spy) == len(sbrk) > 0
        # Main active in procs 1 and 3 -> 2 separate segments
        assert sum(mbrk) == 2
        # Side active in procs 2 and 3 (different process IDs) -> 2 separate segments
        assert sum(sbrk) == 2


def _legacy_payload_without_side_keys() -> dict[str, object]:
    """Minimal legacy payload mimicking pre-dual-nozzle serialized dicts."""
    return {
        "recipe_name": "Legacy Single Nozzle",
        "spin_dir": "ccw",
        "total_duration_s": 0.5,
        "wafer": {
            "radius_mm": 150.0,
            "notch_depth_mm": 15.0,
            "notch_half_width_mm": 7.5,
            "nozzle_impact_radius_mm": 10.0,
            "h_crit_um": 3.0,
        },
        "arms": [
            {
                "arm_id": 1,
                "pivot_mm": [200.0, 200.0],
                "home_mm": [200.0, 0.0],
            }
        ],
        "frames": {
            "t": [0.0, 0.25, 0.5],
            "proc": [1, 1, 1],
            "state": ["RUNNING_PROCESS", "RUNNING_PROCESS", "RUNNING_PROCESS"],
            "step": ["", "", ""],
            "pt": [0.0, 0.25, 0.5],
            "pd": [0.5, 0.5, 0.5],
            "rpm": [60.0, 60.0, 60.0],
            "ang": [0.0, 1.5, 3.0],
            "arm": [1, 1, 1],
            "spray": [1, 1, 1],
            "flow": [1000.0, 1000.0, 1000.0],
            "cx": [20.0, 20.0, 20.0],
            "cy": [0.0, 0.0, 0.0],
            "wx": [20.0, 1.4, -19.8],
            "wy": [0.0, -19.9, -2.8],
            "cov": [1.0, 2.0, 3.0],
        },
        "film": None,
    }


class TestDualNozzleExportsAndHTML:
    def test_sample_payload_at_time_handles_dual_and_legacy_payloads(self) -> None:
        machine = _treos_machine()
        payload = build_live_preview_payload(
            _dual_nozzle_recipe(main_flow_ml_min=900.0, side_flow_ml_min=450.0, duration_s=1.0),
            machine,
            SimConfig(),
            fps=10.0,
            include_film=False,
        )
        s = _sample_payload_at_time(payload, payload["total_duration_s"] * 0.5)
        assert "main_spray" in s
        assert "side_spray" in s
        assert "side_flow" in s
        assert "bx" in s and "by" in s
        assert "scx" in s and "scy" in s
        assert "swx" in s and "swy" in s

        legacy_s = _sample_payload_at_time(_legacy_payload_without_side_keys(), 0.25)
        assert legacy_s["main_spray"] == 1
        assert legacy_s["side_spray"] == 0
        assert legacy_s["side_flow"] == 0.0
        assert legacy_s["scx"] is None
        assert legacy_s["scy"] is None

    def test_live_exports_render_treos_dual_all_dry_and_legacy_payloads(
        self, tmp_path: Path
    ) -> None:
        machine = _treos_machine()
        cfg = SimConfig()

        dual_bundle = build_live_preview_bundle(
            _dual_nozzle_recipe(duration_s=0.4), machine, cfg, fps=10.0, include_film=False
        )
        main_only_bundle = build_live_preview_bundle(
            _dual_nozzle_recipe(main_flow_ml_min=1000.0, side_flow_ml_min=0.0, duration_s=0.4),
            machine, cfg, fps=10.0, include_film=False,
        )
        dry_bundle = build_live_preview_bundle(
            _all_dry_recipe(duration_s=0.4), machine, cfg, fps=10.0, include_film=False
        )
        short_bundle = build_live_preview_bundle(
            _dual_nozzle_recipe(duration_s=0.1), machine, cfg, fps=10.0, include_film=False
        )
        legacy_payload = _legacy_payload_without_side_keys()

        # Moving pattern PNGs
        p_dual = render_live_moving_pattern_png(tmp_path / "pat_dual.png", dual_bundle, image_size=(320, 240))
        p_main = render_live_moving_pattern_png(tmp_path / "pat_main.png", main_only_bundle, image_size=(320, 240))
        p_dry = render_live_moving_pattern_png(tmp_path / "pat_dry.png", dry_bundle, image_size=(320, 240))
        p_short = render_live_moving_pattern_png(tmp_path / "pat_short.png", short_bundle, image_size=(320, 240))
        p_legacy = render_live_moving_pattern_png(tmp_path / "pat_legacy.png", legacy_payload, image_size=(320, 240))

        for p in (p_dual, p_main, p_dry, p_short, p_legacy):
            assert p.exists() and p.stat().st_size > 1000

        # Dual moving pattern must actually render the side trajectory color (#f43f5e / BGR (94, 63, 244))
        img_dual = cv2.imread(str(p_dual))
        img_main = cv2.imread(str(p_main))
        assert img_dual is not None and img_main is not None
        side_bgr = np.array([94, 63, 244], dtype=np.int16)
        dual_side_px = int(np.count_nonzero(np.max(np.abs(img_dual.astype(np.int16) - side_bgr), axis=2) < 25))
        main_side_px = int(np.count_nonzero(np.max(np.abs(img_main.astype(np.int16) - side_bgr), axis=2) < 25))
        assert dual_side_px > 20
        assert main_side_px == 0

        # MP4 videos (chamber & liquid film)
        v_dual = render_live_preview_video_mp4(
            tmp_path / "chamber_dual.mp4", dual_bundle, show_film=False, output_fps=10.0, frame_size=(320, 240)
        )
        v_dry = render_live_preview_video_mp4(
            tmp_path / "chamber_dry.mp4", dry_bundle, show_film=False, output_fps=10.0, frame_size=(320, 240)
        )
        v_legacy = render_live_preview_video_mp4(
            tmp_path / "chamber_legacy.mp4", legacy_payload, show_film=False, output_fps=10.0, frame_size=(320, 240)
        )
        vf_dual = render_live_liquid_film_video_mp4(
            tmp_path / "film_dual.mp4", dual_bundle, output_fps=10.0, frame_size=(320, 240)
        )
        v_short = render_live_preview_video_mp4(
            tmp_path / "chamber_short.mp4", short_bundle, show_film=False, output_fps=10.0, frame_size=(320, 240)
        )
        vf_short = render_live_liquid_film_video_mp4(
            tmp_path / "film_short.mp4", short_bundle, output_fps=10.0, frame_size=(320, 240)
        )
        partial_side_payload = _legacy_payload_without_side_keys()
        arms = partial_side_payload["arms"]
        assert isinstance(arms, list)
        arms[0]["side_nozzle"] = {"branch_dist_mm": 120.0}
        v_partial = render_live_preview_video_mp4(
            tmp_path / "chamber_partial_side.mp4",
            partial_side_payload,
            show_film=False,
            output_fps=10.0,
            frame_size=(320, 240),
        )
        for v in (v_dual, v_dry, v_legacy, vf_dual, v_short, vf_short, v_partial):
            assert v.exists() and v.stat().st_size > 1000

    def test_matplotlib_moving_pattern_exports_include_side_nozzle(self, tmp_path: Path) -> None:
        machine = _treos_machine()
        cfg = SimConfig()
        recipe = _dual_nozzle_recipe(duration_s=0.5)

        csv_path = export_moving_pattern_csv(
            tmp_path / "mp.csv", recipe, machine, cfg, sample_fps=10.0
        )
        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames is not None
            assert "side_flow_rate_ml_min" in reader.fieldnames
            assert "side_nozzle_wafer_x_mm" in reader.fieldnames
            rows = list(reader)
            assert len(rows) >= 2

        png_dual = render_moving_pattern_png(
            tmp_path / "mpl_dual.png", recipe, machine, cfg, sample_fps=10.0, dpi=80
        )
        png_dry = render_moving_pattern_png(
            tmp_path / "mpl_dry.png", _all_dry_recipe(duration_s=0.4), machine, cfg, sample_fps=10.0, dpi=80
        )
        assert png_dual.exists() and png_dual.stat().st_size > 1000
        assert png_dry.exists() and png_dry.stat().st_size > 1000

    def test_live_preview_html_contains_dual_nozzle_y_branch_rendering(self) -> None:
        # Use legacy payload so assertions prove the JS code itself handles Y-branch & dual trails
        html = render_live_preview_html(_legacy_payload_without_side_keys())
        assert "a.side_nozzle" in html
        assert "home_branch_mm" in html
        assert "fSideSpray" in html
        assert "patSX" in html
