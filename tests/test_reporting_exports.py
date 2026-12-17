"""Tests for headless CSV, OO Matplotlib PNG, and streaming MP4 video export."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.core.units import m_to_mm
from eos_sim.physics.preview import (
    LivePreviewBundle,
    PreviewFilmData,
    build_live_preview_bundle,
    build_live_preview_payload,
)
from eos_sim.physics.runner import SimulationResult, run_simulation
from eos_sim.reporting.execution import SimulationRunSpec, VideoOutputSpec, execute_simulation
from eos_sim.reporting.export import (
    export_radial_profile_csv,
    export_time_series_csv,
    render_film_summary_png,
)
from eos_sim.reporting.live_export import (
    render_live_liquid_film_video_mp4,
    render_live_moving_pattern_png,
    render_live_preview_video_mp4,
)
from eos_sim.reporting.video_stream import (
    StreamingFilmVideoWriter,
    export_simulation_video,
    write_keyframes_to_mp4,
)


def _sample_recipe() -> Recipe:
    return Recipe(
        name="export_test",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1000.0,
                total_duration_s=0.4,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-40.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                fluid=FluidProperties.diw(),
            ),
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                total_duration_s=0.4,
                spin_params=SpinParams(mode="Simple", rpm=1000.0),
                steps=[],
                fluid=FluidProperties.ipa(),
            ),
        ],
    )


@pytest.fixture(scope="module")
def sample_result() -> SimulationResult:
    cfg = SimConfig(grid_resolution=48, output_fps=15.0, keyframe_fps=10.0)
    return run_simulation(
        _sample_recipe(),
        MachineConfig.eos(),
        cfg,
        initial_film_thickness_um=15.0,
    )


class TestCsvAndOOPngExports:
    def test_radial_and_timeseries_csv_exports(
        self, tmp_path: Path, sample_result: SimulationResult
    ) -> None:
        rad_csv = export_radial_profile_csv(tmp_path / "radial.csv", sample_result)
        assert rad_csv.exists()
        with rad_csv.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == [
            "radius_mm",
            "film_thickness_mean_um",
            "film_thickness_std_um",
            "wall_shear_mean_pa",
            "chemical_freshness_mean",
            "cell_count",
        ]
        assert len(rows) == 1 + len(sample_result.radial_film_thickness_um.r_centers_mm)

        ts_csv = export_time_series_csv(tmp_path / "timeseries.csv", sample_result)
        assert ts_csv.exists()
        with ts_csv.open("r", encoding="utf-8-sig", newline="") as f:
            ts_rows = list(csv.reader(f))
        assert ts_rows[0] == [
            "time_s",
            "rpm",
            "wet_coverage_pct",
            "dry_out_front_radius_mm",
            "mean_thickness_um",
        ]
        assert len(ts_rows) == 1 + len(sample_result.time_series.time_s)

    def test_oo_png_render_without_pyplot_pollution(
        self, tmp_path: Path, sample_result: SimulationResult
    ) -> None:
        png_path = render_film_summary_png(tmp_path / "summary.png", sample_result)
        assert png_path.exists()
        raw = png_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

        # Subprocess check: importing and calling render_film_summary_png never imports pyplot
        code = "\n".join(
            [
                "import sys, tempfile",
                "from pathlib import Path",
                "from eos_sim.core.config import SimConfig",
                "from eos_sim.core.models import MachineConfig, Process, Recipe, SpinParams, FluidProperties",
                "from eos_sim.physics.runner import run_simulation",
                "from eos_sim.reporting.export import render_film_summary_png",
                "r = Recipe(processes=[Process(arm_id=0, flow_rate_ml_min=0.0, total_duration_s=0.1, spin_params=SpinParams(rpm=300.0), fluid=FluidProperties.diw())])",
                "res = run_simulation(r, MachineConfig.eos(), SimConfig(grid_resolution=32, output_fps=10.0), initial_film_thickness_um=10.0)",
                "with tempfile.TemporaryDirectory() as d:",
                "    render_film_summary_png(Path(d) / 'out.png', res)",
                "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot was imported!'",
                "assert 'tkinter' not in sys.modules",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr or proc.stdout


class TestStreamingVideoExport:
    def test_export_simulation_video_streams_without_buffering_keyframes(
        self, tmp_path: Path
    ) -> None:
        cfg = SimConfig(grid_resolution=48, output_fps=15.0, keyframe_fps=10.0)
        mp4_path = tmp_path / "streamed.mp4"
        res, out_path = export_simulation_video(
            mp4_path,
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            frame_size=(480, 480),
            initial_film_thickness_um=15.0,
        )
        assert out_path == mp4_path
        assert mp4_path.exists() and mp4_path.stat().st_size > 0
        # Keyframes were NOT buffered in memory during streaming export
        assert len(res.keyframes) == 0

        cap = cv2.VideoCapture(str(mp4_path))
        try:
            assert cap.isOpened()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            assert frame_count >= 5
            assert (width, height) == (480, 480)
        finally:
            cap.release()

    def test_write_keyframes_to_mp4(
        self, tmp_path: Path, sample_result: SimulationResult
    ) -> None:
        out_path = write_keyframes_to_mp4(
            tmp_path / "from_keyframes.mp4",
            sample_result.keyframes,
            wafer_radius_mm=m_to_mm(sample_result.grid.wafer_radius_m),
            fps=10.0,
            frame_size=(360, 360),
        )
        assert out_path.exists() and out_path.stat().st_size > 0
        cap = cv2.VideoCapture(str(out_path))
        try:
            assert cap.isOpened()
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(sample_result.keyframes)
        finally:
            cap.release()


class TestLivePreviewExports:
    def test_render_live_preview_video_mp4_respects_film_toggle_and_speed(
        self, tmp_path: Path
    ) -> None:
        cfg = SimConfig(grid_resolution=48, output_fps=15.0)
        payload = build_live_preview_payload(
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            include_film=True,
            preview_grid_resolution=32,
        )

        mp4_film = render_live_preview_video_mp4(
            tmp_path / "live_film_1x.mp4",
            payload,
            show_film=True,
            playback_speed=1.0,
            output_fps=15.0,
            frame_size=(640, 480),
        )
        mp4_nofilm = render_live_preview_video_mp4(
            tmp_path / "live_nofilm_1x.mp4",
            payload,
            show_film=False,
            playback_speed=1.0,
            output_fps=15.0,
            frame_size=(640, 480),
        )
        mp4_fast = render_live_preview_video_mp4(
            tmp_path / "live_film_2x.mp4",
            payload,
            show_film=True,
            playback_speed=2.0,
            output_fps=15.0,
            frame_size=(640, 480),
        )

        for p in (mp4_film, mp4_nofilm, mp4_fast):
            assert p.exists() and p.stat().st_size > 0

        def _read_info(p: Path) -> tuple[int, int, int, np.ndarray]:
            cap = cv2.VideoCapture(str(p))
            try:
                assert cap.isOpened()
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frames_read = []
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    frames_read.append(fr)
                assert len(frames_read) >= 2
                mid_frame = frames_read[len(frames_read) // 2]
                return n_frames, w, h, mid_frame
            finally:
                cap.release()

        n1, w1, h1, mid_film = _read_info(mp4_film)
        n_nf, _, _, mid_nofilm = _read_info(mp4_nofilm)
        n2, _, _, _ = _read_info(mp4_fast)

        assert (w1, h1) == (640, 480)
        assert n1 == n_nf
        assert n2 < n1
        # Film overlay visibly changes wafer disc pixels relative to hidden film
        assert float(np.mean(np.abs(mid_film.astype(np.float32) - mid_nofilm.astype(np.float32)))) > 0.5

    def test_render_live_moving_pattern_png(self, tmp_path: Path) -> None:
        cfg = SimConfig(grid_resolution=48, nozzle_impact_radius_mm=5.0)
        payload = build_live_preview_payload(
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            include_film=False,
        )
        png_path = render_live_moving_pattern_png(
            tmp_path / "live_pattern.png",
            payload,
            image_size=(640, 480),
        )
        assert png_path.exists()
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        img = cv2.imread(str(png_path))
        assert img is not None
        assert img.shape == (480, 640, 3)
        # Dark #050608 corner background -> BGR (8, 6, 5)
        assert np.all(img[470, 630] == np.array([8, 6, 5], dtype=np.uint8))
        # Cyan #4ce8ff wafer rim / trajectory pixels -> BGR (255, 232, 76)
        cyan_mask = (img[:, :, 0] > 200) & (img[:, :, 1] > 180) & (img[:, :, 2] < 120)
        assert int(np.count_nonzero(cyan_mask)) > 100

    def test_execute_simulation_wires_modules_videos_and_progress_file(self, tmp_path: Path) -> None:
        cfg = SimConfig(grid_resolution=48, output_fps=10.0)
        film_mp4 = tmp_path / "film.mp4"
        etch_mp4 = tmp_path / "etch.mp4"
        prog_json = tmp_path / "progress.json"
        etch_recipe = Recipe(
            name="export_etch_test",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-40.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                    fluid=FluidProperties.dhf(),
                ),
            ],
        )

        res = execute_simulation(
            SimulationRunSpec(
                recipe=etch_recipe,
                machine_config=MachineConfig.eos(),
                sim_config=cfg,
                enabled_modules=("pre",),
                video=VideoOutputSpec(
                    film_path=film_mp4,
                    etching_path=etch_mp4,
                    frame_size=(160, 160),
                ),
                record_keyframes=False,
                track_chemistry=False,
                progress_file_path=prog_json,
            )
        )

        assert set(res.module_outputs) == {"etching", "pre"}
        assert np.any(res.final_chemical_freshness > 0.0)
        assert film_mp4.exists() and film_mp4.stat().st_size > 0
        assert etch_mp4.exists() and etch_mp4.stat().st_size > 0
        assert prog_json.exists()
        prog_data = json.loads(prog_json.read_text(encoding="utf-8"))
        assert prog_data["progress"] == pytest.approx(1.0)

    def test_typed_live_preview_bundle_decode_and_headless_exports(self, tmp_path: Path) -> None:
        cfg = SimConfig(grid_resolution=48, nozzle_impact_radius_mm=5.0)
        bundle = build_live_preview_bundle(
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            include_film=True,
            preview_grid_resolution=32,
        )
        assert isinstance(bundle, LivePreviewBundle)
        assert isinstance(bundle.film, PreviewFilmData)

        frames = bundle.film.decode_film_frames()
        assert frames is not None
        assert frames.shape == (len(bundle.film.times), bundle.film.gn, bundle.film.gn)
        assert frames.dtype == np.uint8

        rf = bundle.film.radial_frame(len(bundle.film.times) - 1)
        assert len(rf.r_centers_mm) == len(rf.mean_um) == len(rf.std_um) == len(rf.counts)
        assert rf.time_s == pytest.approx(bundle.film.times[-1])

        mp4_out = render_live_preview_video_mp4(
            tmp_path / "typed_bundle.mp4",
            bundle,
            show_film=True,
            output_fps=10.0,
            frame_size=(320, 240),
        )
        liquid_mp4_out = render_live_liquid_film_video_mp4(
            tmp_path / "typed_liquid.mp4",
            bundle,
            output_fps=10.0,
            frame_size=(320, 240),
        )
        png_out = render_live_moving_pattern_png(
            tmp_path / "typed_pattern.png",
            bundle,
            image_size=(320, 240),
        )
        assert mp4_out.exists() and mp4_out.stat().st_size > 0
        assert liquid_mp4_out.exists() and liquid_mp4_out.stat().st_size > 0
        assert png_out.exists() and png_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_render_live_liquid_film_video_mp4_respects_speed_and_renders_film(
        self, tmp_path: Path
    ) -> None:
        cfg = SimConfig(grid_resolution=48, output_fps=15.0)
        bundle = build_live_preview_bundle(
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            include_film=True,
            preview_grid_resolution=32,
        )
        mp4_1x = render_live_liquid_film_video_mp4(
            tmp_path / "liquid_1x.mp4",
            bundle,
            playback_speed=1.0,
            output_fps=15.0,
            frame_size=(640, 480),
        )
        mp4_2x = render_live_liquid_film_video_mp4(
            tmp_path / "liquid_2x.mp4",
            bundle,
            playback_speed=2.0,
            output_fps=15.0,
            frame_size=(640, 480),
        )
        assert mp4_1x.exists() and mp4_1x.stat().st_size > 0
        assert mp4_2x.exists() and mp4_2x.stat().st_size > 0

        def _count_and_mid(p: Path) -> tuple[int, int, int, np.ndarray]:
            cap = cv2.VideoCapture(str(p))
            try:
                assert cap.isOpened()
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                frames = []
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    frames.append(fr)
                assert len(frames) >= 2
                return n_frames, w, h, frames[len(frames) // 2]
            finally:
                cap.release()

        n1, w1, h1, mid = _count_and_mid(mp4_1x)
        n2, _, _, _ = _count_and_mid(mp4_2x)
        assert (w1, h1) == (640, 480)
        assert n2 < n1
        # Mid-frame should contain non-background wafer/film colors
        assert int(np.count_nonzero(np.any(mid != np.array([8, 6, 5], dtype=np.uint8), axis=2))) > 5000

    def test_preview_film_radial_time_average(self) -> None:
        cfg = SimConfig(grid_resolution=48, report_interval_mm=5.0, edge_exclusion_mm=3.0)
        bundle = build_live_preview_bundle(
            _sample_recipe(),
            MachineConfig.eos(),
            cfg,
            include_film=True,
            preview_grid_resolution=32,
        )
        assert bundle.film is not None
        avg_rf = bundle.film.radial_time_average()
        assert avg_rf.time_s == pytest.approx(bundle.film.times[-1])
        assert len(avg_rf.r_centers_mm) == len(bundle.film.radial_r_mm)
        assert len(avg_rf.mean_um) == len(bundle.film.radial_r_mm)
        assert len(avg_rf.std_um) == len(bundle.film.radial_r_mm)
        assert len(avg_rf.counts) == len(bundle.film.radial_r_mm)
        assert any(np.isfinite(m) and m > 0.0 for m in avg_rf.mean_um)
        assert all((not np.isfinite(s)) or s >= 0.0 for s in avg_rf.std_um)
