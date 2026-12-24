"""Tests for headless moving pattern export, multi-core batch export, and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.core.recipe_io import save_recipe_json
from eos_sim.reporting import (
    BatchExportOptions,
    BatchJobManager,
    BatchJobStatus,
    BatchRecipeInput,
    export_moving_pattern_csv,
    render_moving_pattern_png,
    run_batch_export,
)


def _sample_recipe(name: str = "sample_batch_rec", rpm: float = 500.0) -> Recipe:
    return Recipe(
        name=name,
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1200.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Simple", rpm=rpm),
                steps=[Step(pos=-50.0, speed=40.0), Step(pos=15.0, speed=40.0)],
                fluid=FluidProperties.dhf(),
            )
        ],
    )


def test_moving_pattern_headless_exports(tmp_path: Path) -> None:
    recipe = _sample_recipe("mp_test")
    machine = MachineConfig.eos()
    cfg = SimConfig(grid_resolution=32, output_fps=10.0)

    csv_path = export_moving_pattern_csv(
        tmp_path / "mp.csv", recipe, machine, cfg, sample_fps=20.0
    )
    png_path = render_moving_pattern_png(
        tmp_path / "mp.png", recipe, machine, cfg, sample_fps=20.0, dpi=100
    )

    assert csv_path.exists() and csv_path.stat().st_size > 0
    assert png_path.exists() and png_path.stat().st_size > 0

    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 5
    assert "nozzle_wafer_x_mm" in rows[0]
    assert "nozzle_radius_mm" in rows[0]
    assert float(rows[-1]["time_s"]) > 0.0


def test_multicore_batch_export_error_isolation_video_and_por_comparison(
    tmp_path: Path,
) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    out_dir = tmp_path / "outputs"

    r_por = _sample_recipe("POR_Ref", rpm=400.0)
    r_cand = _sample_recipe("Cand_Fast", rpm=900.0)
    por_json = save_recipe_json(in_dir / "01_POR_Ref.json", r_por)
    cand_json = save_recipe_json(in_dir / "02_Cand_Fast.json", r_cand)
    bad_file = in_dir / "03_Broken_Recipe.json"
    bad_file.write_text("{not valid json!!", encoding="utf-8")

    cfg = SimConfig(grid_resolution=32, output_fps=5.0, keyframe_fps=5.0)
    options = BatchExportOptions(
        include_film=True,
        include_etching=True,
        include_pre=False,
        include_charging=False,
        include_moving_pattern=True,
        include_video=True,
        por_recipe_name="POR_Ref",
        generate_por_comparison=True,
        max_workers=2,
        video_frame_size=(240, 240),
        dt_macro_s=0.2,
    )

    progress_updates: list[tuple[int, int, str]] = []
    report = run_batch_export(
        [
            BatchRecipeInput(name="POR_Ref", recipe_path=por_json),
            BatchRecipeInput(name="Cand_Fast", recipe_path=cand_json),
            BatchRecipeInput(name="Broken_Recipe", recipe_path=bad_file),
        ],
        out_dir,
        machine_config=MachineConfig.eos(),
        sim_config=cfg,
        options=options,
        progress_callback=lambda done, total, name: progress_updates.append((done, total, name)),
    )

    assert report.cancelled is False
    assert report.succeeded_count == 2
    assert report.failed_count == 1
    assert len(progress_updates) == 3

    by_name = {o.recipe_name: o for o in report.outcomes}
    assert by_name["Broken_Recipe"].status == "FAILED"
    assert by_name["Broken_Recipe"].error is not None

    for ok_name in ("POR_Ref", "Cand_Fast"):
        out = by_name[ok_name]
        assert out.status == "COMPLETED"
        for key in (
            "film_radial_csv",
            "film_timeseries_csv",
            "film_summary_png",
            "film_mp4",
            "etching_radial_csv",
            "etching_summary_png",
            "moving_pattern_csv",
            "moving_pattern_png",
        ):
            assert key in out.output_files, f"Missing {key} for {ok_name}"
            assert out.output_files[key].exists()
            assert out.output_files[key].stat().st_size > 0

    assert report.por_recipe_name == "POR_Ref"
    assert "film_thickness_um" in report.comparison_reports
    assert "etching_amount" in report.comparison_reports
    assert any(p.exists() for p in report.comparison_files.values())

    # Headless no-GUI check in isolated subprocess
    code = (
        "import sys, eos_sim.reporting; "
        "bad = [m for m in ('tkinter', 'streamlit', 'matplotlib.pyplot') if m in sys.modules]; "
        "assert not bad, f'Unexpected GUI imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_batch_job_manager_cancellation(tmp_path: Path) -> None:
    recipes = [
        _sample_recipe(f"rec_{i}", rpm=400.0 + i * 50.0)
        for i in range(6)
    ]
    cfg = SimConfig(grid_resolution=32, output_fps=5.0, keyframe_fps=5.0)
    opts = BatchExportOptions(
        include_film=True,
        max_workers=1,
        generate_por_comparison=False,
        dt_macro_s=0.1,
    )

    mgr = BatchJobManager()
    jid = mgr.submit_batch(
        recipes,
        tmp_path / "cancel_out",
        machine_config=MachineConfig.eos(),
        sim_config=cfg,
        options=opts,
    )
    assert mgr.cancel(jid) is True

    import time

    deadline = time.monotonic() + 30.0
    snap = mgr.get_snapshot(jid)
    while snap.status in (BatchJobStatus.PENDING, BatchJobStatus.RUNNING) and time.monotonic() < deadline:
        time.sleep(0.05)
        snap = mgr.get_snapshot(jid)

    assert snap.status in (BatchJobStatus.CANCELLED, BatchJobStatus.COMPLETED)
    report = mgr.get_report(jid)
    assert report.cancelled or report.succeeded_count == 6


def test_cli_run_batch_and_calibrate_end_to_end(tmp_path: Path) -> None:
    from eos_sim.cli import main as cli_main
    from eos_sim.physics.etching import EtchingModule
    from eos_sim.physics.runner import run_simulation

    por_path = Path(__file__).resolve().parent.parent / "POR.txt"
    assert por_path.exists()

    # 1. `run` subcommand on POR.txt
    run_out = tmp_path / "cli_run"
    summary_json = tmp_path / "run_summary.json"
    rc_run = cli_main(
        [
            "run",
            str(por_path),
            "--output-dir",
            str(run_out),
            "--grid",
            "32",
            "--etching",
            "--moving-pattern",
            "--json-summary",
            str(summary_json),
        ]
    )
    assert rc_run == 0
    assert (run_out / "film_radial.csv").exists()
    assert (run_out / "etching_radial.csv").exists()
    assert (run_out / "moving_pattern.csv").exists()
    assert summary_json.exists()
    summary_data = json.loads(summary_json.read_text(encoding="utf-8"))
    assert summary_data["recipe_name"] == "POR"

    # 2. `batch` subcommand on temp input directory (including --machine dns override)
    batch_in = tmp_path / "cli_batch_in"
    batch_in.mkdir()
    save_recipe_json(batch_in / "RecA.json", _sample_recipe("RecA", rpm=400.0))
    save_recipe_json(batch_in / "RecB.json", _sample_recipe("RecB", rpm=800.0))
    batch_out = tmp_path / "cli_batch_out"
    rc_batch = cli_main(
        [
            "batch",
            "--input-dir",
            str(batch_in),
            "--output-dir",
            str(batch_out),
            "--machine",
            "dns",
            "--workers",
            "2",
            "--grid",
            "30",
            "--por",
            "RecA",
            "--etching",
        ]
    )
    assert rc_batch == 0
    assert (batch_out / "RecA" / "film_radial.csv").exists()
    assert (batch_out / "RecB" / "etching_radial.csv").exists()
    assert (batch_out / "por_comparison" / "etching_amount_comparison_summary.csv").exists()

    # 3. `calibrate` subcommand on single recipe + synthetic CSV
    cal_rec_path = batch_in / "RecA.json"
    true_cfg = SimConfig(grid_resolution=32, etching_tau_s=0.07, etching_impingement_bonus=4.0)
    sim = run_simulation(
        _sample_recipe("RecA", rpm=400.0),
        MachineConfig.eos(),
        true_cfg,
        modules=[EtchingModule(record_keyframes=False)],
        dt_macro_s=0.1,
        record_keyframes=False,
    )
    prof = sim.module_outputs["etching"].radial_etch_amount
    valid = np.isfinite(prof.mean)
    exp_csv = tmp_path / "exp_etch.csv"
    lines = ["radius_mm,etch_au"] + [
        f"{r:.4f},{v * 15.0:.6g}"
        for r, v in zip(prof.r_centers_mm[valid], prof.mean[valid])
    ]
    exp_csv.write_text("\n".join(lines), encoding="utf-8")

    cal_cfg_out = tmp_path / "calibrated_config.json"
    cal_rep_out = tmp_path / "calibration_report.json"
    rc_cal = cli_main(
        [
            "calibrate",
            "--recipe",
            str(cal_rec_path),
            "--exp-csv",
            str(exp_csv),
            "--target",
            "etching",
            "--normalization",
            "mean",
            "--trials",
            "4",
            "--workers",
            "1",
            "--grid",
            "32",
            "--sensitivity",
            "--output-config",
            str(cal_cfg_out),
            "--output-report",
            str(cal_rep_out),
        ]
    )
    assert rc_cal == 0
    assert cal_cfg_out.exists()
    assert cal_rep_out.exists()
    rep_data = json.loads(cal_rep_out.read_text(encoding="utf-8"))
    assert rep_data["best_train_nrmse"] <= rep_data["baseline_train_nrmse"]
    assert len(rep_data["sensitivity"]) >= 1

    # 3b. Default CLI calibrate uses global_scale and folds global_scale_factor into output config
    cal_cfg_gs = tmp_path / "calibrated_gs_config.json"
    cal_rep_gs = tmp_path / "calibration_gs_report.json"
    rc_gs = cli_main(
        [
            "calibrate",
            "--recipe",
            str(cal_rec_path),
            "--exp-csv",
            str(exp_csv),
            "--target",
            "etching",
            "--trials",
            "3",
            "--workers",
            "1",
            "--grid",
            "32",
            "--output-config",
            str(cal_cfg_gs),
            "--output-report",
            str(cal_rep_gs),
        ]
    )
    assert rc_gs == 0
    rep_gs = json.loads(cal_rep_gs.read_text(encoding="utf-8"))
    cfg_gs = json.loads(cal_cfg_gs.read_text(encoding="utf-8"))
    assert rep_gs["normalization"] == "global_scale"
    assert rep_gs["global_scale_factor"] > 1.0
    assert cfg_gs["etching_global_scale"] == pytest.approx(rep_gs["global_scale_factor"], rel=1e-6)

    # 4. Module entrypoint `--help` check
    proc = subprocess.run(
        [sys.executable, "-m", "eos_sim.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "calibrate" in proc.stdout and "batch" in proc.stdout


def test_batch_export_empty_recipes_returns_empty_report(tmp_path: Path) -> None:
    report = run_batch_export(
        [],
        tmp_path / "empty_out",
        options=BatchExportOptions(max_workers=4),
    )
    assert report.outcomes == ()
    assert report.succeeded_count == 0
    assert report.failed_count == 0
    assert report.cancelled_count == 0
    assert report.cancelled is False
    assert report.por_recipe_name is None


def test_batch_export_fewer_tasks_than_workers_threadpool_serial_and_main_thread_plots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import eos_sim.reporting.batch as batch_mod

    def _forbid_process_pool(*args: object, **kwargs: object) -> object:
        raise AssertionError("ProcessPoolExecutor must not be used in run_batch_export")

    monkeypatch.setattr(batch_mod, "ProcessPoolExecutor", _forbid_process_pool, raising=False)

    plot_threads: list[int] = []
    orig_render = batch_mod.render_film_summary_png

    def _spy_render(*args: object, **kwargs: object) -> Path:
        plot_threads.append(threading.get_ident())
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(batch_mod, "render_film_summary_png", _spy_render)

    cfg = SimConfig(grid_resolution=32, output_fps=5.0, keyframe_fps=5.0)
    opts = BatchExportOptions(
        include_film=True,
        include_etching=False,
        include_video=False,
        generate_por_comparison=True,
        por_recipe_name="Rec_A",
        max_workers=4,
        dt_macro_s=0.2,
    )
    recipes = [_sample_recipe("Rec_A", rpm=400.0), _sample_recipe("Rec_B", rpm=700.0)]
    threads_before = threading.active_count()
    report = run_batch_export(
        recipes,
        tmp_path / "fewer_out",
        machine_config=MachineConfig.eos(),
        sim_config=cfg,
        options=opts,
    )

    assert report.succeeded_count == 2
    assert report.failed_count == 0
    main_tid = threading.main_thread().ident
    assert plot_threads and all(tid == main_tid for tid in plot_threads)
    assert threading.active_count() <= threads_before


def test_batch_export_exception_isolation_no_thread_leak(tmp_path: Path) -> None:
    import threading

    bad_path = tmp_path / "missing_recipe.json"
    recipes = [
        BatchRecipeInput(name="Good_Rec", recipe=_sample_recipe("Good_Rec", rpm=450.0)),
        BatchRecipeInput(name="Missing_Rec", recipe_path=bad_path),
    ]
    cfg = SimConfig(grid_resolution=32, output_fps=5.0, keyframe_fps=5.0)
    opts = BatchExportOptions(
        include_film=True,
        generate_por_comparison=False,
        max_workers=2,
        dt_macro_s=0.2,
    )

    threads_before = threading.active_count()
    report = run_batch_export(
        recipes,
        tmp_path / "err_out",
        machine_config=MachineConfig.eos(),
        sim_config=cfg,
        options=opts,
    )
    assert report.succeeded_count == 1
    assert report.failed_count == 1
    by_name = {o.recipe_name: o for o in report.outcomes}
    assert by_name["Good_Rec"].status == "COMPLETED"
    assert by_name["Missing_Rec"].status == "FAILED"
    assert by_name["Missing_Rec"].error is not None
    assert threading.active_count() <= threads_before


def test_batch_export_uses_eos_sim_threads_when_max_workers_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import eos_sim.reporting.batch as batch_mod

    observed_workers: list[int] = []
    orig_pool = batch_mod.ThreadPoolExecutor

    class _SpyPool(orig_pool):  # type: ignore[misc]
        def __init__(self, max_workers: int | None = None, **kwargs: object) -> None:
            if max_workers is not None:
                observed_workers.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(batch_mod, "ThreadPoolExecutor", _SpyPool)
    monkeypatch.setenv("EOS_SIM_THREADS", "3")

    recipes = [_sample_recipe(f"Rec_{i}", rpm=400.0 + i * 50.0) for i in range(4)]
    cfg = SimConfig(grid_resolution=32, output_fps=5.0, keyframe_fps=5.0)
    opts = BatchExportOptions(
        include_film=True,
        generate_por_comparison=False,
        max_workers=None,
        dt_macro_s=0.2,
    )
    report = run_batch_export(
        recipes,
        tmp_path / "env_threads_out",
        machine_config=MachineConfig.eos(),
        sim_config=cfg,
        options=opts,
    )
    assert report.succeeded_count == 4
    assert observed_workers == [3]


