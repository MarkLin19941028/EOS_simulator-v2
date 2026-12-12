"""Tests for interactive Plotly figure builders and Streamlit app compilation."""

from __future__ import annotations

from pathlib import Path
import py_compile
from typing import Any

import plotly.graph_objects as go
import pytest

from eos_sim.calibration import (
    CalibrationDatasetEntry,
    TuningParameterSpec,
    run_calibration,
    run_sensitivity_analysis,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.charging import ChargingModule, ChargingResult
from eos_sim.physics.etching import EtchingModule, EtchingResult
from eos_sim.physics.pre import PREModule, PREResult
from eos_sim.physics.runner import SimulationResult, run_simulation
from eos_sim.reporting.comparison import compare_simulation_results
from eos_sim.ui.live_preview import (
    build_live_preview_payload,
    render_live_preview_html,
)
from eos_sim.ui.plots import (
    build_calibration_fit_figure,
    build_calibration_history_figure,
    build_calibration_residual_figure,
    build_charging_evolution_figure,
    build_charging_heatmap_figure,
    build_diff_map_2d_figure,
    build_etching_evolution_figure,
    build_etching_heatmap_figure,
    build_film_heatmap_figure,
    build_multi_recipe_radial_figure,
    build_pre_defect_map_figure,
    build_pre_evolution_figure,
    build_radial_profile_figure,
    build_sensitivity_bar_figure,
    build_spin_dry_timeseries_figure,
    build_sweep_steps_figure,
)

UI_APP_PATH = Path(__file__).resolve().parent.parent / "eos_sim" / "ui" / "app.py"


@pytest.fixture(scope="module")
def ui_sample_result() -> SimulationResult:
    recipe = Recipe(
        name="ui_plot_test",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=1,
                flow_rate_ml_min=1000.0,
                total_duration_s=0.3,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                steps=[Step(pos=-40.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                fluid=FluidProperties.diw(),
            ),
            Process(
                arm_id=0,
                flow_rate_ml_min=0.0,
                total_duration_s=0.6,
                spin_params=SpinParams(mode="Simple", rpm=1200.0),
                steps=[],
                fluid=FluidProperties(
                    name="FastDry",
                    viscosity_mpa_s=1.0,
                    surface_tension_mn_m=21.7,
                    evaporation_rate_um_s=10.0,
                ),
            ),
        ],
    )
    cfg = SimConfig(
        grid_resolution=40,
        output_fps=10.0,
        keyframe_fps=10.0,
        critical_dewetting_thickness_um=8.0,
    )
    return run_simulation(recipe, MachineConfig.eos(), cfg, initial_film_thickness_um=15.0)


class TestPlotlyFigures:
    def test_film_heatmap_figure_has_heatmap_wafer_outline_and_front(
        self, ui_sample_result: SimulationResult
    ) -> None:
        kf = ui_sample_result.keyframes[0]
        fig = build_film_heatmap_figure(kf, ui_sample_result.grid)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 2  # heatmap + wafer outline/nozzle
        assert isinstance(fig.data[0], go.Heatmap)
        assert "um" in (fig.data[0].hovertemplate or "")

        # Verify another keyframe with partial wetting includes Dry-out Front trace
        partial = next(
            (k for k in ui_sample_result.keyframes if 0.0 < k.wet_coverage_pct < 100.0),
            None,
        )
        if partial is not None:
            fig_partial = build_film_heatmap_figure(partial, ui_sample_result.grid)
            trace_names = [t.name for t in fig_partial.data]
            assert "Dry-out Front" in trace_names

    def test_radial_and_spin_dry_figures(self, ui_sample_result: SimulationResult) -> None:
        rad_fig = build_radial_profile_figure(ui_sample_result.radial_film_thickness_um)
        assert isinstance(rad_fig, go.Figure)
        assert len(rad_fig.data) >= 2

        ts_fig = build_spin_dry_timeseries_figure(ui_sample_result.time_series)
        assert isinstance(ts_fig, go.Figure)
        trace_names = [t.name for t in ts_fig.data]
        assert "Wet Coverage (%)" in trace_names
        assert "Dry-out Front Radius (mm)" in trace_names

    def test_streamlit_app_compiles_and_renders_both_pages(
        self, ui_sample_result: SimulationResult
    ) -> None:
        from streamlit.testing.v1 import AppTest

        assert UI_APP_PATH.exists()
        py_compile.compile(str(UI_APP_PATH), doraise=True)

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception
        assert len(at.header) >= 1 and "Recipe Editor" in at.header[0].value
        assert "Film & Spin-Dry Explorer" not in list(at.sidebar.radio[0].options)

        # Verify another explorer page still renders cleanly
        at.session_state["latest_result"] = ui_sample_result
        at.sidebar.radio[0].set_value("POR Comparison & 2D Diff（待完成）").run()
        assert not at.exception

    def test_por_comparison_figures_and_streamlit_dashboard(
        self, ui_sample_result: SimulationResult
    ) -> None:
        from streamlit.testing.v1 import AppTest

        cand_recipe = Recipe(
            name="cand_fast_spin",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=900.0),
                    steps=[Step(pos=-40.0, speed=50.0), Step(pos=10.0, speed=50.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        cfg = SimConfig(
            grid_resolution=40,
            output_fps=10.0,
            keyframe_fps=10.0,
            critical_dewetting_thickness_um=8.0,
        )
        cand_result = run_simulation(
            cand_recipe, MachineConfig.eos(), cfg, initial_film_thickness_um=15.0
        )

        report = compare_simulation_results(
            [ui_sample_result, cand_result],
            por_name=ui_sample_result.recipe_name,
            metric_key="film_thickness_um",
            edge_exclusion_mm=3.0,
            interval_mm=5.0,
        )

        for mode in ("absolute", "normalized_to_por", "delta_pct", "diff"):
            fig = build_multi_recipe_radial_figure(report, mode=mode)  # type: ignore[arg-type]
            assert isinstance(fig, go.Figure)
            assert len(fig.data) == 2
            assert fig.data[0].name == f"{ui_sample_result.recipe_name} (POR)"

        diff_fig = build_diff_map_2d_figure(report, cand_result.recipe_name)
        assert isinstance(diff_fig, go.Figure)
        assert isinstance(diff_fig.data[0], go.Heatmap)
        trace_names = [t.name for t in diff_fig.data]
        assert "Wafer Edge" in trace_names
        assert any("Edge Exclusion" in (name or "") for name in trace_names)

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        at.session_state["simulation_library"] = {
            ui_sample_result.recipe_name: ui_sample_result,
            cand_result.recipe_name: cand_result,
        }
        at.session_state["por_recipe_name"] = ui_sample_result.recipe_name
        at.sidebar.radio[0].set_value("POR Comparison & 2D Diff（待完成）").run()
        assert not at.exception
        assert len(at.header) >= 1 and "POR Relative Comparison" in at.header[0].value
        assert len(at.metric) >= 6
        assert len(at.dataframe) >= 1

    def test_etching_figures_and_streamlit_explorer_and_comparison(self) -> None:
        from streamlit.testing.v1 import AppTest

        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=10.0, edge_exclusion_mm=3.0)
        por_recipe = Recipe(
            name="POR_Etch_UI",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=400.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.dhf(),
                )
            ],
        )
        cand_recipe = Recipe(
            name="Cand_Etch_UI",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1800.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=800.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.dhf(),
                )
            ],
        )
        por_res = run_simulation(por_recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()])
        cand_res = run_simulation(cand_recipe, MachineConfig.eos(), cfg, modules=[EtchingModule()])
        etch_res: EtchingResult = por_res.module_outputs["etching"]

        hm_fig = build_etching_heatmap_figure(
            etch_res.final_etch_amount,
            por_res.grid,
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
        assert isinstance(hm_fig, go.Figure)
        assert isinstance(hm_fig.data[0], go.Heatmap)
        assert any("Edge Exclusion" in (t.name or "") for t in hm_fig.data)

        ev_fig = build_etching_evolution_figure(etch_res)
        assert isinstance(ev_fig, go.Figure)
        assert len(ev_fig.data) == 1

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        at.session_state["latest_etching_result"] = por_res
        at.sidebar.radio[0].set_value("Etching Amount Explorer").run()
        assert not at.exception
        assert len(at.header) >= 1 and "Etching Amount Explorer" in at.header[0].value
        assert len(at.metric) >= 4
        assert any(b.label == "Refresh Preview" for b in at.button)

        at.session_state["simulation_library"] = {
            por_res.recipe_name: por_res,
            cand_res.recipe_name: cand_res,
        }
        at.session_state["por_recipe_name"] = por_res.recipe_name
        at.sidebar.radio[0].set_value("POR Comparison & 2D Diff（待完成）").run()
        assert not at.exception
        metric_sb = next(sb for sb in at.selectbox if sb.label == "Comparison Metric")
        assert "Etching Amount (a.u.)" in metric_sb.options
        metric_sb.set_value("Etching Amount (a.u.)").run()
        assert not at.exception

    def test_pre_figures_and_streamlit_explorer_and_comparison(self) -> None:
        from streamlit.testing.v1 import AppTest

        cfg = SimConfig(
            grid_resolution=40,
            output_fps=10.0,
            keyframe_fps=10.0,
            edge_exclusion_mm=3.0,
            pre_alpha=0.05,
            pre_beta=0.8,
            pre_defect_count=300,
            pre_defect_cali=25.0,
            pre_seed=42,
        )
        por_recipe = Recipe(
            name="POR_PRE_UI",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=600.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        cand_recipe = Recipe(
            name="Cand_PRE_UI",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1800.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        por_res = run_simulation(por_recipe, MachineConfig.eos(), cfg, modules=[PREModule()])
        cand_res = run_simulation(cand_recipe, MachineConfig.eos(), cfg, modules=[PREModule()])
        pre_res: PREResult = por_res.module_outputs["pre"]

        hm_fig = build_pre_defect_map_figure(
            pre_res.final_cleaning_dose,
            pre_res.final_defect_x_mm,
            pre_res.final_defect_y_mm,
            pre_res.final_defect_state,
            por_res.grid,
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
        assert isinstance(hm_fig, go.Figure)
        assert isinstance(hm_fig.data[0], go.Heatmap)
        assert any("Edge Exclusion" in (t.name or "") for t in hm_fig.data)

        ev_fig = build_pre_evolution_figure(pre_res)
        assert isinstance(ev_fig, go.Figure)
        assert len(ev_fig.data) == 1

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        at.session_state["latest_pre_result"] = por_res
        at.sidebar.radio[0].set_value("PRE & Defect Map Explorer").run()
        assert not at.exception
        assert len(at.header) >= 1 and "PRE & Reproducible Defect Map" in at.header[0].value
        assert len(at.metric) >= 4
        assert any(b.label == "Refresh Preview" for b in at.button)

        at.session_state["simulation_library"] = {
            por_res.recipe_name: por_res,
            cand_res.recipe_name: cand_res,
        }
        at.session_state["por_recipe_name"] = por_res.recipe_name
        at.sidebar.radio[0].set_value("POR Comparison & 2D Diff（待完成）").run()
        assert not at.exception
        metric_sb = next(sb for sb in at.selectbox if sb.label == "Comparison Metric")
        assert "Cleaning Dose (a.u.)" in metric_sb.options
        metric_sb.set_value("Cleaning Dose (a.u.)").run()
        assert not at.exception

    def test_charging_figures_and_streamlit_explorer_and_comparison(self) -> None:
        from streamlit.testing.v1 import AppTest

        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=10.0, edge_exclusion_mm=3.0)
        por_recipe = Recipe(
            name="POR_Chg_UI",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=600.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        cand_recipe = Recipe(
            name="Cand_Chg_UI",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=1400.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        por_res = run_simulation(por_recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()])
        cand_res = run_simulation(cand_recipe, MachineConfig.eos(), cfg, modules=[ChargingModule()])
        chg_res: ChargingResult = por_res.module_outputs["charging"]

        hm_fig = build_charging_heatmap_figure(
            chg_res.final_surface_potential_v,
            por_res.grid,
            edge_exclusion_mm=cfg.edge_exclusion_mm,
        )
        assert isinstance(hm_fig, go.Figure)
        assert isinstance(hm_fig.data[0], go.Heatmap)
        assert any("Edge Exclusion" in (t.name or "") for t in hm_fig.data)

        ev_fig = build_charging_evolution_figure(chg_res)
        assert isinstance(ev_fig, go.Figure)
        assert len(ev_fig.data) == 2

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        at.session_state["latest_charging_result"] = por_res
        at.sidebar.radio[0].set_value("Charging (KPFM) Explorer").run()
        assert not at.exception
        assert len(at.header) >= 1 and "Charging (KPFM" in at.header[0].value
        assert len(at.metric) >= 4
        assert any(b.label == "Refresh Preview" for b in at.button)

        at.session_state["simulation_library"] = {
            por_res.recipe_name: por_res,
            cand_res.recipe_name: cand_res,
        }
        at.session_state["por_recipe_name"] = por_res.recipe_name
        at.sidebar.radio[0].set_value("POR Comparison & 2D Diff（待完成）").run()
        assert not at.exception
        metric_sb = next(sb for sb in at.selectbox if sb.label == "Comparison Metric")
        assert "Surface Potential (KPFM) (V)" in metric_sb.options
        metric_sb.set_value("Surface Potential (KPFM) (V)").run()
        assert not at.exception

    def test_autotuner_v2_figures_and_streamlit_page_apply_config(self) -> None:
        import numpy as np
        from streamlit.testing.v1 import AppTest

        recipe = Recipe(
            name="AT_UI_Etch",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=500.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        cfg = SimConfig(grid_resolution=30, etching_tau_s=0.5, edge_exclusion_mm=3.0)
        sim_res = run_simulation(
            recipe,
            MachineConfig.eos(),
            cfg,
            modules=[EtchingModule(record_keyframes=False)],
            dt_macro_s=0.1,
            record_keyframes=False,
        )
        prof = sim_res.module_outputs["etching"].radial_etch_amount
        valid = np.isfinite(prof.mean)
        entry = CalibrationDatasetEntry(
            name="AT_UI_Etch",
            recipe=recipe,
            exp_radius_mm=prof.r_centers_mm[valid],
            exp_values=prof.mean[valid] * 2.0,
            split="train",
            machine_config=MachineConfig.eos(),
        )
        params = [TuningParameterSpec("etching_tau_s", low=0.05, high=2.0)]
        oat = run_sensitivity_analysis(
            [entry],
            cfg,
            target="etching",
            parameters=params,
            normalization="mean",
            edge_exclusion_mm=3.0,
            calibration_grid_resolution=30,
            dt_macro_s=0.1,
        )
        cal_res = run_calibration(
            [entry],
            cfg,
            target="etching",
            parameters=params,
            normalization="mean",
            edge_exclusion_mm=3.0,
            n_trials=3,
            n_workers=1,
            calibration_grid_resolution=30,
            dt_macro_s=0.1,
        )

        sens_fig = build_sensitivity_bar_figure(oat)
        fit_fig = build_calibration_fit_figure(cal_res, use_normalized=True)
        res_fig = build_calibration_residual_figure(cal_res)
        hist_fig = build_calibration_history_figure(cal_res)
        for fig in (sens_fig, fit_fig, res_fig, hist_fig):
            assert isinstance(fig, go.Figure)
            assert len(fig.data) >= 1

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        at.session_state["cal_dataset"] = [entry]
        at.session_state["cal_sensitivity_report"] = oat
        at.session_state["cal_result"] = cal_res
        at.sidebar.radio[0].set_value("AutoTuner v2 (DOE Calibration)").run()
        assert not at.exception
        assert len(at.header) >= 1 and "AutoTuner v2" in at.header[0].value
        assert "待完成" not in at.header[0].value
        checkbox_labels = [c.label for c in at.checkbox]
        assert any("Upstream" in lbl for lbl in checkbox_labels)
        assert any("Hierarchical" in lbl for lbl in checkbox_labels)

        apply_btn = next(
            b for b in at.button if b.label == "Apply Best Parameters to Active Config"
        )
        apply_btn.click().run()
        assert not at.exception
        updated_cfg: SimConfig = at.session_state["sim_config"]
        assert updated_cfg.etching_tau_s == pytest.approx(cal_res.best_params["etching_tau_s"])

        # Render with Multi-Fidelity + Hierarchical diagnostics populated
        from dataclasses import replace as dc_replace
        from eos_sim.calibration import MultiFidelityCandidate, MultiFidelityReport

        mf_report = MultiFidelityReport(
            coarse_grid_resolution=30,
            fine_grid_resolution=150,
            top_k_requested=3,
            candidates=(
                MultiFidelityCandidate(
                    rank_coarse=1,
                    trial_number=0,
                    params=dict(cal_res.best_params),
                    coarse_nrmse=0.05,
                    fine_nrmse=0.08,
                    abs_drift=0.03,
                    relative_drift=0.60,
                    global_scale_factor=1.0,
                ),
            ),
            selected_rank_coarse=1,
            selected_trial_number=0,
            coarse_nrmse=0.05,
            fine_nrmse=0.08,
            abs_drift=0.03,
            relative_drift=0.60,
            drift_threshold=0.15,
            drift_warning="Coarse-to-fine mesh drift 60.0% exceeds threshold 15.0%.",
        )
        at.session_state["cal_result"] = dc_replace(
            cal_res,
            used_hierarchical=True,
            stage1_param_names=("nozzle_impact_radius_mm",),
            stage2_param_names=("etching_tau_s",),
            multi_fidelity=mf_report,
        )
        at.run()
        assert not at.exception
        assert any("mesh drift" in w.value.lower() for w in at.warning)


    def test_batch_export_console_streamlit_page(self, tmp_path: Path) -> None:
        from streamlit.testing.v1 import AppTest
        from eos_sim.reporting import BatchExportOptions, BatchRecipeInput, run_batch_export

        r1 = Recipe(
            name="Batch_POR",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=400.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        r2 = Recipe(
            name="Batch_Cand",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1200.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=900.0),
                    steps=[Step(pos=-40.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        cfg = SimConfig(grid_resolution=30, output_fps=10.0, keyframe_fps=10.0)
        report = run_batch_export(
            [r1, r2],
            tmp_path / "ui_batch",
            machine_config=MachineConfig.eos(),
            sim_config=cfg,
            options=BatchExportOptions(
                include_film=True,
                include_moving_pattern=True,
                por_recipe_name="Batch_POR",
                max_workers=1,
            ),
        )

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        at.session_state["batch_queue"] = [
            BatchRecipeInput(name="Batch_POR", recipe=r1),
            BatchRecipeInput(name="Batch_Cand", recipe=r2),
        ]
        at.session_state["batch_report"] = report
        at.sidebar.radio[0].set_value("Batch Export Console（待完成）").run()
        assert not at.exception
        assert len(at.header) >= 1 and "Batch Export Console" in at.header[0].value
        assert len(at.metric) >= 4
        assert len(at.dataframe) >= 2

    def test_sweep_steps_figure_axes_and_traces(self) -> None:
        steps = [Step(pos=-85.0, speed=0.0), Step(pos=0.0, speed=80.0), Step(pos=10.0, speed=20.0)]
        fig = build_sweep_steps_figure(steps, process_index=0)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 1
        assert list(fig.data[0].x) == [-85.0, 0.0, 10.0]
        assert list(fig.data[0].y) == [0.0, 80.0, 20.0]
        assert list(fig.layout.xaxis.range) == [-100.0, 100.0]
        assert list(fig.layout.yaxis.range) == [0.0, 100.0]
        assert fig.layout.yaxis.fixedrange is True

        empty_fig = build_sweep_steps_figure([])
        assert isinstance(empty_fig, go.Figure)
        assert len(empty_fig.data) == 0
        assert list(empty_fig.layout.xaxis.range) == [-100.0, 100.0]
        assert list(empty_fig.layout.yaxis.range) == [0.0, 100.0]

    def test_live_preview_payload_and_html(self) -> None:
        recipe = Recipe(
            name="Live</script>Test",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-80.0, speed=20.0), Step(pos=10.0, speed=20.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        machine = MachineConfig.eos()
        cfg = SimConfig()
        payload = build_live_preview_payload(recipe, machine, cfg)
        assert len(payload["arms"]) == 3
        assert [a["arm_id"] for a in payload["arms"]] == [1, 2, 3]
        assert payload["wafer"]["radius_mm"] == pytest.approx(machine.wafer.radius_mm)
        assert payload["wafer"]["notch_depth_mm"] == pytest.approx(machine.wafer.notch_depth_mm)
        assert payload["wafer"]["notch_half_width_mm"] == pytest.approx(
            machine.wafer.notch_half_width_mm
        )
        frames = payload["frames"]
        assert len(frames["t"]) > 2
        for key in (
            "t", "proc", "state", "step", "pt", "pd", "rpm", "ang",
            "arm", "spray", "flow", "evap", "visc", "dens", "cx", "cy", "wx", "wy", "cov",
        ):
            assert key in frames
            assert len(frames[key]) == len(frames["t"])

        assert payload["wafer"]["nozzle_impact_radius_mm"] == pytest.approx(
            cfg.nozzle_impact_radius_mm
        )
        cov = frames["cov"]
        assert all(0.0 <= c <= 100.0 for c in cov)
        assert all(cov[i] >= cov[i - 1] for i in range(1, len(cov)))

        assert "film" in payload
        film = payload["film"]
        assert isinstance(film, dict)
        for fkey in ("gn", "times", "angs", "vmax_um", "h_crit_um", "frames_b64", "compute_ms"):
            assert fkey in film
        assert len(film["times"]) >= 2
        assert len(film["angs"]) == len(film["times"])
        assert len(film["frames_b64"]) > 0

        html = render_live_preview_html(payload)
        assert "<canvas" in html
        assert 'id="chamberCanvas"' in html
        assert 'id="patternCanvas"' in html
        assert 'id="btnToggleFilm"' in html
        assert ">Hide Film</button>" in html
        assert "#btnPlay {" in html
        assert "width: 66px;" in html
        assert "#btnToggleFilm {" in html
        assert "width: 92px;" in html
        assert ".section-card" in html
        assert "Nozzle Coverage:" in html
        assert "Generate Process Video (.mp4)" in html
        assert "Generate Liquid Video (.mp4)" in html
        assert "Generate moving pattern (.png)" in html
        assert "Critical Dewetting" in html
        draw_pattern_section = html.split("function drawPatternFrame", 1)[1].split("function drawFilm2D", 1)[0]
        assert "Moving Pattern (Wafer Frame)" not in draw_pattern_section
        assert "Process Time:" in draw_pattern_section
        assert "finalCov" in draw_pattern_section
        assert ">Recipe Simulation</div>" in html
        assert ">Moving Pattern</div>" in html
        assert ">Liquid Film</div>" in html
        assert ">Radial Liquid Distribution</div>" in html
        assert "videoMeta" not in html
        assert "patternMeta" not in html
        assert "filmAnalysisMeta" not in html
        assert "Lab Frame" not in html
        assert ".seg-group" not in html
        assert "spinSign" not in html
        assert "pushSlider" not in html
        assert "renderFilmAtTime" in html
        assert "filmTimeIndex" in html
        assert "filmAng" in html
        assert "advanceFixedStep" not in html
        assert "syncFilmToTime" not in html
        assert "FIXED_DT" not in html
        assert "Math.abs(ux) + Math.abs(uy)" not in html
        assert "btnModeSpray" not in html
        assert "stepParticles" not in html
        assert "requestAnimationFrame" in html
        assert "framePatEnd" in html
        assert "rgba(76, 232, 255, 0.18)" not in html
        # Embedded JSON must escape </script> so script tag isn't broken prematurely
        assert "</script>Test" not in html
        assert "<\\/script>Test" in html

        stale_payload = build_live_preview_payload(recipe, machine, cfg, include_film=False)
        assert stale_payload["film"] is None
        stale_html = render_live_preview_html(stale_payload)
        assert "<canvas" in stale_html
        assert "Film: Computing / Click Refresh" in stale_html

    def test_live_preview_film_manager_async_and_cancellation(self) -> None:
        import time
        from eos_sim.physics.preview import (
            LivePreviewFilmManager,
            PreviewFilmData,
            PreviewJobState,
            PreviewJobStatus,
        )

        mgr = LivePreviewFilmManager(max_cache_entries=4)
        machine = MachineConfig.eos()
        cfg = SimConfig()

        slow_recipe = Recipe(
            name="slow_sweep",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=8.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-80.0, speed=20.0), Step(pos=10.0, speed=20.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        fast_recipe = Recipe(
            name="fast_center",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )

        mgr.submit("k_slow", slow_recipe, machine, cfg, session_id="sess_a")
        time.sleep(0.05)
        mgr.submit("k_fast", fast_recipe, machine, cfg, session_id="sess_a")

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            st_fast = mgr.status("k_fast", session_id="sess_a")
            assert isinstance(st_fast, PreviewJobStatus)
            assert st_fast.error is None
            if st_fast.state == PreviewJobState.READY and st_fast.data is not None:
                assert isinstance(st_fast.data, PreviewFilmData)
                break
            time.sleep(0.05)
        else:
            raise AssertionError("LivePreviewFilmManager did not finish k_fast within timeout")

        assert mgr.get_cached("k_fast") is not None
        assert mgr.get_cached("k_slow") is None

        # Multi-session isolation: sess_b must NOT cancel sess_a's running job
        mgr.submit("k_a2", fast_recipe, machine, cfg, session_id="sess_a")
        mgr.submit("k_b1", fast_recipe, machine, cfg, session_id="sess_b")
        deadline2 = time.monotonic() + 20.0
        while time.monotonic() < deadline2:
            sa = mgr.status("k_a2", session_id="sess_a")
            sb = mgr.status("k_b1", session_id="sess_b")
            if sa.state == PreviewJobState.READY and sb.state == PreviewJobState.READY:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Multi-session preview jobs did not both finish within timeout")

        assert mgr.get_cached("k_a2") is not None
        assert mgr.get_cached("k_b1") is not None

    def test_offcenter_sweep_live_preview_ring_is_continuous(self) -> None:
        import base64
        import math
        import numpy as np
        from eos_sim.core.kinematics import ArmState, build_kinematics_timeline
        from eos_sim.physics.radial import build_wafer_grid
        from eos_sim.ui.live_preview import compute_live_preview_film

        recipe = Recipe(
            name="offcenter_ring",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-80.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        machine = MachineConfig.eos()
        cfg = SimConfig()
        film = compute_live_preview_film(recipe, machine, cfg, preview_grid_resolution=56)
        assert film is not None

        tl = build_kinematics_timeline(recipe, machine, cfg)
        run_iv = next(iv for iv in tl.intervals if iv.state == ArmState.RUNNING_PROCESS)
        t_check = run_iv.t_start_s + 0.5
        st = tl.sample(t_check)
        assert st.nozzle_pos_wafer_mm is not None
        r_noz_mm = math.hypot(float(st.nozzle_pos_wafer_mm[0]), float(st.nozzle_pos_wafer_mm[1]))

        gn = int(film["gn"])
        raw = np.frombuffer(base64.b64decode(film["frames_b64"]), dtype=np.uint8).reshape(
            len(film["times"]), gn, gn
        )
        k_idx = min(
            range(len(film["times"])), key=lambda k: abs(float(film["times"][k]) - t_check)
        )
        frame = raw[k_idx][::-1, :]

        grid = build_wafer_grid(gn, machine.wafer.radius_m)
        r_mm = grid.r_m * 1000.0
        ring = grid.wafer_mask & (np.abs(r_mm - r_noz_mm) <= 8.0)
        wet_frac = float(np.mean(frame[ring] > 0))
        assert wet_frac > 0.90

    def test_recipe_editor_renders_live_preview_order_and_moving_pattern_export(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(UI_APP_PATH), default_timeout=30.0)
        at.run()
        assert not at.exception

        expander_map = {e.label: e for e in at.expander}
        for label in (
            "Import / Export Recipe",
            "Render Settings",
        ):
            assert label in expander_map
            assert expander_map[label].proto.expanded is False
        assert "Tool Settings" not in expander_map
        assert "Recipe Settings" not in expander_map

        # Active Setup bar (Tool, Wafer, Environment, Spin Direction)
        sb_map = {sb.label: sb for sb in at.selectbox}
        for label in ("Tool", "Wafer", "Environment", "Spin Direction", "Fluid"):
            assert label in sb_map
        assert sb_map["Spin Direction"].value == "ccw"

        # 6 Fluid numeric inputs removed; Render Settings exposes Grid Resolution, Output FPS, Keyframe FPS
        num_labels = {ni.label for ni in at.number_input}
        for removed_label in (
            "Viscosity (mPa*s)",
            "Surface Tension (mN/m)",
            "Evaporation Rate (um/s)",
            "Density (kg/m3)",
            "Conductivity (S/m)",
            "Relative Permittivity",
        ):
            assert removed_label not in num_labels
        for render_label in ("Grid Resolution (N x N)", "Output FPS", "Keyframe FPS"):
            assert render_label in num_labels

        # Changing Fluid, Environment, Wafer, and Spin Direction updates session_state immediately
        sb_map["Fluid"].select("SC1").run()
        assert not at.exception
        assert at.session_state["recipe"].processes[0].fluid.name == "SC1"
        assert at.session_state["recipe"].processes[0].fluid.temperature_c == pytest.approx(60.0)
        assert at.session_state["recipe"].processes[0].fluid.etch_activity == pytest.approx(0.4)

        sb_map = {sb.label: sb for sb in at.selectbox}
        sb_map["Environment"].select("Dry N2 Purge").run()
        assert not at.exception
        assert at.session_state["active_environment"].name == "Dry N2 Purge"

        sb_map = {sb.label: sb for sb in at.selectbox}
        sb_map["Spin Direction"].select("cw").run()
        assert not at.exception
        assert at.session_state["recipe"].spin_dir == "cw"

        subheaders = [sh.value for sh in at.subheader]
        idx_live = subheaders.index("Simulator")
        idx_proc = next(i for i, s in enumerate(subheaders) if s.startswith("Process Flow ("))
        assert idx_proc < idx_live

        button_labels = [b.label for b in at.button]
        assert "+ Add Process" not in button_labels
        assert "- Remove Last Process" not in button_labels
        assert "Generate Moving Pattern PNG & CSV" not in button_labels
        assert "Reset to POR.txt" not in button_labels

        download_labels = [getattr(d, "label", "") for d in at.get("download_button")]
        assert "Download Recipe (v2 JSON)" not in download_labels
        assert "Download Video (.mp4)" not in download_labels
        assert "Download Moving Pattern (.png)" not in download_labels
        assert "Export" in download_labels
        assert "Export Legacy Recipe (.txt)" not in download_labels

        ref_btn = next(b for b in at.button if b.label == "Refresh Preview")
        assert ref_btn.key == "btn_refresh_live_preview"
        assert ref_btn.proto.type == "primary"

        run_btn = next(b for b in at.button if b.label == "Run Liquid Simulation")
        assert run_btn.key == "btn_run_film_simulation"

    def test_prompt_save_file_path_dialog_outcomes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import subprocess
        from eos_sim.ui import app as ui_app

        monkeypatch.setattr(ui_app.sys, "platform", "darwin")

        # Selected path already containing extension
        def _run_selected_ext(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, stdout="/tmp/my_video.mp4\n", stderr="")

        monkeypatch.setattr(ui_app.subprocess, "run", _run_selected_ext)
        status, chosen = ui_app._prompt_save_file_path(
            "out.mp4", prompt="Save Video", default_ext=".mp4"
        )
        assert status == "selected"
        assert chosen == Path("/tmp/my_video.mp4")

        # Selected path missing extension -> auto-appends .png
        def _run_selected_noext(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 0, stdout="/tmp/my_pattern\n", stderr="")

        monkeypatch.setattr(ui_app.subprocess, "run", _run_selected_noext)
        status, chosen = ui_app._prompt_save_file_path(
            "pat.png", prompt="Save Pattern", default_ext=".png"
        )
        assert status == "selected"
        assert chosen == Path("/tmp/my_pattern.png")

        # User canceled dialog (-128)
        def _run_canceled(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="execution error: User canceled. (-128)\n"
            )

        monkeypatch.setattr(ui_app.subprocess, "run", _run_canceled)
        status, chosen = ui_app._prompt_save_file_path(
            "out.mp4", prompt="Save Video", default_ext=".mp4"
        )
        assert status == "canceled"
        assert chosen is None

        # osascript unavailable / failed unexpectedly
        def _run_failed(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="osascript failed")

        monkeypatch.setattr(ui_app.subprocess, "run", _run_failed)
        status, chosen = ui_app._prompt_save_file_path(
            "out.mp4", prompt="Save Video", default_ext=".mp4"
        )
        assert status == "unavailable"
        assert chosen is None

    def test_nozzle_coverage_non_overlapping_and_dry_spin(self) -> None:
        machine = MachineConfig.eos()
        cfg = SimConfig(nozzle_impact_radius_mm=5.0)

        dry_recipe = Recipe(
            name="dry_only",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=500.0),
                    fluid=FluidProperties.ipa(),
                )
            ],
        )
        dry_payload = build_live_preview_payload(dry_recipe, machine, cfg, include_film=False)
        assert max(dry_payload["frames"]["cov"]) == 0.0

        center_recipe = Recipe(
            name="center_stationary",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=2.0,
                    spin_params=SpinParams(mode="Simple", rpm=600.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        center_payload = build_live_preview_payload(center_recipe, machine, cfg, include_film=False)
        center_cov = center_payload["frames"]["cov"]
        assert 0.0 < center_cov[-1] < 2.0

        sweep_recipe = Recipe(
            name="full_sweep",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=2.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-90.0, speed=80.0), Step(pos=90.0, speed=80.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        sweep_payload = build_live_preview_payload(sweep_recipe, machine, cfg, include_film=False)
        sweep_cov = sweep_payload["frames"]["cov"]
        assert sweep_cov[0] == 0.0
        assert sweep_cov[-1] > center_cov[-1] * 3.0
        assert all(sweep_cov[i] >= sweep_cov[i - 1] for i in range(1, len(sweep_cov)))

    def test_live_preview_component_remount_cleans_up_event_listeners(self) -> None:
        import json
        import shutil
        import subprocess
        from eos_sim.ui.live_preview import _COMPONENT_JS

        node_bin = shutil.which("node")
        assert node_bin is not None, "node is required to run JS component lifecycle tests"

        component_js_commonjs = _COMPONENT_JS.replace(
            "export default function(component)",
            "function mountComponent(component)",
            1,
        )

        harness_js = r"""
const assert = require("node:assert/strict");

function makeEventTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = listeners.get(type);
      if (set) set.delete(fn);
    },
    dispatchEvent(type, ev = {}) {
      const set = listeners.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) {
        fn(ev);
      }
    },
  };
}

function makeFakeCtx() {
  return {
    clearRect() {},
    fillRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    stroke() {},
    fill() {},
    arc() {},
    clip() {},
    save() {},
    restore() {},
    translate() {},
    rotate() {},
    drawImage() {},
    setLineDash() {},
    fillText() {},
    strokeRect() {},
    rect() {},
    measureText(txt) { return { width: String(txt || "").length * 6 }; },
    createImageData(w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
    putImageData() {},
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "round",
    lineCap: "round",
    font: "",
    textAlign: "left",
    imageSmoothingEnabled: true,
  };
}

function makeElement(id) {
  const et = makeEventTarget();
  const classSet = new Set();
  const ctx = makeFakeCtx();
  return Object.assign(et, {
    id,
    value: "0",
    max: "0",
    disabled: false,
    textContent: "",
    width: 500,
    height: 410,
    style: { setProperty() {} },
    classList: {
      toggle(name, force) {
        if (force === undefined) {
          if (classSet.has(name)) classSet.delete(name);
          else classSet.add(name);
        } else if (force) {
          classSet.add(name);
        } else {
          classSet.delete(name);
        }
      },
      contains(name) { return classSet.has(name); },
    },
    getContext() { return ctx; },
    getBoundingClientRect() { return { width: 500, height: 410 }; },
    click() { this.dispatchEvent("click", {}); },
  });
}

function createDOM() {
  const bySelector = {
    "#btnPlay": makeElement("btnPlay"),
    "#btnReset": makeElement("btnReset"),
    "#btnToggleFilm": makeElement("btnToggleFilm"),
    "#btnSlower": makeElement("btnSlower"),
    "#btnFaster": makeElement("btnFaster"),
    "#btnGenVideo": makeElement("btnGenVideo"),
    "#btnGenLiquidVideo": makeElement("btnGenLiquidVideo"),
    "#btnGenPatternPng": makeElement("btnGenPatternPng"),
    "#btnExportRadialCsv": makeElement("btnExportRadialCsv"),
    "#chkRadialCurrentTime": Object.assign(makeElement("chkRadialCurrentTime"), { checked: false }),
    "#lblRadialCurrentTime": makeElement("lblRadialCurrentTime"),
    "#speedLbl": makeElement("speedLbl"),
    "#scrubber": makeElement("scrubber"),
    "#timeReadout": makeElement("timeReadout"),
    "#chamberCanvas": makeElement("chamberCanvas"),
    "#patternCanvas": makeElement("patternCanvas"),
    "#film2dCanvas": makeElement("film2dCanvas"),
    "#radial1dCanvas": makeElement("radial1dCanvas"),
    ".canvases": makeElement("canvases"),
  };
  const root = {
    style: { setProperty() {} },
    querySelector(sel) { return bySelector[sel] || null; },
  };
  const parentElement = {
    querySelector(sel) { return sel === "#live-preview-root" ? root : null; },
    appendChild() {},
  };
  return { parentElement, els: bySelector };
}

function makePayload(totalDur, nFrames) {
  const t = [];
  const proc = [];
  const state = [];
  const step = [];
  const pt = [];
  const pd = [];
  const rpm = [];
  const ang = [];
  const arm = [];
  const spray = [];
  const flow = [];
  const evap = [];
  const visc = [];
  const dens = [];
  const cx = [];
  const cy = [];
  const wx = [];
  const wy = [];
  const cov = [];
  for (let i = 0; i < nFrames; i++) {
    const ti = nFrames > 1 ? (totalDur * i) / (nFrames - 1) : 0;
    t.push(Number(ti.toFixed(4)));
    proc.push(1);
    state.push("RUNNING_PROCESS");
    step.push("Dry Spin");
    pt.push(Number(ti.toFixed(4)));
    pd.push(totalDur);
    rpm.push(1000);
    ang.push(ti * 10);
    arm.push(0);
    spray.push(0);
    flow.push(0);
    evap.push(0);
    visc.push(1);
    dens.push(998);
    cx.push(null);
    cy.push(null);
    wx.push(null);
    wy.push(null);
    cov.push(0);
  }
  return {
    recipe_name: `recipe_${totalDur}`,
    spin_dir: "ccw",
    total_duration_s: totalDur,
    wafer: { radius_mm: 150, notch_depth_mm: 15, notch_half_width_mm: 7.5, nozzle_impact_radius_mm: 5 },
    arms: [],
    frames: { t, proc, state, step, pt, pd, rpm, ang, arm, spray, flow, evap, visc, dens, cx, cy, wx, wy, cov },
    film: null,
  };
}

const windowTarget = makeEventTarget();
global.window = Object.assign(windowTarget, { devicePixelRatio: 1 });
global.document = { createElement() { return makeElement("offscreen"); } };
global.atob = (b64) => Buffer.from(b64, "base64").toString("binary");
global.ResizeObserver = class { observe() {} disconnect() {} };

let nextRafId = 1;
const rafQueue = new Map();
global.requestAnimationFrame = (cb) => {
  const id = nextRafId++;
  rafQueue.set(id, cb);
  return id;
};
global.cancelAnimationFrame = (id) => {
  rafQueue.delete(id);
};
function stepRaf(ts) {
  const entries = Array.from(rafQueue.entries());
  rafQueue.clear();
  for (const [, cb] of entries) {
    cb(ts);
  }
}

""" + component_js_commonjs + r"""

// Scenario 1: Runaway playback past new 5.0s duration up to old 29.7s duration
{
  const { parentElement, els } = createDOM();
  let triggerCalls = 0;
  const setTriggerValue = () => { triggerCalls += 1; };

  const cleanup1 = mountComponent({
    data: { payload: makePayload(29.7, 892), initial_show_film: true, initial_speed: 1.0, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });
  if (typeof cleanup1 === "function") cleanup1();

  const cleanup2 = mountComponent({
    data: { payload: makePayload(5.0, 151), initial_show_film: true, initial_speed: 1.0, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });

  els["#btnPlay"].click();
  let ts = 1000;
  stepRaf(ts);
  for (let i = 0; i < 150; i++) {
    ts += 100;
    stepRaf(ts);
  }
  assert.equal(els["#timeReadout"].textContent, "5.00s / 5.00s");
  assert.equal(rafQueue.size, 0);
  if (typeof cleanup2 === "function") cleanup2();
}

// Scenario 2: Stuck scrubber clamped to old shorter N (151 -> max index 150) after remounting to 29.7s (892 frames)
{
  const { parentElement, els } = createDOM();
  const setTriggerValue = () => {};

  const cleanup1 = mountComponent({
    data: { payload: makePayload(5.0, 151), initial_show_film: true, initial_speed: 1.0, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });
  if (typeof cleanup1 === "function") cleanup1();

  const cleanup2 = mountComponent({
    data: { payload: makePayload(29.7, 892), initial_show_film: true, initial_speed: 1.0, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });

  els["#scrubber"].value = "600";
  els["#scrubber"].dispatchEvent("input", {});
  assert.equal(els["#scrubber"].value, "600");
  const curSecs = Number(els["#timeReadout"].textContent.split("s")[0]);
  assert.ok(curSecs > 15.0, `Expected scrubber time > 15s, got ${els["#timeReadout"].textContent}`);
  assert.ok(els["#timeReadout"].textContent.endsWith("/ 29.70s"), `Unexpected readout: ${els["#timeReadout"].textContent}`);
  if (typeof cleanup2 === "function") cleanup2();
}

// Scenario 3: Duplicate click handlers & btnPlay label reset when remounted while playing
{
  const { parentElement, els } = createDOM();
  let triggerCalls = 0;
  const setTriggerValue = () => { triggerCalls += 1; };

  const cleanup1 = mountComponent({
    data: { payload: makePayload(5.0, 151), initial_show_film: true, initial_speed: 1.0, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });
  els["#btnPlay"].click();
  assert.equal(els["#btnPlay"].textContent, "Pause");
  if (typeof cleanup1 === "function") cleanup1();

  const cleanup2 = mountComponent({
    data: { payload: makePayload(5.0, 151), initial_show_film: true, initial_speed: 1.0, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });
  assert.equal(els["#btnPlay"].textContent, "Play");

  els["#btnFaster"].click();
  assert.equal(els["#speedLbl"].textContent, "2x");

  els["#btnToggleFilm"].click();
  assert.equal(els["#btnToggleFilm"].textContent, "Show Film");

  els["#btnGenVideo"].click();
  assert.equal(triggerCalls, 1);

  els["#btnGenLiquidVideo"].click();
  assert.equal(triggerCalls, 2);
  if (typeof cleanup2 === "function") cleanup2();
}

// Scenario 4: Export Radial CSV defaults to process_avg and honors chkRadialCurrentTime + dynamic t label
{
  const { parentElement, els } = createDOM();
  const actions = [];
  const setTriggerValue = (_k, v) => { actions.push(v); };
  const payload = makePayload(1.0, 11);
  payload.film = {
    gn: 2,
    times: [0.0, 1.0],
    angs: [0.0, 1.0],
    h_crit_um: 3.0,
    vmax_um: 10.0,
    frames_b64: Buffer.from([10, 10, 10, 10, 20, 20, 20, 20]).toString("base64"),
    compute_ms: 1.0,
    substeps: 2,
    radial_r_mm: [10.0, 20.0],
    radial_counts: [4, 4],
    radial_mean_b64: Buffer.from(new Float32Array([5.0, 6.0, 8.0, 9.0]).buffer).toString("base64"),
    radial_std_b64: Buffer.from(new Float32Array([0.1, 0.2, 0.3, 0.4]).buffer).toString("base64"),
    radial_y_max_um: 10.0,
    wet_coverage_pct: [100.0, 100.0],
    min_thickness_um: [5.0, 8.0],
    max_thickness_um: [6.0, 9.0],
    mean_thickness_um: [5.5, 8.5],
  };
  const cleanup = mountComponent({
    data: { payload, initial_show_film: true, initial_speed: 1.0, initial_radial_current_time: false, canvas_height_px: 410 },
    setTriggerValue,
    parentElement,
  });
  assert.equal(els["#chkRadialCurrentTime"].checked, false);
  assert.equal(els["#lblRadialCurrentTime"].textContent, "t = 0.00s");
  els["#btnExportRadialCsv"].click();

  els["#scrubber"].value = "10";
  els["#scrubber"].dispatchEvent("input", {});
  assert.equal(els["#lblRadialCurrentTime"].textContent, "t = 1.00s");

  els["#chkRadialCurrentTime"].checked = true;
  els["#btnGenLiquidVideo"].click();
  els["#btnGenVideo"].click();
  els["#btnExportRadialCsv"].click();
  assert.equal(actions.length, 4);
  assert.equal(actions[0].type, "export_radial_csv");
  assert.equal(actions[0].radial_mode, "process_avg");
  assert.equal(actions[0].radial_current_time, false);
  assert.equal(actions[1].type, "generate_liquid_video");
  assert.equal(actions[1].radial_current_time, true);
  assert.equal(actions[2].type, "generate_video");
  assert.equal(actions[2].radial_current_time, true);
  assert.equal(actions[3].type, "export_radial_csv");
  assert.equal(actions[3].radial_mode, "current");
  assert.equal(actions[3].radial_current_time, true);
  if (typeof cleanup === "function") cleanup();
}
"""
        proc = subprocess.run(
            [node_bin, "-"],
            input=harness_js,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    def test_preview_film_radial_stats_match_compute_radial_profile(self) -> None:
        import base64
        import numpy as np
        from eos_sim.ui.live_preview import compute_live_preview_film

        recipe = Recipe(
            name="rad_preview_check",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=0.4,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-60.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        machine = MachineConfig.eos()
        cfg = SimConfig(report_interval_mm=2.0, edge_exclusion_mm=3.0)
        film = compute_live_preview_film(recipe, machine, cfg, preview_grid_resolution=48)
        assert film is not None
        n_frames = len(film["times"])
        n_bins = len(film["radial_r_mm"])
        assert n_frames >= 2
        assert n_bins > 10
        assert len(film["wet_coverage_pct"]) == n_frames
        assert len(film["min_thickness_um"]) == n_frames
        assert len(film["max_thickness_um"]) == n_frames
        assert len(film["mean_thickness_um"]) == n_frames

        mean_arr = np.frombuffer(base64.b64decode(film["radial_mean_b64"]), dtype="<f4").reshape(
            n_frames, n_bins
        )
        std_arr = np.frombuffer(base64.b64decode(film["radial_std_b64"]), dtype="<f4").reshape(
            n_frames, n_bins
        )
        assert np.nanmax(mean_arr[-1]) > 0.0
        assert np.all(np.nan_to_num(std_arr, nan=0.0) >= 0.0)
        assert 147.0 < max(film["radial_r_mm"]) <= 150.0
        assert film["edge_exclusion_mm"] == 3.0

    def test_live_preview_html_includes_water_film_analysis_card(self) -> None:
        recipe = Recipe(
            name="html_card_check",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1000.0,
                    total_duration_s=0.3,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-40.0, speed=50.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        payload = build_live_preview_payload(
            recipe, MachineConfig.eos(), SimConfig(grid_resolution=40), include_film=False
        )
        html = render_live_preview_html(payload)
        assert "film-analysis-card" in html
        assert 'id="film2dCanvas"' in html
        assert 'id="radial1dCanvas"' in html
        assert 'id="btnGenLiquidVideo"' in html
        assert 'id="btnExportRadialCsv"' in html
        assert 'id="chkRadialCurrentTime"' in html
        assert 'id="lblRadialCurrentTime"' in html
        assert "Wet Coverage:" in html
        assert "Min Thickness:" in html
        assert "Max Thickness:" in html
        assert "Mean Thickness:" in html
        # drawFilm2D must not draw nozzle trajectory
        draw_film_section = html.split("function drawFilm2D", 1)[1].split("function drawRadial1D", 1)[0]
        assert "drawTrajectory" not in draw_film_section

    def test_export_preview_radial_csv(self, tmp_path: Path) -> None:
        import csv
        from eos_sim.reporting.export import export_preview_radial_csv

        out = export_preview_radial_csv(
            tmp_path / "preview_rad.csv",
            r_centers_mm=[1.0, 3.0, 5.0],
            mean_um=[12.5, 13.0, 14.25],
            std_um=[0.2, 0.4, 0.6],
            time_s=1.25,
        )
        assert out.exists()
        with out.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        assert rows[0] == [
            "time_s",
            "radius_mm",
            "film_thickness_mean_um",
            "film_thickness_std_um",
        ]
        assert len(rows) == 4
        assert rows[1][0] == "1.2500"
        assert rows[1][1] == "1.0000"
        assert rows[2][2] == "13"

        out_avg = export_preview_radial_csv(
            tmp_path / "preview_rad_avg.csv",
            r_centers_mm=[1.0, 3.0],
            mean_um=[10.5, 11.0],
            std_um=[0.1, 0.2],
            time_label="avg(0.00-12.23s)",
        )
        with out_avg.open("r", encoding="utf-8-sig") as f:
            avg_rows = list(csv.reader(f))
        assert avg_rows[0] == [
            "time_s",
            "radius_mm",
            "film_thickness_mean_um",
            "film_thickness_std_um",
        ]
        assert avg_rows[1][0] == "avg(0.00-12.23s)"
        assert avg_rows[2][0] == "avg(0.00-12.23s)"


