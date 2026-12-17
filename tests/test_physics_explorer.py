"""Tests for spec-driven physics explorer UI and PARAMETER_REGISTRY input binding."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import pytest

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.physics.runner import build_coupled_module, run_simulation
from eos_sim.ui.physics_explorer import EXPLORER_SPECS, resolve_param_input_kwargs


def _fast_recipe() -> Recipe:
    return Recipe(
        name="explorer_smoke",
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


class TestPhysicsExplorerConfigBinding:
    def test_all_explorer_fields_bind_to_parameter_registry_bounds(self) -> None:
        cfg = SimConfig()
        seen_names: list[str] = []
        for mod_name, spec in EXPLORER_SPECS.items():
            assert spec.module_name == mod_name
            for field_spec in spec.param_fields:
                assert field_spec.param_name in PARAMETER_REGISTRY
                meta = PARAMETER_REGISTRY[field_spec.param_name]
                kwargs = resolve_param_input_kwargs(cfg, field_spec)
                seen_names.append(field_spec.param_name)

                assert kwargs["label"] == field_spec.label
                assert kwargs["key"] == field_spec.widget_key
                assert kwargs["help"] == meta.description
                if meta.bounds is not None:
                    caster = int if meta.param_type == "int" else float
                    assert kwargs["min_value"] == caster(meta.bounds[0])
                    assert kwargs["max_value"] == caster(meta.bounds[1])

        assert len(seen_names) == len(set(seen_names)) == 15

        # Explicitly verify previously drifted bounds now match PARAMETER_REGISTRY
        shear_spec = next(
            f for f in EXPLORER_SPECS["etching"].param_fields if f.param_name == "etching_shear_coeff"
        )
        assert shear_spec.label == "Shear Coeff (Pa^-1/3)"
        assert PARAMETER_REGISTRY["etching_shear_coeff"].unit == "Pa^-1/3"
        assert PARAMETER_REGISTRY["etching_shear_coeff"].bounds == (0.0, 1.0)
        shear_kwargs = resolve_param_input_kwargs(SimConfig(etching_shear_coeff=1.5), shear_spec)
        assert shear_kwargs["max_value"] == pytest.approx(1.0)
        assert shear_kwargs["value"] == pytest.approx(1.0)

        alpha_spec = next(
            f for f in EXPLORER_SPECS["pre"].param_fields if f.param_name == "pre_alpha"
        )
        alpha_kwargs = resolve_param_input_kwargs(SimConfig(pre_alpha=0.0), alpha_spec)
        assert alpha_kwargs["min_value"] == pytest.approx(1.0e-6)
        assert alpha_kwargs["value"] == pytest.approx(1.0e-6)

        pre_param_names = [f.param_name for f in EXPLORER_SPECS["pre"].param_fields]
        assert pre_param_names == [
            "pre_alpha",
            "pre_beta",
            "pre_redep_coeff",
            "pre_undercut_coeff",
            "pre_defect_size_nm",
            "pre_defect_count",
            "pre_seed",
        ]

    def test_spec_kpi_and_figure_builders_across_all_three_modules(self) -> None:
        from dataclasses import replace
        from eos_sim.core.models import WaferGeometry

        cfg = SimConfig(grid_resolution=40, pre_defect_count=200, keyframe_fps=10.0)
        custom_wafer = replace(WaferGeometry(), edge_exclusion_mm=6.0)
        modules = [
            build_coupled_module("etching", record_keyframes=True),
            build_coupled_module("pre", record_keyframes=True),
            build_coupled_module("charging", record_keyframes=True),
        ]
        res = run_simulation(
            _fast_recipe(),
            MachineConfig.eos(),
            cfg,
            wafer=custom_wafer,
            modules=modules,
            dt_macro_s=0.05,
        )
        assert res.edge_exclusion_mm == pytest.approx(6.0)

        for mod_name, spec in EXPLORER_SPECS.items():
            mod_res = res.module_outputs[mod_name]
            assert isinstance(mod_res, spec.result_type)

            kpis = spec.kpi_builder(mod_res, res)
            assert len(kpis) == 4
            assert all(label and val for label, val in kpis)

            if spec.kpi_help_builder is not None:
                helps = spec.kpi_help_builder(res.edge_exclusion_mm)
                assert any("6.0 mm" in (h or "") for h in helps)

            fig_kf = spec.figure_2d_builder(mod_res, res, 0)
            fig_final = spec.figure_2d_builder(mod_res, res, None)
            fig_1d = spec.figure_1d_builder(mod_res)
            fig_evo = spec.figure_evolution_builder(mod_res)
            for fig in (fig_kf, fig_final, fig_1d, fig_evo):
                assert isinstance(fig, go.Figure)
            assert any("6.0 mm" in (t.name or "") for t in fig_final.data)

    def test_streamlit_apptest_renders_all_three_explorer_pages(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "eos_sim" / "ui" / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30.0)
        at.run()
        assert not at.exception

        for page_label in (
            "Etching Amount Explorer",
            "PRE & Defect Map Explorer",
            "Charging (KPFM) Explorer",
        ):
            at.sidebar.radio[0].set_value(page_label)
            at.run()
            assert not at.exception, f"Exception on page {page_label!r}: {at.exception}"
            btn_labels = [b.label for b in at.button]
            assert "Refresh Preview" in btn_labels

        sidebar_opts = list(at.sidebar.radio[0].options)
        assert "AutoTuner v2 (DOE Calibration)" in sidebar_opts
        at.sidebar.radio[0].set_value("AutoTuner v2 (DOE Calibration)")
        at.run()
        assert not at.exception
        assert all("待完成" not in h.value for h in at.header)

        for wip_label in (
            "POR Comparison & 2D Diff（待完成）",
            "Batch Export Console（待完成）",
        ):
            assert wip_label in sidebar_opts
            at.sidebar.radio[0].set_value(wip_label)
            at.run()
            assert not at.exception, f"Exception on page {wip_label!r}: {at.exception}"
            assert any("待完成" in h.value for h in at.header)
