"""Tests for headless POR relative comparison, uniformity metrics, and CSV exports."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.models import FluidProperties, MachineConfig, Process, Recipe, SpinParams, Step
from eos_sim.core.units import m_to_mm
from eos_sim.physics.charging import ChargingModule
from eos_sim.physics.etching import EtchingModule
from eos_sim.physics.pre import PREModule
from eos_sim.physics.radial import build_wafer_grid, compute_radial_profile
from eos_sim.physics.runner import run_simulation
from eos_sim.reporting.comparison import (
    SUPPORTED_METRICS,
    CandidateComparison,
    FieldUniformityStats,
    PORComparisonReport,
    available_metrics_for_results,
    build_valid_wafer_mask,
    compare_fields_against_por,
    compare_simulation_results,
    compute_uniformity_stats,
    extract_result_field,
    validate_grid_alignment,
)
from eos_sim.reporting.export import (
    export_comparison_radial_csv,
    export_comparison_summary_csv,
)


class TestUniformityStatsAndEdgeExclusion:
    def test_uniform_constant_field_has_zero_non_uniformity(self) -> None:
        grid = build_wafer_grid(resolution=60, wafer_radius_m=0.15)
        field = np.full((60, 60), 12.5, dtype=np.float64)

        stats = compute_uniformity_stats(field, grid, edge_exclusion_mm=3.0)
        assert isinstance(stats, FieldUniformityStats)
        assert stats.mean == pytest.approx(12.5)
        assert stats.std == pytest.approx(0.0)
        assert stats.min_val == pytest.approx(12.5)
        assert stats.max_val == pytest.approx(12.5)
        assert stats.range_val == pytest.approx(0.0)
        assert stats.nu_pct == pytest.approx(0.0)
        assert stats.three_sigma_pct == pytest.approx(0.0)
        assert stats.center_mean == pytest.approx(12.5)
        assert stats.middle_mean == pytest.approx(12.5)
        assert stats.edge_mean == pytest.approx(12.5)
        assert stats.valid_cell_count > 0

    def test_zero_field_does_not_divide_by_zero(self) -> None:
        grid = build_wafer_grid(resolution=50, wafer_radius_m=0.15)
        field = np.zeros((50, 50), dtype=np.float64)

        stats = compute_uniformity_stats(field, grid, edge_exclusion_mm=3.0)
        assert stats.mean == pytest.approx(0.0)
        assert stats.nu_pct == pytest.approx(0.0)
        assert stats.three_sigma_pct == pytest.approx(0.0)

    def test_zero_mean_with_non_zero_spread_returns_nan_nu_and_3sigma(self) -> None:
        grid = build_wafer_grid(resolution=60, wafer_radius_m=0.15)
        field = grid.x_m.copy()  # symmetric around 0 -> mean == 0, spread > 0

        stats = compute_uniformity_stats(field, grid, edge_exclusion_mm=0.0)
        assert abs(stats.mean) <= 1e-12
        assert stats.range_val > 0.0
        assert math.isnan(stats.nu_pct)
        assert math.isnan(stats.three_sigma_pct)

    def test_linear_radial_field_zone_ordering_and_edge_exclusion_effect(self) -> None:
        grid = build_wafer_grid(resolution=120, wafer_radius_m=0.15)
        r_mm = grid.r_m * m_to_mm(1.0)
        field = 10.0 + 0.1 * r_mm

        stats_full = compute_uniformity_stats(field, grid, edge_exclusion_mm=0.0)
        stats_ee = compute_uniformity_stats(field, grid, edge_exclusion_mm=10.0)

        assert stats_ee.center_mean < stats_ee.middle_mean < stats_ee.edge_mean
        assert stats_ee.valid_cell_count < stats_full.valid_cell_count
        assert stats_ee.max_val < stats_full.max_val
        assert stats_ee.nu_pct < stats_full.nu_pct

        # Validate exact edge exclusion boundary consistency with compute_radial_profile
        mask = build_valid_wafer_mask(grid, edge_exclusion_mm=10.0)
        assert int(np.count_nonzero(mask)) == stats_ee.valid_cell_count
        assert np.all(grid.r_m[mask] <= 0.14 + 1e-12)

        # Invalid edge exclusion raises ValueError
        with pytest.raises(ValueError):
            build_valid_wafer_mask(grid, edge_exclusion_mm=-1.0)
        with pytest.raises(ValueError):
            build_valid_wafer_mask(grid, edge_exclusion_mm=150.0)


class TestPORFieldComparison:
    def test_identical_por_and_candidate_yields_zero_diff_and_unit_ratio(self) -> None:
        grid = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        por_field = 15.0 + 0.05 * (grid.r_m * m_to_mm(1.0))

        report = compare_fields_against_por(
            "POR_Base",
            por_field,
            grid,
            [("Cand_Same", por_field.copy(), grid)],
            metric_key="film_thickness_um",
            metric_label="Liquid Film Thickness",
            metric_unit="um",
            edge_exclusion_mm=3.0,
            interval_mm=5.0,
        )
        assert isinstance(report, PORComparisonReport)
        assert report.por_name == "POR_Base"
        assert len(report.candidates) == 2

        por_entry = report.get_candidate("POR_Base")
        cand_entry = report.get_candidate("Cand_Same")
        assert por_entry.is_por is True
        assert cand_entry.is_por is False

        valid_mask = build_valid_wafer_mask(grid, edge_exclusion_mm=3.0)
        assert np.allclose(cand_entry.diff_map_2d[valid_mask], 0.0)
        assert np.all(np.isnan(cand_entry.diff_map_2d[~valid_mask]))
        assert cand_entry.mean_ratio_to_por == pytest.approx(1.0)
        assert cand_entry.mean_delta_pct == pytest.approx(0.0)
        assert cand_entry.center_delta_pct == pytest.approx(0.0)
        assert cand_entry.middle_delta_pct == pytest.approx(0.0)
        assert cand_entry.edge_delta_pct == pytest.approx(0.0)
        assert cand_entry.nu_pct_delta == pytest.approx(0.0)
        assert cand_entry.three_sigma_pct_delta == pytest.approx(0.0)
        assert cand_entry.diff_rmse == pytest.approx(0.0)
        assert cand_entry.diff_mae == pytest.approx(0.0)
        assert cand_entry.diff_abs_max == pytest.approx(0.0)

    def test_scaled_and_ramped_candidate_metrics_and_bin_alignment(self) -> None:
        grid = build_wafer_grid(resolution=100, wafer_radius_m=0.15)
        r_mm = grid.r_m * m_to_mm(1.0)
        por_field = 20.0 + 0.02 * r_mm
        cand_scaled = 1.2 * por_field
        cand_ramp = por_field + 0.05 * r_mm

        report = compare_fields_against_por(
            "POR",
            por_field,
            grid,
            [("Scaled_1.2x", cand_scaled, grid), ("Edge_Heavy", cand_ramp, grid)],
            edge_exclusion_mm=3.0,
            interval_mm=3.0,
        )

        scaled = report.get_candidate("Scaled_1.2x")
        assert scaled.mean_ratio_to_por == pytest.approx(1.2)
        assert scaled.mean_delta_pct == pytest.approx(20.0)
        assert scaled.center_delta_pct == pytest.approx(20.0)
        assert scaled.middle_delta_pct == pytest.approx(20.0)
        assert scaled.edge_delta_pct == pytest.approx(20.0)
        assert scaled.nu_pct_delta == pytest.approx(0.0, abs=1e-9)

        valid_rad = ~np.isnan(scaled.radial_profile.mean)
        assert np.allclose(scaled.normalized_radial_to_por[valid_rad], 1.2)
        assert np.allclose(scaled.relative_radial_delta_pct[valid_rad], 20.0)

        # Unified radial binning & center alignment: diff_radial_profile == cand - por
        ramp = report.get_candidate("Edge_Heavy")
        assert np.allclose(
            ramp.diff_radial_profile.mean[valid_rad],
            ramp.radial_profile.mean[valid_rad] - report.por_radial_profile.mean[valid_rad],
            atol=1e-12,
        )
        assert ramp.edge_delta_pct > ramp.center_delta_pct

        # Edge Exclusion masking on 2D Diff Map (r > 147 mm must be NaN)
        ee_zone = grid.wafer_mask & (grid.r_m > 0.147 + 1e-12)
        assert np.any(ee_zone)
        assert np.all(np.isnan(ramp.diff_map_2d[ee_zone]))

    def test_grid_mismatch_raises_value_error(self) -> None:
        g1 = build_wafer_grid(resolution=60, wafer_radius_m=0.15)
        g2 = build_wafer_grid(resolution=80, wafer_radius_m=0.15)
        g3 = build_wafer_grid(resolution=60, wafer_radius_m=0.10)

        with pytest.raises(ValueError, match="resolution"):
            validate_grid_alignment(g1, g2)
        with pytest.raises(ValueError, match="wafer_radius"):
            validate_grid_alignment(g1, g3)


class TestSimulationComparisonAndExports:
    def test_compare_simulation_results_end_to_end_and_csv_exports(self, tmp_path: Path) -> None:
        def _make_recipe(name: str, rpm: float) -> Recipe:
            return Recipe(
                name=name,
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=1000.0,
                        total_duration_s=0.5,
                        spin_params=SpinParams(mode="Simple", rpm=rpm),
                        steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                        fluid=FluidProperties.diw(),
                    )
                ],
            )

        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=5.0, edge_exclusion_mm=3.0)
        res_por = run_simulation(_make_recipe("POR_300RPM", 300.0), MachineConfig.eos(), cfg)
        res_hi = run_simulation(_make_recipe("Cand_900RPM", 900.0), MachineConfig.eos(), cfg)

        assert set(SUPPORTED_METRICS.keys()) == {
            "film_thickness_um",
            "wall_shear_pa",
            "chemical_freshness",
            "velocity_mag_m_s",
            "etching_amount",
            "cleaning_dose",
            "surface_potential_v",
        }
        assert "etching_amount" not in available_metrics_for_results([res_por, res_hi])
        assert "cleaning_dose" not in available_metrics_for_results([res_por, res_hi])
        assert "surface_potential_v" not in available_metrics_for_results([res_por, res_hi])
        with pytest.raises(ValueError, match="etching"):
            extract_result_field(res_por, "etching_amount")
        field, spec = extract_result_field(res_por, "film_thickness_um")
        assert spec.unit == "um"
        assert field.shape == (40, 40)

        with pytest.raises(ValueError):
            extract_result_field(res_por, "unknown_metric")

        report = compare_simulation_results(
            [res_por, res_hi],
            por_name="POR_300RPM",
            metric_key="film_thickness_um",
            edge_exclusion_mm=3.0,
            interval_mm=5.0,
        )
        hi = report.get_candidate("Cand_900RPM")
        assert isinstance(hi, CandidateComparison)
        # Higher spin speed produces thinner film on average
        assert hi.mean_ratio_to_por < 1.0
        assert hi.mean_delta_pct < 0.0

        rows = report.summary_rows()
        assert len(rows) == 2
        assert rows[0]["recipe_name"] == "POR_300RPM"
        assert rows[0]["is_por"] is True
        assert rows[1]["recipe_name"] == "Cand_900RPM"

        # Export Summary CSV & Radial Comparison CSV
        summary_csv = export_comparison_summary_csv(tmp_path / "summary.csv", report)
        radial_csv = export_comparison_radial_csv(tmp_path / "radial.csv", report)
        assert summary_csv.exists()
        assert radial_csv.exists()

        with summary_csv.open("r", encoding="utf-8-sig", newline="") as f:
            s_rows = list(csv.DictReader(f))
        assert len(s_rows) == 2
        assert s_rows[0]["recipe_name"] == "POR_300RPM"
        assert "nu_pct" in s_rows[0]
        assert "three_sigma_pct" in s_rows[0]

        with radial_csv.open("r", encoding="utf-8-sig", newline="") as f:
            r_rows = list(csv.DictReader(f))
        assert len(r_rows) == len(report.por_radial_profile.r_centers_mm)
        assert "radius_mm" in r_rows[0]
        assert "Cand_900RPM_norm_to_por" in r_rows[0]
        assert "Cand_900RPM_diff" in r_rows[0]

    def test_compare_etching_module_results(self) -> None:
        def _make_recipe(name: str, flow: float) -> Recipe:
            return Recipe(
                name=name,
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=flow,
                        total_duration_s=0.4,
                        spin_params=SpinParams(mode="Simple", rpm=500.0),
                        steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                        fluid=FluidProperties.dhf(),
                    )
                ],
            )

        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=5.0, edge_exclusion_mm=3.0)
        res_por = run_simulation(
            _make_recipe("POR_Etch", 800.0), MachineConfig.eos(), cfg, modules=[EtchingModule()]
        )
        res_hi = run_simulation(
            _make_recipe("Cand_HiFlow", 2000.0), MachineConfig.eos(), cfg, modules=[EtchingModule()]
        )
        assert "etching_amount" in available_metrics_for_results([res_por, res_hi])

        report = compare_simulation_results(
            [res_por, res_hi],
            por_name="POR_Etch",
            metric_key="etching_amount",
            edge_exclusion_mm=3.0,
            interval_mm=5.0,
        )
        cand = report.get_candidate("Cand_HiFlow")
        assert cand.mean_ratio_to_por > 1.0
        assert cand.mean_delta_pct > 0.0

    def test_compare_pre_cleaning_dose_results(self) -> None:
        def _make_recipe(name: str, flow: float) -> Recipe:
            return Recipe(
                name=name,
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=flow,
                        total_duration_s=0.4,
                        spin_params=SpinParams(mode="Simple", rpm=600.0),
                        steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                        fluid=FluidProperties.diw(),
                    )
                ],
            )

        cfg = SimConfig(
            grid_resolution=40,
            output_fps=10.0,
            keyframe_fps=5.0,
            edge_exclusion_mm=3.0,
            pre_defect_count=300,
        )
        res_por = run_simulation(
            _make_recipe("POR_PRE", 800.0), MachineConfig.eos(), cfg, modules=[PREModule()]
        )
        res_hi = run_simulation(
            _make_recipe("Cand_PRE_Hi", 2000.0), MachineConfig.eos(), cfg, modules=[PREModule()]
        )
        assert "cleaning_dose" in available_metrics_for_results([res_por, res_hi])

        report = compare_simulation_results(
            [res_por, res_hi],
            por_name="POR_PRE",
            metric_key="cleaning_dose",
            edge_exclusion_mm=3.0,
            interval_mm=5.0,
        )
        cand = report.get_candidate("Cand_PRE_Hi")
        assert cand.mean_ratio_to_por > 1.0
        assert cand.mean_delta_pct > 0.0

    def test_compare_charging_surface_potential_results(self) -> None:
        def _make_recipe(name: str, rpm: float) -> Recipe:
            return Recipe(
                name=name,
                spin_dir="ccw",
                processes=[
                    Process(
                        arm_id=1,
                        flow_rate_ml_min=1500.0,
                        total_duration_s=0.4,
                        spin_params=SpinParams(mode="Simple", rpm=rpm),
                        steps=[Step(pos=-30.0, speed=40.0), Step(pos=10.0, speed=40.0)],
                        fluid=FluidProperties.diw(),
                    )
                ],
            )

        cfg = SimConfig(grid_resolution=40, output_fps=10.0, keyframe_fps=5.0, edge_exclusion_mm=3.0)
        res_por = run_simulation(
            _make_recipe("POR_Chg", 500.0), MachineConfig.eos(), cfg, modules=[ChargingModule()]
        )
        res_hi = run_simulation(
            _make_recipe("Cand_Chg_Hi", 1500.0), MachineConfig.eos(), cfg, modules=[ChargingModule()]
        )
        assert "surface_potential_v" in available_metrics_for_results([res_por, res_hi])

        report = compare_simulation_results(
            [res_por, res_hi],
            por_name="POR_Chg",
            metric_key="surface_potential_v",
            edge_exclusion_mm=3.0,
            interval_mm=5.0,
        )
        cand = report.get_candidate("Cand_Chg_Hi")
        assert abs(cand.stats.mean) > abs(report.por_stats.mean)

    def test_comparison_module_imports_zero_gui_frameworks(self) -> None:
        code = (
            "import sys, eos_sim.reporting.comparison; "
            "forbidden = {'tkinter', '_tkinter', 'streamlit', 'plotly', 'matplotlib', 'PyQt5', 'PyQt6'}; "
            "found = sorted(forbidden & set(sys.modules)); "
            "assert not found, f'Forbidden GUI imports detected: {found}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
