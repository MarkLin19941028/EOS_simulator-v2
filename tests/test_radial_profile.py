"""Tests for cell-centered wafer grid and uniform radial profile binning."""

from __future__ import annotations

import math
import numpy as np
import pytest

from eos_sim.core.units import m_to_mm
from eos_sim.physics.radial import (
    RadialBinner,
    RadialProfile,
    WaferGrid,
    bin_radial_samples,
    build_wafer_grid,
    compute_radial_profile,
)


class TestWaferGrid:
    def test_cell_centered_symmetry_and_area(self) -> None:
        grid = build_wafer_grid(resolution=100, wafer_radius_m=0.15)
        assert isinstance(grid, WaferGrid)
        assert grid.resolution == 100
        assert grid.dx_m == pytest.approx(0.30 / 100.0)
        assert grid.cell_area_m2 == pytest.approx(grid.dx_m ** 2)

        # Cell-centered symmetry around (0, 0)
        assert grid.x_m[0, 0] == pytest.approx(-grid.x_m[0, -1])
        assert grid.y_m[0, 0] == pytest.approx(-grid.y_m[-1, 0])
        assert np.array_equal(grid.wafer_mask, grid.wafer_mask[:, ::-1])
        assert np.array_equal(grid.wafer_mask, grid.wafer_mask[::-1, :])

        # Total wafer area within 1% of pi * R^2
        total_area = grid.n_wafer_cells * grid.cell_area_m2
        exact_area = math.pi * (0.15 ** 2)
        assert abs(total_area - exact_area) / exact_area < 0.01


class TestRadialProfile:
    def test_recovers_linear_radial_profile_without_offset_bias(self) -> None:
        grid = build_wafer_grid(resolution=120, wafer_radius_m=0.15)
        r_mm = grid.r_m * m_to_mm(1.0)
        field = 2.0 + 0.1 * r_mm

        profile = compute_radial_profile(field, grid, interval_mm=5.0, edge_exclusion_mm=0.0)
        assert isinstance(profile, RadialProfile)
        assert profile.r_centers_mm[0] == pytest.approx(2.5)
        assert profile.r_centers_mm[-1] == pytest.approx(147.5)
        assert len(profile.r_centers_mm) == 30

        # Non-empty bins match 2.0 + 0.1 * r_center within half-bin averaging tolerance
        valid = profile.counts > 0
        expected = 2.0 + 0.1 * profile.r_centers_mm[valid]
        assert np.allclose(profile.mean[valid], expected, atol=0.15)

    def test_edge_exclusion_masks_outer_margin(self) -> None:
        grid = build_wafer_grid(resolution=100, wafer_radius_m=0.15)
        field = np.ones((100, 100), dtype=np.float64)

        prof_full = compute_radial_profile(field, grid, interval_mm=3.0, edge_exclusion_mm=0.0)
        prof_excl = compute_radial_profile(field, grid, interval_mm=3.0, edge_exclusion_mm=3.0)

        assert prof_full.r_centers_mm[-1] == pytest.approx(148.5)
        assert prof_excl.r_centers_mm[-1] == pytest.approx(145.5)
        assert int(np.sum(prof_excl.counts)) < int(np.sum(prof_full.counts))
        assert np.all(prof_excl.r_centers_mm < 147.0)

    def test_valid_mask_and_radial_binner_stats(self) -> None:
        grid = build_wafer_grid(resolution=64, wafer_radius_m=0.15)
        mask = grid.valid_mask(edge_exclusion_mm=5.0)
        assert mask.shape == (64, 64)
        assert mask.dtype == np.bool_
        assert int(np.count_nonzero(mask)) < grid.n_wafer_cells
        assert np.max(grid.r_m[mask]) <= 0.145 + 1.0e-12
        with pytest.raises(ValueError, match="edge_exclusion_mm"):
            grid.valid_mask(edge_exclusion_mm=-1.0)

        synth = (10.0 + 5.0 * np.cos(grid.r_m * 20.0) + grid.x_m * 15.0).astype(np.float32)
        binner = RadialBinner(grid, interval_mm=4.0, edge_exclusion_mm=5.0)
        fast_mean, fast_std = binner.mean_and_std(synth)
        prof = binner.profile(synth)
        via_fn = compute_radial_profile(synth.astype(np.float64), grid, interval_mm=4.0, edge_exclusion_mm=5.0)

        assert np.allclose(fast_mean, via_fn.mean, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.allclose(fast_std, via_fn.std, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.allclose(prof.min, via_fn.min, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.allclose(prof.max, via_fn.max, rtol=1e-12, atol=1e-12, equal_nan=True)
        assert np.array_equal(prof.counts, via_fn.counts)
        assert np.all(np.nan_to_num(prof.std, nan=0.0) >= 0.0)
        assert np.all(prof.min[prof.counts > 0] <= prof.mean[prof.counts > 0] + 1e-12)
        assert np.all(prof.max[prof.counts > 0] >= prof.mean[prof.counts > 0] - 1e-12)

    def test_bin_radial_samples_1d_and_empty_bins(self) -> None:
        r_mm = np.array([1.0, 1.5, 6.0, 148.0])
        values = np.array([10.0, 20.0, 50.0, 99.0])
        prof = bin_radial_samples(
            r_mm,
            values,
            wafer_radius_mm=150.0,
            interval_mm=5.0,
            edge_exclusion_mm=5.0,
        )
        assert prof.counts[0] == 2
        assert prof.mean[0] == pytest.approx(15.0)
        assert prof.std[0] == pytest.approx(5.0)
        assert prof.min[0] == pytest.approx(10.0)
        assert prof.max[0] == pytest.approx(20.0)
        assert prof.counts[1] == 1
        assert prof.mean[1] == pytest.approx(50.0)
        # Sample at 148 mm is excluded by 5 mm edge exclusion
        assert int(np.sum(prof.counts)) == 3
        assert np.isnan(prof.mean[2])
        assert np.isnan(prof.std[2])
