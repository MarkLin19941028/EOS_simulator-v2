"""Cell-centered wafer grid construction and uniform radial profile binning."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.units import m_to_mm, mm_to_m


@dataclass(frozen=True)
class WaferGrid:
    """Uniform cell-centered Cartesian grid in the rotating wafer frame (SI meters)."""

    resolution: int
    dx_m: float
    cell_area_m2: float
    wafer_radius_m: float
    x_m: NDArray[np.float64]
    y_m: NDArray[np.float64]
    r_m: NDArray[np.float64]
    wafer_mask: NDArray[np.bool_]
    n_wafer_cells: int

    @property
    def x_1d_mm(self) -> NDArray[np.float64]:
        """1D cell-centered X coordinates along wafer width in mm."""
        return self.x_m[0, :] * m_to_mm(1.0)

    @property
    def y_1d_mm(self) -> NDArray[np.float64]:
        """1D cell-centered Y coordinates along wafer height in mm."""
        return self.y_m[:, 0] * m_to_mm(1.0)

    def valid_mask(self, edge_exclusion_mm: float = 0.0) -> NDArray[np.bool_]:
        """Return boolean mask of wafer cells inside R - edge_exclusion_mm."""
        if edge_exclusion_mm < 0.0:
            raise ValueError(f"edge_exclusion_mm must be >= 0, got {edge_exclusion_mm}")
        valid_radius_m = max(0.0, self.wafer_radius_m - mm_to_m(edge_exclusion_mm))
        return np.asarray(self.wafer_mask & (self.r_m <= valid_radius_m + 1.0e-12), dtype=np.bool_)


@dataclass(frozen=True)
class RadialProfile:
    """Radially binned summary statistics (radii in engineering mm)."""

    r_centers_mm: NDArray[np.float64]
    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    min: NDArray[np.float64]
    max: NDArray[np.float64]
    counts: NDArray[np.int64]


def build_wafer_grid(resolution: int, wafer_radius_m: float = 0.15) -> WaferGrid:
    """Build a symmetric cell-centered Cartesian grid covering [-R, R]^2 in meters."""
    if resolution <= 0:
        raise ValueError(f"resolution must be > 0, got {resolution}")
    if wafer_radius_m <= 0.0:
        raise ValueError(f"wafer_radius_m must be > 0, got {wafer_radius_m}")

    dx_m = (2.0 * float(wafer_radius_m)) / float(resolution)
    coords_1d = -float(wafer_radius_m) + (np.arange(resolution, dtype=np.float64) + 0.5) * dx_m
    x_m, y_m = np.meshgrid(coords_1d, coords_1d, indexing="xy")
    r_m = np.hypot(x_m, y_m)
    wafer_mask = r_m <= float(wafer_radius_m)
    n_wafer_cells = int(np.count_nonzero(wafer_mask))

    return WaferGrid(
        resolution=int(resolution),
        dx_m=dx_m,
        cell_area_m2=dx_m * dx_m,
        wafer_radius_m=float(wafer_radius_m),
        x_m=x_m,
        y_m=y_m,
        r_m=r_m,
        wafer_mask=wafer_mask,
        n_wafer_cells=n_wafer_cells,
    )


def _radial_bin_centers(
    valid_radius_mm: float, interval_mm: float
) -> tuple[int, NDArray[np.float64]]:
    n_bins = max(1, int(math.ceil(valid_radius_mm / float(interval_mm) - 1.0e-9)))
    r_centers_mm = (np.arange(n_bins, dtype=np.float64) + 0.5) * float(interval_mm)
    return n_bins, r_centers_mm


def _mean_std_from_bins(
    bin_idx: NDArray[np.int64],
    vals: NDArray[np.float64],
    counts: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_bins = len(counts)
    means = np.full(n_bins, np.nan, dtype=np.float64)
    stds = np.full(n_bins, np.nan, dtype=np.float64)
    if vals.size == 0:
        return means, stds
    sum_v = np.bincount(bin_idx, weights=vals, minlength=n_bins)
    sum_sq = np.bincount(bin_idx, weights=vals * vals, minlength=n_bins)
    nz = counts > 0
    if np.any(nz):
        cnt_f = counts[nz].astype(np.float64)
        m = sum_v[nz] / cnt_f
        var = np.maximum(0.0, (sum_sq[nz] / cnt_f) - (m * m))
        means[nz] = m
        stds[nz] = np.sqrt(var)
    return means, stds


def _min_max_from_bins(
    bin_idx: NDArray[np.int64],
    vals: NDArray[np.float64],
    counts: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_bins = len(counts)
    mins = np.full(n_bins, np.inf, dtype=np.float64)
    maxs = np.full(n_bins, -np.inf, dtype=np.float64)
    if vals.size > 0:
        np.minimum.at(mins, bin_idx, vals)
        np.maximum.at(maxs, bin_idx, vals)
    empty = counts == 0
    mins[empty] = np.nan
    maxs[empty] = np.nan
    return mins, maxs


class RadialBinner:
    """Reusable vectorized radial binner precomputed for a WaferGrid and bin geometry."""

    def __init__(
        self,
        grid: WaferGrid,
        interval_mm: float = 2.0,
        edge_exclusion_mm: float = 0.0,
    ) -> None:
        if interval_mm <= 0.0:
            raise ValueError(f"interval_mm must be > 0, got {interval_mm}")
        if edge_exclusion_mm < 0.0:
            raise ValueError(f"edge_exclusion_mm must be >= 0, got {edge_exclusion_mm}")

        self.grid = grid
        self.interval_mm = float(interval_mm)
        self.edge_exclusion_mm = float(edge_exclusion_mm)

        valid_radius_m = max(0.0, grid.wafer_radius_m - mm_to_m(self.edge_exclusion_mm))
        valid_radius_mm = m_to_mm(valid_radius_m)
        self.n_bins, self.r_centers_mm = _radial_bin_centers(valid_radius_mm, self.interval_mm)
        self.valid_mask = grid.valid_mask(self.edge_exclusion_mm)
        r_valid_mm = grid.r_m[self.valid_mask] * m_to_mm(1.0)
        self.bin_idx = np.clip(
            np.floor(r_valid_mm / self.interval_mm).astype(np.int64), 0, self.n_bins - 1
        )
        self.counts = np.bincount(self.bin_idx, minlength=self.n_bins).astype(np.int64)

    def _extract_valid_values(self, field_2d: NDArray[Any]) -> NDArray[np.float64]:
        if field_2d.shape != (self.grid.resolution, self.grid.resolution):
            raise ValueError(
                f"field_2d shape {field_2d.shape} does not match grid "
                f"{(self.grid.resolution, self.grid.resolution)}"
            )
        return np.asarray(field_2d[self.valid_mask], dtype=np.float64)

    def mean_and_std(
        self, field_2d: NDArray[Any]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute vectorized per-bin mean and std for a 2D field on the grid."""
        vals = self._extract_valid_values(field_2d)
        return _mean_std_from_bins(self.bin_idx, vals, self.counts)

    def profile(self, field_2d: NDArray[Any]) -> RadialProfile:
        """Compute full RadialProfile (mean, std, min, max, counts) for a 2D field."""
        vals = self._extract_valid_values(field_2d)
        means, stds = _mean_std_from_bins(self.bin_idx, vals, self.counts)
        mins, maxs = _min_max_from_bins(self.bin_idx, vals, self.counts)
        return RadialProfile(
            r_centers_mm=self.r_centers_mm.copy(),
            mean=means,
            std=stds,
            min=mins,
            max=maxs,
            counts=self.counts.copy(),
        )


def bin_radial_samples(
    r_mm: NDArray[Any],
    values: NDArray[Any],
    *,
    wafer_radius_mm: float,
    interval_mm: float = 2.0,
    edge_exclusion_mm: float = 0.0,
) -> RadialProfile:
    """Compute uniform radial-bin statistics for 1D sample radii and values."""
    if wafer_radius_mm <= 0.0:
        raise ValueError(f"wafer_radius_mm must be > 0, got {wafer_radius_mm}")
    if interval_mm <= 0.0:
        raise ValueError(f"interval_mm must be > 0, got {interval_mm}")
    if edge_exclusion_mm < 0.0:
        raise ValueError(f"edge_exclusion_mm must be >= 0, got {edge_exclusion_mm}")

    r_arr = np.asarray(r_mm, dtype=np.float64).ravel()
    v_arr = np.asarray(values, dtype=np.float64).ravel()
    if r_arr.shape != v_arr.shape:
        raise ValueError(
            f"r_mm length ({r_arr.size}) does not match values length ({v_arr.size})"
        )

    valid_radius_mm = max(0.0, float(wafer_radius_mm) - float(edge_exclusion_mm))
    n_bins, r_centers_mm = _radial_bin_centers(valid_radius_mm, float(interval_mm))

    in_valid = r_arr <= valid_radius_mm + 1.0e-9
    if np.any(in_valid):
        r_valid = r_arr[in_valid]
        v_valid = v_arr[in_valid]
        bin_idx = np.clip(
            np.floor(r_valid / float(interval_mm)).astype(np.int64), 0, n_bins - 1
        )
        counts = np.bincount(bin_idx, minlength=n_bins).astype(np.int64)
        means, stds = _mean_std_from_bins(bin_idx, v_valid, counts)
        mins, maxs = _min_max_from_bins(bin_idx, v_valid, counts)
    else:
        counts = np.zeros(n_bins, dtype=np.int64)
        means = np.full(n_bins, np.nan, dtype=np.float64)
        stds = np.full(n_bins, np.nan, dtype=np.float64)
        mins = np.full(n_bins, np.nan, dtype=np.float64)
        maxs = np.full(n_bins, np.nan, dtype=np.float64)

    return RadialProfile(
        r_centers_mm=r_centers_mm,
        mean=means,
        std=stds,
        min=mins,
        max=maxs,
        counts=counts,
    )


def compute_radial_profile(
    field_2d: NDArray[np.float64],
    grid: WaferGrid,
    interval_mm: float = 2.0,
    edge_exclusion_mm: float = 0.0,
) -> RadialProfile:
    """Compute uniform radial-bin statistics of a 2D field inside the valid wafer radius."""
    return RadialBinner(
        grid,
        interval_mm=interval_mm,
        edge_exclusion_mm=edge_exclusion_mm,
    ).profile(field_2d)
