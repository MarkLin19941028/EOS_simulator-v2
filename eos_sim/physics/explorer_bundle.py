"""Unified ExplorerPlaybackBundle and shared-cache UnifiedSimulationManager."""

from __future__ import annotations

import atexit
import base64
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
import hashlib
import json
import multiprocessing
from pathlib import Path
import threading
import time
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig
from eos_sim.core.models import EnvironmentProperties, MachineConfig, Recipe, resolve_physics_context
from eos_sim.physics.charging import ChargingResult
from eos_sim.physics.etching import EtchingResult
from eos_sim.physics.pre import PREResult
from eos_sim.physics.liquid_cache import (
    LiquidTrajectory,
    LiquidTrajectoryCache,
    _FileCancelEvent,
    _read_progress_json,
    _write_progress_json,
    compute_liquid_cache_key,
    replay_coupled_modules,
)
from eos_sim.physics.preview import LivePreviewFilmManager
from eos_sim.physics.radial import RadialBinner, WaferGrid
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.comparison import compute_uniformity_stats

ExplorerModuleName = Literal["etching", "pre", "charging"]
ExecutionMode = Literal["preview", "simulation"]

_MAX_CANVAS_DEFECTS = 2500
_MAX_EXPLORER_FRAMES = 240


class ExplorerJobState(str, Enum):
    """Lifecycle states for unified explorer background jobs."""

    IDLE = "idle"
    RUNNING = "running"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class ExplorerPlaybackBundle:
    """Encoded 60-FPS-ready 2D, 1D radial, and cumulative bundle for Etching/PRE/Charging."""

    module_name: ExplorerModuleName
    mode: ExecutionMode
    recipe_name: str
    gn: int
    wafer_radius_mm: float
    edge_exclusion_mm: float
    total_duration_s: float
    unit: str
    colormap: Literal["plasma", "viridis", "rdbu"]
    signed_scale: bool
    vmax: float
    times: tuple[float, ...]
    rpm: tuple[float, ...]
    nozzle_x_mm: tuple[float | None, ...]
    nozzle_y_mm: tuple[float | None, ...]
    frames_u8_b64: str
    frame_mean: tuple[float, ...]
    frame_min: tuple[float, ...]
    frame_max: tuple[float, ...]
    frame_metric_extra: tuple[float, ...]
    radial_r_mm: tuple[float, ...]
    radial_counts: tuple[int, ...]
    radial_mean_b64: str
    radial_std_b64: str
    radial_y_min: float
    radial_y_max: float
    cumulative_times: tuple[float, ...]
    cumulative_primary: tuple[float, ...]
    cumulative_secondary: tuple[float, ...] | None
    cumulative_primary_label: str
    cumulative_secondary_label: str | None
    cumulative_unit: str
    pre_defects: dict[str, Any] | None = None
    compute_ms: float = 0.0
    cumulative_primary_std: tuple[float, ...] | None = None
    cumulative_secondary_axis: Literal["left", "right"] = "left"
    cumulative_secondary_unit: str | None = None
    cumulative_min: tuple[float, ...] | None = None
    cumulative_max: tuple[float, ...] | None = None
    charge_share: dict[str, Any] | None = None

    def decode_frames_u8(self) -> NDArray[np.uint8] | None:
        """Decode base64 quantized 2D frames into (n_frames, gn, gn) uint8 array."""
        if not self.frames_u8_b64 or not self.times or self.gn <= 0:
            return None
        n_frames = len(self.times)
        expected = n_frames * self.gn * self.gn
        raw = base64.b64decode(self.frames_u8_b64)
        if len(raw) < expected:
            return None
        return np.frombuffer(raw[:expected], dtype=np.uint8).reshape((n_frames, self.gn, self.gn))

    def decode_radial_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Decode per-frame radial mean and std arrays as (n_frames, n_bins) float64."""
        n_bins = len(self.radial_r_mm)
        n_frames = len(self.times)
        if n_bins == 0 or n_frames == 0 or not self.radial_mean_b64:
            return None
        mean_all = (
            np.frombuffer(base64.b64decode(self.radial_mean_b64), dtype="<f4")
            .reshape(n_frames, n_bins)
            .astype(np.float64)
        )
        if self.radial_std_b64:
            std_all = (
                np.frombuffer(base64.b64decode(self.radial_std_b64), dtype="<f4")
                .reshape(n_frames, n_bins)
                .astype(np.float64)
            )
        else:
            std_all = np.zeros_like(mean_all)
        return mean_all, std_all

    def radial_frame(self, frame_idx: int) -> tuple[float, list[float], list[float], list[float]]:
        """Return (time_s, r_centers_mm, mean_vals, std_vals) at frame_idx."""
        n_frames = max(1, len(self.times))
        f_idx = max(0, min(n_frames - 1, frame_idx))
        t_val = self.times[f_idx] if self.times else 0.0
        decoded = self.decode_radial_arrays()
        if decoded is None:
            return t_val, [], [], []
        mean_all, std_all = decoded
        return (
            t_val,
            list(self.radial_r_mm),
            [float(x) for x in mean_all[f_idx]],
            [float(x) for x in std_all[f_idx]],
        )

    def final_radial(self) -> tuple[float, list[float], list[float], list[float]]:
        """Return (time_s, r_centers_mm, mean_vals, std_vals) at the final frame."""
        return self.radial_frame(max(0, len(self.times) - 1))

    def to_js_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict consumed by the HTML5 Canvas component."""
        return {
            "module_name": self.module_name,
            "mode": self.mode,
            "recipe_name": self.recipe_name,
            "gn": self.gn,
            "wafer_radius_mm": self.wafer_radius_mm,
            "edge_exclusion_mm": self.edge_exclusion_mm,
            "total_duration_s": self.total_duration_s,
            "unit": self.unit,
            "colormap": self.colormap,
            "signed_scale": self.signed_scale,
            "vmax": self.vmax,
            "times": list(self.times),
            "rpm": list(self.rpm),
            "nozzle_x_mm": list(self.nozzle_x_mm),
            "nozzle_y_mm": list(self.nozzle_y_mm),
            "frames_u8_b64": self.frames_u8_b64,
            "frame_mean": list(self.frame_mean),
            "frame_min": list(self.frame_min),
            "frame_max": list(self.frame_max),
            "frame_metric_extra": list(self.frame_metric_extra),
            "radial_r_mm": list(self.radial_r_mm),
            "radial_counts": list(self.radial_counts),
            "radial_mean_b64": self.radial_mean_b64,
            "radial_std_b64": self.radial_std_b64,
            "radial_y_min": self.radial_y_min,
            "radial_y_max": self.radial_y_max,
            "cumulative_times": list(self.cumulative_times),
            "cumulative_primary": list(self.cumulative_primary),
            "cumulative_secondary": (
                list(self.cumulative_secondary) if self.cumulative_secondary is not None else None
            ),
            "cumulative_primary_label": self.cumulative_primary_label,
            "cumulative_secondary_label": self.cumulative_secondary_label,
            "cumulative_unit": self.cumulative_unit,
            "cumulative_primary_std": (
                list(self.cumulative_primary_std)
                if self.cumulative_primary_std is not None
                else None
            ),
            "cumulative_secondary_axis": self.cumulative_secondary_axis,
            "cumulative_secondary_unit": self.cumulative_secondary_unit,
            "cumulative_min": (
                list(self.cumulative_min) if self.cumulative_min is not None else None
            ),
            "cumulative_max": (
                list(self.cumulative_max) if self.cumulative_max is not None else None
            ),
            "charge_share": self.charge_share,
            "pre_defects": self.pre_defects,
            "compute_ms": self.compute_ms,
        }


def _subsample_indices(n_items: int, max_items: int) -> list[int]:
    if n_items <= max_items:
        return list(range(n_items))
    idx = np.linspace(0, n_items - 1, max_items, dtype=np.int64)
    out = sorted({int(i) for i in idx})
    if out[-1] != n_items - 1:
        out[-1] = n_items - 1
    return out


def _quantize_frames(
    raw_frames: list[NDArray[np.float64]],
    flipped_wafer_mask: NDArray[np.bool_],
    *,
    signed: bool,
) -> tuple[str, float]:
    """Quantize flipped 2D arrays into uint8 base64 (unsigned 0..255 or symmetric signed)."""
    if not raw_frames:
        return "", 1.0
    gn = raw_frames[0].shape[0]
    if signed:
        max_abs = 0.0
        for arr in raw_frames:
            vals = np.abs(arr[flipped_wafer_mask])
            if vals.size > 0:
                m = float(np.max(vals))
                if m > max_abs:
                    max_abs = m
        vmax = max(1.0e-3, max_abs)
        q_buf = np.full((len(raw_frames), gn, gn), 128, dtype=np.uint8)
        for k, arr in enumerate(raw_frames):
            norm = np.clip(arr[flipped_wafer_mask] / vmax, -1.0, 1.0)
            q_buf[k][flipped_wafer_mask] = np.clip(
                np.rint(127.5 + 127.5 * norm), 0.0, 255.0
            ).astype(np.uint8)
        return base64.b64encode(q_buf.tobytes()).decode("ascii"), vmax

    max_pos = 0.0
    for arr in raw_frames:
        vals = arr[flipped_wafer_mask]
        if vals.size > 0:
            m = float(np.max(vals))
            if m > max_pos:
                max_pos = m
    vmax = max(1.0e-6, max_pos)
    q_buf = np.zeros((len(raw_frames), gn, gn), dtype=np.uint8)
    inv_vmax = 255.0 / vmax
    for k, arr in enumerate(raw_frames):
        scaled = np.clip(arr[flipped_wafer_mask] * inv_vmax, 0.0, 255.0)
        q_buf[k][flipped_wafer_mask] = np.rint(scaled).astype(np.uint8)
    return base64.b64encode(q_buf.tobytes()).decode("ascii"), vmax


def _encode_radial_series(
    raw_frames_unflipped: list[NDArray[np.float64]],
    grid: WaferGrid,
    sim_config: SimConfig,
    *,
    signed: bool,
) -> tuple[tuple[float, ...], tuple[int, ...], str, str, float, float]:
    binner = RadialBinner(
        grid,
        interval_mm=max(1e-6, float(sim_config.report_interval_mm)),
        edge_exclusion_mm=0.0,
    )
    means_list: list[NDArray[np.float32]] = []
    stds_list: list[NDArray[np.float32]] = []
    for arr in raw_frames_unflipped:
        m64, s64 = binner.mean_and_std(arr)
        means_list.append(m64.astype(np.float32))
        stds_list.append(s64.astype(np.float32))

    means_arr = np.ascontiguousarray(np.stack(means_list, axis=0), dtype="<f4")
    stds_arr = np.ascontiguousarray(np.stack(stds_list, axis=0), dtype="<f4")
    upper = means_arr + stds_arr
    lower = means_arr - stds_arr
    if signed:
        hi = float(np.nanmax(upper)) if np.any(~np.isnan(upper)) else 1.0
        lo = float(np.nanmin(lower)) if np.any(~np.isnan(lower)) else -1.0
        abs_lim = max(1.0e-3, abs(hi), abs(lo))
        y_min, y_max = -abs_lim, abs_lim
    else:
        y_min = 0.0
        y_max = max(1.0e-6, float(np.nanmax(upper))) if np.any(~np.isnan(upper)) else 1.0

    return (
        tuple(round(float(r), 4) for r in binner.r_centers_mm),
        tuple(int(c) for c in binner.counts),
        base64.b64encode(means_arr.tobytes()).decode("ascii"),
        base64.b64encode(stds_arr.tobytes()).decode("ascii"),
        y_min,
        y_max,
    )


def _u_3sigma(three_sigma_pct: float) -> float:
    return 0.0 if np.isnan(three_sigma_pct) else (100.0 - three_sigma_pct)


def _sample_keyframes(keyframes: tuple[Any, ...]) -> list[Any]:
    if not keyframes:
        return []
    return [keyframes[i] for i in _subsample_indices(len(keyframes), _MAX_EXPLORER_FRAMES)]


def _build_etching_bundle(
    mod_out: EtchingResult,
    result: SimulationResult,
    sim_config: SimConfig,
    *,
    mode: ExecutionMode,
    compute_ms: float,
) -> ExplorerPlaybackBundle:
    grid = result.grid
    gn = grid.resolution
    wafer_r_mm = grid.wafer_radius_m * 1000.0
    edge_excl_mm = sim_config.edge_exclusion_mm
    flipped_mask = grid.wafer_mask[::-1, :]

    times: list[float] = []
    rpm: list[float] = []
    nozzle_x: list[float | None] = []
    nozzle_y: list[float | None] = []
    raw_unflipped: list[NDArray[np.float64]] = []
    raw_flipped: list[NDArray[np.float64]] = []
    frame_mean: list[float] = []
    frame_std: list[float] = []
    frame_min: list[float] = []
    frame_max: list[float] = []
    frame_extra: list[float] = []

    kfs = _sample_keyframes(mod_out.keyframes)
    for kf in kfs:
        arr = np.asarray(kf.etch_amount, dtype=np.float64)
        stats = compute_uniformity_stats(arr, grid, edge_exclusion_mm=edge_excl_mm)
        times.append(round(kf.time_s, 4))
        rpm.append(round(kf.rpm, 1))
        nozzle_x.append(kf.nozzle_pos_wafer_mm[0] if kf.nozzle_pos_wafer_mm else None)
        nozzle_y.append(kf.nozzle_pos_wafer_mm[1] if kf.nozzle_pos_wafer_mm else None)
        raw_unflipped.append(arr)
        raw_flipped.append(arr[::-1, :].copy())
        frame_mean.append(stats.mean)
        frame_std.append(stats.std)
        frame_min.append(stats.min_val)
        frame_max.append(stats.max_val)
        frame_extra.append(_u_3sigma(stats.three_sigma_pct))
    if not kfs:
        arr = np.asarray(mod_out.final_etch_amount, dtype=np.float64)
        stats = compute_uniformity_stats(arr, grid, edge_exclusion_mm=edge_excl_mm)
        times.append(round(result.total_duration_s, 4))
        rpm.append(0.0)
        nozzle_x.append(None)
        nozzle_y.append(None)
        raw_unflipped.append(arr)
        raw_flipped.append(arr[::-1, :].copy())
        frame_mean.append(stats.mean)
        frame_std.append(stats.std)
        frame_min.append(stats.min_val)
        frame_max.append(stats.max_val)
        frame_extra.append(_u_3sigma(stats.three_sigma_pct))

    frames_b64, vmax = _quantize_frames(raw_flipped, flipped_mask, signed=False)
    r_mm, r_counts, r_mean_b64, r_std_b64, ry_min, ry_max = _encode_radial_series(
        raw_unflipped, grid, sim_config, signed=False
    )
    return ExplorerPlaybackBundle(
        module_name="etching",
        mode=mode,
        recipe_name=result.recipe_name,
        gn=gn,
        wafer_radius_mm=wafer_r_mm,
        edge_exclusion_mm=edge_excl_mm,
        total_duration_s=result.total_duration_s,
        unit="a.u.",
        colormap="plasma",
        signed_scale=False,
        vmax=vmax,
        times=tuple(times),
        rpm=tuple(rpm),
        nozzle_x_mm=tuple(nozzle_x),
        nozzle_y_mm=tuple(nozzle_y),
        frames_u8_b64=frames_b64,
        frame_mean=tuple(frame_mean),
        frame_min=tuple(frame_min),
        frame_max=tuple(frame_max),
        frame_metric_extra=tuple(frame_extra),
        radial_r_mm=r_mm,
        radial_counts=r_counts,
        radial_mean_b64=r_mean_b64,
        radial_std_b64=r_std_b64,
        radial_y_min=ry_min,
        radial_y_max=ry_max,
        cumulative_times=tuple(times),
        cumulative_primary=tuple(frame_mean),
        cumulative_secondary=tuple(frame_extra),
        cumulative_primary_label="Mean Etching Amount",
        cumulative_secondary_label="Uniformity (U%)",
        cumulative_unit="a.u.",
        cumulative_primary_std=tuple(frame_std),
        cumulative_secondary_axis="right",
        cumulative_secondary_unit="%",
        pre_defects=None,
        compute_ms=round(compute_ms, 1),
    )


def _build_pre_bundle(
    mod_out: PREResult,
    result: SimulationResult,
    sim_config: SimConfig,
    *,
    mode: ExecutionMode,
    compute_ms: float,
) -> ExplorerPlaybackBundle:
    grid = result.grid
    gn = grid.resolution
    wafer_r_mm = grid.wafer_radius_m * 1000.0
    edge_excl_mm = sim_config.edge_exclusion_mm
    flipped_mask = grid.wafer_mask[::-1, :]

    times: list[float] = []
    rpm: list[float] = []
    nozzle_x: list[float | None] = []
    nozzle_y: list[float | None] = []
    raw_unflipped: list[NDArray[np.float64]] = []
    raw_flipped: list[NDArray[np.float64]] = []
    frame_mean: list[float] = []
    frame_std: list[float] = []
    frame_min: list[float] = []
    frame_max: list[float] = []
    frame_extra: list[float] = []
    pre_defects_payload: dict[str, Any] | None = None

    kfs = _sample_keyframes(mod_out.keyframes)
    defect_x_frames: list[NDArray[np.float32]] = []
    defect_y_frames: list[NDArray[np.float32]] = []
    defect_s_frames: list[NDArray[np.int8]] = []
    n_total_defects = mod_out.initial_defect_count
    sample_idx: NDArray[np.int64] | None = None

    for kf in kfs:
        arr = np.asarray(kf.cleaning_dose, dtype=np.float64)
        stats = compute_uniformity_stats(arr, grid, edge_exclusion_mm=edge_excl_mm)
        times.append(round(kf.time_s, 4))
        rpm.append(round(kf.rpm, 1))
        nozzle_x.append(kf.nozzle_pos_wafer_mm[0] if kf.nozzle_pos_wafer_mm else None)
        nozzle_y.append(kf.nozzle_pos_wafer_mm[1] if kf.nozzle_pos_wafer_mm else None)
        raw_unflipped.append(arr)
        raw_flipped.append(arr[::-1, :].copy())
        frame_mean.append(stats.mean)
        frame_std.append(stats.std)
        frame_min.append(stats.min_val)
        frame_max.append(stats.max_val)
        frame_extra.append(kf.pre_pct)

        if sample_idx is None:
            n_p = int(kf.defect_state.shape[0])
            if n_p <= _MAX_CANVAS_DEFECTS:
                sample_idx = np.arange(n_p, dtype=np.int64)
            else:
                sample_idx = np.linspace(0, n_p - 1, _MAX_CANVAS_DEFECTS, dtype=np.int64)
        defect_x_frames.append(np.asarray(kf.defect_x_mm[sample_idx], dtype="<f4"))
        defect_y_frames.append(np.asarray(kf.defect_y_mm[sample_idx], dtype="<f4"))
        defect_s_frames.append(np.asarray(kf.defect_state[sample_idx], dtype=np.int8))

    if not kfs:
        arr = np.asarray(mod_out.final_cleaning_dose, dtype=np.float64)
        stats = compute_uniformity_stats(arr, grid, edge_exclusion_mm=edge_excl_mm)
        times.append(round(result.total_duration_s, 4))
        rpm.append(0.0)
        nozzle_x.append(None)
        nozzle_y.append(None)
        raw_unflipped.append(arr)
        raw_flipped.append(arr[::-1, :].copy())
        frame_mean.append(stats.mean)
        frame_std.append(stats.std)
        frame_min.append(stats.min_val)
        frame_max.append(stats.max_val)
        frame_extra.append(mod_out.overall_pre_pct)
        n_p = int(mod_out.final_defect_state.shape[0])
        sample_idx = (
            np.arange(n_p, dtype=np.int64)
            if n_p <= _MAX_CANVAS_DEFECTS
            else np.linspace(0, n_p - 1, _MAX_CANVAS_DEFECTS, dtype=np.int64)
        )
        defect_x_frames.append(np.asarray(mod_out.final_defect_x_mm[sample_idx], dtype="<f4"))
        defect_y_frames.append(np.asarray(mod_out.final_defect_y_mm[sample_idx], dtype="<f4"))
        defect_s_frames.append(np.asarray(mod_out.final_defect_state[sample_idx], dtype=np.int8))

    if defect_x_frames and sample_idx is not None and sample_idx.size > 0:
        x_stack = np.ascontiguousarray(np.stack(defect_x_frames, axis=0), dtype="<f4")
        y_stack = np.ascontiguousarray(np.stack(defect_y_frames, axis=0), dtype="<f4")
        s_stack = np.ascontiguousarray(np.stack(defect_s_frames, axis=0), dtype=np.int8)
        pre_defects_payload = {
            "total_count": n_total_defects,
            "sample_count": sample_idx.size,
            "x_b64": base64.b64encode(x_stack.tobytes()).decode("ascii"),
            "y_b64": base64.b64encode(y_stack.tobytes()).decode("ascii"),
            "state_b64": base64.b64encode(s_stack.tobytes()).decode("ascii"),
        }

    frames_b64, vmax = _quantize_frames(raw_flipped, flipped_mask, signed=False)
    r_mm, r_counts, r_mean_b64, r_std_b64, ry_min, ry_max = _encode_radial_series(
        raw_unflipped, grid, sim_config, signed=False
    )
    return ExplorerPlaybackBundle(
        module_name="pre",
        mode=mode,
        recipe_name=result.recipe_name,
        gn=gn,
        wafer_radius_mm=wafer_r_mm,
        edge_exclusion_mm=edge_excl_mm,
        total_duration_s=result.total_duration_s,
        unit="a.u.",
        colormap="viridis",
        signed_scale=False,
        vmax=vmax,
        times=tuple(times),
        rpm=tuple(rpm),
        nozzle_x_mm=tuple(nozzle_x),
        nozzle_y_mm=tuple(nozzle_y),
        frames_u8_b64=frames_b64,
        frame_mean=tuple(frame_mean),
        frame_min=tuple(frame_min),
        frame_max=tuple(frame_max),
        frame_metric_extra=tuple(frame_extra),
        radial_r_mm=r_mm,
        radial_counts=r_counts,
        radial_mean_b64=r_mean_b64,
        radial_std_b64=r_std_b64,
        radial_y_min=ry_min,
        radial_y_max=ry_max,
        cumulative_times=tuple(times),
        cumulative_primary=tuple(frame_mean),
        cumulative_secondary=tuple(frame_extra),
        cumulative_primary_label="Mean Cleaning Dose",
        cumulative_secondary_label="Cumulative PRE (%)",
        cumulative_unit="a.u.",
        cumulative_primary_std=tuple(frame_std),
        cumulative_secondary_axis="right",
        cumulative_secondary_unit="%",
        pre_defects=pre_defects_payload,
        compute_ms=round(compute_ms, 1),
    )


def _build_charging_bundle(
    mod_out: ChargingResult,
    result: SimulationResult,
    sim_config: SimConfig,
    *,
    mode: ExecutionMode,
    compute_ms: float,
) -> ExplorerPlaybackBundle:
    grid = result.grid
    gn = grid.resolution
    wafer_r_mm = grid.wafer_radius_m * 1000.0
    edge_excl_mm = sim_config.edge_exclusion_mm
    flipped_mask = grid.wafer_mask[::-1, :]

    times: list[float] = []
    rpm: list[float] = []
    nozzle_x: list[float | None] = []
    nozzle_y: list[float | None] = []
    raw_unflipped: list[NDArray[np.float64]] = []
    raw_flipped: list[NDArray[np.float64]] = []
    frame_mean: list[float] = []
    frame_std: list[float] = []
    frame_min: list[float] = []
    frame_max: list[float] = []
    frame_extra: list[float] = []

    kfs = _sample_keyframes(mod_out.keyframes)
    for kf in kfs:
        arr = np.asarray(kf.surface_potential_v, dtype=np.float64)
        stats = compute_uniformity_stats(arr, grid, edge_exclusion_mm=edge_excl_mm)
        times.append(round(kf.time_s, 4))
        rpm.append(round(kf.rpm, 1))
        nozzle_x.append(kf.nozzle_pos_wafer_mm[0] if kf.nozzle_pos_wafer_mm else None)
        nozzle_y.append(kf.nozzle_pos_wafer_mm[1] if kf.nozzle_pos_wafer_mm else None)
        raw_unflipped.append(arr)
        raw_flipped.append(arr[::-1, :].copy())
        frame_mean.append(stats.mean)
        frame_std.append(stats.std)
        frame_min.append(stats.min_val)
        frame_max.append(stats.max_val)
        frame_extra.append(kf.max_abs_potential_v)
    if not kfs:
        arr = np.asarray(mod_out.final_surface_potential_v, dtype=np.float64)
        stats = compute_uniformity_stats(arr, grid, edge_exclusion_mm=edge_excl_mm)
        times.append(round(result.total_duration_s, 4))
        rpm.append(0.0)
        nozzle_x.append(None)
        nozzle_y.append(None)
        raw_unflipped.append(arr)
        raw_flipped.append(arr[::-1, :].copy())
        frame_mean.append(stats.mean)
        frame_std.append(stats.std)
        frame_min.append(stats.min_val)
        frame_max.append(stats.max_val)
        frame_extra.append(mod_out.max_abs_potential_v)

    frames_b64, vmax = _quantize_frames(raw_flipped, flipped_mask, signed=True)
    r_mm, r_counts, r_mean_b64, r_std_b64, ry_min, ry_max = _encode_radial_series(
        raw_unflipped, grid, sim_config, signed=True
    )
    share_payload: dict[str, Any] | None = None
    if mod_out.surface_charge_share_history_pct.size > 0 and mod_out.time_s.size > 0:
        share_payload = {
            "times": [round(float(t), 4) for t in mod_out.time_s],
            "surface_pct": [round(float(v), 2) for v in mod_out.surface_charge_share_history_pct],
            "liquid_pct": [round(float(v), 2) for v in mod_out.liquid_charge_share_history_pct],
        }
    return ExplorerPlaybackBundle(
        module_name="charging",
        mode=mode,
        recipe_name=result.recipe_name,
        gn=gn,
        wafer_radius_mm=wafer_r_mm,
        edge_exclusion_mm=edge_excl_mm,
        total_duration_s=result.total_duration_s,
        unit="V",
        colormap="rdbu",
        signed_scale=True,
        vmax=vmax,
        times=tuple(times),
        rpm=tuple(rpm),
        nozzle_x_mm=tuple(nozzle_x),
        nozzle_y_mm=tuple(nozzle_y),
        frames_u8_b64=frames_b64,
        frame_mean=tuple(frame_mean),
        frame_min=tuple(frame_min),
        frame_max=tuple(frame_max),
        frame_metric_extra=tuple(frame_extra),
        radial_r_mm=r_mm,
        radial_counts=r_counts,
        radial_mean_b64=r_mean_b64,
        radial_std_b64=r_std_b64,
        radial_y_min=ry_min,
        radial_y_max=ry_max,
        cumulative_times=tuple(times),
        cumulative_primary=tuple(frame_mean),
        cumulative_secondary=None,
        cumulative_primary_label="Mean Potential (V)",
        cumulative_secondary_label=None,
        cumulative_unit="V",
        cumulative_primary_std=tuple(frame_std),
        cumulative_min=tuple(frame_min),
        cumulative_max=tuple(frame_max),
        charge_share=share_payload,
        pre_defects=None,
        compute_ms=round(compute_ms, 1),
    )


def build_explorer_playback_bundle(
    module_name: ExplorerModuleName,
    result: SimulationResult,
    sim_config: SimConfig,
    *,
    mode: ExecutionMode,
    compute_ms: float = 0.0,
) -> ExplorerPlaybackBundle:
    """Convert a SimulationResult with module output into a 60-FPS ExplorerPlaybackBundle."""
    mod_out = result.module_outputs.get(module_name)
    if mod_out is None:
        raise ValueError(f"SimulationResult missing module output for {module_name!r}")

    if module_name == "etching":
        assert isinstance(mod_out, EtchingResult)
        return _build_etching_bundle(
            mod_out, result, sim_config, mode=mode, compute_ms=compute_ms
        )
    if module_name == "pre":
        assert isinstance(mod_out, PREResult)
        return _build_pre_bundle(
            mod_out, result, sim_config, mode=mode, compute_ms=compute_ms
        )
    if module_name == "charging":
        assert isinstance(mod_out, ChargingResult)
        return _build_charging_bundle(
            mod_out, result, sim_config, mode=mode, compute_ms=compute_ms
        )

    raise ValueError(f"Unsupported explorer module_name: {module_name!r}")


def compute_explorer_cache_key(
    module_name: ExplorerModuleName,
    mode: ExecutionMode,
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    *,
    grid_resolution: int,
    initial_film_thickness_um: float = 0.0,
    environment: EnvironmentProperties | None = None,
) -> str:
    """Compute a deterministic cache key for a module + mode + full SimConfig."""
    eff_machine, eff_env = resolve_physics_context(machine_config, environment=environment)
    payload = {
        "module_name": module_name,
        "mode": mode,
        "recipe": recipe.to_dict(),
        "machine": eff_machine.to_dict(),
        "environment": eff_env.to_dict(),
        "sim_config": sim_config.to_dict(),
        "grid_resolution": grid_resolution,
        "initial_film_thickness_um": initial_film_thickness_um,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


@dataclass(frozen=True)
class ExplorerJobStatus:
    """Immutable status snapshot for an explorer Preview or Full Simulation task."""

    state: ExplorerJobState
    progress: float
    stage_label: str = ""
    bundle: ExplorerPlaybackBundle | None = None
    result: SimulationResult | None = None
    error: str | None = None


@dataclass
class _ExplorerJobRecord:
    key: str
    session_id: str
    module_name: ExplorerModuleName
    mode: ExecutionMode
    cancel_event: threading.Event
    progress: float = 0.0
    stage_label: str = ""
    done: bool = False
    error: str | None = None


def _replay_explorer_process_worker(
    trajectory: LiquidTrajectory,
    module_name: ExplorerModuleName,
    mode: ExecutionMode,
    recipe: Recipe,
    sim_config: SimConfig,
    cancel_flag_path: Path | None,
    progress_file_path: Path | None,
) -> tuple[ExplorerPlaybackBundle, SimulationResult] | None:
    """ProcessPool worker executing coupled physics replay and bundle encoding."""
    t_start = time.perf_counter()
    cancel_ev = _FileCancelEvent(cancel_flag_path) if cancel_flag_path is not None else None
    last_write = 0.0

    def _on_prog(frac: float) -> None:
        nonlocal last_write
        now = time.monotonic()
        if progress_file_path is not None and (now - last_write >= 0.08 or frac >= 0.999):
            _write_progress_json(progress_file_path, 0.95 * frac)
            last_write = now

    sim_res = replay_coupled_modules(
        trajectory,
        recipe,
        sim_config,
        module_names=(module_name,),
        record_keyframes=True,
        cancel_event=cancel_ev,
        on_progress=_on_prog if progress_file_path is not None else None,
    )
    if sim_res is None or (cancel_ev is not None and cancel_ev.is_set()):
        return None
    _write_progress_json(progress_file_path, 0.96)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    bundle = build_explorer_playback_bundle(
        module_name,
        sim_res,
        sim_config,
        mode=mode,
        compute_ms=elapsed_ms,
    )
    _write_progress_json(progress_file_path, 1.0)
    return bundle, sim_res


class UnifiedSimulationManager:
    """Coordinates shared LiquidTrajectoryCache across Liquid, Etching, PRE, and Charging."""

    def __init__(
        self,
        *,
        max_trajectory_entries: int = 4,
        max_bundle_entries: int = 24,
        max_workers: int = 2,
    ) -> None:
        self._max_workers = max(1, max_workers)
        self._lock = threading.RLock()
        self._process_pool: ProcessPoolExecutor | None = None
        self.trajectory_cache = LiquidTrajectoryCache(
            max_entries=max_trajectory_entries,
            process_pool_getter=self._get_process_pool,
        )
        self.liquid_manager = LivePreviewFilmManager(trajectory_cache=self.trajectory_cache)
        self._executor = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="UnifiedSimCoord",
        )
        self._max_bundle_entries = max(1, max_bundle_entries)
        self._bundle_cache: OrderedDict[str, tuple[ExplorerPlaybackBundle, SimulationResult]] = (
            OrderedDict()
        )
        self._active_jobs: dict[str, _ExplorerJobRecord] = {}
        self._session_preview_keys: dict[tuple[str, str], str] = {}
        self._errors: dict[str, str] = {}
        self._job_seq = 0
        atexit.register(self._atexit_shutdown)

    def _get_process_pool(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._process_pool is None:
                self._process_pool = ProcessPoolExecutor(
                    max_workers=self._max_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            return self._process_pool

    def _atexit_shutdown(self) -> None:
        self.shutdown(wait=False)

    def shutdown(self, wait: bool = True) -> None:
        """Shut down coordinator threads, worker processes, and release cached trajectories."""
        with self._lock:
            for rec in self._active_jobs.values():
                rec.cancel_event.set()
            pool = self._process_pool
            self._process_pool = None
        self._executor.shutdown(wait=wait)
        if pool is not None:
            pool.shutdown(wait=wait, cancel_futures=True)
        self.trajectory_cache.clear()

    def has_liquid_cache(
        self,
        recipe: Recipe,
        machine_config: MachineConfig,
        sim_config: SimConfig,
        *,
        grid_resolution: int,
        initial_film_thickness_um: float = 0.0,
        environment: EnvironmentProperties | None = None,
    ) -> bool:
        """Return True when the Liquid trajectory for these parameters is already cached."""
        lkey = compute_liquid_cache_key(
            recipe,
            machine_config,
            sim_config,
            grid_resolution=grid_resolution,
            initial_film_thickness_um=initial_film_thickness_um,
            environment=environment,
        )
        return self.trajectory_cache.get(lkey) is not None

    def get_cached_explorer(
        self, key: str
    ) -> tuple[ExplorerPlaybackBundle, SimulationResult] | None:
        """Return cached (ExplorerPlaybackBundle, SimulationResult) if present."""
        with self._lock:
            hit = self._bundle_cache.get(key)
            if hit is not None:
                self._bundle_cache.move_to_end(key)
            return hit

    def submit_explorer(
        self,
        key: str,
        *,
        module_name: ExplorerModuleName,
        mode: ExecutionMode,
        recipe: Recipe,
        machine_config: MachineConfig,
        sim_config: SimConfig,
        grid_resolution: int,
        initial_film_thickness_um: float = 0.0,
        session_id: str = "default",
        force: bool = False,
        environment: EnvironmentProperties | None = None,
    ) -> None:
        """Submit an asynchronous explorer Preview or Full Simulation task."""
        rec_copy = Recipe.from_dict(recipe.to_dict())
        mach_copy = MachineConfig.from_dict(machine_config.to_dict())
        cfg_copy = SimConfig.from_dict(sim_config.to_dict())
        env_copy = (
            EnvironmentProperties.from_dict(environment.to_dict())
            if environment is not None
            else None
        )
        eff_res = max(24, min(grid_resolution, cfg_copy.grid_resolution))

        with self._lock:
            if not force and key in self._bundle_cache:
                return
            existing = self._active_jobs.get(key)
            if existing is not None and not existing.done and not existing.cancel_event.is_set():
                return

            if force:
                self._bundle_cache.pop(key, None)
            self._errors.pop(key, None)

            if mode == "preview":
                prev_key = self._session_preview_keys.get((session_id, module_name))
                if prev_key is not None and prev_key in self._active_jobs:
                    self._active_jobs[prev_key].cancel_event.set()
                self._session_preview_keys[(session_id, module_name)] = key

            cancel_ev = threading.Event()
            self._job_seq += 1
            job_seq = self._job_seq
            rec = _ExplorerJobRecord(
                key=key,
                session_id=session_id,
                module_name=module_name,
                mode=mode,
                cancel_event=cancel_ev,
                progress=0.0,
                stage_label="Starting...",
            )
            self._active_jobs[key] = rec

        def _worker() -> None:
            t_start = time.perf_counter()
            cancel_flag_path = self.trajectory_cache.cache_dir / f"cancel_exp_{job_seq}.flag"
            progress_path = self.trajectory_cache.cache_dir / f"prog_exp_{job_seq}.json"
            try:
                lkey = compute_liquid_cache_key(
                    rec_copy,
                    mach_copy,
                    cfg_copy,
                    grid_resolution=eff_res,
                    initial_film_thickness_um=initial_film_thickness_um,
                    environment=env_copy,
                )
                cache_hit = self.trajectory_cache.get(lkey) is not None

                def _update_stage(stage: str, frac: float) -> None:
                    if cancel_ev.is_set():
                        return
                    with self._lock:
                        if self._active_jobs.get(key) is rec:
                            rec.stage_label = stage
                            rec.progress = max(0.0, min(1.0, frac))

                if cache_hit:
                    _update_stage(
                        f"Replaying {module_name.upper()} (Liquid cached {eff_res}×{eff_res})",
                        0.05,
                    )
                    traj = self.trajectory_cache.get_or_compute(
                        rec_copy,
                        mach_copy,
                        cfg_copy,
                        grid_resolution=eff_res,
                        initial_film_thickness_um=initial_film_thickness_um,
                        cancel_event=cancel_ev,
                        environment=env_copy,
                    )
                else:
                    _update_stage(f"Computing Liquid Film ({eff_res}×{eff_res})", 0.0)
                    traj = self.trajectory_cache.get_or_compute(
                        rec_copy,
                        mach_copy,
                        cfg_copy,
                        grid_resolution=eff_res,
                        initial_film_thickness_um=initial_film_thickness_um,
                        cancel_event=cancel_ev,
                        on_progress=lambda p: _update_stage(
                            f"Computing Liquid Film ({eff_res}×{eff_res})",
                            0.75 * p,
                        ),
                        environment=env_copy,
                    )

                if traj is None or cancel_ev.is_set():
                    return

                base_p = 0.05 if cache_hit else 0.75
                span_p = 0.94 if cache_hit else 0.24
                replay_lbl = (
                    f"Replaying {module_name.upper()} (Liquid cached {eff_res}×{eff_res})"
                    if cache_hit
                    else f"Computing {module_name.upper()} ({eff_res}×{eff_res})"
                )
                _update_stage(replay_lbl, base_p)

                pool = self._get_process_pool()
                fut = pool.submit(
                    _replay_explorer_process_worker,
                    traj,
                    module_name,
                    mode,
                    rec_copy,
                    cfg_copy,
                    cancel_flag_path,
                    progress_path,
                )
                last_p = 0.0
                while not fut.done():
                    if cancel_ev.is_set():
                        try:
                            cancel_flag_path.write_text("1", encoding="utf-8")
                        except OSError:
                            pass
                        fut.cancel()
                        break
                    cur_p = _read_progress_json(progress_path, last_p)
                    if cur_p > last_p:
                        _update_stage(replay_lbl, base_p + span_p * cur_p)
                        last_p = cur_p
                    time.sleep(0.04)

                if cancel_ev.is_set():
                    try:
                        fut.result(timeout=2.0)
                    except Exception:
                        pass
                    return

                out_pair = fut.result()
                if out_pair is None or cancel_ev.is_set():
                    return
                bundle_raw, sim_res = out_pair
                total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                bundle = replace(bundle_raw, compute_ms=round(total_elapsed_ms, 1))
                with self._lock:
                    if not cancel_ev.is_set():
                        self._bundle_cache[key] = (bundle, sim_res)
                        self._bundle_cache.move_to_end(key)
                        while len(self._bundle_cache) > self._max_bundle_entries:
                            self._bundle_cache.popitem(last=False)
            except Exception as exc:
                with self._lock:
                    if not cancel_ev.is_set():
                        self._errors[key] = f"{type(exc).__name__}: {exc}"
            finally:
                for aux in (cancel_flag_path, progress_path):
                    if aux.exists():
                        try:
                            aux.unlink()
                        except OSError:
                            pass
                with self._lock:
                    rec.done = True
                    if self._active_jobs.get(key) is rec:
                        self._active_jobs.pop(key, None)

        self._executor.submit(_worker)

    def status_explorer(self, key: str) -> ExplorerJobStatus:
        """Return immutable ExplorerJobStatus snapshot for key."""
        with self._lock:
            cached = self._bundle_cache.get(key)
            if cached is not None:
                self._bundle_cache.move_to_end(key)
                return ExplorerJobStatus(
                    state=ExplorerJobState.READY,
                    progress=1.0,
                    stage_label="Ready",
                    bundle=cached[0],
                    result=cached[1],
                )
            active = self._active_jobs.get(key)
            if active is not None and not active.done and not active.cancel_event.is_set():
                return ExplorerJobStatus(
                    state=ExplorerJobState.RUNNING,
                    progress=active.progress,
                    stage_label=active.stage_label,
                )
            err = self._errors.get(key)
            if err is not None:
                return ExplorerJobStatus(
                    state=ExplorerJobState.ERROR,
                    progress=0.0,
                    error=err,
                )
            return ExplorerJobStatus(state=ExplorerJobState.IDLE, progress=0.0)
