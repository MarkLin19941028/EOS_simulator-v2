"""Authoritative physics preview computation and multi-session background manager."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, replace
from enum import Enum
import math
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import ArmState, build_kinematics_timeline
from eos_sim.core.models import (
    EnvironmentProperties,
    MachineConfig,
    Recipe,
    clone_environment,
    resolve_physics_context,
)
from eos_sim.core.units import m_to_mm
from eos_sim.physics.film_solver import (
    ContinuumFilmSolver,
    resolve_critical_dewetting_thickness_m,
)
from eos_sim.physics.radial import RadialBinner, WaferGrid, build_wafer_grid
from eos_sim.physics.runner import FluidSICache, step_film_interval

if TYPE_CHECKING:
    from eos_sim.physics.liquid_cache import LiquidTrajectory, LiquidTrajectoryCache


class PreviewJobState(str, Enum):
    """Lifecycle states for asynchronous preview film computation."""

    IDLE = "idle"
    RUNNING = "running"
    READY = "ready"
    ERROR = "error"


@dataclass(frozen=True)
class PreviewRadialFrame:
    """Typed radial profile slice at one preview film keyframe timestamp."""

    time_s: float
    r_centers_mm: tuple[float, ...]
    mean_um: tuple[float, ...]
    std_um: tuple[float, ...]
    counts: tuple[int, ...]


@dataclass(frozen=True)
class PreviewFilmData:
    """Encoded continuum thin-film keyframe bundle for live canvas preview."""

    gn: int
    times: tuple[float, ...]
    angs: tuple[float, ...]
    h_crit_um: float
    vmax_um: float
    frames_b64: str
    compute_ms: float
    substeps: int
    radial_r_mm: tuple[float, ...]
    radial_counts: tuple[int, ...]
    radial_mean_b64: str
    radial_std_b64: str
    radial_y_max_um: float
    wet_coverage_pct: tuple[float, ...]
    min_thickness_um: tuple[float, ...]
    max_thickness_um: tuple[float, ...]
    mean_thickness_um: tuple[float, ...]
    std_thickness_um: tuple[float, ...] = ()
    edge_exclusion_mm: float = 0.0

    def decode_film_frames(self) -> NDArray[np.uint8] | None:
        """Decode base64 quantized film keyframes into a (n_frames, gn, gn) uint8 array."""
        if not self.frames_b64 or not self.times or self.gn <= 0:
            return None
        n_frames = len(self.times)
        expected = n_frames * self.gn * self.gn
        raw_bytes = base64.b64decode(self.frames_b64)
        if len(raw_bytes) < expected:
            return None
        return np.frombuffer(raw_bytes[:expected], dtype=np.uint8).reshape(
            (n_frames, self.gn, self.gn)
        )

    def _decode_radial_arrays(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """Decode base64 radial mean and std arrays as (n_frames, n_bins) float64."""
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

    def radial_frame(self, frame_idx: int) -> PreviewRadialFrame:
        """Decode and return the radial thickness statistics at the clamped keyframe index."""
        n_frames = max(1, len(self.times))
        f_idx = max(0, min(n_frames - 1, frame_idx))
        t_val = float(self.times[f_idx]) if self.times else 0.0
        decoded = self._decode_radial_arrays()
        if decoded is None:
            return PreviewRadialFrame(
                time_s=t_val,
                r_centers_mm=(),
                mean_um=(),
                std_um=(),
                counts=(),
            )
        mean_all, std_all = decoded
        return PreviewRadialFrame(
            time_s=t_val,
            r_centers_mm=self.radial_r_mm,
            mean_um=tuple(float(x) for x in mean_all[f_idx]),
            std_um=tuple(float(x) for x in std_all[f_idx]),
            counts=self.radial_counts,
        )

    def radial_time_average(self) -> PreviewRadialFrame:
        """Compute trapezoidal time-averaged radial thickness profile over the full process."""
        n_bins = len(self.radial_r_mm)
        n_frames = len(self.times)
        t_end = float(self.times[-1]) if self.times else 0.0
        decoded = self._decode_radial_arrays()
        if decoded is None:
            return PreviewRadialFrame(
                time_s=t_end,
                r_centers_mm=(),
                mean_um=(),
                std_um=(),
                counts=(),
            )
        mean_all, std_all = decoded

        if n_frames <= 1:
            weights = np.ones(n_frames, dtype=np.float64)
        else:
            t_arr = np.asarray(self.times, dtype=np.float64)
            weights = np.zeros(n_frames, dtype=np.float64)
            weights[0] = 0.5 * max(0.0, t_arr[1] - t_arr[0])
            weights[-1] = 0.5 * max(0.0, t_arr[-1] - t_arr[-2])
            if n_frames > 2:
                weights[1:-1] = 0.5 * np.maximum(0.0, t_arr[2:] - t_arr[:-2])
            w_sum = float(np.sum(weights))
            if w_sum > 0.0:
                weights /= w_sum
            else:
                weights = np.full(n_frames, 1.0 / float(n_frames), dtype=np.float64)

        avg_means: list[float] = []
        avg_stds: list[float] = []
        for b in range(n_bins):
            col_m = mean_all[:, b]
            finite_mask = np.isfinite(col_m)
            if not np.any(finite_mask):
                avg_means.append(float("nan"))
                avg_stds.append(float("nan"))
                continue
            w_valid = weights[finite_mask]
            w_valid_sum = float(np.sum(w_valid))
            if w_valid_sum <= 0.0:
                w_valid = np.full(int(np.count_nonzero(finite_mask)), 1.0 / float(np.count_nonzero(finite_mask)))
                w_valid_sum = 1.0
            m_valid = col_m[finite_mask]
            col_s = std_all[:, b][finite_mask]
            s_valid = np.where(np.isfinite(col_s), col_s, 0.0)
            mu = float(np.sum(w_valid * m_valid) / w_valid_sum)
            var = float(np.sum(w_valid * (s_valid * s_valid + (m_valid - mu) ** 2)) / w_valid_sum)
            avg_means.append(mu)
            avg_stds.append(math.sqrt(max(0.0, var)))

        return PreviewRadialFrame(
            time_s=t_end,
            r_centers_mm=self.radial_r_mm,
            mean_um=tuple(avg_means),
            std_um=tuple(avg_stds),
            counts=self.radial_counts,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreviewFilmData:
        """Reconstruct a typed PreviewFilmData instance from its serialized JS dict."""
        return cls(
            gn=int(data.get("gn", 64)),
            times=tuple(float(x) for x in (data.get("times") or ())),
            angs=tuple(float(x) for x in (data.get("angs") or ())),
            h_crit_um=float(data.get("h_crit_um", 0.0)),
            vmax_um=float(data.get("vmax_um", 10.0)),
            frames_b64=str(data.get("frames_b64", "")),
            compute_ms=float(data.get("compute_ms", 0.0)),
            substeps=int(data.get("substeps", 0)),
            radial_r_mm=tuple(float(x) for x in (data.get("radial_r_mm") or ())),
            radial_counts=tuple(int(x) for x in (data.get("radial_counts") or ())),
            radial_mean_b64=str(data.get("radial_mean_b64", "")),
            radial_std_b64=str(data.get("radial_std_b64", "")),
            radial_y_max_um=float(data.get("radial_y_max_um", 10.0)),
            wet_coverage_pct=tuple(float(x) for x in (data.get("wet_coverage_pct") or ())),
            min_thickness_um=tuple(float(x) for x in (data.get("min_thickness_um") or ())),
            max_thickness_um=tuple(float(x) for x in (data.get("max_thickness_um") or ())),
            mean_thickness_um=tuple(float(x) for x in (data.get("mean_thickness_um") or ())),
            std_thickness_um=tuple(float(x) for x in (data.get("std_thickness_um") or ())),
            edge_exclusion_mm=float(data.get("edge_exclusion_mm", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-ready dict consumed by the HTML5 Canvas payload."""
        return {
            "gn": self.gn,
            "times": list(self.times),
            "angs": list(self.angs),
            "h_crit_um": self.h_crit_um,
            "vmax_um": self.vmax_um,
            "frames_b64": self.frames_b64,
            "compute_ms": self.compute_ms,
            "substeps": self.substeps,
            "radial_r_mm": list(self.radial_r_mm),
            "radial_counts": list(self.radial_counts),
            "radial_mean_b64": self.radial_mean_b64,
            "radial_std_b64": self.radial_std_b64,
            "radial_y_max_um": self.radial_y_max_um,
            "wet_coverage_pct": list(self.wet_coverage_pct),
            "min_thickness_um": list(self.min_thickness_um),
            "max_thickness_um": list(self.max_thickness_um),
            "mean_thickness_um": list(self.mean_thickness_um),
            "std_thickness_um": list(self.std_thickness_um),
            "edge_exclusion_mm": self.edge_exclusion_mm,
        }


@dataclass(frozen=True)
class PreviewJobStatus:
    """Typed status snapshot returned by ``LivePreviewFilmManager.status``."""

    state: PreviewJobState
    progress: float
    data: PreviewFilmData | None = None
    error: str | None = None


@dataclass(frozen=True)
class _PendingPreviewJob:
    session_id: str
    key: str
    recipe: Recipe
    machine: MachineConfig
    sim_config: SimConfig
    preview_grid_resolution: int
    environment: EnvironmentProperties | None = None


def _encode_preview_film_data(
    *,
    gn: int,
    grid: WaferGrid,
    binner: RadialBinner,
    h_crit_um: float,
    substeps: int,
    elapsed_ms: float,
    film_times: Sequence[float],
    film_angles: Sequence[float],
    raw_frames: Sequence[NDArray[np.float32]],
    radial_means_list: Sequence[NDArray[np.float32]],
    radial_stds_list: Sequence[NDArray[np.float32]],
    wet_pcts: Sequence[float],
    min_ums: Sequence[float],
    max_ums: Sequence[float],
    mean_ums: Sequence[float],
    std_ums: Sequence[float] = (),
    edge_exclusion_mm: float = 0.0,
) -> PreviewFilmData:
    flipped_mask = grid.wafer_mask[::-1, :]
    wet_chunks = [arr[flipped_mask & (arr >= h_crit_um)] for arr in raw_frames]
    non_empty = [chunk for chunk in wet_chunks if chunk.size > 0]
    if non_empty:
        all_wet = np.concatenate(non_empty)
        vmax_um = max(h_crit_um + 1.0, float(np.percentile(all_wet, 98)))
    else:
        vmax_um = max(10.0, h_crit_um + 1.0)

    q_buf = np.zeros((len(raw_frames), gn, gn), dtype=np.uint8)
    inv_span = 254.0 / max(1e-9, vmax_um - h_crit_um)
    for k, arr in enumerate(raw_frames):
        wet = flipped_mask & (arr >= h_crit_um)
        if np.any(wet):
            scaled = np.clip((arr[wet] - h_crit_um) * inv_span, 0.0, 254.0)
            q_buf[k][wet] = np.rint(1.0 + scaled).astype(np.uint8)

    radial_means_arr = np.ascontiguousarray(np.stack(radial_means_list, axis=0), dtype="<f4")
    radial_stds_arr = np.ascontiguousarray(np.stack(radial_stds_list, axis=0), dtype="<f4")
    upper_arr = radial_means_arr + radial_stds_arr
    if np.any(~np.isnan(upper_arr)):
        radial_y_max_um = max(1.0, float(np.nanmax(upper_arr)))
    else:
        radial_y_max_um = 10.0

    frames_b64 = base64.b64encode(q_buf.tobytes()).decode("ascii")
    radial_mean_b64 = base64.b64encode(radial_means_arr.tobytes()).decode("ascii")
    radial_std_b64 = base64.b64encode(radial_stds_arr.tobytes()).decode("ascii")
    return PreviewFilmData(
        gn=gn,
        times=tuple(round(float(t), 4) for t in film_times),
        angs=tuple(round(float(a), 4) for a in film_angles),
        h_crit_um=round(h_crit_um, 4),
        vmax_um=round(vmax_um, 3),
        frames_b64=frames_b64,
        compute_ms=round(elapsed_ms, 1),
        substeps=substeps,
        radial_r_mm=tuple(round(float(r), 4) for r in binner.r_centers_mm),
        radial_counts=tuple(int(c) for c in binner.counts),
        radial_mean_b64=radial_mean_b64,
        radial_std_b64=radial_std_b64,
        radial_y_max_um=round(radial_y_max_um, 3),
        wet_coverage_pct=tuple(wet_pcts),
        min_thickness_um=tuple(min_ums),
        max_thickness_um=tuple(max_ums),
        mean_thickness_um=tuple(mean_ums),
        std_thickness_um=tuple(std_ums),
        edge_exclusion_mm=round(float(edge_exclusion_mm), 3),
    )


def build_preview_film_data_from_trajectory(
    trajectory: LiquidTrajectory,
    sim_config: SimConfig,
    *,
    film_fps: float = 30.0,
    max_film_frames: int = 450,
    compute_ms_override: float | None = None,
) -> PreviewFilmData:
    """Convert a cached LiquidTrajectory into a 60-FPS-ready PreviewFilmData without re-solving."""
    from eos_sim.physics.liquid_cache import _close_memmap

    t_start = time.perf_counter()
    gn = trajectory.gn
    grid = trajectory.grid
    effective_max_frames = min(max_film_frames, 240) if gn >= 96 else max_film_frames
    effective_fps = min(float(film_fps), 15.0) if gn >= 96 else float(film_fps)
    total_dur = max(0.0, float(trajectory.total_duration_s))

    if total_dur <= 0.0:
        target_times = [0.0]
    else:
        dt_kf = max(
            1.0 / max(1.0, effective_fps),
            total_dur / max(1, effective_max_frames - 1),
        )
        target_times = []
        t_cur = 0.0
        while t_cur < total_dur - 1e-9:
            target_times.append(t_cur)
            t_cur += dt_kf
        target_times.append(total_dur)

    binner = RadialBinner(
        grid,
        interval_mm=max(1e-6, float(sim_config.report_interval_mm)),
        edge_exclusion_mm=0.0,
    )
    h_crit_um = (
        resolve_critical_dewetting_thickness_m(
            sim_config.to_si(), trajectory.wafer.to_si()
        )
        * 1.0e6
    )
    edge_excl_mm = max(0.0, float(trajectory.wafer.edge_exclusion_mm))
    valid_mask = grid.wafer_mask & (
        grid.r_m <= max(0.0, grid.wafer_radius_m - edge_excl_mm * 1.0e-3)
    )
    if not np.any(valid_mask):
        valid_mask = grid.wafer_mask
    n_wafer = max(1, grid.n_wafer_cells)

    film_times: list[float] = []
    film_angles: list[float] = []
    raw_frames: list[NDArray[np.float32]] = []
    radial_means_list: list[NDArray[np.float32]] = []
    radial_stds_list: list[NDArray[np.float32]] = []
    wet_pcts: list[float] = []
    min_ums: list[float] = []
    max_ums: list[float] = []
    mean_ums: list[float] = []
    std_ums: list[float] = []

    def _append_frame(t_val: float, ang_val: float, h_um_2d: NDArray[np.float32]) -> None:
        h_wafer = h_um_2d[grid.wafer_mask]
        h_valid = h_um_2d[valid_mask]
        wet_pct = 100.0 * float(np.count_nonzero(h_wafer >= h_crit_um)) / float(n_wafer)
        min_um = float(np.min(h_wafer)) if h_wafer.size > 0 else 0.0
        max_um = float(np.max(h_wafer)) if h_wafer.size > 0 else 0.0
        mean_um = float(np.mean(h_valid)) if h_valid.size > 0 else 0.0
        std_um = float(np.std(h_valid)) if h_valid.size > 0 else 0.0
        r_mean64, r_std64 = binner.mean_and_std(h_um_2d)

        film_times.append(float(t_val))
        film_angles.append(float(ang_val))
        raw_frames.append(h_um_2d[::-1, :].copy())
        radial_means_list.append(r_mean64.astype(np.float32))
        radial_stds_list.append(r_std64.astype(np.float32))
        wet_pcts.append(round(wet_pct, 2))
        min_ums.append(round(min_um, 3))
        max_ums.append(round(max_um, 3))
        mean_ums.append(round(mean_um, 3))
        std_ums.append(round(std_um, 3))

    fields_mm = trajectory.open_fields_readonly()
    try:
        sub_times = np.array([m.t_end_s for m in trajectory.substep_meta], dtype=np.float64)
        init_h = np.zeros((gn, gn), dtype=np.float32)
        if trajectory.initial_film_thickness_um > 0.0:
            init_h[grid.wafer_mask] = np.float32(trajectory.initial_film_thickness_um)
        init_ang = trajectory.keyframes[0].wafer_angle_rad if trajectory.keyframes else 0.0

        for t_target in target_times:
            if t_target <= 1e-12 or fields_mm is None or sub_times.size == 0:
                _append_frame(t_target, init_ang, init_h)
            else:
                idx = int(np.searchsorted(sub_times, t_target, side="left"))
                idx = max(0, min(trajectory.n_steps - 1, idx))
                meta = trajectory.substep_meta[idx]
                h_um_2d = (fields_mm[idx, 0] * np.float32(1.0e6)).astype(np.float32)
                _append_frame(t_target, meta.wafer_angle_rad, h_um_2d)
    finally:
        _close_memmap(fields_mm)

    elapsed_ms = (
        float(compute_ms_override)
        if compute_ms_override is not None
        else (trajectory.compute_ms + (time.perf_counter() - t_start) * 1000.0)
    )
    return _encode_preview_film_data(
        gn=gn,
        grid=grid,
        binner=binner,
        h_crit_um=h_crit_um,
        substeps=trajectory.substeps_taken,
        elapsed_ms=elapsed_ms,
        film_times=film_times,
        film_angles=film_angles,
        raw_frames=raw_frames,
        radial_means_list=radial_means_list,
        radial_stds_list=radial_stds_list,
        wet_pcts=wet_pcts,
        min_ums=min_ums,
        max_ums=max_ums,
        mean_ums=mean_ums,
        std_ums=std_ums,
        edge_exclusion_mm=edge_excl_mm,
    )


def _compute_preview_film_data(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    preview_grid_resolution: int = 64,
    film_fps: float = 30.0,
    max_film_frames: int = 450,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
    trajectory_cache: LiquidTrajectoryCache | None = None,
    environment: EnvironmentProperties | None = None,
) -> PreviewFilmData | None:
    """Run authoritative ContinuumFilmSolver at preview resolution and encode uint8 keyframes."""
    gn = max(24, min(preview_grid_resolution, sim_config.grid_resolution))
    if trajectory_cache is not None:
        t_start = time.perf_counter()
        traj = trajectory_cache.get_or_compute(
            recipe,
            machine,
            sim_config,
            grid_resolution=gn,
            cancel_event=cancel_event,
            on_progress=progress_callback,
            environment=environment,
        )
        if traj is None:
            return None
        return build_preview_film_data_from_trajectory(
            traj,
            sim_config,
            film_fps=film_fps,
            max_film_frames=max_film_frames,
            compute_ms_override=(time.perf_counter() - t_start) * 1000.0
            if traj.compute_ms == 0.0
            else None,
        )

    t_start = time.perf_counter()
    effective_max_frames = min(max_film_frames, 240) if gn >= 96 else max_film_frames
    effective_fps = min(float(film_fps), 15.0) if gn >= 96 else float(film_fps)
    eff_machine, eff_env = resolve_physics_context(machine, environment=environment)
    machine_si = eff_machine.to_si()
    cfg_si = sim_config.to_si()
    grid = build_wafer_grid(resolution=gn, wafer_radius_m=machine_si.wafer.radius_m)
    timeline = build_kinematics_timeline(recipe, eff_machine, sim_config)
    solver = ContinuumFilmSolver(
        grid=grid,
        sim_config_si=cfg_si,
        wafer_si=machine_si.wafer,
        environment_si=eff_env.to_si(),
        machine_si=machine_si,
    )
    fluid_cache = FluidSICache()

    total_dur = max(0.0, float(timeline.total_duration_s))
    if total_dur <= 0.0:
        film_times = [0.0]
    else:
        dt_kf = max(
            1.0 / max(1.0, effective_fps),
            total_dur / max(1, effective_max_frames - 1),
        )
        film_times = []
        t_cur = 0.0
        while t_cur < total_dur - 1e-9:
            film_times.append(t_cur)
            t_cur += dt_kf
        film_times.append(total_dur)

    binner = RadialBinner(
        grid,
        interval_mm=max(1e-6, float(sim_config.report_interval_mm)),
        edge_exclusion_mm=0.0,
    )
    h_crit_um = (
        resolve_critical_dewetting_thickness_m(
            cfg_si, machine_si.wafer
        )
        * 1.0e6
    )
    edge_excl_mm = max(0.0, m_to_mm(machine_si.wafer.edge_exclusion_m))
    valid_mask = grid.wafer_mask & (
        grid.r_m <= max(0.0, grid.wafer_radius_m - edge_excl_mm * 1.0e-3)
    )
    if not np.any(valid_mask):
        valid_mask = grid.wafer_mask
    n_wafer = max(1, grid.n_wafer_cells)

    film_angles: list[float] = []
    raw_frames: list[np.ndarray] = []
    radial_means_list: list[np.ndarray] = []
    radial_stds_list: list[np.ndarray] = []
    wet_pcts: list[float] = []
    min_ums: list[float] = []
    max_ums: list[float] = []
    mean_ums: list[float] = []
    std_ums: list[float] = []

    def _record_keyframe(t_val: float) -> None:
        h_um = (solver.h * 1.0e6).astype(np.float32)
        h_wafer = h_um[grid.wafer_mask]
        h_valid = h_um[valid_mask]
        wet_pct = 100.0 * float(np.count_nonzero(h_wafer >= h_crit_um)) / float(n_wafer)
        min_um = float(np.min(h_wafer)) if h_wafer.size > 0 else 0.0
        max_um = float(np.max(h_wafer)) if h_wafer.size > 0 else 0.0
        mean_um = float(np.mean(h_valid)) if h_valid.size > 0 else 0.0
        std_um = float(np.std(h_valid)) if h_valid.size > 0 else 0.0
        r_mean64, r_std64 = binner.mean_and_std(h_um)
        r_mean = r_mean64.astype(np.float32)
        r_std = r_std64.astype(np.float32)

        film_angles.append(float(timeline.sample(t_val).wafer_angle_rad))
        # Flip vertically so row 0 is +Y (top) matching HTML5 Canvas ImageData coordinates.
        raw_frames.append(h_um[::-1, :])
        radial_means_list.append(r_mean)
        radial_stds_list.append(r_std)
        wet_pcts.append(round(wet_pct, 2))
        min_ums.append(round(min_um, 3))
        max_ums.append(round(max_um, 3))
        mean_ums.append(round(mean_um, 3))
        std_ums.append(round(std_um, 3))

    _record_keyframe(film_times[0])
    total_segs = max(1, len(film_times) - 1)
    prog_stride = max(1, total_segs // 20)
    for k in range(1, len(film_times)):
        if cancel_event is not None and cancel_event.is_set():
            return None
        t_prev = film_times[k - 1]
        t_next = film_times[k]
        dt_seg = t_next - t_prev
        if dt_seg > 1e-12:
            step_res = step_film_interval(
                solver,
                timeline,
                fluid_cache,
                t_prev,
                dt_seg,
                sigma_m=cfg_si.nozzle_impact_radius_m,
                max_dt_s=0.02,
                max_dtheta_rad=0.08,
                max_substeps=512,
                track_chemistry=False,
                update_derived=False,
                cancel_event=cancel_event,
            )
            if step_res is None:
                return None
        _record_keyframe(t_next)
        if progress_callback is not None and (k % prog_stride == 0 or k == total_segs):
            progress_callback(float(k) / float(total_segs))

    if cancel_event is not None and cancel_event.is_set():
        return None

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return _encode_preview_film_data(
        gn=gn,
        grid=grid,
        binner=binner,
        h_crit_um=h_crit_um,
        substeps=solver.substeps_taken,
        elapsed_ms=elapsed_ms,
        film_times=film_times,
        film_angles=film_angles,
        raw_frames=raw_frames,
        radial_means_list=radial_means_list,
        radial_stds_list=radial_stds_list,
        wet_pcts=wet_pcts,
        min_ums=min_ums,
        max_ums=max_ums,
        mean_ums=mean_ums,
        std_ums=std_ums,
        edge_exclusion_mm=edge_excl_mm,
    )


def compute_live_preview_film_data(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    preview_grid_resolution: int = 64,
    film_fps: float = 30.0,
    max_film_frames: int = 450,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
    trajectory_cache: LiquidTrajectoryCache | None = None,
    environment: EnvironmentProperties | None = None,
) -> PreviewFilmData | None:
    """Compute preview film keyframes and return a typed PreviewFilmData (or None if cancelled)."""
    return _compute_preview_film_data(
        recipe,
        machine,
        sim_config,
        preview_grid_resolution=preview_grid_resolution,
        film_fps=film_fps,
        max_film_frames=max_film_frames,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
        trajectory_cache=trajectory_cache,
        environment=environment,
    )


def compute_live_preview_film(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    preview_grid_resolution: int = 64,
    film_fps: float = 30.0,
    max_film_frames: int = 450,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, Any] | None:
    """Compute preview film keyframes and return a JSON-serializable dict (or None if cancelled)."""
    data = compute_live_preview_film_data(
        recipe,
        machine,
        sim_config,
        preview_grid_resolution=preview_grid_resolution,
        film_fps=film_fps,
        max_film_frames=max_film_frames,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )
    return data.to_dict() if data is not None else None


class LivePreviewFilmManager:
    """Daemon-thread manager for multi-session cancellable background preview computation."""

    def __init__(
        self,
        max_cache_entries: int = 16,
        *,
        trajectory_cache: LiquidTrajectoryCache | None = None,
    ) -> None:
        self._max_cache = max(1, max_cache_entries)
        self._trajectory_cache = trajectory_cache
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._cache: OrderedDict[str, PreviewFilmData] = OrderedDict()
        self._pending_by_session: OrderedDict[str, _PendingPreviewJob] = OrderedDict()
        self._active_session_id: str | None = None
        self._active_key: str | None = None
        self._active_progress: float = 0.0
        self._active_cancel: threading.Event | None = None
        self._errors: dict[str, str] = {}
        self._worker = threading.Thread(
            target=self._run_loop, name="LivePreviewFilmWorker", daemon=True
        )
        self._worker.start()

    def get_cached_data(self, key: str) -> PreviewFilmData | None:
        """Return the typed cached PreviewFilmData for key if present, else None."""
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
            return cached

    def get_cached(self, key: str) -> dict[str, Any] | None:
        cached = self.get_cached_data(key)
        return cached.to_dict() if cached is not None else None

    def submit(
        self,
        key: str,
        recipe: Recipe,
        machine: MachineConfig,
        sim_config: SimConfig,
        *,
        session_id: str = "default",
        force: bool = False,
        preview_grid_resolution: int = 64,
        environment: EnvironmentProperties | None = None,
    ) -> None:
        rec_copy = Recipe.from_dict(recipe.to_dict())
        mach_copy = MachineConfig.from_dict(machine.to_dict())
        cfg_copy = SimConfig.from_dict(sim_config.to_dict())
        env_copy = clone_environment(environment)
        with self._cond:
            if not force:
                if key in self._cache:
                    return
                if self._active_key == key or any(
                    job.key == key for job in self._pending_by_session.values()
                ):
                    return
            else:
                self._cache.pop(key, None)
            self._errors.pop(key, None)
            if self._active_session_id == session_id and self._active_cancel is not None:
                self._active_cancel.set()
            self._pending_by_session[session_id] = _PendingPreviewJob(
                session_id=session_id,
                key=key,
                recipe=rec_copy,
                machine=mach_copy,
                sim_config=cfg_copy,
                preview_grid_resolution=preview_grid_resolution,
                environment=env_copy,
            )
            self._pending_by_session.move_to_end(session_id)
            self._cond.notify()

    def status(self, key: str, *, session_id: str = "default") -> PreviewJobStatus:
        del session_id
        with self._lock:
            if key in self._cache:
                return PreviewJobStatus(
                    state=PreviewJobState.READY,
                    progress=1.0,
                    data=self._cache[key],
                )
            if self._active_key == key:
                return PreviewJobStatus(
                    state=PreviewJobState.RUNNING,
                    progress=self._active_progress,
                )
            if any(job.key == key for job in self._pending_by_session.values()):
                return PreviewJobStatus(state=PreviewJobState.RUNNING, progress=0.0)
            if key in self._errors:
                return PreviewJobStatus(
                    state=PreviewJobState.ERROR,
                    progress=0.0,
                    error=self._errors[key],
                )
            return PreviewJobStatus(state=PreviewJobState.IDLE, progress=0.0)

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._pending_by_session:
                    self._cond.wait()
                sid, job = self._pending_by_session.popitem(last=False)
                cancel_ev = threading.Event()
                self._active_session_id = sid
                self._active_key = job.key
                self._active_progress = 0.0
                self._active_cancel = cancel_ev

            def on_prog(
                p: float, _key: str = job.key, _ev: threading.Event = cancel_ev
            ) -> None:
                with self._lock:
                    if self._active_key == _key and not _ev.is_set():
                        self._active_progress = max(0.0, min(1.0, float(p)))

            res: PreviewFilmData | None = None
            err_msg: str | None = None
            try:
                res = _compute_preview_film_data(
                    job.recipe,
                    job.machine,
                    job.sim_config,
                    preview_grid_resolution=job.preview_grid_resolution,
                    cancel_event=cancel_ev,
                    progress_callback=on_prog,
                    trajectory_cache=self._trajectory_cache,
                    environment=job.environment,
                )
            except Exception as exc:
                err_msg = str(exc)

            with self._lock:
                if not cancel_ev.is_set():
                    if err_msg is not None:
                        self._errors[job.key] = err_msg
                    elif res is not None:
                        self._cache[job.key] = res
                        self._cache.move_to_end(job.key)
                        while len(self._cache) > self._max_cache:
                            self._cache.popitem(last=False)
                self._active_session_id = None
                self._active_key = None
                self._active_progress = 0.0
                self._active_cancel = None


def _chamber_to_wafer(cx: float, cy: float, ang_rad: float) -> tuple[float, float]:
    cos_a = math.cos(ang_rad)
    sin_a = math.sin(ang_rad)
    return (cx * cos_a + cy * sin_a, -cx * sin_a + cy * cos_a)


def _substep_segment_wafer_points(
    cx0: float,
    cy0: float,
    a0: float,
    cx1: float,
    cy1: float,
    a1: float,
    *,
    max_dtheta_rad: float = 0.08,
    max_substeps: int = 256,
) -> list[tuple[float, float]]:
    d_ang = abs(a1 - a0)
    sub_steps = max(1, min(max_substeps, math.ceil(d_ang / max_dtheta_rad)))
    pts: list[tuple[float, float]] = []
    for k in range(1, sub_steps + 1):
        u = k / sub_steps
        cxi = cx0 + (cx1 - cx0) * u
        cyi = cy0 + (cy1 - cy0) * u
        ai = a0 + (a1 - a0) * u
        pts.append(_chamber_to_wafer(cxi, cyi, ai))
    return pts


_WAFER_RADIUS_TOL_MM = 1e-9


def _is_on_wafer(cx: float | None, cy: float | None, wafer_radius_mm: float | None) -> bool:
    if cx is None or cy is None:
        return False
    if wafer_radius_mm is None:
        return True
    return math.hypot(float(cx), float(cy)) <= float(wafer_radius_mm) + _WAFER_RADIUS_TOL_MM


def _append_optional_pair(
    xs: list[float | None],
    ys: list[float | None],
    pair: tuple[float, float] | NDArray[np.float64] | None,
) -> None:
    if pair is not None:
        xs.append(round(float(pair[0]), 2))
        ys.append(round(float(pair[1]), 2))
    else:
        xs.append(None)
        ys.append(None)


def substep_wafer_trajectory(
    f_proc: Sequence[int],
    f_spray: Sequence[int],
    f_ang: Sequence[float],
    f_cx: Sequence[float | None],
    f_cy: Sequence[float | None],
    *,
    max_dtheta_rad: float = 0.08,
    max_substeps: int = 256,
    wafer_radius_mm: float | None = None,
) -> tuple[list[float], list[float], list[int]]:
    """Build angularly sub-stepped wafer-frame trajectory points with break markers."""
    pat_x: list[float] = []
    pat_y: list[float] = []
    pat_break: list[int] = []

    n = min(len(f_proc), len(f_spray), len(f_ang), len(f_cx), len(f_cy))
    prev_valid = False
    for i in range(n):
        spr = (f_spray[i] or 0) == 1
        cx = f_cx[i]
        cy = f_cy[i]
        if not (spr and cx is not None and cy is not None and _is_on_wafer(cx, cy, wafer_radius_mm)):
            prev_valid = False
            continue
        prev_cx = f_cx[i - 1] if i > 0 else None
        prev_cy = f_cy[i - 1] if i > 0 else None
        cont = (
            prev_valid
            and i > 0
            and prev_cx is not None
            and prev_cy is not None
            and (f_proc[i] or 0) == (f_proc[i - 1] or 0)
        )
        if cont and prev_cx is not None and prev_cy is not None:
            pts = _substep_segment_wafer_points(
                float(prev_cx),
                float(prev_cy),
                float(f_ang[i - 1] or 0.0),
                float(cx),
                float(cy),
                float(f_ang[i] or 0.0),
                max_dtheta_rad=max_dtheta_rad,
                max_substeps=max_substeps,
            )
            for wx, wy in pts:
                if wafer_radius_mm is not None and math.hypot(wx, wy) > wafer_radius_mm + _WAFER_RADIUS_TOL_MM:
                    prev_valid = False
                    continue
                pat_x.append(wx)
                pat_y.append(wy)
                pat_break.append(0 if prev_valid else 1)
                prev_valid = True
        else:
            wx, wy = _chamber_to_wafer(float(cx), float(cy), float(f_ang[i] or 0.0))
            pat_x.append(wx)
            pat_y.append(wy)
            pat_break.append(1)
            prev_valid = True

    return pat_x, pat_y, pat_break


def _stamp_disk_numpy(
    covered: np.ndarray, px: int, py: int, r_px: int, grid_size: int
) -> None:
    y0 = max(0, py - r_px)
    y1 = min(grid_size, py + r_px + 1)
    x0 = max(0, px - r_px)
    x1 = min(grid_size, px + r_px + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    covered[y0:y1, x0:x1][(xx - px) ** 2 + (yy - py) ** 2 <= r_px * r_px] = 1


def _stamp_nozzle_channel_frame(
    covered: np.ndarray,
    *,
    i: int,
    f_proc: Sequence[int],
    f_spray: Sequence[int],
    f_ang: Sequence[float],
    f_cx: Sequence[float | None],
    f_cy: Sequence[float | None],
    wafer_radius_mm: float,
    r_px: int,
    grid_size: int,
    inv_diam: float,
    span_px: float,
    prev_pt: tuple[int, int] | None,
) -> tuple[bool, tuple[int, int] | None]:
    def to_px_wafer(wx: float, wy: float) -> tuple[int, int]:
        px = round((wx + wafer_radius_mm) * inv_diam * span_px)
        py = round((wafer_radius_mm - wy) * inv_diam * span_px)
        return px, py

    if i >= len(f_spray) or i >= len(f_cx) or i >= len(f_cy):
        return False, None
    spr = (f_spray[i] or 0) == 1
    cx = f_cx[i]
    cy = f_cy[i]
    if not (spr and cx is not None and cy is not None and _is_on_wafer(cx, cy, wafer_radius_mm)):
        return False, None

    prev_cx = f_cx[i - 1] if i > 0 else None
    prev_cy = f_cy[i - 1] if i > 0 else None
    cont = (
        prev_pt is not None
        and i > 0
        and prev_cx is not None
        and prev_cy is not None
        and (f_proc[i] or 0) == (f_proc[i - 1] or 0)
        and (f_spray[i - 1] or 0) == 1
        and _is_on_wafer(prev_cx, prev_cy, wafer_radius_mm)
    )
    if cont and prev_pt is not None and prev_cx is not None and prev_cy is not None:
        a0 = float(f_ang[i - 1] or 0.0)
        a1 = float(f_ang[i] or 0.0)
        cx0 = float(prev_cx)
        cy0 = float(prev_cy)
        cx1 = float(cx)
        cy1 = float(cy)
        cur_prev = prev_pt
        for wx, wy in _substep_segment_wafer_points(cx0, cy0, a0, cx1, cy1, a1):
            cur_pt = to_px_wafer(wx, wy)
            seg_steps = max(
                1,
                math.ceil(
                    math.hypot(cur_pt[0] - cur_prev[0], cur_pt[1] - cur_prev[1])
                    / max(1.0, r_px * 0.5)
                ),
            )
            for s_idx in range(1, seg_steps + 1):
                su = s_idx / seg_steps
                ix = round(cur_prev[0] + (cur_pt[0] - cur_prev[0]) * su)
                iy = round(cur_prev[1] + (cur_pt[1] - cur_prev[1]) * su)
                _stamp_disk_numpy(covered, ix, iy, r_px, grid_size)
            cur_prev = cur_pt
        return True, cur_prev

    wx0, wy0 = _chamber_to_wafer(float(cx), float(cy), float(f_ang[i] or 0.0))
    cur_pt = to_px_wafer(wx0, wy0)
    _stamp_disk_numpy(covered, cur_pt[0], cur_pt[1], r_px, grid_size)
    return True, cur_pt


def compute_nozzle_coverage_series(
    f_proc: Sequence[int],
    f_spray: Sequence[int],
    f_ang: Sequence[float],
    f_cx: Sequence[float | None],
    f_cy: Sequence[float | None],
    *,
    wafer_radius_mm: float,
    nozzle_radius_mm: float,
    grid_size: int = 300,
    f_side_spray: Sequence[int] | None = None,
    f_scx: Sequence[float | None] | None = None,
    f_scy: Sequence[float | None] | None = None,
) -> list[float]:
    """Compute cumulative non-overlapping nozzle swept area (%) over the wafer disc."""
    n = len(f_proc)
    if n == 0:
        return []
    r_mm = float(wafer_radius_mm)
    if r_mm <= 0.0 or grid_size <= 1:
        return [0.0] * n

    coords = -r_mm + (np.arange(grid_size, dtype=np.float64) + 0.5) * (2.0 * r_mm / grid_size)
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    wafer_mask = (xx * xx + yy * yy) <= (r_mm * r_mm)
    wafer_px = int(np.count_nonzero(wafer_mask))
    if wafer_px <= 0:
        return [0.0] * n

    covered = np.zeros((grid_size, grid_size), dtype=np.uint8)
    span_px = float(grid_size - 1)
    inv_diam = 1.0 / (2.0 * r_mm)
    r_px = max(1, round(max(0.0, float(nozzle_radius_mm)) * inv_diam * span_px))

    cov_series: list[float] = []
    last_cov = 0.0
    prev_main_pt: tuple[int, int] | None = None
    prev_side_pt: tuple[int, int] | None = None

    for i in range(n):
        main_active, prev_main_pt = _stamp_nozzle_channel_frame(
            covered,
            i=i,
            f_proc=f_proc,
            f_spray=f_spray,
            f_ang=f_ang,
            f_cx=f_cx,
            f_cy=f_cy,
            wafer_radius_mm=r_mm,
            r_px=r_px,
            grid_size=grid_size,
            inv_diam=inv_diam,
            span_px=span_px,
            prev_pt=prev_main_pt,
        )
        side_active = False
        if f_side_spray is not None and f_scx is not None and f_scy is not None:
            side_active, prev_side_pt = _stamp_nozzle_channel_frame(
                covered,
                i=i,
                f_proc=f_proc,
                f_spray=f_side_spray,
                f_ang=f_ang,
                f_cx=f_scx,
                f_cy=f_scy,
                wafer_radius_mm=r_mm,
                r_px=r_px,
                grid_size=grid_size,
                inv_diam=inv_diam,
                span_px=span_px,
                prev_pt=prev_side_pt,
            )
        if main_active or side_active:
            covered_px = int(np.count_nonzero((covered > 0) & wafer_mask))
            last_cov = max(last_cov, min(100.0, max(0.0, 100.0 * covered_px / float(wafer_px))))
        cov_series.append(round(last_cov, 2))

    return cov_series


@dataclass(frozen=True)
class LivePreviewBundle:
    """Typed headless domain bundle for live recipe simulation, UI canvas, and MP4/PNG export."""

    recipe_name: str
    spin_dir: str
    total_duration_s: float
    wafer: dict[str, float]
    arms: tuple[dict[str, Any], ...]
    frames: dict[str, list[Any]]
    film: PreviewFilmData | None = None

    def with_film(self, film: PreviewFilmData | None) -> LivePreviewBundle:
        """Return a shallow copy with an attached PreviewFilmData instance."""
        return replace(self, film=film)

    def to_js_dict(self) -> dict[str, Any]:
        """Serialize to the JSON-ready dict expected by the HTML5 Canvas JS adapter."""
        return {
            "recipe_name": self.recipe_name,
            "spin_dir": self.spin_dir,
            "total_duration_s": self.total_duration_s,
            "wafer": dict(self.wafer),
            "arms": list(self.arms),
            "frames": self.frames,
            "film": self.film.to_dict() if self.film is not None else None,
        }


def build_live_preview_bundle(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    fps: float = 30.0,
    max_frames: int = 1800,
    include_film: bool = True,
    film_data: PreviewFilmData | dict[str, Any] | None = None,
    preview_grid_resolution: int = 64,
    environment: EnvironmentProperties | None = None,
) -> LivePreviewBundle:
    """Sample analytical kinematics timeline and optional film data into a LivePreviewBundle."""
    timeline = build_kinematics_timeline(recipe, machine, sim_config)
    total_dur = max(0.0, float(timeline.total_duration_s))

    running_intervals: dict[int, tuple[float, float, float]] = {}
    for iv in timeline.intervals:
        if iv.state == ArmState.RUNNING_PROCESS:
            running_intervals[iv.process_index] = (iv.t_start_s, iv.t_end_s, iv.duration_s)

    if total_dur <= 0.0:
        times = [0.0]
    else:
        dt = max(1.0 / max(1.0, float(fps)), total_dur / max(1, max_frames))
        times = []
        t_cur = 0.0
        while t_cur < total_dur - 1e-9:
            times.append(t_cur)
            t_cur += dt
        times.append(total_dur)

    f_t: list[float] = []
    f_proc: list[int] = []
    f_state: list[str] = []
    f_step: list[str] = []
    f_pt: list[float] = []
    f_pd: list[float] = []
    f_rpm: list[float] = []
    f_ang: list[float] = []
    f_arm: list[int] = []
    f_spray: list[int] = []
    f_main_spray: list[int] = []
    f_side_spray: list[int] = []
    f_flow: list[float] = []
    f_side_flow: list[float] = []
    f_evap: list[float] = []
    f_visc: list[float] = []
    f_dens: list[float] = []
    f_cx: list[float | None] = []
    f_cy: list[float | None] = []
    f_wx: list[float | None] = []
    f_wy: list[float | None] = []
    f_bx: list[float | None] = []
    f_by: list[float | None] = []
    f_scx: list[float | None] = []
    f_scy: list[float | None] = []
    f_swx: list[float | None] = []
    f_swy: list[float | None] = []

    eff_fluid_cache: dict[int, Any] = {}
    for t in times:
        st = timeline.sample(t)
        proc_dur = (
            float(recipe.processes[st.process_index].total_duration_s)
            if 0 <= st.process_index < len(recipe.processes)
            else 0.0
        )
        if st.state == ArmState.RUNNING_PROCESS and st.process_index in running_intervals:
            t0, _, _ = running_intervals[st.process_index]
            proc_elapsed = max(0.0, min(proc_dur, t - t0))
        else:
            proc_elapsed = 0.0

        f_t.append(round(float(t), 3))
        f_proc.append(st.process_index + 1)
        f_state.append(st.state.value)
        f_step.append(st.step_label or "")
        f_pt.append(round(float(proc_elapsed), 3))
        f_pd.append(round(float(proc_dur), 3))
        f_rpm.append(round(float(st.rpm), 2))
        f_ang.append(round(float(st.wafer_angle_rad), 4))
        f_arm.append(st.active_arm_id)
        f_spray.append(1 if st.is_spraying else 0)
        main_spr = (
            1
            if (st.is_spraying and st.flow_rate_ml_min > 0.0 and st.nozzle_pos_chamber_mm is not None)
            else 0
        )
        side_spr = (
            1
            if (
                st.is_spraying
                and st.side_flow_rate_ml_min > 0.0
                and st.side_nozzle_pos_chamber_mm is not None
            )
            else 0
        )
        f_main_spray.append(main_spr)
        f_side_spray.append(side_spr)
        f_flow.append(round(float(st.flow_rate_ml_min), 1))
        f_side_flow.append(round(float(st.side_flow_rate_ml_min), 1))
        if st.fluid is not None:
            fid = id(st.fluid)
            eff_fluid = eff_fluid_cache.get(fid)
            if eff_fluid is None:
                eff_fluid = st.fluid.effective_properties(environment)
                eff_fluid_cache[fid] = eff_fluid
            f_evap.append(round(float(eff_fluid.evaporation_rate_um_s), 3))
            f_visc.append(round(float(eff_fluid.viscosity_mpa_s), 3))
            f_dens.append(round(float(eff_fluid.density_kg_m3), 1))
        else:
            f_evap.append(0.0)
            f_visc.append(1.0)
            f_dens.append(998.0)

        if st.nozzle_pos_chamber_mm is not None:
            f_cx.append(round(float(st.nozzle_pos_chamber_mm[0]), 2))
            f_cy.append(round(float(st.nozzle_pos_chamber_mm[1]), 2))
        else:
            f_cx.append(None)
            f_cy.append(None)

        if st.nozzle_pos_wafer_mm is not None:
            f_wx.append(round(float(st.nozzle_pos_wafer_mm[0]), 2))
            f_wy.append(round(float(st.nozzle_pos_wafer_mm[1]), 2))
        else:
            f_wx.append(None)
            f_wy.append(None)

        active_arm_obj = machine.arms.get(st.active_arm_id)
        branch_pair: tuple[float, float] | NDArray[np.float64] | None = None
        if (
            active_arm_obj is not None
            and active_arm_obj.has_side_nozzle
            and st.nozzle_pos_chamber_mm is not None
        ):
            arm_angle = active_arm_obj.coords_to_angle_rad(st.nozzle_pos_chamber_mm)
            side_coords = active_arm_obj.side_nozzle_coords_mm(arm_angle)
            if side_coords is not None:
                branch_pair = side_coords[0]
        _append_optional_pair(f_bx, f_by, branch_pair)
        _append_optional_pair(f_scx, f_scy, st.side_nozzle_pos_chamber_mm)
        _append_optional_pair(f_swx, f_swy, st.side_nozzle_pos_wafer_mm)

    f_cov = compute_nozzle_coverage_series(
        f_proc,
        f_main_spray,
        f_ang,
        f_cx,
        f_cy,
        f_side_spray=f_side_spray,
        f_scx=f_scx,
        f_scy=f_scy,
        wafer_radius_mm=float(machine.wafer.radius_mm),
        nozzle_radius_mm=float(sim_config.nozzle_impact_radius_mm),
    )

    resolved_film: PreviewFilmData | None
    if isinstance(film_data, PreviewFilmData):
        resolved_film = film_data
    elif isinstance(film_data, dict):
        resolved_film = PreviewFilmData.from_dict(film_data)
    elif include_film:
        resolved_film = compute_live_preview_film_data(
            recipe,
            machine,
            sim_config,
            preview_grid_resolution=preview_grid_resolution,
            environment=environment,
        )
    else:
        resolved_film = None

    resolved_h_crit_um = (
        resolve_critical_dewetting_thickness_m(
            sim_config.to_si(), machine.wafer.to_si()
        )
        * 1.0e6
    )
    arms_payload: list[dict[str, Any]] = []
    for _, arm in sorted(machine.arms.items()):
        entry: dict[str, Any] = {
            "arm_id": arm.arm_id,
            "pivot_mm": [round(float(arm.pivot_mm[0]), 2), round(float(arm.pivot_mm[1]), 2)],
            "home_mm": [round(float(arm.home_mm[0]), 2), round(float(arm.home_mm[1]), 2)],
        }
        if arm.side_nozzle is not None:
            spec = arm.side_nozzle
            theta_home = arm.coords_to_angle_rad(arm.home_mm)
            home_coords = arm.side_nozzle_coords_mm(theta_home)
            if home_coords is not None:
                h_branch, h_side = home_coords
                entry["side_nozzle"] = {
                    "branch_dist_mm": round(float(spec.branch_dist_mm), 2),
                    "length_mm": round(float(spec.length_mm), 2),
                    "angle_offset_deg": round(float(spec.angle_offset_deg), 2),
                    "home_branch_mm": [round(float(h_branch[0]), 2), round(float(h_branch[1]), 2)],
                    "home_side_mm": [round(float(h_side[0]), 2), round(float(h_side[1]), 2)],
                }
        arms_payload.append(entry)

    return LivePreviewBundle(
        recipe_name=recipe.name,
        spin_dir=recipe.spin_dir,
        total_duration_s=round(total_dur, 4),
        wafer={
            "radius_mm": float(machine.wafer.radius_mm),
            "notch_depth_mm": float(machine.wafer.notch_depth_mm),
            "notch_half_width_mm": float(machine.wafer.notch_half_width_mm),
            "nozzle_impact_radius_mm": float(sim_config.nozzle_impact_radius_mm),
            "h_crit_um": round(float(resolved_h_crit_um), 4),
        },
        arms=tuple(arms_payload),
        frames={
            "t": f_t,
            "proc": f_proc,
            "state": f_state,
            "step": f_step,
            "pt": f_pt,
            "pd": f_pd,
            "rpm": f_rpm,
            "ang": f_ang,
            "arm": f_arm,
            "spray": f_spray,
            "main_spray": f_main_spray,
            "side_spray": f_side_spray,
            "flow": f_flow,
            "side_flow": f_side_flow,
            "evap": f_evap,
            "visc": f_visc,
            "dens": f_dens,
            "cx": f_cx,
            "cy": f_cy,
            "wx": f_wx,
            "wy": f_wy,
            "bx": f_bx,
            "by": f_by,
            "scx": f_scx,
            "scy": f_scy,
            "swx": f_swx,
            "swy": f_swy,
            "cov": f_cov,
        },
        film=resolved_film,
    )


def build_live_preview_payload(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
    *,
    fps: float = 30.0,
    max_frames: int = 1800,
    include_film: bool = True,
    film_data: PreviewFilmData | dict[str, Any] | None = None,
    preview_grid_resolution: int = 64,
    environment: EnvironmentProperties | None = None,
) -> dict[str, Any]:
    """Sample analytical kinematics timeline into a compact JSON-serializable payload."""
    return build_live_preview_bundle(
        recipe,
        machine,
        sim_config,
        fps=fps,
        max_frames=max_frames,
        include_film=include_film,
        film_data=film_data,
        preview_grid_resolution=preview_grid_resolution,
        environment=environment,
    ).to_js_dict()
