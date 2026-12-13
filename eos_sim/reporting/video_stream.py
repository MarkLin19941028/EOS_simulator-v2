"""Constant-memory streaming MP4 video export using OpenCV VideoWriter."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig
from eos_sim.core.models import MachineConfig, Recipe
from eos_sim.physics.charging import ChargingKeyframe
from eos_sim.physics.etching import EtchingKeyframe
from eos_sim.physics.pre import PREKeyframe
from eos_sim.physics.runner import CoupledPhysicsModule, FilmKeyframe, SimulationResult

# 5-stop Viridis-like and Plasma-like RGB keyframes mapped to BGR for OpenCV
_VIRIDIS_STOPS_RGB = np.array(
    [
        [68, 1, 84],
        [59, 82, 139],
        [33, 145, 140],
        [94, 201, 98],
        [253, 231, 37],
    ],
    dtype=np.float64,
)
_PLASMA_STOPS_RGB = np.array(
    [
        [13, 8, 135],
        [126, 3, 168],
        [204, 71, 120],
        [248, 149, 64],
        [240, 249, 33],
    ],
    dtype=np.float64,
)
_RDBU_STOPS_RGB = np.array(
    [
        [33, 102, 172],
        [103, 169, 207],
        [247, 247, 247],
        [239, 138, 98],
        [178, 24, 43],
    ],
    dtype=np.float64,
)


def _build_bgr_lut(stops_rgb: NDArray[np.float64]) -> NDArray[np.uint8]:
    x_stops = np.linspace(0.0, 255.0, len(stops_rgb))
    x_out = np.arange(256, dtype=np.float64)
    r = np.interp(x_out, x_stops, stops_rgb[:, 0])
    g = np.interp(x_out, x_stops, stops_rgb[:, 1])
    b = np.interp(x_out, x_stops, stops_rgb[:, 2])
    return np.stack([b, g, r], axis=1).astype(np.uint8)


_VIRIDIS_BGR_LUT = _build_bgr_lut(_VIRIDIS_STOPS_RGB)
_PLASMA_BGR_LUT = _build_bgr_lut(_PLASMA_STOPS_RGB)
_RDBU_BGR_LUT = _build_bgr_lut(_RDBU_STOPS_RGB)
_BG_COLOR_BGR = (24, 28, 36)
_DRY_COLOR_BGR = (48, 52, 60)


class _BaseWaferVideoWriter:
    """Reusable constant-memory BGR canvas and MP4 VideoWriter for wafer frames."""

    def __init__(
        self,
        filepath: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (720, 720),
        wafer_radius_mm: float = 150.0,
    ) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if frame_size[0] <= 0 or frame_size[1] <= 0:
            raise ValueError(f"frame_size dimensions must be > 0, got {frame_size}")

        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.width, self.height = frame_size
        self.wafer_radius_mm = float(wafer_radius_mm)
        self.frames_written = 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        self._writer = cv2.VideoWriter(
            str(self.filepath),
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open cv2.VideoWriter for {self.filepath}")

        self._canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._margin = max(36, int(0.08 * min(self.width, self.height)))
        self._plot_size = min(self.width, self.height) - 2 * self._margin
        self._x0 = (self.width - self._plot_size) // 2
        self._y0 = (self.height - self._plot_size) // 2
        self._wafer_mask_px: NDArray[np.bool_] | None = None
        self._wafer_mask_grid_n: int | None = None

    def __enter__(self) -> _BaseWaferVideoWriter:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()

    def _ensure_wafer_mask_px(self, grid_n: int) -> NDArray[np.bool_]:
        if self._wafer_mask_px is not None and self._wafer_mask_grid_n == grid_n:
            return self._wafer_mask_px
        coords = -self.wafer_radius_mm + (np.arange(grid_n) + 0.5) * (
            2.0 * self.wafer_radius_mm / grid_n
        )
        xg, yg = np.meshgrid(coords, coords, indexing="xy")
        mask_grid = ((xg * xg + yg * yg) <= (self.wafer_radius_mm ** 2)).astype(np.uint8)
        resized = cv2.resize(
            np.flipud(mask_grid),
            (self._plot_size, self._plot_size),
            interpolation=cv2.INTER_NEAREST,
        )
        self._wafer_mask_px = resized > 0
        self._wafer_mask_grid_n = grid_n
        return self._wafer_mask_px

    def _mm_to_px(self, x_mm: float, y_mm: float) -> tuple[int, int]:
        scale = self._plot_size / (2.0 * self.wafer_radius_mm)
        px = round(self._x0 + (x_mm + self.wafer_radius_mm) * scale)
        py = round(self._y0 + (self.wafer_radius_mm - y_mm) * scale)
        return px, py

    def _render_scalar_tile(
        self,
        field_2d: NDArray[np.float32],
        vmax: float,
        lut: NDArray[np.uint8],
        *,
        vmin: float = 0.0,
    ) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        flipped = np.flipud(field_2d)
        span = max(1.0e-9, vmax - vmin)
        norm = np.clip((flipped - vmin) / span, 0.0, 1.0)
        indices = (norm * 255.0).astype(np.uint8)
        rgb_small = lut[indices]
        tile = np.asarray(
            cv2.resize(
                rgb_small,
                (self._plot_size, self._plot_size),
                interpolation=cv2.INTER_NEAREST,
            ),
            dtype=np.uint8,
        )
        wafer_px = self._ensure_wafer_mask_px(field_2d.shape[0])
        tile[~wafer_px] = _BG_COLOR_BGR
        return tile, wafer_px

    def _finalize_and_write(
        self,
        tile: NDArray[np.uint8],
        nozzle_pos_wafer_mm: tuple[float, float] | None,
        hud: str,
    ) -> None:
        self._canvas[
            self._y0 : self._y0 + self._plot_size,
            self._x0 : self._x0 + self._plot_size,
        ] = tile

        cx, cy = self._mm_to_px(0.0, 0.0)
        cv2.circle(
            self._canvas,
            (cx, cy),
            max(1, self._plot_size // 2),
            (180, 190, 205),
            1,
            cv2.LINE_AA,
        )

        if nozzle_pos_wafer_mm is not None:
            nx, ny = self._mm_to_px(*nozzle_pos_wafer_mm)
            cv2.circle(self._canvas, (nx, ny), 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(self._canvas, (nx, ny), 6, (0, 140, 255), 2, cv2.LINE_AA)

        cv2.putText(
            self._canvas,
            hud,
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        self._writer.write(self._canvas)
        self.frames_written += 1


class StreamingFilmVideoWriter(_BaseWaferVideoWriter):
    """Streams FilmKeyframe snapshots directly to MP4 without buffering frame history."""

    def __init__(
        self,
        filepath: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (720, 720),
        wafer_radius_mm: float = 150.0,
        vmax_um: float = 100.0,
    ) -> None:
        super().__init__(filepath, fps=fps, frame_size=frame_size, wafer_radius_mm=wafer_radius_mm)
        self.vmax_um = max(1.0e-3, float(vmax_um))

    def __enter__(self) -> StreamingFilmVideoWriter:
        return self

    def on_frame(self, keyframe: FilmKeyframe) -> None:
        """Render one FilmKeyframe into the reusable BGR canvas and write it to disk."""
        self._canvas[:, :] = _BG_COLOR_BGR
        tile, wafer_px = self._render_scalar_tile(
            keyframe.film_thickness_um, self.vmax_um, _VIRIDIS_BGR_LUT
        )

        wet = np.flipud(keyframe.wet_mask.astype(np.uint8))
        wet_px = (
            cv2.resize(
                wet,
                (self._plot_size, self._plot_size),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        tile[wafer_px & (~wet_px)] = _DRY_COLOR_BGR

        # Highlight Dry-out Front boundary in red
        dry_px = (wafer_px & (~wet_px)).astype(np.uint8)
        dilated_dry = cv2.dilate(dry_px, np.ones((3, 3), dtype=np.uint8)) > 0
        front_px = wet_px & dilated_dry
        tile[front_px] = (40, 40, 235)

        hud = (
            f"t={keyframe.time_s:5.2f}s | {keyframe.rpm:5.0f} RPM | "
            f"Wet={keyframe.wet_coverage_pct:5.1f}% | Front={keyframe.dry_out_front_radius_mm:5.1f}mm"
        )
        self._finalize_and_write(tile, keyframe.nozzle_pos_wafer_mm, hud)


class StreamingEtchingVideoWriter(_BaseWaferVideoWriter):
    """Streams EtchingKeyframe snapshots directly to MP4 without buffering frame history."""

    def __init__(
        self,
        filepath: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (720, 720),
        wafer_radius_mm: float = 150.0,
        vmax_etch: float | None = None,
    ) -> None:
        super().__init__(filepath, fps=fps, frame_size=frame_size, wafer_radius_mm=wafer_radius_mm)
        self._fixed_vmax = float(vmax_etch) if vmax_etch is not None else None
        self._running_vmax = 1.0e-6

    def __enter__(self) -> StreamingEtchingVideoWriter:
        return self

    def on_frame(self, keyframe: EtchingKeyframe) -> None:
        """Render one EtchingKeyframe into the reusable BGR canvas and write it to disk."""
        self._canvas[:, :] = _BG_COLOR_BGR
        frame_max = float(np.max(keyframe.etch_amount)) if keyframe.etch_amount.size > 0 else 0.0
        if self._fixed_vmax is not None:
            vmax = max(1.0e-9, self._fixed_vmax)
        else:
            self._running_vmax = max(self._running_vmax, frame_max)
            vmax = self._running_vmax

        tile, _ = self._render_scalar_tile(keyframe.etch_amount, vmax, _PLASMA_BGR_LUT)
        hud = (
            f"t={keyframe.time_s:5.2f}s | {keyframe.rpm:5.0f} RPM | "
            f"Mean={keyframe.mean_etch_amount:.3g} | Max={frame_max:.3g}"
        )
        self._finalize_and_write(tile, keyframe.nozzle_pos_wafer_mm, hud)


class StreamingPREVideoWriter(_BaseWaferVideoWriter):
    """Streams PREKeyframe dose and remaining defect snapshots directly to MP4."""

    def __init__(
        self,
        filepath: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (720, 720),
        wafer_radius_mm: float = 150.0,
        vmax_dose: float | None = None,
    ) -> None:
        super().__init__(filepath, fps=fps, frame_size=frame_size, wafer_radius_mm=wafer_radius_mm)
        self._fixed_vmax = float(vmax_dose) if vmax_dose is not None else None
        self._running_vmax = 1.0e-6

    def __enter__(self) -> StreamingPREVideoWriter:
        return self

    def on_frame(self, keyframe: PREKeyframe) -> None:
        """Render one PREKeyframe into the reusable BGR canvas and write it to disk."""
        self._canvas[:, :] = _BG_COLOR_BGR
        frame_max = float(np.max(keyframe.cleaning_dose)) if keyframe.cleaning_dose.size > 0 else 0.0
        if self._fixed_vmax is not None:
            vmax = max(1.0e-9, self._fixed_vmax)
        else:
            self._running_vmax = max(self._running_vmax, frame_max)
            vmax = self._running_vmax

        tile, _ = self._render_scalar_tile(keyframe.cleaning_dose, vmax, _VIRIDIS_BGR_LUT)

        states = keyframe.defect_state
        xs = keyframe.defect_x_mm
        ys = keyframe.defect_y_mm
        rem_idx = np.nonzero(states < 2)[0]
        for idx in rem_idx:
            cx_px, cy_px = self._mm_to_px(float(xs[idx]), float(ys[idx]))
            px = cx_px - self._x0
            py = cy_px - self._y0
            if 0 <= px < self._plot_size and 0 <= py < self._plot_size:
                color = (40, 40, 235) if int(states[idx]) == 0 else (255, 212, 0)
                cv2.circle(tile, (px, py), 2, color, -1, cv2.LINE_AA)

        rem_count = int(np.count_nonzero(states < 2))
        hud = (
            f"t={keyframe.time_s:5.2f}s | {keyframe.rpm:5.0f} RPM | "
            f"PRE={keyframe.pre_pct:5.1f}% | Rem={rem_count}"
        )
        self._finalize_and_write(tile, keyframe.nozzle_pos_wafer_mm, hud)


class StreamingChargingVideoWriter(_BaseWaferVideoWriter):
    """Streams signed KPFM Surface Potential keyframes directly to MP4."""

    def __init__(
        self,
        filepath: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (720, 720),
        wafer_radius_mm: float = 150.0,
        vmax_abs_v: float | None = None,
    ) -> None:
        super().__init__(filepath, fps=fps, frame_size=frame_size, wafer_radius_mm=wafer_radius_mm)
        self._fixed_vmax = float(vmax_abs_v) if vmax_abs_v is not None else None
        self._running_vmax = 1.0e-3

    def __enter__(self) -> StreamingChargingVideoWriter:
        return self

    def on_frame(self, keyframe: ChargingKeyframe) -> None:
        """Render one ChargingKeyframe into the reusable BGR canvas and write it to disk."""
        self._canvas[:, :] = _BG_COLOR_BGR
        if self._fixed_vmax is not None:
            vmax = max(1.0e-6, self._fixed_vmax)
        else:
            self._running_vmax = max(self._running_vmax, keyframe.max_abs_potential_v)
            vmax = self._running_vmax

        tile, _ = self._render_scalar_tile(
            keyframe.surface_potential_v, vmax, _RDBU_BGR_LUT, vmin=-vmax
        )

        hud = (
            f"t={keyframe.time_s:5.2f}s | {keyframe.rpm:5.0f} RPM | "
            f"Mean={keyframe.mean_potential_v:+.2g}V | Max|V|={keyframe.max_abs_potential_v:.2g}V"
        )
        self._finalize_and_write(tile, keyframe.nozzle_pos_wafer_mm, hud)


def export_simulation_video(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    modules: Sequence[CoupledPhysicsModule] | None = None,
    *,
    frame_size: tuple[int, int] = (720, 720),
    vmax_um: float = 100.0,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
) -> tuple[SimulationResult, Path]:
    """Run simulation while streaming each frame directly to MP4 (constant memory)."""
    from eos_sim.reporting.execution import SimulationRunSpec, VideoOutputSpec, execute_simulation

    out_path = Path(filepath)
    result = execute_simulation(
        SimulationRunSpec(
            recipe=recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            extra_modules=tuple(modules) if modules else (),
            video=VideoOutputSpec(
                film_path=out_path,
                film_vmax_um=vmax_um,
                frame_size=frame_size,
            ),
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            record_keyframes=False,
        )
    )
    return result, out_path


def export_etching_video(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    *,
    frame_size: tuple[int, int] = (720, 720),
    vmax_etch: float | None = None,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
) -> tuple[SimulationResult, Path]:
    """Run simulation with EtchingModule while streaming Etching frames directly to MP4."""
    from eos_sim.reporting.execution import SimulationRunSpec, VideoOutputSpec, execute_simulation

    out_path = Path(filepath)
    result = execute_simulation(
        SimulationRunSpec(
            recipe=recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            enabled_modules=("etching",),
            video=VideoOutputSpec(
                etching_path=out_path,
                etching_vmax=vmax_etch,
                frame_size=frame_size,
            ),
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            record_keyframes=False,
        )
    )
    return result, out_path


def export_pre_video(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    *,
    frame_size: tuple[int, int] = (720, 720),
    vmax_dose: float | None = None,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
) -> tuple[SimulationResult, Path]:
    """Run simulation with PREModule while streaming Defect Map frames directly to MP4."""
    from eos_sim.reporting.execution import SimulationRunSpec, VideoOutputSpec, execute_simulation

    out_path = Path(filepath)
    result = execute_simulation(
        SimulationRunSpec(
            recipe=recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            enabled_modules=("pre",),
            video=VideoOutputSpec(
                pre_path=out_path,
                pre_vmax=vmax_dose,
                frame_size=frame_size,
            ),
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            record_keyframes=False,
        )
    )
    return result, out_path


def export_charging_video(
    filepath: str | Path,
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    *,
    frame_size: tuple[int, int] = (720, 720),
    vmax_abs_v: float | None = None,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
) -> tuple[SimulationResult, Path]:
    """Run simulation with ChargingModule while streaming KPFM frames directly to MP4."""
    from eos_sim.reporting.execution import SimulationRunSpec, VideoOutputSpec, execute_simulation

    out_path = Path(filepath)
    result = execute_simulation(
        SimulationRunSpec(
            recipe=recipe,
            machine_config=machine_config,
            sim_config=sim_config,
            enabled_modules=("charging",),
            video=VideoOutputSpec(
                charging_path=out_path,
                charging_vmax_v=vmax_abs_v,
                frame_size=frame_size,
            ),
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            record_keyframes=False,
        )
    )
    return result, out_path


def write_keyframes_to_mp4(
    filepath: str | Path,
    keyframes: Iterable[FilmKeyframe],
    *,
    wafer_radius_mm: float = 150.0,
    fps: float = 10.0,
    frame_size: tuple[int, int] = (720, 720),
    vmax_um: float = 100.0,
) -> Path:
    """Write an existing sequence of FilmKeyframes to an MP4 file."""
    out_path = Path(filepath)
    with StreamingFilmVideoWriter(
        out_path,
        fps=fps,
        frame_size=frame_size,
        wafer_radius_mm=wafer_radius_mm,
        vmax_um=vmax_um,
    ) as writer:
        for kf in keyframes:
            writer.on_frame(kf)
    return out_path


def write_etching_keyframes_to_mp4(
    filepath: str | Path,
    keyframes: Iterable[EtchingKeyframe],
    *,
    wafer_radius_mm: float = 150.0,
    fps: float = 10.0,
    frame_size: tuple[int, int] = (720, 720),
    vmax_etch: float | None = None,
) -> Path:
    """Write an existing sequence of EtchingKeyframes to an MP4 file."""
    kf_list = list(keyframes)
    resolved_vmax = vmax_etch
    if resolved_vmax is None and kf_list:
        resolved_vmax = max(1.0e-6, max(float(np.max(k.etch_amount)) for k in kf_list))
    out_path = Path(filepath)
    with StreamingEtchingVideoWriter(
        out_path,
        fps=fps,
        frame_size=frame_size,
        wafer_radius_mm=wafer_radius_mm,
        vmax_etch=resolved_vmax,
    ) as writer:
        for kf in kf_list:
            writer.on_frame(kf)
    return out_path
