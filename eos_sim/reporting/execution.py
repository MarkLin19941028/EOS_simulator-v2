"""Unified headless execution orchestration for coupled physics and streaming video."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import build_kinematics_timeline
from eos_sim.core.models import EnvironmentProperties, MachineConfig, Recipe
from eos_sim.physics.film_solver import ExecutionMode
from eos_sim.physics.runner import (
    CoupledPhysicsModule,
    FilmKeyframe,
    SimulationResult,
    build_coupled_module,
    run_simulation,
)
from eos_sim.reporting.video_stream import (
    StreamingChargingVideoWriter,
    StreamingEtchingVideoWriter,
    StreamingFilmVideoWriter,
    StreamingPREVideoWriter,
)

_COUPLED_VIDEO_SPECS: tuple[tuple[str, type[Any], str], ...] = (
    ("etching", StreamingEtchingVideoWriter, "vmax_etch"),
    ("pre", StreamingPREVideoWriter, "vmax_dose"),
    ("charging", StreamingChargingVideoWriter, "vmax_abs_v"),
)


@dataclass(frozen=True)
class VideoOutputSpec:
    """Optional streaming MP4 output targets and color-scale bounds for a simulation run."""

    film_path: str | Path | None = None
    film_vmax_um: float = 100.0
    etching_path: str | Path | None = None
    etching_vmax: float | None = None
    pre_path: str | Path | None = None
    pre_vmax: float | None = None
    charging_path: str | Path | None = None
    charging_vmax_v: float | None = None
    frame_size: tuple[int, int] = (720, 720)


@dataclass(frozen=True)
class SimulationRunSpec:
    """Declarative specification for executing a simulation with optional coupled modules and MP4s."""

    recipe: Recipe
    machine_config: MachineConfig | None = None
    sim_config: SimConfig | None = None
    enabled_modules: tuple[str, ...] = ()
    extra_modules: tuple[CoupledPhysicsModule, ...] = ()
    video: VideoOutputSpec = field(default_factory=VideoOutputSpec)
    environment: EnvironmentProperties | None = None
    dt_macro_s: float | None = None
    initial_film_thickness_um: float = 0.0
    initial_freshness: float = 0.0
    record_keyframes: bool = True
    track_chemistry: bool = True
    progress_file_path: str | Path | None = None
    execution_mode: ExecutionMode = "auto"


def _coupled_video_target(
    video: VideoOutputSpec, name: str
) -> tuple[str | Path | None, float | None]:
    if name == "etching":
        return video.etching_path, video.etching_vmax
    if name == "pre":
        return video.pre_path, video.pre_vmax
    if name == "charging":
        return video.charging_path, video.charging_vmax_v
    raise ValueError(f"Unsupported coupled module name: {name!r}")


def execute_simulation(spec: SimulationRunSpec) -> SimulationResult:
    """Execute a SimulationRunSpec, managing coupled modules, streaming MP4s, and progress output."""
    machine = spec.machine_config if spec.machine_config is not None else MachineConfig.eos()
    cfg = spec.sim_config if spec.sim_config is not None else SimConfig()
    enabled_set = set(spec.enabled_modules)

    prog_path = Path(spec.progress_file_path) if spec.progress_file_path is not None else None
    total_duration_s = (
        max(1.0e-6, build_kinematics_timeline(spec.recipe, machine, cfg).total_duration_s)
        if prog_path is not None
        else 1.0
    )
    last_prog_write = 0.0

    with ExitStack() as stack:
        film_writer: StreamingFilmVideoWriter | None = None
        if spec.video.film_path is not None:
            film_writer = stack.enter_context(
                StreamingFilmVideoWriter(
                    spec.video.film_path,
                    fps=cfg.output_fps,
                    frame_size=spec.video.frame_size,
                    wafer_radius_mm=machine.wafer.radius_mm,
                    vmax_um=spec.video.film_vmax_um,
                )
            )

        modules: list[CoupledPhysicsModule] = []
        for mod_name, writer_cls, vmax_kwarg in _COUPLED_VIDEO_SPECS:
            vid_path, vid_vmax = _coupled_video_target(spec.video, mod_name)
            if mod_name not in enabled_set and vid_path is None:
                continue
            writer = None
            if vid_path is not None:
                writer = stack.enter_context(
                    writer_cls(
                        vid_path,
                        fps=cfg.output_fps,
                        frame_size=spec.video.frame_size,
                        wafer_radius_mm=machine.wafer.radius_mm,
                        **{vmax_kwarg: vid_vmax},
                    )
                )
            modules.append(
                build_coupled_module(
                    mod_name,
                    record_keyframes=spec.record_keyframes,
                    frame_callback=writer.on_frame if writer is not None else None,
                    frame_callback_fps=cfg.output_fps,
                )
            )
        modules.extend(spec.extra_modules)

        def _on_frame(kf: FilmKeyframe) -> None:
            nonlocal last_prog_write
            if film_writer is not None:
                film_writer.on_frame(kf)
            if prog_path is not None:
                now = time.monotonic()
                if now - last_prog_write >= 0.2 or kf.time_s >= total_duration_s - 1.0e-9:
                    frac = max(0.0, min(1.0, kf.time_s / total_duration_s))
                    prog_path.write_text(json.dumps({"progress": frac}), encoding="utf-8")
                    last_prog_write = now

        need_callback = (film_writer is not None) or (prog_path is not None)
        effective_track_chemistry = (
            spec.track_chemistry
            or "etching" in enabled_set
            or "pre" in enabled_set
            or spec.video.etching_path is not None
            or spec.video.pre_path is not None
        )
        return run_simulation(
            spec.recipe,
            machine,
            cfg,
            modules=modules or None,
            dt_macro_s=spec.dt_macro_s,
            initial_film_thickness_um=spec.initial_film_thickness_um,
            initial_freshness=spec.initial_freshness,
            frame_callback=_on_frame if need_callback else None,
            record_keyframes=spec.record_keyframes,
            track_chemistry=effective_track_chemistry,
            environment=spec.environment,
            execution_mode=spec.execution_mode,
        )
