"""Top-level headless simulation entry point for the 2D continuum thin-film solver."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig, SimConfigSI
from eos_sim.core.kinematics import (
    KinematicsState,
    KinematicsTimeline,
    build_kinematics_timeline,
    recommended_kinematic_substeps,
)
from eos_sim.core.models import (
    EnvironmentProperties,
    EnvironmentPropertiesSI,
    FluidProperties,
    FluidPropertiesSI,
    MachineConfig,
    MachineConfigSI,
    Recipe,
    WaferGeometry,
    WaferGeometrySI,
    resolve_physics_context,
)
from eos_sim.core.units import m3_to_ml, m_to_mm, m_to_um, um_to_m
from eos_sim.physics.film_solver import (
    ContinuumFilmSolver,
    ExecutionMode,
    FilmSolverState,
    resolve_edge_exclusion_mm,
    resolve_nozzle_footprint_m,
)
from eos_sim.physics.radial import (
    RadialProfile,
    WaferGrid,
    build_wafer_grid,
    compute_radial_profile,
)

_KINEMATIC_SUBSTEP_MAX_DT_S = 0.005
_KINEMATIC_SUBSTEP_MAX_DTHETA_RAD = 0.08
_MAX_KINEMATIC_SUBSTEPS = 128


class CoupledPhysicsModule(Protocol):
    """Protocol for downstream physics modules (Etching, PRE, Charging) in Issues 05-07."""

    name: str

    def on_step(
        self,
        dt_s: float,
        film_state: FilmSolverState,
        kin_state: KinematicsState,
        grid: WaferGrid,
        sim_config_si: SimConfigSI,
    ) -> None: ...

    def finalize(self, grid: WaferGrid, sim_config_si: SimConfigSI) -> Any: ...


@runtime_checkable
class ContextAwarePhysicsModule(CoupledPhysicsModule, Protocol):
    """Optional extension: modules that need Wafer/Tool/Environment SI context before stepping."""

    def configure_context(
        self,
        *,
        wafer_si: WaferGeometrySI | None = None,
        machine_si: MachineConfigSI | None = None,
        environment_si: EnvironmentPropertiesSI | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class MassBalanceSummary:
    """Global liquid volume accounting across the full simulation (mL)."""

    initial_volume_ml: float
    injected_volume_ml: float
    spun_off_volume_ml: float
    evaporated_volume_ml: float
    remaining_volume_ml: float
    relative_error: float


@dataclass(frozen=True)
class FilmKeyframe:
    """Lightweight snapshot for interactive Time Scrubber and streaming video frames."""

    time_s: float
    process_index: int
    active_arm_id: int
    rpm: float
    wafer_angle_rad: float
    nozzle_pos_chamber_mm: tuple[float, float] | None
    nozzle_pos_wafer_mm: tuple[float, float] | None
    film_thickness_um: NDArray[np.float32]
    wet_mask: NDArray[np.bool_]
    wet_coverage_pct: float
    dry_out_front_radius_mm: float
    side_nozzle_pos_chamber_mm: tuple[float, float] | None = None
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None
    flow_rate_ml_min: float = 0.0
    side_flow_rate_ml_min: float = 0.0


@dataclass(frozen=True)
class TimeSeriesDiagnostics:
    """Scalar time-series diagnostics recorded over the recipe duration."""

    time_s: NDArray[np.float64]
    rpm: NDArray[np.float64]
    wet_coverage_pct: NDArray[np.float64]
    dry_out_front_radius_mm: NDArray[np.float64]
    mean_thickness_um: NDArray[np.float64]
    dry_out_time_s: float | None
    dry_out_timestamp_s: float | None


@dataclass(frozen=True)
class SimulationResult:
    """Complete headless output from run_simulation."""

    recipe_name: str
    total_duration_s: float
    grid: WaferGrid
    final_film_thickness_um: NDArray[np.float64]
    final_wall_shear_pa: NDArray[np.float64]
    final_velocity_mag_m_s: NDArray[np.float64]
    final_chemical_freshness: NDArray[np.float64]
    final_wet_mask: NDArray[np.bool_]
    final_dry_out_front_mask: NDArray[np.bool_]
    final_wet_coverage_pct: float
    radial_film_thickness_um: RadialProfile
    radial_wall_shear_pa: RadialProfile
    radial_chemical_freshness: RadialProfile
    time_series: TimeSeriesDiagnostics
    keyframes: tuple[FilmKeyframe, ...]
    mass_balance: MassBalanceSummary
    substeps_taken: int
    module_outputs: dict[str, Any] = field(default_factory=dict)
    edge_exclusion_mm: float = WaferGeometry().edge_exclusion_mm


class _DryOutTracker:
    """Sub-step-accurate tracker for Wet/Dry transitions and Dry-out Time."""

    def __init__(
        self,
        dry_out_threshold_pct: float,
        initial_wet_pct: float,
        initial_kin: KinematicsState,
    ) -> None:
        self.threshold = dry_out_threshold_pct
        self.was_wet = initial_wet_pct > dry_out_threshold_pct
        self.prev_flowing = (initial_kin.flow_rate_m3_s + initial_kin.side_flow_rate_m3_s) > 0.0
        self.spin_dry_start_s: float | None = (
            0.0 if (self.was_wet and not self.prev_flowing and initial_kin.active_arm_id == 0) else None
        )
        self.dry_out_timestamp_s: float | None = None
        self.dry_out_time_s: float | None = None

    def update(self, t_s: float, kin_state: KinematicsState, wet_pct: float) -> None:
        is_flowing = (kin_state.flow_rate_m3_s + kin_state.side_flow_rate_m3_s) > 0.0
        is_wet = wet_pct > self.threshold

        if is_wet:
            self.was_wet = True
            self.dry_out_timestamp_s = None
            self.dry_out_time_s = None

        if self.prev_flowing and not is_flowing:
            self.spin_dry_start_s = t_s
            self.dry_out_timestamp_s = None
            self.dry_out_time_s = None
        elif not is_flowing and kin_state.active_arm_id == 0 and self.spin_dry_start_s is None and self.was_wet:
            self.spin_dry_start_s = t_s

        self.prev_flowing = is_flowing

        if self.was_wet and not is_flowing and not is_wet and self.dry_out_timestamp_s is None:
            self.dry_out_timestamp_s = t_s
            base_t = self.spin_dry_start_s if self.spin_dry_start_s is not None else 0.0
            self.dry_out_time_s = max(0.0, t_s - base_t)


def compute_dry_out_front(
    wet_mask: NDArray[np.bool_], grid: WaferGrid
) -> tuple[NDArray[np.bool_], float]:
    """Identify wet cells bordering dry wafer cells and compute mean front radius (mm)."""
    dry_wafer = grid.wafer_mask & (~wet_mask)
    if not np.any(wet_mask):
        return np.zeros_like(wet_mask), 0.0
    if not np.any(dry_wafer):
        return np.zeros_like(wet_mask), m_to_mm(grid.wafer_radius_m)

    adj_dry = np.zeros_like(wet_mask)
    adj_dry[:, :-1] |= dry_wafer[:, 1:]
    adj_dry[:, 1:] |= dry_wafer[:, :-1]
    adj_dry[:-1, :] |= dry_wafer[1:, :]
    adj_dry[1:, :] |= dry_wafer[:-1, :]

    front_mask = wet_mask & adj_dry
    if not np.any(front_mask):
        return front_mask, float(np.max(grid.r_m[wet_mask]) * m_to_mm(1.0))
    front_radius_mm = float(np.mean(grid.r_m[front_mask]) * m_to_mm(1.0))
    return front_mask, front_radius_mm


def _to_point_tuple(vec: NDArray[np.float64] | None) -> tuple[float, float] | None:
    if vec is None:
        return None
    return (float(vec[0]), float(vec[1]))


def _make_keyframe(
    kin_state: KinematicsState,
    film_state: FilmSolverState,
    front_radius_mm: float,
) -> FilmKeyframe:
    return FilmKeyframe(
        time_s=kin_state.time_s,
        process_index=kin_state.process_index,
        active_arm_id=kin_state.active_arm_id,
        rpm=kin_state.rpm,
        wafer_angle_rad=kin_state.wafer_angle_rad,
        nozzle_pos_chamber_mm=_to_point_tuple(kin_state.nozzle_pos_chamber_mm),
        nozzle_pos_wafer_mm=_to_point_tuple(kin_state.nozzle_pos_wafer_mm),
        film_thickness_um=(film_state.h_m * m_to_um(1.0)).astype(np.float32),
        wet_mask=film_state.wet_mask.copy(),
        wet_coverage_pct=film_state.wet_coverage_pct,
        dry_out_front_radius_mm=front_radius_mm,
        side_nozzle_pos_chamber_mm=_to_point_tuple(kin_state.side_nozzle_pos_chamber_mm),
        side_nozzle_pos_wafer_mm=_to_point_tuple(kin_state.side_nozzle_pos_wafer_mm),
        flow_rate_ml_min=float(kin_state.flow_rate_ml_min),
        side_flow_rate_ml_min=float(kin_state.side_flow_rate_ml_min),
    )


def _mean_wafer_thickness_um(film_state: FilmSolverState, grid: WaferGrid) -> float:
    if grid.n_wafer_cells == 0:
        return 0.0
    return float(np.mean(film_state.h_m[grid.wafer_mask]) * m_to_um(1.0))


class FluidSICache:
    """Memoizes FluidProperties -> FluidPropertiesSI conversions across simulation steps."""

    def __init__(self, default_fluid: FluidProperties | None = None) -> None:
        base_fluid = default_fluid if default_fluid is not None else FluidProperties.diw()
        self.default_fluid_si = base_fluid.to_si()
        self._cache: dict[tuple[Any, ...], FluidPropertiesSI] = {}

    def get(self, kin_state: KinematicsState) -> FluidPropertiesSI:
        """Return the SI fluid properties for a kinematic state, caching by property key."""
        if kin_state.fluid is None:
            return self.default_fluid_si
        key = kin_state.fluid.cache_key()
        cached = self._cache.get(key)
        if cached is None:
            cached = kin_state.fluid.to_si()
            self._cache[key] = cached
        return cached


def build_coupled_module(
    name: str,
    *,
    record_keyframes: bool = True,
    frame_callback: Callable[[Any], None] | None = None,
    frame_callback_fps: float | None = None,
    wafer_si: WaferGeometrySI | None = None,
    machine_si: MachineConfigSI | None = None,
    environment_si: EnvironmentPropertiesSI | None = None,
) -> CoupledPhysicsModule:
    """Instantiate a registered CoupledPhysicsModule ('etching', 'pre', or 'charging') by name."""
    if name == "etching":
        from eos_sim.physics.etching import EtchingModule

        return EtchingModule(
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
            wafer_si=wafer_si,
            machine_si=machine_si,
        )
    if name == "pre":
        from eos_sim.physics.pre import PREModule

        return PREModule(
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
            wafer_si=wafer_si,
            machine_si=machine_si,
        )
    if name == "charging":
        from eos_sim.physics.charging import ChargingModule

        return ChargingModule(
            record_keyframes=record_keyframes,
            frame_callback=frame_callback,
            frame_callback_fps=frame_callback_fps,
            wafer_si=wafer_si,
            machine_si=machine_si,
            environment_si=environment_si,
        )
    raise ValueError(f"Unsupported coupled physics module: {name!r}")


def step_film_interval(
    solver: ContinuumFilmSolver,
    timeline: KinematicsTimeline,
    fluid_cache: FluidSICache,
    t_start_s: float,
    dt_seg_s: float,
    *,
    sigma_m: float,
    max_dt_s: float = _KINEMATIC_SUBSTEP_MAX_DT_S,
    max_dtheta_rad: float = _KINEMATIC_SUBSTEP_MAX_DTHETA_RAD,
    max_substeps: int = _MAX_KINEMATIC_SUBSTEPS,
    track_chemistry: bool = True,
    update_derived: bool = True,
    cancel_event: threading.Event | None = None,
    on_substep: Callable[[float, float, FilmSolverState, KinematicsState], None] | None = None,
) -> KinematicsState | None:
    """Advance ContinuumFilmSolver over [t_start_s, t_start_s + dt_seg_s] with adaptive kinematic substepping."""
    if dt_seg_s <= 0.0:
        return timeline.sample(t_start_s)
    n_kin = recommended_kinematic_substeps(
        timeline,
        t_start_s,
        dt_seg_s,
        max_dt_s=max_dt_s,
        sigma_m=sigma_m,
        max_dtheta_rad=max_dtheta_rad,
        max_substeps=max_substeps,
    )
    sub_dt = dt_seg_s / float(n_kin)
    sub_states = timeline.sample_substeps(t_start_s, dt_seg_s, n_kin)
    for idx_sub, st in enumerate(sub_states):
        if cancel_event is not None and cancel_event.is_set():
            return None
        solver.step(
            dt_s=sub_dt,
            omega_rad_s=st.omega_rad_s,
            fluid_si=fluid_cache.get(st),
            flow_rate_m3_s=st.flow_rate_m3_s,
            nozzle_pos_wafer_m=st.nozzle_pos_wafer_m,
            side_flow_rate_m3_s=st.side_flow_rate_m3_s,
            side_nozzle_pos_wafer_m=st.side_nozzle_pos_wafer_m,
            track_chemistry=track_chemistry,
            update_derived=update_derived,
        )
        if on_substep is not None:
            on_substep(t_start_s + (idx_sub + 1) * sub_dt, sub_dt, solver.state(), st)
    return sub_states[-1]


def run_simulation(
    recipe: Recipe,
    machine_config: MachineConfig | None = None,
    sim_config: SimConfig | None = None,
    modules: Sequence[CoupledPhysicsModule] | None = None,
    *,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
    dt_macro_s: float | None = None,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
    frame_callback: Callable[[FilmKeyframe], None] | None = None,
    record_keyframes: bool = True,
    track_chemistry: bool = True,
    execution_mode: ExecutionMode = "auto",
) -> SimulationResult:
    """Execute a full headless 2D continuum thin-film simulation for a Recipe."""
    base_machine = machine_config if machine_config is not None else MachineConfig.eos()
    machine, env = resolve_physics_context(base_machine, wafer, environment)
    cfg = sim_config if sim_config is not None else SimConfig()
    cfg_si = cfg.to_si()
    machine_si = machine.to_si()
    wafer_si = machine_si.wafer
    env_si = env.to_si()

    if modules:
        for mod in modules:
            if isinstance(mod, ContextAwarePhysicsModule):
                mod.configure_context(
                    wafer_si=wafer_si, machine_si=machine_si, environment_si=env_si
                )

    macro_dt = (1.0 / cfg.output_fps) if dt_macro_s is None else float(dt_macro_s)
    if macro_dt <= 0.0:
        raise ValueError(f"dt_macro_s must be > 0, got {macro_dt}")

    grid = build_wafer_grid(
        resolution=cfg_si.grid_resolution,
        wafer_radius_m=wafer_si.radius_m,
    )
    timeline = build_kinematics_timeline(recipe, machine, cfg)
    solver = ContinuumFilmSolver(
        grid=grid,
        sim_config_si=cfg_si,
        initial_thickness_m=um_to_m(initial_film_thickness_um),
        initial_freshness=initial_freshness,
        wafer_si=wafer_si,
        environment_si=env_si,
        machine_si=machine_si,
        execution_mode=execution_mode,
    )

    fluid_cache = FluidSICache()

    total_t = timeline.total_duration_s
    kin_0 = timeline.sample(0.0)
    solver.update_derived_fields(omega_rad_s=kin_0.omega_rad_s, fluid_si=fluid_cache.get(kin_0))
    film_0 = solver.state()
    _, front_r_0 = compute_dry_out_front(film_0.wet_mask, grid)

    keyframes: list[FilmKeyframe] = []
    keyframe_interval = 1.0 / cfg.keyframe_fps
    next_keyframe_t = 0.0

    if record_keyframes or frame_callback is not None:
        kf_0 = _make_keyframe(kin_0, film_0, front_r_0)
        if record_keyframes:
            keyframes.append(kf_0)
            next_keyframe_t = keyframe_interval
        if frame_callback is not None:
            frame_callback(kf_0)

    ts_time: list[float] = [0.0]
    ts_rpm: list[float] = [kin_0.rpm]
    ts_wet_pct: list[float] = [film_0.wet_coverage_pct]
    ts_front_r: list[float] = [front_r_0]
    ts_mean_um: list[float] = [_mean_wafer_thickness_um(film_0, grid)]
    next_log_t = cfg.report_log_interval_s

    dry_tracker = _DryOutTracker(cfg.dry_out_threshold_pct, film_0.wet_coverage_pct, kin_0)
    effective_track_chemistry = (
        track_chemistry
        or any(getattr(m, "name", "") in ("etching", "pre") for m in (modules or ()))
    )

    def _handle_substep(
        sub_t_end: float,
        sub_dt_s: float,
        film_sub: FilmSolverState,
        kin_sub: KinematicsState,
    ) -> None:
        dry_tracker.update(sub_t_end, kin_sub, film_sub.wet_coverage_pct)
        if modules:
            for mod in modules:
                mod.on_step(sub_dt_s, film_sub, kin_sub, grid, cfg_si)

    sigma_m = resolve_nozzle_footprint_m(cfg_si.nozzle_impact_radius_m, machine_si)
    t_cursor = 0.0
    while t_cursor < total_t - 1.0e-12:
        step_dt = min(macro_dt, total_t - t_cursor)
        kin_cur = step_film_interval(
            solver,
            timeline,
            fluid_cache,
            t_cursor,
            step_dt,
            sigma_m=sigma_m,
            max_dt_s=_KINEMATIC_SUBSTEP_MAX_DT_S,
            max_dtheta_rad=_KINEMATIC_SUBSTEP_MAX_DTHETA_RAD,
            max_substeps=_MAX_KINEMATIC_SUBSTEPS,
            track_chemistry=effective_track_chemistry,
            update_derived=True,
            on_substep=_handle_substep,
        )
        assert kin_cur is not None

        t_cursor += step_dt
        film_cur = solver.state()

        is_final_step = t_cursor >= total_t - 1.0e-12
        need_log = t_cursor + 1.0e-12 >= next_log_t or is_final_step
        need_kf = record_keyframes and (t_cursor + 1.0e-12 >= next_keyframe_t or is_final_step)

        if need_log or need_kf or frame_callback is not None:
            _, front_r_cur = compute_dry_out_front(film_cur.wet_mask, grid)
            if need_log:
                ts_time.append(t_cursor)
                ts_rpm.append(kin_cur.rpm)
                ts_wet_pct.append(film_cur.wet_coverage_pct)
                ts_front_r.append(front_r_cur)
                ts_mean_um.append(_mean_wafer_thickness_um(film_cur, grid))
                while next_log_t <= t_cursor + 1.0e-12:
                    next_log_t += cfg.report_log_interval_s

            if need_kf or frame_callback is not None:
                kf = _make_keyframe(kin_cur, film_cur, front_r_cur)
                if frame_callback is not None:
                    frame_callback(kf)
                if need_kf:
                    keyframes.append(kf)
                    while next_keyframe_t <= t_cursor + 1.0e-12:
                        next_keyframe_t += keyframe_interval

    final_state = solver.state()
    final_front_mask, _ = compute_dry_out_front(final_state.wet_mask, grid)
    final_h_um = final_state.h_m * m_to_um(1.0)
    final_vel_mag = np.hypot(final_state.ux_m_s, final_state.uy_m_s)

    eff_edge_exclusion_mm = resolve_edge_exclusion_mm(wafer_si)
    radial_h = compute_radial_profile(
        final_h_um,
        grid,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=eff_edge_exclusion_mm,
    )
    radial_tau = compute_radial_profile(
        final_state.tau_w_pa,
        grid,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=eff_edge_exclusion_mm,
    )
    radial_c = compute_radial_profile(
        final_state.c,
        grid,
        interval_mm=cfg.report_interval_mm,
        edge_exclusion_mm=eff_edge_exclusion_mm,
    )

    total_in = solver.initial_volume_m3 + solver.injected_volume_m3
    expected_rem = total_in - solver.spun_off_volume_m3 - solver.evaporated_volume_m3
    rel_err = (
        abs(expected_rem - solver.remaining_volume_m3) / total_in
        if total_in > 0.0
        else 0.0
    )
    mass_balance = MassBalanceSummary(
        initial_volume_ml=m3_to_ml(solver.initial_volume_m3),
        injected_volume_ml=m3_to_ml(solver.injected_volume_m3),
        spun_off_volume_ml=m3_to_ml(solver.spun_off_volume_m3),
        evaporated_volume_ml=m3_to_ml(solver.evaporated_volume_m3),
        remaining_volume_ml=m3_to_ml(solver.remaining_volume_m3),
        relative_error=rel_err,
    )

    module_outputs: dict[str, Any] = {}
    if modules:
        for mod in modules:
            module_outputs[mod.name] = mod.finalize(grid, cfg_si)

    return SimulationResult(
        recipe_name=recipe.name,
        total_duration_s=total_t,
        grid=grid,
        final_film_thickness_um=final_h_um.copy(),
        final_wall_shear_pa=final_state.tau_w_pa.copy(),
        final_velocity_mag_m_s=final_vel_mag,
        final_chemical_freshness=final_state.c.copy(),
        final_wet_mask=final_state.wet_mask.copy(),
        final_dry_out_front_mask=final_front_mask,
        final_wet_coverage_pct=final_state.wet_coverage_pct,
        radial_film_thickness_um=radial_h,
        radial_wall_shear_pa=radial_tau,
        radial_chemical_freshness=radial_c,
        time_series=TimeSeriesDiagnostics(
            time_s=np.asarray(ts_time, dtype=np.float64),
            rpm=np.asarray(ts_rpm, dtype=np.float64),
            wet_coverage_pct=np.asarray(ts_wet_pct, dtype=np.float64),
            dry_out_front_radius_mm=np.asarray(ts_front_r, dtype=np.float64),
            mean_thickness_um=np.asarray(ts_mean_um, dtype=np.float64),
            dry_out_time_s=dry_tracker.dry_out_time_s,
            dry_out_timestamp_s=dry_tracker.dry_out_timestamp_s,
        ),
        keyframes=tuple(keyframes),
        mass_balance=mass_balance,
        substeps_taken=solver.substeps_taken,
        module_outputs=module_outputs,
        edge_exclusion_mm=eff_edge_exclusion_mm,
    )
