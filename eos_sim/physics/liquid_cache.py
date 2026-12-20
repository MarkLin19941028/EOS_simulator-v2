"""Disk-backed LRU Liquid trajectory cache and coupled module replay engine."""

from __future__ import annotations

import atexit
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import ArmState, KinematicsState, build_kinematics_timeline
from eos_sim.core.models import (
    EnvironmentProperties,
    FluidProperties,
    MachineConfig,
    Recipe,
    WaferGeometry,
    resolve_physics_context,
)
from eos_sim.core.units import m3_to_ml, m_to_mm, m_to_um, um_to_m
from eos_sim.physics.film_solver import (
    ContinuumFilmSolver,
    FilmSolverState,
    resolve_critical_dewetting_thickness_m,
    resolve_edge_exclusion_mm,
    resolve_nozzle_footprint_m,
)
from eos_sim.physics.radial import (
    RadialProfile,
    WaferGrid,
    build_wafer_grid,
    compute_radial_profile,
)
from eos_sim.physics.runner import (
    _KINEMATIC_SUBSTEP_MAX_DT_S,
    _KINEMATIC_SUBSTEP_MAX_DTHETA_RAD,
    _MAX_KINEMATIC_SUBSTEPS,
    CoupledPhysicsModule,
    FilmKeyframe,
    FluidSICache,
    MassBalanceSummary,
    SimulationResult,
    TimeSeriesDiagnostics,
    _DryOutTracker,
    _make_keyframe,
    _mean_wafer_thickness_um,
    build_coupled_module,
    compute_dry_out_front,
    step_film_interval,
)

# SimConfig fields that affect ContinuumFilmSolver, KinematicsTimeline, or radial metrology.
# Downstream module-only parameters (e.g., pre_*, charging_*, and etching_* except etching_tau_s)
# are intentionally excluded so tweaking them reuses the cached Liquid trajectory.
_LIQUID_CONFIG_FIELDS: tuple[str, ...] = (
    "cfl_max",
    "output_fps",
    "keyframe_fps",
    "report_interval_mm",
    "report_log_interval_s",
    "critical_dewetting_thickness_um",
    "nozzle_impact_radius_mm",
    "leveling_coeff",
    "rpm_evap_coeff",
    "dry_out_threshold_pct",
    "etching_tau_s",
)
LIQUID_CONFIG_FIELDS: frozenset[str] = frozenset(_LIQUID_CONFIG_FIELDS)
# Non-registry explicit-override flags that also change Liquid results.
_LIQUID_OVERRIDE_FLAGS: tuple[str, ...] = ("critical_dewetting_override",)
_MEMMAP_SCHEMA_VERSION = 2
_MEMMAP_N_FIELDS = 6
_CH_T_FILM_K = 5


def compute_liquid_cache_key(
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    *,
    grid_resolution: int,
    initial_film_thickness_um: float = 0.0,
    initial_freshness: float = 0.0,
    dt_macro_s: float | None = None,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> str:
    """Compute a deterministic hash key covering only Liquid/Kinematics inputs."""
    eff_machine, eff_env = resolve_physics_context(machine_config, wafer, environment)
    cfg_subset = {name: getattr(sim_config, name) for name in _LIQUID_CONFIG_FIELDS}
    cfg_subset.update({name: bool(getattr(sim_config, name)) for name in _LIQUID_OVERRIDE_FLAGS})
    payload = {
        "schema_version": _MEMMAP_SCHEMA_VERSION,
        "recipe": recipe.to_dict(),
        "machine": eff_machine.to_dict(),
        "wafer": eff_machine.wafer.to_dict(),
        "environment": eff_env.to_dict(),
        "cfg_liquid": cfg_subset,
        "grid_resolution": grid_resolution,
        "initial_film_thickness_um": float(initial_film_thickness_um),
        "initial_freshness": float(initial_freshness),
        "dt_macro_s": None if dt_macro_s is None else float(dt_macro_s),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


@dataclass(frozen=True)
class LiquidSubstepMeta:
    """Scalar kinematic and mass-balance metadata recorded for one Liquid substep."""

    t_end_s: float
    dt_s: float
    state: ArmState
    process_index: int
    active_arm_id: int
    is_spraying: bool
    flow_rate_ml_min: float
    flow_rate_m3_s: float
    rpm: float
    omega_rad_s: float
    wafer_angle_rad: float
    nozzle_pos_chamber_mm: tuple[float, float] | None
    nozzle_pos_wafer_mm: tuple[float, float] | None
    nozzle_speed_mms: float
    step_label: str
    fluid_idx: int
    wet_coverage_pct: float
    remaining_volume_m3: float
    side_flow_rate_ml_min: float = 0.0
    side_flow_rate_m3_s: float = 0.0
    side_nozzle_pos_chamber_mm: tuple[float, float] | None = None
    side_nozzle_pos_wafer_mm: tuple[float, float] | None = None


@dataclass
class LiquidTrajectory:
    """Disk-backed Liquid continuum trajectory reusable across downstream physics modules."""

    cache_key: str
    recipe_name: str
    grid: WaferGrid
    total_duration_s: float
    substeps_taken: int
    memmap_path: Path
    n_steps: int
    gn: int
    substep_meta: tuple[LiquidSubstepMeta, ...]
    fluids: tuple[FluidProperties | None, ...]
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
    initial_film_thickness_um: float = 0.0
    compute_ms: float = 0.0
    wafer: WaferGeometry = field(default_factory=WaferGeometry)
    environment: EnvironmentProperties = field(default_factory=EnvironmentProperties.cleanroom_air)
    machine_config: MachineConfig = field(default_factory=MachineConfig.eos)

    def open_fields_readonly(self) -> np.memmap[Any, Any] | None:
        """Open the cached (n_steps, 6, gn, gn) float32 memmap in read-only mode."""
        if self.n_steps <= 0 or not self.memmap_path.exists():
            return None
        return np.memmap(
            self.memmap_path,
            dtype=np.float32,
            mode="r",
            shape=(self.n_steps, _MEMMAP_N_FIELDS, self.gn, self.gn),
        )

    def to_simulation_result(
        self,
        *,
        recipe_name: str | None = None,
        module_outputs: dict[str, Any] | None = None,
    ) -> SimulationResult:
        """Build a full SimulationResult from this cached trajectory and optional module outputs."""
        return SimulationResult(
            recipe_name=recipe_name if recipe_name is not None else self.recipe_name,
            total_duration_s=self.total_duration_s,
            grid=self.grid,
            final_film_thickness_um=self.final_film_thickness_um.copy(),
            final_wall_shear_pa=self.final_wall_shear_pa.copy(),
            final_velocity_mag_m_s=self.final_velocity_mag_m_s.copy(),
            final_chemical_freshness=self.final_chemical_freshness.copy(),
            final_wet_mask=self.final_wet_mask.copy(),
            final_dry_out_front_mask=self.final_dry_out_front_mask.copy(),
            final_wet_coverage_pct=self.final_wet_coverage_pct,
            radial_film_thickness_um=self.radial_film_thickness_um,
            radial_wall_shear_pa=self.radial_wall_shear_pa,
            radial_chemical_freshness=self.radial_chemical_freshness,
            time_series=self.time_series,
            keyframes=self.keyframes,
            mass_balance=self.mass_balance,
            substeps_taken=self.substeps_taken,
            module_outputs=dict(module_outputs) if module_outputs else {},
            edge_exclusion_mm=float(self.wafer.edge_exclusion_mm),
        )

    def close_and_unlink(self) -> None:
        """Delete the underlying memmap file safely."""
        if self.memmap_path.exists():
            try:
                self.memmap_path.unlink()
            except OSError:
                gc.collect()
                try:
                    self.memmap_path.unlink()
                except OSError:
                    pass


def _close_memmap(mm: np.memmap[Any, Any] | None) -> None:
    if mm is None:
        return
    mmap_obj = getattr(mm, "_mmap", None)
    del mm
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except Exception:
            pass


def _point_tuple_from_arr(arr: NDArray[np.float64] | None) -> tuple[float, float] | None:
    if arr is None:
        return None
    return (float(arr[0]), float(arr[1]))


class _FileCancelEvent:
    """Picklable file-backed cancellation signal for cross-process workers."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def is_set(self) -> bool:
        return self._path.exists()


def _write_progress_json(progress_path: Path | None, frac: float) -> None:
    if progress_path is None:
        return
    try:
        progress_path.write_text(json.dumps({"progress": float(frac)}), encoding="utf-8")
    except OSError:
        pass


def _read_progress_json(progress_path: Path | None, fallback: float) -> float:
    if progress_path is None or not progress_path.exists():
        return fallback
    try:
        data = json.loads(progress_path.read_text(encoding="utf-8"))
        return float(data.get("progress", fallback))
    except (OSError, ValueError):
        return fallback


def _compute_trajectory_process_worker(
    cache_key: str,
    memmap_path: Path,
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    grid_resolution: int,
    initial_film_thickness_um: float,
    initial_freshness: float,
    cancel_flag_path: Path | None,
    progress_file_path: Path | None,
    dt_macro_s: float | None = None,
    record_keyframes: bool = True,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
) -> LiquidTrajectory | None:
    """ProcessPool worker executing ContinuumFilmSolver without Numba thread contention."""
    cancel_ev = _FileCancelEvent(cancel_flag_path) if cancel_flag_path is not None else None
    last_write = 0.0

    def _on_prog(frac: float) -> None:
        nonlocal last_write
        now = time.monotonic()
        if progress_file_path is not None and (now - last_write >= 0.08 or frac >= 0.999):
            _write_progress_json(progress_file_path, frac)
            last_write = now

    return _compute_and_store_trajectory(
        cache_key=cache_key,
        memmap_path=memmap_path,
        recipe=recipe,
        machine_config=machine_config,
        sim_config=sim_config,
        grid_resolution=grid_resolution,
        initial_film_thickness_um=initial_film_thickness_um,
        initial_freshness=initial_freshness,
        dt_macro_s=dt_macro_s,
        record_keyframes=record_keyframes,
        wafer=wafer,
        environment=environment,
        cancel_event=cancel_ev,
        on_progress=_on_prog if progress_file_path is not None else None,
    )


@dataclass
class _InFlightBuild:
    event: threading.Event = field(default_factory=threading.Event)
    trajectory: LiquidTrajectory | None = None
    error: Exception | None = None
    cancelled: bool = False


class LiquidTrajectoryCache:
    """Thread-safe disk-backed LRU cache for ContinuumFilmSolver trajectories."""

    def __init__(
        self,
        *,
        max_entries: int = 4,
        cache_dir: str | Path | None = None,
        process_pool_getter: Callable[[], ProcessPoolExecutor] | None = None,
    ) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be > 0, got {max_entries}")
        self._max_entries = max_entries
        self._owns_dir = cache_dir is None
        self._dir = (
            Path(tempfile.mkdtemp(prefix="eos_sim_liquid_cache_"))
            if cache_dir is None
            else Path(cache_dir)
        )
        self._dir.mkdir(parents=True, exist_ok=True)
        self._process_pool_getter = process_pool_getter
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, LiquidTrajectory] = OrderedDict()
        self._in_flight: dict[str, _InFlightBuild] = {}
        self._seq = 0
        if self._owns_dir:
            atexit.register(self.clear)

    @property
    def cache_dir(self) -> Path:
        return self._dir

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: str) -> LiquidTrajectory | None:
        """Return cached LiquidTrajectory if present (touching LRU order)."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if entry.n_steps > 0 and not entry.memmap_path.exists():
                    self._entries.pop(key, None)
                    return None
                self._entries.move_to_end(key)
            return entry

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self._max_entries:
            _, oldest = self._entries.popitem(last=False)
            oldest.close_and_unlink()

    def clear(self) -> None:
        """Remove all cached trajectories and temporary directory if owned."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            entry.close_and_unlink()
        if self._owns_dir:
            atexit.unregister(self.clear)
            if self._dir.exists():
                shutil.rmtree(self._dir, ignore_errors=True)

    def get_or_compute(
        self,
        recipe: Recipe,
        machine_config: MachineConfig,
        sim_config: SimConfig,
        *,
        grid_resolution: int,
        initial_film_thickness_um: float = 0.0,
        initial_freshness: float = 0.0,
        dt_macro_s: float | None = None,
        record_keyframes: bool = True,
        wafer: WaferGeometry | None = None,
        environment: EnvironmentProperties | None = None,
        force: bool = False,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> LiquidTrajectory | None:
        """Return a cached trajectory or compute and stream it to disk if missing."""
        key = compute_liquid_cache_key(
            recipe,
            machine_config,
            sim_config,
            grid_resolution=grid_resolution,
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            dt_macro_s=dt_macro_s,
            wafer=wafer,
            environment=environment,
        )

        wait_flight: _InFlightBuild | None = None
        own_flight: _InFlightBuild | None = None

        with self._lock:
            if not force:
                existing = self.get(key)
                if existing is not None:
                    if on_progress is not None:
                        on_progress(1.0)
                    return existing
            if key in self._in_flight:
                wait_flight = self._in_flight[key]
            else:
                own_flight = _InFlightBuild()
                self._in_flight[key] = own_flight
                self._seq += 1
                seq_num = self._seq

        if wait_flight is not None:
            while not wait_flight.event.wait(timeout=0.05):
                if cancel_event is not None and cancel_event.is_set():
                    return None
            if wait_flight.error is not None:
                raise wait_flight.error
            if wait_flight.cancelled or wait_flight.trajectory is None:
                return None
            if on_progress is not None:
                on_progress(1.0)
            return self.get(key) or wait_flight.trajectory

        assert own_flight is not None
        tmp_path = self._dir / f"traj_{key}_{seq_num}.bin"
        cancel_flag_path = self._dir / f"cancel_traj_{seq_num}.flag"
        progress_path = self._dir / f"prog_traj_{seq_num}.json"
        try:
            if self._process_pool_getter is not None:
                pool = self._process_pool_getter()
                fut = pool.submit(
                    _compute_trajectory_process_worker,
                    key,
                    tmp_path,
                    recipe,
                    machine_config,
                    sim_config,
                    grid_resolution,
                    initial_film_thickness_um,
                    initial_freshness,
                    cancel_flag_path,
                    progress_path if on_progress is not None else None,
                    dt_macro_s,
                    record_keyframes,
                    wafer,
                    environment,
                )
                last_p = -1.0
                while not fut.done():
                    if cancel_event is not None and cancel_event.is_set():
                        try:
                            cancel_flag_path.write_text("1", encoding="utf-8")
                        except OSError:
                            pass
                        fut.cancel()
                        break
                    if on_progress is not None:
                        cur_p = _read_progress_json(progress_path, max(0.0, last_p))
                        if cur_p > last_p:
                            on_progress(cur_p)
                            last_p = cur_p
                    time.sleep(0.04)

                if cancel_event is not None and cancel_event.is_set():
                    try:
                        fut.result(timeout=2.0)
                    except Exception:
                        pass
                    traj = None
                else:
                    traj = fut.result()
                    if traj is not None and on_progress is not None:
                        on_progress(1.0)
            else:
                traj = _compute_and_store_trajectory(
                    cache_key=key,
                    memmap_path=tmp_path,
                    recipe=recipe,
                    machine_config=machine_config,
                    sim_config=sim_config,
                    grid_resolution=grid_resolution,
                    initial_film_thickness_um=initial_film_thickness_um,
                    initial_freshness=initial_freshness,
                    dt_macro_s=dt_macro_s,
                    record_keyframes=record_keyframes,
                    wafer=wafer,
                    environment=environment,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            if traj is None:
                own_flight.cancelled = True
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                return None

            with self._lock:
                old = self._entries.pop(key, None)
                if old is not None:
                    old.close_and_unlink()
                self._entries[key] = traj
                self._entries.move_to_end(key)
                self._evict_if_needed()
                own_flight.trajectory = traj
            return traj
        except Exception as exc:
            own_flight.error = exc
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        finally:
            for aux in (cancel_flag_path, progress_path):
                if aux.exists():
                    try:
                        aux.unlink()
                    except OSError:
                        pass
            with self._lock:
                self._in_flight.pop(key, None)
            own_flight.event.set()


def _compute_and_store_trajectory(
    *,
    cache_key: str,
    memmap_path: Path,
    recipe: Recipe,
    machine_config: MachineConfig,
    sim_config: SimConfig,
    grid_resolution: int,
    initial_film_thickness_um: float,
    initial_freshness: float,
    dt_macro_s: float | None = None,
    record_keyframes: bool = True,
    wafer: WaferGeometry | None = None,
    environment: EnvironmentProperties | None = None,
    cancel_event: Any | None,
    on_progress: Callable[[float], None] | None,
) -> LiquidTrajectory | None:
    import time

    t_start = time.perf_counter()
    gn = max(24, grid_resolution)
    eff_machine, eff_env = resolve_physics_context(machine_config, wafer, environment)
    cfg_si = sim_config.to_si()
    machine_si = eff_machine.to_si()
    wafer_si = machine_si.wafer
    sigma_m = resolve_nozzle_footprint_m(cfg_si.nozzle_impact_radius_m, machine_si)
    env_si = eff_env.to_si()
    macro_dt = (
        float(dt_macro_s)
        if dt_macro_s is not None
        else (1.0 / max(1.0, float(sim_config.output_fps)))
    )
    if not math.isfinite(macro_dt) or macro_dt <= 0.0:
        raise ValueError(f"dt_macro_s must be finite and > 0, got {macro_dt}")

    grid = build_wafer_grid(resolution=gn, wafer_radius_m=wafer_si.radius_m)
    timeline = build_kinematics_timeline(recipe, eff_machine, sim_config)
    solver = ContinuumFilmSolver(
        grid=grid,
        sim_config_si=cfg_si,
        initial_thickness_m=um_to_m(initial_film_thickness_um),
        initial_freshness=initial_freshness,
        wafer_si=wafer_si,
        environment_si=env_si,
        machine_si=machine_si,
    )
    fluid_cache = FluidSICache()

    total_t = max(0.0, float(timeline.total_duration_s))
    kin_0 = timeline.sample(0.0)
    solver.update_derived_fields(omega_rad_s=kin_0.omega_rad_s, fluid_si=fluid_cache.get(kin_0))
    film_0 = solver.state()
    _, front_r_0 = compute_dry_out_front(film_0.wet_mask, grid)

    keyframes: list[FilmKeyframe] = []
    keyframe_interval = 1.0 / max(1.0e-6, float(sim_config.keyframe_fps))
    next_keyframe_t = keyframe_interval
    if record_keyframes:
        kf_0 = _make_keyframe(kin_0, film_0, front_r_0)
        keyframes.append(kf_0)

    ts_time: list[float] = [0.0]
    ts_rpm: list[float] = [kin_0.rpm]
    ts_wet_pct: list[float] = [film_0.wet_coverage_pct]
    ts_front_r: list[float] = [front_r_0]
    ts_mean_um: list[float] = [_mean_wafer_thickness_um(film_0, grid)]
    next_log_t = float(sim_config.report_log_interval_s)

    dry_tracker = _DryOutTracker(sim_config.dry_out_threshold_pct, film_0.wet_coverage_pct, kin_0)

    fluid_palette: list[FluidProperties | None] = [None]
    fluid_id_map: dict[tuple[Any, ...] | None, int] = {None: 0}

    def _intern_fluid(fluid: FluidProperties | None) -> int:
        if fluid is None:
            return 0
        fkey = fluid.cache_key()
        idx = fluid_id_map.get(fkey)
        if idx is None:
            idx = len(fluid_palette)
            fluid_palette.append(fluid)
            fluid_id_map[fkey] = idx
        return idx

    substep_meta: list[LiquidSubstepMeta] = []
    step_buf = np.empty((_MEMMAP_N_FIELDS, gn, gn), dtype=np.float32)

    memmap_path.parent.mkdir(parents=True, exist_ok=True)
    write_path = memmap_path.with_name(f".{memmap_path.name}.{os.getpid()}.tmp")
    cancelled = False
    try:
        with write_path.open("wb") as fh:
            def _on_substep(
                sub_t_end: float,
                sub_dt_s: float,
                film_sub: FilmSolverState,
                kin_sub: KinematicsState,
            ) -> None:
                dry_tracker.update(sub_t_end, kin_sub, film_sub.wet_coverage_pct)
                step_buf[0] = film_sub.h_m
                step_buf[1] = film_sub.ux_m_s
                step_buf[2] = film_sub.uy_m_s
                step_buf[3] = film_sub.tau_w_pa
                step_buf[4] = film_sub.c
                if film_sub.t_film_k is not None:
                    step_buf[_CH_T_FILM_K] = film_sub.t_film_k
                else:
                    step_buf[_CH_T_FILM_K].fill(float(env_si.ambient_temp_k))
                fh.write(step_buf.tobytes())
                substep_meta.append(
                    LiquidSubstepMeta(
                        t_end_s=float(sub_t_end),
                        dt_s=float(sub_dt_s),
                        state=kin_sub.state,
                        process_index=kin_sub.process_index,
                        active_arm_id=kin_sub.active_arm_id,
                        is_spraying=kin_sub.is_spraying,
                        flow_rate_ml_min=float(kin_sub.flow_rate_ml_min),
                        flow_rate_m3_s=float(kin_sub.flow_rate_m3_s),
                        rpm=float(kin_sub.rpm),
                        omega_rad_s=float(kin_sub.omega_rad_s),
                        wafer_angle_rad=float(kin_sub.wafer_angle_rad),
                        nozzle_pos_chamber_mm=_point_tuple_from_arr(kin_sub.nozzle_pos_chamber_mm),
                        nozzle_pos_wafer_mm=_point_tuple_from_arr(kin_sub.nozzle_pos_wafer_mm),
                        nozzle_speed_mms=float(kin_sub.nozzle_speed_mms),
                        step_label=kin_sub.step_label,
                        fluid_idx=_intern_fluid(kin_sub.fluid),
                        wet_coverage_pct=float(film_sub.wet_coverage_pct),
                        remaining_volume_m3=float(film_sub.remaining_volume_m3),
                        side_flow_rate_ml_min=float(kin_sub.side_flow_rate_ml_min),
                        side_flow_rate_m3_s=float(kin_sub.side_flow_rate_m3_s),
                        side_nozzle_pos_chamber_mm=_point_tuple_from_arr(
                            kin_sub.side_nozzle_pos_chamber_mm
                        ),
                        side_nozzle_pos_wafer_mm=_point_tuple_from_arr(
                            kin_sub.side_nozzle_pos_wafer_mm
                        ),
                    )
                )

            t_cursor = 0.0
            last_prog_frac = -1.0
            while t_cursor < total_t - 1.0e-12:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    return None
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
                    track_chemistry=True,
                    update_derived=True,
                    cancel_event=cancel_event,
                    on_substep=_on_substep,
                )
                if kin_cur is None:
                    cancelled = True
                    return None

                t_cursor += step_dt
                film_cur = solver.state()

                is_final_step = t_cursor >= total_t - 1.0e-12
                need_log = t_cursor + 1.0e-12 >= next_log_t or is_final_step
                need_kf = record_keyframes and (
                    t_cursor + 1.0e-12 >= next_keyframe_t or is_final_step
                )
                if need_log or need_kf:
                    _, front_r_cur = compute_dry_out_front(film_cur.wet_mask, grid)
                    if need_log:
                        ts_time.append(t_cursor)
                        ts_rpm.append(kin_cur.rpm)
                        ts_wet_pct.append(film_cur.wet_coverage_pct)
                        ts_front_r.append(front_r_cur)
                        ts_mean_um.append(_mean_wafer_thickness_um(film_cur, grid))
                        while next_log_t <= t_cursor + 1.0e-12:
                            next_log_t += float(sim_config.report_log_interval_s)
                    if need_kf:
                        keyframes.append(_make_keyframe(kin_cur, film_cur, front_r_cur))
                        while next_keyframe_t <= t_cursor + 1.0e-12:
                            next_keyframe_t += keyframe_interval

                if on_progress is not None and total_t > 0.0:
                    frac = max(0.0, min(1.0, t_cursor / total_t))
                    if frac - last_prog_frac >= 0.02 or is_final_step:
                        on_progress(frac)
                        last_prog_frac = frac
        if not cancelled:
            os.replace(write_path, memmap_path)
    finally:
        if write_path.exists():
            try:
                write_path.unlink()
            except OSError:
                pass

    if on_progress is not None:
        on_progress(1.0)

    final_state = solver.state()
    final_front_mask, _ = compute_dry_out_front(final_state.wet_mask, grid)
    final_h_um = final_state.h_m * m_to_um(1.0)
    final_vel_mag = np.hypot(final_state.ux_m_s, final_state.uy_m_s)

    eff_edge_exclusion_mm = resolve_edge_exclusion_mm(wafer_si)
    radial_h = compute_radial_profile(
        final_h_um,
        grid,
        interval_mm=sim_config.report_interval_mm,
        edge_exclusion_mm=eff_edge_exclusion_mm,
    )
    radial_tau = compute_radial_profile(
        final_state.tau_w_pa,
        grid,
        interval_mm=sim_config.report_interval_mm,
        edge_exclusion_mm=eff_edge_exclusion_mm,
    )
    radial_c = compute_radial_profile(
        final_state.c,
        grid,
        interval_mm=sim_config.report_interval_mm,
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
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return LiquidTrajectory(
        cache_key=cache_key,
        recipe_name=recipe.name,
        grid=grid,
        total_duration_s=total_t,
        substeps_taken=solver.substeps_taken,
        memmap_path=memmap_path,
        n_steps=len(substep_meta),
        gn=gn,
        substep_meta=tuple(substep_meta),
        fluids=tuple(fluid_palette),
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
        initial_film_thickness_um=float(initial_film_thickness_um),
        compute_ms=round(elapsed_ms, 1),
        wafer=eff_machine.wafer,
        environment=eff_env,
        machine_config=eff_machine,
    )


def replay_coupled_modules(
    trajectory: LiquidTrajectory,
    recipe: Recipe,
    sim_config: SimConfig,
    *,
    module_names: Sequence[str],
    record_keyframes: bool = True,
    wafer: WaferGeometry | None = None,
    machine_config: MachineConfig | None = None,
    environment: EnvironmentProperties | None = None,
    cancel_event: Any | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> SimulationResult | None:
    """Replay cached Liquid fields into one or more CoupledPhysicsModules."""
    cfg_si = sim_config.to_si()
    base_machine = machine_config if machine_config is not None else trajectory.machine_config
    eff_wafer = wafer if wafer is not None else trajectory.wafer
    eff_env_in = environment if environment is not None else trajectory.environment
    eff_machine, eff_env = resolve_physics_context(base_machine, eff_wafer, eff_env_in)
    machine_si = eff_machine.to_si()
    wafer_si = machine_si.wafer
    env_si = eff_env.to_si()
    modules: list[CoupledPhysicsModule] = [
        build_coupled_module(
            name,
            record_keyframes=record_keyframes,
            wafer_si=wafer_si,
            machine_si=machine_si,
            environment_si=env_si,
        )
        for name in module_names
    ]
    if not modules or trajectory.n_steps <= 0:
        module_outputs = {m.name: m.finalize(trajectory.grid, cfg_si) for m in modules}
        if on_progress is not None:
            on_progress(1.0)
        return trajectory.to_simulation_result(recipe_name=recipe.name, module_outputs=module_outputs)

    fields_mm = trajectory.open_fields_readonly()
    if fields_mm is None:
        raise RuntimeError(
            f"Cached Liquid trajectory file missing for key {trajectory.cache_key!r}"
        )

    gn = trajectory.gn
    grid = trajectory.grid
    # h_crit depends on the fluid (surface tension / density); resolve once per distinct fluid,
    # matching ContinuumFilmSolver.state() so replay equals a direct run.
    h_crit_by_fluid: dict[int, float] = {}

    def _h_crit_for(fluid_idx: int) -> float:
        cached = h_crit_by_fluid.get(fluid_idx)
        if cached is None:
            fluid = trajectory.fluids[fluid_idx]
            cached = resolve_critical_dewetting_thickness_m(
                cfg_si, wafer_si, fluid.to_si() if fluid is not None else None
            )
            h_crit_by_fluid[fluid_idx] = cached
        return cached

    wafer_mask = grid.wafer_mask

    h_buf = np.empty((gn, gn), dtype=np.float64)
    ux_buf = np.empty((gn, gn), dtype=np.float64)
    uy_buf = np.empty((gn, gn), dtype=np.float64)
    tau_buf = np.empty((gn, gn), dtype=np.float64)
    c_buf = np.empty((gn, gn), dtype=np.float64)
    t_film_buf = np.empty((gn, gn), dtype=np.float64)
    wet_buf = np.empty((gn, gn), dtype=np.bool_)

    point_arr_cache: dict[tuple[float, float], NDArray[np.float64]] = {}

    def _arr_for_pt(pt: tuple[float, float] | None) -> NDArray[np.float64] | None:
        if pt is None:
            return None
        cached = point_arr_cache.get(pt)
        if cached is None:
            cached = np.array([pt[0], pt[1]], dtype=np.float64)
            point_arr_cache[pt] = cached
        return cached

    n_steps = trajectory.n_steps
    prog_stride = max(1, n_steps // 40)

    try:
        for idx, meta in enumerate(trajectory.substep_meta):
            if cancel_event is not None and (idx & 15) == 0 and cancel_event.is_set():
                return None

            step_slice = fields_mm[idx]
            h_buf[:] = step_slice[0]
            ux_buf[:] = step_slice[1]
            uy_buf[:] = step_slice[2]
            tau_buf[:] = step_slice[3]
            c_buf[:] = step_slice[4]
            t_film_buf[:] = step_slice[_CH_T_FILM_K]
            np.greater_equal(h_buf, _h_crit_for(meta.fluid_idx), out=wet_buf)
            wet_buf &= wafer_mask

            film_state = FilmSolverState(
                h_m=h_buf,
                ux_m_s=ux_buf,
                uy_m_s=uy_buf,
                tau_w_pa=tau_buf,
                c=c_buf,
                wet_mask=wet_buf,
                wet_coverage_pct=meta.wet_coverage_pct,
                remaining_volume_m3=meta.remaining_volume_m3,
                t_film_k=t_film_buf,
            )
            kin_state = KinematicsState(
                time_s=meta.t_end_s,
                state=meta.state,
                process_index=meta.process_index,
                active_arm_id=meta.active_arm_id,
                is_spraying=meta.is_spraying,
                flow_rate_ml_min=meta.flow_rate_ml_min,
                flow_rate_m3_s=meta.flow_rate_m3_s,
                rpm=meta.rpm,
                omega_rad_s=meta.omega_rad_s,
                wafer_angle_rad=meta.wafer_angle_rad,
                nozzle_pos_chamber_mm=_arr_for_pt(meta.nozzle_pos_chamber_mm),
                nozzle_pos_wafer_mm=_arr_for_pt(meta.nozzle_pos_wafer_mm),
                nozzle_speed_mms=meta.nozzle_speed_mms,
                step_label=meta.step_label,
                fluid=trajectory.fluids[meta.fluid_idx],
                side_flow_rate_ml_min=meta.side_flow_rate_ml_min,
                side_flow_rate_m3_s=meta.side_flow_rate_m3_s,
                side_nozzle_pos_chamber_mm=_arr_for_pt(meta.side_nozzle_pos_chamber_mm),
                side_nozzle_pos_wafer_mm=_arr_for_pt(meta.side_nozzle_pos_wafer_mm),
            )
            for mod in modules:
                mod.on_step(meta.dt_s, film_state, kin_state, grid, cfg_si)

            if on_progress is not None and (idx % prog_stride == 0 or idx == n_steps - 1):
                on_progress(float(idx + 1) / float(n_steps))
    finally:
        _close_memmap(fields_mm)

    if cancel_event is not None and cancel_event.is_set():
        return None

    module_outputs = {mod.name: mod.finalize(grid, cfg_si) for mod in modules}
    if on_progress is not None:
        on_progress(1.0)
    return trajectory.to_simulation_result(recipe_name=recipe.name, module_outputs=module_outputs)
