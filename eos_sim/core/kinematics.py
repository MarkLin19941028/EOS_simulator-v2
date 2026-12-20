"""Continuous and sub-step circular-arc nozzle kinematics for eos_sim."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import PARAMETER_REGISTRY, SimConfig
from eos_sim.core.models import (
    DispenseArm,
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    Step,
    normalize_angle_diff_rad,
)
from eos_sim.core.units import (
    SpinDirection,
    ml_per_min_to_m3_per_s,
    mm_to_m,
    mms_to_ms,
    rpm_to_rad_per_s,
)

_MIN_TRANSITION_DURATION_S = 0.05
_MIN_SEGMENT_DURATION_S = 0.01


class ArmState(str, Enum):
    """Discrete kinematic phase of the active dispense arm."""

    RUNNING_PROCESS = "RUNNING_PROCESS"
    ARM_MOVE_FROM_HOME = "ARM_MOVE_FROM_HOME"
    ARM_MOVE_TO_HOME = "ARM_MOVE_TO_HOME"
    ARM_MOVE_TO_START = "ARM_MOVE_TO_START"
    ARM_CHANGE_PAUSE = "ARM_CHANGE_PAUSE"
    PAUSE_AT_CENTER = "PAUSE_AT_CENTER"
    MOVING_TO_CENTER_ARC = "MOVING_TO_CENTER_ARC"
    MOVING_FROM_CENTER_TO_START = "MOVING_FROM_CENTER_TO_START"


@dataclass(frozen=True)
class MotionSegment:
    """Constant-acceleration segment in normalized arc-percent space."""

    p_start_pct: float
    v_start_pct_s: float
    accel_pct_s2: float
    duration_s: float
    label: str

    def evaluate(self, dt_in_seg_s: float) -> tuple[float, float]:
        """Return (arc_percent, arc_velocity_pct_per_s) at local segment offset."""
        dt = max(0.0, min(self.duration_s, float(dt_in_seg_s)))
        pos = self.p_start_pct + self.v_start_pct_s * dt + 0.5 * self.accel_pct_s2 * dt * dt
        vel = self.v_start_pct_s + self.accel_pct_s2 * dt
        return pos, vel


@dataclass(frozen=True)
class TimelineInterval:
    """A contiguous, analytically evaluable interval on the recipe timeline."""

    t_start_s: float
    t_end_s: float
    state: ArmState
    process_index: int
    active_arm_id: int
    rpm_start: float
    rpm_end: float
    wafer_angle_start_rad: float
    spin_dir: SpinDirection
    flow_rate_ml_min: float
    fluid: FluidProperties | None
    start_angle_rad: float
    end_angle_rad: float
    segments: tuple[MotionSegment, ...] = ()
    cycle_time_s: float = 0.0
    phase_offset_s: float = 0.0
    static_pos_pct: float | None = None
    step_label: str = ""
    side_flow_rate_ml_min: float = 0.0

    @property
    def duration_s(self) -> float:
        return self.t_end_s - self.t_start_s


@dataclass(frozen=True)
class KinematicsState:
    """Instantaneous machine, wafer, and nozzle state at timestamp time_s."""

    time_s: float
    state: ArmState
    process_index: int
    active_arm_id: int
    is_spraying: bool
    flow_rate_ml_min: float
    flow_rate_m3_s: float
    rpm: float
    omega_rad_s: float
    wafer_angle_rad: float
    nozzle_pos_chamber_mm: NDArray[np.float64] | None
    nozzle_pos_wafer_mm: NDArray[np.float64] | None
    nozzle_speed_mms: float
    step_label: str
    fluid: FluidProperties | None
    side_flow_rate_ml_min: float = 0.0
    side_flow_rate_m3_s: float = 0.0
    side_nozzle_pos_chamber_mm: NDArray[np.float64] | None = None
    side_nozzle_pos_wafer_mm: NDArray[np.float64] | None = None

    @property
    def nozzle_pos_chamber_m(self) -> NDArray[np.float64] | None:
        """Nozzle position in stationary chamber frame in SI meters."""
        if self.nozzle_pos_chamber_mm is None:
            return None
        return self.nozzle_pos_chamber_mm * mm_to_m(1.0)

    @property
    def nozzle_pos_wafer_m(self) -> NDArray[np.float64] | None:
        """Nozzle position in rotating wafer frame in SI meters."""
        if self.nozzle_pos_wafer_mm is None:
            return None
        return self.nozzle_pos_wafer_mm * mm_to_m(1.0)

    @property
    def side_nozzle_pos_chamber_m(self) -> NDArray[np.float64] | None:
        """Side nozzle position in stationary chamber frame in SI meters."""
        if self.side_nozzle_pos_chamber_mm is None:
            return None
        return self.side_nozzle_pos_chamber_mm * mm_to_m(1.0)

    @property
    def side_nozzle_pos_wafer_m(self) -> NDArray[np.float64] | None:
        """Side nozzle position in rotating wafer frame in SI meters."""
        if self.side_nozzle_pos_wafer_mm is None:
            return None
        return self.side_nozzle_pos_wafer_mm * mm_to_m(1.0)

    @property
    def nozzle_speed_ms(self) -> float:
        """Nozzle linear speed in SI m/s."""
        return mms_to_ms(self.nozzle_speed_mms)


@dataclass(frozen=True)
class _ProcessMotionPlan:
    segments: tuple[MotionSegment, ...]
    cycle_time_s: float
    forward_durations: tuple[float, ...]
    sfc_start_time_s: float
    sfc_target_idx: int


def _create_segments(
    step_list: list[Step],
    max_percent_speed: float,
    is_forward: bool,
) -> list[MotionSegment]:
    segs: list[MotionSegment] = []
    n_steps = len(step_list)
    for j in range(n_steps - 1):
        p_i = float(step_list[j].pos)
        p_f = float(step_list[j + 1].pos)
        dist = p_f - p_i
        if abs(dist) < 1e-6:
            continue

        v_i_mag = (float(step_list[j].speed) / 100.0) * max_percent_speed
        v_f_mag = (float(step_list[j + 1].speed) / 100.0) * max_percent_speed

        direction = 1.0 if dist > 0.0 else -1.0
        v_i = v_i_mag * direction
        v_f = v_f_mag * direction

        v_avg_mag = max(0.1, (v_i_mag + v_f_mag) / 2.0)
        raw_t = abs(dist) / v_avg_mag
        t_d = max(_MIN_SEGMENT_DURATION_S, raw_t)
        if raw_t >= _MIN_SEGMENT_DURATION_S:
            accel = (v_f - v_i) / t_d
        else:
            accel = 2.0 * (dist - v_i * t_d) / (t_d * t_d)

        label_from = j + 1 if is_forward else n_steps - j
        label_to = j + 2 if is_forward else n_steps - j - 1
        segs.append(
            MotionSegment(
                p_start_pct=p_i,
                v_start_pct_s=v_i,
                accel_pct_s2=accel,
                duration_s=t_d,
                label=f"Step {label_from}->{label_to}",
            )
        )
    return segs


def _build_process_motion_plan(
    process: Process,
    arm: DispenseArm | None,
    max_nozzle_speed_mms: float,
) -> _ProcessMotionPlan:
    if arm is None or len(process.steps) < 2:
        return _ProcessMotionPlan(
            segments=(),
            cycle_time_s=0.0,
            forward_durations=(),
            sfc_start_time_s=0.0,
            sfc_target_idx=0,
        )

    max_pct_speed = arm.max_percent_speed(max_nozzle_speed_mms)
    f_segs = _create_segments(process.steps, max_pct_speed, is_forward=True)
    b_segs = _create_segments(list(reversed(process.steps)), max_pct_speed, is_forward=False)
    all_segs = tuple(f_segs + b_segs)
    cycle_time = sum(s.duration_s for s in all_segs)

    step_start_times: list[float] = [0.0]
    acc_t = 0.0
    seg_idx = 0
    for j in range(len(process.steps) - 1):
        if abs(process.steps[j + 1].pos - process.steps[j].pos) >= 1e-6 and seg_idx < len(f_segs):
            acc_t += f_segs[seg_idx].duration_s
            seg_idx += 1
        step_start_times.append(acc_t)

    sfc_idx = 0
    sfc_start_time = 0.0
    if process.start_from_center:
        center_pct = arm.center_pos_percent
        sfc_idx = min(
            range(len(process.steps)),
            key=lambda idx: abs(process.steps[idx].pos - center_pct),
        )
        sfc_start_time = step_start_times[sfc_idx]

    return _ProcessMotionPlan(
        segments=all_segs,
        cycle_time_s=cycle_time,
        forward_durations=tuple(step_start_times),
        sfc_start_time_s=sfc_start_time,
        sfc_target_idx=sfc_idx,
    )


def _integrate_wafer_angle_delta(
    rpm_start: float,
    rpm_end: float,
    duration_s: float,
    spin_dir: SpinDirection,
) -> float:
    if duration_s <= 0.0:
        return 0.0
    omega_start = rpm_to_rad_per_s(rpm_start, spin_dir)
    omega_end = rpm_to_rad_per_s(rpm_end, spin_dir)
    return 0.5 * (omega_start + omega_end) * duration_s


def _transition_duration(
    arm: DispenseArm,
    start_angle_rad: float,
    end_angle_rad: float,
    machine: MachineConfig,
) -> float:
    angle_diff = normalize_angle_diff_rad(end_angle_rad, start_angle_rad)
    dist_arc_mm = abs(angle_diff) * arm.arm_length_mm
    speed_mms = machine.max_nozzle_speed_mms * float(machine.transition_arm_speed_ratio)
    return max(_MIN_TRANSITION_DURATION_S, dist_arc_mm / speed_mms)


def _chamber_to_wafer_frame(
    pos_chamber_mm: NDArray[np.float64], wafer_angle_rad: float
) -> NDArray[np.float64]:
    c = math.cos(wafer_angle_rad)
    s = math.sin(wafer_angle_rad)
    x = float(pos_chamber_mm[0])
    y = float(pos_chamber_mm[1])
    return np.array([x * c + y * s, -x * s + y * c], dtype=np.float64)


def _evaluate_sweep_segments(
    segments: tuple[MotionSegment, ...],
    cycle_time_s: float,
    physics_time_s: float,
) -> tuple[float, float, str]:
    if not segments or cycle_time_s <= 0.0:
        return 0.0, 0.0, ""
    t_in = physics_time_s % cycle_time_s
    t_acc = 0.0
    for seg in segments:
        if t_acc + seg.duration_s >= t_in:
            pos_pct, vel_pct_s = seg.evaluate(t_in - t_acc)
            return pos_pct, vel_pct_s, seg.label
        t_acc += seg.duration_s
    last = segments[-1]
    pos_pct, vel_pct_s = last.evaluate(last.duration_s)
    return pos_pct, vel_pct_s, last.label


class KinematicsTimeline:
    """Pre-compiled analytical kinematics schedule for a complete Recipe."""

    def __init__(
        self,
        intervals: list[TimelineInterval],
        machine: MachineConfig,
        spin_dir: SpinDirection,
    ) -> None:
        if not intervals:
            raise ValueError("KinematicsTimeline requires at least one interval.")
        self._intervals = tuple(intervals)
        self._t_starts = [iv.t_start_s for iv in self._intervals]
        self._machine = machine
        self._spin_dir = spin_dir

    @property
    def intervals(self) -> tuple[TimelineInterval, ...]:
        return self._intervals

    @property
    def total_duration_s(self) -> float:
        return self._intervals[-1].t_end_s

    def sample(self, time_s: float) -> KinematicsState:
        """Sample exact machine, wafer, and circular-arc nozzle state at time_s."""
        t_clamped = max(0.0, min(self.total_duration_s, float(time_s)))
        idx = bisect_right(self._t_starts, t_clamped) - 1
        idx = max(0, min(len(self._intervals) - 1, idx))
        iv = self._intervals[idx]

        local_t = max(0.0, min(iv.duration_s, t_clamped - iv.t_start_s))
        dur = iv.duration_s
        frac = (local_t / dur) if dur > 0.0 else 1.0

        rpm = iv.rpm_start + (iv.rpm_end - iv.rpm_start) * frac
        omega_rad_s = rpm_to_rad_per_s(rpm, self._spin_dir)
        wafer_angle_rad = iv.wafer_angle_start_rad + _integrate_wafer_angle_delta(
            iv.rpm_start, rpm, local_t, self._spin_dir
        )

        arm = self._machine.arms.get(iv.active_arm_id) if iv.active_arm_id != 0 else None
        is_running_wet = iv.state == ArmState.RUNNING_PROCESS and arm is not None
        flow_ml_min = iv.flow_rate_ml_min if is_running_wet else 0.0
        side_flow_ml_min = (
            iv.side_flow_rate_ml_min
            if (is_running_wet and arm is not None and arm.has_side_nozzle)
            else 0.0
        )
        flow_m3_s = ml_per_min_to_m3_per_s(flow_ml_min)
        side_flow_m3_s = ml_per_min_to_m3_per_s(side_flow_ml_min)

        nozzle_chamber: NDArray[np.float64] | None = None
        nozzle_wafer: NDArray[np.float64] | None = None
        side_chamber: NDArray[np.float64] | None = None
        side_wafer: NDArray[np.float64] | None = None
        nozzle_speed_mms = 0.0
        step_label = iv.step_label

        if arm is not None:
            if iv.state == ArmState.RUNNING_PROCESS:
                if iv.segments and iv.cycle_time_s > 0.0:
                    pos_pct, vel_pct_s, step_label = _evaluate_sweep_segments(
                        iv.segments, iv.cycle_time_s, iv.phase_offset_s + local_t
                    )
                    arm_angle_rad = arm.percent_to_angle_rad(pos_pct)
                    nozzle_chamber = arm.angle_to_coords_mm(arm_angle_rad)
                    nozzle_speed_mms = abs(vel_pct_s) * arm.arc_length_mm / 200.0
                else:
                    static_pct = iv.static_pos_pct if iv.static_pos_pct is not None else 0.0
                    arm_angle_rad = arm.percent_to_angle_rad(static_pct)
                    nozzle_chamber = arm.angle_to_coords_mm(arm_angle_rad)
                    nozzle_speed_mms = 0.0
            else:
                angle_diff = normalize_angle_diff_rad(iv.end_angle_rad, iv.start_angle_rad)
                arm_angle_rad = iv.start_angle_rad + max(0.0, min(1.0, frac)) * angle_diff
                nozzle_chamber = arm.angle_to_coords_mm(arm_angle_rad)
                if iv.state not in (ArmState.ARM_CHANGE_PAUSE, ArmState.PAUSE_AT_CENTER) and dur > 0.0:
                    nozzle_speed_mms = abs(angle_diff) * arm.arm_length_mm / dur

            nozzle_wafer = _chamber_to_wafer_frame(nozzle_chamber, wafer_angle_rad)
            side_coords = arm.side_nozzle_coords_mm(arm_angle_rad)
            if side_coords is not None:
                _, side_chamber = side_coords
                side_wafer = _chamber_to_wafer_frame(side_chamber, wafer_angle_rad)

        return KinematicsState(
            time_s=t_clamped,
            state=iv.state,
            process_index=iv.process_index,
            active_arm_id=iv.active_arm_id,
            is_spraying=is_running_wet and (flow_ml_min > 0.0 or side_flow_ml_min > 0.0),
            flow_rate_ml_min=flow_ml_min,
            flow_rate_m3_s=flow_m3_s,
            side_flow_rate_ml_min=side_flow_ml_min,
            side_flow_rate_m3_s=side_flow_m3_s,
            rpm=rpm,
            omega_rad_s=omega_rad_s,
            wafer_angle_rad=wafer_angle_rad,
            nozzle_pos_chamber_mm=nozzle_chamber,
            nozzle_pos_wafer_mm=nozzle_wafer,
            side_nozzle_pos_chamber_mm=side_chamber,
            side_nozzle_pos_wafer_mm=side_wafer,
            nozzle_speed_mms=nozzle_speed_mms,
            step_label=step_label,
            fluid=iv.fluid,
        )

    def sample_substeps(
        self, t_start_s: float, dt_s: float, n_substeps: int
    ) -> list[KinematicsState]:
        """Sample n_substeps strictly advancing across (t_start_s, t_start_s + dt_s]."""
        if n_substeps <= 0:
            raise ValueError(f"n_substeps must be > 0, got {n_substeps}")
        if dt_s < 0.0:
            raise ValueError(f"dt_s must be >= 0, got {dt_s}")
        return [
            self.sample(t_start_s + ((i + 1) / n_substeps) * dt_s)
            for i in range(n_substeps)
        ]


class _TimelineBuilder:
    """Stateful compiler turning a Recipe into non-overlapping TimelineIntervals."""

    def __init__(
        self,
        recipe: Recipe,
        machine: MachineConfig,
        sim_config: SimConfig,
    ) -> None:
        self.recipe = recipe
        self.machine = machine
        self.sim_config = sim_config
        self.intervals: list[TimelineInterval] = []
        self.t_cursor = 0.0
        self.wafer_angle = 0.0
        self.current_rpm = 0.0

    def get_arm(self, arm_id: int) -> DispenseArm | None:
        if arm_id == 0:
            return None
        if arm_id not in self.machine.arms:
            raise ValueError(f"MachineConfig {self.machine.name!r} does not define Arm {arm_id}")
        return self.machine.arms[arm_id]

    def _push(
        self,
        duration_s: float,
        state: ArmState,
        process_index: int,
        active_arm_id: int,
        fluid: FluidProperties | None,
        start_angle_rad: float = 0.0,
        end_angle_rad: float = 0.0,
        rpm_start: float | None = None,
        rpm_end: float | None = None,
        flow_rate_ml_min: float = 0.0,
        side_flow_rate_ml_min: float = 0.0,
        segments: tuple[MotionSegment, ...] = (),
        cycle_time_s: float = 0.0,
        phase_offset_s: float = 0.0,
        static_pos_pct: float | None = None,
        step_label: str = "",
    ) -> None:
        if duration_s <= 0.0:
            return
        r0 = self.current_rpm if rpm_start is None else rpm_start
        r1 = self.current_rpm if rpm_end is None else rpm_end
        t_end = self.t_cursor + duration_s
        self.intervals.append(
            TimelineInterval(
                t_start_s=self.t_cursor,
                t_end_s=t_end,
                state=state,
                process_index=process_index,
                active_arm_id=active_arm_id,
                rpm_start=r0,
                rpm_end=r1,
                wafer_angle_start_rad=self.wafer_angle,
                spin_dir=self.recipe.spin_dir,
                flow_rate_ml_min=flow_rate_ml_min,
                side_flow_rate_ml_min=side_flow_rate_ml_min,
                fluid=fluid,
                start_angle_rad=start_angle_rad,
                end_angle_rad=end_angle_rad,
                segments=segments,
                cycle_time_s=cycle_time_s,
                phase_offset_s=phase_offset_s,
                static_pos_pct=static_pos_pct,
                step_label=step_label,
            )
        )
        self.wafer_angle += _integrate_wafer_angle_delta(
            r0, r1, duration_s, self.recipe.spin_dir
        )
        self.t_cursor = t_end
        self.current_rpm = r1

    def _push_move(
        self,
        state: ArmState,
        proc_idx: int,
        arm: DispenseArm,
        fluid: FluidProperties | None,
        start_angle: float,
        end_angle: float,
        step_label: str,
    ) -> None:
        dur = _transition_duration(arm, start_angle, end_angle, self.machine)
        self._push(
            duration_s=dur,
            state=state,
            process_index=proc_idx,
            active_arm_id=arm.arm_id,
            fluid=fluid,
            start_angle_rad=start_angle,
            end_angle_rad=end_angle,
            step_label=step_label,
        )

    def _push_center_sequence(
        self,
        proc: Process,
        proc_idx: int,
        arm: DispenseArm,
        from_angle_rad: float,
        plan: _ProcessMotionPlan,
        already_at_center: bool,
    ) -> float:
        center_angle = arm.center_angle_rad
        if not already_at_center:
            self._push_move(
                ArmState.MOVING_TO_CENTER_ARC,
                proc_idx,
                arm,
                proc.fluid,
                from_angle_rad,
                center_angle,
                "Move to Center",
            )
        center_pause_s = float(self.machine.center_pause_s)
        if center_pause_s > 0.0:
            self._push(
                duration_s=center_pause_s,
                state=ArmState.PAUSE_AT_CENTER,
                process_index=proc_idx,
                active_arm_id=arm.arm_id,
                fluid=proc.fluid,
                start_angle_rad=center_angle,
                end_angle_rad=center_angle,
                step_label="Pause at Center",
            )
        target_pos = proc.steps[plan.sfc_target_idx].pos if proc.steps else arm.center_pos_percent
        target_angle = arm.percent_to_angle_rad(target_pos)
        self._push_move(
            ArmState.MOVING_FROM_CENTER_TO_START,
            proc_idx,
            arm,
            proc.fluid,
            center_angle,
            target_angle,
            "Move Center to Start",
        )
        return plan.sfc_start_time_s

    def _enter_from_home(
        self, proc: Process, proc_idx: int, arm: DispenseArm, plan: _ProcessMotionPlan
    ) -> float:
        if proc.start_from_center:
            target_angle = arm.center_angle_rad
            self._push_move(
                ArmState.ARM_MOVE_FROM_HOME,
                proc_idx,
                arm,
                proc.fluid,
                arm.home_angle_rad,
                target_angle,
                "Move from Home to Center",
            )
            return self._push_center_sequence(
                proc, proc_idx, arm, target_angle, plan, already_at_center=True
            )
        first_pos = proc.steps[0].pos if proc.steps else 0.0
        target_angle = arm.percent_to_angle_rad(first_pos)
        self._push_move(
            ArmState.ARM_MOVE_FROM_HOME,
            proc_idx,
            arm,
            proc.fluid,
            arm.home_angle_rad,
            target_angle,
            "Move from Home",
        )
        return 0.0

    def _enter_same_arm(
        self,
        proc: Process,
        proc_idx: int,
        arm: DispenseArm,
        prev_end_angle: float,
        plan: _ProcessMotionPlan,
    ) -> float:
        if proc.start_from_center:
            return self._push_center_sequence(
                proc, proc_idx, arm, prev_end_angle, plan, already_at_center=False
            )
        if proc.steps:
            closest_idx = min(
                range(len(proc.steps)),
                key=lambda k: abs(
                    normalize_angle_diff_rad(
                        arm.percent_to_angle_rad(proc.steps[k].pos), prev_end_angle
                    )
                ),
            )
            target_angle = arm.percent_to_angle_rad(proc.steps[closest_idx].pos)
            phase_offset = (
                plan.forward_durations[closest_idx]
                if closest_idx < len(plan.forward_durations)
                else 0.0
            )
        else:
            target_angle = arm.percent_to_angle_rad(0.0)
            phase_offset = 0.0

        self._push_move(
            ArmState.ARM_MOVE_TO_START,
            proc_idx,
            arm,
            proc.fluid,
            prev_end_angle,
            target_angle,
            "Move to Next Start",
        )
        return phase_offset

    def _run_process(
        self,
        proc: Process,
        proc_idx: int,
        arm: DispenseArm | None,
        plan: _ProcessMotionPlan,
        phase_offset_s: float,
    ) -> float:
        rpm_start = proc.spin_params.rpm_at_time(0.0, proc.total_duration_s)
        rpm_end = proc.spin_params.rpm_at_time(proc.total_duration_s, proc.total_duration_s)

        if arm is None:
            self._push(
                duration_s=proc.total_duration_s,
                state=ArmState.RUNNING_PROCESS,
                process_index=proc_idx,
                active_arm_id=0,
                fluid=proc.fluid,
                rpm_start=rpm_start,
                rpm_end=rpm_end,
                step_label="Dry Spin",
            )
            return 0.0

        static_pct: float | None = None
        if not plan.segments:
            static_pct = proc.steps[0].pos if proc.steps else 0.0

        self._push(
            duration_s=proc.total_duration_s,
            state=ArmState.RUNNING_PROCESS,
            process_index=proc_idx,
            active_arm_id=arm.arm_id,
            fluid=proc.fluid,
            rpm_start=rpm_start,
            rpm_end=rpm_end,
            flow_rate_ml_min=proc.flow_rate_ml_min,
            side_flow_rate_ml_min=proc.side_flow_rate_ml_min if arm.has_side_nozzle else 0.0,
            segments=plan.segments,
            cycle_time_s=plan.cycle_time_s,
            phase_offset_s=phase_offset_s,
            static_pos_pct=static_pct,
            step_label="Static Dispense" if static_pct is not None else "",
        )

        if plan.segments and plan.cycle_time_s > 0.0:
            end_pos_pct, _, _ = _evaluate_sweep_segments(
                plan.segments, plan.cycle_time_s, phase_offset_s + proc.total_duration_s
            )
            return arm.percent_to_angle_rad(end_pos_pct)
        return arm.percent_to_angle_rad(static_pct if static_pct is not None else 0.0)

    def build(self) -> KinematicsTimeline:
        plans = [
            _build_process_motion_plan(
                p, self.get_arm(p.arm_id), self.machine.max_nozzle_speed_mms
            )
            for p in self.recipe.processes
        ]

        prev_arm_id = 0
        prev_end_angle_rad = 0.0

        for idx, proc in enumerate(self.recipe.processes):
            arm = self.get_arm(proc.arm_id)
            plan = plans[idx]

            if idx == 0:
                phase_offset = (
                    self._enter_from_home(proc, idx, arm, plan) if arm is not None else 0.0
                )
            elif prev_arm_id == proc.arm_id and arm is not None:
                phase_offset = self._enter_same_arm(
                    proc, idx, arm, prev_end_angle_rad, plan
                )
            else:
                prev_arm = self.get_arm(prev_arm_id)
                if prev_arm is not None:
                    self._push_move(
                        ArmState.ARM_MOVE_TO_HOME,
                        idx - 1,
                        prev_arm,
                        self.recipe.processes[idx - 1].fluid,
                        prev_end_angle_rad,
                        prev_arm.home_angle_rad,
                        "Return Home",
                    )
                    arm_change_pause_s = float(self.machine.arm_change_pause_s)
                    if arm is not None and arm_change_pause_s > 0.0:
                        self._push(
                            duration_s=arm_change_pause_s,
                            state=ArmState.ARM_CHANGE_PAUSE,
                            process_index=idx,
                            active_arm_id=arm.arm_id,
                            fluid=proc.fluid,
                            start_angle_rad=arm.home_angle_rad,
                            end_angle_rad=arm.home_angle_rad,
                            step_label="Arm Change Pause",
                        )
                phase_offset = (
                    self._enter_from_home(proc, idx, arm, plan) if arm is not None else 0.0
                )

            prev_end_angle_rad = self._run_process(proc, idx, arm, plan, phase_offset)
            prev_arm_id = proc.arm_id

        final_arm = self.get_arm(prev_arm_id)
        if final_arm is not None:
            self._push_move(
                ArmState.ARM_MOVE_TO_HOME,
                len(self.recipe.processes) - 1,
                final_arm,
                self.recipe.processes[-1].fluid,
                prev_end_angle_rad,
                final_arm.home_angle_rad,
                "Return Home",
            )

        return KinematicsTimeline(
            intervals=self.intervals, machine=self.machine, spin_dir=self.recipe.spin_dir
        )


def find_incompatible_process_arms(
    recipe: Recipe,
    machine: MachineConfig,
) -> list[tuple[int, int]]:
    """Return (process_index, arm_id) pairs whose arm_id is missing from machine.arms."""
    return [
        (idx, proc.arm_id)
        for idx, proc in enumerate(recipe.processes)
        if proc.arm_id != 0 and proc.arm_id not in machine.arms
    ]


def build_kinematics_timeline(
    recipe: Recipe,
    machine: MachineConfig,
    sim_config: SimConfig,
) -> KinematicsTimeline:
    """Compile a Recipe, MachineConfig, and SimConfig into a deterministic KinematicsTimeline."""
    return _TimelineBuilder(recipe, machine, sim_config).build()


def recommended_kinematic_substeps(
    timeline: KinematicsTimeline,
    t_start_s: float,
    dt_seg_s: float,
    *,
    max_dt_s: float,
    sigma_m: float,
    max_dtheta_rad: float = 0.08,
    max_substeps: int = 128,
) -> int:
    """Choose substep count so off-center nozzle rotation per step stays continuous."""
    if dt_seg_s <= 0.0:
        return 1
    n_time = max(1, math.ceil(dt_seg_s / max(1.0e-6, float(max_dt_s))))
    omega_max = 0.0
    r_max = 0.0
    for frac in (0.0, 0.5, 1.0):
        st = timeline.sample(t_start_s + frac * dt_seg_s)
        if not st.is_spraying:
            continue
        omega = abs(float(st.omega_rad_s))
        active_positions: list[NDArray[np.float64]] = []
        if st.flow_rate_ml_min > 0.0 and st.nozzle_pos_wafer_m is not None:
            active_positions.append(st.nozzle_pos_wafer_m)
        if st.side_flow_rate_ml_min > 0.0 and st.side_nozzle_pos_wafer_m is not None:
            active_positions.append(st.side_nozzle_pos_wafer_m)
        for pos in active_positions:
            r_noz = math.hypot(float(pos[0]), float(pos[1]))
            if omega > omega_max:
                omega_max = omega
            if r_noz > r_max:
                r_max = r_noz

    n_ang = 1
    if r_max > 0.5 * max(0.0, sigma_m) and omega_max > 1.0e-6:
        dtheta_lim = (
            min(max_dtheta_rad, max(0.05, 0.8 * sigma_m / r_max))
            if sigma_m > 0.0
            else max_dtheta_rad
        )
        n_ang = max(1, math.ceil((omega_max * dt_seg_s) / dtheta_lim))

    return max(1, min(max_substeps, max(n_time, n_ang)))
