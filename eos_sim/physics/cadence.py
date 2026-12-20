"""Shared step-cadence, keyframe, and streaming callback recorder for coupled physics modules."""

from __future__ import annotations

from typing import Callable, Generic, Protocol, TypeVar

from eos_sim.core.config import SimConfigSI
from eos_sim.core.kinematics import KinematicsState


class _HasTime(Protocol):
    @property
    def time_s(self) -> float: ...


TKeyframe = TypeVar("TKeyframe", bound=_HasTime)


def to_nozzle_mm_tuple(kin_state: KinematicsState) -> tuple[float, float] | None:
    """Convert optional wafer-frame nozzle position array to an immutable (x, y) tuple."""
    if kin_state.nozzle_pos_wafer_mm is None:
        return None
    return (float(kin_state.nozzle_pos_wafer_mm[0]), float(kin_state.nozzle_pos_wafer_mm[1]))


def to_side_nozzle_mm_tuple(kin_state: KinematicsState) -> tuple[float, float] | None:
    """Convert optional wafer-frame side nozzle position array to an immutable (x, y) tuple."""
    if kin_state.side_nozzle_pos_wafer_mm is None:
        return None
    return (
        float(kin_state.side_nozzle_pos_wafer_mm[0]),
        float(kin_state.side_nozzle_pos_wafer_mm[1]),
    )


def _advance_cadence(next_t: float, elapsed_s: float, interval_s: float) -> float:
    while next_t <= elapsed_s + 1.0e-12:
        next_t += interval_s
    return next_t


class StepCadenceRecorder(Generic[TKeyframe]):
    """Tracks elapsed time, log timestamps, keyframes, and streaming callbacks across substeps."""

    def __init__(
        self,
        *,
        record_keyframes: bool = True,
        frame_callback: Callable[[TKeyframe], None] | None = None,
        frame_callback_fps: float | None = None,
    ) -> None:
        self._record_keyframes = record_keyframes
        self._frame_callback = frame_callback
        self._frame_callback_fps = frame_callback_fps

        self.elapsed_s: float = 0.0
        self.last_rpm: float = 0.0
        self.last_nozzle_mm: tuple[float, float] | None = None
        self.last_side_nozzle_mm: tuple[float, float] | None = None
        self.time_history: list[float] = []
        self.keyframes: list[TKeyframe] = []

        self._next_log_s: float = 0.0
        self._next_kf_s: float = 0.0
        self._next_cb_s: float = 0.0

    def _callback_interval_s(self, sim_config_si: SimConfigSI) -> float:
        cb_fps = (
            self._frame_callback_fps
            if self._frame_callback_fps is not None
            else sim_config_si.output_fps
        )
        return 1.0 / max(1.0e-6, cb_fps)

    def start(
        self,
        kin_state: KinematicsState,
        sim_config_si: SimConfigSI,
        make_keyframe: Callable[
            [float, float, tuple[float, float] | None, tuple[float, float] | None], TKeyframe
        ],
    ) -> None:
        """Initialize t=0.0 history and emit initial keyframe/callback if enabled."""
        self.time_history = [0.0]
        self.last_nozzle_mm = to_nozzle_mm_tuple(kin_state)
        self.last_side_nozzle_mm = to_side_nozzle_mm_tuple(kin_state)
        self._next_log_s = sim_config_si.report_log_interval_s

        kf_interval = 1.0 / max(1.0e-6, sim_config_si.keyframe_fps)
        cb_interval = self._callback_interval_s(sim_config_si)

        if self._record_keyframes or self._frame_callback is not None:
            kf0 = make_keyframe(0.0, kin_state.rpm, self.last_nozzle_mm, self.last_side_nozzle_mm)
            if self._record_keyframes:
                self.keyframes.append(kf0)
                self._next_kf_s = kf_interval
            if self._frame_callback is not None:
                self._frame_callback(kf0)
                self._next_cb_s = cb_interval

    def record_step(
        self,
        dt_s: float,
        kin_state: KinematicsState,
        sim_config_si: SimConfigSI,
        make_keyframe: Callable[
            [float, float, tuple[float, float] | None, tuple[float, float] | None], TKeyframe
        ],
    ) -> bool:
        """Advance elapsed time and emit scheduled log/keyframe/callback entries.

        Returns True when a report-log timestamp was recorded on this step.
        """
        self.elapsed_s += float(dt_s)
        self.last_rpm = kin_state.rpm
        self.last_nozzle_mm = to_nozzle_mm_tuple(kin_state)
        self.last_side_nozzle_mm = to_side_nozzle_mm_tuple(kin_state)

        logged = False
        if self.elapsed_s + 1.0e-12 >= self._next_log_s:
            self.time_history.append(self.elapsed_s)
            self._next_log_s = _advance_cadence(
                self._next_log_s, self.elapsed_s, sim_config_si.report_log_interval_s
            )
            logged = True

        need_kf = self._record_keyframes and (self.elapsed_s + 1.0e-12 >= self._next_kf_s)
        need_cb = self._frame_callback is not None and (
            self.elapsed_s + 1.0e-12 >= self._next_cb_s
        )
        if need_kf or need_cb:
            kf = make_keyframe(
                self.elapsed_s, self.last_rpm, self.last_nozzle_mm, self.last_side_nozzle_mm
            )
            if need_kf:
                self.keyframes.append(kf)
                kf_interval = 1.0 / max(1.0e-6, sim_config_si.keyframe_fps)
                self._next_kf_s = _advance_cadence(self._next_kf_s, self.elapsed_s, kf_interval)
            if need_cb and self._frame_callback is not None:
                self._frame_callback(kf)
                cb_interval = self._callback_interval_s(sim_config_si)
                self._next_cb_s = _advance_cadence(self._next_cb_s, self.elapsed_s, cb_interval)

        return logged

    def finalize(
        self,
        make_keyframe: Callable[
            [float, float, tuple[float, float] | None, tuple[float, float] | None], TKeyframe
        ],
    ) -> bool:
        """Flush trailing time_history and keyframe entries if needed.

        Returns True when a trailing timestamp was appended to time_history.
        """
        logged_trailing = False
        if not self.time_history or self.elapsed_s > self.time_history[-1] + 1.0e-12:
            self.time_history.append(self.elapsed_s)
            logged_trailing = True

        if self._record_keyframes and (
            not self.keyframes or self.elapsed_s > self.keyframes[-1].time_s + 1.0e-12
        ):
            self.keyframes.append(
                make_keyframe(
                    self.elapsed_s, self.last_rpm, self.last_nozzle_mm, self.last_side_nozzle_mm
                )
            )

        return logged_trailing
