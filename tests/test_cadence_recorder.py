"""Unit tests for StepCadenceRecorder cadence schedules, trailing flush, and zero-step runs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import ArmState, KinematicsState
from eos_sim.physics.cadence import StepCadenceRecorder


@dataclass(frozen=True)
class _DummyKeyframe:
    time_s: float
    rpm: float
    nozzle_mm: tuple[float, float] | None


def _dummy_kin(
    time_s: float = 0.0,
    rpm: float = 500.0,
    nozzle_mm: tuple[float, float] | None = (10.0, -5.0),
) -> KinematicsState:
    return KinematicsState(
        time_s=time_s,
        state=ArmState.RUNNING_PROCESS,
        process_index=0,
        active_arm_id=1,
        is_spraying=True,
        flow_rate_ml_min=1000.0,
        flow_rate_m3_s=1.0e-5,
        rpm=rpm,
        omega_rad_s=0.0,
        wafer_angle_rad=0.0,
        nozzle_pos_chamber_mm=None,
        nozzle_pos_wafer_mm=(
            np.array(nozzle_mm, dtype=np.float64) if nozzle_mm is not None else None
        ),
        nozzle_speed_mms=0.0,
        step_label="sweep",
        fluid=None,
    )


def _make_kf(
    time_s: float,
    rpm: float,
    nozzle_mm: tuple[float, float] | None,
    _side_nozzle_mm: tuple[float, float] | None = None,
) -> _DummyKeyframe:
    return _DummyKeyframe(time_s=time_s, rpm=rpm, nozzle_mm=nozzle_mm)


class TestStepCadenceRecorder:
    def test_emits_t0_and_independent_kf_vs_callback_schedules_with_trailing_flush(self) -> None:
        cfg_si = SimConfig(
            report_log_interval_s=0.1,
            keyframe_fps=5.0,
            output_fps=10.0,
        ).to_si()
        cb_frames: list[_DummyKeyframe] = []
        rec = StepCadenceRecorder[_DummyKeyframe](
            record_keyframes=True,
            frame_callback=cb_frames.append,
            frame_callback_fps=10.0,
        )

        rec.start(_dummy_kin(0.0, rpm=300.0), cfg_si, _make_kf)
        assert rec.time_history == [0.0]
        assert len(rec.keyframes) == 1
        assert len(cb_frames) == 1
        assert rec.keyframes[0].time_s == pytest.approx(0.0)

        # Advance in 0.05s steps up to 0.25s (ends off the 0.2s keyframe grid)
        logged_flags = []
        for idx in range(5):
            t_end = (idx + 1) * 0.05
            logged_flags.append(
                rec.record_step(
                    0.05,
                    _dummy_kin(t_end, rpm=400.0 + idx * 10.0, nozzle_mm=(float(idx), 2.0)),
                    cfg_si,
                    _make_kf,
                )
            )

        assert logged_flags == [False, True, False, True, False]
        assert rec.time_history == pytest.approx([0.0, 0.1, 0.2])
        # Keyframes at t=0.0 and t=0.2 (5 fps); callbacks at t=0.0, 0.1, 0.2 (10 fps)
        assert [k.time_s for k in rec.keyframes] == pytest.approx([0.0, 0.2])
        assert [k.time_s for k in cb_frames] == pytest.approx([0.0, 0.1, 0.2])

        flushed = rec.finalize(_make_kf)
        assert flushed is True
        assert rec.time_history == pytest.approx([0.0, 0.1, 0.2, 0.25])
        assert [k.time_s for k in rec.keyframes] == pytest.approx([0.0, 0.2, 0.25])
        assert rec.keyframes[-1].nozzle_mm == (4.0, 2.0)

        # Second finalize on already-flushed end timestamp is a no-op
        assert rec.finalize(_make_kf) is False

    def test_zero_step_finalize_emits_single_t0_entry(self) -> None:
        rec = StepCadenceRecorder[_DummyKeyframe](record_keyframes=True)
        flushed = rec.finalize(_make_kf)
        assert flushed is True
        assert rec.time_history == [0.0]
        assert len(rec.keyframes) == 1
        assert rec.keyframes[0].time_s == pytest.approx(0.0)
        assert rec.keyframes[0].nozzle_mm is None
