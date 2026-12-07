"""Unit tests for the interactive Nozzle Sweep Steps editor validation and state helpers."""

from __future__ import annotations

import pytest

from eos_sim.core.models import FluidProperties, Process, SpinParams, Step
from eos_sim.ui.sweep_steps_editor import (
    apply_sweep_steps_update,
    build_sweep_editor_payload,
    compute_next_step_pos,
    is_strictly_ascending_steps,
    validate_and_build_steps,
)


def _sample_process() -> Process:
    return Process(
        arm_id=1,
        flow_rate_ml_min=1500.0,
        total_duration_s=10.0,
        spin_params=SpinParams(mode="Simple", rpm=300.0),
        steps=[Step(pos=-50.0, speed=0.0), Step(pos=10.0, speed=80.0)],
        fluid=FluidProperties.diw(),
    )


class TestStrictlyAscendingValidation:
    def test_is_strictly_ascending_steps(self) -> None:
        assert is_strictly_ascending_steps([Step(-80.0, 10.0), Step(-10.0, 50.0), Step(20.0, 0.0)])
        assert is_strictly_ascending_steps([Step(0.0, 20.0)])
        assert is_strictly_ascending_steps([])
        assert not is_strictly_ascending_steps([Step(-50.0, 0.0), Step(-50.0, 20.0)])
        assert not is_strictly_ascending_steps([Step(-50.0, 0.0), Step(-70.0, 90.0)])

    def test_validate_and_build_steps_accepts_and_clamps_valid_ascending(self) -> None:
        steps, err = validate_and_build_steps(
            [
                {"pos": -120.0, "speed": -5.0},
                {"pos": 0.0, "speed": 50.0},
                {"pos": 150.0, "speed": 140.0},
            ]
        )
        assert err is None
        assert steps == [
            Step(pos=-100.0, speed=0.0),
            Step(pos=0.0, speed=50.0),
            Step(pos=100.0, speed=100.0),
        ]

    def test_validate_and_build_steps_rejects_equal_descending_or_empty(self) -> None:
        steps, err = validate_and_build_steps([{"pos": -50.0, "speed": 0.0}, {"pos": -70.0, "speed": 90.0}])
        assert steps is None
        assert err is not None and "must be >" in err

        steps_eq, err_eq = validate_and_build_steps([{"pos": 10.0, "speed": 20.0}, {"pos": 10.0, "speed": 40.0}])
        assert steps_eq is None
        assert err_eq is not None

        steps_empty, err_empty = validate_and_build_steps([])
        assert steps_empty is None
        assert err_empty is not None


class TestNextStepInsertionAndPayload:
    def test_compute_next_step_pos_cases(self) -> None:
        assert compute_next_step_pos([]) == (0, 0.0)
        assert compute_next_step_pos([Step(-50.0, 20.0), Step(20.0, 80.0)]) == (2, 30.0)
        assert compute_next_step_pos([Step(95.0, 20.0)]) == (1, 100.0)
        assert compute_next_step_pos([Step(-60.0, 20.0), Step(100.0, 50.0)]) == (0, -70.0)

        # Spans [-100, 100]: inserts into largest gap midpoint
        ins = compute_next_step_pos([Step(-100.0, 10.0), Step(-80.0, 50.0), Step(100.0, 10.0)])
        assert ins == (2, 10.0)

        # Tiny sub-gap at edge
        ins_tight = compute_next_step_pos([Step(99.5, 10.0)])
        assert ins_tight is not None
        assert ins_tight[0] == 1
        assert ins_tight[1] == pytest.approx(99.75)

        # Saturated grid with < 0.1 gap returns None
        saturated = [Step(pos=-100.0 + i * 0.05, speed=10.0) for i in range(4001)]
        assert compute_next_step_pos(saturated) is None

    def test_build_sweep_editor_payload_and_apply_update(self) -> None:
        empty_payload = build_sweep_editor_payload([], process_index=2)
        assert empty_payload == {"process_index": 2, "steps": [{"pos": 0.0, "speed": 0.0}]}

        proc = _sample_process()
        ok = apply_sweep_steps_update(
            proc,
            {"steps": [{"pos": -60.0, "speed": 10.0}, {"pos": 40.0, "speed": 90.0}]},
        )
        assert ok is True
        assert proc.steps == [Step(-60.0, 10.0), Step(40.0, 90.0)]

        # Invalid descending payload must not overwrite existing proc.steps
        rejected = apply_sweep_steps_update(
            proc,
            {"steps": [{"pos": 50.0, "speed": 10.0}, {"pos": 20.0, "speed": 90.0}]},
        )
        assert rejected is False
        assert proc.steps == [Step(-60.0, 10.0), Step(40.0, 90.0)]
