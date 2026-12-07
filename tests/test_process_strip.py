"""Unit tests for the interactive Process Strip payload & state action helpers."""

from __future__ import annotations

from eos_sim.core.models import FluidProperties, Process, SpinParams, Step
from eos_sim.ui.process_strip import (
    apply_process_strip_action,
    build_process_cards_payload,
    clone_process,
    default_new_process,
)


def _sample_processes() -> list[Process]:
    return [
        Process(
            arm_id=1,
            flow_rate_ml_min=1500.0,
            total_duration_s=10.0,
            spin_params=SpinParams(mode="Simple", rpm=300.0),
            steps=[Step(pos=-80.0, speed=20.0), Step(pos=10.0, speed=20.0)],
            fluid=FluidProperties.diw(),
        ),
        Process(
            arm_id=2,
            flow_rate_ml_min=1200.0,
            total_duration_s=8.5,
            spin_params=SpinParams(mode="Speed Ramp", start_rpm=300.0, end_rpm=1500.0),
            steps=[Step(pos=-50.0, speed=50.0)],
            fluid=FluidProperties.dhf(),
        ),
        Process(
            arm_id=0,
            flow_rate_ml_min=0.0,
            total_duration_s=5.0,
            spin_params=SpinParams(mode="Simple", rpm=1000.0),
            fluid=FluidProperties.ipa(),
        ),
    ]


class TestProcessStripPayload:
    def test_build_payload_formats_cards_and_clamps_selection(self) -> None:
        procs = _sample_processes()
        payload = build_process_cards_payload(procs, selected_idx=99)

        assert payload["selected_index"] == 2
        cards = payload["cards"]
        assert len(cards) == 3

        assert cards[0]["process_number"] == 1
        assert cards[0]["arm_label"] == "Arm 1"
        assert cards[0]["is_dry"] is False
        assert cards[0]["fluid_label"] == "DIW"
        assert cards[0]["rpm_label"] == "300 RPM"
        assert cards[0]["time_label"] == "10.0 s"
        assert cards[0]["selected"] is False
        assert cards[0]["can_delete"] is True

        assert cards[1]["arm_label"] == "Arm 2"
        assert cards[1]["fluid_label"] == "DHF"
        assert cards[1]["rpm_label"] == "300→1500 RPM"
        assert cards[1]["time_label"] == "8.5 s"

        assert cards[2]["arm_label"] == "Dry Spin"
        assert cards[2]["is_dry"] is True
        assert cards[2]["fluid_label"] == "IPA"
        assert cards[2]["selected"] is True

    def test_single_process_disables_delete(self) -> None:
        payload = build_process_cards_payload([default_new_process()], selected_idx=0)
        assert payload["cards"][0]["can_delete"] is False


class TestProcessStripActions:
    def test_select_clamps_index_without_mutation(self) -> None:
        procs = _sample_processes()
        new_sel, mutated = apply_process_strip_action(procs, 0, {"type": "select", "index": 1})
        assert new_sel == 1
        assert mutated is False

        new_sel, mutated = apply_process_strip_action(procs, 1, {"type": "select", "index": 50})
        assert new_sel == 2
        assert mutated is False

    def test_insert_at_left_middle_and_right_edges(self) -> None:
        procs = _sample_processes()

        # Insert at beginning (slot 0)
        sel, mutated = apply_process_strip_action(procs, 1, {"type": "insert", "index": 0})
        assert sel == 0
        assert mutated is True
        assert len(procs) == 4
        assert procs[0].arm_id == 0
        assert procs[0].fluid.name == "DIW"
        assert procs[0].fluid == FluidProperties.diw()

        # Insert in middle (slot 2)
        sel, mutated = apply_process_strip_action(procs, 0, {"type": "insert", "index": 2})
        assert sel == 2
        assert mutated is True
        assert len(procs) == 5

        # Insert at far right (slot len)
        sel, mutated = apply_process_strip_action(procs, 0, {"type": "insert", "index": 99})
        assert sel == 5
        assert mutated is True
        assert len(procs) == 6

    def test_duplicate_deep_copies_process_and_selects_clone(self) -> None:
        procs = _sample_processes()
        sel, mutated = apply_process_strip_action(procs, 0, {"type": "duplicate", "index": 0})
        assert sel == 1
        assert mutated is True
        assert len(procs) == 4
        assert procs[1] == procs[0]

        # Mutate clone to ensure no shared mutable state
        procs[1].fluid.viscosity_mpa_s = 9.9
        procs[1].steps.append(Step(pos=42.0, speed=10.0))
        assert procs[0].fluid.viscosity_mpa_s != 9.9
        assert len(procs[0].steps) == 2

    def test_clone_process_preserves_fields(self) -> None:
        orig = _sample_processes()[1]
        copied = clone_process(orig)
        assert copied == orig
        assert copied is not orig
        assert copied.fluid is not orig.fluid
        assert copied.steps is not orig.steps

    def test_delete_adjusts_selection_and_guards_last_process(self) -> None:
        procs = _sample_processes()

        # Delete earlier step shifts selected index left
        sel, mutated = apply_process_strip_action(procs, 2, {"type": "delete", "index": 0})
        assert sel == 1
        assert mutated is True
        assert len(procs) == 2

        # Delete currently selected last step clamps to new last
        sel, mutated = apply_process_strip_action(procs, 1, {"type": "delete", "index": 1})
        assert sel == 0
        assert mutated is True
        assert len(procs) == 1

        # Deleting the only remaining process is rejected
        sel, mutated = apply_process_strip_action(procs, 0, {"type": "delete", "index": 0})
        assert sel == 0
        assert mutated is False
        assert len(procs) == 1

    def test_reorder_forward_backward_and_noop(self) -> None:
        procs = _sample_processes()
        names = [p.fluid.name for p in procs]
        assert names == ["DIW", "DHF", "IPA"]

        # Drag index 0 to right-most slot 3 -> moves to index 2
        sel, mutated = apply_process_strip_action(
            procs, 0, {"type": "reorder", "from_index": 0, "to_index": 3}
        )
        assert sel == 2
        assert mutated is True
        assert [p.fluid.name for p in procs] == ["DHF", "IPA", "DIW"]

        # Drag index 2 back to slot 0 -> moves to index 0
        sel, mutated = apply_process_strip_action(
            procs, 2, {"type": "reorder", "from_index": 2, "to_index": 0}
        )
        assert sel == 0
        assert mutated is True
        assert [p.fluid.name for p in procs] == ["DIW", "DHF", "IPA"]

        # Dropping onto adjacent slot 0 or 1 for item 0 is a no-op
        sel, mutated = apply_process_strip_action(
            procs, 1, {"type": "reorder", "from_index": 0, "to_index": 1}
        )
        assert sel == 1
        assert mutated is False
        assert [p.fluid.name for p in procs] == ["DIW", "DHF", "IPA"]
