"""Tests for continuous and sub-step circular-arc nozzle kinematics."""

from __future__ import annotations

from dataclasses import replace
import math
import numpy as np
import pytest

from eos_sim.core.config import SimConfig
from eos_sim.core.kinematics import (
    ArmState,
    KinematicsState,
    KinematicsTimeline,
    MotionSegment,
    build_kinematics_timeline,
    recommended_kinematic_substeps,
)
from eos_sim.core.models import (
    FluidProperties,
    MachineConfig,
    Process,
    Recipe,
    SpinParams,
    Step,
)


def _sweep_recipe(arm_id: int = 1, start_from_center: bool = False) -> Recipe:
    return Recipe(
        name="sweep_test",
        spin_dir="ccw",
        processes=[
            Process(
                arm_id=arm_id,
                flow_rate_ml_min=1500.0,
                total_duration_s=6.0,
                spin_params=SpinParams(mode="Simple", rpm=300.0),
                start_from_center=start_from_center,
                steps=[
                    Step(pos=-80.0, speed=20.0),
                    Step(pos=-20.0, speed=100.0),
                    Step(pos=40.0, speed=20.0),
                ],
            )
        ],
    )


class TestSubstepArcKinematics:
    def test_substeps_advance_smoothly_along_circular_arc(self) -> None:
        machine = MachineConfig.eos()
        cfg = SimConfig()
        recipe = _sweep_recipe(arm_id=1)
        timeline = build_kinematics_timeline(recipe, machine, cfg)

        # Find first RUNNING_PROCESS interval
        run_iv = next(iv for iv in timeline.intervals if iv.state == ArmState.RUNNING_PROCESS)
        t_mid = run_iv.t_start_s + 0.3

        substeps = timeline.sample_substeps(t_mid, dt_s=0.1, n_substeps=10)
        assert len(substeps) == 10
        assert all(isinstance(s, KinematicsState) for s in substeps)

        arm = machine.arms[1]
        positions = []
        for s in substeps:
            assert s.state == ArmState.RUNNING_PROCESS
            assert s.is_spraying is True
            assert s.nozzle_pos_chamber_mm is not None
            assert s.nozzle_pos_wafer_mm is not None
            assert s.nozzle_speed_mms <= machine.max_nozzle_speed_mms + 1e-9
            # Strictly on the circular arc of radius arm_length_mm
            dist_from_pivot = np.linalg.norm(s.nozzle_pos_chamber_mm - arm.pivot_np)
            assert dist_from_pivot == pytest.approx(arm.arm_length_mm, abs=1e-9)
            positions.append(s.nozzle_pos_chamber_mm)

        # Every consecutive sub-step strictly advances (no v1 prev == last freeze)
        diffs = [np.linalg.norm(positions[i + 1] - positions[i]) for i in range(len(positions) - 1)]
        assert all(d > 1e-4 for d in diffs)

    def test_wafer_frame_rotation_and_dt_invariance(self) -> None:
        machine = MachineConfig.eos()
        cfg = SimConfig()
        recipe = _sweep_recipe(arm_id=2)
        timeline = build_kinematics_timeline(recipe, machine, cfg)

        run_iv = next(iv for iv in timeline.intervals if iv.state == ArmState.RUNNING_PROCESS)
        t_probe = run_iv.t_start_s + 1.25

        s_direct = timeline.sample(t_probe)
        substeps = timeline.sample_substeps(t_probe - 0.05, dt_s=0.05, n_substeps=5)
        s_end_sub = substeps[-1]

        assert s_end_sub.time_s == pytest.approx(s_direct.time_s)
        assert s_end_sub.wafer_angle_rad == pytest.approx(s_direct.wafer_angle_rad)
        assert s_direct.nozzle_pos_chamber_mm is not None
        assert s_direct.nozzle_pos_wafer_mm is not None
        assert np.allclose(s_end_sub.nozzle_pos_chamber_mm, s_direct.nozzle_pos_chamber_mm)

        # Verify chamber -> wafer frame inverse rotation by -wafer_angle_rad
        c = math.cos(s_direct.wafer_angle_rad)
        s = math.sin(s_direct.wafer_angle_rad)
        cx, cy = s_direct.nozzle_pos_chamber_mm
        expected_wx = cx * c + cy * s
        expected_wy = -cx * s + cy * c
        assert s_direct.nozzle_pos_wafer_mm == pytest.approx([expected_wx, expected_wy], abs=1e-9)
        assert s_direct.nozzle_pos_chamber_m == pytest.approx(
            s_direct.nozzle_pos_chamber_mm * 1e-3, abs=1e-12
        )
        assert s_direct.nozzle_pos_wafer_m == pytest.approx(
            s_direct.nozzle_pos_wafer_mm * 1e-3, abs=1e-12
        )
        assert s_direct.nozzle_speed_ms == pytest.approx(s_direct.nozzle_speed_mms * 1e-3)


class TestMachineSpeedAndAllThreeArms:
    def test_eos_vs_dns_speed_scaling(self) -> None:
        cfg = SimConfig()
        recipe = _sweep_recipe(arm_id=1)
        tl_eos = build_kinematics_timeline(recipe, MachineConfig.eos(), cfg)
        tl_dns = build_kinematics_timeline(recipe, MachineConfig.dns(), cfg)

        # Sweep cycle time scales inversely with max_nozzle_speed_mms
        run_eos = next(iv for iv in tl_eos.intervals if iv.state == ArmState.RUNNING_PROCESS)
        run_dns = next(iv for iv in tl_dns.intervals if iv.state == ArmState.RUNNING_PROCESS)
        assert run_dns.cycle_time_s / run_eos.cycle_time_s == pytest.approx(250.0 / 366.0)

        # Transition from home scales inversely with speed (for large arc > 0.05s floor)
        home_eos = next(iv for iv in tl_eos.intervals if iv.state == ArmState.ARM_MOVE_FROM_HOME)
        home_dns = next(iv for iv in tl_dns.intervals if iv.state == ArmState.ARM_MOVE_FROM_HOME)
        assert (home_dns.duration_s) / (home_eos.duration_s) == pytest.approx(250.0 / 366.0)

    @pytest.mark.parametrize("arm_id", [1, 2, 3])
    def test_all_three_arms_execute_full_lifecycle(self, arm_id: int) -> None:
        machine = MachineConfig.eos()
        cfg = SimConfig()
        recipe = _sweep_recipe(arm_id=arm_id)
        timeline = build_kinematics_timeline(recipe, machine, cfg)

        states = [iv.state for iv in timeline.intervals]
        assert states == [
            ArmState.ARM_MOVE_FROM_HOME,
            ArmState.RUNNING_PROCESS,
            ArmState.ARM_MOVE_TO_HOME,
        ]

        # Only RUNNING_PROCESS sprays
        s_move = timeline.sample(timeline.intervals[0].t_start_s + 0.01)
        assert s_move.is_spraying is False
        assert s_move.flow_rate_ml_min == pytest.approx(0.0)
        assert s_move.active_arm_id == arm_id

        s_run = timeline.sample(timeline.intervals[1].t_start_s + 0.5)
        assert s_run.is_spraying is True
        assert s_run.flow_rate_ml_min == pytest.approx(1500.0)
        assert s_run.active_arm_id == arm_id

        # End of timeline returns to home position
        s_end = timeline.sample(timeline.total_duration_s)
        assert s_end.nozzle_pos_chamber_mm is not None
        assert np.allclose(s_end.nozzle_pos_chamber_mm, machine.arms[arm_id].home_np, atol=1e-6)


class TestStartFromCenterAndMultiProcess:
    def test_start_from_center_sequence_and_pause(self) -> None:
        machine = MachineConfig.eos()
        cfg = SimConfig()
        recipe = _sweep_recipe(arm_id=3, start_from_center=True)
        timeline = build_kinematics_timeline(recipe, machine, cfg)

        states = [iv.state for iv in timeline.intervals]
        # Entry from home goes directly to center, so no redundant MOVING_TO_CENTER_ARC dwell
        assert states == [
            ArmState.ARM_MOVE_FROM_HOME,
            ArmState.PAUSE_AT_CENTER,
            ArmState.MOVING_FROM_CENTER_TO_START,
            ArmState.RUNNING_PROCESS,
            ArmState.ARM_MOVE_TO_HOME,
        ]

        pause_iv = next(iv for iv in timeline.intervals if iv.state == ArmState.PAUSE_AT_CENTER)
        assert pause_iv.duration_s == pytest.approx(0.8)

        s_pause = timeline.sample(pause_iv.t_start_s + 0.4)
        assert s_pause.is_spraying is False
        assert s_pause.nozzle_pos_chamber_mm is not None
        assert np.allclose(
            s_pause.nozzle_pos_chamber_mm, machine.arms[3].center_coords_mm, atol=1e-6
        )

    def test_same_arm_consecutive_transitions(self) -> None:
        machine = replace(MachineConfig.eos(), center_pause_s=0.5)
        cfg = SimConfig()
        p1 = Process(
            arm_id=1,
            flow_rate_ml_min=1000.0,
            total_duration_s=2.0,
            steps=[Step(pos=-80.0, speed=50.0), Step(pos=20.0, speed=50.0)],
        )
        p2 = Process(
            arm_id=1,
            flow_rate_ml_min=1000.0,
            total_duration_s=2.0,
            start_from_center=False,
            steps=[Step(pos=-60.0, speed=50.0), Step(pos=10.0, speed=50.0)],
        )
        p3 = Process(
            arm_id=1,
            flow_rate_ml_min=1000.0,
            total_duration_s=2.0,
            start_from_center=True,
            steps=[Step(pos=-70.0, speed=50.0), Step(pos=20.0, speed=50.0)],
        )
        timeline = build_kinematics_timeline(Recipe(processes=[p1, p2, p3]), machine, cfg)
        states = [iv.state for iv in timeline.intervals]
        assert ArmState.ARM_MOVE_TO_START in states
        assert ArmState.MOVING_TO_CENTER_ARC in states

    def test_multi_process_arm_change_fluid_switch_and_dry_spin(self) -> None:
        machine = replace(MachineConfig.dns(), arm_change_pause_s=1.0)
        cfg = SimConfig()
        p1 = Process(
            arm_id=1,
            flow_rate_ml_min=1000.0,
            total_duration_s=3.0,
            spin_params=SpinParams(mode="Simple", rpm=300.0),
            steps=[Step(pos=-50.0, speed=50.0), Step(pos=10.0, speed=50.0)],
            fluid=FluidProperties.dhf(),
        )
        p2 = Process(
            arm_id=3,
            flow_rate_ml_min=1200.0,
            total_duration_s=3.0,
            spin_params=SpinParams(mode="Simple", rpm=500.0),
            steps=[Step(pos=-60.0, speed=40.0), Step(pos=20.0, speed=40.0)],
            fluid=FluidProperties.diw(),
        )
        p3 = Process(
            arm_id=0,
            flow_rate_ml_min=0.0,
            total_duration_s=4.0,
            spin_params=SpinParams(mode="Speed Ramp", start_rpm=500.0, end_rpm=1500.0),
            steps=[],
            fluid=FluidProperties.ipa(),
        )
        recipe = Recipe(name="etch_rinse_dry", spin_dir="cw", processes=[p1, p2, p3])
        timeline = build_kinematics_timeline(recipe, machine, cfg)

        # Verify Arm 1 -> Home -> Pause -> Arm 3 -> Home -> Dry Spin (arm_id=0)
        assert any(iv.state == ArmState.ARM_CHANGE_PAUSE for iv in timeline.intervals)

        run_intervals = [iv for iv in timeline.intervals if iv.state == ArmState.RUNNING_PROCESS]
        assert len(run_intervals) == 3

        s1 = timeline.sample(run_intervals[0].t_start_s + 0.5)
        assert s1.active_arm_id == 1
        assert s1.fluid is not None and s1.fluid.name == "DHF"
        assert s1.omega_rad_s < 0.0  # cw is negative

        s2 = timeline.sample(run_intervals[1].t_start_s + 0.5)
        assert s2.active_arm_id == 3
        assert s2.fluid is not None and s2.fluid.name == "DIW"

        # Dry spin: arm_id=0, zero flow, no nozzle pos, linear RPM ramp
        dry_mid_t = run_intervals[2].t_start_s + 2.0
        s3 = timeline.sample(dry_mid_t)
        assert s3.active_arm_id == 0
        assert s3.is_spraying is False
        assert s3.flow_rate_ml_min == pytest.approx(0.0)
        assert s3.nozzle_pos_chamber_mm is None
        assert s3.nozzle_pos_wafer_mm is None
        assert s3.rpm == pytest.approx(1000.0)
        assert s3.omega_rad_s == pytest.approx(-(1000.0 / 60.0) * 2.0 * math.pi)

    def test_recommended_kinematic_substeps_scales_for_offcenter_spray(self) -> None:
        machine = MachineConfig.eos()
        cfg = SimConfig()

        offcenter = Recipe(
            name="offcenter",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=2.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=-80.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                )
            ],
        )
        tl_off = build_kinematics_timeline(offcenter, machine, cfg)
        run_iv = next(iv for iv in tl_off.intervals if iv.state == ArmState.RUNNING_PROCESS)
        n_off = recommended_kinematic_substeps(
            tl_off,
            run_iv.t_start_s + 0.1,
            0.0833,
            max_dt_s=0.02,
            sigma_m=0.005,
        )
        assert n_off >= 25

        center_or_dry = Recipe(
            name="center_and_dry",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=1,
                    flow_rate_ml_min=1500.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                ),
                Process(
                    arm_id=0,
                    flow_rate_ml_min=0.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=1000.0),
                    steps=[],
                    fluid=FluidProperties.diw(),
                ),
            ],
        )
        tl_cd = build_kinematics_timeline(center_or_dry, machine, cfg)
        runs = [iv for iv in tl_cd.intervals if iv.state == ArmState.RUNNING_PROCESS]
        assert (
            recommended_kinematic_substeps(
                tl_cd, runs[0].t_start_s + 0.1, 0.0833, max_dt_s=0.02, sigma_m=0.005
            )
            == 5
        )
        assert (
            recommended_kinematic_substeps(
                tl_cd, runs[1].t_start_s + 0.1, 0.0833, max_dt_s=0.02, sigma_m=0.005
            )
            == 5
        )


class TestDualNozzleKinematics:
    def test_treos_arm2_main_side_both_and_same_arm_transitions(self) -> None:
        machine = MachineConfig.treos()
        arm2 = machine.arms[2]
        cfg = SimConfig()
        recipe = Recipe(
            name="treos_seq",
            spin_dir="ccw",
            processes=[
                Process(
                    arm_id=2,
                    flow_rate_ml_min=1000.0,
                    side_flow_rate_ml_min=0.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                ),
                Process(
                    arm_id=2,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=500.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                ),
                Process(
                    arm_id=2,
                    flow_rate_ml_min=1200.0,
                    side_flow_rate_ml_min=400.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=0.0, speed=0.0)],
                    fluid=FluidProperties.diw(),
                ),
            ],
        )
        tl = build_kinematics_timeline(recipe, machine, cfg)
        runs = [iv for iv in tl.intervals if iv.state == ArmState.RUNNING_PROCESS]
        assert len(runs) == 3

        # Only one return-to-home at the very end; none between the 3 same-arm processes.
        home_moves = [iv for iv in tl.intervals if iv.state == ArmState.ARM_MOVE_TO_HOME]
        assert len(home_moves) == 1
        assert home_moves[0].t_start_s >= runs[-1].t_end_s - 1e-9

        expected_theta = arm2.percent_to_angle_rad(0.0)
        expected_main = arm2.angle_to_coords_mm(expected_theta)
        side_coords = arm2.side_nozzle_coords_mm(expected_theta)
        assert side_coords is not None
        _, expected_side = side_coords

        # Main only
        s_main = tl.sample(runs[0].t_start_s + 0.5)
        assert s_main.is_spraying is True
        assert s_main.flow_rate_ml_min == pytest.approx(1000.0)
        assert s_main.side_flow_rate_ml_min == pytest.approx(0.0)
        assert s_main.side_flow_rate_m3_s == pytest.approx(0.0)
        assert s_main.nozzle_pos_chamber_mm is not None
        assert s_main.side_nozzle_pos_chamber_mm is not None
        assert s_main.side_nozzle_pos_wafer_mm is not None
        assert s_main.side_nozzle_pos_chamber_m is not None
        assert s_main.side_nozzle_pos_wafer_m is not None
        np.testing.assert_allclose(s_main.nozzle_pos_chamber_mm, expected_main, atol=1e-6)
        np.testing.assert_allclose(s_main.side_nozzle_pos_chamber_mm, expected_side, atol=1e-6)

        # Side only
        s_side = tl.sample(runs[1].t_start_s + 0.5)
        assert s_side.is_spraying is True
        assert s_side.flow_rate_ml_min == pytest.approx(0.0)
        assert s_side.flow_rate_m3_s == pytest.approx(0.0)
        assert s_side.side_flow_rate_ml_min == pytest.approx(500.0)
        assert s_side.side_flow_rate_m3_s == pytest.approx(500.0 * 1e-6 / 60.0)

        # Both active
        s_both = tl.sample(runs[2].t_start_s + 0.5)
        assert s_both.is_spraying is True
        assert s_both.flow_rate_ml_min == pytest.approx(1200.0)
        assert s_both.side_flow_rate_ml_min == pytest.approx(400.0)

    def test_zero_both_flows_sweeps_without_spraying(self) -> None:
        machine = MachineConfig.treos()
        cfg = SimConfig()
        recipe = Recipe(
            name="zero_sweep",
            processes=[
                Process(
                    arm_id=2,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=0.0,
                    total_duration_s=2.0,
                    steps=[Step(pos=-50.0, speed=50.0), Step(pos=50.0, speed=50.0)],
                )
            ],
        )
        tl = build_kinematics_timeline(recipe, machine, cfg)
        run = next(iv for iv in tl.intervals if iv.state == ArmState.RUNNING_PROCESS)
        st = tl.sample(run.t_start_s + 0.5)
        assert st.is_spraying is False
        assert st.flow_rate_ml_min == pytest.approx(0.0)
        assert st.side_flow_rate_ml_min == pytest.approx(0.0)
        assert st.nozzle_speed_mms > 0.0

    def test_non_dual_arm_and_dry_spin_ignore_side_flow(self) -> None:
        machine = MachineConfig.treos()
        cfg = SimConfig()
        recipe = Recipe(
            name="ignore_side",
            processes=[
                Process(
                    arm_id=1,  # single-nozzle arm on TREOS
                    flow_rate_ml_min=800.0,
                    side_flow_rate_ml_min=500.0,
                    total_duration_s=1.0,
                    steps=[Step(pos=0.0, speed=0.0)],
                ),
                Process(
                    arm_id=0,  # dry spin
                    flow_rate_ml_min=800.0,
                    side_flow_rate_ml_min=500.0,
                    total_duration_s=1.0,
                ),
            ],
        )
        tl = build_kinematics_timeline(recipe, machine, cfg)
        runs = [iv for iv in tl.intervals if iv.state == ArmState.RUNNING_PROCESS]
        s_arm1 = tl.sample(runs[0].t_start_s + 0.5)
        assert s_arm1.is_spraying is True
        assert s_arm1.flow_rate_ml_min == pytest.approx(800.0)
        assert s_arm1.side_flow_rate_ml_min == pytest.approx(0.0)
        assert s_arm1.side_flow_rate_m3_s == pytest.approx(0.0)
        assert s_arm1.side_nozzle_pos_chamber_mm is None
        assert s_arm1.side_nozzle_pos_wafer_mm is None

        s_dry = tl.sample(runs[1].t_start_s + 0.5)
        assert s_dry.is_spraying is False
        assert s_dry.flow_rate_ml_min == pytest.approx(0.0)
        assert s_dry.side_flow_rate_ml_min == pytest.approx(0.0)
        assert s_dry.nozzle_pos_chamber_mm is None
        assert s_dry.side_nozzle_pos_chamber_mm is None

    def test_degenerate_steps_and_extreme_bounds_no_crash(self) -> None:
        machine = MachineConfig.treos()
        cfg = SimConfig()
        recipe = Recipe(
            name="degenerate",
            processes=[
                Process(arm_id=2, flow_rate_ml_min=1e-9, total_duration_s=0.5, steps=[]),
                Process(
                    arm_id=2,
                    flow_rate_ml_min=500.0,
                    side_flow_rate_ml_min=200.0,
                    total_duration_s=0.5,
                    start_from_center=True,
                    steps=[Step(pos=-100.0, speed=0.0), Step(pos=-100.0, speed=0.0)],
                ),
                Process(
                    arm_id=2,
                    flow_rate_ml_min=500.0,
                    side_flow_rate_ml_min=200.0,
                    total_duration_s=0.5,
                    start_from_center=False,
                    steps=[Step(pos=-100.0, speed=0.0), Step(pos=100.0, speed=0.0)],
                ),
            ],
        )
        tl = build_kinematics_timeline(recipe, machine, cfg)
        runs = [iv for iv in tl.intervals if iv.state == ArmState.RUNNING_PROCESS]
        assert len(runs) == 3
        s0 = tl.sample(runs[0].t_start_s + 0.25)
        assert s0.is_spraying is True  # tiny positive flow 1e-9 counts as active
        assert s0.nozzle_pos_chamber_mm is not None
        assert np.all(np.isfinite(s0.nozzle_pos_chamber_mm))

    def test_recommended_kinematic_substeps_considers_side_nozzle_and_extremes(self) -> None:
        machine = MachineConfig.treos()
        cfg = SimConfig()
        side_only = Recipe(
            name="side_only",
            processes=[
                Process(
                    arm_id=2,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=500.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=300.0),
                    steps=[Step(pos=machine.arms[2].center_pos_percent, speed=0.0)],
                )
            ],
        )
        tl = build_kinematics_timeline(side_only, machine, cfg)
        run = next(iv for iv in tl.intervals if iv.state == ArmState.RUNNING_PROCESS)

        # dt_seg_s = 0.0 -> 1
        assert (
            recommended_kinematic_substeps(
                tl, run.t_start_s + 0.1, 0.0, max_dt_s=0.02, sigma_m=0.005
            )
            == 1
        )
        # Main is at wafer center, but side nozzle is off-center -> scales beyond time-only (5)
        n_side = recommended_kinematic_substeps(
            tl, run.t_start_s + 0.1, 0.0833, max_dt_s=0.02, sigma_m=0.005
        )
        assert n_side > 5

        # Extreme RPM = 4000 clamps to max_substeps
        fast = Recipe(
            name="fast_rpm",
            processes=[
                Process(
                    arm_id=2,
                    flow_rate_ml_min=0.0,
                    side_flow_rate_ml_min=500.0,
                    total_duration_s=1.0,
                    spin_params=SpinParams(mode="Simple", rpm=4000.0),
                    steps=[Step(pos=machine.arms[2].center_pos_percent, speed=0.0)],
                )
            ],
        )
        tl_fast = build_kinematics_timeline(fast, machine, cfg)
        run_fast = next(iv for iv in tl_fast.intervals if iv.state == ArmState.RUNNING_PROCESS)
        n_fast = recommended_kinematic_substeps(
            tl_fast, run_fast.t_start_s + 0.1, 0.1, max_dt_s=0.02, sigma_m=0.005, max_substeps=64
        )
        assert n_fast == 64
