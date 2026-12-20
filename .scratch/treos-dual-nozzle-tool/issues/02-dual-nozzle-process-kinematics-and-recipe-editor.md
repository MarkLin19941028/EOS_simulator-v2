# 02: Dual-Nozzle Process, Kinematics Timeline & Recipe Editor Process Details

**What to build:** Enable processes to configure independent Main and Side nozzle flow rates sharing a single `FluidProperties` on dual-nozzle arms, extend the kinematics timeline to track both nozzle positions and flow rates anchored to the main arm angle $\theta$, redesign the Recipe Editor Process Details left panel into an aligned 4-row layout with dynamic arm options, keep Process Strip cards concise (`Arm 2`), and warn/block simulation when switching to a Tool that lacks an arm referenced by the active Recipe.

**Blocked by:** 01 (TREOS Tool Preset, Side-Nozzle Geometry & Physics Setup Tool Editor)

**Status:** ready-for-agent

## Acceptance Criteria

- [ ] `Process` allows `arm_id >= 0` and adds `side_flow_rate_ml_min: float = 0.0` (validated `>= 0.0`), sharing the process's `FluidProperties`. Each nozzle is active strictly when its own flow rate is `> 0`. Legacy JSON files without `side_flow_rate_ml_min` load cleanly with default `0.0`.
- [ ] `KinematicsTimeline` and `KinematicsState` expose both main and side nozzle chamber/wafer coordinates and flow rates (`mL/min` and `m³/s`). Sweep `pos`, `speed`, and `Start from Center` remain anchored to the main arm angle $\theta$.
- [ ] Consecutive processes using the same dual-nozzle arm (e.g., Main only → Side only → Both on Arm 2) are treated as same-arm transitions and do not return Home.
- [ ] Kinematic substepping (`recommended_kinematic_substeps`) considers both active nozzles when rotating off-center.
- [ ] Recipe Editor → Process Details dynamically populates `Dispense Arm` from the active Tool's arms and arranges the left panel into 4 aligned rows:
  1. `Dispense Arm` | `Fluid`
  2. `Flow Rate (mL/min)` (single-nozzle / Dry Spin), or `Main Flow Rate (mL/min)` | `Side Flow Rate (mL/min)` (dual-nozzle arm, defaulting to Main `1000.0` / Side `500.0` mL/min when switched onto a dual-nozzle arm)
  3. `Spin Mode` | `RPM` (or `Start RPM` | `End RPM` in Speed Ramp mode)
  4. `Process Time (s)`
- [ ] Process Strip cards continue displaying `Arm 2` without extra single/dual nozzle labels.
- [ ] Switching to a Tool missing a Process's `arm_id` (e.g., EOS → TREOS while a Process uses `Arm 3`) preserves the Recipe data unmodified, shows a clear warning in Process Details and Process Strip, and blocks simulation execution until resolved.
- [ ] Unit tests cover `Process` serialization/validation, kinematics sampling across Main-only / Side-only / Both / same-arm transitions, kinematic substepping, Process Strip labels, and tool-incompatibility validation.

## TDD Edge Cases & Extreme Inputs

- [ ] **Invalid / extreme flow rates**: `side_flow_rate_ml_min < 0`, `NaN`, or `inf` raises `ValueError` in `Process`; extreme large flow (`5000.0 mL/min`) and tiny positive flow (`1e-9 mL/min`) do not overflow or misclassify spray state.
- [ ] **Both nozzles zero flow (`0.0 / 0.0`)**: Arm still sweeps along its path, but `is_spraying=False` and both flow rates evaluate to `0.0`.
- [ ] **Non-dual arm or Dry Spin with `side_flow_rate_ml_min > 0`**: `arm_id = 0` forces `0.0` flow and `None` positions; single-nozzle arms (e.g., Arm 1 or EOS Arm 2) safely ignore side flow without `NoneType` errors.
- [ ] **Empty / degenerate `steps`**: `steps = []`, single-step static dispense, identical consecutive step positions (zero arc distance — no divide-by-zero), extreme arc bounds (`pos = -100.0` / `+100.0`), and `speed = 0.0` with `start_from_center` both `True` and `False`.
- [ ] **Corrupt / legacy JSON**: Legacy JSON omitting `side_flow_rate_ml_min` defaults to `0.0`; corrupt JSON with non-numeric (`"abc"`), `null`, or negative `side_flow_rate_ml_min` raises explicit validation error.
- [ ] **Cross-tool arm mismatch**: Switching from EOS (recipe using `Arm 3`) to TREOS (arms 1–2) never raises unhandled `KeyError` or mutates `proc.arm_id`, and cleanly blocks timeline build / simulation run.
- [ ] **Extreme RPM & substepping**: `rpm = 0.0`, `rpm = 4000.0`, and `dt_seg_s = 0.0` in `recommended_kinematic_substeps` account for both active nozzles without divide-by-zero or exceeding `max_substeps`.
