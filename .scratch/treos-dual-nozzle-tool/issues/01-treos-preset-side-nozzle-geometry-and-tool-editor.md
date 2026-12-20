# 01: TREOS Tool Preset, Side-Nozzle Geometry & Physics Setup Tool Editor

**What to build:** Support tools with flexible arm counts (`arm_id >= 1`) and optional side-nozzle geometry on any `DispenseArm`, add the built-in `TREOS` `MachineConfig` preset, automatically seed missing built-in presets into existing user `presets.json` files without overwriting custom presets, and upgrade the Physics Setup → Tool tab so users can dynamically add/remove arms (keeping at least 1) and toggle/edit optional side-nozzle parameters per arm.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

## Acceptance Criteria

- [ ] `DispenseArm` allows flexible `arm_id >= 1` (removing the hard-coded `{1, 2, 3}` limit) and supports optional side-nozzle fields: `side_arm_length_mm`, `side_arm_angle_offset_deg`, and `side_arm_branch_dist_mm`, with validation and backward-compatible JSON serialization/deserialization (omitted fields default to `None`).
- [ ] Side-nozzle geometry helper computes chamber coordinates from main arm angle $\theta$:
  - `branch = pivot + side_arm_branch_dist * [cos(θ), sin(θ)]`
  - `side_tip = branch + side_arm_length * [cos(θ + deg2rad(offset)), sin(θ + deg2rad(offset))]`
  and matches the TREOS Home configuration (branch `(264.1, 26.09)` mm, side tip `(196.72, 64.99)` mm).
- [ ] Built-in `TREOS` `MachineConfig` preset is registered with 2 arms:
  - Arm 1: `pivot=(-264.1, -189.41)` mm, `arm_length=325.0` mm, `home=(-264.1, 135.59)` mm, wafer-edge sweep endpoints matching EOS convention.
  - Arm 2: `pivot=(264.1, -189.41)` mm, `arm_length=325.0` mm, `home=(264.1, 135.59)` mm, `side_arm_length_mm=77.8`, `side_arm_angle_offset_deg=60.0`, `side_arm_branch_dist_mm=215.5`, symmetric wafer-edge sweep endpoints.
  - Machine speed and nozzle defaults inherit from EOS (`max_nozzle_speed_mms=250.0`, etc.).
- [ ] Loading an existing `~/.eos_sim/presets.json` automatically seeds the missing built-in `TREOS` tool preset without overwriting or deleting existing user-customized presets.
- [ ] Physics Setup → Tool tab allows adding a new arm, deleting an arm (enforcing at least 1 arm remains), and toggling "Has Side Nozzle" on each arm to edit `side_arm_length_mm`, `side_arm_angle_offset_deg`, and `side_arm_branch_dist_mm`.
- [ ] Unit tests cover side-nozzle geometry, `TREOS` preset endpoints, JSON round-trip & backward compatibility, auto-seeding of existing `presets.json`, and Tool editor view-model operations.
