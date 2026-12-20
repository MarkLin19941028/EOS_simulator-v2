# 03: Dual-Nozzle Continuum Thin-Film Solver, Runner & Liquid Cache

**What to build:** Extend the continuum thin-film solver (including its Numba CFL kernels and thermal/viscosity updates), simulation runner/keyframes, and Liquid trajectory cache to accurately inject 0, 1, or 2 simultaneous liquid jets with independent flow rates and a shared `FluidProperties`.

**Blocked by:** 02 (Dual-Nozzle Process, Kinematics Timeline & Recipe Editor Process Details)

**Status:** ready-for-agent

## Acceptance Criteria

- [ ] `ContinuumFilmSolver` (both full chemistry and h-only, serial and parallel Numba CFL kernels, plus thermal/viscosity updates) accepts optional secondary nozzle position and flow rate and injects both footprints simultaneously when active.
- [ ] Simulation runner passes both active nozzle coordinates and flow rates during substepping and records dual-nozzle metadata in keyframes without breaking existing single-nozzle keyframe consumers.
- [ ] Global mass balance strictly accounts for `Q_main + Q_side` injected volume across Main-only, Side-only, and Both-nozzle intervals.
- [ ] Single-nozzle (Main-only) simulations remain numerically equivalent to legacy single-jet behavior.
- [ ] Side-only simulations inject mass, momentum, and chemistry strictly at the side nozzle wafer-frame footprint.
- [ ] Liquid trajectory cache keys and replay snapshots incorporate side-nozzle geometry and `side_flow_rate_ml_min`, ensuring cache invalidation when dual-nozzle settings change and faithful replay from cache.
- [ ] Unit tests verify mass balance conservation, Main-only equivalence, Side-only placement, Both-nozzle dual-footprint injection, and Liquid cache invalidation/replay.

## TDD Edge Cases & Extreme Inputs

- [ ] **Zero-flow & extreme flow ratios**: Both flows `0.0` (pure spin-dry/evaporation), single-nozzle extremes (`0 / 1500` and `1500 / 0`), and extreme dual ratios (`3000 / 1`, `2500 / 2500 mL/min`) preserve global mass balance with zero `NaN`, `Inf`, or negative film thickness (`h < 0`).
- [ ] **Off-wafer nozzle positions ($r > R_{\text{wafer}}$)**: Main or Side nozzle positioned outside the wafer (e.g., entering from Home or near rim) injects no phantom mass and avoids zero-weight divide-by-zero (`0/0 = NaN`).
- [ ] **Coincident / overlapping nozzles**: Two active nozzles at nearly identical coordinates (distance $\to 0$) do not cause Gaussian weight overflow or CFL instability.
- [ ] **Extreme `dt_s` & dry-wafer start**: `dt_s = 0.0` is a safe no-op; large `dt_s` triggers CFL substepping stably; starting from an all-zero dry wafer (`h = 0` array) with simultaneous dual jets produces no divide-by-zero or chemistry `c` overflow.
- [ ] **Serial vs. parallel Numba kernel parity**: Both low-resolution (serial kernel) and high-resolution (parallel kernel) paths produce consistent dual-jet results for full chemistry and h-only modes.
- [ ] **Cache key sensitivity**: Changing only `side_flow_rate_ml_min` or any side-arm geometry parameter (`side_arm_length_mm`, `side_arm_angle_offset_deg`, `side_arm_branch_dist_mm`) strictly invalidates the Liquid cache key.
