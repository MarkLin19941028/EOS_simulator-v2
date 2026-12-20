# 05: Live Preview, Moving Pattern & MP4/PNG Export for Dual-Nozzle Arms

**What to build:** Render Y-branch dual-nozzle arms (pivot → branch → main nozzle and side nozzle) both at Home and in motion across Live Preview (HTML5 Canvas) and exported MP4 videos / Moving Pattern PNGs, with independent spray illumination per nozzle, dual Moving Pattern trajectories, and combined dual-nozzle coverage calculation.

**Blocked by:** 02 (Dual-Nozzle Process, Kinematics Timeline & Recipe Editor Process Details)

**Status:** ready-for-agent

## Acceptance Criteria

- [ ] Live preview bundle includes side-arm geometry (pivot, branch, main tip, side tip) and per-frame state for both nozzles (coordinates, spray active flags, flow rates).
- [ ] Live Preview HTML5 Canvas renders the Y-branch arm structure both at Home and during sweep/transition moves, illuminating Main and Side nozzles independently based on each nozzle's `flow > 0` state.
- [ ] Moving Pattern draws trajectories for both active nozzles (including dual trails when both spray simultaneously), and nozzle coverage series combines the footprints of both active nozzles.
- [ ] Exported MP4 videos and Moving Pattern PNGs match Live Preview rendering for Y-branch geometry, independent spray illumination, and dual trajectories.
- [ ] Unit tests verify preview bundle payload schema, dual-nozzle coverage computation, and export rendering paths without errors for TREOS recipes.

## TDD Edge Cases & Extreme Inputs

- [ ] **All-dry recipe (empty spray trajectory)**: A recipe with only Dry Spin (0 spraying frames, empty trajectory arrays) builds Live Preview, computes `0%` coverage, and exports Moving Pattern PNG / MP4 without empty-array crashes.
- [ ] **Minimum-duration process (`total_duration_s = 0.1s`)**: Single-frame or very short timelines serialize and render without index-out-of-bounds errors.
- [ ] **Nozzle toggle & trajectory breaks**: Switching between Main-only, Side-only, Both, and Off (`0 / 0`) inserts proper trajectory breaks so disabled nozzles or Home positions never draw stray lines across the wafer.
- [ ] **Coverage upper bound (`<= 100%`)**: Heavily overlapping Main and Side footprints clamp/union coverage properly and never exceed `100.0%`.
- [ ] **Off-wafer / `None` nozzle coordinates**: Frames with `None` or off-wafer ($r > R_{\text{wafer}}$) nozzle coordinates are skipped safely in coverage and trajectory calculations.
- [ ] **Mixed arms & legacy payload compatibility**: A Tool containing both single-nozzle (Arm 1) and dual-nozzle (Arm 2) arms—as well as legacy preview payloads missing side-nozzle keys—renders cleanly in both HTML5 Canvas JS and Matplotlib MP4/PNG exporters without `undefined` / `KeyError` failures.
