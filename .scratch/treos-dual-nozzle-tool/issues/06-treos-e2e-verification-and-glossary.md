# 06: End-to-End TREOS Verification, Tool-Switch Guardrails & Glossary Update

**What to build:** Verify the complete TREOS dual-nozzle workflow end-to-end across all physics modules, Live Preview, exports, Recipe JSON round-trips, and EOS ↔ TREOS tool switching, and update `GLOSSARY.md` to reflect flexible `DispenseArm` IDs and optional Side Nozzle terminology.

**Blocked by:** 04 (Dual-Nozzle Coupled Physics Modules (Etching, PRE, Charging) & Explorer Plots), 05 (Live Preview, Moving Pattern & MP4/PNG Export for Dual-Nozzle Arms)

**Status:** in-progress

## Acceptance Criteria

- [x] Integration tests execute a full multi-process TREOS recipe (Arm 1 → Arm 2 Main only → Arm 2 Side only → Arm 2 Both → Dry Spin) across Liquid, Etching, PRE, Charging, Live Preview bundle generation, and MP4/PNG exports with valid physical outputs and zero errors.
- [x] Regression tests verify EOS ↔ TREOS switching preserves original Recipe data when incompatible arms exist (e.g., `Arm 3` on TREOS) and properly blocks simulation until resolved.
- [x] Recipe JSON export/import round-trips preserve `side_flow_rate_ml_min` and TREOS `MachineConfig` arm geometry.
- [x] `GLOSSARY.md` is updated to document flexible `DispenseArm` IDs (`arm_id >= 1`, `0` for dry spin) and optional Side Nozzle / dual-nozzle dispensing terminology.
- [ ] Full `pytest` test suite passes green.

## Comments

- Code review follow-ups applied:
  - Strengthened `tests/test_treos_e2e_workflow.py` (`PRE`/`Charging` shape & non-negativity, 5-stage keyframe coverage for Arm 1/Arm 2/Dry Spin, module-scoped simulation fixture, PNG/MP4 header validation). Passed: **6 passed in 26.29s**.
  - Fixed 9 pre-existing `mypy` errors in `eos_sim/reporting/export.py` and `eos_sim/physics/preview.py` (`ndarray` union annotation). Passed: **0 issues in 3 source files**.
- Full `.venv/bin/pytest` run result (419 tests): **402 passed, 17 failed** (none caused by Ticket 06 changes; all dual-nozzle test suites passed 100%):
  - 9 failures: sandbox `PermissionError` reading `~/.eos_sim/presets.json` (`test_physics_explorer.py`, `test_ui_plots.py`).
  - 4 failures: missing `POR.txt` in repo root (replaced by `POR.json`).
  - 1 failure: `BrokenProcessPool` in `test_pre_csv_png_streaming_video_and_background_job` (sandbox/multiprocessing).
  - 3 pre-existing physics/calibration assertions: `test_sample_doe_datasets_clean_and_consistent_with_v21` (`R2 0.8927`), `test_high_ph_aqueous_achieves_higher_pre_than_neutral_diw` (`52.55 > 52.6`), `test_multi_process_fluid_switch_and_frame_callback` (`100.0 < 100.0`).
- AC 5 kept unchecked until the unrelated pre-existing failures are resolved outside this ticket.
