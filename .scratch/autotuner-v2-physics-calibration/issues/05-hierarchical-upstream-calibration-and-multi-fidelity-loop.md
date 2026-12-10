# 05: Hierarchical Upstream Calibration, Multi-Fidelity Verification & UI Completion

**Status:** open  
**Blocked by:** 02, 03, 04  
**Phase:** Phase 3 — Hierarchical Upstream & Multi-Fidelity Loop  
**Spec:** [spec.md](../spec.md)

## What to build

Enable optional hierarchical calibration of upstream `Thin Film` / nozzle parameters, reserve multi-physics dataset extensibility, add a coarse-to-fine Multi-Fidelity verification loop, and complete the Streamlit AutoTuner v2 UI.

### Scope

1. **Hierarchical Upstream `Thin Film` Parameter Group (`eos_sim/calibration/models.py`, `engine.py`, `ui/app.py`)**:
   - Expose key upstream parameters (`nozzle_impact_radius_mm`, `critical_dewetting_thickness_um`, `leveling_coeff`, `rpm_evap_coeff`) as an optional parameter group in UI/CLI/API.
   - Support two-stage hierarchical workflow: Stage 1 optimizes selected upstream/coupled parameters; Stage 2 optimizes downstream kinetics using `LiquidTrajectoryCache` replay.
   - Add optional `target: CalibrationTarget | None = None` field to `CalibrationDatasetEntry` to prepare the data model for future multi-physics joint upstream calibration.
2. **Multi-Fidelity Coarse-to-Fine Verification (`eos_sim/calibration/models.py`, `engine.py`)**:
   - After coarse-grid Optuna search (`calibration_grid_resolution < base_config.grid_resolution`), automatically re-evaluate the **Top-K** candidate parameter sets at `base_config.grid_resolution` (with optional high-res local refinement).
   - Select the best verified candidate at target resolution, record coarse-vs-fine NRMSE drift, and emit a mesh convergence warning if drift exceeds a configurable threshold.
3. **UI & CLI Completion (`eos_sim/ui/app.py`, `eos_sim/cli.py`)**:
   - Expose spatial weighting, upstream parameter group, Top-K multi-fidelity verification settings, identifiability spread table, and drift/boundary/underdetermined warnings in `_render_autotuner_page`.
   - Remove the `（待完成）` tag from the AutoTuner v2 header and sidebar label in `eos_sim/ui/app.py`.

## Acceptance Criteria

- [ ] Coarse-grid calibration (`grid=80`) automatically re-evaluates Top-K candidates at target high resolution (`base_config.grid_resolution`) and reports coarse-to-fine drift.
- [ ] Upstream `Thin Film` parameters can be enabled in hierarchical mode, and `CalibrationDatasetEntry` accepts optional `target`.
- [ ] `eos_sim/ui/app.py` no longer shows `（待完成）` on AutoTuner v2 and renders all new diagnostics cleanly.

## Comments
