# 02: Area-Weighted Loss & Engineering Diagnostics (WIWNU / Zone / Boundary Warnings)

**Status:** open  
**Blocked by:** 01  
**Phase:** Phase 1 — Physics Correctness & Metrics Foundation  
**Spec:** [spec.md](../spec.md)

## What to build

Upgrade the calibration objective and diagnostic reporting from uniform point-by-point L2 error to physically weighted radial metrics and semiconductor process engineering diagnostics.

### Scope

1. **Spatial Weighting (`eos_sim/calibration/models.py`, `metrics.py`, `engine.py`)**:
   - Add `SpatialWeightingMode = Literal["area", "uniform"]` (defaulting to `"area"` for physically consistent annular weighting $w(r) \propto r \, dr$, with `"uniform"` available for unweighted point-by-point comparison).
   - Apply spatial weights consistently in `evaluate_radial_fit` and global $K^*$ calculation.
2. **Engineering Diagnostics (`eos_sim/calibration/models.py`, `metrics.py`, `ui/app.py`)**:
   - Compute experimental vs. predicted **WIWNU%** (Within-Wafer Non-Uniformity) per entry.
   - Compute **Center / Mid / Edge** zone-wise error breakdown (NRMSE and mean bias per radial zone).
   - Detect and flag **boundary-hitting parameters** (calibrated value within 1–2% of `low` or `high` search bounds) in `CalibrationResult` and surface warnings in UI/CLI reports.

## Acceptance Criteria

- [ ] `evaluate_radial_fit` supports both `spatial_weighting="area"` ($w(r) \propto r$) and `"uniform"`, verified by unit tests.
- [ ] `EntryCalibrationEvaluation` / `CalibrationResult` expose WIWNU% comparison, Center/Mid/Edge zone metrics, and boundary-hitting warnings.
- [ ] CLI JSON report and Streamlit diagnostics display WIWNU%, zone breakdown, and boundary warnings.

## Comments
