# 01: Global Scale-Invariant Calibration ($K^*$) & Parameter Identifiability Cleanup

**Status:** done  
**Blocked by:** None  
**Phase:** Phase 1 — Physics Correctness & Metrics Foundation  
**Spec:** [spec.md](../spec.md)

## What to build

Replace per-recipe independent normalization as the default DOE calibration mode with **Global Scale-Invariant Calibration ($K^*$)** across all training DOE entries, clean up in-equation parameter product redundancies, and align `README.md` manifest documentation with `DatasetSplit`.

### Scope

1. **Global $K^*$ Scale Solver (`eos_sim/calibration/metrics.py`, `models.py`, `engine.py`)**:
   - Add `"global_scale"` to `NormalizationMode` (set as default or recommended mode).
   - Compute a single optimal scale factor $K^* = \frac{\sum w_i \hat{y}_i \cdot y_i}{\sum w_i \hat{y}_i^2}$ shared across all `train` DOE entries after edge exclusion (preserving cross-recipe RPM, flow, and time scaling ratios).
   - Keep existing per-recipe `"mean"`, `"minmax"`, and `"none"` modes as explicit options.
   - Analytically fold $K^*$ back into `best_config` (`etching_global_scale` for `etching`; `kpfm_capacitance` scaling for `charging`) and record `global_scale_factor` in `CalibrationResult`.
2. **Parameter Redundancy Cleanup (`eos_sim/calibration/engine.py`)**:
   - Remove `pre_defect_cali` from default `CORE_PARAMETERS_BY_TARGET["pre"]` when `pre_alpha`/`pre_beta` are active to eliminate product redundancy in `k_desorp`.
   - Exclude pure global scale parameters (`etching_global_scale`, `kpfm_capacitance`) from Optuna search when `"global_scale"`, `"mean"`, or `"minmax"` is active; keep `charging_rpm_factor` active so multi-RPM DOEs can identify it.
3. **CLI & Documentation Alignment (`eos_sim/cli.py`, `README.md`)**:
   - Add `"global_scale"` to `--normalization` choices in `eos_sim/cli.py`.
   - Fix `README.md` manifest example (`"split": "validation"` instead of `"val"`).

## Acceptance Criteria

- [x] Multi-RPM synthetic recovery test under `"global_scale"` accurately recovers `charging_rpm_factor` and folds $K^*$ into `kpfm_capacitance` / `etching_global_scale`.
- [x] `default_tuning_parameters("pre")` no longer includes `pre_defect_cali` alongside `pre_alpha` and `pre_beta`.
- [x] Existing `"mean"`, `"minmax"`, and `"none"` normalization tests continue to pass.
- [x] `README.md` manifest example uses `"split": "validation"` matching `DatasetSplit`.

## Comments
