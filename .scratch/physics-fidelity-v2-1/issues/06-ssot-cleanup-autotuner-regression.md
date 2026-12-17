# 06: 參數單一來源收斂、AutoTuner 對齊與全系統回歸

**What to build:**
Complete the expand–contract cleanup across configuration, caching, AutoTuner v2, sample DOE data, documentation, and full-suite regression:
- **Single Source of Truth (SSOT) cleanup**: Remove duplicate hardware/wafer parameters from `SimConfig` / `PARAMETER_REGISTRY` (`transition_arm_speed_ratio`, `arm_change_pause_s`, `center_pause_s`, `edge_exclusion_mm`) and all retired module parameters (`pre_defect_cali`, `pre_trans_sensitivity`, `pre_grid_size_mm`, `pre_q_ref_ml_min`, `pre_gamma_base`, `charging_rpm_factor`, `charging_base_spin_decay_per_s`, `kpfm_capacitance`, `charging_spray_radius_mm`).
- **Backward compatibility & caching**: Ensure legacy Recipe JSON / `POR.txt` imports gracefully ignore removed keys and apply current defaults; update Liquid trajectory cache keys to reflect only active upstream dependencies.
- **AutoTuner v2 & `sample_doe` alignment**: Update `CORE_PARAMETERS_BY_TARGET` for Etching, PRE, and Charging, fold Charging $K^*$ into `charging_efficiency`, and regenerate `sample_doe/` ground-truth parameters and synthetic curves under the upgraded physics.
- **Verification & Glossary**: Update `GLOSSARY.md` with new/revised physical definitions (`pH`, $\theta_{\text{eff}}$, $a_{\text{chem}}$, `pre_defect_size_nm`, `charging_interfacial_relax_coeff`) and verify the full test suite passes within the $\le +30\%$ runtime budget.

**Blocked by:** 03: Liquid 統一平流活性場 $a_{\text{chem}}$ 與 Etching 升級, 04: PRE 模組物理與參數全面重構, 05: Charging 模組物理與參數全面重構

**Status:** resolved

**Difficulty:** Medium

**Recommended workflow:** Run full test suite + runtime benchmark, then **`/code-review` (Checkpoint C)** before merging.

## Acceptance Criteria

- [x] No duplicate hardware/wafer timing or edge-exclusion fields remain in `SimConfig` / `PARAMETER_REGISTRY`, and all UI pages read from Physics Setup as single source of truth.
- [x] Legacy Recipe JSON and `POR.txt` files load without errors, ignoring retired keys cleanly.
- [x] AutoTuner v2 calibrates Etching, PRE, and Charging using the new orthogonal parameter sets, including $K^*$ folding into `charging_efficiency`.
- [x] Regenerated `sample_doe/` datasets validate cleanly against AutoTuner v2, full `pytest` suite passes with zero skipped/broken assertions, and full-simulation runtime overhead stays $\le +30\%$.

## Verification Notes

- **Full-coupled runtime benchmark** (`sample_doe/recipes/doe_300rpm_1500ml_por.json`, Etching + PRE + Charging, post-JIT warmup): `grid_resolution=128`, `substeps_taken=338187`, `elapsed_s=93.808 s`.
