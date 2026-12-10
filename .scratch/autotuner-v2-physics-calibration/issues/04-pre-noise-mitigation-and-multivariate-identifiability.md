# 04: PRE% Anti-Noise Mitigation, Multivariate TPE & Identifiability Diagnostics

**Status:** open  
**Blocked by:** 01, 02  
**Phase:** Phase 2 — Cache Speedup, Anti-Noise & Identifiability  
**Spec:** [spec.md](../spec.md)

## What to build

Mitigate central low-sample Monte Carlo step noise in `PRE%` calibration, upgrade Optuna to multivariate TPE, and add parameter identifiability diagnostics to quantify whether the DOE dataset constrains each parameter.

### Scope

1. **Anti-Noise `PRE%` Calibration Strategy (`eos_sim/calibration/engine.py`, `metrics.py`)**:
   - Address low particle count in inner radial bins (`r = R * sqrt(U)` yielding 0–3 particles near `r = 0`) during Optuna search and OAT screening using bin-count/area-weighted radial loss (or smooth continuous desorption-probability surrogate during search).
   - Always run full discrete `PREModule` simulation for final baseline/best evaluations so particle transport and re-deposition physics are preserved.
2. **Multivariate TPE (`eos_sim/calibration/engine.py`)**:
   - Switch Optuna sampler to `optuna.samplers.TPESampler(seed=seed, multivariate=True)` to model parameter interactions.
3. **Identifiability & Underdetermined Diagnostics (`eos_sim/calibration/models.py`, `engine.py`, `ui/app.py`)**:
   - Emit an underdetermined warning when `len(train_entries) < len(resolved_parameters)`.
   - Compute **Top-10% Trials Identifiability Spread** (normalized range / IQR across top 10% trials) for each parameter and classify/display whether each parameter is tightly constrained or loosely determined by the DOE.

## Acceptance Criteria

- [ ] `PRE%` calibration loss curve is smooth enough for TPE convergence without center-bin 0%/100% step artifacts dominating optimization, and final evaluation uses discrete `PREModule`.
- [ ] `run_calibration` uses `TPESampler(seed=seed, multivariate=True)`.
- [ ] `CalibrationResult` reports underdetermined status and per-parameter Top-10% identifiability spread, surfaced in both CLI JSON and Streamlit UI.

## Comments
