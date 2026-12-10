# AutoTuner v2 — Physics-Consistent DOE & Scale-Invariant Calibration Spec

> **Status:** Draft (Consensus reached via First-Principles Review Q1–Q10)  
> **Scope:** Redesign and upgrade of `eos_sim/calibration/` (AutoTuner v2), UI, CLI, and documentation to align calibration workflows with first-principles physics, parameter identifiability, and multi-fidelity convergence.

---

## 1. Background & First-Principles Motivation

The initial AutoTuner v2 implementation (`eos_sim/calibration/`) established multi-recipe Optuna search, OAT sensitivity screening, edge exclusion, and per-recipe curve normalization. However, auditing the calibration engine against the actual physics solvers (`film_solver.py`, `etching.py`, `pre.py`, `charging.py`) reveals five structural gaps:

1. **Per-recipe normalization destroys cross-recipe DOE scaling:**  
   In `eos_sim/calibration/metrics.py`, `normalize_curve(..., mode="mean" | "minmax")` normalizes each recipe curve independently. This erases relative magnitude differences across RPM, flow rate, and process time—the primary physical signal of a DOE. In `eos_sim/physics/charging.py`, `dynamic_eff = eff_base * (1 + rpm_factor * omega_ratio^2)` acts nearly as a constant multiplier in constant-RPM recipes, making both `charging_efficiency` and `charging_rpm_factor` unidentifiable under per-recipe normalization.
2. **In-equation parameter product redundancy:**  
   In `eos_sim/physics/pre.py`, `k_desorp = pre_defect_cali * (pre_alpha * tau_w + pre_beta * q_ratio * imp) * exp(-gamma * r) / adhesion`. Tuning `pre_defect_cali` alongside `(pre_alpha, pre_beta)` introduces near-pure product redundancy. Similarly, pure global scale parameters (`etching_global_scale`, `kpfm_capacitance`) should be solved analytically rather than searched by Optuna.
3. **Center low-sample Monte Carlo noise in `PRE%`:**  
   In `eos_sim/physics/pre.py`, particles are seeded uniformly by wafer area (`r = R * sqrt(U)`). On a 300 mm wafer, the central `0–2 mm` bin contains only ~0.018% of total area (0–3 particles out of 5,000), creating step-like discontinuities in `compute_pre_radial_pct_profile` that distort Optuna's TPE surrogate.
4. **Coarse-grid discretization drift (`grid=80` → `150–200`):**  
   At `grid=80` on a 300 mm wafer (`dx ≈ 3.75 mm`), narrow nozzle impingement zones (`sigma_m` of a few mm) are under-resolved. Parameters calibrated at `grid=80` compensate for numerical diffusion and drift when applied back to `grid=150–200` in `best_config`.
5. **Unused `LiquidTrajectoryCache`:**  
   `eos_sim/physics/liquid_cache.py` already supports disk-backed LRU caching of `ContinuumFilmSolver` trajectories and fast downstream replay, yet `eos_sim/calibration/engine.py` re-solves the 2D thin-film PDE from scratch on every trial.

---

## 2. Core Design Decisions (Q1–Q9)

### 2.1 Global Scale-Invariant Calibration & Analytical $K^*$ Back-Write (Q1, Q5)
- **Default normalization mode (`"global_scale"` / Global $K^*$):**  
  Compute a single optimal scale factor $K^*$ shared across all `train` DOE entries:
  $$K^* = \frac{\sum_{i} w_i \, \hat{y}_i \cdot y_i}{\sum_{i} w_i \, \hat{y}_i^2}$$
  where $\hat{y}_i$ is the simulated radial profile and $y_i$ is the experimental curve (after edge exclusion).
- **Analytical back-write:**  
  Fold $K^*$ directly into the corresponding physical global scale parameter in `best_config` (`etching_global_scale` for `etching`; `1 / kpfm_capacitance` scaling for `charging`), rather than wasting Optuna dimensions on pure scale factors.
- **Fallback modes:**  
  Keep per-recipe `"mean"`, `"minmax"`, and `"none"` as explicit options for single-curve shape-only fitting or absolute-value calibration.

### 2.2 Parameter Identifiability & Redundancy Cleanup (Q5)
- Update `CORE_PARAMETERS_BY_TARGET` in `eos_sim/calibration/engine.py`:
  - **`pre`:** Remove `pre_defect_cali` from the default search space when `pre_alpha` and `pre_beta` are active (eliminating product redundancy).
  - **`charging`:** Keep `charging_rpm_factor` (now identifiable under Global $K^*$ across multi-RPM DOEs) and remove pure global scale factors from Optuna when Global $K^*$ or per-recipe normalization is active.
  - **`etching`:** Exclude `etching_global_scale` from Optuna when Global $K^*$ is active and solve it analytically via $K^*$.

### 2.3 Spatial Weighting & Engineering Diagnostics (Q4)
- **Spatial weighting (`spatial_weighting: "area" | "uniform"`):**  
  Support annular area weighting $w(r) \propto r \, dr$ so outer wafer regions (which dominate wafer area) and inner regions are weighted in a physically consistent manner, alongside `"uniform"` point-by-point weighting.
- **Engineering diagnostics in `EntryCalibrationEvaluation` / `CalibrationResult`:**  
  - **WIWNU%** (Within-Wafer Non-Uniformity) comparison: experimental vs. predicted.
  - **Zone-wise error breakdown:** Center / Mid / Edge NRMSE & bias.
  - **Boundary-hitting warnings:** Flag any calibrated parameter within a small tolerance (e.g., 1–2% of span) of its `low` or `high` search bound.

### 2.4 Anti-Noise `PRE%` Calibration Strategy (Q6)
- During Optuna search / OAT screening for `target="pre"`, mitigate central low-sample Monte Carlo variance using bin-count/area-weighted loss (or wider inner radial binning / deterministic smooth desorption-probability proxy).
- During final evaluation and high-resolution verification, run the full discrete particle map simulation (`PREModule`) to preserve particle transport and re-deposition physics.

### 2.5 `LiquidTrajectoryCache` Integration for Downstream Replay (Q7)
- Integrate `eos_sim/physics/liquid_cache.py` into `eos_sim/calibration/engine.py`:
  - When upstream thin-film parameters are fixed (and `etching_tau_s` is not modified for `etching`), cache the `ContinuumFilmSolver` trajectory per DOE recipe and replay downstream physics (`etching`, `pre`, `charging`) at ~10x speedup.
  - Use the freed compute budget to enable higher calibration grid resolutions (`128–150`) for downstream-only runs.

### 2.6 Hierarchical Upstream Calibration & Multi-Physics Extensibility (Q2, Q8)
- **Optional upstream `Thin Film` parameter group:**  
  Allow enabling key upstream fluid/nozzle parameters in a hierarchical workflow (Stage 1: upstream fluid/nozzle footprint `nozzle_impact_radius_mm`, `critical_dewetting_thickness_um`, `leveling_coeff`, `rpm_evap_coeff`; Stage 2: downstream kinetics via cached replay).
- **Future multi-physics readiness:**  
  Reserve an optional `target: CalibrationTarget | None = None` field on `CalibrationDatasetEntry` in `eos_sim/calibration/models.py` so future releases can jointly calibrate shared upstream fluid parameters across `etching`, `pre`, and `charging` datasets simultaneously.

### 2.7 Multi-Fidelity Verification Loop (Q3)
- After coarse-grid Optuna exploration completes, automatically re-evaluate the **Top-K** candidate parameter sets at the user's target high-resolution `SimConfig.grid_resolution` (with optional high-res local refinement).
- Compute coarse-vs-fine NRMSE drift and emit a **mesh convergence warning** if the relative error exceeds a threshold.

### 2.8 Multivariate TPE & Parameter Identifiability Diagnostics (Q9)
- Upgrade Optuna sampler from univariate TPE to `optuna.samplers.TPESampler(seed=seed, multivariate=True)` to capture parameter interactions (e.g., `etching_tau_s` vs. `etching_saturation_thickness_um`).
- Emit an **underdetermined warning** when `len(train_entries) < len(resolved_parameters)`.
- Compute **Top-10% Trials Identifiability Spread** (normalized range/IQR of each parameter across the top 10% trials) and report whether each parameter is tightly constrained by the DOE data or loosely determined.

---

## 3. Three-Phase Implementation Roadmap (Q10)

| Phase | Focus | Issues |
| :--- | :--- | :--- |
| **Phase 1** | Physics Correctness & Metrics Foundation | `01-global-scale-invariant-and-parameter-identifiability.md`, `02-area-weighted-loss-and-engineering-diagnostics.md` |
| **Phase 2** | Cache Speedup, Anti-Noise & Identifiability | `03-liquid-cache-downstream-replay-integration.md`, `04-pre-noise-mitigation-and-multivariate-identifiability.md` |
| **Phase 3** | Hierarchical Upstream & Multi-Fidelity Loop | `05-hierarchical-upstream-calibration-and-multi-fidelity-loop.md` |

---

## 4. Affected Modules

- `eos_sim/calibration/models.py` — `NormalizationMode`, `SpatialWeightingMode`, `CalibrationDatasetEntry.target`, engineering diagnostics, identifiability spread, and multi-fidelity report fields.
- `eos_sim/calibration/metrics.py` — Global $K^*$ solver, area-weighted NRMSE, WIWNU%, Center/Mid/Edge zone metrics, boundary-hitting checks.
- `eos_sim/calibration/engine.py` — Cleaned `CORE_PARAMETERS_BY_TARGET`, analytical $K^*$ back-write, `LiquidTrajectoryCache` replay integration, `PRE%` noise mitigation, `TPESampler(multivariate=True)`, hierarchical upstream group, and Top-K high-res verification.
- `eos_sim/calibration/jobs.py` — Pass-through for new calibration options and progress stages.
- `eos_sim/ui/app.py` — Expose Global $K^*$, spatial weighting, upstream parameter group, identifiability spread table, WIWNU/zone/drift warnings, and remove `（待完成）` tag upon Phase 3 completion.
- `eos_sim/cli.py` & `README.md` — CLI flags for new modes and fix `README.md` manifest example (`"split": "validation"` instead of `"val"`).
- `tests/test_calibration.py` — Synthetic recovery, $K^*$ analytical accuracy, cache replay parity, and multi-fidelity tests.
