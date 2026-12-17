# 04: PRE 模組物理與參數全面重構 (表面張力修向、噴流動壓、pH DLVO、Undercut 與粒徑設定)

**What to build:**
Overhaul the Particle Removal Efficiency (PRE) and Defect Map module to fix non-physical directions, eliminate collinear calibration parameters, and capture chemical-assisted cleaning:
- **Fix re-deposition physics**: Reverse the non-physical inverse surface-tension factor so lower surface tension (e.g., IPA) reduces capillary-bridge re-deposition rather than increasing it; apply `Fluid.ph`-derived DLVO electrostatic repulsion to suppress aqueous re-deposition (high-pH DI-NH3 / SC1 vs. neutral DIW).
- **Physical jet dynamic pressure & undercut**: Replace arbitrary `Q / Q_ref` normalization with physical jet dynamic pressure $P_{\text{jet}} = \frac{1}{2}\rho v_{\text{jet}}^2$ linked to Tool nozzle orifice radius; add `pre_undercut_coeff` coupling local advected chemical activity $a_{\text{chem}}$ into particle desorption.
- **Orthogonalize & expose particle size**: Fold redundant `pre_defect_cali` into `pre_alpha` and `pre_beta`, internalize near-wall particle slip factor (`0.6`), retire `pre_gamma_base` / `pre_q_ref_ml_min` / `pre_grid_size_mm` from PRE Explorer, and expose `pre_defect_size_nm` (median log-normal particle diameter, default `30.0 nm`) on PRE Explorer.

**Blocked by:** 01: Physics Setup 物性基礎升級, 03: Liquid 統一平流活性場 $a_{\text{chem}}$ 與 Etching 升級

**Status:** ready-for-agent

**Difficulty:** Medium

**Recommended workflow:** Use `/tdd` to verify surface-tension direction, pH-dependent PRE% ranking, undercut lift-off, and particle-size sensitivity; follow with **`/code-review` (Checkpoint B)** once Ticket 05 is also complete.

## Acceptance Criteria

- [ ] Under identical hydrodynamics, lower surface tension (IPA vs. DIW) produces lower re-deposition probability.
- [ ] High-pH aqueous fluids (DI-NH3, SC1) achieve higher PRE% than neutral DIW under identical flow/RPM, and etchant-active SC1/DHF gains additional removal when `pre_undercut_coeff > 0`.
- [ ] Increasing `pre_defect_size_nm` (e.g., $30\text{ nm} \to 100\text{ nm}$) monotonically increases PRE% under identical recipe and seed.
- [ ] PRE Explorer exposes the clean 7-parameter set (`pre_alpha`, `pre_beta`, `pre_redep_coeff`, `pre_undercut_coeff`, `pre_defect_size_nm`, `pre_defect_count`, `pre_seed`) with deterministic reproducibility by `pre_seed`.
