# 03: Liquid 統一平流活性場 $a_{\text{chem}}$ 與 Etching 升級 (Rinse-tail + Lévêque $\tau_w^{1/3}$)

**What to build:**
Upgrade chemical transport and Etching Amount prediction so multi-step etch-to-rinse recipes capture realistic dilution tails and cross-RPM scaling at near-zero extra compute cost:
- **Unified advected chemical activity field $a_{\text{chem}}(x, y, t)$**: Reuse the existing advected scalar slot in the continuum film solver to carry active reactant strength—injecting `effective_etch_activity()` at the nozzle when dispensing an etchant and `0.0` when dispensing non-etching rinse fluids (e.g., DIW)—while continuing chemical aging with `etching_tau_s`.
- **Thermal & Lévêque Etching integration**: In the Etching module, integrate local `a_chem` modulated by local film temperature $T_{\text{film}}(x, y)$ Arrhenius scaling, film-thickness diffusion saturation $\tanh(h / h_{\text{sat}})$, impingement bonus, and Lévêque laminar boundary-layer shear enhancement $(1 + k_{\text{shear}} \tau_w^{1/3})$.
- Update `etching_shear_coeff` default/metadata and Etching Explorer UI unit label to $\text{Pa}^{-1/3}$.

**Blocked by:** 02: Liquid Thickness 蒸發驅動力、噴流徑向動量與熱藥液徑向冷卻

**Status:** ready-for-agent

**Difficulty:** Low–Medium

**Recommended workflow:** Use `/tdd` to verify multi-process Rinse-tail edge etching and sub-linear $\tau_w^{1/3}$ cross-RPM scaling.

## Acceptance Criteria

- [ ] In a multi-step `DHF -> DIW` recipe, residual outer-wafer etching continues briefly during initial DIW displacement (Rinse-tail) and decays to zero as DIW dilutes and spins off the etchant, whereas wafer center is quenched first.
- [ ] Pure non-etching recipes (`etch_activity = 0` throughout) produce identically zero etching and zero extra overhead.
- [ ] Etching shear enhancement follows $\tau_w^{1/3}$ and integrates local $T_{\text{film}}$ Arrhenius scaling.
- [ ] Etching Explorer displays the updated `Shear Coeff (Pa^-1/3)` label and registry bounds.
