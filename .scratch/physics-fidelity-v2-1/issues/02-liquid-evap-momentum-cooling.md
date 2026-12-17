# 02: Liquid Thickness 蒸發驅動力、噴流徑向動量與熱藥液徑向冷卻

**What to build:**
Upgrade the 2D continuum thin-film lubrication solver (`ContinuumFilmSolver`) to close the three primary hydrodynamic and thermal fidelity gaps while preserving strict mass conservation and keeping runtime overhead low:
- **Vapor-pressure-driven evaporation**: Replace the double-exponential fluid/ambient temperature product with physical vapor-pressure driving force $\Delta P_{\text{vap}} \propto \max(0,\; P_{\text{sat}}(T_f) - \text{RH}\cdot P_{\text{sat}}(T_{\text{amb}}))$ for aqueous fluids (and ambient partial pressure $= 0$ for organic solvents), modulated by von Kármán rotational convection ($\sqrt{|\omega|}$) and chamber exhaust airflow.
- **Nozzle impingement radial momentum proxy**: Within the nozzle impingement footprint, add a local radial wall-jet acceleration term driven by orifice jet velocity $v_{\text{jet}} = Q / (\pi r_{\text{nozzle}}^2)$ and Gaussian decay, preventing unphysical liquid mounds under low-RPM / high-flow conditions while remaining CFL-stable.
- **Lightweight thermal film cooling**: Compute a local steady/residence-time film temperature field $T_{\text{film}}(x, y)$ from dispense temperature $T_f$, chamber ambient $T_{\text{amb}}$, local film thickness $h$, and exhaust airflow without solving a full 2D thermal PDE; feed local $T_{\text{film}}$ into viscosity $\mu(T_{\text{film}})$ and expose it on `FilmSolverState` for downstream Etching.

**Blocked by:** 01: Physics Setup 物性基礎升級

**Status:** ready-for-agent

**Difficulty:** Medium–High

**Recommended workflow:** Use `/tdd` for mass conservation, vapor-pressure bounds, radial cooling profile, and low-RPM mound reduction tests; run **`/code-review` (Checkpoint A)** after completion.

## Acceptance Criteria

- [ ] Aqueous evaporation drops to zero when $P_{\text{sat}}(T_f) \le \text{RH}\cdot P_{\text{sat}}(T_{\text{amb}})$ (e.g., cold water in warm high-humidity ambient), while heated fluid in humid ambient continues to evaporate.
- [ ] Low-RPM high-flow dispense exhibits measurably lower peak film mound thickness under the nozzle compared to pure vertical mass injection, with no CFL instability.
- [ ] Heated chemical dispense (e.g., $60\,^\circ\text{C}$ SC1 in $23\,^\circ\text{C}$ ambient) produces a radially decreasing $T_{\text{film}}(x, y)$ profile exposed on `FilmSolverState` and reflected in local viscosity.
- [ ] Global liquid mass balance error remains $< 10^{-4}$ across single- and multi-process recipes.
- [ ] Benchmark runtime at `grid_resolution=128` increases by $\le +20\%$ for the Liquid solver alone.
