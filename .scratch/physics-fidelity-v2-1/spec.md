# Physics Fidelity Upgrade v2.1 (`physics-fidelity-v2-1`)

**Status:** Planned (6 Tracer-Bullet Tickets)
**Goal:** Upgrade all four coupled physics simulations (**Liquid Thickness**, **Etching**, **PRE**, **Charging**) to $\ge 4/5$ physical fidelity while keeping total runtime overhead $\le +25\text{–}30\%$, enforcing strict Single Source of Truth (SSOT) for parameters, and preserving backward-compatible loading of legacy Recipe JSON / `POR.txt` files.

---

## Dependency & Checkpoint Flowchart

```mermaid
flowchart TD
    T01["01: Physics Setup 物性基礎升級 (低~中)"]
    T02["02: Liquid 蒸發 / 徑向動量 / 熱冷卻 (中~高)"]
    CR1{{"/code-review 檢查點 A: 上游流體與物性介面定型"}}
    T03["03: 統一平流 a_chem 與 Etching 升級 (低~中)"]
    T04["04: PRE 模組物理與參數重構 (中)"]
    T05["05: Charging 模組物理與參數重構 (高)"]
    CR2{{"/code-review 檢查點 B: 三大下游耦合模組驗收"}}
    T06["06: 參數單一來源收斂、AutoTuner 對齊與全系統回歸 (中)"]
    CR3{{"/code-review 檢查點 C: 合併前全分支總檢視"}}

    T01 --> T02
    T02 --> CR1
    CR1 --> T03
    CR1 --> T05
    T03 --> T04
    T04 --> CR2
    T05 --> CR2
    CR2 --> T06
    T06 --> CR3
```

---

## Core Design Principles

1. **Physical Fidelity First**: Accept numerical shifts relative to v2.0 defaults when correcting non-physical directions or scaling (e.g., PRE surface-tension re-deposition direction, Charging $\omega^6$ over-weighting, DIW conductivity), while keeping legacy Recipe JSON / `POR.txt` import backward-compatible.
2. **Compute Budget ($\le +25\text{–}30\%$)**: Stay within the 2D explicit Numba continuum architecture; avoid 4th-order capillary PDEs ($\nabla^4 h$), 3D CFD, or full 2D thermal PDEs.
3. **Single Source of Truth (SSOT)**:
   - **Physics Setup** owns all measurable material, wafer, tool, and environment properties.
   - **Explorers** expose only orthogonal, physically meaningful calibration knobs and simulation controls.

---

## Finalized Parameter Layout

### Physics Setup Updates
- **Wafer**: Clarify `contact_angle_deg` as **Water Contact Angle (deg)** measured with $23\,^\circ\text{C}$ DIW ($\sigma_w = 72.3\text{ mN/m}$). Derive effective contact angle $\theta_{\text{eff}}$ for any fluid via Girifalco–Good relation.
- **Fluid**:
  - Add `ph` ($0.0\text{–}14.0$; defaults: DIW `7.0`, DI-NH3 `9.5`, SC1 `10.5`, DHF `2.5`, SC2 `1.5`, IPA `7.0`).
  - Update DIW `conductivity_s_m` to realistic UPW value `5.5e-6 S/m`.
  - Apply Eötvös thermal scaling to `surface_tension_mn_m` when `auto_temp_scaling` is enabled.

### Explorer Calibration & Simulation Parameters
- **Etching Explorer (5)**: `etching_global_scale`, `etching_tau_s`, `etching_saturation_thickness_um`, `etching_shear_coeff` ($\text{Pa}^{-1/3}$, Lévêque $\tau_w^{1/3}$), `etching_impingement_bonus`.
- **PRE Explorer (7 = 4 physics + 3 defect setup)**: `pre_alpha`, `pre_beta` (jet dynamic pressure $\frac{1}{2}\rho v_{\text{jet}}^2$), `pre_redep_coeff`, `pre_undercut_coeff`, `pre_defect_size_nm` (`30.0 nm` default), `pre_defect_count`, `pre_seed`.
- **Charging Explorer (3)**: `charging_efficiency` ($\ge 0$, polarity from Wafer), `charging_interfacial_relax_coeff`, `surface_diffusion_coeff` ($\text{mm}^2/\text{s}$, scaled by environment RH%).

---

## Recommended `/tdd` & `/code-review` Cadence

- **Use `/tdd`** on Tickets **01–05** to lock in physical invariants (mass conservation, wetting bounds, Rinse-tail dilution, PRE surface-tension & pH trends, Charging UPW vs. DI-NH3 relaxation & RH% scaling) before implementing kernels.
- **Use `/code-review`** at:
  - **Checkpoint A** (after `02`): Upstream fluid/material contracts and CFL/performance budget.
  - **Checkpoint B** (after `04` & `05`): All three coupled downstream modules, Numba kernels, and Explorer UI labels.
  - **Checkpoint C** (after `06`): SSOT cleanup, AutoTuner v2 alignment, `sample_doe` regeneration, and full regression.
