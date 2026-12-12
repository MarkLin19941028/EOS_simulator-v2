# Physics Environment Architecture — 4-Domain Physical Setup & Unified Preset Library Spec

> **Status:** Approved (Consensus reached via `/grill-me` Rounds 1–3, Q1–Q15)  
> **Scope:** Restructure `eos_sim` physical environment into four measurable/configurable real-world entity domains (`Wafer`, `Fluid`, `Tool`, `Environment`), implement fast first-order physics couplings, provide a unified editable Preset Library with `Reset to Original Presets`, add a dedicated `Physics Setup` UI page, and streamline `Recipe Editor`.

---

## 1. Goals & Architecture Taxonomy (Q1, Q2, Q6)

### 1.1 Separation of Concerns
To maximize physical fidelity, numerical stability, and long-term maintainability, simulation parameters are cleanly partitioned into three distinct layers:

1. **4 Real-World Physical Entity Domains** *(this spec)*:
   - **`Wafer`**: Geometry, surface wetting, and dielectric/charge properties of the substrate.
   - **`Fluid`**: Chemical/physical properties of the dispensed liquid (with thermal scaling and etch activity).
   - **`Tool`**: Hardware geometry, dispense arm kinematics, nozzle dimensions, and machine timing.
   - **`Environment`**: Chamber ambient temperature, relative humidity, and exhaust/purge airflow.
   *(Rule: Every field exposed in these 4 domains must couple directly into physics kernels—zero decorative parameters.)*
2. **Semi-Empirical Model & Calibration Coefficients** *(deferred to next optimization phase)*:
   - Kinetic/empirical parameters such as `etching_tau_s`, `pre_alpha`, `pre_beta`, `leveling_coeff`, etc. remain in `SimConfig` / respective Explorer & AutoTuner pages.
3. **Numerical & Render Settings**:
   - Solver/rendering controls (`grid_resolution`, `output_fps`, `keyframe_fps`, etc.) remain in `Recipe Editor` → `Render Settings` (exposing only essential controls).

### 1.2 Scope & Multi-Step Behavior
- **Recipe/Simulation-Global**: `Wafer`, `Tool`, `Environment`, and `spin_dir` (default `"ccw"`).
- **Global Library + Per-Process Selection**: `Fluid` presets live in a shared library; each `Process` selects one `Fluid` by preset/name (supporting multi-step recipes such as DHF etch $\to$ DIW rinse $\to$ IPA dry).

### 1.3 AutoTuner v2 Boundary
- Objective hardware, fluid, and chamber environment properties act as **fixed boundary conditions** (included in `LiquidTrajectoryCache` keys, not searched by Optuna).
- Surface/model calibration parameters remain compatible with `PARAMETER_REGISTRY` and `LiquidTrajectoryCache` downstream replay.

---

## 2. Detailed 4-Domain Schemas, Factory Presets & First-Order Couplings (Q5, Q7–Q10, Q12, Q13)

### 2.1 `Wafer` (`WaferProperties` / `WaferGeometry` extension)

| Parameter | Unit | Default | Physical Coupling |
| :--- | :---: | :---: | :--- |
| `diameter_mm` | $\text{mm}$ | `300.0` | Active wafer radius $R$ and outflow rim boundary |
| `edge_exclusion_mm` | $\text{mm}$ | `3.0` | Outer radial margin excluded from metrology & calibration (migrated from `SimConfig`) |
| `notch_depth_mm` / `notch_half_width_mm` | $\text{mm}$ | `15.0` / `7.5` | Notch geometry (advanced/default, hidden from primary UI) |
| `contact_angle_deg` ($\theta_c$) | $\deg$ | `25.0` | Derives baseline $h_{\text{crit}}$ for dewetting classification |
| `oxide_thickness_nm` ($d_{\text{ox}}$) | $\text{nm}$ | `100.0` | Derives $C_{\text{kpfm}} = \varepsilon_0 \varepsilon_{\text{ox}} / d_{\text{ox}}$ |
| `oxide_rel_permittivity` ($\varepsilon_{\text{ox}}$) | `-` | `3.9` | Dielectric constant of surface insulator for $C_{\text{kpfm}}$ |
| `surface_charge_polarity` | `-` | `-1.0` | Signed surface tribo/streaming charging efficiency multiplier |

- **First-Order Wetting Coupling**:
  $$h_{\text{crit}}(\theta_c) = h_{\text{ref}} \cdot \sqrt{\frac{\sigma}{\rho g}} \cdot \sqrt{1 - \cos\theta_c}$$
  - *Simplification Rationale*: Full physical dewetting/contact-line retraction requires solving a 4th-order thin-film + disjoining pressure PDE ($\Delta t \propto \Delta x^4$), which is stiff and prone to numerical oscillation. Using an equilibrium capillary-angle mapping preserves fast 2nd-order CFL stepping while capturing hydrophilic vs. hydrophobic dry-out trends.
  - *Future Upgrade Alternative*: Coupled 4th-order Cahn-Hilliard / disjoining-pressure lubrication solver.
- **First-Order Dielectric Coupling**:
  $$C_{\text{kpfm}} = \frac{\varepsilon_0 \varepsilon_{\text{ox}}}{d_{\text{ox}}}$$
  - *Simplification Rationale*: Avoids a 3D Poisson-Boltzmann EDL solver while replacing the abstract `kpfm_capacitance` parameter with measurable fab stack quantities ($d_{\text{ox}}, \varepsilon_{\text{ox}}$).
  - *Future Upgrade Alternative*: Multi-layer Stern + diffuse double-layer capacitance model.
- **Factory Presets (4)**:
  1. `Bare Si (HF-last, 75°)`: $\theta_c = 75^\circ$, $d_{\text{ox}} = 1.0\text{ nm}$ (native/passivated), $\varepsilon_{\text{ox}} = 3.9$, polarity `-0.5`
  2. `Hydrophilic Si (ChemOx, 10°)`: $\theta_c = 10^\circ$, $d_{\text{ox}} = 1.5\text{ nm}$, $\varepsilon_{\text{ox}} = 3.9$, polarity `-0.8`
  3. `Thermal SiO2 / TEOS (100nm, 25°)`: $\theta_c = 25^\circ$, $d_{\text{ox}} = 100.0\text{ nm}$, $\varepsilon_{\text{ox}} = 3.9$, polarity `-1.0`
  4. `SiN (100nm, 45°)`: $\theta_c = 45^\circ$, $d_{\text{ox}} = 100.0\text{ nm}$, $\varepsilon_{\text{ox}} = 7.5$, polarity `+0.6`

---

### 2.2 `Fluid` (`FluidProperties`)

Retains the existing 6 base properties ($\rho, \mu_{23^\circ\text{C}}, \sigma, E_{0,23^\circ\text{C}}, \kappa, \varepsilon_r$) and adds:

| Parameter | Unit | Default | Physical Coupling |
| :--- | :---: | :---: | :--- |
| `temperature_c` | $^\circ\text{C}$ | `23.0` | Thermal scaling of viscosity, evaporation, and etch rate |
| `solvent_type` | `-` | `"aqueous"` | Selects thermal coefficients (`"aqueous"` vs. `"organic"`) and whether chamber RH% suppresses evaporation |
| `auto_temp_scaling` | `bool` | `True` | When `True`, applies 23°C-referenced thermal scaling; when `False`, uses user-entered $\mu, E_0$ directly |
| `etch_activity` | `-` | `0.0` (legacy `1.0`) | Multiplies `EtchingModule` rate so non-etching rinses/solvents (`0.0`) do not etch |

- **First-Order Thermal Scaling Formulas** ($T_{\text{ref}} = 296.15\text{ K}$, $T = T_{\text{c}} + 273.15\text{ K}$):
  - **Viscosity (Andrade)**: $\mu(T) = \mu_{\text{ref}} \exp\!\left[B_\mu \left(\frac{1}{T} - \frac{1}{T_{\text{ref}}}\right)\right]$ ($B_\mu = 1950\text{ K}$ aqueous; $2650\text{ K}$ organic/IPA).
  - **Evaporation (Clausius-Clapeyron)**: $E_0(T) = E_{\text{ref}} \exp\!\left[B_{\text{vap}} \left(\frac{1}{T_{\text{ref}}} - \frac{1}{T}\right)\right]$ ($B_{\text{vap}} = 5200\text{ K}$ aqueous; $5400\text{ K}$ organic).
  - **Etch Activity (Arrhenius)**: $A_{\text{eff}}(T) = A_{\text{ref}} \exp\!\left[B_{\text{etch}} \left(\frac{1}{T_{\text{ref}}} - \frac{1}{T}\right)\right]$ (remains `0.0` if `etch_activity == 0`).
  - *Simplification Rationale*: Isothermal fluid film assumption avoids solving a 2D energy/heat-transfer PDE $T(x,y,t)$ (which would require specific heat, thermal conductivity, and wafer thermal mass).
  - *Future Upgrade Alternative*: Coupled 2D thermal transport PDE modeling cold-wafer / hot-dispense radial temperature gradients and evaporative cooling.
- **Factory Presets (6)**:

| Preset | Temp ($^\circ\text{C}$) | Solvent | $\rho$ ($\text{kg/m}^3$) | $\mu_{23^\circ\text{C}}$ ($\text{mPa}\cdot\text{s}$) | $\sigma$ ($\text{mN/m}$) | $E_{0,23^\circ\text{C}}$ ($\mu\text{m/s}$) | $\kappa$ ($\text{S/m}$) | $\varepsilon_r$ | `etch_activity` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DIW** | `23.0` | aqueous | `998.0` | `0.93` | `72.3` | `0.30` | `5.0e-12` *(compat)* | `80.0` | `0.0` |
| **DI-NH₃ (極稀氨水)** | `23.0` | aqueous | `998.0` | `0.93` | `72.3` | `0.30` | `1.0e-3` | `80.0` | `0.0` |
| **IPA** | `23.0` | organic | `786.0` | `2.20` | `21.7` | `3.00` | `6.0e-6` | `18.0` | `0.0` |
| **DHF (1:500)** | `23.0` | aqueous | `1000.0` | `0.94` | `72.2` | `0.30` | `5.0e-3` | `80.0` | `1.0` |
| **SC1 (NH4OH/H2O2)** | `60.0` | aqueous | `995.0` | `0.95` | `70.0` | `0.30` | `2.0e-2` | `78.0` | `0.4` |
| **SC2 (HCl/H2O2)** | `60.0` | aqueous | `1010.0` | `0.98` | `71.0` | `0.30` | `1.0e-1` | `78.0` | `0.05` |

*(Note: DIW $\kappa = 5.0\times 10^{-12}\text{ S/m}$ is intentionally preserved for Charging backward-compatibility until the next Charging model optimization phase.)*

---

### 2.3 `Tool` (`MachineConfig`)

Consolidates all hardware geometry, nozzle dimensions, and motion timing previously split between `MachineConfig` and `SimConfig`:

| Parameter | Unit | Default (EOS / DNS) | Physical Coupling |
| :--- | :---: | :---: | :--- |
| `max_nozzle_speed_mms` | $\text{mm/s}$ | `250.0` / `366.0` | Sweep speed limit along `DispenseArm` arc |
| `transition_arm_speed_ratio` | `-` | `0.8` | Non-spraying arm transition speed ratio (migrated from `SimConfig`) |
| `arm_change_pause_s` | $\text{s}$ | `1.0` | Dwell between arm switches (migrated from `SimConfig`) |
| `center_pause_s` | $\text{s}$ | `0.8` | Center dwell when `start_from_center=True` (migrated from `SimConfig`) |
| `nozzle_radius_mm` | $\text{mm}$ | `2.0` | Nozzle orifice radius; drives unified impingement footprint |
| `nozzle_z_height_mm` | $\text{mm}$ | `15.0` | Nozzle standoff height; drives jet spreading radius |
| `arms` (Arm 1/2/3) | $\text{mm}$ | Tool-specific | Pivot, home, length, `p_start`, `p_end` (editable in advanced collapsible) |

- **First-Order Nozzle Footprint Coupling**:
  $$r_{\text{imp}} = r_{\text{nozzle}} + k_{\text{spread}} \cdot z_{\text{nozzle}}$$
  Consolidates the 3 redundant nozzle radii (`nozzle_impact_radius_mm`, `pre_grid_size_mm`, `charging_spray_radius_mm`) into one hardware-driven footprint (with optional per-module dimensionless multipliers if needed).
  - *Simplification Rationale*: Avoids 3D VOF free-surface jet impingement CFD while ensuring nozzle diameter and standoff height directly affect film injection, PRE impingement, and charging spray zones.
  - *Future Upgrade Alternative*: Analytical Watson radial jet boundary-layer profile coupled to flow rate $Q$.
- **Factory Presets (2)**: `EOS`, `DNS` *(exact names without speed suffix)*.

---

### 2.4 `Environment` (`EnvironmentProperties`)

| Parameter | Unit | Default | Physical Coupling |
| :--- | :---: | :---: | :--- |
| `ambient_temp_c` | $^\circ\text{C}$ | `23.0` | Modulates gas-liquid interface evaporation baseline |
| `relative_humidity_pct` | $\%$ | `45.0` | Suppresses/accelerates **aqueous** evaporation via $(1 - \text{RH}/100)/(1 - 0.45)$ |
| `exhaust_airflow_m_s` | $\text{m/s}$ | `0.5` | Adds forced-convection mass transfer to film evaporation |

- **First-Order Convective Evaporation Coupling**:
  - Upgrades spin evaporation in `film_solver.py` from linear $|\omega|$ to Ekman/Meyerhofer boundary-layer scaling $\sqrt{|\omega|}$, combined with exhaust airflow $v_{\text{air}}$ and aqueous humidity driving force:
    $$E_{\text{eff}} = E_0(T) \cdot f_{\text{RH}}(\text{solvent\_type}, \text{RH}) \cdot \left(1 + c_{\text{spin}} \sqrt{|\omega|} + c_{\text{air}} v_{\text{air}}\right)$$
  - *Simplification Rationale*: Avoids 3D chamber airflow & vapor-species CFD while capturing N₂ dry purge vs. high-humidity rinse effects accurately.
  - *Future Upgrade Alternative*: 2D radial vapor concentration boundary-layer PDE.
- **Factory Presets (3)**:
  1. `Cleanroom Air`: `23.0°C`, `45% RH`, `0.5 m/s`
  2. `Dry N2 Purge`: `23.0°C`, `5% RH`, `1.5 m/s`
  3. `High Humidity Rinse`: `23.0°C`, `75% RH`, `0.3 m/s`

---

### 2.5 Dead-Parameter Cleanup
Remove the 3 unused Etching "ghost" parameters from `SimConfig` / `PARAMETER_REGISTRY` (`eos_sim/core/config.py`) and `recipe_io.py` mappings:
- `etching_base_spin_decay_per_s`
- `etching_geo_smoothing`
- `etching_saturation_threshold`

---

## 3. Unified Preset Library & Persistence UX (Q4, Q14, User Preset UX)

- **Factory Defaults in Code**: Immutable `DEFAULT_WAFER_PRESETS`, `DEFAULT_FLUID_PRESETS`, `DEFAULT_TOOL_PRESETS`, `DEFAULT_ENVIRONMENT_PRESETS` live in Python.
- **User Preset Store (`~/.eos_sim/presets.json`)**:
  - On first launch (or missing file), `~/.eos_sim/presets.json` is automatically seeded from Factory Defaults.
  - Inside `Physics Setup` (all 4 tabs), **every preset is freely editable, creatable (`+ New`), and deletable (`Delete`, enforcing $\ge 1$ item remaining per category)**—eliminating any confusing locked-vs-custom split.
  - Every tab provides a clear **`Reset to Original Presets`** button (with confirmation) to restore that category to Factory Defaults, plus compact `Export Library (JSON)` / `Import Library (JSON)` controls for sharing across machines.
- **Recipe Snapshots & Backward Compatibility**:
  - Exported recipes embed the exact active `Wafer`, `Fluid`, `Tool`, and `Environment` values so simulations are 100% reproducible regardless of future preset edits.
  - Legacy `.txt` / `.csv` / `.json` recipes missing new fields fall back cleanly to defaults (`Thermal SiO2 / TEOS (100nm, 25°)`, `Cleanroom Air`, `23°C`, and `etch_activity=1.0` when omitted).

---

## 4. UI Architecture (`Physics Setup` Page + Compact `Recipe Editor`) (Q2, Q3, Q9, Q11)

1. **New Sidebar Page — `Physics Setup`**:
   - 4 clean tabs: `Wafer` | `Fluid` | `Tool` | `Environment`.
   - Left/top: Preset selector + `+ New` / `Save` / `Delete` / `Reset to Original Presets`.
   - Body: Grouped measurable inputs + **live derived physical readout card** (e.g., effective $\mu(T), E_0(T)$, derived $h_{\text{crit}}, C_{\text{kpfm}}, r_{\text{imp}}$) so users immediately see the physical consequence of their edits.
2. **Compact `Recipe Editor` Header**:
   - Top expanders reduced to `Import / Export Recipe` and `Render Settings` (minimal collapsed height).
   - Directly below: single-row **`Active Setup`** bar with 4 compact dropdowns: `Tool` | `Wafer` | `Environment` | `Spin Direction` (default `ccw`).
3. **Streamlined `Process Details`**:
   - Remove the 6 per-process Fluid physical property inputs and spin direction.
   - Retain a single `Fluid` preset dropdown (sourced from the Fluid Library) alongside denser, cleaner layout of Arm, Flow Rate, Duration, Spin RPM, and Sweep Steps.

---

## 5. Dependency Diagram, Implementation Order & Recommended Checkpoints (Q15)

```mermaid
flowchart TD
    T01["01: Domain Models & Config Cleanup"] --> T02["02: Preset Library Persistence & Reset"]
    T01 --> T03["03: First-Order Physics Coupling & Cache Key"]
    T01 --> T04["04: Recipe IO Backward Compat & Snapshots"]
    T02 --> T04
    T02 --> T05["05: Physics Setup Page & Preset CRUD UI"]
    T03 --> T05
    T04 --> T06["06: Recipe Editor Compact Header & Process Redesign"]
    T05 --> T06
```

| Order | Issue | Phase | Blocked By | Recommended Checkpoint |
| :---: | :--- | :--- | :--- | :--- |
| **1** | [01-domain-models-and-config-cleanup.md](issues/01-domain-models-and-config-cleanup.md) | Core Data | None | `/tdd` — Unit tests for new schemas, SI conversions, factory presets, and ghost-param removal |
| **2** | [02-preset-library-persistence-and-reset.md](issues/02-preset-library-persistence-and-reset.md) | Persistence | 01 | `/tdd` — Unit tests for `~/.eos_sim/presets.json` CRUD, $\ge 1$ guard, and `reset_category()` |
| **3** | [03-first-order-physics-coupling-and-cache-key.md](issues/03-first-order-physics-coupling-and-cache-key.md) | Physics | 01 | `/tdd` + `/code-review` — Verify thermal scaling, $\sqrt{|\omega|}$ evap, RH%, `etch_activity`, $r_{\text{imp}}$, and `LiquidTrajectoryCache` invalidation |
| **4** | [04-recipe-io-backward-compat-and-snapshots.md](issues/04-recipe-io-backward-compat-and-snapshots.md) | I/O | 01, 02 | `/tdd` — Round-trip snapshot tests and legacy `.txt`/`.csv`/`.json` backward-compat tests |
| **5** | [05-physics-setup-page-and-preset-crud-ui.md](issues/05-physics-setup-page-and-preset-crud-ui.md) | UI (1/2) | 02, 03 | **人工檢查 (Manual UI)** + Streamlit smoke test — Verify 4 tabs, derived readouts, CRUD, and `Reset to Original Presets` |
| **6** | [06-recipe-editor-compact-header-and-process-redesign.md](issues/06-recipe-editor-compact-header-and-process-redesign.md) | UI (2/2) | 04, 05 | **人工檢查 (Manual UI)** + `/code-review` — Verify compact header, Active Setup bar (`ccw`), dense Process Details, and full end-to-end simulation |
