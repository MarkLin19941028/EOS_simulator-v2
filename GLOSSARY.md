# EOS_simulator Domain Glossary

Canonical vocabulary, definitions, and unit conventions for `eos_sim` (v2). All code, specs, ADRs, and issue tickets should use these exact terms.

---

## Unit Conventions

- **UI / Engineering Display Units**:
  - Length / Coordinates / Wafer radius: $\text{mm}$ (e.g., $R = 150\text{ mm}$)
  - Film thickness $h$: $\mu\text{m}$
  - Flow rate $Q$: $\text{mL/min}$
  - Spin speed: $\text{RPM}$
  - Viscosity $\mu$: $\text{mPa}\cdot\text{s}$ ($\text{cP}$)
  - Surface tension $\sigma$: $\text{mN/m}$
  - Time $t$: $\text{s}$
- **Internal Physics Solver Units**: SI units ($\text{m}$, $\text{s}$, $\text{kg}$, $\text{Pa}\cdot\text{s}$, $\text{N/m}$, $\text{m}^3/\text{s}$, $\text{rad/s}$). Convert explicitly at the I/O boundary; never mix engineering and SI units inside kernels.

---

## Core Domain Terms

### Wafer & Geometry

- **Wafer**: 300 mm silicon wafer ($R = 150\text{ mm}$) centered at $(0, 0)$ with an orientation notch at $(R, 0)$ in the wafer-rotating frame.
- **Edge Exclusion**: Radial outer margin (e.g., $r > 147\text{ mm}$) optionally masked out during metrology comparison and calibration error calculation.
- **Wafer Frame vs. Chamber Frame**:
  - *Chamber Frame* (Absolute): Stationary frame where dispense arm pivots and home positions are fixed.
  - *Wafer Frame* (Relative): Frame rotating with the wafer at angular velocity $\omega(t)$; all continuum fields ($h, \mathbf{u}, c, \text{etch}, \text{charge}$) are stored and solved in the Wafer Frame.

### Machine & Dispense Kinematics

- **MachineConfig**: Hardware geometry and limits for a wet-processing tool (e.g., EOS with $250\text{ mm/s}$ max nozzle speed, DNS with $366\text{ mm/s}$, TREOS with 2 arms and a side nozzle on Arm 2), including per-arm pivot, arm length, home position, sweep endpoints, and optional side-nozzle geometry.
- **DispenseArm**: A single rotating dispense arm (`arm_id` $\ge 1$, or `0` for `None` / dry spin) swinging along a circular arc of radius `arm_length` around `pivot`, optionally carrying a secondary **Side Nozzle** (`SideNozzleSpec`: `side_arm_length_mm`, `side_arm_angle_offset_deg`, `side_arm_branch_dist_mm`) that shares the main arm angle $\theta$ and process `FluidProperties`.
- **Arc Percent (`[-100, 100]`)**: Normalized angular position along a `DispenseArm`'s active sweep path between `p_start` (`-100%`) and `p_end` (`+100%`). Note: sweep interpolation is linear in angle along the arc; `center_pos_percent` maps the wafer center $(0, 0)$ onto this arc.
- **Nozzle**: Fluid outlet mounted on a `DispenseArm` with radius $r_{\text{nozzle}}$ and vertical standoff height $z_{\text{nozzle}}$.

### Recipe & Process Structure

- **Recipe**: Ordered sequence of `Process` segments sharing a global `spin_dir` (`ccw` or `cw`), plus optional tool/fluid overrides.
- **Process**: A single step block within a `Recipe` with `arm_id`, `flow_rate` ($\text{mL/min}$), optional `side_flow_rate_ml_min` ($\text{mL/min}$, active only on dual-nozzle arms), `total_duration` ($\text{s}$), `spin_params` (`Simple` constant RPM or `Speed Ramp` linear RPM), `start_from_center` flag, `steps`, and `FluidProperties` (allowing per-process chemical switching, e.g., etch chemical → DIW rinse → IPA dry).
- **Step**: Waypoint inside a `Process` specifying target arc percent (`pos`) and target speed percentage (`speed` $\in [0, 100]$ of `MAX_NOZZLE_SPEED_MMS`).
- **FluidProperties**: Physical properties of a dispensed liquid: density $\rho$, dynamic viscosity $\mu$, surface tension $\sigma$ (with optional Eötvös thermal scaling), base evaporation rate, electrical conductivity $\kappa$, relative permittivity $\varepsilon_r$, chemical activity `etch_activity`, and acidity/basicity `pH` ($0.0\text{–}14.0$; governing DLVO electrostatic particle repulsion in PRE).
- **Effective Contact Angle ($\theta_{\text{eff}}$)**: Wetting angle of a specific liquid on the wafer surface, derived from the Wafer's Water Contact Angle $\theta_w$ (measured with $23\,^\circ\text{C}$ DIW, $\sigma_w = 72.3\text{ mN/m}$) and the fluid's temperature-adjusted surface tension $\sigma$ via the Girifalco–Good relation, governing the critical dewetting thickness $h_{\text{crit}}$.

### Continuum Thin-Film Fluid Model

- **Liquid Film Thickness ($h(x, y, t)$)**: Continuous local liquid layer height on the wafer surface ($\mu\text{m}$ in UI, $\text{m}$ in solver), evolving via mass-conserving lubrication PDE.
- **Wall Shear Stress ($\tau_w(x, y, t)$)**: Hydrodynamic shear stress exerted by the flowing liquid film on the wafer surface ($\text{Pa}$), computed directly from the velocity profile and film thickness.
- **Chemical Activity / Freshness ($a_{\text{chem}}(x, y, t)$ / $c(x, y, t)$)**: Non-negative advected active reactant field ($\ge 0$; `0.0` for non-etching rinse fluids such as DIW) mixed with incoming nozzle fluid and decaying via reaction/aging $\tau_{\text{chem}}$, coupling into both Etching reaction kinetics and PRE chemical undercut.
- **Critical Dewetting Thickness ($h_{\text{crit}}$)**: Minimum stable continuous film thickness ($\mu\text{m}$); cells with $h < h_{\text{crit}}$ are classified as **Dry** (dewetted), and cells with $h \ge h_{\text{crit}}$ as **Wet**.
- **Dry-out Front**: Moving boundary between Wet and Dry regions during spin-dry or evaporation.
- **Wet Coverage Ratio (%)**: Fraction of active wafer area ($r \le R$) where $h \ge h_{\text{crit}}$.
- **Dry-out Time**: Elapsed process time from spin-dry start (or dispense stop) until Wet Coverage Ratio drops below a target threshold (e.g., 1% or 0%).

### Coupled Physics Outputs

- **Etching Amount**: Cumulative etched material depth/amount integrated from local chemical freshness $c$, film saturation, and hydrodynamic mass-transfer enhancement ($\tau_w$).
- **PRE (Particle Removal Efficiency)**: Percentage reduction of incoming surface defect particles, driven by hydrodynamic drag/lift ($\tau_w$, nozzle jet dynamic pressure), DLVO electrostatic repulsion (`pH`), chemical undercut ($a_{\text{chem}}$), and particle transport/re-deposition across the wafer.
- **Defect Particle Diameter (`pre_defect_size_nm`)**: Median log-normal initial defect particle diameter ($\text{nm}$, default `30.0 nm`), scaling hydrodynamic drag/lift torque and DLVO adhesion energy in the PRE module.
- **Defect Map**: Spatial distribution of remaining unremoved particles $(x, y, d_p)$ on the wafer at end of recipe.
- **Surface Potential (Charging / KPFM)**: Residual electrostatic potential ($\text{V}$) on the wafer surface resulting from Helmholtz–Smoluchowski flow-induced charge separation (`charging_efficiency`, polarity from Wafer), surface diffusion (`surface_diffusion_coeff` scaled by chamber RH%), Maxwell dielectric relaxation through the liquid film modulated by the solid–liquid interfacial trap discharge barrier (`charging_interfacial_relax_coeff`), and spin-off loss of mobile liquid charge.

### Calibration & Optimization

- **DOE Calibration (AutoTuner v2)**: Multi-recipe parameter estimation workflow fitting physical parameters simultaneously against multiple experimental datasets (split into Train and Validation recipes).
- **Global Scale-Invariant Calibration (`global_scale` / $K^*$)**: Default DOE normalization mode solving a single shared least-squares scale factor $K^*$ across all `train` entries to preserve cross-recipe amplitude ratios while analytically folding $K^*$ back into the target's physical scale parameter (`etching_global_scale` or `charging_efficiency`).
- **Log-scale Search Space**: Optuna sampling with `log=True` for parameters spanning multiple orders of magnitude (e.g., `charging_efficiency`, `charging_interfacial_relax_coeff`, `pre_alpha`).
- **Normalized RMSE / $R^2$**: Scale-invariant goodness-of-fit metrics over the valid wafer radius (excluding Edge Exclusion).

---

## Terms to Avoid / Replace (from v1)

- **Avoid**: Using discrete particle count or "water residence time" as a proxy for **Liquid Film Thickness**. Use $h(x, y, t)$ from the continuum film solver.
- **Avoid**: Unscaled `dt`-dependent event probabilities or deposits (e.g., `p_redep` without `dt`, `deposit += const` without `dt`). All rates must be physically time-consistent ($\text{s}^{-1}$ or flux $\text{m/s}$).
- **Avoid**: Mixing `constants.py` and `simulation_config_def.py` as competing sources of defaults. Use one canonical config schema (`SimConfig`).
