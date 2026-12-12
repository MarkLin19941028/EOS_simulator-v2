# 03: First-Order Physics Couplings & LiquidTrajectoryCache Key Integration

**Status:** open  
**Blocked by:** 01  
**Phase:** Phase 3 — Physics Engine Integration  
**Recommended Checkpoint:** `/tdd` + `/code-review` (verify physics equations, conservation, and cache invalidation)  
**Spec:** [spec.md](../spec.md)

## What to build

Wire the 4 physical domains into `ContinuumFilmSolver`, `EtchingModule`, `PREModule`, `ChargingModule`, `runner.py`, and `LiquidTrajectoryCache` using fast, numerically stable first-order couplings.

### Scope

1. **Thin Film & Environment Coupling (`eos_sim/physics/film_solver.py`, `eos_sim/physics/runner.py`)**:
   - Pass `Wafer`, `Environment`, and `Tool` SI properties into `run_simulation` / `ContinuumFilmSolver`.
   - Apply `Fluid` thermal scaling ($\mu(T), E_0(T)$) when `auto_temp_scaling=True`.
   - Apply `Environment` RH% suppression for `solvent_type == "aqueous"` only (skip for `"organic"`), add `exhaust_airflow_m_s` convective term, and upgrade spin evaporation from linear $|\omega|$ to $\sqrt{|\omega|}$.
   - Derive baseline $h_{\text{crit}}$ from `Wafer.contact_angle_deg` (preserving `SimConfig` override compatibility for AutoTuner).
2. **Etching, PRE & Charging Couplings (`etching.py`, `pre.py`, `charging.py`)**:
   - **`EtchingModule`**: Multiply rate by `Fluid.etch_activity` (with Arrhenius thermal scaling) so DIW/DI-NH₃/IPA (`0.0`) do not etch.
   - **`ChargingModule`**: Compute $C_{\text{kpfm}} = \varepsilon_0 \varepsilon_{\text{ox}} / d_{\text{ox}}$ from `Wafer` dielectric stack and apply `surface_charge_polarity`.
   - **Unified Nozzle Footprint**: Derive $r_{\text{imp}} = r_{\text{nozzle}} + k_{\text{spread}} \cdot z_{\text{nozzle}}$ from `Tool` geometry across Thin Film, Etching, PRE, and Charging.
3. **Cache & AutoTuner Compatibility (`eos_sim/physics/liquid_cache.py`, `eos_sim/calibration/engine.py`)**:
   - Include `Wafer`, `Environment`, `Tool` (including nozzle geometry & timing), and new `Fluid` fields (`temperature_c`, `solvent_type`, `auto_temp_scaling`, `etch_activity`) in `compute_liquid_cache_key`.
   - Ensure `run_simulation` signatures remain backward-compatible when `wafer` / `environment` are omitted (defaulting to standard factory presets).

## Acceptance Criteria

- [ ] Multi-step recipe (DHF $\to$ DIW $\to$ IPA) produces zero additional etching during DIW rinse and IPA dry steps.
- [ ] `Dry N2 Purge` (`5% RH`) dries aqueous DIW significantly faster than `High Humidity Rinse` (`75% RH`), while `IPA` (`organic`) evaporation is unaffected by `RH%`.
- [ ] `60°C` SC1/DIW exhibits lower viscosity and faster evaporation/etching than `23°C`.
- [ ] Changing `Wafer`, `Environment`, `Tool.nozzle_z_height_mm`, or `Fluid.temperature_c` invalidates `compute_liquid_cache_key`.
- [ ] Existing calibration and physics test suites pass.

## Comments
