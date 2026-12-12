# 01: 4-Domain Physical Models & Config Cleanup

**Status:** open  
**Blocked by:** None  
**Phase:** Phase 1 — Core Data Schemas  
**Recommended Checkpoint:** `/tdd` (unit tests for schemas, SI conversion, factory presets, and config cleanup)  
**Spec:** [spec.md](../spec.md)

## What to build

Establish the canonical 4-domain physical data models (`Wafer`, `Fluid`, `Tool`, `Environment`), migrate misplaced physical/hardware fields out of `SimConfig`, define immutable factory preset catalogs, and remove the 3 unused Etching ghost parameters.

### Scope

1. **Wafer & Environment Models (`eos_sim/core/models.py`, `eos_sim/core/units.py`)**:
   - Extend `WaferGeometry` (or introduce `WaferProperties` / `WaferPropertiesSI`) with `edge_exclusion_mm`, `contact_angle_deg`, `oxide_thickness_nm`, `oxide_rel_permittivity`, and `surface_charge_polarity`.
   - Add `EnvironmentProperties` / `EnvironmentPropertiesSI` (`ambient_temp_c`, `relative_humidity_pct`, `exhaust_airflow_m_s`).
2. **Fluid Model Expansion (`eos_sim/core/models.py`)**:
   - Add `temperature_c` (default `23.0`), `solvent_type: Literal["aqueous", "organic"]` (default `"aqueous"`), `auto_temp_scaling: bool` (default `True`), and `etch_activity: float` (default `0.0` for new presets; legacy fallback `1.0` handled in I/O).
   - Add `effective_properties(env)` / thermal scaling helpers (Andrade viscosity, Clausius-Clapeyron evaporation, Arrhenius etch activity).
3. **Tool Model Consolidation (`eos_sim/core/models.py`)**:
   - Migrate `transition_arm_speed_ratio`, `arm_change_pause_s`, and `center_pause_s` into `MachineConfig` / `MachineConfigSI`.
   - Add helper to compute first-order impingement footprint $r_{\text{imp}} = r_{\text{nozzle}} + k_{\text{spread}} \cdot z_{\text{nozzle}}$.
   - Clean up factory tool preset names to `"EOS"` and `"DNS"` (without speed suffixes).
4. **Factory Preset Catalogs (`eos_sim/core/presets.py` or `eos_sim/core/models.py`)**:
   - Define immutable factory defaults: 4 `Wafer` presets, 6 `Fluid` presets (`DIW`, `DI-NH3`, `IPA`, `DHF (1:500)`, `SC1`, `SC2`), 2 `Tool` presets (`EOS`, `DNS`), and 3 `Environment` presets.
5. **Dead-Parameter Cleanup (`eos_sim/core/config.py`, `eos_sim/core/recipe_io.py`)**:
   - Remove unused `etching_base_spin_decay_per_s`, `etching_geo_smoothing`, and `etching_saturation_threshold` from `PARAMETER_REGISTRY`, `SimConfig`, `SimConfigSI`, and `recipe_io.py`.

## Acceptance Criteria

- [ ] All 4 physical domain dataclasses serialize/deserialize cleanly via `to_dict()` / `from_dict()` and convert to `*_SI` snapshots.
- [ ] All 15 factory presets (4 Wafer, 6 Fluid, 2 Tool, 3 Environment) pass validation and unit tests.
- [ ] Thermal scaling helpers produce expected viscosity reduction and evaporation increase at `60°C` vs. `23°C` for both `aqueous` and `organic`.
- [ ] Unused Etching ghost parameters are removed without breaking existing `SimConfig.from_dict()` on legacy dicts.

## Comments
