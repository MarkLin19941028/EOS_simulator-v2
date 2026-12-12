# 04: Recipe I/O Snapshots & Legacy Backward Compatibility

**Status:** open  
**Blocked by:** 01, 02  
**Phase:** Phase 4 — Serialization & Compatibility  
**Recommended Checkpoint:** `/tdd` (round-trip snapshot tests and legacy recipe import tests)  
**Spec:** [spec.md](../spec.md)

## What to build

Update `eos_sim/core/recipe_io.py` (and `RecipeBundle`) so exported recipes embed full snapshots of active `Wafer`, `Fluid`, `Tool`, and `Environment` settings for 100% reproducibility, while legacy `.txt`, `.csv`, and `.json` recipe files import cleanly with safe defaults.

### Scope

1. **RecipeBundle & Snapshot Export (`eos_sim/core/recipe_io.py`)**:
   - Extend `RecipeBundle` to carry `wafer`, `environment`, `machine_config` (`Tool`), `recipe` (with per-process `Fluid` snapshot and `spin_dir`), and `sim_config`.
   - Serialize all 4 physical domains in `.json` and `.txt`/`.csv` recipe exports.
2. **Legacy Backward Compatibility (`eos_sim/core/recipe_io.py`)**:
   - When importing legacy files lacking `wafer` or `environment`, populate defaults (`Thermal SiO2 / TEOS (100nm, 25°)`, `Cleanroom Air`).
   - When importing legacy files lacking `etch_activity` on a `Fluid`, default `etch_activity=1.0` so historical etching recipes behave identically.
   - Ignore removed ghost parameters (`ETCHING_BASE_SPIN_DECAY`, `ETCHING_GEO_SMOOTHING`, `ETCHING_SATURATION_THRESHOLD`) gracefully on import.

## Acceptance Criteria

- [ ] Exporting and re-importing a recipe preserves exact `Wafer`, `Fluid` (including `temperature_c`, `etch_activity`), `Tool`, `Environment`, and `spin_dir` values even if the user later edits or resets `PresetLibrary`.
- [ ] All existing legacy recipe fixtures (`.txt`, `.csv`, `.json`) parse without error and produce expected defaults.

## Comments
