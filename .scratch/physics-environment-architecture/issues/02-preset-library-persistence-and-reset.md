# 02: Unified Preset Library Persistence & Reset-to-Original

**Status:** open  
**Blocked by:** 01  
**Phase:** Phase 2 — Preset Persistence  
**Recommended Checkpoint:** `/tdd` (unit tests for JSON persistence, CRUD guards, and category reset)  
**Spec:** [spec.md](../spec.md)

## What to build

Implement a clean, file-backed `PresetLibrary` manager (`~/.eos_sim/presets.json`) that seeds from immutable factory defaults on first run, supports full user CRUD (create, edit, rename, delete with $\ge 1$ item guard) across all 4 categories, and provides `reset_category()` ("Reset to Original Presets") plus JSON import/export.

### Scope

1. **Preset Library Manager (`eos_sim/core/presets.py`)**:
   - Load from `~/.eos_sim/presets.json` (configurable path for testing); auto-seed from Factory Defaults if missing or corrupt-backed-up.
   - Implement `list_presets(category)`, `get_preset(category, name)`, `upsert_preset(category, item)`, `delete_preset(category, name)` (reject deleting the last remaining preset in a category).
   - Implement `reset_category(category)` restoring only that category to Factory Defaults, and `reset_all()`.
   - Implement `export_library_json()` / `import_library_json(data, mode="merge"|"replace")` for cross-machine sharing.
2. **Fluid Library Integration**:
   - Provide lookup helper to resolve a `Process`'s selected `Fluid` name against the active `PresetLibrary` (falling back to the Process's embedded snapshot if a preset was renamed/deleted).

## Acceptance Criteria

- [ ] First-run initialization creates `~/.eos_sim/presets.json` containing all 4 Wafer, 6 Fluid, 2 Tool, and 3 Environment factory presets.
- [ ] Editing, adding, and deleting presets persists across reloads; deleting the final remaining preset in any category raises a clear validation error.
- [ ] `reset_category("fluid")` restores the 6 original Fluid presets without altering user edits in `wafer`, `tool`, or `environment`.
- [ ] Library JSON export/import round-trips cleanly.

## Comments
