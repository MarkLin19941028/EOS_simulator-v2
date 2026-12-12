# 06: Compact `Recipe Editor` Header, Active Setup Bar & Streamlined `Process Details`

**Status:** open  
**Blocked by:** 04, 05  
**Phase:** Phase 6 — UI Architecture (Part 2)  
**Recommended Checkpoint:** 人工檢查 (Manual UI inspection) + `/code-review` (full end-to-end verification)  
**Spec:** [spec.md](../spec.md)

## What to build

Streamline `Recipe Editor` (`eos_sim/ui/app.py`) so users focus purely on recipe composition: compact top expanders, a single-row `Active Setup` bar (including `Spin Direction` default `ccw`), and a denser, cleaner `Process Details` card with only a `Fluid` dropdown.

### Scope

1. **Compact Top Header (`eos_sim/ui/app.py`)**:
   - Remove `Tool Settings` expander from `Recipe Editor` (moved to `Physics Setup`).
   - Keep only `Import / Export Recipe` and `Render Settings` (exposing only essential numerical/render controls such as `Grid Resolution`, `Output FPS`, `Keyframe FPS`), styled to occupy minimal vertical space when collapsed.
2. **Single-Row `Active Setup` Bar (`eos_sim/ui/app.py`)**:
   - Directly below top header, render a compact 4-column bar:
     - `Tool` preset selector (from Tool Library)
     - `Wafer` preset selector (from Wafer Library)
     - `Environment` preset selector (from Environment Library)
     - `Spin Direction` (`ccw` / `cw`, default `ccw`)
   - Changing any selector updates `st.session_state` immediately for Live Preview, Explorers, AutoTuner, and Batch Export.
3. **Redesigned `Process Details` Card (`eos_sim/ui/app.py`)**:
   - Remove the 6 per-process Fluid physical property number inputs (`Viscosity`, `Surface Tension`, `Evaporation Rate`, `Density`, `Conductivity`, `Relative Permittivity`) and any spin direction UI.
   - Replace with a single `Fluid` preset dropdown (sourced from Fluid Library, displaying key tag such as temp/etch status), and tighten the grid layout of `Arm`, `Flow Rate`, `Duration`, `Spin Mode/RPM`, `Start from Center`, and `Sweep Steps`.
4. **Downstream Propagation (`eos_sim/ui/app.py`, `eos_sim/ui/live_preview.py`)**:
   - Ensure Live Preview, Etching/PRE/Charging Explorers, AutoTuner v2, and Batch Export read the active `Wafer`, `Environment`, `Tool`, and `Recipe` consistently.

## Acceptance Criteria

- [ ] When top expanders are collapsed, `Recipe Editor` header + `Active Setup` bar fits cleanly in minimal vertical space.
- [ ] `Process Details` no longer shows the 6 Fluid numeric inputs; selecting a Fluid from the dropdown applies its full properties + temperature scaling to Live Preview and all Explorers.
- [ ] `Spin Direction` (`ccw` default) is controlled solely from the `Active Setup` bar and applies globally to the recipe.
- [ ] Full end-to-end simulation runs cleanly across `Recipe Editor` Live Preview and all 3 Explorer pages.

## Comments
