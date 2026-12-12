# 05: Dedicated `Physics Setup` UI Page & Unified Preset CRUD

**Status:** open  
**Blocked by:** 02, 03  
**Phase:** Phase 5 — UI Architecture (Part 1)  
**Recommended Checkpoint:** 人工檢查 (Manual UI inspection) + Streamlit import/render smoke test  
**Spec:** [spec.md](../spec.md)

## What to build

Create a dedicated `Physics Setup` page in the Streamlit sidebar with 4 clean tabs (`Wafer | Fluid | Tool | Environment`), unified editable Preset CRUD, `Reset to Original Presets`, and live derived physical readouts.

### Scope

1. **Sidebar Navigation (`eos_sim/ui/app.py`)**:
   - Add `"Physics Setup"` page in the sidebar workspace selector (positioned near the top, above or alongside `Recipe Editor`).
2. **4-Tab `Physics Setup` View (`eos_sim/ui/physics_setup.py` + `eos_sim/ui/app.py`)**:
   - **`Wafer` Tab**: Preset selector + `+ New` / `Save` / `Delete` / `Reset to Original Presets`; inputs for `diameter_mm`, `edge_exclusion_mm`, `contact_angle_deg`, `oxide_thickness_nm`, `oxide_rel_permittivity`, `surface_charge_polarity`; live readout of derived $h_{\text{crit}}$ and $C_{\text{kpfm}}$.
   - **`Fluid` Tab**: Preset selector + CRUD + `Reset to Original Presets`; inputs for `solvent_type`, `temperature_c`, `auto_temp_scaling`, `etch_activity`, and 6 base properties; live readout of effective $\mu(T)$, $E_0(T)$, and $A_{\text{eff}}(T)$.
   - **`Tool` Tab**: Preset selector (`EOS`, `DNS`, or user-created) + CRUD + `Reset to Original Presets`; inputs for `max_nozzle_speed_mms`, `transition_arm_speed_ratio`, `arm_change_pause_s`, `center_pause_s`, `nozzle_radius_mm`, `nozzle_z_height_mm`, and collapsible `Arm Geometry (Arm 1/2/3)`; live readout of derived $r_{\text{imp}}$.
   - **`Environment` Tab**: Preset selector + CRUD + `Reset to Original Presets`; inputs for `ambient_temp_c`, `relative_humidity_pct`, `exhaust_airflow_m_s`.
   - Compact `Export / Import Preset Library (JSON)` utility bar.
3. **Global Session State Sync**:
   - Edits or active selections in `Physics Setup` immediately update `st.session_state` so all Explorers, AutoTuner v2, and Batch Export use the active setup automatically.

## Acceptance Criteria

- [ ] Users can freely edit, add (`+ New`), and delete presets in all 4 tabs, with a guard preventing deletion of the last preset in a category.
- [ ] Clicking `Reset to Original Presets` (with confirmation) restores the active tab's presets to factory defaults without affecting other tabs.
- [ ] Live derived physical values ($h_{\text{crit}}, C_{\text{kpfm}}, \mu(T), E_0(T), r_{\text{imp}}$) update immediately when inputs change.

## Comments
