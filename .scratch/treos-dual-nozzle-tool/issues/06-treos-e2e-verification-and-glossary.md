# 06: End-to-End TREOS Verification, Tool-Switch Guardrails & Glossary Update

**What to build:** Verify the complete TREOS dual-nozzle workflow end-to-end across all physics modules, Live Preview, exports, Recipe JSON round-trips, and EOS ↔ TREOS tool switching, and update `GLOSSARY.md` to reflect flexible `DispenseArm` IDs and optional Side Nozzle terminology.

**Blocked by:** 04 (Dual-Nozzle Coupled Physics Modules (Etching, PRE, Charging) & Explorer Plots), 05 (Live Preview, Moving Pattern & MP4/PNG Export for Dual-Nozzle Arms)

**Status:** ready-for-agent

## Acceptance Criteria

- [ ] Integration tests execute a full multi-process TREOS recipe (Arm 1 → Arm 2 Main only → Arm 2 Side only → Arm 2 Both → Dry Spin) across Liquid, Etching, PRE, Charging, Live Preview bundle generation, and MP4/PNG exports with valid physical outputs and zero errors.
- [ ] Regression tests verify EOS ↔ TREOS switching preserves original Recipe data when incompatible arms exist (e.g., `Arm 3` on TREOS) and properly blocks simulation until resolved.
- [ ] Recipe JSON export/import round-trips preserve `side_flow_rate_ml_min` and TREOS `MachineConfig` arm geometry.
- [ ] `GLOSSARY.md` is updated to document flexible `DispenseArm` IDs (`arm_id >= 1`, `0` for dry spin) and optional Side Nozzle / dual-nozzle dispensing terminology.
- [ ] Full `pytest` test suite passes green.
