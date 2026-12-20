# 04: Dual-Nozzle Coupled Physics Modules (Etching, PRE, Charging) & Explorer Plots

**What to build:** Extend the Etching, PRE, and Charging coupled physics modules (including their Numba kernels and keyframes) to incorporate impingement, jet dynamic pressure, and spray-zone charging from both active nozzles weighted by their respective flow rates, and update Physics Explorer 2D wafer maps to display markers for all active nozzles in the Wafer Frame.

**Blocked by:** 03 (Dual-Nozzle Continuum Thin-Film Solver, Runner & Liquid Cache)

**Status:** ready-for-agent

## Acceptance Criteria

- [ ] `EtchingModule` accumulates impingement enhancement from both active nozzles when spraying simultaneously, and matches legacy behavior when only the main nozzle is active.
- [ ] `PREModule` computes jet dynamic pressure and impingement footprint effects for both active nozzles (weighted by each nozzle's flow rate).
- [ ] `ChargingModule` applies spray-zone charge separation across both active nozzle footprints.
- [ ] Coupled module keyframes preserve dual-nozzle wafer-frame positions for replay and visualization.
- [ ] Physics Explorer 2D plots render markers for all active nozzles in the Wafer Frame (single marker when only one nozzle is active, two markers when both are active).
- [ ] Unit tests verify Etching, PRE, and Charging under Main-only (backward equivalence), Side-only, and Both-nozzle conditions, as well as Explorer 2D plot nozzle marker rendering.

## TDD Edge Cases & Extreme Inputs

- [ ] **Non-etching fluid (`etch_activity = 0.0`)**: Dual-nozzle impingement produces strictly `0.0` cumulative etching (no phantom etch from impingement bonus).
- [ ] **Dry wafer (`h = 0`) & zero flow (`0.0 / 0.0`)**: Stepping Etching, PRE, and Charging with zero film or zero flow produces no `NaN` / `Inf`, removes zero particles, and generates no spurious charging potential.
- [ ] **Empty / exhausted PRE particle array**: `PREModule` handles `0` initial particles or all particles already removed without index/empty-array errors under dual-nozzle stepping.
- [ ] **Extreme Charging conductivity & high flow**: Near-insulating fluid (`conductivity_s_m = 0.0` or `1e-12 S/m`) with high dual-nozzle flow does not trigger exponential overflow (`exp` overflow / `NaN` / `Inf`).
- [ ] **Mixed on-wafer / off-wafer nozzles**: One nozzle on-wafer and the other off-wafer (or both off-wafer) produces finite, physically bounded fields with no `NaN`.
- [ ] **Coincident dual nozzles**: Overlapping footprints keep impingement bonus and jet dynamic pressure finite and monotonic.
- [ ] **Explorer 2D plots with `None` / 1 / 2 nozzles**: Plot helpers render cleanly when active nozzle list is empty (Dry Spin), length 1 (Main or Side), or length 2 (Both) without `None` unpacking errors.
