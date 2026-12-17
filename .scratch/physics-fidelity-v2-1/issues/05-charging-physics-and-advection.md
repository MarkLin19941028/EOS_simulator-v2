# 05: Charging 模組物理與參數全面重構 (Helmholtz–Smoluchowski、介面放電能障、$\sigma_l$ 真實平流與 RH% 消散)

**What to build:**
Overhaul the Charging (KPFM Surface Potential) module to achieve physically grounded magnitudes, spatial transport, and environmental coupling with a minimal 3-parameter calibration surface:
- **Helmholtz–Smoluchowski streaming current**: Compute charge separation $J_{\text{sep}} \propto \eta \cdot p_{\text{wafer}} \cdot \tau_w \cdot (1 + e^{-r_{\text{noz}}^2 / 2\sigma_{\text{imp}}^2})$ with non-negative `charging_efficiency` (polarity governed solely by Wafer `surface_charge_polarity`), removing the $\omega^6$ over-scaling (`charging_rpm_factor`) and using Tool impingement footprint directly.
- **Separated bulk vs. interfacial relaxation**: Keep bulk liquid Maxwell relaxation $\tau_M = \varepsilon / \kappa$ on $\sigma_l$ while introducing `charging_interfacial_relax_coeff` for solid-liquid interfacial trap discharge on $\sigma_s$, enabling realistic KPFM potentials under real UPW conductivity (`5.5e-6 S/m`) while high-conductivity DI-NH3 discharges rapidly toward `0 V`.
- **2D upwind advection of liquid charge $\sigma_l$**: Replace empirical `k_spin` decay with 2D upwind advection of $\sigma_l$ along fluid velocity $(u_x, u_y)$ with natural wafer-rim outflow.
- **RH%-coupled surface diffusion & 3-knob Explorer**: Scale `surface_diffusion_coeff` ($\text{mm}^2/\text{s}$ at $45\%$ RH) by chamber `relative_humidity_pct` (strongly suppressed in Dry N2, accelerated in High Humidity), compute KPFM capacitance solely from Wafer oxide stack, and streamline Charging Explorer to (`charging_efficiency`, `charging_interfacial_relax_coeff`, `surface_diffusion_coeff`).

**Blocked by:** 01: Physics Setup 物性基礎升級, 02: Liquid Thickness 蒸發驅動力、噴流徑向動量與熱藥液徑向冷卻

**Status:** ready-for-agent

**Difficulty:** High

**Recommended workflow:** Use `/tdd` to verify UPW vs. DI-NH3 potential separation, Dry N2 vs. High Humidity surface diffusion, $\sigma_l$ advection conservation/outflow, and polarity sign consistency; run **`/code-review` (Checkpoint B)** with Ticket 04.

## Acceptance Criteria

- [ ] With real UPW conductivity (`5.5e-6 S/m`), Thermal SiO2 accumulates realistic non-zero negative KPFM potential, whereas DI-NH3 (`1e-3 S/m`) relaxes rapidly near `0 V`.
- [ ] Liquid charge $\sigma_l$ advects radially outward with $(u_x, u_y)$ without numerical instability and exits cleanly at the wafer rim.
- [ ] Dry N2 (`5%` RH) retains sharper spatial charge gradients than High Humidity (`75%` RH) over the same post-rinse dry spin.
- [ ] Charging Explorer exposes only `charging_efficiency`, `charging_interfacial_relax_coeff`, and `surface_diffusion_coeff`, with KPFM capacitance derived exclusively from Wafer oxide thickness and permittivity.
