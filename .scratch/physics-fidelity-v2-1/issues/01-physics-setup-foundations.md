# 01: Physics Setup 物性基礎升級 (`pH`、真實 UPW 電導率、純水接觸角標註、$\sigma(T)$ 與 Girifalco–Good 潤濕)

**What to build:**
Upgrade the material and surface property foundation in Physics Setup so that `WaferGeometry` and `FluidProperties` physically pair to determine effective wetting and critical dewetting thickness $h_{\text{crit}}$ without requiring per-fluid contact-angle overrides:
- Add `ph` ($0.0\text{–}14.0$) to `FluidProperties` and all built-in fluid presets (DIW `7.0`, DI-NH3 `9.5`, SC1 `10.5`, DHF `2.5`, SC2 `1.5`, IPA `7.0`), plus a derived DLVO anti-redeposition factor for aqueous fluids (organic solvents default to neutral `7.0` with no aqueous pH repulsion).
- Update the default DIW preset `conductivity_s_m` to realistic ultrapure water (`5.5e-6 S/m`).
- Extend `auto_temp_scaling` on `FluidProperties` to scale `surface_tension_mn_m` linearly with temperature via Eötvös scaling (aqueous vs. organic slopes).
- Clearly label Wafer `contact_angle_deg` in the Physics Setup UI as **Water Contact Angle (deg)** (measured with $23\,^\circ\text{C}$ DIW, $\sigma_w = 72.3\text{ mN/m}$), and derive effective contact angle $\theta_{\text{eff}}$ for any fluid using the Girifalco–Good relation before computing $h_{\text{crit}}$.
- Surface live derived $\sigma(T)$ and DLVO repulsion factor readouts on the Fluid Physics Setup tab, and ensure legacy Recipe JSON / Preset files missing `ph` load cleanly with sensible defaults.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

**Difficulty:** Low–Medium

**Recommended workflow:** Use `/tdd` first to lock in Girifalco–Good wetting, $\sigma(T)$ scaling, and backward-compatible deserialization invariants.

## Acceptance Criteria

- [ ] `FluidProperties` validates `ph` in `[0.0, 14.0]`, includes `ph` in `cache_key()` / `to_dict()` / `from_dict()`, and loads legacy JSON dicts without `ph` using defaults.
- [ ] Built-in `FluidProperties` presets carry realistic `ph` values and DIW uses `conductivity_s_m = 5.5e-6`.
- [ ] When `auto_temp_scaling=True`, `effective_surface_tension_mn_m()` decreases with temperature for both `aqueous` and `organic` solvents and preserves the `23 °C` reference value exactly.
- [ ] Effective contact angle $\theta_{\text{eff}}$ reproduces $\theta_w$ identically for DIW at $23\,^\circ\text{C}$ and yields complete wetting ($\theta_{\text{eff}} \approx 0^\circ$) for IPA on Bare Si ($75^\circ$ WCA), lowering derived $h_{\text{crit}}$ accordingly.
- [ ] Physics Setup UI clearly annotates Water Contact Angle and displays live derived $\sigma(T)$ and DLVO repulsion readouts on the Fluid tab.
