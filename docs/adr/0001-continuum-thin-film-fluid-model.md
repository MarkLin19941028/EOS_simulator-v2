# ADR-0001: Continuum Thin-Film Fluid Model for v2 Core Engine

- **Status**: Accepted
- **Date**: 2026-12-05

## Context

In v1 (`simulation_engine.py`), liquid flow on the rotating wafer is simulated using up to `8,000` discrete Lagrangian particles (`P_FALLING`, `P_ON_WAFER`) subject to heuristic radial acceleration, Weber-modified resistance, and exponential damping. This design has structural limitations:

1. **No physical film thickness $h(x, y, t)$**: Particle counts cannot enforce volume/mass conservation and depend heavily on `PARTICLE_MAX_COUNT`, `PARTICLE_SPAWN_MULTIPLIER`, and `fast_particle_scale`.
2. **Cannot simulate spin-dry or dry-out fronts**: Particles simply disappear via arbitrary `life` decay or exiting $r > R + 20\text{ mm}$, making it impossible to quantify wet coverage %, dry-out time, or dry-out front progression.
3. **Downstream physics coupling is ad-hoc and `dt`-sensitive**: `etchingamount_generator.py`, `PRE_generator.py`, and `charging_generator.py` loop over active particles in Python and stamp Gaussian kernels onto separate 300×300 grids, introducing `dt`-dependent drift, O(N) Python overhead, and inconsistent coordinate offsets.

## Decision

Build the v2 fluid engine (`eos_sim/physics/film_solver.py`) as a **2D Eulerian continuum thin-film lubrication solver** on the wafer-frame grid:

- Solve height-averaged thin-film mass conservation:
  $$\frac{\partial h}{\partial t} + \nabla \cdot \mathbf{q}(h, \omega, \mu, \sigma) = S_{\text{nozzle}}(x,y,t) - E(r, \omega, h)$$
  using Emslie–Bonner–Peck centrifugal flux ($q_r \propto \frac{\rho \omega^2 r h^3}{3\mu}$), capillary/hydrostatic leveling, mass-conserving volumetric nozzle injection $S_{\text{nozzle}}$ matching actual flow rate $Q$, and RPM-dependent evaporation $E$.
- Derive physical **wall shear stress** $\tau_w(x,y,t)$, depth-averaged velocity $\mathbf{u}(x,y,t)$, and **chemical freshness** $c(x,y,t)$ directly from the film state.
- Track **wet/dry state** via a critical dewetting thickness $h_{\text{crit}}$, enabling direct measurement of Wet Coverage Ratio (%) and Dry-out Time.
- Implement the full time-step evolution inside `@njit(parallel=True)` Numba kernels (`prange`), using adaptive CFL sub-stepping for numerical stability and zero per-step Python particle loops.

## Consequences

### Positive
- Exact liquid volume/mass conservation independent of grid resolution or time step `dt`.
- Native simulation of liquid film thickness ($\mu\text{m}$), spin-dry dry-out fronts, and per-process fluid property switching (e.g., chemical → DIW → IPA).
- Unified $(h, \mathbf{u}, \tau_w, c)$ fields feed directly into Etching, PRE, and Charging without duplicating simulation loops.
- Orders-of-magnitude faster execution and true multi-core CPU utilization via Numba `prange`.

### Negative / Trade-offs
- Explicit PDE solvers require careful CFL / stability time-step control at high RPM or thick-film spikes near the nozzle impact zone.
- Switching from v1 heuristic parameters to physical continuum parameters means v1 `POR.txt` tuning guesses cannot be carried over 1-to-1 and must be re-calibrated via AutoTuner v2.
