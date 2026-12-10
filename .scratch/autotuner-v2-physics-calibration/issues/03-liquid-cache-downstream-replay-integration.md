# 03: LiquidTrajectoryCache Downstream Replay Integration

**Status:** open  
**Blocked by:** 01  
**Phase:** Phase 2 — Cache Speedup, Anti-Noise & Identifiability  
**Spec:** [spec.md](../spec.md)

## What to build

Integrate the existing `LiquidTrajectoryCache` (`eos_sim/physics/liquid_cache.py`) into `eos_sim/calibration/engine.py` so Optuna trials and OAT probes that only modify downstream parameters reuse cached 2D thin-film trajectories instead of re-solving the continuum PDE on every evaluation.

### Scope

1. **Cache-Aware Evaluation Worker (`eos_sim/calibration/engine.py`)**:
   - Detect when tuned parameters are purely downstream (no `Thin Film` parameters, and for `etching`, `etching_tau_s` is fixed).
   - Pre-populate or lazily populate `LiquidTrajectoryCache` per DOE entry (keyed by recipe, machine, and upstream `SimConfig` fields) and replay downstream physics (`etching`, `pre`, `charging`) from cached trajectories.
   - Fall back cleanly to full `run_simulation` whenever upstream parameters or `etching_tau_s` are part of the search space.
2. **ProcessPool Compatibility (`eos_sim/calibration/engine.py`, `physics/liquid_cache.py`)**:
   - Ensure disk-backed cache lookups/replays work safely across `ProcessPoolExecutor` workers (`n_workers > 1`) without race conditions.

## Acceptance Criteria

- [ ] Downstream-only calibration trials reuse cached liquid trajectories and produce numerically equivalent `RadialProfile` outputs to uncached `run_simulation`.
- [ ] `etching_tau_s` changes correctly invalidate/bypass downstream-only caching (since `tau_chem` couples into `ContinuumFilmSolver`).
- [ ] Multi-worker (`n_workers > 1`) calibration with caching enabled completes without file-lock or race-condition errors.

## Comments
