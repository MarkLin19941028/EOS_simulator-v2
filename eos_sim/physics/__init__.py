"""Continuum thin-film physics solvers and simulation runner."""

from eos_sim.physics.cadence import StepCadenceRecorder
from eos_sim.physics.charging import ChargingKeyframe, ChargingModule, ChargingResult
from eos_sim.physics.etching import EtchingKeyframe, EtchingModule, EtchingResult
from eos_sim.physics.film_solver import ContinuumFilmSolver, FilmSolverState
from eos_sim.physics.pre import PREKeyframe, PREModule, PREResult
from eos_sim.physics.radial import (
    RadialBinner,
    RadialProfile,
    WaferGrid,
    bin_radial_samples,
    build_wafer_grid,
    compute_radial_profile,
)
from eos_sim.physics.runner import (
    CoupledPhysicsModule,
    FilmKeyframe,
    FluidSICache,
    MassBalanceSummary,
    SimulationResult,
    TimeSeriesDiagnostics,
    build_coupled_module,
    compute_dry_out_front,
    run_simulation,
    step_film_interval,
)

__all__ = [
    "ChargingKeyframe",
    "ChargingModule",
    "ChargingResult",
    "ContinuumFilmSolver",
    "CoupledPhysicsModule",
    "EtchingKeyframe",
    "EtchingModule",
    "EtchingResult",
    "FilmKeyframe",
    "FilmSolverState",
    "FluidSICache",
    "MassBalanceSummary",
    "PREKeyframe",
    "PREModule",
    "PREResult",
    "RadialBinner",
    "RadialProfile",
    "SimulationResult",
    "StepCadenceRecorder",
    "TimeSeriesDiagnostics",
    "WaferGrid",
    "bin_radial_samples",
    "build_coupled_module",
    "build_wafer_grid",
    "compute_dry_out_front",
    "compute_radial_profile",
    "run_simulation",
    "step_film_interval",
]
