"""Data models for AutoTuner v2 (DOE and Normalized Shape Calibration)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import PARAMETER_REGISTRY, ParamType, SimConfig
from eos_sim.core.models import MachineConfig, Recipe

CalibrationTarget = Literal["etching", "pre", "charging"]
NormalizationMode = Literal["mean", "minmax", "none"]
DatasetSplit = Literal["train", "validation"]


def apply_params_to_sim_config(
    config: SimConfig,
    params: dict[str, float],
    **extra_updates: Any,
) -> SimConfig:
    """Return a copy of SimConfig with calibrated parameters and optional overrides applied."""
    updates: dict[str, Any] = dict(extra_updates)
    for name, val in params.items():
        meta = PARAMETER_REGISTRY[name]
        updates[name] = int(round(val)) if meta.param_type == "int" else float(val)
    return replace(config, **updates)


@dataclass(frozen=True)
class TuningParameterSpec:
    """User-facing parameter specification for calibration search space."""

    name: str
    low: float | None = None
    high: float | None = None
    log_scale: bool | None = None

    def __post_init__(self) -> None:
        if self.name not in PARAMETER_REGISTRY:
            raise ValueError(f"Unknown parameter {self.name!r} in PARAMETER_REGISTRY")
        if self.low is not None and self.high is not None and self.low >= self.high:
            raise ValueError(
                f"Parameter {self.name!r} requires low < high, got ({self.low}, {self.high})"
            )


@dataclass(frozen=True)
class ResolvedParameterSpec:
    """Resolved parameter search bounds and log-scale decision."""

    name: str
    label: str
    unit: str
    param_type: ParamType
    low: float
    high: float
    use_log_scale: bool
    baseline_value: float


@dataclass(frozen=True)
class CalibrationDatasetEntry:
    """Single experimental recipe curve belonging to train or validation split."""

    name: str
    recipe: Recipe
    exp_radius_mm: NDArray[np.float64]
    exp_values: NDArray[np.float64]
    split: DatasetSplit = "train"
    weight: float = 1.0
    machine_config: MachineConfig | None = None

    def __post_init__(self) -> None:
        r_arr = np.asarray(self.exp_radius_mm, dtype=np.float64)
        v_arr = np.asarray(self.exp_values, dtype=np.float64)
        if r_arr.ndim != 1 or v_arr.ndim != 1:
            raise ValueError("exp_radius_mm and exp_values must be 1D arrays")
        if r_arr.shape != v_arr.shape:
            raise ValueError(
                f"exp_radius_mm shape {r_arr.shape} does not match exp_values shape {v_arr.shape}"
            )
        if r_arr.size < 2:
            raise ValueError("CalibrationDatasetEntry requires at least 2 radial data points")
        if self.weight <= 0.0:
            raise ValueError(f"weight must be > 0, got {self.weight}")
        object.__setattr__(self, "exp_radius_mm", r_arr)
        object.__setattr__(self, "exp_values", v_arr)


@dataclass(frozen=True)
class EntryCalibrationEvaluation:
    """Per-entry radial fit evaluation and residuals after edge exclusion and normalization."""

    entry_name: str
    split: DatasetSplit
    weight: float
    r_mm: NDArray[np.float64]
    exp_raw: NDArray[np.float64]
    pred_raw: NDArray[np.float64]
    exp_eval: NDArray[np.float64]
    pred_eval: NDArray[np.float64]
    residuals: NDArray[np.float64]
    rmse: float
    nrmse: float
    mae: float
    r2: float
    excluded_point_count: int


@dataclass(frozen=True)
class TrialRecord:
    """Summary of a single completed Optuna calibration trial."""

    trial_number: int
    params: dict[str, float]
    train_loss: float
    best_so_far: float


@dataclass(frozen=True)
class ParameterSensitivity:
    """One-at-a-time (OAT) parameter sensitivity score and rank."""

    name: str
    label: str
    use_log_scale: bool
    low_value: float
    high_value: float
    loss_at_low: float
    loss_at_high: float
    delta_loss: float
    profile_shift: float
    sensitivity_score: float
    rank: int


@dataclass(frozen=True)
class SensitivityReport:
    """Ranked OAT parameter sensitivity screening report."""

    target: CalibrationTarget
    normalization: NormalizationMode
    edge_exclusion_mm: float
    baseline_loss: float
    items: tuple[ParameterSensitivity, ...]


@dataclass(frozen=True)
class CalibrationResult:
    """Complete DOE calibration output with train/validation diagnostics."""

    target: CalibrationTarget
    normalization: NormalizationMode
    edge_exclusion_mm: float
    used_pre_seed: int | None
    resolved_parameters: tuple[ResolvedParameterSpec, ...]
    baseline_params: dict[str, float]
    best_params: dict[str, float]
    best_config: SimConfig
    baseline_train_nrmse: float
    best_train_nrmse: float
    baseline_val_nrmse: float | None
    best_val_nrmse: float | None
    train_evaluations: tuple[EntryCalibrationEvaluation, ...]
    validation_evaluations: tuple[EntryCalibrationEvaluation, ...]
    baseline_train_evaluations: tuple[EntryCalibrationEvaluation, ...]
    baseline_validation_evaluations: tuple[EntryCalibrationEvaluation, ...]
    trial_history: tuple[TrialRecord, ...]
    n_trials_completed: int
    n_workers: int

    def apply_to_config(self, config: SimConfig) -> SimConfig:
        """Return a copy of config with calibrated best_params applied."""
        return apply_params_to_sim_config(config, self.best_params)
