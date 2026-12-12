"""Data models for AutoTuner v2 (DOE and Normalized Shape Calibration)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from eos_sim.core.config import PARAMETER_REGISTRY, ParamType, SimConfig
from eos_sim.core.models import (
    EnvironmentProperties,
    MachineConfig,
    Recipe,
    WaferGeometry,
)

CalibrationTarget = Literal["etching", "pre", "charging"]
NormalizationMode = Literal["global_scale", "mean", "minmax", "none"]
SpatialWeightingMode = Literal["area", "uniform"]
DatasetSplit = Literal["train", "validation"]
ZoneName = Literal["center", "mid", "edge"]
BoundarySide = Literal["low", "high"]
IdentifiabilityStatus = Literal[
    "tightly_constrained",
    "moderately_constrained",
    "loosely_determined",
    "insufficient_trials",
]
VALID_NORMALIZATION_MODES: tuple[NormalizationMode, ...] = ("global_scale", "mean", "minmax", "none")
DEFAULT_NORMALIZATION_MODE: NormalizationMode = "global_scale"
VALID_SPATIAL_WEIGHTING_MODES: tuple[SpatialWeightingMode, ...] = ("area", "uniform")
DEFAULT_SPATIAL_WEIGHTING_MODE: SpatialWeightingMode = "area"
_GLOBAL_SCALE_FIELD_BY_TARGET: dict[CalibrationTarget, tuple[str, bool]] = {
    "etching": ("etching_global_scale", False),
    "charging": ("kpfm_capacitance", True),
}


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


def fold_global_scale_into_config(
    config: SimConfig,
    target: CalibrationTarget,
    global_scale_factor: float | None,
) -> SimConfig:
    """Analytically fold global K* scale factor into the target's physical scale parameter."""
    if (
        global_scale_factor is None
        or not math.isfinite(global_scale_factor)
        or global_scale_factor <= 0.0
    ):
        return config
    spec = _GLOBAL_SCALE_FIELD_BY_TARGET.get(target)
    if spec is None:
        return config
    field_name, is_inverse = spec
    k_star = float(global_scale_factor)
    base_val = float(getattr(config, field_name))
    new_val = base_val / k_star if is_inverse else base_val * k_star
    updates: dict[str, Any] = {field_name: new_val}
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
    target: CalibrationTarget | None = None
    wafer: WaferGeometry | None = None
    environment: EnvironmentProperties | None = None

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
        if self.target is not None and self.target not in ("etching", "pre", "charging"):
            raise ValueError(f"Unsupported calibration target: {self.target!r}")
        object.__setattr__(self, "exp_radius_mm", r_arr)
        object.__setattr__(self, "exp_values", v_arr)


@dataclass(frozen=True)
class ZoneErrorMetric:
    """Radial zone error breakdown (Center / Mid / Edge) for one evaluated curve."""

    zone: ZoneName
    r_min_mm: float
    r_max_mm: float
    point_count: int
    nrmse: float
    mean_bias: float


@dataclass(frozen=True)
class BoundaryHitWarning:
    """Warning emitted when a calibrated parameter lands near a search bound."""

    parameter_name: str
    value: float
    bound_side: BoundarySide
    bound_value: float
    relative_distance: float


@dataclass(frozen=True)
class ParameterIdentifiability:
    """Top-10% trials identifiability spread and constraint status for one parameter."""

    parameter_name: str
    top_trial_count: int
    normalized_range: float
    normalized_iqr: float
    status: IdentifiabilityStatus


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
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE
    exp_wiwnu_pct: float = math.nan
    pred_wiwnu_pct: float = math.nan
    wiwnu_delta_pct: float = math.nan
    zone_metrics: tuple[ZoneErrorMetric, ...] = ()


@dataclass(frozen=True)
class TrialRecord:
    """Summary of a single completed Optuna calibration trial."""

    trial_number: int
    params: dict[str, float]
    train_loss: float
    best_so_far: float
    stage: str | None = None


@dataclass(frozen=True)
class MultiFidelityCandidate:
    """Coarse-to-fine re-evaluation record for one Top-K candidate."""

    rank_coarse: int
    trial_number: int
    params: dict[str, float]
    coarse_nrmse: float
    fine_nrmse: float
    abs_drift: float
    relative_drift: float
    global_scale_factor: float | None = None


@dataclass(frozen=True)
class MultiFidelityReport:
    """Summary of coarse-to-fine Top-K verification and mesh convergence drift."""

    coarse_grid_resolution: int
    fine_grid_resolution: int
    top_k_requested: int
    candidates: tuple[MultiFidelityCandidate, ...]
    selected_rank_coarse: int
    selected_trial_number: int
    coarse_nrmse: float
    fine_nrmse: float
    abs_drift: float
    relative_drift: float
    drift_threshold: float
    drift_warning: str | None = None
    local_refinement_trials: int = 0
    local_refinement_improved: bool = False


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
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE
    used_liquid_cache: bool = False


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
    global_scale_factor: float | None = None
    spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE
    boundary_warnings: tuple[BoundaryHitWarning, ...] = ()
    used_liquid_cache: bool = False
    is_underdetermined: bool = False
    underdetermined_warning: str | None = None
    parameter_identifiability: tuple[ParameterIdentifiability, ...] = ()
    used_hierarchical: bool = False
    stage1_param_names: tuple[str, ...] = ()
    stage2_param_names: tuple[str, ...] = ()
    multi_fidelity: MultiFidelityReport | None = None

    def apply_to_config(self, config: SimConfig) -> SimConfig:
        """Return a copy of config with calibrated best_params and folded global scale applied."""
        updated = apply_params_to_sim_config(config, self.best_params)
        if self.normalization == "global_scale" and self.global_scale_factor is not None:
            spec = _GLOBAL_SCALE_FIELD_BY_TARGET.get(self.target)
            if spec is not None:
                field_name, _ = spec
                updates: dict[str, Any] = {field_name: float(getattr(self.best_config, field_name))}
                updated = replace(updated, **updates)
        return updated
