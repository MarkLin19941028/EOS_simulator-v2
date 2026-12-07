"""Headless DOE calibration and Normalized Shape AutoTuner v2 package."""

from eos_sim.calibration.engine import (
    CORE_PARAMETERS_BY_TARGET,
    build_synthetic_dataset_entry,
    compute_pre_radial_pct_profile,
    default_tuning_parameters,
    resolve_parameter_space,
    run_calibration,
    run_sensitivity_analysis,
)
from eos_sim.calibration.jobs import (
    CalibrationJobKind,
    CalibrationJobManager,
    CalibrationJobSnapshot,
    CalibrationJobStatus,
)
from eos_sim.calibration.metrics import (
    apply_edge_exclusion_mask,
    evaluate_radial_fit,
    normalize_curve,
    parse_experimental_curve_csv,
    should_use_log_scale,
)
from eos_sim.calibration.models import (
    CalibrationDatasetEntry,
    CalibrationResult,
    CalibrationTarget,
    DatasetSplit,
    EntryCalibrationEvaluation,
    NormalizationMode,
    ParameterSensitivity,
    ResolvedParameterSpec,
    SensitivityReport,
    TrialRecord,
    TuningParameterSpec,
    apply_params_to_sim_config,
)

__all__ = [
    "CORE_PARAMETERS_BY_TARGET",
    "CalibrationDatasetEntry",
    "CalibrationJobKind",
    "CalibrationJobManager",
    "CalibrationJobSnapshot",
    "CalibrationJobStatus",
    "CalibrationResult",
    "CalibrationTarget",
    "DatasetSplit",
    "EntryCalibrationEvaluation",
    "NormalizationMode",
    "ParameterSensitivity",
    "ResolvedParameterSpec",
    "SensitivityReport",
    "TrialRecord",
    "TuningParameterSpec",
    "apply_edge_exclusion_mask",
    "apply_params_to_sim_config",
    "build_synthetic_dataset_entry",
    "compute_pre_radial_pct_profile",
    "default_tuning_parameters",
    "evaluate_radial_fit",
    "normalize_curve",
    "parse_experimental_curve_csv",
    "resolve_parameter_space",
    "run_calibration",
    "run_sensitivity_analysis",
    "should_use_log_scale",
]
