"""Non-blocking background calibration job manager for Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
from typing import Callable, Literal, Sequence

from eos_sim.calibration.engine import (
    default_tuning_parameters,
    run_calibration,
    run_sensitivity_analysis,
)
from eos_sim.calibration.models import (
    CalibrationDatasetEntry,
    CalibrationResult,
    CalibrationTarget,
    DEFAULT_NORMALIZATION_MODE,
    DEFAULT_SPATIAL_WEIGHTING_MODE,
    NormalizationMode,
    SensitivityReport,
    SpatialWeightingMode,
    TuningParameterSpec,
)
from eos_sim.core.config import SimConfig
from eos_sim.core.jobs import JobLauncher, ThreadJobRecord, ThreadJobStore
from eos_sim.core.models import EnvironmentProperties, MachineConfig
from eos_sim.physics.liquid_cache import LIQUID_CONFIG_FIELDS

CalibrationJobKind = Literal["calibration", "sensitivity"]


class CalibrationJobStatus(str, Enum):
    """Lifecycle states of a background AutoTuner v2 job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class CalibrationJobSnapshot:
    """Immutable status view safe to read across Streamlit reruns."""

    job_id: str
    job_kind: CalibrationJobKind
    status: CalibrationJobStatus
    completed_trials: int
    total_trials: int
    best_loss: float | None = None
    error: str | None = None
    submitted_at: float = 0.0
    finished_at: float | None = None


@dataclass
class _CalibrationJobMeta:
    job_kind: CalibrationJobKind
    total_trials: int
    completed_trials: int = 0
    best_loss: float | None = None


_CalibrationResultPayload = CalibrationResult | SensitivityReport


class CalibrationJobManager:
    """Thread-backed manager allowing run_calibration to spawn ProcessPoolExecutor cleanly."""

    def __init__(self, *, launcher: JobLauncher | None = None) -> None:
        self._store: ThreadJobStore[_CalibrationJobMeta, _CalibrationResultPayload] = (
            ThreadJobStore(launcher=launcher)
        )

    def submit_calibration(
        self,
        dataset: Sequence[CalibrationDatasetEntry],
        base_config: SimConfig,
        *,
        target: CalibrationTarget = "etching",
        parameters: Sequence[TuningParameterSpec] | None = None,
        normalization: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
        spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
        edge_exclusion_mm: float | None = None,
        default_machine: MachineConfig | None = None,
        default_environment: EnvironmentProperties | None = None,
        n_trials: int = 20,
        n_workers: int = 1,
        calibration_grid_resolution: int | None = None,
        dt_macro_s: float | None = None,
        initial_film_thickness_um: float = 0.0,
        seed: int = 42,
        pre_seed: int | None = None,
        hierarchical: bool = False,
        upstream_trials: int | None = None,
        verify_top_k: int = 3,
        drift_warning_threshold: float = 0.15,
        verify_local_refinement_trials: int = 0,
    ) -> str:
        """Start an asynchronous Optuna calibration job and return its job_id."""
        dataset_copy = list(dataset)
        params_copy = list(parameters) if parameters is not None else None
        effective_params = (
            params_copy
            if params_copy is not None
            else default_tuning_parameters(target, normalization=normalization)
        )
        has_stage1 = any(
            p.name in LIQUID_CONFIG_FIELDS or p.name == "grid_resolution"
            for p in effective_params
        )
        has_stage2 = any(
            p.name not in LIQUID_CONFIG_FIELDS and p.name != "grid_resolution"
            for p in effective_params
        )
        planned_total = (
            (int(upstream_trials) + int(n_trials))
            if (hierarchical and upstream_trials is not None and has_stage1 and has_stage2)
            else int(n_trials)
        )
        meta = _CalibrationJobMeta(job_kind="calibration", total_trials=planned_total)

        def _run(
            record: ThreadJobRecord[_CalibrationJobMeta, _CalibrationResultPayload],
            lock: threading.Lock,
        ) -> tuple[CalibrationResult, bool]:
            def _progress(done: int, total: int, best: float) -> None:
                with lock:
                    record.meta.completed_trials = done
                    record.meta.total_trials = total
                    record.meta.best_loss = best

            res = run_calibration(
                dataset_copy,
                base_config,
                target=target,
                parameters=params_copy,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                edge_exclusion_mm=edge_exclusion_mm,
                default_machine=default_machine,
                default_environment=default_environment,
                n_trials=n_trials,
                n_workers=n_workers,
                calibration_grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                seed=seed,
                pre_seed=pre_seed,
                hierarchical=hierarchical,
                upstream_trials=upstream_trials,
                verify_top_k=verify_top_k,
                drift_warning_threshold=drift_warning_threshold,
                verify_local_refinement_trials=verify_local_refinement_trials,
                progress_callback=_progress,
                cancel_event=record.cancel_event,
            )
            with lock:
                record.meta.completed_trials = res.n_trials_completed
                record.meta.best_loss = res.best_train_nrmse
            return res, record.cancel_event.is_set()

        return self._store.submit(meta, _run, name_prefix="calibration")

    def submit_sensitivity(
        self,
        dataset: Sequence[CalibrationDatasetEntry],
        base_config: SimConfig,
        *,
        target: CalibrationTarget = "etching",
        parameters: Sequence[TuningParameterSpec] | None = None,
        normalization: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
        spatial_weighting: SpatialWeightingMode = DEFAULT_SPATIAL_WEIGHTING_MODE,
        edge_exclusion_mm: float | None = None,
        default_machine: MachineConfig | None = None,
        default_environment: EnvironmentProperties | None = None,
        n_workers: int = 1,
        calibration_grid_resolution: int | None = None,
        dt_macro_s: float | None = None,
        initial_film_thickness_um: float = 0.0,
        pre_seed: int | None = None,
    ) -> str:
        """Start an asynchronous OAT sensitivity screening job."""
        dataset_copy = list(dataset)
        params_copy = list(parameters) if parameters is not None else None
        meta = _CalibrationJobMeta(job_kind="sensitivity", total_trials=1)

        def _run(
            record: ThreadJobRecord[_CalibrationJobMeta, _CalibrationResultPayload],
            lock: threading.Lock,
        ) -> tuple[SensitivityReport, bool]:
            report = run_sensitivity_analysis(
                dataset_copy,
                base_config,
                target=target,
                parameters=params_copy,
                normalization=normalization,
                spatial_weighting=spatial_weighting,
                edge_exclusion_mm=edge_exclusion_mm,
                default_machine=default_machine,
                default_environment=default_environment,
                n_workers=n_workers,
                calibration_grid_resolution=calibration_grid_resolution,
                dt_macro_s=dt_macro_s,
                initial_film_thickness_um=initial_film_thickness_um,
                pre_seed=pre_seed,
                cancel_event=record.cancel_event,
            )
            with lock:
                record.meta.completed_trials = 1
                record.meta.best_loss = report.baseline_loss
            return report, record.cancel_event.is_set()

        return self._store.submit(meta, _run, name_prefix="sensitivity")

    def cancel(self, job_id: str) -> bool:
        """Signal cancellation for an active calibration or sensitivity job."""
        return self._store.cancel(job_id)

    def get_snapshot(self, job_id: str) -> CalibrationJobSnapshot:
        """Return an immutable snapshot for a submitted calibration or sensitivity job."""
        return self._store.read_record(
            job_id,
            "calibration",
            lambda rec: CalibrationJobSnapshot(
                job_id=rec.job_id,
                job_kind=rec.meta.job_kind,
                status=CalibrationJobStatus(rec.status.value),
                completed_trials=rec.meta.completed_trials,
                total_trials=rec.meta.total_trials,
                best_loss=rec.meta.best_loss,
                error=rec.error,
                submitted_at=rec.submitted_at,
                finished_at=rec.finished_at,
            ),
        )

    def get_calibration_result(self, job_id: str) -> CalibrationResult:
        """Return the CalibrationResult of a completed calibration job."""

        def _read(
            rec: ThreadJobRecord[_CalibrationJobMeta, _CalibrationResultPayload],
        ) -> CalibrationResult:
            if not isinstance(rec.result, CalibrationResult):
                raise RuntimeError(
                    f"Job {job_id!r} has no calibration result (status={CalibrationJobStatus(rec.status.value)})"
                )
            return rec.result

        return self._store.read_record(job_id, "calibration", _read)

    def get_sensitivity_report(self, job_id: str) -> SensitivityReport:
        """Return the SensitivityReport of a completed sensitivity job."""

        def _read(
            rec: ThreadJobRecord[_CalibrationJobMeta, _CalibrationResultPayload],
        ) -> SensitivityReport:
            if not isinstance(rec.result, SensitivityReport):
                raise RuntimeError(
                    f"Job {job_id!r} has no sensitivity report (status={CalibrationJobStatus(rec.status.value)})"
                )
            return rec.result

        return self._store.read_record(job_id, "calibration", _read)
