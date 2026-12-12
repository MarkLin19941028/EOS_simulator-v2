"""ProcessPool-backed background simulation job manager for non-blocking UIs."""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
import tempfile
import threading
import time
import uuid

from eos_sim.core.config import SimConfig
from eos_sim.core.models import EnvironmentProperties, MachineConfig, Recipe
from eos_sim.physics.runner import SimulationResult
from eos_sim.reporting.execution import SimulationRunSpec, VideoOutputSpec, execute_simulation


class JobStatus(str, Enum):
    """Lifecycle states of a background simulation job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable status view safe to read across Streamlit reruns."""

    job_id: str
    recipe_name: str
    status: JobStatus
    submitted_at: float
    finished_at: float | None = None
    error: str | None = None
    video_path: Path | None = None
    etching_video_path: Path | None = None
    pre_video_path: Path | None = None
    charging_video_path: Path | None = None
    progress: float = 0.0


@dataclass
class _JobEntry:
    job_id: str
    recipe_name: str
    submitted_at: float
    future: Future[SimulationResult]
    video_path: Path | None
    etching_video_path: Path | None
    pre_video_path: Path | None
    charging_video_path: Path | None
    progress_path: Path | None
    status: JobStatus = JobStatus.PENDING
    finished_at: float | None = None
    error: str | None = None
    result: SimulationResult | None = None
    progress: float = 0.0


class BackgroundJobManager:
    """Manages non-blocking simulation jobs in a separate process pool."""

    def __init__(self, max_workers: int = 2) -> None:
        if max_workers <= 0:
            raise ValueError(f"max_workers must be > 0, got {max_workers}")
        self._executor = ProcessPoolExecutor(max_workers=max_workers)
        self._lock = threading.Lock()
        self._jobs: dict[str, _JobEntry] = {}
        self._progress_dir = Path(tempfile.mkdtemp(prefix="eos_sim_jobs_"))

    def __enter__(self) -> BackgroundJobManager:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.shutdown(wait=True)

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the underlying worker process pool."""
        self._executor.shutdown(wait=wait)

    def submit_simulation(
        self,
        recipe: Recipe,
        machine_config: MachineConfig | None = None,
        sim_config: SimConfig | None = None,
        *,
        dt_macro_s: float | None = None,
        initial_film_thickness_um: float = 0.0,
        initial_freshness: float = 0.0,
        output_video_path: str | Path | None = None,
        video_frame_size: tuple[int, int] = (720, 720),
        video_vmax_um: float = 100.0,
        record_keyframes: bool = True,
        track_chemistry: bool = True,
        enable_etching: bool = False,
        output_etching_video_path: str | Path | None = None,
        etching_video_vmax: float | None = None,
        enable_pre: bool = False,
        output_pre_video_path: str | Path | None = None,
        pre_video_vmax: float | None = None,
        enable_charging: bool = False,
        output_charging_video_path: str | Path | None = None,
        charging_video_vmax_v: float | None = None,
        environment: EnvironmentProperties | None = None,
    ) -> str:
        """Submit a simulation job to run asynchronously and return its job_id."""
        machine = machine_config if machine_config is not None else MachineConfig.eos()
        cfg = sim_config if sim_config is not None else SimConfig()
        vid_path = Path(output_video_path) if output_video_path is not None else None
        etch_vid_path = (
            Path(output_etching_video_path) if output_etching_video_path is not None else None
        )
        pre_vid_path = (
            Path(output_pre_video_path) if output_pre_video_path is not None else None
        )
        chg_vid_path = (
            Path(output_charging_video_path) if output_charging_video_path is not None else None
        )
        job_id = uuid.uuid4().hex[:12]
        progress_path = self._progress_dir / f"{job_id}.json"

        enabled_modules = tuple(
            name
            for name, flag in (
                ("etching", enable_etching),
                ("pre", enable_pre),
                ("charging", enable_charging),
            )
            if flag
        )
        run_spec = SimulationRunSpec(
            recipe=recipe,
            machine_config=machine,
            sim_config=cfg,
            enabled_modules=enabled_modules,
            video=VideoOutputSpec(
                film_path=str(vid_path) if vid_path is not None else None,
                film_vmax_um=video_vmax_um,
                etching_path=str(etch_vid_path) if etch_vid_path is not None else None,
                etching_vmax=etching_video_vmax,
                pre_path=str(pre_vid_path) if pre_vid_path is not None else None,
                pre_vmax=pre_video_vmax,
                charging_path=str(chg_vid_path) if chg_vid_path is not None else None,
                charging_vmax_v=charging_video_vmax_v,
                frame_size=video_frame_size,
            ),
            dt_macro_s=dt_macro_s,
            initial_film_thickness_um=initial_film_thickness_um,
            initial_freshness=initial_freshness,
            record_keyframes=record_keyframes,
            track_chemistry=track_chemistry,
            progress_file_path=str(progress_path),
            environment=environment,
        )
        future = self._executor.submit(execute_simulation, run_spec)

        entry = _JobEntry(
            job_id=job_id,
            recipe_name=recipe.name,
            submitted_at=time.monotonic(),
            future=future,
            video_path=vid_path,
            etching_video_path=etch_vid_path,
            pre_video_path=pre_vid_path,
            charging_video_path=chg_vid_path,
            progress_path=progress_path,
        )
        with self._lock:
            self._jobs[job_id] = entry
        return job_id

    def _read_progress(self, entry: _JobEntry) -> float:
        if entry.status == JobStatus.COMPLETED:
            return 1.0
        if entry.progress_path is not None and entry.progress_path.exists():
            try:
                data = json.loads(entry.progress_path.read_text(encoding="utf-8"))
                return float(data.get("progress", entry.progress))
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        return entry.progress

    def _sync_entry(self, entry: _JobEntry) -> None:
        if entry.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            return
        if entry.future.cancelled():
            entry.status = JobStatus.CANCELLED
            entry.finished_at = time.monotonic()
            return
        if entry.future.done():
            exc = entry.future.exception()
            if exc is not None:
                entry.status = JobStatus.FAILED
                entry.error = f"{type(exc).__name__}: {exc}"
            else:
                entry.result = entry.future.result()
                entry.status = JobStatus.COMPLETED
                entry.progress = 1.0
            entry.finished_at = time.monotonic()
            return
        if entry.future.running():
            entry.status = JobStatus.RUNNING
        entry.progress = self._read_progress(entry)

    @staticmethod
    def _to_snapshot(entry: _JobEntry) -> JobSnapshot:
        return JobSnapshot(
            job_id=entry.job_id,
            recipe_name=entry.recipe_name,
            status=entry.status,
            submitted_at=entry.submitted_at,
            finished_at=entry.finished_at,
            error=entry.error,
            video_path=entry.video_path,
            etching_video_path=entry.etching_video_path,
            pre_video_path=entry.pre_video_path,
            charging_video_path=entry.charging_video_path,
            progress=entry.progress,
        )

    def get_status(self, job_id: str) -> JobSnapshot:
        """Return an immutable snapshot of the job's current status."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown job_id {job_id!r}")
            self._sync_entry(entry)
            return self._to_snapshot(entry)

    def get_result(self, job_id: str) -> SimulationResult | None:
        """Return the SimulationResult if completed, or None while still running/failed."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown job_id {job_id!r}")
            self._sync_entry(entry)
            return entry.result

    def cancel(self, job_id: str) -> bool:
        """Attempt to cancel a queued job before execution starts."""
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                raise KeyError(f"Unknown job_id {job_id!r}")
            cancelled = entry.future.cancel()
            self._sync_entry(entry)
            return cancelled

    def list_jobs(self) -> list[JobSnapshot]:
        """Return snapshots of all submitted jobs ordered by submission time."""
        with self._lock:
            snaps: list[JobSnapshot] = []
            for entry in self._jobs.values():
                self._sync_entry(entry)
                snaps.append(self._to_snapshot(entry))
            return sorted(snaps, key=lambda s: s.submitted_at)
