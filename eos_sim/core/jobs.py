"""Shared thread-backed background job lifecycle store with monotonic timing and cancellation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import threading
import time
from typing import Callable, Generic, TypeVar
import uuid

TMeta = TypeVar("TMeta")
TResult = TypeVar("TResult")
TOut = TypeVar("TOut")

JobLauncher = Callable[[Callable[[], None], str], None]


class AsyncJobStatus(str, Enum):
    """Canonical lifecycle states for background jobs."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


def _spawn_daemon_thread(target: Callable[[], None], name: str) -> None:
    threading.Thread(target=target, daemon=True, name=name).start()


@dataclass
class ThreadJobRecord(Generic[TMeta, TResult]):
    """Mutable lock-guarded state record for one asynchronous background job."""

    job_id: str
    submitted_at: float
    cancel_event: threading.Event
    meta: TMeta
    status: AsyncJobStatus = AsyncJobStatus.PENDING
    finished_at: float | None = None
    error: str | None = None
    result: TResult | None = None


class ThreadJobStore(Generic[TMeta, TResult]):
    """Thread-safe job store owning IDs, monotonic timestamps, cancellation, and error isolation."""

    def __init__(self, *, launcher: JobLauncher | None = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ThreadJobRecord[TMeta, TResult]] = {}
        self._launcher = launcher if launcher is not None else _spawn_daemon_thread

    def submit(
        self,
        meta: TMeta,
        run_fn: Callable[[ThreadJobRecord[TMeta, TResult], threading.Lock], tuple[TResult, bool]],
        *,
        name_prefix: str = "job",
    ) -> str:
        """Create a job record, launch run_fn asynchronously, and return job_id."""
        job_id = uuid.uuid4().hex[:12]
        record: ThreadJobRecord[TMeta, TResult] = ThreadJobRecord(
            job_id=job_id,
            submitted_at=time.monotonic(),
            cancel_event=threading.Event(),
            meta=meta,
            status=AsyncJobStatus.RUNNING,
        )
        with self._lock:
            self._jobs[job_id] = record

        def _worker() -> None:
            try:
                if record.cancel_event.is_set():
                    with self._lock:
                        record.status = AsyncJobStatus.CANCELLED
                        record.finished_at = time.monotonic()
                    return
                res, was_cancelled = run_fn(record, self._lock)
                with self._lock:
                    record.result = res
                    record.status = (
                        AsyncJobStatus.CANCELLED
                        if (was_cancelled or record.cancel_event.is_set())
                        else AsyncJobStatus.COMPLETED
                    )
                    record.finished_at = time.monotonic()
            except Exception as exc:
                with self._lock:
                    record.error = f"{type(exc).__name__}: {exc}"
                    record.status = AsyncJobStatus.FAILED
                    record.finished_at = time.monotonic()

        self._launcher(_worker, f"{name_prefix}-{job_id}")
        return job_id

    def cancel(self, job_id: str) -> bool:
        """Signal cancellation for an active job; returns False if job_id is unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return False
            record.cancel_event.set()
            return True

    def read_record(
        self,
        job_id: str,
        unknown_label: str,
        reader: Callable[[ThreadJobRecord[TMeta, TResult]], TOut],
    ) -> TOut:
        """Execute reader under lock for job_id, raising KeyError if missing."""
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(f"Unknown {unknown_label} job_id: {job_id!r}")
            return reader(record)
