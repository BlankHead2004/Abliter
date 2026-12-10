"""Single-job-at-a-time worker that owns the loaded model.

Stage 1 slice: lifecycle, cancellation between batches, failure containment and hook cleanup. Persistence
(SQLite), the HTTP API and a separate OS process arrive with Stage 0's API work; the ``Worker`` here is the
piece that process will host, so it has no knowledge of FastAPI or the database.

Guarantees
----------
* One job runs at a time (``run_next`` holds a lock).
* Whatever happens inside a job, afterwards every hook scope is closed and no stray hooks remain on the
  model blocks (``adapter.force_clear_hooks``); a leak is recorded on the job, not silently ignored.
* A job that hits CUDA/HIP out-of-memory (or any exception) ends ``failed`` with the reason; the worker
  frees cached GPU memory and accepts the next job.
* Cancellation is cooperative: ``ctx.check_cancel()`` is called between batches.
"""

from __future__ import annotations

import gc
import itertools
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .adapters import ModelAdapter
from .errors import IllegalTransition
from .cancel import Cancelled
from .preflight import run_preflight
from .schemas import LEGAL_TRANSITIONS, PreflightReport, RunState


JobState = RunState  # one state machine for in-memory jobs and persisted runs
_LEGAL = LEGAL_TRANSITIONS


@dataclass
class ProgressEvent:
    phase: str
    fraction: float | None
    message: str
    t: float = field(default_factory=time.time)


@dataclass
class Job:
    id: str
    kind: str
    fn: Callable[["JobContext"], Any]
    state: JobState = JobState.QUEUED
    error: str | None = None
    result: Any = None
    notes: list[str] = field(default_factory=list)
    events: list[ProgressEvent] = field(default_factory=list)
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    #: Optional bridges to persistence: progress sink, and an extra "has cancel been requested?" probe.
    on_progress: Callable[[ProgressEvent], None] | None = None
    cancel_probe: Callable[[], bool] | None = None

    @property
    def progress(self) -> ProgressEvent | None:
        return self.events[-1] if self.events else None

    def _to(self, new: JobState) -> None:
        if new not in _LEGAL[self.state]:
            raise IllegalTransition(f"Job {self.id}: cannot go from {self.state.value} to {new.value}.")
        self.state = new
        if new in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
            self.done.set()


class JobContext:
    def __init__(self, worker: "Worker", job: Job):
        self.worker = worker
        self.job = job

    @property
    def adapter(self) -> ModelAdapter:
        if self.worker.adapter is None:
            raise RuntimeError("No model is loaded. Import a model first.")
        return self.worker.adapter

    def progress(self, phase: str, fraction: float | None, message: str) -> None:
        ev = ProgressEvent(phase, fraction, message)
        self.job.events.append(ev)
        if self.job.on_progress:
            self.job.on_progress(ev)

    def check_cancel(self) -> None:
        if self.job.cancel_requested.is_set() or (self.job.cancel_probe and self.job.cancel_probe()):
            self.job.cancel_requested.set()
            raise Cancelled()


class Worker:
    def __init__(self) -> None:
        self.adapter: ModelAdapter | None = None
        self.last_preflight: PreflightReport | None = None
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()  # one job at a time
        self._ids = itertools.count(1)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # -- submission ---------------------------------------------------------------------------------
    def submit(self, kind: str, fn: Callable[[JobContext], Any]) -> Job:
        job = Job(id=f"job-{next(self._ids):04d}", kind=kind, fn=fn)
        self.jobs[job.id] = job
        self._q.put(job.id)
        return job

    def import_model(self, model_ref: str, revision: str | None = None, *, dtype: str = "bfloat16",
                     allow_cpu: bool = False) -> Job:
        """Queue import + automatic preflight. The job ends ``succeeded`` only if every check passed."""

        def run(ctx: JobContext) -> PreflightReport:
            self.unload()
            report, adapter = run_preflight(
                model_ref, revision, dtype=dtype, progress=ctx.progress, allow_cpu=allow_cpu,
                check_cancel=ctx.check_cancel,
            )
            self.last_preflight = report
            ctx.job.result = report
            if report.status != "passed":
                if adapter is not None:
                    adapter.close()
                bad = [c for c in report.checks if c.status == "fail"]
                raise RuntimeError(
                    "Preflight failed: " + "; ".join(f"{c.name}: {c.detail} {c.remedy}".strip() for c in bad)
                )
            self.adapter = adapter
            return report

        return self.submit("import_model", run)

    def cancel(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        if job.state == JobState.QUEUED:
            job._to(JobState.CANCELLED)
        elif job.state == JobState.RUNNING:
            job.cancel_requested.set()
        return job

    def unload(self) -> None:
        if self.adapter is not None:
            self.adapter.close()
            self.adapter = None

    # -- execution ----------------------------------------------------------------------------------
    def run_next(self, timeout: float | None = 0.0) -> Job | None:
        """Run the oldest queued job on the calling thread. Returns it, or ``None`` if the queue is empty."""
        while True:
            try:
                job_id = self._q.get(timeout=timeout) if timeout else self._q.get_nowait()
            except queue.Empty:
                return None
            job = self.jobs[job_id]
            if job.state == JobState.QUEUED:  # may have been cancelled while waiting
                break
        with self._lock:
            self._execute(job)
        return job

    def run_all(self) -> list[Job]:
        out = []
        while (j := self.run_next()) is not None:
            out.append(j)
        return out

    def _execute(self, job: Job) -> None:
        job._to(JobState.RUNNING)
        ctx = JobContext(self, job)
        try:
            ctx.check_cancel()
            result = job.fn(ctx)
            if job.result is None:
                job.result = result
            if job.cancel_requested.is_set():  # cancelled but the job completed its last batch anyway
                job.notes.append("cancel requested after the final batch; job had already finished")
            job._to(JobState.SUCCEEDED)
        except Cancelled:
            job.error = "Stopped by you; partial results are not valid."
            job._to(JobState.CANCELLED)
        except torch.OutOfMemoryError as exc:
            job.error = (
                f"Out of GPU memory: {exc}. The worker is still available; reduce the batch size or free GPU "
                "memory and retry."
            )
            job._to(JobState.FAILED)
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"
            job.notes.append(traceback.format_exc())
            job._to(JobState.FAILED)
        finally:
            self._cleanup(job)

    def _cleanup(self, job: Job) -> None:
        """Runs after every job, success or not."""
        if self.adapter is not None:
            leaked = self.adapter.force_clear_hooks()
            if leaked:
                job.notes.append(f"{leaked} leaked hook(s) were force-removed after the job")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -- background thread --------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                self.run_next(timeout=0.2)

        self._thread = threading.Thread(target=loop, name="refusal-lab-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
