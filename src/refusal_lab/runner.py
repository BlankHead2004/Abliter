"""The worker process: claims queued runs from the store and executes them one at a time.

``RunWorker`` owns the loaded model (through :class:`~refusal_lab.worker.Worker`, which provides the
failure containment and hook cleanup from Stage 1) and bridges it to persistence: progress and
cancellation go through the store, and the final state is written only after artifacts are verified.
"""

from __future__ import annotations

import os
import threading
import uuid

from . import evaluation, provenance
from .handlers import HANDLERS, RunContext, import_percent
from .runtime import gpu_memory
from .schemas import Run, RunKind, RunState
from .store import Store
from .worker import Job, JobContext, JobState, Worker


class RunWorker:
    def __init__(self, store: Store, *, poll_s: float = 0.3, heartbeat_s: float = 3.0):
        self.store = store
        self.worker = Worker()
        self.poll_s = poll_s
        self.heartbeat_s = heartbeat_s
        self.worker_id = f"w_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        self.current_run_id: str | None = None
        self._loaded: tuple[str | None, str | None] = (None, None)
        self._stop = threading.Event()
        self._hb_thread: threading.Thread | None = None

    # -- liveness -----------------------------------------------------------------------------------
    def _beat(self) -> None:
        self.store.worker_heartbeat(
            self.worker_id, os.getpid(), loaded_fingerprint=self._loaded[0], loaded_model_id=self._loaded[1],
            current_run_id=self.current_run_id, gpu=gpu_memory(),
        )

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                self._beat()
            except Exception:  # a locked DB must not kill the worker
                pass

    def start(self) -> list[str]:
        """Announce ourselves, then fail runs a previous worker left in ``running``."""
        self._beat()
        interrupted = self.store.reap_interrupted()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="heartbeat", daemon=True)
        self._hb_thread.start()
        return interrupted

    def stop(self) -> None:
        self._stop.set()
        self.worker.unload()
        self.store.worker_stopped(self.worker_id)

    # -- execution ----------------------------------------------------------------------------------
    @staticmethod
    def _record(run_id: str, what: str, fn):
        """Write a side record of a run. A failure here is logged and never fails or delays the experiment itself."""
        try:
            return fn()
        except Exception as exc:
            print(f"[worker] {what} of {run_id} could not be recorded: {exc!r}", flush=True)
            return None

    def run_once(self) -> Run | None:
        """Claim and execute one run. Returns the finished run, or ``None`` if nothing was queued."""
        run = self.store.claim_next(self.worker_id)
        if run is None:
            return None
        self.current_run_id = run.id
        self._beat()
        try:
            self._execute(run)
        finally:
            self.current_run_id = None
            self._beat()
        return self.store.get_run(run.id)

    def _execute(self, run: Run) -> None:
        store = self.store
        handler = HANDLERS.get(run.kind)

        def fn(ctx: JobContext):
            if handler is None:
                raise RuntimeError(f"This worker has no handler for run kind {run.kind.value!r}.")

            def progress(phase: str, frac: float | None, msg: str) -> None:
                ctx.progress(phase, frac, msg)

            rc = RunContext(run=run, store=store, worker=self.worker, progress=progress,
                            check_cancel=ctx.check_cancel, set_loaded_model=self._set_loaded)
            self._record(run.id, "provenance", lambda: provenance.begin(store, run, self.worker))
            result = handler(rc)
            # Records kept beside the run (Stage B phase 2). They add rows to their own tables and touch nothing the
            # handler wrote; the run is still marked succeeded only by ``mark_succeeded`` below.
            scores = self._record(run.id, "scores", lambda: evaluation.record_scores(store, store.get_run(run.id)))
            self._record(run.id, "provenance", lambda: provenance.complete(store, run.id, self.worker, scores, result))
            return result

        high = {"pct": 0, "loaded": False}

        def on_progress(ev) -> None:
            kw = {"phase": ev.phase, "message": ev.message}
            if ev.fraction is not None and run.kind == RunKind.IMPORT_MODEL:
                if ev.phase == "load" and ev.fraction >= 1.0:
                    high["loaded"] = True
                pct = import_percent(ev.phase, ev.fraction, high["loaded"])
                if pct is not None:
                    high["pct"] = max(high["pct"], pct)  # never move backwards
                kw["done"] = high["pct"]
            store.update_progress(run.id, **kw)

        job = Job(id=run.id, kind=run.kind.value, fn=fn, on_progress=on_progress,
                  cancel_probe=lambda: store.cancel_requested(run.id))
        # The in-memory worker contributes: one-job-at-a-time, OOM containment, hook cleanup.
        self.worker.jobs[job.id] = job
        with self.worker._lock:
            self.worker._execute(job)

        if job.state == JobState.SUCCEEDED:
            try:
                store.mark_succeeded(run.id, metrics=job.result if isinstance(job.result, dict) else None)
            except Exception as exc:  # artifact verification failed: never report success
                store.transition(run.id, RunState.FAILED, error=f"Could not finalize: {exc}")
        elif job.state == JobState.CANCELLED:
            n = store.get_run(run.id).rows_written
            store.transition(run.id, RunState.CANCELLED, error=(
                "Stopped by you before the model finished loading. Nothing is loaded; a partial download is kept and the next import resumes it."
                if run.kind == RunKind.IMPORT_MODEL else
                f"Stopped by you after {n} rows. Those rows are partial results; this run is not complete."))
        else:
            n = store.get_run(run.id).rows_written
            err = job.error or "unknown error"
            store.transition(run.id, RunState.FAILED, error=f"{err} ({n} rows were written before the failure and are kept as partial results.)")
        self.worker.jobs.pop(job.id, None)
        self._loaded = (self.worker.adapter.fingerprint, self.worker.adapter.resolved.model_id) if self.worker.adapter else (None, None)

    def _set_loaded(self, fingerprint: str | None, model_id: str | None) -> None:
        self._loaded = (fingerprint, model_id)
        self._beat()

    # -- main loop ----------------------------------------------------------------------------------
    def run_forever(self, *, exit_when_idle: bool = False) -> None:
        interrupted = self.start()
        if interrupted:
            print(f"[worker] marked interrupted runs as failed: {', '.join(interrupted)}", flush=True)
        print(f"[worker] {self.worker_id} ready (data: {self.store.data_dir})", flush=True)
        try:
            while not self._stop.is_set():
                ran = self.run_once()
                if ran is None:
                    if exit_when_idle:
                        break
                    self._stop.wait(self.poll_s)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
