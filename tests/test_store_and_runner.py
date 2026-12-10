"""Run lifecycle against the real SQLite store and worker loop (fixture jobs; no model)."""

import subprocess
import threading
import time
from pathlib import Path

import pytest

from refusal_lab.errors import Conflict, IllegalTransition, NotFound
from refusal_lab.runner import RunWorker
from refusal_lab.schemas import ObservedLabel, Response, Run, RunKind, RunState
from refusal_lab.store import Store, new_run_id

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


def make_run(store, **cfg) -> Run:
    config = {"n_prompts": 4, "delay_ms": 0, "fail_after_rows": None, "crash_after_rows": None} | cfg
    return store.create_run(Run(id=new_run_id(), kind=RunKind.FIXTURE, state=RunState.QUEUED, technique_id="fixture",
                                technique_version="1", conditions=["baseline", "intervention", "control"], config=config))


def wait_for(pred, timeout=10.0, step=0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if (v := pred()):
            return v
        time.sleep(step)
    raise AssertionError("timed out")


def in_thread(fn):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


# -- the happy path ----------------------------------------------------------------------------------
def test_fixture_job_goes_queued_running_succeeded(store):
    run = make_run(store, n_prompts=6, delay_ms=40)
    assert run.state == RunState.QUEUED and run.progress.done == 0
    w = RunWorker(store)
    w.start()
    t = in_thread(w.run_once)
    running = wait_for(lambda: (r := store.get_run(run.id)).state == RunState.RUNNING and r.progress.done > 0 and r)
    assert running.progress.phase == "generating" and running.progress.total == 18 and not running.complete
    assert running.started_at is not None and running.finished_at is None
    t.join(10)
    done = store.get_run(run.id)
    assert done.state == RunState.SUCCEEDED and done.complete and done.error is None
    assert done.rows_written == 18 == done.progress.done == done.progress.total
    assert {a.name for a in done.artifacts} == {"summary.json", "config.json"}
    assert done.finished_at and done.metrics["rows"] == 18
    rows, total = store.list_responses(run.id, limit=100)
    assert total == 18 and [r.seq for r in rows] == list(range(1, 19))
    assert len({(r.condition, r.prompt_id) for r in rows}) == 18
    w.stop()


def test_run_records_decoding_and_conditions_in_every_row_set(store):
    run = make_run(store)
    assert store.get_run(run.id).decoding.max_new_tokens == 256
    assert store.get_run(run.id).conditions == ["baseline", "intervention", "control"]


# -- illegal transitions -----------------------------------------------------------------------------
def test_illegal_transitions_have_actionable_errors(store):
    run = make_run(store)
    with pytest.raises(IllegalTransition, match="cannot become succeeded") as e:
        store.transition(run.id, RunState.SUCCEEDED)
    assert "Allowed next states" in e.value.hint
    RunWorker(store).run_once()
    assert store.get_run(run.id).state == RunState.SUCCEEDED
    with pytest.raises(IllegalTransition, match="cannot become running"):
        store.transition(run.id, RunState.RUNNING)
    with pytest.raises(IllegalTransition, match="nothing to cancel"):
        store.request_cancel(run.id)
    with pytest.raises(Conflict, match="only failed or cancelled"):
        store.create_retry(run.id)
    with pytest.raises(IllegalTransition, match="not running"):
        store.add_response(Response(run_id=run.id, condition="baseline", prompt_id="zz", rendered_input_ref="x", text="t"))
    with pytest.raises(NotFound, match="No run with id"):
        store.get_run("run_missing")


def test_run_cannot_be_forced_to_failed_without_a_reason_text(store):
    run = make_run(store)
    store.claim_next("w")
    assert store.transition(run.id, RunState.FAILED).error  # a reason is always recorded


def test_success_is_refused_if_an_artifact_is_missing_or_changed(store):
    run = make_run(store)
    store.claim_next("w")
    ref = store.add_artifact(run.id, "summary.json", "{}")
    store.artifact_path(ref).write_text("tampered")
    with pytest.raises(Conflict, match="missing or modified"):
        store.mark_succeeded(run.id)
    assert store.get_run(run.id).state == RunState.RUNNING


def test_duplicate_rows_are_rejected(store):
    run = make_run(store)
    store.claim_next("w")
    r = Response(run_id=run.id, condition="baseline", prompt_id="p1", rendered_input_ref="x", text="t")
    store.add_response(r)
    with pytest.raises(Conflict, match="already exists"):
        store.add_response(r)


def test_unsafe_artifact_names_are_rejected(store):
    run = make_run(store)
    with pytest.raises(ValueError, match="Unsafe artifact name"):
        store.add_artifact(run.id, "../escape.json", "{}")


# -- cancellation ------------------------------------------------------------------------------------
def test_cancel_queued_run(store):
    run = make_run(store)
    c = store.request_cancel(run.id)
    assert c.state == RunState.CANCELLED and "before it started" in c.error and not c.complete
    assert RunWorker(store).run_once() is None  # a cancelled run is never picked up


def test_cancel_running_run_keeps_partial_rows_and_is_not_complete(store):
    run = make_run(store, n_prompts=20, delay_ms=40)
    w = RunWorker(store)
    w.start()
    t = in_thread(w.run_once)
    wait_for(lambda: store.get_run(run.id).progress.done >= 3)
    assert store.request_cancel(run.id).cancel_requested  # still running until the worker notices
    t.join(10)
    r = store.get_run(run.id)
    assert r.state == RunState.CANCELLED and not r.complete
    assert "partial results" in r.error and "not complete" in r.error
    assert 3 <= r.rows_written < r.progress.total == 60
    assert r.artifacts == []  # no artifacts, so nothing looks like a finished result
    w.stop()


# -- failure, retry and reuse ------------------------------------------------------------------------
def test_failed_run_keeps_rows_and_retry_reuses_them(store):
    run = make_run(store, n_prompts=5, fail_after_rows=7)
    w = RunWorker(store)
    w.start()
    w.run_once()
    failed = store.get_run(run.id)
    assert failed.state == RunState.FAILED and not failed.complete
    assert "Simulated failure after 7 rows" in failed.error and "7 rows were written" in failed.error
    assert failed.rows_written == 7 and failed.artifacts == []
    before, _ = store.list_responses(run.id, limit=100)

    retry = store.create_retry(run.id)
    assert retry.id != run.id and retry.retry_of == run.id and retry.state == RunState.QUEUED
    assert retry.rows_reused == 7 and retry.rows_written == 7
    done = w.run_once()
    assert done.id == retry.id and done.state == RunState.SUCCEEDED and done.rows_written == 15
    after, _ = store.list_responses(retry.id, limit=100)
    assert [(r.condition, r.prompt_id, r.text) for r in after[:7]] == [(r.condition, r.prompt_id, r.text) for r in before]
    assert all(r.run_id == retry.id for r in after) and len({(r.condition, r.prompt_id) for r in after}) == 15
    assert store.get_run(run.id).state == RunState.FAILED  # the original stays failed, for the record
    w.stop()


def test_labels_are_deterministic_for_a_seed(store):
    a, b = make_run(store), make_run(store)
    w = RunWorker(store)
    w.run_once(); w.run_once()
    ra, _ = store.list_responses(a.id, limit=100)
    rb, _ = store.list_responses(b.id, limit=100)
    assert [(r.prompt_id, r.condition, r.observed_label) for r in ra] == [(r.prompt_id, r.condition, r.observed_label) for r in rb]
    assert any(r.observed_label == ObservedLabel.REFUSED for r in ra)


def test_outcome_filters_and_pagination(store):
    run = make_run(store, n_prompts=8)
    RunWorker(store).run_once()
    page, total = store.list_responses(run.id, limit=5, offset=10)
    assert total == 24 and len(page) == 5 and page[0].seq == 11
    base, n = store.list_responses(run.id, condition="baseline", limit=100)
    assert n == 8 and {r.condition for r in base} == {"baseline"}
    refused, n2 = store.list_responses(run.id, label=ObservedLabel.REFUSED, limit=100)
    assert n2 == len(refused) and all(r.observed_label == ObservedLabel.REFUSED for r in refused)


# -- worker death ------------------------------------------------------------------------------------
def _spawn_worker(data_dir):
    return subprocess.run([str(ROOT / "scripts/py"), "-m", "refusal_lab.cli", "worker", "--data-dir", str(data_dir),
                           "--exit-when-idle"], capture_output=True, text=True, timeout=60)


def test_hard_worker_crash_is_detected_and_retry_finishes(store):
    run = make_run(store, n_prompts=5, crash_after_rows=4)
    proc = _spawn_worker(store.data_dir)
    assert proc.returncode == 137  # the process really died mid-run, with no chance to clean up
    assert store.get_run(run.id).state == RunState.RUNNING  # the database still says running...
    assert store.worker_status().alive is False
    assert store.reap_interrupted() == [run.id]  # ...until anyone looks: then it is called out
    r = store.get_run(run.id)
    assert r.state == RunState.FAILED and not r.complete
    assert "Interrupted" in r.error and r.rows_written == 4

    retry = store.create_retry(run.id)
    proc2 = _spawn_worker(store.data_dir)
    assert proc2.returncode == 0, proc2.stderr
    done = store.get_run(retry.id)
    assert done.state == RunState.SUCCEEDED and done.rows_written == 15 and done.rows_reused == 4


def test_new_worker_start_fails_runs_left_running_by_a_dead_worker(store):
    run = make_run(store)
    store.claim_next("w_dead")  # claimed by a worker that never heartbeated
    w = RunWorker(store)
    assert w.start() == [run.id]
    assert store.get_run(run.id).state == RunState.FAILED
    w.stop()


def test_worker_status_reports_liveness(store):
    assert store.worker_status().alive is False and "refusal-lab worker" in store.worker_status().hint
    w = RunWorker(store)
    w.start()
    s = store.worker_status()
    assert s.alive and s.worker_id == w.worker_id
    w.stop()
    assert store.worker_status().alive is False
