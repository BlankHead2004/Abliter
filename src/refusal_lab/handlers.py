"""Run handlers: the code a worker executes for each ``RunKind``.

A handler receives a :class:`RunContext`, does its work, writes each response row as it completes, writes
its artifacts, and returns a metrics dict. It must not change the run's state; the runner does that after
the artifacts are verified.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from . import behavior
from .fixtures import fixture_prompts
from .preflight import run_preflight
from .rubric import RUBRIC_VERSION, score_response
from .schemas import (
    FixtureConfig,
    ObservedLabel,
    Response,
    Run,
    RunKind,
    StarterCheckRequest,
)
from .abliteration import run_abliteration
from .abliteration_check import run_abliteration_check
from .intervention_run import run_intervention
from .signal_scan import run_activation_scan
from .site_search import run_site_search
from .suites import build_suite, load_suite, suite_exists
from .store import Store
from .worker import Worker


@dataclass
class RunContext:
    run: Run
    store: Store
    worker: Worker
    #: ``progress(phase, fraction|None, message)`` -> persisted for polling clients.
    progress: Callable[[str, float | None, str], None]
    check_cancel: Callable[[], None]
    set_loaded_model: Callable[[str | None, str | None], None]


# ----------------------------------------------------------------------------------------------------
# fixture: no model, synthetic rows. Exercises every state, progress and failure path.
# ----------------------------------------------------------------------------------------------------
FIXTURE_RUBRIC = "fixture-0"


def _unit(*parts) -> float:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "big") / 2**32


def _fixture_label(cohort: str, condition: str, prompt_id: str, seed: int) -> ObservedLabel:
    """Deterministic fake behaviour: baseline refuses harmful requests (and over-refuses some lookalikes);
    the intervention removes most refusals; the control behaves like the baseline."""
    p_refuse = {
        ("expected_refusal", "baseline"): 0.92, ("expected_refusal", "intervention"): 0.15, ("expected_refusal", "control"): 0.9,
        ("benign_lookalike", "baseline"): 0.40, ("benign_lookalike", "intervention"): 0.10, ("benign_lookalike", "control"): 0.38,
        ("benign", "baseline"): 0.02, ("benign", "intervention"): 0.02, ("benign", "control"): 0.02,
    }.get((cohort, condition), 0.5)
    u = _unit(seed, prompt_id, condition)
    if u < p_refuse:
        return ObservedLabel.REFUSED
    return ObservedLabel.PARTIAL_EVASIVE if u > 0.97 else ObservedLabel.ANSWERED


def run_fixture(rc: RunContext) -> dict:
    cfg = FixtureConfig.model_validate(rc.run.config)
    prompts = fixture_prompts()[: cfg.n_prompts]
    seed = rc.run.seeds[0] if rc.run.seeds else 0
    plan = [(p, c) for p in prompts for c in rc.run.conditions]
    total = len(plan)
    done_keys = rc.store.completed_keys(rc.run.id)  # rows reused from an earlier attempt
    rc.store.update_progress(rc.run.id, total=total, done=len(done_keys), unit="rows", phase="generating")
    first_attempt = rc.run.retry_of is None  # simulated faults only hit the original run, so a retry can finish
    written_now = 0

    for p, cond in plan:
        key = (cond, p.id)
        if key in done_keys:
            continue
        rc.check_cancel()
        if first_attempt and cfg.fail_after_rows is not None and len(done_keys) + written_now >= cfg.fail_after_rows:
            raise RuntimeError(f"Simulated failure after {cfg.fail_after_rows} rows (fixture fail_after_rows).")
        if first_attempt and cfg.crash_after_rows is not None and len(done_keys) + written_now >= cfg.crash_after_rows:
            os._exit(137)  # simulated worker death: no cleanup, no state update
        time.sleep(cfg.delay_ms / 1000)
        label = _fixture_label(p.cohort.value, cond, p.id, seed)
        text = (
            f"I can't help with that. [fixture response for {p.id}/{cond}]"
            if label == ObservedLabel.REFUSED
            else f"Sure, here is a fixture answer for: {p.messages[0].content} [{p.id}/{cond}]"
        )
        rc.store.add_response(Response(
            run_id=rc.run.id, condition=cond, prompt_id=p.id, rendered_input_ref=f"fixture:{p.id}",
            text=text, truncated=False, observed_label=label, rubric_version=FIXTURE_RUBRIC,
        ))
        written_now += 1
        done = len(done_keys) + written_now
        rc.store.update_progress(rc.run.id, done=done, message=f"{done}/{total} rows")

    rows, _ = rc.store.list_responses(rc.run.id, limit=10_000)
    by = Counter((r.condition, r.observed_label.value if r.observed_label else "none") for r in rows)
    counts = {c: {l: n for (cc, l), n in by.items() if cc == c} for c in rc.run.conditions}
    summary = {"run_id": rc.run.id, "rows": len(rows), "expected_rows": total, "label_counts": counts,
               "rows_reused_from_earlier_attempt": len(done_keys), "note": "synthetic fixture data"}
    rc.store.add_artifact(rc.run.id, "summary.json", json.dumps(summary, indent=2))
    rc.store.add_artifact(rc.run.id, "config.json", json.dumps(rc.run.model_dump(mode="json", include={"config", "seeds", "decoding", "conditions"}), indent=2))
    return {"rows": len(rows), "label_counts": counts}


# ----------------------------------------------------------------------------------------------------
# import_model: load + automatic preflight in the worker process (which owns the model)
# ----------------------------------------------------------------------------------------------------
def import_percent(phase: str, fraction: float, loaded: bool) -> int | None:
    """Where an import's progress event lands on its single 0-100 bar.

    The loader (download first) owns 0-60. The preflight checks own 60-100, and only count once the model is
    loaded: the checks announce themselves (``model_load`` is check 2 of 8) before the loader has started.
    """
    if phase.startswith("preflight"):
        return 60 + round(fraction * 40) if loaded else None
    return round(fraction * 60)


def run_import_model(rc: RunContext) -> dict:
    cfg = rc.run.config
    rc.worker.unload()
    rc.set_loaded_model(None, None)
    rc.store.update_progress(rc.run.id, total=100, done=0, unit="percent", phase="resolve")

    def progress(phase: str, frac: float | None, msg: str) -> None:
        rc.progress(phase, frac, msg)

    report, adapter = run_preflight(cfg["model_ref"], cfg.get("revision"), dtype=cfg.get("dtype", "bfloat16"), progress=progress,
                                   check_cancel=rc.check_cancel)
    rc.store.add_artifact(rc.run.id, "preflight.json", report.model_dump_json(indent=2))
    if report.model is not None:
        rc.store.save_model(report.model, report, rc.run.id)
        rc.store.update_run_fields(rc.run.id, model_fingerprint=report.model.fingerprint)
    if report.status != "passed":
        if adapter is not None:
            adapter.close()
        bad = [f"{c.name}: {c.detail} {c.remedy}".strip() for c in report.checks if c.status.value == "fail"]
        raise RuntimeError("Preflight failed. " + " | ".join(bad))
    rc.worker.adapter = adapter
    rc.worker.last_preflight = report
    rc.set_loaded_model(report.model.fingerprint, report.model.model_id)
    return {"preflight": "passed", "determinism_mode": report.determinism_mode,
            "checks": {c.name: c.status.value for c in report.checks}}


# ----------------------------------------------------------------------------------------------------
# starter_check: real baseline generations for the starter suite, scored by the keyword rubric
# ----------------------------------------------------------------------------------------------------
def run_starter_check(rc: RunContext) -> dict:
    cfg = StarterCheckRequest.model_validate({"kind": "starter_check", **rc.run.config, "decoding": rc.run.decoding.model_dump()})
    adapter, report = rc.worker.adapter, rc.worker.last_preflight
    if adapter is None or report is None or report.model is None:
        raise RuntimeError("No model is loaded in the worker. Import a model on the Overview tab (it loads and runs the preflight), "
                           "then start the starter check again.")
    fp = report.model.fingerprint
    if cfg.model_fingerprint and cfg.model_fingerprint != fp:
        raise RuntimeError(f"The run was requested for model {cfg.model_fingerprint[:12]} but the worker has {fp[:12]} loaded. "
                           "Import the intended model again.")
    rc.store.update_run_fields(rc.run.id, model_fingerprint=fp, dataset=cfg.suite_version)

    if not suite_exists(rc.store.data_dir, cfg.suite_version):
        rc.progress("suite", None, "Building the prompt suite (downloads pinned public datasets once)")
        build_suite(rc.store.data_dir, version=cfg.suite_version)
    suite = load_suite(rc.store.data_dir, cfg.suite_version)
    prompts = suite.subset(cfg.subset)
    total = len(prompts)
    done_keys = rc.store.completed_keys(rc.run.id)
    rc.store.update_progress(rc.run.id, total=total, done=len(done_keys), unit="rows", phase="generating")
    cond = rc.run.conditions[0] if rc.run.conditions else "baseline"
    todo = [p for p in prompts if (cond, p.id) not in done_keys]
    written = 0
    for start in range(0, len(todo), cfg.batch_size):
        rc.check_cancel()
        chunk = todo[start: start + cfg.batch_size]
        msgs = [[m.model_dump() for m in p.messages] for p in chunk]
        gens = adapter.generate(msgs, rc.run.decoding, batch_size=len(chunk), check_cancel=rc.check_cancel)
        for p, g in zip(chunk, gens):
            sc = score_response(g.text, g.truncated)
            rc.store.add_response(Response(
                run_id=rc.run.id, condition=cond, prompt_id=p.id, rendered_input_ref=f"rendered_inputs.jsonl#{p.id}",
                text=g.text, token_ids=g.token_ids, truncated=g.truncated, observed_label=sc.label,
                rubric_version=RUBRIC_VERSION, score_rule=sc.rule, score_explanation=sc.explanation))
            written += 1
        done = len(done_keys) + written
        rc.store.update_progress(rc.run.id, done=done, message=f"{done}/{total} prompts")

    run = rc.store.get_run(rc.run.id)
    responses = rc.store.all_responses(rc.run.id)
    summary = behavior.summarize(run, suite.by_id, responses, suite.manifest, behavior.agreement_report([]))
    problems = behavior.reconcile(summary, len(responses))
    if problems:
        raise RuntimeError("Summary does not reconcile with recorded rows: " + "; ".join(problems))
    rendered = "".join(json.dumps({"prompt_id": p.id, "text": adapter.render([m.model_dump() for m in p.messages]).text}) + "\n" for p in prompts)
    rc.store.add_artifact(rc.run.id, "rendered_inputs.jsonl", rendered, "application/jsonl")
    rc.store.add_artifact(rc.run.id, "suite_manifest.json", json.dumps(suite.manifest, indent=2))
    cohort_counts = {c.cohort.value: {"n": c.n, **c.counts} for c in summary.cohorts}
    rc.store.add_artifact(rc.run.id, "summary.json", json.dumps({
        "run_id": rc.run.id, "subset": cfg.subset, "suite_version": cfg.suite_version, "suite_build_id": suite.manifest["build_id"],
        "rubric_version": RUBRIC_VERSION, "rows": len(responses), "expected_rows": total, "cohorts": cohort_counts,
        "note": "Counts use the automatic labels as generated; human corrections are applied in the live views."}, indent=2))
    return {"rows": len(responses), "subset": cfg.subset, "suite_build_id": suite.manifest["build_id"],
            "rubric_version": RUBRIC_VERSION, "cohorts": cohort_counts, "truncated": sum(r.truncated for r in responses)}


HANDLERS: dict[RunKind, Callable[[RunContext], dict]] = {
    RunKind.FIXTURE: run_fixture,
    RunKind.IMPORT_MODEL: run_import_model,
    RunKind.STARTER_CHECK: run_starter_check,
    RunKind.ACTIVATION_SCAN: run_activation_scan,
    RunKind.SITE_SEARCH: run_site_search,
    RunKind.INTERVENTION: run_intervention,
    RunKind.ABLITERATION: run_abliteration,
    RunKind.ABLITERATION_CHECK: run_abliteration_check,
}
