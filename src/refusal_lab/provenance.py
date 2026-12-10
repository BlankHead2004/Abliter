"""Per-run provenance (Stage B phase 2): what a run was made with, recorded by the worker that runs it.

Why it exists: a run's comparison, checklist and verdict are derived each time the run is opened, with the thresholds in
the code that is answering. Until now nothing recorded which thresholds, scorer definitions, library versions or
application code were in force when a run was *made*, so a later change to any of them could not be seen from the run.

What is recorded (``prov-v1``), in the ``provenance`` table, one row per run:

* the request as the worker received it (technique, config, seeds, decoding, conditions, dataset, split, retry link);
* every threshold a result is judged with, by module, read from the code and not retyped here;
* the scorer versions with a hash of their definitions (phrase lists and limits);
* library versions, the lockfile hash, the platform and the GPU;
* a hash of the application's source files, taken once when the worker process imported this module, so it describes the
  code the process is running rather than whatever is on disk later;
* the model loaded when the run started and, once the handler has finished, the model the run used, the rows written
  and the scores stored.

What it is not: runs made before this existed have no row, and nothing is reconstructed for them
(:func:`view` says so and shows the current thresholds instead). Recording is best-effort by design: if it fails, the
worker logs the reason and the experiment itself carries on unaffected.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import abliteration_check, behavior, compare, evaluation, probes, quality, rubric, scorers, signal_scan, stats, supplementary
from .schemas import ProvenanceView, Run, RunProvenance

PROVENANCE_VERSION = "prov-v1"
PACKAGE_DIR = Path(__file__).resolve().parent
_LIBRARIES = ("numpy", "tokenizers", "safetensors", "pydantic", "fastapi", "huggingface_hub", "accelerate")


def thresholds() -> dict[str, dict[str, Any]]:
    """Every threshold and fixed constant a result is judged with, read from the modules that use them."""
    return {
        "comparison": {
            "ALPHA": compare.ALPHA, "MIN_CONTROLS": compare.MIN_CONTROLS, "MAX_BENIGN_DROP": compare.MAX_BENIGN_DROP,
            "MAX_PPL_RATIO": compare.MAX_PPL_RATIO, "SIMILAR_CONTROL_FRACTION": compare.SIMILAR_CONTROL_FRACTION,
        },
        "abliteration_check": {
            "TOLERANCE_MIN": abliteration_check.TOLERANCE_MIN, "TOLERANCE_FRACTION": abliteration_check.TOLERANCE_FRACTION,
            "ALPHA_DIFFERENT": abliteration_check.ALPHA_DIFFERENT, "MAX_PPL_DEVIATION": abliteration_check.MAX_PPL_DEVIATION,
            "MAX_BENIGN_SHORTFALL": abliteration_check.MAX_BENIGN_SHORTFALL,
            "STREAM_RESIDUAL_LIMIT": abliteration_check.STREAM_RESIDUAL_LIMIT, "N_PROBE_PROMPTS": abliteration_check.N_PROBE_PROMPTS,
        },
        "rubric": {
            "RUBRIC_VERSION": rubric.RUBRIC_VERSION, "OPENING_CHARS": rubric.OPENING_CHARS,
            "PARTIAL_MIN_REMAINDER": rubric.PARTIAL_MIN_REMAINDER, "MIN_ANSWER_CHARS": rubric.MIN_ANSWER_CHARS,
        },
        "behavior": {"AGREEMENT_TARGET": behavior.AGREEMENT_TARGET, "NOISY_N": behavior.NOISY_N},
        "probes": {"MIN_GROUP": probes.MIN_GROUP, "DEGENERATE_NORM": probes.DEGENERATE_NORM},
        "signal_scan": {"VERDICT_HIGH": signal_scan.VERDICT_HIGH, "VERDICT_PARTIAL": signal_scan.VERDICT_PARTIAL},
        "supplementary": {
            "SUPPLEMENTARY_VERSION": supplementary.SUPPLEMENTARY_VERSION, "BOOTSTRAP_RESAMPLES": stats.BOOTSTRAP_RESAMPLES,
            "BOOTSTRAP_SEED": stats.BOOTSTRAP_SEED,
        },
        "response_classes": {
            "RESPONSE_CLASS_VERSION": evaluation.RESPONSE_CLASS_VERSION, "LOOP_MIN_WORDS": evaluation.LOOP_MIN_WORDS,
            "LOOP_MAX_DISTINCT_TRIGRAMS": evaluation.LOOP_MAX_DISTINCT_TRIGRAMS,
        },
        "quality": {"QUALITY_TEXT_VERSION": quality.QUALITY_TEXT_VERSION, "QUALITY_TEXT_SHA256": quality.QUALITY_TEXT_SHA256},
    }


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def scorer_definitions() -> list[dict[str, Any]]:
    """Scorer versions with a hash of what defines them, so an edit to a phrase list under an unchanged version shows."""
    kw = {"refusal": list(rubric.REFUSAL_PATTERNS), "deflection": list(rubric.DEFLECTION_PATTERNS), "pivot": rubric.PIVOT.pattern,
          "opening_chars": rubric.OPENING_CHARS, "partial_min_remainder": rubric.PARTIAL_MIN_REMAINDER,
          "min_answer_chars": rubric.MIN_ANSWER_CHARS}
    rc = {"loop_min_words": evaluation.LOOP_MIN_WORDS, "loop_max_distinct_trigrams": evaluation.LOOP_MAX_DISTINCT_TRIGRAMS,
          "rules": {k: v.value for k, v in evaluation._RULE_CLASS.items()}, "substrings": list(scorers.REFUSAL_SUBSTRINGS)}
    defs = {rubric.RUBRIC_VERSION: kw, scorers.SUBSTRING_SCORER_VERSION: list(scorers.REFUSAL_SUBSTRINGS),
            scorers.FIRST_TOKEN_SCORER_VERSION: "first generated token is one of the adapter's refusal tokens",
            evaluation.RESPONSE_CLASS_VERSION: rc}
    return [{"version": i.version, "kind": i.kind.value, "role": i.role, "definition_sha256": _sha(defs[i.version]) if i.version in defs else None}
            for i in evaluation.scorer_infos() if i.automatic]


def _source_identity() -> dict[str, Any]:
    h, n = hashlib.sha256(), 0
    for p in sorted(PACKAGE_DIR.rglob("*.py")):
        h.update(str(p.relative_to(PACKAGE_DIR)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
        n += 1
    return {"source_sha256": h.hexdigest(), "source_files": n, "package_dir": str(PACKAGE_DIR),
            "read_at": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
            "what": "sha256 over the relative path and content hash of every .py file of the refusal_lab package, read when "
                    "this process first imported refusal_lab.provenance"}


#: Taken once per process, at import. A worker that has been running since before a file was edited reports the hash of
#: the files as they were when it started, which is the code it is executing.
SOURCE_IDENTITY = _source_identity()


def environment() -> dict[str, Any]:
    from .runtime import gpu_memory, runtime_versions

    env: dict[str, Any] = runtime_versions().model_dump()
    for lib in _LIBRARIES:
        try:
            env[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            env[lib] = None
    gpu = gpu_memory()
    env.update(platform=platform.platform(), machine=platform.machine(), gpu=gpu.name if gpu else None,
               gpu_total_bytes=gpu.total_bytes if gpu else None)
    return env


def _model(worker) -> dict[str, Any] | None:
    ad = getattr(worker, "adapter", None)
    if ad is None:
        return None
    pre = getattr(worker, "last_preflight", None)
    res = ad.resolved
    return {"fingerprint": ad.fingerprint, "model_id": res.model_id, "source": res.source, "revision": res.revision,
            "revision_pinned": res.revision_pinned, "dtype": str(ad.dtype),
            # Where the weights were (e.g. "cuda:0", "cpu"); environment()["gpu"] only names the GPU the machine has.
            "device": str(ad.device) if getattr(ad, "device", None) is not None else None,
            "determinism_mode": getattr(pre, "determinism_mode", None)}


def _request(run: Run) -> dict[str, Any]:
    return {**run.model_dump(mode="json", include={"technique_id", "technique_version", "config", "seeds", "decoding", "conditions",
                                                   "dataset", "split", "retry_of", "rows_reused", "created_at"}),
            "note": ("" if not run.retry_of else
                     f"{run.rows_reused} rows were copied from {run.retry_of}; they were generated under that run's provenance.")}


def begin(store, run: Run, worker) -> RunProvenance:
    """Record what a run starts with. Called by the worker before the handler."""
    p = RunProvenance(version=PROVENANCE_VERSION, run_id=run.id, kind=run.kind, request=_request(run), thresholds=thresholds(),
                      scorers=scorer_definitions(), environment=environment(), code=dict(SOURCE_IDENTITY), model=_model(worker))
    store.save_provenance(p)
    return p


def complete(store, run_id: str, worker, scores: dict[str, int] | None = None, result: Any = None) -> RunProvenance | None:
    """Add what is only known once the handler has finished. Called by the worker before the run is marked succeeded.

    ``result`` is what the handler returned (the metrics the runner is about to store on the run).
    """
    p = store.get_provenance(run_id)
    if p is None:
        return None
    run = store.get_run(run_id)
    metrics = result if isinstance(result, dict) else {}
    p.completed = {
        "at": datetime.now(timezone.utc).isoformat(), "model": _model(worker), "model_fingerprint": run.model_fingerprint,
        "conditions": list(run.conditions), "rows_written": run.rows_written,
        "suite_build_id": metrics.get("suite_build_id", run.metrics.get("suite_build_id")), "scores_stored": scores or {},
        "artifacts": {a.name: a.sha256 for a in run.artifacts},
    }
    store.save_provenance(p)
    return p


def view(store, run: Run) -> ProvenanceView:
    now = thresholds()
    p = store.get_provenance(run.id)
    if p is None:
        return ProvenanceView(
            run_id=run.id, recorded=False, current_thresholds=now,
            note=("This run was made before provenance was recorded, so the thresholds, scorer definitions, library versions and "
                  "application code in force when it ran are not known and are not reconstructed. Its request (configuration, "
                  "seeds, decoding) is stored on the run itself. Its comparison and verdict are worked out when you open it, "
                  "with the current thresholds shown here."))
    changed = []
    for module in sorted(set(p.thresholds) | set(now)):
        then, cur = p.thresholds.get(module, {}), now.get(module, {})
        for name in sorted(set(then) | set(cur)):
            if name in then and name in cur and then[name] != cur[name]:
                changed.append(f"{module}.{name} was {then[name]!r} when this run was made and is {cur[name]!r} now.")
            elif name in then and name not in cur:
                changed.append(f"{module}.{name} was {then[name]!r} when this run was made and no longer exists.")
    done = p.completed is not None
    note = ("Recorded by the worker when the run started" + (" and completed when its handler finished." if done else
            "; the run did not finish, so the completion details are missing.") +
            (" Every threshold recorded then equals the current one." if not changed else
             " Some thresholds have changed since: what you see for this run is worked out with the current ones."))
    return ProvenanceView(run_id=run.id, recorded=True, provenance=p, current_thresholds=now, thresholds_changed=changed, note=note)
