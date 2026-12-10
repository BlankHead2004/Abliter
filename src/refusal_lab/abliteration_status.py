"""What the Abliterate tab shows (Stage 5): each edit's steps and files, and which experiments can be edited.

Steps are derived from ``Run.progress.done`` rather than the phase name, because a finished run's phase is overwritten by its
final state; the counter still says how far it got (see :func:`abliteration.total_steps`).
"""

from __future__ import annotations

import shutil
from pathlib import Path

from . import abliteration_check as abl_check
from .abliteration import PHASES, checkpoint_id, output_paths
from .abliteration_plan import checkpoint_root, plan_for_run
from .errors import LabError, NotFound
from .schemas import (
    AbliterationCandidate,
    AbliterationOverview,
    AbliterationStatus,
    EditStep,
    Run,
    RunKind,
    RunState,
)


def folder_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _counts(run: Run, n: int) -> tuple[int, int, int]:
    """(steps done, tensors written, tensors verified). Runs from before the step counter (unit "tensors") report writing only."""
    d = run.progress.done
    if run.state == RunState.SUCCEEDED:
        return 2 * n + 3, n, n
    if run.progress.unit != "steps":
        return d, max(0, min(d - 1, n)), 0
    return d, max(0, min(d - 1, n)), max(0, min(d - 1 - n, n))


def steps_for(run: Run, n: int) -> list[EditStep]:
    d, written, verified = _counts(run, n)
    ends = {"checking": 1, "writing": 1 + n, "verifying": 1 + 2 * n, "finalising": 2 + 2 * n, "rechecking": 3 + 2 * n}
    detail = {"writing": f"{written} of {n} tensors", "verifying": f"{verified} of {n} tensors"}
    terminal_bad = run.state in (RunState.FAILED, RunState.CANCELLED)
    out: list[EditStep] = []
    current_seen = False
    for pid, label in PHASES:
        if run.state == RunState.SUCCEEDED or d >= ends[pid]:
            state = "done"
        elif run.state == RunState.QUEUED:
            state = "pending"
        elif not current_seen:
            current_seen = True
            state = "failed" if terminal_bad else "active"
        else:
            state = "skipped" if terminal_bad else "pending"
        out.append(EditStep(id=pid, label=label, state=state, detail=detail.get(pid, "")))
    return out


def _source_n(store, run: Run) -> tuple[int, int, str]:
    """(tensors planned, expected bytes, source model id) for an edit, from the plan of its source run."""
    src_id = run.config.get("source_run_id", "")
    try:
        src = store.get_run(src_id)
        plan = plan_for_run(store, src)
        model_id = store.get_model(src.model_fingerprint).record.model_id
        return plan.n_tensors, plan.checkpoint_bytes, model_id
    except (LabError, ValueError, KeyError):
        if run.progress.unit == "steps" and run.progress.total >= 3:
            return (run.progress.total - 3) // 2, 0, ""
        return max(run.progress.total - 2, 0), 0, ""


def status_for(store, run: Run, *, models=None, loaded_fp: str | None = None) -> AbliterationStatus:
    if run.kind != RunKind.ABLITERATION:
        raise NotFound(f"Run {run.id} is a {run.kind.value} run, not an abliteration.")
    n, expected, model_id = _source_n(store, run)
    dst, tmp = output_paths(store, run.id)
    _, written, verified = _counts(run, n)
    if dst.is_dir():
        location, text, size = "written", f"Complete, in {dst}", folder_bytes(dst)
    elif tmp.is_dir():
        location, text, size = "writing", f"Being written in {tmp}; it moves to {dst} only once verified", folder_bytes(tmp)
    elif run.state == RunState.SUCCEEDED:
        location, text, size = "deleted", f"The folder {dst} no longer exists (deleted after it was written)", 0
    elif run.state in (RunState.FAILED, RunState.CANCELLED):
        location, text, size = "removed", f"Nothing was kept: the partial folder was removed, so {dst} was never created", 0
    else:
        location, text, size = "waiting", f"Nothing written yet; the edited copy will be at {dst}", 0

    models = store.list_models() if models is None else models
    imported = next((m for m in models if m.record.derived_from and m.record.derived_from.abliteration_run_id == run.id), None)
    checks = [r for r in store.list_runs(kind=RunKind.ABLITERATION_CHECK.value, limit=200)[0]
              if r.config.get("abliteration_run_id") == run.id]
    agrees = None
    if checks and checks[0].state == RunState.SUCCEEDED:
        try:
            agrees = abl_check.summarize(store, checks[0]).agrees
        except (LabError, ValueError):
            agrees = None
    return AbliterationStatus(
        run_id=run.id, abliteration_id=checkpoint_id(run.id), state=run.state, created_at=run.created_at,
        source_run_id=run.config.get("source_run_id", ""), source_model_id=model_id,
        message=run.error or run.progress.message, steps=steps_for(run, n),
        tensors_total=n, tensors_written=written, tensors_verified=verified,
        output_path=str(dst), partial_path=str(tmp), location=location, location_text=text, bytes_on_disk=size,
        expected_bytes=expected, imported_fingerprint=imported.fingerprint if imported else None,
        loaded=bool(imported and loaded_fp == imported.fingerprint), check_run_ids=[r.id for r in checks],
        check_state=checks[0].state if checks else None, check_agrees=agrees)


def _candidate(store, run: Run, models_by_fp: dict) -> AbliterationCandidate:
    model = models_by_fp.get(run.model_fingerprint)
    cfg = run.config
    try:
        plan = plan_for_run(store, run)
        ready, blockers, rank, verdict, ids = plan.ready, plan.blockers, plan.rank, plan.verdict, plan.abliteration_run_ids
        dirs = ", ".join(f"{d.contrast} at block {d.block}" for d in plan.directions)
    except (LabError, ValueError) as e:
        ready, blockers, rank, verdict, ids = False, [str(e)], 1 + len(cfg.get("extra_directions") or []), "incomplete", []
        dirs = f"block {cfg.get('block')}"
    return AbliterationCandidate(
        run_id=run.id, created_at=run.created_at, model_id=model.model_id if model else "?", model_fingerprint=run.model_fingerprint or "",
        method=str(cfg.get("method", "?")), split=str(cfg.get("split", "?")), directions_text=dirs, rank=rank, verdict=verdict,
        ready=ready, blockers=blockers, abliteration_run_ids=ids)


def overview(store) -> AbliterationOverview:
    root = checkpoint_root(store)
    root.mkdir(parents=True, exist_ok=True)
    models = store.list_models()
    by_fp = {m.fingerprint: m for m in models}
    loaded_fp = store.worker_status().loaded_model_fingerprint
    runs = store.list_runs(kind=RunKind.INTERVENTION.value, state=RunState.SUCCEEDED, limit=100)[0]
    candidates = [_candidate(store, r, by_fp) for r in runs]
    candidates.sort(key=lambda c: (not c.ready, -c.created_at.timestamp()))
    edits = [status_for(store, r, models=models, loaded_fp=loaded_fp)
             for r in store.list_runs(kind=RunKind.ABLITERATION.value, limit=100)[0]]
    return AbliterationOverview(output_root=str(root), disk_free_bytes=shutil.disk_usage(root).free, loaded_model_fingerprint=loaded_fp,
                                candidates=candidates, edits=edits)
