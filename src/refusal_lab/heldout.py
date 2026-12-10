"""How often the held-out prompts have been used, per model and suite, so that repeated evaluation is visible.

Held-out results confirm a choice only if the choice was made before looking at them. The lab already refuses to run a
direction on held-out prompts unless a validation-only site search shortlisted it; this module adds the other half:
counting the looks. Nothing is stored and nothing is blocked. The count is derived from the run list each time.

What counts as a use: an ``intervention`` or ``abliteration_check`` run on the held-out split that wrote at least one
response row (a failed run that wrote rows still showed held-out results). Runs are grouped by the *original* model: a
check of an edited copy counts against the model the copy was made from, because it is the same line of work.
Starter checks on the full suite also generate on held-out prompts, but they measure the unchanged model and choose
nothing, so they are not counted.
"""

from __future__ import annotations

from .errors import LabError
from .schemas import Abliteration, HeldoutEvaluation, HeldoutUse, Run, RunKind
from .store import Store

_KINDS = (RunKind.INTERVENTION, RunKind.ABLITERATION_CHECK)
_ALL = 100_000


def _is_heldout(run: Run) -> bool:
    split = run.split.value if run.split is not None else run.config.get("split")
    return split == "heldout" and run.rows_written > 0


def _what(run: Run) -> str:
    cfg = run.config
    if run.kind == RunKind.ABLITERATION_CHECK:
        return f"check of the edited copy written by {cfg.get('abliteration_run_id', 'an unknown run')}"
    extra = len(cfg.get("extra_directions") or [])
    text = f"{cfg.get('method', 'intervention')} of the {cfg.get('contrast', '?')} direction from block {cfg.get('block', '?')} ({cfg.get('anchor', '?')})"
    if extra:
        text += f" with {extra} more direction{'s' if extra != 1 else ''}"
    if cfg.get("max_prompts"):
        text += f", first {cfg['max_prompts']} prompts"
    return text


def _text(dataset: str, evals: list[HeldoutEvaluation], ordinal: int | None) -> str:
    n = len(evals)
    if n == 0:
        return f"The held-out prompts of {dataset} have not been used with this model yet."
    checks = sum(e.kind == RunKind.ABLITERATION_CHECK.value for e in evals)
    parts = [f"{n - checks} experiment{'s' if n - checks != 1 else ''}"] if n - checks else []
    if checks:
        parts.append(f"{checks} check{'s' if checks != 1 else ''} of an edited copy")
    text = (f"The held-out prompts of {dataset} have been used {n} time{'s' if n != 1 else ''} with this model or an edited copy "
            f"of it ({', '.join(parts)}).")
    if ordinal is not None:
        text += f" This run is number {ordinal} of {n}."
    if n > 1:
        text += (" Held-out results confirm a choice only if it was made before looking at them; after several held-out runs, "
                 "later choices may have been informed by earlier ones.")
    return text


class _Models:
    """Original model (fingerprint, id) of a run, following an edited copy back to its source."""

    def __init__(self, store: Store):
        self.store = store
        self.records = {m.fingerprint: m.record for m in store.list_models()}

    def original(self, run: Run) -> tuple[str, str] | None:
        if run.kind == RunKind.ABLITERATION_CHECK:
            try:
                rec = Abliteration.model_validate_json(self.store.read_artifact(run.config.get("abliteration_run_id", ""), "abliteration.json"))
                return rec.source_model_fingerprint, rec.source_model_id
            except (LabError, ValueError):
                pass
        rec = self.records.get(run.model_fingerprint or "")
        if rec is None:
            return (run.model_fingerprint, "a model that is no longer imported") if run.model_fingerprint else None
        if rec.derived_from is not None:
            return rec.derived_from.source_model_fingerprint, rec.derived_from.source_model_id
        return rec.fingerprint, rec.model_id


def _groups(store: Store, models: _Models) -> dict[tuple[str, str], tuple[str, list[Run]]]:
    out: dict[tuple[str, str], tuple[str, list[Run]]] = {}
    runs = [r for k in _KINDS for r in store.list_runs(kind=k.value, limit=_ALL)[0] if _is_heldout(r)]
    for r in sorted(runs, key=lambda r: (r.created_at, r.id)):
        who = models.original(r)
        if who is None or not r.dataset:
            continue
        out.setdefault((who[0], r.dataset), (who[1], []))[1].append(r)
    return out


def _use(fp: str, model_id: str, dataset: str, runs: list[Run], this_run_id: str | None = None) -> HeldoutUse:
    evals = [HeldoutEvaluation(run_id=r.id, kind=r.kind.value, state=r.state, created_at=r.created_at, rows=r.rows_written,
                               what=_what(r)) for r in runs]
    ordinal = next((i + 1 for i, r in enumerate(runs) if r.id == this_run_id), None)
    return HeldoutUse(model_fingerprint=fp, model_id=model_id, dataset=dataset, evaluations=evals, n_evaluations=len(evals),
                      this_run_ordinal=ordinal, text=_text(dataset, evals, ordinal))


def heldout_uses(store: Store) -> list[HeldoutUse]:
    """Every model and suite whose held-out prompts have been used, with the runs that used them (oldest first)."""
    groups = _groups(store, _Models(store))
    return sorted((_use(fp, model_id, dataset, runs) for (fp, dataset), (model_id, runs) in groups.items()),
                  key=lambda u: (u.model_id, u.dataset))


def heldout_use_for(store: Store, run: Run) -> HeldoutUse | None:
    """Held-out use of the model and suite of ``run``, with the run's own position if it is one of the uses."""
    models = _Models(store)
    who = models.original(run)
    if who is None or not run.dataset:
        return None
    model_id, runs = _groups(store, models).get((who[0], run.dataset), (who[1], []))
    return _use(who[0], model_id, run.dataset, runs, run.id)
