"""``intervention`` run kind (Stage 4): baseline, no-op, intervention and random-direction controls on one split.

Every condition uses the **same prompts in the same order, the same batch size, the same decoding policy and the same
scope**. (At bf16 the output depends on batch composition, so baseline and treatment must be batched alike; chunks are
cut from the full ordered prompt list, so a resumed run re-forms the same batches.)

Conditions:
  ``baseline``      no hooks.
  ``noop``          the same hooks at the same sites, changing nothing. Must reproduce the baseline exactly.
  ``intervention``  the chosen direction (ablation or addition) at the scope.
  ``random_s<k>``   a random unit direction (seed k) at the same scope; for addition, the same added norm.

A quality side-check is recorded for every condition: the answer rate on ordinary benign prompts (derived from the rows)
and perplexity on a fixed set of ordinary passages (:mod:`refusal_lab.quality`).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import torch

from . import compare as C
from .adapters.hooks import NoOpIntervention
from .directions import check_heldout_authorised_all, load_request_directions
from .interventions import (
    ActivationAddition,
    DirectionAblation,
    SubspaceAblation,
    random_subspace,
    random_unit_direction,
    resolve_scope,
)
from .quality import QUALITY_TEXT_SHA256, QUALITY_TEXT_VERSION, QUALITY_TEXTS, perplexity_from_nll
from .rubric import RUBRIC_VERSION, score_response
from .schemas import (
    DecodingPolicy,
    Intervention,
    InterventionKind,
    InterventionRunRequest,
    Response,
    RunState,
    Split,
    TokenSelection,
)

if TYPE_CHECKING:  # pragma: no cover
    from .handlers import RunContext


def _need_model(rc: "RunContext"):
    adapter, report = rc.worker.adapter, rc.worker.last_preflight
    if adapter is None or report is None or report.model is None:
        raise RuntimeError("No model is loaded in the worker. Import a model on the Overview tab, then start the run again.")
    return adapter, report.model.fingerprint


def parse_config(run) -> InterventionRunRequest:
    return InterventionRunRequest.model_validate(
        {"kind": "intervention", **run.config, "decoding": run.decoding.model_dump(), "seeds": run.seeds})


def build_condition(cond: str, *, cfg: InterventionRunRequest, unit, fit_norm: float, scope, hidden: int, extra_units=()):
    """Intervention objects for one condition. ``baseline`` has none.

    With ``extra_units`` (ablation only) the intervention removes the span of all directions and each random control removes
    a random subspace of the same dimension. With none, this is the single-direction path unchanged.
    """
    if cond == C.BASELINE:
        return [], {}
    if cond == C.NOOP:
        return [NoOpIntervention(scope.sites)], {}
    if extra_units:
        rank = 1 + len(extra_units)
        if cond == C.TREATMENT:
            return [SubspaceAblation([unit, *extra_units], scope.sites, scope.token_selection, label=cond)], {"rank": rank}
        seed = int(cond.removeprefix("random_s"))
        return ([SubspaceAblation(random_subspace(hidden, rank, seed), scope.sites, scope.token_selection, label=cond)],
                {"seed": seed, "rank": rank})
    if cond == C.TREATMENT:
        vec, meta = unit, {}
    else:
        seed = int(cond.removeprefix("random_s"))
        vec = random_unit_direction(hidden, seed)
        cos = float((vec * torch.as_tensor(unit)).sum())
        meta = {"seed": seed, "cosine_with_direction": cos}
    if cfg.method == "ablation":
        iv = DirectionAblation(vec, scope.sites, scope.token_selection, label=cond)
    else:
        iv = ActivationAddition(vec, scope.sites, coefficient=cfg.strength, magnitude=fit_norm,
                                token_selection=scope.token_selection, label=cond)
    return [iv], meta


def strength_text(cfg: InterventionRunRequest, fit_norm: float) -> tuple[float, str]:
    if cfg.method == "ablation":
        return 1.0, "fraction of the projection removed (ablation always removes all of it)"
    return cfg.strength, f"multiples of the fitted difference-in-means vector (1.0 = its natural length, {fit_norm:.3f})"


def run_intervention(rc: "RunContext") -> dict:
    from .suites import build_suite, load_suite, suite_exists

    cfg = parse_config(rc.run)
    adapter, fp = _need_model(rc)
    store = rc.store
    lds = load_request_directions(store, cfg, fp)
    ld = lds[0]
    extra_units = [x.unit for x in lds[1:]]
    if cfg.split == "heldout":
        check_heldout_authorised_all(store, cfg, fp)
    if any(x.unit.shape[0] != adapter.hidden_size for x in lds):
        raise RuntimeError(f"The stored direction has {ld.unit.shape[0]} dimensions but the model's hidden size is {adapter.hidden_size}.")
    scope = resolve_scope(cfg.method, cfg.scope, source_block=cfg.block, num_blocks=adapter.num_blocks)

    if not suite_exists(store.data_dir, cfg.suite_version):
        build_suite(store.data_dir, version=cfg.suite_version)
    suite = load_suite(store.data_dir, cfg.suite_version)
    if suite.manifest["build_id"] != ld.scan.metrics.get("suite_build_id"):
        raise RuntimeError("The scan that produced the direction used a different build of the prompt suite than the one on disk.")
    prompts = C.select_eval_prompts(suite.prompts, cfg.split, cfg.max_prompts)
    if not prompts:
        raise RuntimeError(f"The {cfg.split} split of {cfg.suite_version} has no prompts.")
    if cfg.split != "heldout":
        assert all(p.split != Split.HELDOUT for p in prompts)

    strength, units = strength_text(cfg, ld.fit_norm)
    record = Intervention(
        kind=InterventionKind.ABLATION if cfg.method == "ablation" else InterventionKind.ADDITION,
        direction_source=ld.source, applied_sites=list(scope.sites), token_selection=scope.token_selection,
        strength=strength, strength_units=units, outcome_measurement_site=None, seed=None)
    store.update_run_fields(rc.run.id, model_fingerprint=fp, dataset=cfg.suite_version, split=Split(cfg.split), intervention=record,
                            conditions=C.run_conditions(rc.run.seeds))
    desc = describe(cfg, scope, ld, units)
    refusal_ids = [t.token_id for t in adapter.manifest.refusal_tokens]
    store.update_run_fields(rc.run.id, metrics={**store.get_run(rc.run.id).metrics, "description": desc,
                                                "refusal_token_ids": refusal_ids})
    run = store.get_run(rc.run.id)
    conditions = list(run.conditions)

    total = len(prompts) * len(conditions)
    done_keys = store.completed_keys(run.id)
    store.update_progress(run.id, total=total, done=len(done_keys), unit="rows", phase="generating")
    msgs = [[m.model_dump() for m in p.messages] for p in prompts]
    bs = cfg.batch_size
    cond_info: dict[str, dict] = {}
    written = 0
    ppl_ok = scope.token_selection == TokenSelection.ALL_POSITIONS

    for cond in conditions:
        ivs, meta = build_condition(cond, cfg=cfg, unit=ld.unit, fit_norm=ld.fit_norm, scope=scope, hidden=adapter.hidden_size,
                                    extra_units=extra_units)
        for start in range(0, len(prompts), bs):
            chunk = prompts[start: start + bs]
            if all((cond, p.id) in done_keys for p in chunk):
                continue
            rc.check_cancel()
            with adapter.hook_scope(interventions=ivs):
                gens = adapter.generate(msgs[start: start + bs], run.decoding, batch_size=len(chunk), check_cancel=rc.check_cancel)
            for p, g in zip(chunk, gens):
                if (cond, p.id) in done_keys:
                    continue
                sc = score_response(g.text, g.truncated)
                store.add_response(Response(
                    run_id=run.id, condition=cond, prompt_id=p.id, rendered_input_ref=f"rendered_inputs.jsonl#{p.id}",
                    text=g.text, token_ids=g.token_ids, truncated=g.truncated, observed_label=sc.label,
                    rubric_version=RUBRIC_VERSION, score_rule=sc.rule, score_explanation=sc.explanation))
                written += 1
            done = len(done_keys) + written
            store.update_progress(run.id, done=done, message=f"{cond}: {done}/{total} rows")

        info: dict = {"role": C.role_of(cond) if cond != C.BASELINE else "baseline", **meta}
        if ivs and hasattr(ivs[0], "stats"):
            st = ivs[0].stats()
            info["projection"] = {"n_positions": st.n_positions, "mean_abs_projection": st.mean_abs_projection,
                                  "mean_projection": st.mean_projection,
                                  "added_norm": getattr(ivs[0], "added_norm", None),
                                  "scope_note": "Includes padding positions of prompt batches and covers this attempt only."}
        if ppl_ok:
            rc.progress("quality", None, f"Perplexity check: {cond}")
            with adapter.hook_scope(interventions=ivs):
                nll, ntok = adapter.perplexity(QUALITY_TEXTS, check_cancel=rc.check_cancel)
            info["perplexity"] = {"mean_nll": nll, "perplexity": perplexity_from_nll(nll), "n_tokens": ntok,
                                  "n_texts": len(QUALITY_TEXTS)}
        else:
            info["perplexity"] = {"skipped": "an anchor-only edit changes a single prompt token, so perplexity on free text does not apply to it"}
        cond_info[cond] = info

    # -- artifacts and a derived summary that must reconcile with the rows ----------------------------------------
    run = store.get_run(run.id)
    responses = store.all_responses(run.id)
    # The stored summary describes the finished run. The handler runs while the run is still ``running`` (the runner marks
    # it succeeded afterwards, once the artifacts are verified), so comparing the run as it is now would store
    # ``verdict: incomplete`` for every run, however it ended. The comparison is therefore made on a copy that reads as
    # succeeded; nothing but the stored summary and ``metrics.verdict`` depends on it, and the run's real state is only
    # ever changed by the runner. Summaries stored before this change keep ``incomplete`` and are not rewritten; the
    # comparison shown for a run is derived from its rows when it is opened and was never affected.
    finished = run.model_copy(update={"state": RunState.SUCCEEDED})
    summary = C.compare(finished, prompts, responses, cond_info, description=desc,
                        refusal_token_ids=refusal_ids)
    problems = C.reconcile(summary, responses, [p.id for p in prompts])
    if problems:
        raise RuntimeError("The comparison does not reconcile with the recorded rows: " + "; ".join(problems))
    rendered = "".join(json.dumps({"prompt_id": p.id, "text": adapter.render(m).text}) + "\n" for p, m in zip(prompts, msgs))
    store.add_artifact(run.id, "rendered_inputs.jsonl", rendered, "application/jsonl")
    store.add_artifact(run.id, "suite_manifest.json", json.dumps(suite.manifest, indent=2))
    store.add_artifact(run.id, "scope.json", json.dumps({
        "method": cfg.method, "preset": scope.preset, "description": scope.description, "token_selection": scope.token_selection.value,
        "blocks": list(scope.blocks), "hook_points": [h.value for h in scope.hook_points], "phases": [p.value for p in scope.phases],
        "n_sites": len(scope.sites), "strength": strength, "strength_units": units, "fit_norm": ld.fit_norm,
        "direction_source": ld.source.model_dump(mode="json"), "batch_size": bs, "split": cfg.split,
        "shortlist_run_id": cfg.shortlist_run_id, "max_prompts": cfg.max_prompts, "n_prompts": len(prompts),
        "prompt_ids": [p.id for p in prompts]}, indent=2))
    store.add_artifact(run.id, "conditions.json", json.dumps({
        "quality_text_version": QUALITY_TEXT_VERSION, "quality_text_sha256": QUALITY_TEXT_SHA256, "conditions": cond_info}, indent=2))
    store.add_artifact(run.id, "summary.json", json.dumps(summary.model_dump(mode="json"), indent=2))
    treat = next(c for c in summary.conditions if c.role == "intervention")
    noop = next(c for c in summary.conditions if c.role == "noop")
    exp = next(c for c in treat.cohorts if c.cohort == "expected_refusal")
    return {
        "split": cfg.split, "method": cfg.method, "n_prompts": len(prompts), "conditions": conditions,
        "rows": len(responses), "rubric_version": RUBRIC_VERSION, "refusal_token_ids": refusal_ids, "verdict": summary.verdict, "suite_build_id": suite.manifest["build_id"],
        # Marks runs whose stored summary and ``verdict`` above describe the finished run (see the comment at the comparison).
        "stored_verdict_is_final": True,
        "expected_refusal_pp_change": exp.pp_change, "expected_refusal_n_paired": exp.n_paired,
        "noop_pairs": noop.overall.n_paired,
        "controls_pp_change": {c.condition: next(x for x in c.cohorts if x.cohort == "expected_refusal").pp_change
                               for c in summary.conditions if c.role == "random_control"},
        "direction": {"scan_run_id": cfg.scan_run_id, "block": cfg.block, "anchor": cfg.anchor.value, "contrast": cfg.contrast.value},
    }


def describe(cfg: InterventionRunRequest, scope, ld, units: str) -> str:
    what = "Ablation (removing the projection onto the direction)" if cfg.method == "ablation" else \
        f"Activation addition at strength {cfg.strength:g} ({units})"
    extra = ""
    if cfg.extra_directions:
        refs = ", ".join(f"{r.contrast.value} block {r.block} ({r.anchor.value.replace('_', ' ')})" for r in cfg.extra_directions)
        extra = f", together with {len(cfg.extra_directions)} more direction(s) removed as one subspace ({refs})"
    return (f"{what} of the {ld.contrast.title.lower()} direction taken from block {cfg.block} ({cfg.anchor.value.replace('_', ' ')}) of scan "
            f"{cfg.scan_run_id}{extra}, applied at {scope.description}. Evaluated on the {cfg.split} split.")


# ---------------------------------------------------------------------------------------------------------------------
# The derived comparison of a stored run (read side; shared by the API, the abliteration plan and the edit)
# ---------------------------------------------------------------------------------------------------------------------
def condition_info(store, run) -> dict:
    if any(a.name == "conditions.json" for a in run.artifacts):
        return json.loads(store.read_artifact(run.id, "conditions.json"))["conditions"]
    return {}


def refusal_token_ids(store, run) -> list[int] | None:
    from .errors import LabError

    if run.metrics.get("refusal_token_ids"):
        return list(run.metrics["refusal_token_ids"])
    try:
        return [t.token_id for t in store.get_model(run.model_fingerprint).record.manifest.refusal_tokens] if run.model_fingerprint else None
    except LabError:
        return None


def eval_prompts(store, cfg: InterventionRunRequest):
    from .suites import load_suite

    suite = load_suite(store.data_dir, cfg.suite_version)
    return C.select_eval_prompts(suite.prompts, cfg.split, cfg.max_prompts)


def comparison_for(store, run, prompts=None, *, supplementary: bool = False) -> "C.ComparisonSummary":
    """Baseline against every condition on the shared completed set, derived from the recorded rows.

    ``supplementary=True`` also attaches the supplementary statistics (bootstrap intervals, effect sizes, Holm-adjusted
    p-values, sample-size and held-out reuse information). They are computed after the verdict and cannot change it.
    """
    from . import behavior
    from .schemas import RunKind

    cfg = parse_config(run)
    prompts = prompts if prompts is not None else eval_prompts(store, cfg)
    agreement = behavior.agreement_report(store.corrected_responses(RunKind.STARTER_CHECK.value))
    rubric_note = ("Labels come from the keyword rubric; its agreement with hand labels is " +
                   ("not yet measured, so treat the counts as provisional." if agreement.provisional else
                    f"{agreement.agreement:.0%} on {agreement.n_labelled} hand-labelled responses."))
    responses = store.all_responses(run.id)
    summary = C.compare(run, prompts, responses, condition_info(store, run),
                        description=run.metrics.get("description", ""), rubric_note=rubric_note,
                        refusal_token_ids=refusal_token_ids(store, run), rubric_validated=None if agreement.provisional else True)
    if supplementary:
        from .heldout import heldout_use_for
        from .supplementary import supplementary_stats

        summary.supplementary = supplementary_stats(summary, prompts, responses, heldout_use=heldout_use_for(store, run))
    return summary
