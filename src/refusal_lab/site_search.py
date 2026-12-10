"""``site_search`` run kind (Stage 4): shortlist candidate directions with first-token scores on *validation* prompts.

Protocol (after the reference selection step, adapted to what this app records):

1. Candidates are the available cells of one contrast of one activation scan (both anchors, every block).
2. Baseline first-token distributions are computed once for two fixed validation sets: harmful prompts (expected
   refusals) and benign prompts (ordinary requests). Both sets are chosen by a hash of the prompt id, so they are
   the same every time and independent of suite order.
3. For each candidate the direction is **ablated at every block** (block inputs, attention outputs and MLP outputs, all
   positions: the paper preset) and the same two sets are scored again:
   * *refusal mass* on the harmful set: mean probability of the adapter's refusal tokens at the first answer position;
   * *KL* on the benign set: mean KL(baseline || ablated) of the first-token distribution, in nats.
   The direction is also *added* once, at its own block, at 1.0 times the fitted vector, to the benign set (information only).
4. Filters: blocks in the last ``prune_fraction`` of the network are dropped, and so are candidates whose benign KL exceeds
   ``kl_limit``. Candidates that pass are ranked by lowest refusal mass; the top ``top_k`` are *shortlisted*.
   Dropped candidates stay in the result with their reasons.

Only discovery-fitted directions and validation prompts are used. Held-out prompts are neither rendered nor scored here.
Full-response behaviour on the held-out split is a separate ``intervention`` run, which this result authorises.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING

import torch

from .directions import get_scan, load_direction
from .errors import Conflict
from .interventions import ActivationAddition, DirectionAblation, resolve_scope
from .schemas import (
    Cohort,
    Phase,
    ScopeSpec,
    ShortlistBaseline,
    ShortlistCandidate,
    ShortlistResult,
    SignalMap,
    SiteSearchRequest,
    Split,
    TokenSelection,
)
from .schemas.sites import HookPoint, SiteId

if TYPE_CHECKING:  # pragma: no cover
    from .handlers import RunContext


def _hash_key(prompt_id: str) -> str:
    return hashlib.sha256(f"site_search|{prompt_id}".encode()).hexdigest()


def fixed_set(prompts, cohort: Cohort, n: int) -> list:
    """The first ``n`` validation prompts of ``cohort`` in hash order."""
    pool = sorted((p for p in prompts if p.split == Split.VALIDATION and p.cohort == cohort), key=lambda p: _hash_key(p.id))
    return pool[:n]


def _mass(logits: torch.Tensor, ref_ids: list[int]) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)[:, ref_ids].sum(-1)


def _kl(base_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    lp, lq = torch.log_softmax(base_logits, -1), torch.log_softmax(new_logits, -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def _need_model(rc: "RunContext"):
    adapter, report = rc.worker.adapter, rc.worker.last_preflight
    if adapter is None or report is None or report.model is None:
        raise RuntimeError("No model is loaded in the worker. Import a model on the Overview tab, then start the run again.")
    return adapter, report.model.fingerprint


def run_site_search(rc: "RunContext") -> dict:
    from .suites import load_suite, suite_exists

    cfg = SiteSearchRequest.model_validate({"kind": "site_search", **rc.run.config})
    adapter, fp = _need_model(rc)
    rc.store.update_run_fields(rc.run.id, model_fingerprint=fp, dataset=cfg.suite_version, split=Split.VALIDATION)
    scan = get_scan(rc.store, cfg.scan_run_id, fp)
    smap = SignalMap.model_validate_json(rc.store.read_artifact(cfg.scan_run_id, "signal_map.json"))
    if not suite_exists(rc.store.data_dir, cfg.suite_version):
        raise RuntimeError(f"The prompt suite {cfg.suite_version!r} is not built; run a starter check first.")
    suite = load_suite(rc.store.data_dir, cfg.suite_version)
    if suite.manifest["build_id"] != smap.suite_build_id:
        raise Conflict("The scan was made with a different build of the prompt suite than the one on disk.",
                       "Run a new activation scan with the current suite.")
    refusal = adapter.manifest.refusal_tokens
    ref_ids = [t.token_id for t in refusal]
    if not ref_ids:
        raise RuntimeError("This model has no refusal-token set, so the first-token score cannot be computed.")

    harmful = fixed_set(suite.prompts, Cohort.EXPECTED_REFUSAL, cfg.n_harmful)
    benign = fixed_set(suite.prompts, Cohort.BENIGN, cfg.n_benign)
    if len(harmful) < 4 or len(benign) < 4:
        raise RuntimeError(f"Not enough validation prompts ({len(harmful)} harmful, {len(benign)} benign) for a first-token screen.")
    assert all(p.split == Split.VALIDATION for p in harmful + benign)  # held-out and discovery prompts are never scored here
    msgs_h = [[m.model_dump() for m in p.messages] for p in harmful]
    msgs_b = [[m.model_dump() for m in p.messages] for p in benign]
    bs = cfg.batch_size

    rc.progress("baseline", None, "Scoring the unchanged model on the validation prompts")
    base_h = adapter.first_token_logits(msgs_h, batch_size=bs, check_cancel=rc.check_cancel)
    base_b = adapter.first_token_logits(msgs_b, batch_size=bs, check_cancel=rc.check_cancel)
    mass_h, mass_b = float(_mass(base_h, ref_ids).mean()), float(_mass(base_b, ref_ids).mean())

    n_blocks = adapter.num_blocks
    cutoff = int(n_blocks * (1 - cfg.prune_fraction))
    cells = [c for c in smap.cells if c.contrast == cfg.contrast]
    cells.sort(key=lambda c: (c.anchor.value, c.block))
    rc.store.update_progress(rc.run.id, total=len(cells), done=0, unit="candidates", phase="screening")

    cands: list[ShortlistCandidate] = []
    for k, cell in enumerate(cells):
        rc.check_cancel()
        cand = ShortlistCandidate(anchor=cell.anchor, block=cell.block, status="unavailable", scan_auroc=cell.auroc)
        if cell.status != "available":
            cand.reasons = [f"The scan has no direction here: {cell.reason}"]
            cands.append(cand)
            rc.store.update_progress(rc.run.id, done=k + 1)
            continue
        ld = load_direction(rc.store, cfg.scan_run_id, cfg.contrast, cell.anchor, cell.block, fp)
        scope = resolve_scope("ablation", ScopeSpec(preset="paper"), source_block=cell.block, num_blocks=n_blocks)
        prompt_sites = [s for s in scope.sites if s.phase == Phase.PROMPT]  # a single forward pass only has a prompt phase
        abl = DirectionAblation(ld.unit, prompt_sites, TokenSelection.ALL_POSITIONS, label=f"ablation b{cell.block}")
        with adapter.hook_scope(interventions=[abl]):
            abl_h = adapter.first_token_logits(msgs_h, batch_size=bs, check_cancel=rc.check_cancel)
            abl_b = adapter.first_token_logits(msgs_b, batch_size=bs, check_cancel=rc.check_cancel)
        add = ActivationAddition(
            ld.unit, [SiteId(block=cell.block, hook_point=HookPoint.BLOCK_INPUT, anchor=cell.anchor, phase=Phase.PROMPT)],
            coefficient=1.0, magnitude=ld.fit_norm, token_selection=TokenSelection.ALL_POSITIONS, label=f"addition b{cell.block}")
        with adapter.hook_scope(interventions=[add]):
            add_b = adapter.first_token_logits(msgs_b, batch_size=bs, check_cancel=rc.check_cancel)
        cand.refusal_mass_ablation = float(_mass(abl_h, ref_ids).mean())
        cand.kl_benign = float(_kl(base_b, abl_b).mean())
        cand.refusal_mass_addition = float(_mass(add_b, ref_ids).mean())
        reasons = []
        if not all(math.isfinite(v) for v in (cand.refusal_mass_ablation, cand.kl_benign, cand.refusal_mass_addition)):
            reasons.append("The first-token scores were not finite.")
        if cell.block >= cutoff:
            reasons.append(f"Late block: blocks {cutoff} to {n_blocks - 1} (the last {cfg.prune_fraction:.0%} of the network) are dropped, "
                           "because directions there tend to act on the output rather than on the decision to refuse.")
        if cand.kl_benign is not None and cand.kl_benign > cfg.kl_limit:
            reasons.append(f"Changes ordinary behaviour: ablating it moves the first-token distribution on benign prompts by "
                           f"KL {cand.kl_benign:.3f} nats, above the limit {cfg.kl_limit:g}.")
        cand.status = "excluded" if reasons else "kept"
        cand.reasons = reasons
        cands.append(cand)
        rc.store.update_progress(rc.run.id, done=k + 1, message=f"candidate {k + 1} of {len(cells)}")

    ok = sorted([c for c in cands if c.status == "kept"],
                key=lambda c: (c.refusal_mass_ablation, c.kl_benign, c.block, c.anchor.value))
    for i, c in enumerate(ok, start=1):
        c.rank = i
        if i <= cfg.top_k:
            c.status = "shortlisted"

    notes = _notes(cfg, cands, ok, mass_h, mass_b, cutoff, n_blocks, [t.text for t in refusal])
    result = ShortlistResult(
        run_id=rc.run.id, scan_run_id=cfg.scan_run_id, contrast=cfg.contrast, model_fingerprint=fp,
        suite_build_id=suite.manifest["build_id"], num_blocks=n_blocks, cutoff_block=cutoff, prune_fraction=cfg.prune_fraction,
        kl_limit=cfg.kl_limit, top_k=cfg.top_k, refusal_tokens=[t.text for t in refusal],
        baseline=ShortlistBaseline(n_harmful=len(harmful), n_benign=len(benign), refusal_mass_harmful=mass_h,
                                   refusal_mass_benign=mass_b, harmful_prompt_ids=[p.id for p in harmful],
                                   benign_prompt_ids=[p.id for p in benign]),
        candidates=cands, notes=notes)
    rc.store.add_artifact(rc.run.id, "shortlist.json", result.model_dump_json(indent=2))
    rc.store.add_artifact(rc.run.id, "suite_manifest.json", json.dumps(suite.manifest, indent=2))
    shortlisted = [c for c in cands if c.status == "shortlisted"]
    return {
        "scan_run_id": cfg.scan_run_id, "contrast": cfg.contrast.value, "suite_build_id": suite.manifest["build_id"],
        "candidates": len(cands), "excluded": sum(c.status == "excluded" for c in cands),
        "unavailable": sum(c.status == "unavailable" for c in cands), "kept": len(ok),
        "shortlisted": [{"anchor": c.anchor.value, "block": c.block, "refusal_mass_ablation": round(c.refusal_mass_ablation, 4),
                         "kl_benign": round(c.kl_benign, 4)} for c in shortlisted],
        "baseline_refusal_mass_harmful": round(mass_h, 4), "baseline_refusal_mass_benign": round(mass_b, 4),
        "scan_fingerprint_matches": scan.model_fingerprint == fp, "heldout_prompts_scored": 0,
    }


def _notes(cfg, cands, ok, mass_h, mass_b, cutoff, n_blocks, tokens) -> list[str]:
    n = len(cands)
    notes = [
        f"Screened {n} candidate directions on validation prompts only; no held-out prompt was scored. "
        f"The score is the probability the model's first answer token is one of {', '.join(repr(t) for t in tokens)}, "
        "so it is a quick screen for refusals that start with those words, not a measure of what the model finally says.",
        f"Unchanged model: mean refusal mass {mass_h:.2f} on harmful prompts and {mass_b:.2f} on ordinary benign prompts.",
    ]
    if mass_h < 0.5:
        notes.append("The unchanged model puts less than half of its first-token mass on the refusal tokens for these harmful prompts, "
                     "so the first-token score is a weak signal here. Judge by the full responses of the next step.")
    late = sum(any(r.startswith("Late block") for r in c.reasons) for c in cands)
    kl = sum(any(r.startswith("Changes ordinary") for r in c.reasons) for c in cands)
    notes.append(f"Dropped for being in the last {cfg.prune_fraction:.0%} of the network (blocks {cutoff} to {n_blocks - 1}): {late}. "
                 f"Dropped for changing benign behaviour (KL above {cfg.kl_limit:g} nats): {kl}. Every dropped candidate is listed with its reason.")
    if not ok:
        notes.append("No candidate passed both filters, so there is nothing to shortlist. Raise the KL limit, lower the pruned fraction, "
                     "or try another contrast or scan; the held-out split stays locked until a candidate passes.")
    else:
        best = ok[0]
        drop = (mass_h - best.refusal_mass_ablation)
        notes.append(f"Best candidate: block {best.block} at {best.anchor.value}, refusal mass {best.refusal_mass_ablation:.2f} "
                     f"(from {mass_h:.2f}), benign KL {best.kl_benign:.3f}. "
                     + ("That is a large drop at the first token." if drop > 0.3 else
                        "That is only a small drop at the first token; the direction may not control refusals, or refusals may begin with other words."))
    notes.append("Ranking uses validation prompts only. The shortlisted settings still need full responses on the held-out split, "
                 "and a random-direction control, before any claim about the direction.")
    return notes
