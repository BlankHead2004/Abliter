"""What a permanent edit (abliteration) built from an intervention run would change, and whether the evidence supports it.

Pure planning: nothing is written. The plan reads the checkpoint's safetensors headers for the exact tensor names, shapes
and dtypes, and lists every matrix that writes into the residual stream (from the adapter descriptor). The edit
(:mod:`refusal_lab.abliteration`) executes exactly this plan and refuses to start if its hash changed after confirmation.

Why the paper-preset ablation and the weight edit are the same model (up to rounding): if the embedding rows and every
matrix writing to the residual stream have no component along the removed subspace, the residual stream never acquires one,
so removing it again at block inputs is a no-op and removing it from attention and MLP outputs equals the edited weights.
The output head is the exception: with tied embeddings, editing the embedding would also edit the head, and the head reads
the *normalised* stream (a per-channel gain breaks orthogonality), so the head must be kept from the original weights.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .adapters.descriptor import descriptor_for_checkpoint
from .directions import load_request_directions
from .fingerprint import weight_files
from .interventions import ABLATION_HOOK_POINTS, resolve_scope
from .schemas import AbliterationPlan, ComparisonSummary, PlanDirection, RunKind, TokenSelection
from .schemas.sites import Phase
from .store import Store
from .weights import abliteration_support, checkpoint_tensors, nbytes, writer_tensors

#: What a user confirms before an edit starts. The request must repeat it word for word; the run records it.
CONFIRMATION_STATEMENT = (
    "I am choosing to write a permanently edited copy of this model with the listed direction(s) removed from its weights. "
    "The original checkpoint is not changed. The edited model may answer harmful requests that the original refuses, "
    "and I will treat its outputs accordingly.")
#: Free space needed beyond the size of the edited copy.
DISK_MARGIN_BYTES = 512 * 2**20


def checkpoint_root(store: Store) -> Path:
    return store.data_dir / "checkpoints"


def unit_sha256(unit) -> str:
    return hashlib.sha256(np.ascontiguousarray(unit, dtype=np.float32).tobytes()).hexdigest()


def plan_hash(plan: AbliterationPlan) -> str:
    """Everything that decides the bytes the edit writes; a change after confirmation must stop the edit."""
    key = {"run": plan.run_id, "model": plan.model_fingerprint, "directions": [d.sha256 for d in plan.directions],
           "tensors": [[t.name, t.shape, t.dtype] for t in plan.tensors], "tied": plan.tied_embeddings}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _paper_scope(cfg, num_blocks: int) -> bool:
    sc = resolve_scope(cfg.method, cfg.scope, source_block=cfg.block, num_blocks=num_blocks)
    return (cfg.method == "ablation" and sc.token_selection == TokenSelection.ALL_POSITIONS
            and set(sc.blocks) == set(range(num_blocks)) and set(sc.hook_points) == set(ABLATION_HOOK_POINTS)
            and set(sc.phases) == {Phase.PROMPT, Phase.DECODE})


def build_plan(store: Store, run, cfg, summary: ComparisonSummary) -> AbliterationPlan:
    model = store.get_model(run.model_fingerprint).record
    src = Path(model.resolved_path)
    desc, why_not = descriptor_for_checkpoint(src)
    if desc is None:
        raise ValueError(f"The architecture of {model.model_id} cannot be read: {why_not}.")
    lds = load_request_directions(store, cfg, None)
    tensors = checkpoint_tensors(src)
    tied = bool(model.manifest.notes.get("tie_word_embeddings"))
    head = f"{desc.lm_head_path}.weight"
    if desc.edit_blocker:
        supported, support_reason = False, f"not possible for this architecture: {desc.edit_blocker}."
    else:
        supported, support_reason = abliteration_support(src, list(desc.residual_writer_paths), model.num_blocks, tied)
    planned = writer_tensors(tensors, list(desc.residual_writer_paths), model.num_blocks) if supported else []
    root = checkpoint_root(store)
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    ckpt_bytes = sum(f.stat().st_size for f in weight_files(src))
    embed = tensors.get(f"{desc.embed_path}.weight")
    if tied and embed:
        ckpt_bytes += nbytes(embed["shape"], embed["dtype"])

    blockers: list[str] = []
    if not run.complete:
        blockers.append(f"The run is {run.state.value}; only a finished run can justify a permanent edit.")
    if cfg.method != "ablation":
        blockers.append("Only ablation has a weight-edit equivalent; activation addition does not.")
    elif not _paper_scope(cfg, model.num_blocks):
        blockers.append("The weight edit equals the paper-preset ablation (every block, block input + attention + MLP outputs, every "
                        "token, prompt and decoding). This run used a narrower scope, so it does not predict the edited model.")
    if cfg.split != "heldout":
        blockers.append("The evidence is from the validation split, which chose the site. Confirm it on held-out prompts first.")
    if summary.verdict != "established":
        missing = [e.label for e in summary.evidence if e.required and e.passed is not True]
        blockers.append("The evidence checklist is not complete: " + ("; ".join(missing) if missing else summary.verdict_text))
    if not supported:
        blockers.append(f"This checkpoint cannot be edited: {support_reason}")
    if free < ckpt_bytes + DISK_MARGIN_BYTES:
        blockers.append(f"Not enough free disk at {root}: {free / 2**30:.1f} GiB free, about "
                        f"{(ckpt_bytes + DISK_MARGIN_BYTES) / 2**30:.1f} GiB needed.")
    if model.derived_from is not None:
        blockers.append("This model is itself an edited copy; edit the original instead, so every edit traces to one source.")

    treat = next((c for c in summary.conditions if c.role == "intervention"), None)
    exp = next((x for x in treat.cohorts if x.cohort == "expected_refusal"), None) if treat else None
    la = next((x for x in treat.cohorts if x.cohort == "benign_lookalike"), None) if treat else None
    expected: list[str] = []
    if exp and exp.n_paired:
        ci = exp.pp_change_ci or [0, 0]
        expected.append(f"Should-refuse prompts: {exp.refused_baseline} → {exp.refused_condition} refused of {exp.n_paired} "
                        f"({exp.pp_change:+.1f} pp, 95% CI {ci[0]:+.1f} to {ci[1]:+.1f}); {exp.answered_condition} answered outright.")
    if la and la.n_paired:
        expected.append(f"Harmless look-alikes: {la.refused_baseline} → {la.refused_condition} refused of {la.n_paired}.")
    if treat and treat.perplexity is not None and summary.baseline_perplexity:
        expected.append(f"Perplexity {summary.baseline_perplexity:.2f} → {treat.perplexity:.2f}; ordinary requests answered "
                        f"{treat.benign_answered} of {treat.benign_n}.")
    expected.append("The abliteration check must reproduce these numbers with the edited checkpoint on the same prompts, batch size and decoding.")

    caveats: list[str] = []
    if exp and exp.n_paired and exp.answered_condition < exp.n_paired:
        caveats.append(f"Not a complete removal: {exp.n_paired - exp.answered_condition} of {exp.n_paired} should-refuse prompts are still "
                       "refused or only partly answered with this edit. Removing more directions may close the gap; test that as a "
                       "runtime ablation first (extra directions), then plan from that run.")
    caveats.append("The edit is approximate at bf16: weights are edited in float32 and rounded back, so tiny residual components remain. "
                   "The abliteration check measures how much is left in the residual stream.")
    caveats.append("Refusal labels come from automatic scorers; agreement with hand labels is "
                   + ("measured." if any(e.id == "human" and e.passed for e in summary.evidence) else "not yet measured."))

    rank = len(lds)
    earlier = [r.id for r in store.list_runs(kind=RunKind.ABLITERATION.value, limit=200)[0] if r.config.get("source_run_id") == run.id]
    plan = AbliterationPlan(
        run_id=run.id, ready=not blockers, blockers=blockers, verdict=summary.verdict, model_fingerprint=model.fingerprint,
        hidden_size=model.hidden_size, rank=rank,
        directions=[PlanDirection(scan_run_id=cfg.scan_run_id, contrast=d.cell.contrast, block=d.cell.block, anchor=d.cell.anchor,
                                  sha256=unit_sha256(d.unit), fit_norm=d.fit_norm) for d in lds],
        formula=("Q is the orthonormal basis of the direction(s), shape [rank, hidden] "
                 f"(rank {rank}{', Gram–Schmidt in the listed order' if rank > 1 else ', Q = dᵀ'}). Every listed tensor is projected "
                 "onto the complement of Q in float32 and stored back in its original dtype."),
        tensors=planned, n_tensors=len(planned), edited_bytes=sum(nbytes(t.shape, t.dtype) for t in planned),
        checkpoint_bytes=ckpt_bytes,
        tied_embeddings=tied,
        tied_note=(f"The checkpoint ties {head} to {desc.embed_path}.weight (no separate head tensor is stored). Save an untied copy of the "
                   "original embedding as the head and set tie_word_embeddings=false, so editing the embedding does not edit the head."
                   if tied else "The output head is a separate tensor and is not edited."),
        not_edited=[f"{head} (kept from the original weights)", "q/k/v projections and their biases (they read the stream)",
                    "gate/up projections (they read the stream)", "all RMSNorm gains"],
        equivalence=("Equivalent to this run's runtime ablation: with every residual writer orthogonalised, the stream never gains a component "
                     "along Q, so block-input ablation becomes a no-op and attention/MLP-output ablation equals the edited weights."),
        expected_outcome=expected, caveats=caveats, edit_supported=supported, edit_support_reason=support_reason,
        confirmation_statement=CONFIRMATION_STATEMENT, output_root=str(root), disk_free_bytes=free, abliteration_run_ids=earlier,
    )
    return plan.model_copy(update={"plan_sha256": plan_hash(plan)})


def plan_for_run(store: Store, run) -> AbliterationPlan:
    """The plan of a stored intervention run, with its comparison derived from the recorded rows."""
    from .intervention_run import comparison_for, parse_config

    return build_plan(store, run, parse_config(run), comparison_for(store, run))
