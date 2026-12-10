"""``abliteration`` run kind (Stage 5): write a permanently edited copy of a checkpoint, user-initiated only.

It executes the abliteration plan of an intervention run whose evidence was established (:mod:`abliteration_plan`):
remove the subspace ``Q`` of the run's direction(s) from every matrix that writes into the residual stream,

    embedding     E ← E − (E Qᵀ) Q          (rows are residual-space vectors)
    o/down proj   W ← W − Qᵀ (Q W)          (columns are residual-space vectors; ``nn.Linear`` is [out, in])
    bias          b ← b − Qᵀ (Q b)

in float32, stored back in the original dtype. A tied output head is written as an untied copy of the *original*
embedding (``tie_word_embeddings`` becomes false), because the head reads the normalised stream and must not change.

Safety of the write:
* The source checkpoint is only read. Its fingerprint (a content hash) is recomputed before and after; both must match.
* Everything is written to ``checkpoints/.partial-<id>``, which import refuses by name, then re-read and verified, and only
  then renamed to ``checkpoints/<id>`` in one step. A failure or cancellation deletes the partial folder.
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .abliteration_plan import CONFIRMATION_STATEMENT, checkpoint_root, plan_for_run, unit_sha256
from .adapters.descriptor import descriptor_for_checkpoint
from .directions import load_request_directions
from .fingerprint import checkpoint_fingerprint, weight_files
from .interventions import orthonormal_basis
from .schemas import (
    Abliteration,
    AbliterationDirection,
    AbliterationPlan,
    AbliterationRequest,
    EditedTensor,
    PlannedTensor,
    RunKind,
    RunState,
)
from .weights import PROVENANCE_FILE

if TYPE_CHECKING:  # pragma: no cover
    from .handlers import RunContext

PARTIAL_PREFIX = ".partial-"
_INDEX = "model.safetensors.index.json"


def checkpoint_id(run_id: str) -> str:
    return "abl_" + run_id.removeprefix("run_")


def output_paths(store, run_id: str) -> tuple[Path, Path]:
    """Where an abliteration run writes: the final folder, and the partial folder it is assembled in."""
    abl_id = checkpoint_id(run_id)
    root = checkpoint_root(store)
    return root / abl_id, root / f"{PARTIAL_PREFIX}{abl_id}"


#: The phases of an edit, in order, as reported in ``Run.progress.phase``.
PHASES = (
    ("checking", "Check the source checkpoint"),
    ("writing", "Write the edited tensors"),
    ("verifying", "Re-read and verify the written files"),
    ("finalising", "Write config, fingerprint and provenance; move into place"),
    ("rechecking", "Confirm the source files are unchanged"),
)


def total_steps(n_tensors: int) -> int:
    """One step to check the source, one per tensor written and verified, one to finalise, one to re-check the source."""
    return 2 * n_tensors + 3


# ---------------------------------------------------------------------------------------------------------------------
# The arithmetic (float32 in, float32 out)
# ---------------------------------------------------------------------------------------------------------------------
def project_out(t: torch.Tensor, q: torch.Tensor, role: str) -> torch.Tensor:
    if role == "embedding":
        return t - (t @ q.T) @ q
    return t - q.T @ (q @ t)


def residual_fraction(t: torch.Tensor, q: torch.Tensor, role: str) -> float:
    """Largest ``|Q v| / |v|`` over the residual-space vectors of ``t`` (embedding rows, matrix columns, a bias)."""
    t = t.float()
    if role == "embedding":
        num, den = torch.linalg.vector_norm(t @ q.T, dim=1), torch.linalg.vector_norm(t, dim=1)
    elif t.dim() == 1:
        num, den = torch.linalg.vector_norm(q @ t).reshape(1), torch.linalg.vector_norm(t).reshape(1)
    else:
        num, den = torch.linalg.vector_norm(q @ t, dim=0), torch.linalg.vector_norm(t, dim=0)
    ok = den > 0
    return float((num[ok] / den[ok]).max()) if bool(ok.any()) else 0.0


def basis_for(store, cfg) -> tuple[torch.Tensor, list]:
    lds = load_request_directions(store, cfg, None)
    return orthonormal_basis([d.unit for d in lds]).float(), lds


# ---------------------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------------------
def write_edited_checkpoint(src: Path, dst: Path, planned: list[PlannedTensor], q: torch.Tensor, *, tied: bool, embed_name: str,
                            head_name: str, provenance: dict, check_cancel=lambda: None,
                            progress=lambda phase, i, msg: None) -> tuple[list[EditedTensor], str]:
    """Write the edited copy of ``src`` at ``dst`` (atomically, via a partial folder). Returns the tensors and the fingerprint.

    ``progress(phase, i, message)`` reports ``writing`` and ``verifying`` once per planned tensor (``i`` counts from 1), then
    ``finalising``.
    """
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; an edited checkpoint is never overwritten.")
    from safetensors import safe_open
    from safetensors.torch import save_file

    tmp = dst.parent / f"{PARTIAL_PREFIX}{dst.name}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    by_name = {t.name: t for t in planned}
    edited: dict[str, EditedTensor] = {}
    done = 0
    head_file: str | None = None
    try:
        for f in weight_files(src):
            out: dict[str, torch.Tensor] = {}
            with safe_open(str(f), framework="pt") as sf:
                meta = sf.metadata() or {"format": "pt"}
                for name in sf.keys():
                    check_cancel()
                    t = sf.get_tensor(name)
                    if tied and name == embed_name:
                        out[head_name] = t.clone()
                        head_file = f.name
                    p = by_name.get(name)
                    if p is None:
                        out[name] = t
                        continue
                    w = t.float()
                    new = project_out(w, q, p.role).to(t.dtype).contiguous()
                    edited[name] = EditedTensor(
                        name=name, shape=list(t.shape), projection_applied=p.operation, storage_dtype=str(t.dtype).removeprefix("torch."),
                        arithmetic_precision="float32", residual_before=residual_fraction(w, q, p.role),
                        relative_change=float(torch.linalg.vector_norm(new.float() - w) / torch.linalg.vector_norm(w).clamp_min(1e-30)))
                    out[name] = new
                    done += 1
                    progress("writing", done, f"Edited {name}")
            save_file(out, str(tmp / f.name), metadata=meta)
            del out
            gc.collect()
        missing = sorted(set(by_name) - set(edited))
        if missing:
            raise RuntimeError(f"The checkpoint does not contain planned tensors: {', '.join(missing[:5])}.")
        if tied and head_file is None:
            raise RuntimeError(f"The checkpoint ties the head to {embed_name}, but that tensor was not found.")

        for item in src.iterdir():  # tokenizer, generation config, licence...; copies the content behind Hub symlinks
            if item.is_file() and item.suffix != ".safetensors" and item.name not in ("config.json", _INDEX, PROVENANCE_FILE):
                shutil.copy2(item, tmp / item.name)
        if (src / _INDEX).is_file():
            index = json.loads((src / _INDEX).read_text())
            if tied:
                index["weight_map"][head_name] = head_file
            (tmp / _INDEX).write_text(json.dumps(index, indent=2))

        _verify(src, tmp, q, by_name, edited, tied=tied, embed_name=embed_name, head_name=head_name, check_cancel=check_cancel,
                progress=progress)

        cfg = json.loads((src / "config.json").read_text())
        if tied:
            cfg["tie_word_embeddings"] = False
        (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
        progress("finalising", 0, "Writing the config, fingerprinting the edited files and recording provenance")
        fp = checkpoint_fingerprint(tmp)
        (tmp / PROVENANCE_FILE).write_text(json.dumps({**provenance, "output_fingerprint": fp,
                                                       "edited_tensors": [e.model_dump() for e in edited.values()]}, indent=2))
        check_cancel()
        tmp.rename(dst)
        return [edited[t.name] for t in planned], fp
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _verify(src: Path, out: Path, q: torch.Tensor, by_name: dict[str, PlannedTensor], edited: dict[str, EditedTensor], *, tied: bool,
            embed_name: str, head_name: str, check_cancel, progress=lambda phase, i, msg: None) -> None:
    """Re-read what was written: edited tensors lose the subspace, everything else (and a tied head) equals the source."""
    from safetensors import safe_open

    for f in weight_files(src):
        with safe_open(str(f), framework="pt") as a, safe_open(str(out / f.name), framework="pt") as b:
            new_names = set(b.keys())
            for name in a.keys():
                check_cancel()
                if name not in new_names:
                    raise RuntimeError(f"{name} is missing from the written checkpoint.")
                t_old, t_new = a.get_tensor(name), b.get_tensor(name)
                if t_old.shape != t_new.shape or t_old.dtype != t_new.dtype:
                    raise RuntimeError(f"{name} changed shape or dtype while being written.")
                p = by_name.get(name)
                if p is None:
                    if not torch.equal(t_old, t_new):
                        raise RuntimeError(f"{name} is not in the plan but differs from the source.")
                else:
                    e = edited[name]
                    edited[name] = e.model_copy(update={"residual_after": residual_fraction(t_new, q, p.role)})
                    progress("verifying", sum(1 for x in edited.values() if x.residual_after is not None), f"Verified {name}")
                if tied and name == embed_name and not torch.equal(t_old, b.get_tensor(head_name)):
                    raise RuntimeError("The untied output head does not equal the original embedding.")


# ---------------------------------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------------------------------
def parse_request(run) -> AbliterationRequest:
    return AbliterationRequest.model_validate({"kind": "abliteration", **run.config})


def check_request(store, req: AbliterationRequest, *, run_id: str | None = None) -> tuple[object, AbliterationPlan]:
    """Everything that must hold before an edit may start. Raises ``ValueError`` with the reason."""
    src_run = store.get_run(req.source_run_id)
    if src_run.kind != RunKind.INTERVENTION:
        raise ValueError(f"Run {src_run.id} is a {src_run.kind.value} run; an edit starts from an intervention run.")
    if req.confirmation.statement.strip() != CONFIRMATION_STATEMENT:
        raise ValueError("The confirmation statement does not match the one shown with the plan.")
    plan = plan_for_run(store, src_run)
    if not plan.ready:
        raise ValueError("The abliteration plan is not ready: " + " ".join(plan.blockers))
    if req.plan_sha256 != plan.plan_sha256:
        raise ValueError("The plan has changed since it was confirmed. Review it again and confirm the current plan.")
    for rid in plan.abliteration_run_ids:
        if rid == run_id:
            continue
        r = store.get_run(rid)
        written = r.state == RunState.SUCCEEDED and r.config.get("plan_sha256") == plan.plan_sha256 and output_paths(store, rid)[0].is_dir()
        if r.state in (RunState.QUEUED, RunState.RUNNING) or written:
            raise ValueError(f"Abliteration run {rid} ({r.state.value}) already covers this plan; use its checkpoint.")
    return src_run, plan


def run_abliteration(rc: "RunContext") -> dict:
    store = rc.store
    req = parse_request(rc.run)
    src_run, plan = check_request(store, req, run_id=rc.run.id)
    clean_partials(store)
    model = store.get_model(src_run.model_fingerprint).record
    desc, why_not = descriptor_for_checkpoint(Path(model.resolved_path))
    if desc is None:
        raise RuntimeError(f"The architecture of {model.model_id} cannot be read: {why_not}.")
    from .intervention_run import parse_config

    q, lds = basis_for(store, parse_config(src_run))
    if [unit_sha256(d.unit) for d in lds] != [d.sha256 for d in plan.directions]:
        raise RuntimeError("The stored directions no longer match the plan's hashes.")
    src = Path(model.resolved_path)
    n = plan.n_tensors
    total = total_steps(n)
    store.update_progress(rc.run.id, total=total, done=0, unit="steps", phase="checking",
                          message=f"Checking that the files at {src} are the ones the experiment used")
    if checkpoint_fingerprint(src) != model.fingerprint:
        raise RuntimeError(f"The files at {src} no longer match fingerprint {model.fingerprint[:12]}; re-import the model.")

    abl_id = checkpoint_id(rc.run.id)
    dst, tmp = output_paths(store, rc.run.id)
    store.update_progress(rc.run.id, done=1, phase="writing", message=f"Writing the edited copy in {tmp}")
    head, embed = f"{desc.lm_head_path}.weight", f"{desc.embed_path}.weight"
    dirs = [AbliterationDirection(scan_run_id=d.scan_run_id, contrast=d.contrast, block=d.block, anchor=d.anchor, sha256=d.sha256)
            for d in plan.directions]
    provenance = {"id": abl_id, "run_id": rc.run.id, "source_run_id": src_run.id, "source_model_id": model.model_id,
                  "source_model_fingerprint": model.fingerprint, "source_revision": model.revision, "rank": plan.rank,
                  "directions": [d.model_dump(mode="json") for d in dirs], "plan_sha256": plan.plan_sha256,
                  "confirmation": req.confirmation.model_dump(mode="json"), "untied_output_head": plan.tied_embeddings}

    offset = {"writing": 1, "verifying": 1 + n, "finalising": 1 + 2 * n}

    def progress(phase: str, i: int, msg: str) -> None:
        where = f" ({i} of {n}) in {tmp}" if phase != "finalising" else ""
        store.update_progress(rc.run.id, done=offset[phase] + i, phase=phase, message=f"{msg}{where}")

    tensors, fp = write_edited_checkpoint(src, dst, plan.tensors, q, tied=plan.tied_embeddings, embed_name=embed, head_name=head,
                                          provenance=provenance, check_cancel=rc.check_cancel, progress=progress)
    store.update_progress(rc.run.id, done=total - 1, phase="rechecking", message=f"Written to {dst}. Checking that the source files were not changed")
    unchanged = checkpoint_fingerprint(src) == model.fingerprint
    if not unchanged:
        raise RuntimeError(f"The source checkpoint at {src} changed while the edit ran; the edited copy at {dst} cannot be trusted.")
    store.update_progress(rc.run.id, done=total, phase="done", message=f"Edited checkpoint written to {dst}")

    record = Abliteration(
        id=abl_id, run_id=rc.run.id, source_run_id=src_run.id, source_model_id=model.model_id, source_model_fingerprint=model.fingerprint,
        source_revision=model.revision, directions=dirs, rank=plan.rank, edited_tensors=tensors, output_checkpoint_path=str(dst),
        output_fingerprint=fp, confirmation=req.confirmation, untied_output_head=plan.tied_embeddings, source_unchanged=unchanged)
    store.add_artifact(rc.run.id, "abliteration.json", record.model_dump_json(indent=2))
    store.add_artifact(rc.run.id, "plan.json", plan.model_dump_json(indent=2))
    worst = max(t.residual_after or 0.0 for t in tensors)
    return {"abliteration_id": abl_id, "output_checkpoint_path": str(dst), "output_fingerprint": fp, "n_tensors": len(tensors),
            "rank": plan.rank, "max_residual_after": worst, "max_residual_before": max(t.residual_before or 0.0 for t in tensors),
            "untied_output_head": plan.tied_embeddings, "source_unchanged": unchanged, "plan_sha256": plan.plan_sha256}


def clean_partials(store) -> list[str]:
    """Delete partial folders left by a worker that died mid-write (only one worker writes, and only while running)."""
    root = checkpoint_root(store)
    gone = []
    if root.is_dir():
        for d in root.iterdir():
            if d.is_dir() and d.name.startswith(PARTIAL_PREFIX):
                shutil.rmtree(d, ignore_errors=True)
                gone.append(d.name)
    return gone
