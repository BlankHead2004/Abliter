"""Checkpoint weight layout, read from safetensors headers only (no tensors are loaded).

Shared by the abliteration plan, the edit itself and the adapter's capability check, so it imports nothing heavy.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .fingerprint import weight_files
from .schemas import DerivedFrom, PlannedTensor

#: Written next to the weights of every edited checkpoint; read back on import to label the model.
PROVENANCE_FILE = "abliteration.json"
#: Storage dtypes the edit can round-trip (it computes in float32 and casts back).
EDITABLE_DTYPES = {"F32": 4, "BF16": 2, "F16": 2}


def checkpoint_tensors(path: Path) -> dict[str, dict]:
    """``name -> {"shape", "dtype", "file"}`` from the safetensors headers."""
    out: dict[str, dict] = {}
    for f in weight_files(path):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name != "__metadata__":
                out[name] = {"shape": meta["shape"], "dtype": meta["dtype"], "file": f.name}
    return out


def nbytes(shape: list[int], dtype: str) -> int:
    return int(np.prod(shape)) * EDITABLE_DTYPES.get(dtype, 4)


def writer_tensors(tensors: dict[str, dict], residual_writer_paths: list[str], num_blocks: int) -> list[PlannedTensor]:
    """Every weight (and bias, if present) of the residual writers, in model order."""
    out: list[PlannedTensor] = []
    per_block = [p for p in residual_writer_paths if "{i}" in p]
    roles = dict(zip(per_block, ("attention output", "MLP output")))
    order = [(p, None) for p in residual_writer_paths if "{i}" not in p]
    order += [(p, b) for b in range(num_blocks) for p in per_block]
    for path, b in order:
        mod = path.format(i=b) if b is not None else path
        role = "embedding" if b is None else roles.get(path, "residual writer")
        w = tensors.get(f"{mod}.weight")
        if w is None:
            raise ValueError(f"The checkpoint has no tensor {mod}.weight; the descriptor and the checkpoint disagree.")
        op = ("E ← E − (E Q^T) Q  (remove the subspace from every token's embedding row)" if role == "embedding"
              else "W ← W − Q^T (Q W)  (remove the subspace from the output dimension)")
        out.append(PlannedTensor(name=f"{mod}.weight", shape=w["shape"], dtype=w["dtype"], role=role, block=b, operation=op))
        bias = tensors.get(f"{mod}.bias")
        if bias is not None:
            out.append(PlannedTensor(name=f"{mod}.bias", shape=bias["shape"], dtype=bias["dtype"], role="bias", block=b,
                                     operation="b ← b − Q^T (Q b)"))
    return out


def abliteration_support(path: Path, residual_writer_paths: list[str], num_blocks: int, tied: bool) -> tuple[bool, str]:
    """Whether the edit can be done on this checkpoint, and why (stated either way)."""
    if not residual_writer_paths:
        return False, "The adapter does not list the matrices that write into the residual stream for this family."
    try:
        planned = writer_tensors(checkpoint_tensors(path), residual_writer_paths, num_blocks)
    except (ValueError, OSError, json.JSONDecodeError) as e:
        return False, str(e)
    odd = sorted({t.dtype for t in planned} - set(EDITABLE_DTYPES))
    if odd:
        return False, f"Residual-writer tensors are stored as {', '.join(odd)}; only float32, bfloat16 and float16 can be edited."
    head = " The output head is tied to the embedding, so the edit writes an untied copy of the original head." if tied else ""
    return True, (f"Weight orthogonalization of the token embedding and every attention and MLP output projection "
                  f"({len(planned)} tensors), in float32, written as a new checkpoint.{head}")


def read_provenance(path: Path, fingerprint: str) -> DerivedFrom | None:
    """The provenance an abliteration wrote into ``path``, checked against the weights actually there."""
    f = path / PROVENANCE_FILE
    if not f.is_file():
        return None
    try:
        rec = json.loads(f.read_text())
        return DerivedFrom(
            abliteration_id=rec["id"], abliteration_run_id=rec["run_id"], source_run_id=rec["source_run_id"],
            source_model_id=rec["source_model_id"], source_model_fingerprint=rec["source_model_fingerprint"],
            rank=rec["rank"], verified=rec.get("output_fingerprint") == fingerprint,
        )
    except (KeyError, TypeError, json.JSONDecodeError):
        return None
