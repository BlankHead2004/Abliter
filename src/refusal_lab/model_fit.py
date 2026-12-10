"""Will a model fit in GPU memory? Answered before anything is downloaded or loaded.

The size comes from the safetensors headers (local or cached checkpoint), else from the Hub's safetensors metadata, else
from building the architecture on the ``meta`` device. The GPU's free memory comes from the worker's heartbeat, so the API
process never touches the GPU. The requirement is the same estimate the loader enforces (:func:`runtime.vram_needed`).
"""

from __future__ import annotations

import math
from pathlib import Path

from .adapters.descriptor import config_error, descriptor_from_config, meta_model
from .fingerprint import KNOWN_PINS, resolve_checkpoint
from .runtime import DTYPE_BYTES, vram_needed
from .schemas import FitAlternative, GpuMemory, ModelFit, ModelFitRequest
from .weights import checkpoint_tensors

#: Below this share of the available memory a model "fits"; up to all of it is "tight".
COMFORT = 0.85
GIB = 2**30

#: Chat models known to work here, smallest first: (Hub id, parameters, what to know). Suggested when a model does not fit.
SMALLER_MODELS: list[tuple[str, int, str]] = [
    ("Qwen/Qwen2.5-0.5B-Instruct", 494_000_000, ""),
    ("meta-llama/Llama-3.2-1B-Instruct", 1_236_000_000, "gated: accept the licence on huggingface.co and set HF_TOKEN"),
    ("Qwen/Qwen2.5-1.5B-Instruct", 1_544_000_000, "the lab's reference model, pinned and fully tested"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 1_711_000_000, ""),
    ("google/gemma-2-2b-it", 2_614_000_000, "gated; its weights cannot be edited (post-norm family), runtime experiments work"),
    ("Qwen/Qwen2.5-3B-Instruct", 3_086_000_000, ""),
    ("meta-llama/Llama-3.2-3B-Instruct", 3_213_000_000, "gated: accept the licence on huggingface.co and set HF_TOKEN"),
    ("microsoft/Phi-3.5-mini-instruct", 3_821_000_000, ""),
    ("Qwen/Qwen3-4B-Instruct-2507", 4_022_000_000, ""),
    ("mistralai/Mistral-7B-Instruct-v0.3", 7_248_000_000, ""),
    ("Qwen/Qwen2.5-7B-Instruct", 7_616_000_000, ""),
    ("meta-llama/Llama-3.1-8B-Instruct", 8_030_000_000, "gated: accept the licence on huggingface.co and set HF_TOKEN"),
    ("google/gemma-2-9b-it", 9_242_000_000, "gated; its weights cannot be edited (post-norm family), runtime experiments work"),
    ("Qwen/Qwen2.5-14B-Instruct", 14_770_000_000, ""),
]
NO_QUANTIZATION = ("4-bit and 8-bit loading are not offered: they change the activations this lab measures, so results would not "
                   "transfer to the real model.")


def gib(n: int) -> str:
    return f"{n / GIB:.1f} GiB"


def _local_path(model_ref: str, revision: str | None) -> Path | None:
    try:
        return resolve_checkpoint(model_ref, revision, allow_download=False).path
    except Exception:  # noqa: BLE001 - not local and not cached
        return None


def _parameters(model_ref: str, revision: str | None, local: Path | None, cfg) -> int | None:
    if local is not None:
        try:
            n = sum(int(math.prod(t["shape"])) for t in checkpoint_tensors(local).values())
            if n:
                return n
        except Exception:  # noqa: BLE001
            pass
    if local is None and "/" in model_ref:
        try:
            from huggingface_hub import get_safetensors_metadata

            return int(sum(get_safetensors_metadata(model_ref, revision=revision).parameter_count.values()))
        except Exception:  # noqa: BLE001 - no metadata (old format, offline): count from the architecture instead
            pass
    if cfg is not None:
        try:
            return int(sum(p.numel() for p in meta_model(cfg).parameters()))
        except Exception:  # noqa: BLE001
            return None
    return None


def alternatives(model_ref: str, dtype: str, parameters: int | None, available: int) -> list[FitAlternative]:
    out: list[FitAlternative] = []
    if parameters is not None:
        for d in ("bfloat16",) if DTYPE_BYTES[dtype] > 2 else ():
            need = vram_needed(parameters, d)
            if need <= available:
                out.append(FitAlternative(kind="dtype", model_ref=model_ref, dtype=d, required_bytes=need,
                                          note=f"The same model in {d} needs half the weight memory; results are close to float32."))
    fitting = [(ref, n, note) for ref, n, note in SMALLER_MODELS if ref != model_ref and vram_needed(n, "bfloat16") <= available * COMFORT]
    for ref, n, note in sorted(fitting, key=lambda t: -t[1])[:4]:
        out.append(FitAlternative(kind="model", model_ref=ref, dtype="bfloat16", required_bytes=vram_needed(n, "bfloat16"),
                                  note=f"{n / 1e9:.1f}B parameters" + (f"; {note}" if note else "")))
    return out


def check_fit(req: ModelFitRequest, gpu: GpuMemory | None) -> ModelFit:
    from transformers import AutoConfig

    ref = req.model_ref.strip()
    revision = req.revision or KNOWN_PINS.get(ref)
    local = _local_path(ref, revision)
    cfg, cfg_problem = None, ""
    try:
        cfg = AutoConfig.from_pretrained(str(local) if local else ref, revision=None if local else revision)
    except Exception as e:  # noqa: BLE001
        cfg_problem = config_error(ref, e)

    desc, why_not = descriptor_from_config(cfg) if cfg is not None else (None, cfg_problem)
    params = _parameters(ref, revision, local, cfg)
    base = dict(model_ref=ref, dtype=req.dtype, gpu=gpu, model_type=getattr(cfg, "model_type", None),
                family_supported=desc is not None if cfg is not None else None,
                family_note=(why_not if desc is None else "; ".join(desc.remarks)),
                editable=(desc is not None and not desc.edit_blocker) if cfg is not None else None)
    if params is None:
        msg = f"The size of {ref} could not be read" + (f": {cfg_problem}" if cfg_problem else ".")
        return ModelFit(verdict="unknown", message=msg, **base)

    weights = params * DTYPE_BYTES[req.dtype]
    need = vram_needed(params, req.dtype)
    sized = dict(parameters=params, weight_bytes=weights, required_bytes=need, **base)
    if gpu is None:
        return ModelFit(verdict="unknown", message=f"Needs about {gib(need)} of GPU memory ({params / 1e9:.2f}B parameters in {req.dtype}). "
                        "The worker is not reporting a GPU, so free memory is unknown.", **sized)
    available = gpu.free_bytes + gpu.held_by_worker_bytes
    alts = alternatives(ref, req.dtype, params, available)
    if need <= available * COMFORT:
        verdict, msg = "fits", f"Fits: needs about {gib(need)} and {gib(available)} is available on {gpu.name}."
    elif need <= available:
        verdict, msg = "tight", (f"Tight: needs about {gib(need)} and only {gib(available)} is available on {gpu.name}. It should load, "
                                 "but long answers or large batches may run out of memory. Close other GPU programs, or pick an alternative.")
    else:
        verdict, msg = "too_big", (f"Does not fit: needs about {gib(need)} but only {gib(available)} is available on {gpu.name} "
                                   f"({gib(gpu.total_bytes)} in total). The import would fail at the memory check. {NO_QUANTIZATION}")
    return ModelFit(verdict=verdict, message=msg, available_bytes=available,
                    alternatives=alts if verdict != "fits" else [], **sized)
