"""Architecture descriptors, derived from the model's own module tree.

A descriptor holds the architecture-specific *facts* (module paths, which matrices write into the residual stream,
refusal tokens). The shared adapter base reads these. Instead of one hand-written table per family, the descriptor is
read off the model class that ``transformers`` builds for the config, on the ``meta`` device (no weights, no memory), so
Llama, Mistral, Qwen 2/3, Gemma 1/2/3, Phi, Phi-3, GPT-NeoX, Granite, OLMo and similar decoder-only models all work, and
anything that does not fit says exactly why.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from ..schemas import HookPoint

#: Child names, in order of preference, of a block's attention / MLP module and of their output projections.
_ATTN_NAMES = ("self_attn", "attn", "attention", "self_attention", "mixer")
_MLP_NAMES = ("mlp", "feed_forward", "block_sparse_moe", "ffn", "moe")
_ATTN_OUT_NAMES = ("o_proj", "out_proj", "dense", "c_proj", "wo", "o")
_MLP_OUT_NAMES = ("down_proj", "fc2", "dense_4h_to_h", "c_proj", "w2", "fc_out", "wo")
_FINAL_NORM_NAMES = ("norm", "ln_f", "final_layer_norm", "final_layernorm", "norm_f")
_ALL_HOOK_POINTS = (HookPoint.BLOCK_INPUT, HookPoint.ATTN_OUT, HookPoint.MLP_OUT)


@dataclass(frozen=True)
class FamilyDescriptor:
    family: str
    #: ``config.model_type`` values handled by this descriptor.
    model_types: tuple[str, ...]
    #: Dotted path from the HF model to the ``ModuleList`` of transformer blocks.
    layers_path: str
    embed_path: str
    final_norm_path: str
    lm_head_path: str
    #: Hook points the adapter can capture / intervene on for this family.
    hook_points: tuple[HookPoint, ...]
    #: Attribute names (relative to a block) of the modules whose outputs are added to the residual stream. ``ATTN_OUT`` /
    #: ``MLP_OUT`` sites hook the outputs of these modules. For families that normalise a sub-layer's output before adding
    #: it (Gemma 2/3, OLMo 2), these are the post-norms, so an edit there is exactly what reaches the stream.
    attn_path: str
    mlp_path: str
    #: Module path templates (``{i}`` = block index) of the matrices that write into the residual stream: the embedding,
    #: then each block's attention output projection and MLP output projection.
    residual_writer_paths: tuple[str, ...]
    #: ``nn.Linear`` stores weights as ``[out_features, in_features]``; embeddings as ``[vocab, hidden]``.
    weight_layout: str
    #: Strings whose *first token* begins a refusal ("I'm sorry", "I cannot", "As an AI"...).
    refusal_token_texts: tuple[str, ...] = ("I", "As")
    #: Why the weights cannot be edited (abliteration) for this architecture; empty when they can.
    edit_blocker: str = ""
    #: Facts worth showing the user about how this architecture was handled.
    remarks: tuple[str, ...] = field(default=())


def text_config(cfg: Any) -> Any:
    get = getattr(cfg, "get_text_config", None)
    return get() if callable(get) else cfg


def meta_model(cfg: Any):
    """The causal-LM class for ``cfg`` with every tensor on the ``meta`` device (structure only, no memory)."""
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg)


def _name_of(model, module) -> str | None:
    return next((n for n, m in model.named_modules() if m is module), None)


def _child(module, names: tuple[str, ...]) -> str | None:
    kids = dict(module.named_children())
    return next((n for n in names if n in kids), None)


def descriptor_from_config(cfg: Any) -> tuple[FamilyDescriptor | None, str]:
    """Read the descriptor off the model class for ``cfg``. Returns ``(None, reason)`` when the model cannot be handled."""
    model_type = str(getattr(cfg, "model_type", "?"))
    tcfg = text_config(cfg)
    if getattr(cfg, "is_encoder_decoder", False):
        return None, f"{model_type!r} is an encoder-decoder model; only decoder-only chat models are supported"
    n = getattr(tcfg, "num_hidden_layers", None)
    if not isinstance(n, int) or not isinstance(getattr(tcfg, "hidden_size", None), int):
        return None, f"the {model_type!r} config has no integer num_hidden_layers / hidden_size"
    try:
        model = meta_model(cfg)
    except ValueError as e:
        return None, f"{model_type!r} is not a text-generation (causal LM) model in this transformers version: {str(e).splitlines()[0]}"
    except Exception as e:  # noqa: BLE001 - any failure to build the structure is reported, not raised
        return None, f"could not build the {model_type!r} architecture: {type(e).__name__}: {e}"

    lists = [(name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n]
    if not lists:
        return None, f"no list of {n} transformer blocks was found in {type(model).__name__}"
    layers_path, layers = min(lists, key=lambda t: t[0].count("."))
    embed = _name_of(model, model.get_input_embeddings())
    head_mod = model.get_output_embeddings()
    head = _name_of(model, head_mod) if head_mod is not None else None
    if not embed or not head:
        return None, f"{type(model).__name__} does not expose its token embedding and output head"
    parent = model.get_submodule(layers_path.rsplit(".", 1)[0]) if "." in layers_path else model
    norm = _child(parent, _FINAL_NORM_NAMES)
    final_norm = f"{layers_path.rsplit('.', 1)[0]}.{norm}" if norm and "." in layers_path else (norm or "")

    block = layers[0]
    attn, mlp = _child(block, _ATTN_NAMES), _child(block, _MLP_NAMES)
    remarks: list[str] = []
    blockers: list[str] = []
    hook_points: tuple[HookPoint, ...] = _ALL_HOOK_POINTS
    if attn is None or mlp is None:
        hook_points = (HookPoint.BLOCK_INPUT,)
        blockers.append("the attention or MLP module of a block could not be identified")
        remarks.append("Only block inputs can be read and edited: the attention or MLP module could not be identified.")
        attn, mlp = attn or "", mlp or ""

    # Post-norm sub-layers (Gemma 2/3, OLMo 2): out = x + norm(attn(x)). Hook the norms; weights cannot be edited.
    kids = dict(block.named_children())
    attn_hook, mlp_hook = attn, mlp
    if "post_feedforward_layernorm" in kids and "post_attention_layernorm" in kids:
        attn_hook, mlp_hook = "post_attention_layernorm", "post_feedforward_layernorm"
        blockers.append("this family normalises each attention and MLP output before adding it to the residual stream, so "
                        "removing a direction from the weights would not remove it from the stream (runtime ablation still works)")
        remarks.append("Attention and MLP output sites are taken after their post-norms, which is what this family adds to the stream.")

    writers: list[str] = [embed]
    if attn and mlp:
        def out_proj(sub: str, names: tuple[str, ...]) -> str | None:
            found = {_child(layer.get_submodule(sub), names) for layer in layers}
            return found.pop() if len(found) == 1 and None not in found else None

        a_out, m_out = out_proj(attn, _ATTN_OUT_NAMES), out_proj(mlp, _MLP_OUT_NAMES)
        if any(_child(layer.get_submodule(mlp), ("experts",)) for layer in layers):
            blockers.append("mixture-of-experts MLPs keep a separate weight per expert; editing them is not implemented")
            remarks.append("Mixture-of-experts model: MLP output sites hook the combined output of the experts.")
        elif a_out is None or m_out is None:
            blockers.append("the attention or MLP output projection is not the same named layer in every block")
        else:
            for sub, out in ((attn, a_out), (mlp, m_out)):
                kind = type(block.get_submodule(f"{sub}.{out}")).__name__
                if kind == "Conv1D":
                    blockers.append("the output projections are GPT-2 style Conv1D layers (weights stored transposed); editing them is not implemented")
                elif not isinstance(block.get_submodule(f"{sub}.{out}"), torch.nn.Linear):
                    blockers.append(f"the output projection {sub}.{out} is a {kind}, not a plain linear layer")
            writers += [f"{layers_path}.{{i}}.{attn}.{a_out}", f"{layers_path}.{{i}}.{mlp}.{m_out}"]
    if bool(getattr(tcfg, "use_parallel_residual", False)) or model_type in ("phi", "falcon", "gptj", "cohere", "cohere2"):
        remarks.append("Attention and MLP run in parallel on the same input; both outputs are added to the stream.")

    desc = FamilyDescriptor(
        family=model_type,
        model_types=(model_type,),
        layers_path=layers_path,
        embed_path=embed,
        final_norm_path=final_norm,
        lm_head_path=head,
        hook_points=hook_points,
        attn_path=attn_hook,
        mlp_path=mlp_hook,
        residual_writer_paths=tuple(writers) if len(writers) == 3 else (),
        weight_layout="Linear.weight=[out_features,in_features]; Embedding.weight=[vocab,hidden]",
        edit_blocker="; ".join(dict.fromkeys(blockers)),
        remarks=tuple(remarks),
    )
    return desc, ""


@lru_cache(maxsize=16)
def _descriptor_for_path(path: str, mtime: float) -> tuple[FamilyDescriptor | None, str]:
    from transformers import AutoConfig

    try:
        cfg = AutoConfig.from_pretrained(path)
    except Exception as e:  # noqa: BLE001
        return None, config_error(path, e)
    return descriptor_from_config(cfg)


def config_error(path: str | Path, e: Exception) -> str:
    text = str(e)
    if "trust_remote_code" in text:
        return "this model needs its own Python code from the Hub (trust_remote_code), which the app does not run"
    if "gated repo" in text or "gated model" in text or "Repository Not Found" in text or "401" in text:
        return (f"{path} is gated or private: accept its licence on huggingface.co, then save a Hugging Face token with read access "
                "in the Overview tab ('Hugging Face access')")
    return f"could not read a Hugging Face config from {path}: {e}"


def descriptor_for_checkpoint(path: Path) -> tuple[FamilyDescriptor | None, str]:
    """Descriptor of the checkpoint at ``path`` (cached per config file)."""
    cfg = Path(path) / "config.json"
    return _descriptor_for_path(str(path), cfg.stat().st_mtime if cfg.is_file() else 0.0)
