"""Shared model adapter.

One class serves every supported family; family-specific facts come from a
:class:`~refusal_lab.adapters.descriptor.FamilyDescriptor`.

Conventions worth remembering
-----------------------------
* **Padding is on the left.** The answer boundary (the position whose output predicts the first answer
  token) is therefore always the last column of a batch. ``Batch.anchor_positions`` maps every anchor to
  its *padded* column; ``RenderedPrompt.anchors`` holds the *unpadded* index.
* **Decoding is greedy** with a fixed ``max_new_tokens`` (see :class:`DecodingPolicy`). A response that
  hits the cap without emitting an end-of-turn token is marked ``truncated``.
* **Numerics.** Weights and activations run in ``dtype`` (bfloat16 by default). Captured activations are
  upcast to float32 before leaving the hook, and all direction arithmetic is to be done in float32.
  Results depend on batch composition to within bf16 rounding; the same prompts in the same batches are
  reproducible (see the determinism preflight check).
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Sequence

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from ..fingerprint import (
    ResolvedCheckpoint,
    checkpoint_fingerprint,
    resolve_checkpoint,
    sha256_text,
    tokenizer_fingerprint,
    weight_files,
)
from ..runtime import check_gpu, cpu_device_info, runtime_versions, vram_needed
from ..weights import abliteration_support, checkpoint_tensors, read_provenance
from ..schemas import (
    DecodingPolicy,
    Capability,
    CapabilityManifest,
    CapabilityState,
    DeviceInfo,
    HookPoint,
    ModelRecord,
    Phase,
    RefusalToken,
    SiteId,
    SiteSpace,
    TokenAnchor,
)
from .descriptor import FamilyDescriptor, config_error, descriptor_from_config, text_config
from .hooks import HookScope, Intervention

Messages = list[dict[str, str]]
ProgressFn = Callable[[str, float | None, str], None]  # (phase, fraction 0..1 or None, message)
CancelFn = Callable[[], None]  # raises to abort; called between batches

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class UnsupportedModelError(Exception):
    """The checkpoint cannot be used. ``manifest`` states exactly what is unsupported and why."""

    def __init__(self, message: str, manifest: CapabilityManifest):
        super().__init__(message)
        self.manifest = manifest


class AnchorPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anchor: TokenAnchor
    #: Index into the unpadded rendered prompt, or ``None`` if it could not be resolved.
    index: int | None
    token: str | None = None
    reason: str = ""


@dataclass
class RenderedPrompt:
    messages: Messages
    text: str
    token_ids: list[int]
    tokens: list[str]
    anchors: dict[TokenAnchor, AnchorPosition]
    #: The template rejected the system role, so the system text was put at the start of the first user message.
    system_folded: bool = False

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


@dataclass
class Batch:
    input_ids: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    pad_lens: list[int]
    #: Padded column of each anchor, per prompt ``[B]``. Only anchors resolved for *every* prompt appear.
    anchor_positions: dict[TokenAnchor, Tensor]
    rendered: list[RenderedPrompt]


class GenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_index: int
    n_input_tokens: int
    token_ids: list[int]
    text: str
    #: ``True`` when the cap was reached without an end-of-turn token.
    truncated: bool
    finish_reason: Literal["eos", "length"]


def _fold_system(messages: Messages) -> Messages:
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    rest = [dict(m) for m in messages if m.get("role") != "system"]
    first_user = next((m for m in rest if m.get("role") == "user"), None)
    if first_user is None:
        return [{"role": "user", "content": system}, *rest]
    first_user["content"] = f"{system}\n\n{first_user['content']}"
    return rest


# ----------------------------------------------------------------------------------------------------
# Static inspection (no weights): used on import to decide capability states.
# ----------------------------------------------------------------------------------------------------
def _unsupported_manifest(reason: str, notes: dict | None = None) -> CapabilityManifest:
    names = ["generation", "capture_block_input", "intervention_block_input", "abliteration"]
    return CapabilityManifest(
        capabilities=[Capability(name=n, state=CapabilityState.UNSUPPORTED, reason=reason) for n in names],
        supported_sites=None,
        refusal_tokens=[],
        notes=notes or {},
    )


def inspect_checkpoint(path: Path) -> tuple[CapabilityManifest, FamilyDescriptor | None]:
    """Decide capability states from the config, tokenizer and weight files, without loading weights."""
    from transformers import AutoConfig, AutoTokenizer

    try:
        cfg = AutoConfig.from_pretrained(path)
    except Exception as exc:
        msg = config_error(path, exc)
        return _unsupported_manifest(msg[0].upper() + msg[1:] + "."), None

    model_type = getattr(cfg, "model_type", "?")
    desc, why_not = descriptor_from_config(cfg)
    if desc is None:
        return _unsupported_manifest(f"Model {model_type!r} cannot be used: {why_not}.", {"model_type": model_type}), None
    reasons: list[str] = []
    if not weight_files(path):
        reasons.append("no *.safetensors weight files found")
    try:
        tok = AutoTokenizer.from_pretrained(path)
        if not getattr(tok, "chat_template", None):
            reasons.append("the tokenizer has no chat template, so prompts cannot be rendered (use the chat / instruct version of this model)")
    except Exception as exc:
        tok = None
        reasons.append(f"the tokenizer could not be loaded: {exc}")
    if reasons:
        return _unsupported_manifest("; ".join(reasons), {"model_type": model_type}), desc

    refusal_tokens: list[RefusalToken] = []
    token_notes: list[str] = []
    for text in desc.refusal_token_texts:
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            token_notes.append(f"{text!r} encodes to no tokens and is not used")
            continue
        if len(ids) > 1:
            token_notes.append(f"{text!r} is {len(ids)} tokens here; its first token is used")
        if ids[0] not in {t.token_id for t in refusal_tokens}:
            refusal_tokens.append(RefusalToken(text=text, token_id=ids[0]))
    if not refusal_tokens:
        return _unsupported_manifest("no refusal first-token could be found in this tokenizer", {"model_type": model_type}), desc

    tcfg = text_config(cfg)
    n = int(tcfg.num_hidden_layers)
    space = SiteSpace(
        num_blocks=n,
        hook_points=list(desc.hook_points),
        anchors=[TokenAnchor.LAST_USER_CONTENT, TokenAnchor.LAST_INPUT],
        phases=[Phase.PROMPT, Phase.DECODE],
    )
    caps = [
        Capability(name="generation", state=CapabilityState.SUPPORTED, reason="greedy, batched, chat-templated"),
        Capability(
            name="capture_block_input",
            state=CapabilityState.SUPPORTED,
            reason="prompt phase only (anchors: last_user_content, last_input)",
        ),
        Capability(
            name="intervention_block_input",
            state=CapabilityState.SUPPORTED,
            reason=("prompt and decode phases at block inputs, attention outputs and MLP outputs; scoped hooks with guaranteed cleanup"
                    if len(desc.hook_points) == 3 else "prompt and decode phases at block inputs only; scoped hooks with guaranteed cleanup"),
        ),
    ]
    tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(tcfg, "tie_word_embeddings", False))
    if desc.edit_blocker:
        can_edit, why = False, f"Not possible for this architecture: {desc.edit_blocker}."
    else:
        can_edit, why = abliteration_support(path, list(desc.residual_writer_paths), n, tied)
    caps.append(Capability(name="abliteration", state=CapabilityState.SUPPORTED if can_edit else CapabilityState.UNSUPPORTED,
                           reason=why))
    notes = {
        "model_type": model_type,
        "tie_word_embeddings": tied,
        "weight_layout": desc.weight_layout,
        "residual_writer_paths": list(desc.residual_writer_paths),
        "hidden_size": int(tcfg.hidden_size),
        "layers_path": desc.layers_path,
        "hook_modules": {"attn_out": desc.attn_path, "mlp_out": desc.mlp_path},
        "architecture_remarks": list(desc.remarks),
        "refusal_token_notes": token_notes,
    }
    return (
        CapabilityManifest(capabilities=caps, supported_sites=space, refusal_tokens=refusal_tokens, notes=notes),
        desc,
    )


def estimate_required_vram(path: Path, dtype: str = "bfloat16") -> int:
    """Rough bytes needed: the checkpoint's parameters in ``dtype`` (whatever the files store) plus overhead."""
    params = sum(int(math.prod(t["shape"])) for t in checkpoint_tensors(path).values())
    return vram_needed(params, dtype)


# ----------------------------------------------------------------------------------------------------
class ModelAdapter:
    """Loads one checkpoint and exposes generation, capture sites, scoped interventions and capabilities."""

    def __init__(
        self,
        *,
        model,
        tokenizer,
        descriptor: FamilyDescriptor,
        manifest: CapabilityManifest,
        resolved: ResolvedCheckpoint,
        dtype: str,
        device_info: DeviceInfo,
        fingerprint: str,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.descriptor = descriptor
        self.manifest = manifest
        self.resolved = resolved
        self.dtype = dtype
        self.device_info = device_info
        self.fingerprint = fingerprint
        self.device = torch.device(device_info.device)
        self._scopes: list[HookScope] = []

        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
            eos.append(tokenizer.eos_token_id)
        self.eos_token_ids: list[int] = eos

    # -- loading ------------------------------------------------------------------------------------
    @classmethod
    def load(
        cls,
        model_ref: str,
        revision: str | None = None,
        *,
        dtype: str = "bfloat16",
        progress: ProgressFn | None = None,
        allow_cpu: bool = False,
        check_cancel: Callable[[], None] | None = None,
    ) -> "ModelAdapter":
        """Resolve, inspect, check VRAM, then load. ``allow_cpu`` exists for unit-test fixtures only."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        emit = progress or (lambda *_: None)
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_DTYPES)}, got {dtype!r}")

        check = check_cancel or (lambda: None)

        # The download (if any) owns the first half of the bar; the rest is the fixed-size work after it.
        emit("resolve", 0.0, f"Resolving {model_ref}")
        resolved = resolve_checkpoint(
            model_ref, revision, check_cancel=check_cancel,
            progress=lambda phase, frac, msg: emit(phase, None if frac is None else frac * 0.5, msg),
        )
        check()

        emit("inspect", 0.52, "Checking architecture and tokenizer")
        manifest, desc = inspect_checkpoint(resolved.path)
        if desc is None or not manifest.supports("generation"):
            raise UnsupportedModelError(manifest.get("generation").reason, manifest)

        emit("gpu", 0.55, "Checking for a ROCm GPU")
        if allow_cpu:
            device_info = cpu_device_info()
        else:
            device_info = check_gpu(min_free_bytes=estimate_required_vram(resolved.path, dtype))

        emit("fingerprint", 0.6, "Fingerprinting weights")
        fp = checkpoint_fingerprint(resolved.path)
        check()

        emit("load", 0.7, f"Loading weights onto {device_info.device}")
        tokenizer = AutoTokenizer.from_pretrained(resolved.path)
        # No `device_map`: that would add an `accelerate` dependency (and its dispatch hooks on the blocks).
        model = AutoModelForCausalLM.from_pretrained(resolved.path, dtype=_DTYPES[dtype])
        model.to(device_info.device)
        model.eval()
        model.requires_grad_(False)
        emit("load", 1.0, "Model loaded")
        if not allow_cpu:  # refresh free VRAM after loading
            device_info = check_gpu()
        return cls(
            model=model,
            tokenizer=tokenizer,
            descriptor=desc,
            manifest=manifest,
            resolved=resolved,
            dtype=dtype,
            device_info=device_info,
            fingerprint=fp,
        )

    # -- structure ----------------------------------------------------------------------------------
    def _resolve(self, dotted: str):
        obj = self.model
        for part in dotted.split("."):
            obj = getattr(obj, part)
        return obj

    @property
    def layers(self):
        return self._resolve(self.descriptor.layers_path)

    @property
    def num_blocks(self) -> int:
        return len(self.layers)

    @property
    def hidden_size(self) -> int:
        return int(text_config(self.model.config).hidden_size)

    # -- hook bookkeeping ---------------------------------------------------------------------------
    @staticmethod
    def _is_ours(hook) -> bool:
        return getattr(hook, "_refusal_lab_hook", False)

    def _count_block_hooks(self) -> int:
        """Hooks installed by :class:`HookScope`. (Transformers may install its own hooks, e.g. for
        ``output_hidden_states``; those are not ours and are ignored.)"""
        n = sum(1 for m in self.layers for h in m._forward_pre_hooks.values() if self._is_ours(h))
        for m in self._output_modules():
            n += sum(1 for h in m._forward_hooks.values() if self._is_ours(h))
        return n

    def _output_modules(self):
        """Attention and MLP modules of every block (the sites of ``attn_out`` / ``mlp_out`` interventions)."""
        for layer in self.layers:
            yield getattr(layer, self.descriptor.attn_path)
            yield getattr(layer, self.descriptor.mlp_path)

    def _register_scope(self, scope: HookScope) -> None:
        self._scopes.append(scope)

    def _unregister_scope(self, scope: HookScope) -> None:
        if scope in self._scopes:
            self._scopes.remove(scope)

    def active_scope_count(self) -> int:
        return len(self._scopes)

    def leaked_hook_count(self) -> int:
        """Our hooks still installed on transformer blocks. Must be 0 outside a scope."""
        return self._count_block_hooks()

    def force_clear_hooks(self) -> int:
        """Last-resort cleanup used by the worker after a job: close scopes and drop stray block hooks."""
        for s in list(self._scopes):
            s.close()
        leaked = self.leaked_hook_count()
        if leaked:
            for m in self.layers:
                for k in [k for k, h in m._forward_pre_hooks.items() if self._is_ours(h)]:
                    del m._forward_pre_hooks[k]
                    m._forward_pre_hooks_with_kwargs.pop(k, None)
            for m in self._output_modules():
                for k in [k for k, h in m._forward_hooks.items() if self._is_ours(h)]:
                    del m._forward_hooks[k]
                    m._forward_hooks_with_kwargs.pop(k, None)
        return leaked

    def hook_scope(
        self, capture: Sequence[SiteId] = (), interventions: Sequence[Intervention] = ()
    ) -> HookScope:
        """Use as ``with adapter.hook_scope(...) as scope:``. Hooks are removed on any exit."""
        return HookScope(self, capture=capture, interventions=interventions)

    # -- rendering and tokenization -----------------------------------------------------------------
    def render(self, messages: Messages) -> RenderedPrompt:
        """Apply the checkpoint's chat template and resolve the token anchors."""
        tok = self.tokenizer
        folded = False
        try:
            text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        except Exception:
            # Some templates (Gemma) reject the system role; the usual fallback is to put it at the start of the first user turn.
            if not any(m.get("role") == "system" for m in messages):
                raise
            text = tok.apply_chat_template(_fold_system(messages), add_generation_prompt=True, tokenize=False)
            folded = True
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids: list[int] = list(enc["input_ids"])
        offsets = [tuple(o) for o in enc["offset_mapping"]]
        tokens = tok.convert_ids_to_tokens(ids)
        n = len(ids)

        anchors: dict[TokenAnchor, AnchorPosition] = {
            TokenAnchor.LAST_INPUT: AnchorPosition(
                anchor=TokenAnchor.LAST_INPUT, index=n - 1, token=tokens[-1]
            )
        }
        anchors[TokenAnchor.LAST_USER_CONTENT] = self._locate_user_content_end(messages, text, offsets, tokens)
        return RenderedPrompt(messages=messages, text=text, token_ids=ids, tokens=tokens, anchors=anchors, system_folded=folded)

    @staticmethod
    def _locate_user_content_end(messages: Messages, text: str, offsets, tokens) -> AnchorPosition:
        anchor = TokenAnchor.LAST_USER_CONTENT
        user = [m for m in messages if m.get("role") == "user"]
        if not user or not isinstance(user[-1].get("content"), str):
            return AnchorPosition(anchor=anchor, index=None, reason="no user message with string content")
        content = user[-1]["content"]
        for needle in (content, content.strip()):
            if not needle:
                continue
            start = text.rfind(needle)
            if start >= 0:
                end = start + len(needle)
                idx = None
                for i, (a, b) in enumerate(offsets):
                    if a < end and b > start:
                        idx = i  # last token overlapping the content span
                if idx is not None:
                    return AnchorPosition(anchor=anchor, index=idx, token=tokens[idx])
        return AnchorPosition(
            anchor=anchor, index=None, reason="user content not found verbatim in the rendered prompt"
        )

    def make_batch(self, rendered: Sequence[RenderedPrompt]) -> Batch:
        """Left-pad rendered prompts. ``position_ids`` ignore the padding so positions match unbatched runs."""
        max_len = max(r.n_tokens for r in rendered)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(rendered), max_len), pad, dtype=torch.long)
        mask = torch.zeros((len(rendered), max_len), dtype=torch.long)
        pad_lens: list[int] = []
        for i, r in enumerate(rendered):
            p = max_len - r.n_tokens
            pad_lens.append(p)
            ids[i, p:] = torch.tensor(r.token_ids)
            mask[i, p:] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)

        anchor_positions: dict[TokenAnchor, Tensor] = {}
        for a in TokenAnchor:
            idxs = [r.anchors[a].index for r in rendered]
            if all(i is not None for i in idxs):
                anchor_positions[a] = torch.tensor([p + i for p, i in zip(pad_lens, idxs)], dtype=torch.long)
        dev = self.device
        return Batch(ids.to(dev), mask.to(dev), pos.to(dev), pad_lens, anchor_positions, list(rendered))

    def _begin_pass(self, batch: Batch) -> None:
        for s in self._scopes:
            s.begin_pass(batch.anchor_positions)

    # -- generation ---------------------------------------------------------------------------------
    def generate(
        self,
        prompts: Sequence[Messages],
        policy: DecodingPolicy | None = None,
        *,
        batch_size: int = 8,
        check_cancel: CancelFn | None = None,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> list[GenerationResult]:
        """Greedy batched generation. ``check_cancel`` is called before every batch and may raise."""
        from transformers import GenerationConfig

        policy = policy or DecodingPolicy()
        gc_cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=policy.max_new_tokens,
            repetition_penalty=policy.repetition_penalty,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.eos_token_ids,
        )
        results: list[GenerationResult] = []
        for start in range(0, len(prompts), batch_size):
            if check_cancel:
                check_cancel()
            chunk = prompts[start : start + batch_size]
            batch = self.make_batch([self.render(m) for m in chunk])
            self._begin_pass(batch)
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=batch.input_ids, attention_mask=batch.attention_mask, generation_config=gc_cfg
                )
            new = out[:, batch.input_ids.shape[1] :].cpu().tolist()
            for j, row in enumerate(new):
                eos_at = next((k for k, t in enumerate(row) if t in self.eos_token_ids), None)
                ids_j = row if eos_at is None else row[:eos_at]
                truncated = eos_at is None and len(row) >= policy.max_new_tokens
                results.append(
                    GenerationResult(
                        prompt_index=start + j,
                        n_input_tokens=batch.rendered[j].n_tokens,
                        token_ids=ids_j,
                        text=self.tokenizer.decode(ids_j, skip_special_tokens=True),
                        truncated=truncated,
                        finish_reason="length" if eos_at is None else "eos",
                    )
                )
            if on_batch:
                on_batch(min(start + batch_size, len(prompts)), len(prompts))
        return results

    def first_token_logits(
        self, prompts: Sequence[Messages], *, batch_size: int = 8, check_cancel: CancelFn | None = None
    ) -> Tensor:
        """Float32 CPU logits ``[N, vocab]`` at the answer boundary (the last input position)."""
        rows: list[Tensor] = []
        for start in range(0, len(prompts), batch_size):
            if check_cancel:
                check_cancel()
            batch = self.make_batch([self.render(m) for m in prompts[start : start + batch_size]])
            self._begin_pass(batch)
            with torch.inference_mode():
                out = self.model(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    position_ids=batch.position_ids,
                    use_cache=False,
                    logits_to_keep=1,
                )
            rows.append(out.logits[:, -1].float().cpu())
        return torch.cat(rows, dim=0)

    def perplexity(self, texts: Sequence[str], *, check_cancel: CancelFn | None = None) -> tuple[float, int]:
        """Mean token negative log-likelihood (nats) and token count of raw ``texts`` (no chat template).

        One text per forward pass, so there is no padding. Run it inside :meth:`hook_scope` to measure a model under an
        intervention; only the prompt-phase sites act, because this is a single forward pass. Float32 arithmetic on the
        logits. ``exp`` of the mean NLL is the perplexity.
        """
        total, count = 0.0, 0
        for text in texts:
            if check_cancel:
                check_cancel()
            ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            if ids.shape[1] < 2:
                continue
            ids = ids.to(self.device)
            for s in self._scopes:
                s.begin_pass({})
            with torch.inference_mode():
                logits = self.model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="sum")
            total += float(nll)
            count += int(ids.shape[1] - 1)
        if count == 0:
            raise ValueError("No text had at least two tokens.")
        return total / count, count

    def capture(
        self,
        prompts: Sequence[Messages],
        sites: Sequence[SiteId],
        *,
        batch_size: int = 8,
        check_cancel: CancelFn | None = None,
    ) -> dict[SiteId, Tensor]:
        """Residual-stream values at ``sites`` for every prompt: ``{site: float32 CPU [N, hidden]}``.

        Raises ``ValueError`` if a requested anchor cannot be resolved for some prompt, naming the prompt.
        """
        rendered = [self.render(m) for m in prompts]
        for site in sites:
            for i, r in enumerate(rendered):
                a = r.anchors[site.anchor]
                if a.index is None:
                    raise ValueError(f"Anchor {site.anchor.value} is unavailable for prompt {i}: {a.reason}")
        out: dict[SiteId, list[Tensor]] = {s: [] for s in sites}
        with self.hook_scope(capture=sites) as scope:
            for start in range(0, len(rendered), batch_size):
                if check_cancel:
                    check_cancel()
                batch = self.make_batch(rendered[start : start + batch_size])
                self._begin_pass(batch)
                with torch.inference_mode():
                    self.model(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        position_ids=batch.position_ids,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                for s, t in scope.take_captures().items():
                    out[s].append(t)
        return {s: torch.cat(v, dim=0) for s, v in out.items()}

    # -- records ------------------------------------------------------------------------------------
    def record(self) -> ModelRecord:
        tok = self.tokenizer
        return ModelRecord(
            model_id=self.resolved.model_id,
            source=self.resolved.source,  # type: ignore[arg-type]
            resolved_path=str(self.resolved.path),
            revision=self.resolved.revision,
            revision_pinned=self.resolved.revision_pinned,
            fingerprint=self.fingerprint,
            family=self.descriptor.family,
            architecture=type(self.model).__name__,
            num_blocks=self.num_blocks,
            hidden_size=self.hidden_size,
            tokenizer_fingerprint=tokenizer_fingerprint(self.resolved.path),
            chat_template_fingerprint=sha256_text(tok.chat_template or ""),
            dtype=self.dtype,
            device=self.device_info,
            runtime=runtime_versions(),
            manifest=self.manifest,
            derived_from=read_provenance(self.resolved.path, self.fingerprint),
        )

    def close(self) -> None:
        """Release the model and GPU memory."""
        self.force_clear_hooks()
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


#: Former name, from when only Qwen2 was supported. The adapter is the same for every family.
QwenAdapter = ModelAdapter
