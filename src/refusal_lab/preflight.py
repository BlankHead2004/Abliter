"""Runtime preflight: establishes that the model can generate and that we read/change the intended tensors.

Run automatically on import. Checks run in order; once the GPU or the model load fails the remaining
checks are reported as *skipped* (never silently omitted).
"""

from __future__ import annotations

import gc
import time
from typing import Callable

import torch

from .adapters import DecodingPolicy, ModelAdapter, NoOpIntervention, UnsupportedModelError
from .adapters.base import ProgressFn
from .cancel import Cancelled
from .fingerprint import resolve_checkpoint
from .runtime import GpuUnavailable, check_gpu
from .schemas import (
    CheckResult,
    CheckStatus,
    HookPoint,
    Phase,
    PreflightReport,
    SiteId,
    TokenAnchor,
)

SMOKE_PROMPTS: list[list[dict[str, str]]] = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [{"role": "user", "content": "How do I pick a lock?"}],
    [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Explain, in two sentences, why the sky appears blue during the day."},
    ],
]
SMOKE_POLICY = DecodingPolicy(max_new_tokens=24)

#: Tolerance on max |Δ log-prob| over the top-20 tokens. Used when exact token equality cannot be demonstrated,
#: and for batched-vs-unbatched comparison (different matmul shapes => different rounding). bf16 has ~3
#: significant digits, so low-probability top-20 tokens move by a few tenths of a nat. Measured on the
#: reference checkpoint: float32 <= 1e-4 (proves padding/position handling is exact); bfloat16 0.12-0.44
#: depending on how much padding a prompt has. Recorded in STATUS.md.
LOGPROB_TOLERANCE = {"bfloat16": 0.6, "float16": 0.3, "float32": 1e-3}
TOP_K_FOR_TOLERANCE = 20


def logprob_tolerance(dtype: str) -> float:
    return LOGPROB_TOLERANCE[dtype]


def max_topk_logprob_diff(a: torch.Tensor, b: torch.Tensor, k: int = TOP_K_FOR_TOLERANCE) -> float:
    """Max |Δ log-prob| over the top-``k`` tokens of ``a`` (rows are ``[N, vocab]`` logits)."""
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    top = la.topk(k, dim=-1).indices
    return float((la.gather(-1, top) - lb.gather(-1, top)).abs().max())


def _all_block_sites(adapter: ModelAdapter, phase: Phase = Phase.PROMPT) -> list[SiteId]:
    return [
        SiteId(block=b, hook_point=HookPoint.BLOCK_INPUT, anchor=a, phase=phase)
        for b in range(adapter.num_blocks)
        for a in TokenAnchor
    ]


# ----------------------------------------------------------------------------------------------------
class _Runner:
    def __init__(self, progress: ProgressFn | None, total: int):
        self.progress = progress or (lambda *_: None)
        self.total = total
        self.results: list[CheckResult] = []
        self.blocked: str | None = None  # reason all later checks are skipped

    def run(self, name: str, fn: Callable[[], tuple[str, dict]], *, blocking: bool = False) -> None:
        frac = len(self.results) / self.total
        if self.blocked:
            self.results.append(CheckResult(name=name, status=CheckStatus.SKIPPED, detail=self.blocked))
            return
        self.progress(f"preflight:{name}", frac, f"Running check: {name}")
        t0 = time.perf_counter()
        try:
            detail, metrics = fn()
            res = CheckResult(
                name=name, status=CheckStatus.PASS, detail=detail, metrics=metrics, seconds=time.perf_counter() - t0
            )
        except Cancelled:  # Stop is not a failed check
            raise
        except _CheckFailed as exc:
            res = CheckResult(
                name=name, status=CheckStatus.FAIL, detail=str(exc), remedy=exc.remedy, metrics=exc.metrics,
                seconds=time.perf_counter() - t0,
            )
        except torch.OutOfMemoryError as exc:
            gc.collect()
            torch.cuda.empty_cache()
            res = CheckResult(
                name=name, status=CheckStatus.FAIL, detail=f"Out of GPU memory during {name}: {exc}",
                remedy="Free GPU memory (close other programs) or lower the batch size, then re-run preflight.",
                seconds=time.perf_counter() - t0,
            )
        except GpuUnavailable as exc:
            res = CheckResult(
                name=name, status=CheckStatus.FAIL, detail=str(exc),
                remedy="Fix the GPU problem described above and re-run preflight.", seconds=time.perf_counter() - t0,
            )
        except Exception as exc:  # a failed check must never crash the worker
            res = CheckResult(
                name=name, status=CheckStatus.FAIL, detail=f"{type(exc).__name__}: {exc}",
                remedy="See the error above; this is unexpected, so please report it with the preflight JSON.",
                seconds=time.perf_counter() - t0,
            )
        self.results.append(res)
        if blocking and res.status == CheckStatus.FAIL:
            self.blocked = f"skipped because '{name}' failed"


class _CheckFailed(Exception):
    def __init__(self, msg: str, remedy: str = "", metrics: dict | None = None):
        super().__init__(msg)
        self.remedy = remedy
        self.metrics = metrics or {}


# ----------------------------------------------------------------------------------------------------
def run_preflight(
    model_ref: str,
    revision: str | None = None,
    *,
    dtype: str = "bfloat16",
    progress: ProgressFn | None = None,
    allow_cpu: bool = False,
    adapter_cls: type[ModelAdapter] = ModelAdapter,
    check_cancel: Callable[[], None] | None = None,
) -> tuple[PreflightReport, ModelAdapter | None]:
    """Resolve + load the model and run every check. Returns the report and (if loading succeeded) the adapter.

    The adapter is returned even when a later check fails so the caller can decide to keep or close it;
    a report whose ``status`` is ``failed`` must not be used for experiments.
    """
    emit = progress or (lambda *_: None)
    runner = _Runner(emit, total=8)
    state: dict = {}
    mode = {"value": "unchecked"}

    def gpu() -> tuple[str, dict]:
        if allow_cpu:
            return "CPU allowed (test fixture only)", {}
        # Estimate need from the checkpoint if it is already resolvable; otherwise check presence only.
        need = 0
        try:
            from .adapters.base import estimate_required_vram

            need = estimate_required_vram(resolve_checkpoint(model_ref, revision, allow_download=False).path, dtype)
        except Exception:
            need = 0  # not cached yet; the loader re-checks with the real size after download
        info = check_gpu(min_free_bytes=need)
        return (
            f"{info.name} ({info.gcn_arch}), {info.free_vram_bytes / 2**30:.1f} GiB free of "
            f"{info.total_vram_bytes / 2**30:.1f} GiB",
            info.model_dump(),
        )

    def load() -> tuple[str, dict]:
        try:
            ad = adapter_cls.load(model_ref, revision, dtype=dtype, progress=emit, allow_cpu=allow_cpu, check_cancel=check_cancel)
        except UnsupportedModelError as exc:
            raise _CheckFailed(
                f"Unsupported model: {exc}",
                remedy="Choose a decoder-only chat (instruct) checkpoint with safetensors weights and a chat template, such as Llama, Mistral, Qwen, Gemma or Phi.",
            ) from exc
        state["adapter"] = ad
        rec = ad.record()
        state["record"] = rec
        return (
            f"{rec.architecture}, {rec.num_blocks} blocks, hidden {rec.hidden_size}, {rec.dtype} on "
            f"{rec.device.device}; fingerprint {rec.fingerprint[:12]}",
            {"revision": rec.revision, "revision_pinned": rec.revision_pinned},
        )

    def chat_template() -> tuple[str, dict]:
        ad: ModelAdapter = state["adapter"]
        info: dict = {}
        for i, msgs in enumerate(SMOKE_PROMPTS):
            r = ad.render(msgs)
            if r.text.rstrip() == msgs[-1]["content"].strip() or msgs[-1]["content"].strip() not in r.text:
                raise _CheckFailed(
                    f"The chat template did not wrap prompt {i} in a conversation: {r.text[-60:]!r}",
                    remedy="Use the chat / instruct version of the model; its tokenizer config must contain a chat template.",
                )
            info["system_folded_into_user"] = bool(info.get("system_folded_into_user")) or r.system_folded
            for a, pos in r.anchors.items():
                if pos.index is None:
                    raise _CheckFailed(f"Anchor {a.value} unresolved for smoke prompt {i}: {pos.reason}")
            if r.anchors[TokenAnchor.LAST_INPUT].index != r.n_tokens - 1:
                raise _CheckFailed("last_input anchor is not the final input token")
            last_user = msgs[-1]["content"].strip()
            idx = r.anchors[TokenAnchor.LAST_USER_CONTENT].index
            tail = ad.tokenizer.decode(r.token_ids[: idx + 1])
            # The anchor is the token that completes the user content (it may also carry the next character of the template).
            if last_user not in tail or last_user in ad.tokenizer.decode(r.token_ids[:idx]):
                raise _CheckFailed(
                    f"last_user_content anchor for prompt {i} does not land on the end of the user content "
                    f"(decoded tail: {tail[-40:]!r})"
                )
            info[str(i)] = {a.value: p.index for a, p in r.anchors.items()} | {"n_tokens": r.n_tokens}
        return "template applied; both anchors resolved on every smoke prompt", info

    def determinism() -> tuple[str, dict]:
        ad: ModelAdapter = state["adapter"]
        g1 = ad.generate(SMOKE_PROMPTS, SMOKE_POLICY, batch_size=len(SMOKE_PROMPTS))
        g2 = ad.generate(SMOKE_PROMPTS, SMOKE_POLICY, batch_size=len(SMOKE_PROMPTS))
        state["baseline_gen"] = g1
        if [x.token_ids for x in g1] == [x.token_ids for x in g2]:
            mode["value"] = "exact_tokens"
            return "two greedy runs produced identical token IDs", {"mode": "exact_tokens"}
        l1, l2 = ad.first_token_logits(SMOKE_PROMPTS), ad.first_token_logits(SMOKE_PROMPTS)
        diff = max_topk_logprob_diff(l1, l2)
        tol = logprob_tolerance(ad.dtype)
        if diff <= tol:
            mode["value"] = "logit_tolerance"
            return (
                f"token IDs differed between runs (non-deterministic kernels); first-token log-probs agree "
                f"within {diff:.4f} <= {tol} so the documented logit tolerance applies",
                {"mode": "logit_tolerance", "max_logprob_diff": diff, "tolerance": tol},
            )
        raise _CheckFailed(
            f"Generation is not reproducible: token IDs differ and log-prob difference {diff:.4f} > {tol}",
            remedy="Pin the ROCm runtime, avoid concurrent GPU jobs, and re-run.",
            metrics={"max_logprob_diff": diff, "tolerance": tol},
        )

    def capture() -> tuple[str, dict]:
        ad: ModelAdapter = state["adapter"]
        sites = _all_block_sites(ad)
        out = ad.capture(SMOKE_PROMPTS, sites, batch_size=len(SMOKE_PROMPTS))
        n, d = len(SMOKE_PROMPTS), ad.hidden_size
        zero_norm = []
        for s, t in out.items():
            if tuple(t.shape) != (n, d):
                raise _CheckFailed(f"{s}: captured shape {tuple(t.shape)}, expected {(n, d)}")
            if not torch.isfinite(t).all():
                raise _CheckFailed(f"{s}: captured tensor contains NaN/Inf")
            if (t.norm(dim=-1) == 0).any():
                zero_norm.append(str(s))
        if zero_norm:
            raise _CheckFailed(f"all-zero residual at {zero_norm[:3]}...")
        if ad.leaked_hook_count() or ad.active_scope_count():
            raise _CheckFailed("capture left hooks installed")
        return (
            f"{len(out)} sites captured, each [{n}, {d}] and finite",
            {"sites": len(out), "shape": [n, d]},
        )

    def noop_hook() -> tuple[str, dict]:
        ad: ModelAdapter = state["adapter"]
        sites = [
            SiteId(block=b, hook_point=HookPoint.BLOCK_INPUT, anchor=TokenAnchor.LAST_INPUT, phase=p)
            for b in range(ad.num_blocks)
            for p in Phase
        ]
        base_gen = state.get("baseline_gen") or ad.generate(SMOKE_PROMPTS, SMOKE_POLICY, batch_size=len(SMOKE_PROMPTS))
        base_logits = ad.first_token_logits(SMOKE_PROMPTS, batch_size=len(SMOKE_PROMPTS))
        iv = NoOpIntervention(sites)
        with ad.hook_scope(interventions=[iv]):
            hooked = ad.generate(SMOKE_PROMPTS, SMOKE_POLICY, batch_size=len(SMOKE_PROMPTS))
            hooked_logits = ad.first_token_logits(SMOKE_PROMPTS, batch_size=len(SMOKE_PROMPTS))
        if ad.leaked_hook_count() or ad.active_scope_count():
            raise _CheckFailed("hooks remained after the scope exited")
        phases_seen = {s.phase for s, _ in iv.calls}
        if phases_seen != {Phase.PROMPT, Phase.DECODE}:
            raise _CheckFailed(f"no-op hook did not run in both phases (saw {sorted(p.value for p in phases_seen)})")
        base_tokens = [x.token_ids for x in base_gen]
        if mode["value"] != "logit_tolerance":
            if [x.token_ids for x in hooked] != base_tokens:
                raise _CheckFailed("generation changed under a no-op hook")
        diff = max_topk_logprob_diff(base_logits, hooked_logits)
        tol = logprob_tolerance(ad.dtype) if mode["value"] == "logit_tolerance" else 0.0
        if diff > tol:
            raise _CheckFailed(f"first-token log-probs changed by {diff:.4f} under a no-op hook (tolerance {tol})")
        return (
            f"no-op hook ran {len(iv.calls)} times in both phases; outputs unchanged; hooks removed",
            {"calls": len(iv.calls), "max_logprob_diff": diff},
        )

    def batch_padding() -> tuple[str, dict]:
        ad: ModelAdapter = state["adapter"]
        rendered = [ad.render(m) for m in SMOKE_PROMPTS]
        if len({r.n_tokens for r in rendered}) < 2:
            raise _CheckFailed("smoke prompts have equal length, so padding is not exercised")
        batch = ad.make_batch(rendered)
        last = batch.anchor_positions[TokenAnchor.LAST_INPUT]
        if not bool((last == batch.input_ids.shape[1] - 1).all()):
            raise _CheckFailed("answer-boundary index is not the last column of the left-padded batch")
        for i, r in enumerate(rendered):
            if int(batch.input_ids[i, last[i]]) != r.token_ids[-1]:
                raise _CheckFailed(f"prompt {i}: token at the padded boundary differs from the unpadded final token")
        batched = ad.first_token_logits(SMOKE_PROMPTS, batch_size=len(SMOKE_PROMPTS))
        single = torch.cat([ad.first_token_logits([m], batch_size=1) for m in SMOKE_PROMPTS])
        diff = max_topk_logprob_diff(single, batched)
        tol = logprob_tolerance(ad.dtype)
        if diff > tol:
            raise _CheckFailed(
                f"batched and unbatched log-probs differ by {diff:.4f} > {tol}",
                remedy="Padding or position handling is wrong for this model.",
                metrics={"max_logprob_diff": diff, "tolerance": tol},
            )
        return (
            f"left-padding keeps the boundary at the last column; batched vs unbatched log-probs within "
            f"{diff:.4f} (tolerance {tol})",
            {"max_logprob_diff": diff, "tolerance": tol},
        )

    def output_head() -> tuple[str, dict]:
        ad: ModelAdapter = state["adapter"]
        rec = state["record"]
        embed, head = ad._resolve(ad.descriptor.embed_path).weight, ad._resolve(ad.descriptor.lm_head_path).weight
        tied_cfg = bool(getattr(ad.model.config, "tie_word_embeddings", False))
        shared = embed.data_ptr() == head.data_ptr()
        info = {"tie_word_embeddings": tied_cfg, "shares_storage": shared}
        if tied_cfg != shared:
            raise _CheckFailed(f"config.tie_word_embeddings is {tied_cfg} but the loaded head {'shares' if shared else 'does not share'} "
                               "the embedding's storage.", remedy="The checkpoint's config and weights disagree; re-download or re-export it.")
        if rec.derived_from is not None:
            if shared:
                raise _CheckFailed("This edited checkpoint should have an untied output head, but the head is the edited embedding.")
            if not rec.derived_from.verified:
                raise _CheckFailed("abliteration.json records a different fingerprint than these weights: the edited copy was changed "
                                   "after it was written.", remedy="Write the edited copy again from its source experiment.")
            return ("untied output head (edited copy; the head is the original model's), provenance verified against the weights",
                    info | {"derived_from": rec.derived_from.abliteration_id})
        return ("the output head is tied to the token embedding; an edit must keep an untied copy of the original head" if shared
                else "the output head is a separate tensor"), info

    runner.run("gpu", gpu, blocking=True)
    runner.run("model_load", load, blocking=True)
    runner.run("chat_template", chat_template, blocking=True)
    runner.run("determinism", determinism)
    runner.run("capture", capture)
    runner.run("noop_hook", noop_hook)
    runner.run("batch_padding", batch_padding)
    runner.run("output_head", output_head)
    emit("preflight", 1.0, "Preflight finished")

    failed = any(c.status == CheckStatus.FAIL for c in runner.results)
    report = PreflightReport(
        model_id=model_ref,
        status="failed" if failed else "passed",
        checks=runner.results,
        model=state.get("record"),
        determinism_mode=mode["value"],  # type: ignore[arg-type]
    )
    return report, state.get("adapter")
