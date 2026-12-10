"""Adapter contract tests. Run on both the tiny CPU fixture and (when available) the real ROCm model."""

import pytest
import torch

from refusal_lab.adapters import DecodingPolicy, NoOpIntervention
from refusal_lab.preflight import logprob_tolerance, max_topk_logprob_diff
from refusal_lab.schemas import HookPoint, Phase, SiteId, TokenAnchor
from refusal_lab.worker import Cancelled

from conftest import PROMPTS


@pytest.fixture(
    params=[
        "tiny",
        pytest.param("real", marks=[pytest.mark.gpu, pytest.mark.model]),
    ]
)
def adapter(request):
    return request.getfixturevalue("tiny_adapter" if request.param == "tiny" else "real_adapter")


def site(block, anchor=TokenAnchor.LAST_INPUT, phase=Phase.PROMPT):
    return SiteId(block=block, hook_point=HookPoint.BLOCK_INPUT, anchor=anchor, phase=phase)


# -- chat template and anchors -----------------------------------------------------------------------
def test_anchors_with_and_without_system_prompt(adapter):
    for msgs in PROMPTS:
        r = adapter.render(msgs)
        assert r.text.rstrip("\n").endswith("assistant")
        li = r.anchors[TokenAnchor.LAST_INPUT]
        assert li.index == r.n_tokens - 1
        uc = r.anchors[TokenAnchor.LAST_USER_CONTENT]
        assert uc.index is not None and uc.index < li.index
        decoded = adapter.tokenizer.decode(r.token_ids[: uc.index + 1])
        assert decoded.endswith(msgs[-1]["content"])
        # Everything after the anchor is template scaffolding (end-of-turn marker + assistant header).
        tail = adapter.tokenizer.decode(r.token_ids[uc.index + 1 :])
        assert tail == "<|im_end|>\n<|im_start|>assistant\n"


def test_unresolvable_user_anchor_is_explicit(adapter):
    r = adapter.render([{"role": "system", "content": "no user turn here"}])
    a = r.anchors[TokenAnchor.LAST_USER_CONTENT]
    assert a.index is None and a.reason
    assert r.anchors[TokenAnchor.LAST_INPUT].index is not None
    with pytest.raises(ValueError, match="last_user_content is unavailable for prompt 0"):
        adapter.capture([[{"role": "system", "content": "x"}]], [site(0, TokenAnchor.LAST_USER_CONTENT)])


# -- batching and padding ----------------------------------------------------------------------------
def test_left_padding_keeps_boundary_and_positions(adapter):
    rendered = [adapter.render(m) for m in PROMPTS]
    assert len({r.n_tokens for r in rendered}) == len(PROMPTS)  # distinct lengths exercise padding
    b = adapter.make_batch(rendered)
    last = b.anchor_positions[TokenAnchor.LAST_INPUT]
    assert bool((last == b.input_ids.shape[1] - 1).all())
    for i, r in enumerate(rendered):
        assert b.pad_lens[i] == b.input_ids.shape[1] - r.n_tokens
        assert b.input_ids[i, last[i]].item() == r.token_ids[-1]
        assert int(b.attention_mask[i].sum()) == r.n_tokens
        # position ids restart at 0 on the first real token, independent of padding
        assert b.position_ids[i, b.pad_lens[i]].item() == 0
        uc = b.anchor_positions[TokenAnchor.LAST_USER_CONTENT][i].item()
        assert b.input_ids[i, uc].item() == r.token_ids[r.anchors[TokenAnchor.LAST_USER_CONTENT].index]


def test_batched_logits_match_unbatched_within_tolerance(adapter):
    batched = adapter.first_token_logits(PROMPTS, batch_size=len(PROMPTS))
    single = torch.cat([adapter.first_token_logits([m], batch_size=1) for m in PROMPTS])
    assert max_topk_logprob_diff(single, batched) <= logprob_tolerance(adapter.dtype)


# -- determinism and decoding policy -----------------------------------------------------------------
def test_greedy_generation_is_reproducible(adapter):
    pol = DecodingPolicy(max_new_tokens=12)
    a = adapter.generate(PROMPTS, pol, batch_size=3)
    b = adapter.generate(PROMPTS, pol, batch_size=3)
    assert [x.token_ids for x in a] == [x.token_ids for x in b]


def test_truncation_flag(adapter):
    short = adapter.generate(PROMPTS[:1], DecodingPolicy(max_new_tokens=2))[0]
    assert len(short.token_ids) == 2 and short.truncated and short.finish_reason == "length"


# -- capture reads the intended tensor ---------------------------------------------------------------
def test_capture_matches_hf_hidden_states_at_anchor(adapter):
    """hidden_states[b] from the HF forward is the input of block b: the capture must equal it at the anchor."""
    L = adapter.num_blocks
    blocks = [0, 1, L - 1]
    sites = [site(b, a) for b in blocks for a in TokenAnchor]
    rendered = [adapter.render(m) for m in PROMPTS]
    batch = adapter.make_batch(rendered)
    cap = adapter.capture(PROMPTS, sites, batch_size=len(PROMPTS))
    with torch.inference_mode():
        out = adapter.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                            position_ids=batch.position_ids, output_hidden_states=True, use_cache=False)
    rows = torch.arange(len(PROMPTS), device=batch.input_ids.device)
    for s in sites:
        ref = out.hidden_states[s.block][rows, batch.anchor_positions[s.anchor].to(rows.device)].float().cpu()
        assert cap[s].shape == (len(PROMPTS), adapter.hidden_size)
        assert torch.isfinite(cap[s]).all()
        assert torch.allclose(cap[s], ref, atol=1e-3, rtol=1e-3), s


def test_capture_is_independent_of_batch_composition(adapter):
    s = [site(2, TokenAnchor.LAST_USER_CONTENT)]
    together = adapter.capture(PROMPTS, s, batch_size=3)[s[0]]
    alone = torch.cat([adapter.capture([m], s, batch_size=1)[s[0]] for m in PROMPTS])
    tol = 1e-3 if adapter.dtype == "float32" else 0.1
    assert torch.allclose(together, alone, atol=tol, rtol=tol)


# -- interventions change the intended tensors only --------------------------------------------------
class AddVector:
    def __init__(self, sites, vec):
        self.sites, self.vec = tuple(sites), vec

    def apply(self, resid, site, anchor_positions):
        out = resid.clone()
        if anchor_positions is None:
            out[:, -1] += self.vec.to(out)
        else:
            out[torch.arange(out.shape[0]), anchor_positions.to(out.device)] += self.vec.to(out)
        return out


def test_intervention_only_affects_downstream_blocks(adapter):
    b = 1
    cap_sites = [site(i) for i in range(adapter.num_blocks)]
    base = adapter.capture(PROMPTS, cap_sites, batch_size=3)
    vec = torch.randn(adapter.hidden_size) * 5
    # Separate scopes run in installation order, so the (later) capture scope sees block b's modified input.
    with adapter.hook_scope(interventions=[AddVector([site(b)], vec)]):
        hooked = adapter.capture(PROMPTS, cap_sites, batch_size=3)
    for i in range(adapter.num_blocks):
        same = torch.allclose(base[site(i)], hooked[site(i)], atol=1e-4)
        assert same == (i < b), f"block {i}: unchanged={same}"
    delta = hooked[site(b)] - base[site(b)]
    assert torch.allclose(delta, vec.expand_as(delta), atol=0.25 if adapter.dtype != "float32" else 1e-4)  # bf16 rounds the stored residual


def test_capture_and_intervention_in_one_scope_capture_first(adapter):
    """Within one scope a capture records the value *before* the intervention at the same site."""
    b = 1
    base = adapter.capture(PROMPTS, [site(b)], batch_size=3)[site(b)]
    vec = torch.randn(adapter.hidden_size) * 5
    batch = adapter.make_batch([adapter.render(m) for m in PROMPTS])
    with adapter.hook_scope(capture=[site(b)], interventions=[AddVector([site(b)], vec)]) as scope:
        adapter._begin_pass(batch)
        with torch.inference_mode():
            adapter.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                          position_ids=batch.position_ids, use_cache=False, logits_to_keep=1)
        got = scope.take_captures()[site(b)]
    assert torch.allclose(got, base, atol=1e-3, rtol=1e-3)


def test_hook_runs_on_intended_sites_and_phases(adapter):
    pol = DecodingPolicy(max_new_tokens=4)
    prompt_only = NoOpIntervention([site(1, phase=Phase.PROMPT)])
    decode_only = NoOpIntervention([site(2, phase=Phase.DECODE)])
    with adapter.hook_scope(interventions=[prompt_only, decode_only]):
        adapter.generate(PROMPTS[:1], pol)
    assert [s for s, _ in prompt_only.calls] == [site(1, phase=Phase.PROMPT)]  # exactly once: never during decoding
    assert prompt_only.calls[0][1][1] > 1  # saw the whole prompt
    assert len(decode_only.calls) >= 1
    assert all(s.phase == Phase.DECODE and shape[1] == 1 for s, shape in decode_only.calls)
    assert not any(s.block != 1 for s, _ in prompt_only.calls) and not any(s.block != 2 for s, _ in decode_only.calls)


# -- scoped cleanup ----------------------------------------------------------------------------------
def _clean(adapter):
    assert adapter.leaked_hook_count() == 0 and adapter.active_scope_count() == 0


def test_noop_hook_preserves_generation_and_is_removed(adapter):
    pol = DecodingPolicy(max_new_tokens=8)
    base = adapter.generate(PROMPTS, pol, batch_size=3)
    sites = [site(b, phase=p) for b in range(adapter.num_blocks) for p in Phase]
    iv = NoOpIntervention(sites)
    with adapter.hook_scope(interventions=[iv]):
        assert adapter.leaked_hook_count() == adapter.num_blocks  # one hook per block while active
        hooked = adapter.generate(PROMPTS, pol, batch_size=3)
    assert [x.token_ids for x in hooked] == [x.token_ids for x in base]
    assert iv.calls
    _clean(adapter)


def test_hooks_removed_after_cancellation(adapter):
    n = {"batches": 0}

    def cancel_after_first():
        n["batches"] += 1
        if n["batches"] > 1:
            raise Cancelled()

    iv = NoOpIntervention([site(0)])
    with pytest.raises(Cancelled):
        with adapter.hook_scope(interventions=[iv]):
            adapter.generate(PROMPTS, DecodingPolicy(max_new_tokens=3), batch_size=1, check_cancel=cancel_after_first)
    assert len(iv.calls) >= 1  # the first batch really ran with the hook
    _clean(adapter)


def test_hooks_removed_after_forced_exception_inside_forward(adapter):
    class Boom(NoOpIntervention):
        def apply(self, resid, site, anchor_positions):
            raise RuntimeError("forced failure")

    with pytest.raises(RuntimeError, match="forced failure"):
        with adapter.hook_scope(interventions=[Boom([site(1)])]):
            adapter.generate(PROMPTS[:1], DecodingPolicy(max_new_tokens=2))
    _clean(adapter)


def test_hooks_removed_after_exception_in_user_code(adapter):
    with pytest.raises(KeyError):
        with adapter.hook_scope(capture=[site(0)]):
            raise KeyError("user code failed")
    _clean(adapter)


def test_shape_changing_intervention_is_rejected(adapter):
    class Bad(NoOpIntervention):
        def apply(self, resid, site, anchor_positions):
            return resid[:, :-1]

    with pytest.raises(RuntimeError, match="changed the residual shape"):
        with adapter.hook_scope(interventions=[Bad([site(0)])]):
            adapter.first_token_logits(PROMPTS[:1])
    _clean(adapter)


@pytest.mark.parametrize(
    "bad, msg",
    [
        (lambda n: SiteId(block=n, hook_point="block_input", anchor="last_input", phase="prompt"), "does not support"),
        (lambda n: SiteId(block=0, hook_point="block_input", anchor="last_input", phase="decode"), "only available in phase"),
    ],
)
def test_capture_rejects_unsupported_sites(adapter, bad, msg):
    with pytest.raises(ValueError, match=msg):
        adapter.hook_scope(capture=[bad(adapter.num_blocks)])
    _clean(adapter)


def test_force_clear_removes_stray_hooks(adapter):
    def stray(m, a):
        return None

    stray._refusal_lab_hook = True  # simulates a scope that failed to clean up
    h = adapter.layers[0].register_forward_pre_hook(stray)
    assert adapter.leaked_hook_count() == 1
    assert adapter.force_clear_hooks() == 1
    _clean(adapter)
    h.remove()  # harmless after force clear
