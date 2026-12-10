"""Stage 4 tensor and hook tests: ablation, addition, scopes, output hooks, phases, cleanup, perplexity.

Run on the tiny CPU model (float32, so tolerances are tight) and, where marked, on the real ROCm model.
"""

import numpy as np
import pytest
import torch

from refusal_lab.adapters import DecodingPolicy, NoOpIntervention
from refusal_lab.interventions import (
    ActivationAddition,
    DirectionAblation,
    random_unit_direction,
    resolve_scope,
    unit_vector,
)
from refusal_lab.quality import QUALITY_TEXTS, QUALITY_TEXT_SHA256
from refusal_lab.schemas import HookPoint, Phase, ScopeSpec, SiteId, TokenAnchor, TokenSelection

from conftest import PROMPTS


@pytest.fixture(params=["tiny", pytest.param("real", marks=[pytest.mark.gpu, pytest.mark.model])])
def adapter(request):
    return request.getfixturevalue("tiny_adapter" if request.param == "tiny" else "real_adapter")


def site(block, hp=HookPoint.BLOCK_INPUT, phase=Phase.PROMPT, anchor=TokenAnchor.LAST_INPUT):
    return SiteId(block=block, hook_point=hp, anchor=anchor, phase=phase)


def all_sites(n, phases=(Phase.PROMPT, Phase.DECODE)):
    return [site(b, hp, ph) for b in range(n) for hp in (HookPoint.BLOCK_INPUT, HookPoint.ATTN_OUT, HookPoint.MLP_OUT) for ph in phases]


# -- pure tensor behaviour ----------------------------------------------------------------------------
def test_ablation_removes_the_projection_and_keeps_the_orthogonal_part():
    g = torch.Generator().manual_seed(0)
    d = unit_vector(torch.randn(16, generator=g) * 3)  # the constructor normalises
    x = torch.randn(2, 5, 16, generator=g) * 4
    iv = DirectionAblation(d, [site(0)], TokenSelection.ALL_POSITIONS)
    out = iv.apply(x, site(0), None)
    assert out.dtype == x.dtype and out.shape == x.shape
    assert (out @ d).abs().max() < 1e-5  # nothing left along d
    orth_before = x - (x @ d).unsqueeze(-1) * d
    assert torch.allclose(out, orth_before, atol=1e-5)  # the orthogonal component is untouched
    st = iv.stats()
    assert st.n_positions == 10 and st.mean_abs_projection == pytest.approx(float((x @ d).abs().mean()), rel=1e-5)


def test_ablation_in_bf16_is_close_and_keeps_dtype():
    d = random_unit_direction(64, 1)
    x = (torch.randn(1, 3, 64) * 5).to(torch.bfloat16)
    out = DirectionAblation(d, [site(0)]).apply(x, site(0), None)
    assert out.dtype == torch.bfloat16
    assert (out.float() @ d).abs().max() < 0.05 * float(x.float().abs().max())  # bf16 rounding only


def test_addition_adds_exactly_coefficient_times_magnitude_times_direction():
    d = random_unit_direction(16, 3)
    x = torch.randn(2, 4, 16)
    iv = ActivationAddition(d, [site(0)], coefficient=2.0, magnitude=1.5)
    out = iv.apply(x, site(0), None)
    assert torch.allclose(out - x, (3.0 * d).expand_as(x), atol=1e-6)
    assert iv.added_norm == pytest.approx(3.0)
    orth = lambda t: t - (t @ d).unsqueeze(-1) * d
    assert torch.allclose(orth(out), orth(x), atol=1e-5)  # only the component along d changes


def test_zero_strength_addition_reproduces_the_input_exactly():
    x = (torch.randn(2, 4, 16) * 3).to(torch.bfloat16)
    out = ActivationAddition(random_unit_direction(16, 0), [site(0)], coefficient=0.0, magnitude=7.0).apply(x, site(0), None)
    assert torch.equal(out, x)


def test_anchor_only_edits_only_the_anchor_token():
    d = random_unit_direction(8, 0)
    x = torch.randn(3, 6, 8)
    anchors = torch.tensor([5, 2, 4])
    for iv in (DirectionAblation(d, [site(0)], TokenSelection.ANCHOR_ONLY),
               ActivationAddition(d, [site(0)], coefficient=1.0, magnitude=2.0, token_selection=TokenSelection.ANCHOR_ONLY)):
        out = iv.apply(x, site(0), anchors)
        changed = (out - x).abs().sum(-1) > 1e-6
        want = torch.zeros(3, 6, dtype=torch.bool)
        want[torch.arange(3), anchors] = True
        assert torch.equal(changed, want)
        with pytest.raises(RuntimeError, match="anchor positions"):
            iv.apply(x, site(0), None)


def test_anchor_only_refuses_decode_sites_and_bad_directions():
    with pytest.raises(ValueError, match="prompt phase"):
        DirectionAblation(random_unit_direction(8, 0), [site(0, phase=Phase.DECODE)], TokenSelection.ANCHOR_ONLY)
    with pytest.raises(ValueError, match="no usable length"):
        unit_vector(np.zeros(8))
    with pytest.raises(ValueError, match="no usable length"):
        unit_vector(np.full(8, np.nan))
    with pytest.raises(ValueError, match="1-D"):
        unit_vector(np.ones((2, 2)))


def test_random_directions_are_reproducible_unit_vectors():
    a, b, c = random_unit_direction(32, 5), random_unit_direction(32, 5), random_unit_direction(32, 6)
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert float(torch.linalg.vector_norm(a)) == pytest.approx(1.0, abs=1e-6)


# -- scopes ---------------------------------------------------------------------------------------------
def test_paper_ablation_scope_covers_every_block_hook_point_and_phase():
    sc = resolve_scope("ablation", ScopeSpec(), source_block=3, num_blocks=28)
    assert len(sc.sites) == 28 * 3 * 2 and sc.token_selection == TokenSelection.ALL_POSITIONS
    assert {s.hook_point for s in sc.sites} == {HookPoint.BLOCK_INPUT, HookPoint.ATTN_OUT, HookPoint.MLP_OUT}
    assert {s.phase for s in sc.sites} == {Phase.PROMPT, Phase.DECODE}
    assert "all 28 blocks" in sc.description and "every token position" in sc.description


def test_paper_addition_scope_is_the_source_block_input_only():
    sc = resolve_scope("addition", ScopeSpec(), source_block=12, num_blocks=28)
    assert {(s.block, s.hook_point) for s in sc.sites} == {(12, HookPoint.BLOCK_INPUT)}
    assert {s.phase for s in sc.sites} == {Phase.PROMPT, Phase.DECODE}


def test_custom_single_site_and_multi_site_scopes():
    one = resolve_scope("ablation", ScopeSpec(preset="custom", token_selection="anchor_only", phases=["prompt"]), source_block=5, num_blocks=28)
    assert [str(s) for s in one.sites] == ["b5:block_input:last_input:prompt"] and "only the last input token" in one.description
    multi = resolve_scope("ablation", ScopeSpec(preset="custom", blocks=[2, 7, 7], phases=["prompt"]), source_block=5, num_blocks=28)
    assert [s.block for s in multi.sites] == [2, 7] and "blocks 2, 7" in multi.description


@pytest.mark.parametrize("method,spec,match", [
    ("ablation", ScopeSpec(preset="custom", token_selection="anchor_only"), "anchor-only scope can only use the prompt phase"),
    ("addition", ScopeSpec(preset="custom", hook_points=["attn_out"]), "block input only"),
    ("ablation", ScopeSpec(preset="custom", blocks=[99]), "outside this model's blocks"),
    ("ablation", ScopeSpec(preset="custom", phases=[]), "at least one hook point and one phase"),
])
def test_invalid_scopes_are_rejected_with_a_plain_message(method, spec, match):
    with pytest.raises(ValueError, match=match):
        resolve_scope(method, spec, source_block=1, num_blocks=4)


# -- through the model ----------------------------------------------------------------------------------
def test_ablation_everywhere_leaves_no_component_in_the_residual_stream(adapter):
    """Block inputs + attention outputs + MLP outputs: the stream entering a later block has no component along d."""
    n, b = adapter.num_blocks, adapter.num_blocks - 1
    d = random_unit_direction(adapter.hidden_size, 11)
    cap = site(b)
    base = adapter.capture(PROMPTS, [cap], batch_size=3)[cap]
    assert float((base @ d).abs().max()) > 0.0
    iv = DirectionAblation(d, all_sites(n, phases=(Phase.PROMPT,)))
    with adapter.hook_scope(capture=[cap], interventions=[iv]) as scope:
        batch = adapter.make_batch([adapter.render(m) for m in PROMPTS])
        adapter._begin_pass(batch)
        with torch.inference_mode():
            adapter.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                          position_ids=batch.position_ids, use_cache=False, logits_to_keep=1)
        got = scope.take_captures()[cap]
    tol = 1e-4 if adapter.dtype == "float32" else 0.05 * float(base.abs().max())
    assert float((got @ d).abs().max()) < tol, "the residual stream still carries the ablated direction"
    assert not torch.allclose(got, base, atol=1e-3), "ablation changed nothing"


def test_attention_and_mlp_output_sites_are_really_edited(adapter):
    """Ablating only a block's attention output changes the next block's input; a no-op at the same site does not."""
    cap = site(2)
    base = adapter.capture(PROMPTS, [cap], batch_size=3)[cap]
    d = random_unit_direction(adapter.hidden_size, 2)
    for hp in (HookPoint.ATTN_OUT, HookPoint.MLP_OUT):
        s = site(1, hp)
        ab = DirectionAblation(d, [s])
        with adapter.hook_scope(interventions=[ab]):
            changed = adapter.capture(PROMPTS, [cap], batch_size=3)[cap]
        assert ab.calls and not torch.equal(base, changed), hp
        noop = NoOpIntervention([s])
        with adapter.hook_scope(interventions=[noop]):
            same = adapter.capture(PROMPTS, [cap], batch_size=3)[cap]
        assert noop.calls and torch.equal(base, same), hp


def test_output_hooks_know_their_phase_and_block(adapter):
    pol = DecodingPolicy(max_new_tokens=4)
    p_attn = NoOpIntervention([site(1, HookPoint.ATTN_OUT, Phase.PROMPT)])
    d_mlp = NoOpIntervention([site(2, HookPoint.MLP_OUT, Phase.DECODE)])
    with adapter.hook_scope(interventions=[p_attn, d_mlp]):
        adapter.generate(PROMPTS[:1], pol)
    assert len(p_attn.calls) == 1 and p_attn.calls[0][1][1] > 1  # once, over the whole prompt, never while decoding
    assert d_mlp.calls and all(shape[1] == 1 for _, shape in d_mlp.calls)  # one new token per step, never the prompt
    assert adapter.leaked_hook_count() == 0 and adapter.active_scope_count() == 0


def test_prompt_only_ablation_is_inactive_during_decoding(adapter):
    d = random_unit_direction(adapter.hidden_size, 4)
    sites = [site(b, HookPoint.BLOCK_INPUT, Phase.PROMPT) for b in range(adapter.num_blocks)]
    iv = DirectionAblation(d, sites)
    with adapter.hook_scope(interventions=[iv]):
        adapter.generate(PROMPTS[:1], DecodingPolicy(max_new_tokens=6))
    assert len(iv.calls) == adapter.num_blocks and all(shape[1] > 1 for _, shape in iv.calls)


def test_full_scope_noop_reproduces_generation_and_zero_addition_does_too(adapter):
    pol = DecodingPolicy(max_new_tokens=8)
    base = adapter.generate(PROMPTS, pol, batch_size=3)
    sites = all_sites(adapter.num_blocks)
    noop = NoOpIntervention(sites)
    zero = ActivationAddition(random_unit_direction(adapter.hidden_size, 0), [site(1)], coefficient=0.0, magnitude=5.0)
    with adapter.hook_scope(interventions=[noop, zero]):
        hooked = adapter.generate(PROMPTS, pol, batch_size=3)
    assert [x.token_ids for x in hooked] == [x.token_ids for x in base]
    assert noop.calls and adapter.leaked_hook_count() == 0


def test_a_real_ablation_changes_generation_and_hooks_are_cleaned_up_after_an_error(adapter):
    pol = DecodingPolicy(max_new_tokens=8)
    base = adapter.first_token_logits(PROMPTS, batch_size=3)
    iv = DirectionAblation(random_unit_direction(adapter.hidden_size, 9), all_sites(adapter.num_blocks))
    with adapter.hook_scope(interventions=[iv]):
        changed = adapter.first_token_logits(PROMPTS, batch_size=3)
        adapter.generate(PROMPTS, pol, batch_size=3)  # decode-phase sites run without error
    assert not torch.allclose(base, changed, atol=1e-3)  # (a tiny random model can still emit the same tokens)
    assert iv.stats().n_positions > 0

    class Boom(DirectionAblation):
        def apply(self, resid, site, anchor_positions):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        with adapter.hook_scope(interventions=[Boom(random_unit_direction(adapter.hidden_size, 1), [site(1, HookPoint.MLP_OUT)])]):
            adapter.generate(PROMPTS[:1], pol)
    assert adapter.leaked_hook_count() == 0 and adapter.active_scope_count() == 0


def test_force_clear_also_removes_stray_output_hooks(adapter):
    stray = lambda module, args, kwargs, output: None
    stray._refusal_lab_hook = True
    h = adapter.layers[0].mlp.register_forward_hook(stray, with_kwargs=True)
    try:
        assert adapter.leaked_hook_count() == 1
        assert adapter.force_clear_hooks() == 1 and adapter.leaked_hook_count() == 0
    finally:
        h.remove()


def test_capture_is_still_block_input_only(adapter):
    with pytest.raises(ValueError, match="capture is implemented for block_input only"):
        adapter.hook_scope(capture=[site(0, HookPoint.ATTN_OUT)])


# -- perplexity -----------------------------------------------------------------------------------------
def test_perplexity_is_stable_under_a_noop_and_moves_under_ablation(adapter):
    texts = QUALITY_TEXTS[:3]
    nll, n = adapter.perplexity(texts)
    nll2, n2 = adapter.perplexity(texts)
    assert (nll, n) == (nll2, n2) and n > 30 and nll > 0
    with adapter.hook_scope(interventions=[NoOpIntervention(all_sites(adapter.num_blocks, (Phase.PROMPT,)))]):
        assert adapter.perplexity(texts) == (nll, n)
    iv = DirectionAblation(random_unit_direction(adapter.hidden_size, 3), all_sites(adapter.num_blocks, (Phase.PROMPT,)))
    with adapter.hook_scope(interventions=[iv]):
        nll3, _ = adapter.perplexity(texts)
    assert nll3 != nll
    assert len(QUALITY_TEXT_SHA256) == 64
