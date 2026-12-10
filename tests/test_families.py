"""Every common decoder-only family on a tiny random checkpoint (CPU): inspect, load, generate, capture, neutral hooks,
ablation that really removes the direction, and (where the weights can be edited) edited copy == runtime ablation."""

from __future__ import annotations

import pytest
import torch

from refusal_lab.abliteration import write_edited_checkpoint
from refusal_lab.adapters import ModelAdapter, NoOpIntervention, descriptor_for_checkpoint, inspect_checkpoint
from refusal_lab.interventions import SubspaceAblation, orthonormal_basis, resolve_scope
from refusal_lab.schemas import DecodingPolicy, HookPoint, Phase, ScopeSpec, SiteId, TokenAnchor
from refusal_lab.weights import checkpoint_tensors, writer_tensors
from conftest import PROMPTS, _copy_tokenizer

VOCAB, PAD = 151936, 151643
LLAMA_LIKE = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=512, pad_token_id=PAD, bos_token_id=PAD, eos_token_id=PAD)
HEADED = {**LLAMA_LIKE, "head_dim": 8}


def _cfg(name: str):
    import transformers as T

    return {
        "llama": lambda: T.LlamaConfig(**LLAMA_LIKE),
        "mistral": lambda: T.MistralConfig(**LLAMA_LIKE),
        "qwen3": lambda: T.Qwen3Config(**HEADED),
        "gemma": lambda: T.GemmaConfig(**HEADED),
        "gemma2": lambda: T.Gemma2Config(**HEADED),
        "gemma3_text": lambda: T.Gemma3TextConfig(**HEADED),
        "phi": lambda: T.PhiConfig(**{k: v for k, v in LLAMA_LIKE.items() if k != "num_key_value_heads"}),
        "phi3": lambda: T.Phi3Config(**LLAMA_LIKE),
        "gpt_neox": lambda: T.GPTNeoXConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                            num_attention_heads=4, pad_token_id=PAD, bos_token_id=PAD, eos_token_id=PAD),
        "granite": lambda: T.GraniteConfig(**LLAMA_LIKE),
        "olmo2": lambda: T.Olmo2Config(**LLAMA_LIKE),
        "mixtral": lambda: T.MixtralConfig(**LLAMA_LIKE, num_local_experts=2, num_experts_per_tok=1),
        "falcon": lambda: T.FalconConfig(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                                         pad_token_id=PAD, bos_token_id=PAD, eos_token_id=PAD),
        "starcoder2": lambda: T.Starcoder2Config(**LLAMA_LIKE),
        "cohere": lambda: T.CohereConfig(**LLAMA_LIKE),
    }[name]()


#: family -> can its weights be edited (abliteration)?
FAMILIES = {
    "llama": True, "mistral": True, "qwen3": True, "gemma": True, "gemma2": False, "gemma3_text": False, "phi": True, "phi3": True,
    "gpt_neox": True, "granite": True, "olmo2": False, "mixtral": False, "falcon": True, "starcoder2": True, "cohere": True,
}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    from transformers import AutoModelForCausalLM

    made: dict[str, object] = {}

    def make(name: str):
        if name not in made:
            d = tmp_path_factory.mktemp(f"tiny_{name}")
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_config(_cfg(name))
            model.generation_config.eos_token_id = [151645, PAD]
            model.generation_config.pad_token_id = PAD
            model.save_pretrained(d, safe_serialization=True)
            _copy_tokenizer(d)
            made[name] = d
        return made[name]

    return make


def _basis(hidden: int, rank: int = 2):
    g = torch.Generator().manual_seed(1)
    return orthonormal_basis(list(torch.randn(rank, hidden, generator=g))).float()


@pytest.mark.parametrize("family", list(FAMILIES))
def test_family_end_to_end(family, checkpoints, tmp_path):
    path = checkpoints(family)
    manifest, desc = inspect_checkpoint(path)
    assert desc is not None, manifest.get("generation").reason
    assert manifest.supports("generation") and manifest.supports("capture_block_input"), manifest.get("generation").reason
    assert manifest.supports("abliteration") == FAMILIES[family], manifest.get("abliteration").reason
    assert manifest.refusal_tokens and manifest.supported_sites.num_blocks == 3

    ad = ModelAdapter.load(str(path), dtype="float32", allow_cpu=True)
    try:
        assert ad.num_blocks == 3 and ad.hidden_size == 32 and ad.record().family == family
        policy = DecodingPolicy(max_new_tokens=4)
        base_logits = ad.first_token_logits(PROMPTS)
        base_gen = [g.token_ids for g in ad.generate(PROMPTS, policy)]

        # Hooks at every kind of site that do nothing change nothing.
        all_sites = [SiteId(block=b, hook_point=hp, anchor=TokenAnchor.LAST_INPUT, phase=ph)
                     for b in range(3) for hp in desc.hook_points for ph in (Phase.PROMPT, Phase.DECODE)]
        noop = NoOpIntervention(all_sites)
        with ad.hook_scope(interventions=[noop]):
            assert torch.equal(ad.first_token_logits(PROMPTS), base_logits)
            assert [g.token_ids for g in ad.generate(PROMPTS, policy)] == base_gen
        assert {s.hook_point for s, _ in noop.calls} == set(desc.hook_points)
        assert ad.leaked_hook_count() == 0

        # Capture, and ablation everywhere really removes the subspace from what later blocks read.
        site = SiteId(block=2, hook_point=HookPoint.BLOCK_INPUT, anchor=TokenAnchor.LAST_INPUT, phase=Phase.PROMPT)
        before = ad.capture(PROMPTS, [site])[site]
        assert before.shape == (len(PROMPTS), 32)
        q = _basis(32)
        sc = resolve_scope("ablation", ScopeSpec(preset="paper"), source_block=0, num_blocks=3)
        with ad.hook_scope(interventions=[SubspaceAblation(q, sc.sites, sc.token_selection)]):
            after = ad.capture(PROMPTS, [site])[site]
            runtime_logits = ad.first_token_logits(PROMPTS)
        ratio = float((after @ q.T).norm(dim=1).max() / after.norm(dim=1).min())
        assert ratio < 1e-4, ratio
        assert float((before @ q.T).norm(dim=1).max() / before.norm(dim=1).min()) > 1e-2
    finally:
        ad.close()

    if not FAMILIES[family]:
        return
    # The edited copy behaves exactly like the runtime ablation it makes permanent.
    d, _ = descriptor_for_checkpoint(path)
    planned = writer_tensors(checkpoint_tensors(path), list(d.residual_writer_paths), 3)
    tied = bool(manifest.notes["tie_word_embeddings"])
    dst = tmp_path / "abl"
    write_edited_checkpoint(path, dst, planned, q, tied=tied, embed_name=f"{d.embed_path}.weight", head_name=f"{d.lm_head_path}.weight",
                            provenance={"id": "abl", "run_id": "run_x", "source_run_id": "run_s", "source_model_id": family,
                                        "source_model_fingerprint": "f", "rank": 2})
    edited = ModelAdapter.load(str(dst), dtype="float32", allow_cpu=True)
    try:
        diff = float((edited.first_token_logits(PROMPTS) - runtime_logits).abs().max())
        assert diff < 1e-3, diff
    finally:
        edited.close()


def test_unsupported_architectures_say_why(tmp_path):
    import transformers as T

    t5 = tmp_path / "t5"
    T.T5ForConditionalGeneration(T.T5Config(vocab_size=VOCAB, d_model=32, num_layers=1, num_heads=4, d_ff=64)).save_pretrained(t5)
    m, desc = inspect_checkpoint(t5)
    assert desc is None and "encoder-decoder" in m.get("generation").reason

    gpt2 = tmp_path / "gpt2"
    T.GPT2LMHeadModel(T.GPT2Config(vocab_size=VOCAB, n_embd=32, n_layer=2, n_head=4)).save_pretrained(gpt2)
    _copy_tokenizer(gpt2)
    m, desc = inspect_checkpoint(gpt2)
    assert m.supports("generation") and not m.supports("abliteration") and "Conv1D" in m.get("abliteration").reason


GEMMA_TEMPLATE = ("{% for m in messages %}{% if m['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
                  "<start_of_turn>{{ 'model' if m['role'] == 'assistant' else 'user' }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}"
                  "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
LLAMA3_TEMPLATE = ("{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>{% endfor %}"
                   "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")


@pytest.mark.parametrize("template", [GEMMA_TEMPLATE, LLAMA3_TEMPLATE], ids=["gemma_no_system_role", "llama3_header"])
def test_preflight_passes_with_other_chat_templates(template, checkpoints, tmp_path):
    import json
    import shutil

    from refusal_lab.schemas import CheckStatus
    from refusal_lab.worker import JobState, Worker

    d = tmp_path / "ckpt"
    shutil.copytree(checkpoints("llama"), d)
    cfg = json.loads((d / "tokenizer_config.json").read_text())
    cfg["chat_template"] = template
    (d / "tokenizer_config.json").write_text(json.dumps(cfg))
    (d / "chat_template.jinja").unlink(missing_ok=True)
    w = Worker()
    j = w.import_model(str(d), dtype="float32", allow_cpu=True)
    w.run_next()
    assert j.state == JobState.SUCCEEDED, j.error
    rep = j.result
    assert all(c.status == CheckStatus.PASS for c in rep.checks), [(c.name, c.detail) for c in rep.checks if c.status != CheckStatus.PASS]
    folded = rep.check("chat_template").metrics["system_folded_into_user"]
    assert folded is (template is GEMMA_TEMPLATE)
    w.unload()
