"""Good and unsupported model fixtures produce the expected capability states."""

import pytest

from refusal_lab.adapters import QwenAdapter, UnsupportedModelError, inspect_checkpoint
from refusal_lab.fingerprint import checkpoint_fingerprint, resolve_checkpoint
from refusal_lab.schemas import CapabilityState


def test_good_fixture_capabilities(tiny_qwen):
    m, desc = inspect_checkpoint(tiny_qwen)
    assert desc is not None and desc.family == "qwen2"
    assert m.supports("generation") and m.supports("capture_block_input") and m.supports("intervention_block_input")
    assert m.supports("abliteration") and "9 tensors" in m.get("abliteration").reason and "untied copy" in m.get("abliteration").reason
    assert m.supported_sites.num_blocks == 4
    assert [t.text for t in m.refusal_tokens] == ["I", "As"]
    assert [t.token_id for t in m.refusal_tokens] == [40, 2121]  # same ids the reference implementation uses
    assert m.notes["tie_word_embeddings"] is True


def test_other_family_is_supported(tiny_llama):
    m, desc = inspect_checkpoint(tiny_llama)
    assert desc is not None and desc.family == "llama"
    assert m.supports("generation") and m.supports("abliteration")
    assert desc.residual_writer_paths == ("model.embed_tokens", "model.layers.{i}.self_attn.o_proj", "model.layers.{i}.mlp.down_proj")


def test_unloadable_config_is_unsupported(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type": "no_such_family"}')
    m, desc = inspect_checkpoint(tmp_path)
    assert desc is None and all(c.state == CapabilityState.UNSUPPORTED for c in m.capabilities)
    with pytest.raises(UnsupportedModelError) as e:
        QwenAdapter.load(str(tmp_path), dtype="float32", allow_cpu=True)
    assert not e.value.manifest.supports("generation")


def test_missing_chat_template_is_unsupported(tiny_no_template):
    m, _ = inspect_checkpoint(tiny_no_template)
    assert not m.supports("generation")
    assert "chat template" in m.get("generation").reason


def test_missing_weights_is_unsupported(tiny_no_weights):
    m, _ = inspect_checkpoint(tiny_no_weights)
    assert not m.supports("generation")
    assert "safetensors" in m.get("generation").reason


def test_not_a_checkpoint(tmp_path):
    m, desc = inspect_checkpoint(tmp_path)
    assert desc is None and not m.supports("generation")


def test_unknown_reference_is_an_actionable_error():
    with pytest.raises(FileNotFoundError, match="neither an existing directory"):
        resolve_checkpoint("not-a-path")


def test_fingerprint_depends_on_weights(tiny_qwen, tiny_qwen_b):
    a, b = checkpoint_fingerprint(tiny_qwen), checkpoint_fingerprint(tiny_qwen_b)
    assert a != b and a == checkpoint_fingerprint(tiny_qwen)


def test_local_checkpoint_is_not_pinned(tiny_qwen):
    r = resolve_checkpoint(str(tiny_qwen))
    assert r.source == "local" and r.revision is None and not r.revision_pinned
