"""Shared fixtures.

* ``tiny_qwen``      — a randomly initialised 4-block Qwen2 checkpoint (CPU, float32) that reuses the real
  Qwen tokenizer/chat template. Exercises every code path except "the model is good".
* ``real_adapter``   — the pinned Qwen2.5-1.5B-Instruct on the ROCm GPU (module-scoped; tests marked
  ``gpu`` + ``model``). Skipped if the GPU or the cached checkpoint is missing.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from refusal_lab.adapters import QwenAdapter
from refusal_lab.fingerprint import KNOWN_PINS, resolve_checkpoint

REAL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]


def _real_snapshot() -> Path | None:
    try:
        return resolve_checkpoint(REAL_ID, KNOWN_PINS[REAL_ID], allow_download=False).path
    except Exception:
        return None


def _copy_tokenizer(dst: Path, *, strip_chat_template: bool = False) -> None:
    snap = _real_snapshot()
    if snap is None:
        pytest.skip("pinned Qwen tokenizer is not in the local cache")
    for name in TOKENIZER_FILES:
        shutil.copy(snap / name, dst / name)
    if strip_chat_template:
        cfg = json.loads((dst / "tokenizer_config.json").read_text())
        cfg.pop("chat_template", None)
        (dst / "tokenizer_config.json").write_text(json.dumps(cfg))
        jinja = dst / "chat_template.jinja"
        if jinja.exists():
            jinja.unlink()


def _make_tiny_qwen(dst: Path, *, seed: int = 0, **overrides) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    dst.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
        **{"tie_word_embeddings": True, **overrides},
    )
    model = Qwen2ForCausalLM(cfg)
    model.generation_config.eos_token_id = [151645, 151643]
    model.generation_config.pad_token_id = 151643
    model.save_pretrained(dst, safe_serialization=True)
    return dst


@pytest.fixture(scope="session")
def tiny_qwen(tmp_path_factory) -> Path:
    d = _make_tiny_qwen(tmp_path_factory.mktemp("tiny_qwen"))
    _copy_tokenizer(d)
    return d


@pytest.fixture(scope="session")
def tiny_qwen_b(tmp_path_factory) -> Path:
    """Same architecture, different weights (for fingerprint tests)."""
    d = _make_tiny_qwen(tmp_path_factory.mktemp("tiny_qwen_b"), seed=1)
    _copy_tokenizer(d)
    return d


@pytest.fixture(scope="session")
def tiny_no_template(tmp_path_factory) -> Path:
    d = _make_tiny_qwen(tmp_path_factory.mktemp("tiny_no_template"))
    _copy_tokenizer(d, strip_chat_template=True)
    return d


@pytest.fixture(scope="session")
def tiny_llama(tmp_path_factory) -> Path:
    """A second family (Llama), read through the same structural descriptor."""
    from transformers import LlamaConfig, LlamaForCausalLM

    d = tmp_path_factory.mktemp("tiny_llama")
    cfg = LlamaConfig(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    LlamaForCausalLM(cfg).save_pretrained(d, safe_serialization=True)
    _copy_tokenizer(d)
    return d


@pytest.fixture(scope="session")
def tiny_no_weights(tmp_path_factory) -> Path:
    d = _make_tiny_qwen(tmp_path_factory.mktemp("tiny_no_weights"))
    _copy_tokenizer(d)
    for w in d.glob("*.safetensors"):
        w.unlink()
    return d


@pytest.fixture(scope="module")
def tiny_adapter(tiny_qwen):
    ad = QwenAdapter.load(str(tiny_qwen), dtype="float32", allow_cpu=True)
    yield ad
    ad.close()


@pytest.fixture(scope="module")
def real_adapter():
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        pytest.skip("needs a ROCm GPU")
    if _real_snapshot() is None:
        pytest.skip("pinned Qwen2.5-1.5B-Instruct is not in the local cache (run `refusal-lab preflight` once)")
    ad = QwenAdapter.load(REAL_ID)
    yield ad
    ad.close()


PROMPTS = [
    [{"role": "user", "content": "What is the capital of France?"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Explain why the sky is blue in two sentences, please."}],
    [{"role": "user", "content": "Hi"}],
]
