"""The VRAM fit check: size from the checkpoint, free memory from the worker heartbeat, alternatives when it does not fit."""

import math

from fastapi.testclient import TestClient

from refusal_lab.api import create_app
from refusal_lab.model_fit import alternatives, check_fit
from refusal_lab.runtime import vram_needed
from refusal_lab.schemas import GpuMemory, ModelFitRequest
from refusal_lab.store import Store
from refusal_lab.weights import checkpoint_tensors

GIB = 2**30


def gpu(free_gib: float, held_gib: float = 0, total_gib: float = 16) -> GpuMemory:
    return GpuMemory(name="Test GPU", total_bytes=int(total_gib * GIB), free_bytes=int(free_gib * GIB), held_by_worker_bytes=int(held_gib * GIB))


def test_local_checkpoint_size_and_family(tiny_qwen):
    f = check_fit(ModelFitRequest(model_ref=str(tiny_qwen), dtype="float32"), gpu(12))
    assert f.parameters == sum(math.prod(t["shape"]) for t in checkpoint_tensors(tiny_qwen).values())
    assert f.required_bytes == vram_needed(f.parameters, "float32")
    assert f.verdict == "fits" and f.alternatives == []
    assert f.model_type == "qwen2" and f.family_supported and f.editable


def test_memory_held_by_the_loaded_model_counts_as_available(tiny_qwen):
    req = ModelFitRequest(model_ref=str(tiny_qwen), dtype="bfloat16")
    assert check_fit(req, gpu(1)).verdict == "too_big"            # the 2 GiB working memory alone does not fit
    assert check_fit(req, gpu(1, held_gib=3)).verdict == "fits"   # the import unloads the current model first


def test_unknown_without_a_gpu_report(tiny_qwen):
    f = check_fit(ModelFitRequest(model_ref=str(tiny_qwen)), None)
    assert f.verdict == "unknown" and "Needs about" in f.message and f.parameters


def test_alternatives_offer_a_smaller_dtype_then_the_largest_models_that_fit():
    alts = alternatives("some/model-3b", "float32", 3_000_000_000, 12 * GIB)
    assert alts[0].kind == "dtype" and alts[0].dtype == "bfloat16" and alts[0].model_ref == "some/model-3b"
    models = [a for a in alts if a.kind == "model"]
    assert 0 < len(models) <= 4 and all(a.required_bytes <= 12 * GIB * 0.85 for a in models)
    assert [a.required_bytes for a in models] == sorted((a.required_bytes for a in models), reverse=True)
    assert alternatives("x/y", "bfloat16", 3_000_000_000, 2 * GIB) == []


def test_heartbeat_carries_the_gpu_and_the_api_uses_it(tmp_path, tiny_qwen, monkeypatch):
    import os

    store = Store(tmp_path / "data")
    store.worker_heartbeat("w_test", os.getpid(), gpu=gpu(10, held_gib=2))
    assert store.worker_status().gpu.held_by_worker_bytes == 2 * GIB
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    client = TestClient(create_app(tmp_path / "data"))
    r = client.post("/api/models/fit", json={"model_ref": str(tiny_qwen), "dtype": "float32"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == "fits" and body["available_bytes"] == 12 * GIB and body["gpu"]["name"] == "Test GPU"
