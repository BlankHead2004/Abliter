"""Import + automatic preflight through the API and the worker process loop (needs the ROCm GPU)."""

import pytest
import torch
from fastapi.testclient import TestClient

from refusal_lab.api import create_app
from refusal_lab.runner import RunWorker

pytestmark = pytest.mark.gpu


@pytest.fixture
def client(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a ROCm GPU")
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    return TestClient(create_app(tmp_path / "data"))


def test_tiny_checkpoint_import_reports_progress_and_capabilities(client, tiny_qwen):
    r = client.post("/api/models/import", json={"model_ref": str(tiny_qwen), "dtype": "float32"})
    run = r.json()
    w = RunWorker(client.app.state.store)
    w.start()
    w.run_once()
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "succeeded", done["error"]
    assert done["progress"]["unit"] == "percent" and done["progress"]["done"] == 100
    assert {a["name"] for a in done["artifacts"]} == {"preflight.json"}
    assert done["metrics"]["preflight"] == "passed" and done["model_fingerprint"]

    models = client.get("/api/models").json()
    assert len(models) == 1 and models[0]["preflight_status"] == "passed" and models[0]["loaded"] is True
    fp = models[0]["fingerprint"]
    caps = client.get(f"/api/models/{fp}/capabilities").json()
    assert {c["name"]: c["state"] for c in caps["capabilities"]} == {
        "generation": "supported", "capture_block_input": "supported",
        "intervention_block_input": "supported", "abliteration": "supported"}
    assert caps["supported_sites"]["num_blocks"] == 4
    pf = client.get(f"/api/models/{fp}/preflight").json()
    assert pf["status"] == "passed" and [c["name"] for c in pf["checks"]][:2] == ["gpu", "model_load"]
    worker = client.get("/api/worker").json()
    assert worker["alive"] and worker["loaded_model_fingerprint"] == fp
    w.stop()
    assert client.get("/api/worker").json()["loaded_model_fingerprint"] is None


def test_unsupported_checkpoint_fails_the_run_with_the_reason(client, tiny_no_template):
    run = client.post("/api/models/import", json={"model_ref": str(tiny_no_template), "dtype": "float32"}).json()
    w = RunWorker(client.app.state.store)
    w.start()
    w.run_once()
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "failed" and "chat template" in done["error"] and "Unsupported model" in done["error"]
    assert client.get("/api/models").json() == []  # nothing loaded, nothing listed
    assert client.get("/api/worker").json()["loaded_model_fingerprint"] is None
    w.stop()
