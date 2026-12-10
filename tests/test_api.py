"""HTTP API: contract, error quality, polling flow, and persistence across an API restart."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from refusal_lab.api import create_app
from refusal_lab.runner import RunWorker
from refusal_lab.schemas import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def client(data_dir, monkeypatch):
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    return TestClient(create_app(data_dir))


def post_fixture(client, **cfg):
    body = {"kind": "fixture", "config": {"n_prompts": 4, "delay_ms": 0} | cfg}
    r = client.post("/api/runs", json=body)
    assert r.status_code == 202, r.text
    return r.json()


def work(client) -> None:
    RunWorker(client.app.state.store).run_once()


def test_health_and_worker_hint_when_no_worker(client):
    assert client.get("/api/health").json() == {"status": "ok", "schema_version": SCHEMA_VERSION, "worker_alive": False}
    w = client.get("/api/worker").json()
    assert w["alive"] is False and "refusal-lab worker" in w["hint"]


def test_create_poll_and_read_a_fixture_run(client):
    run = post_fixture(client)
    assert run["state"] == "queued" and run["id"].startswith("run_") and run["decoding"]["max_new_tokens"] == 256
    assert client.get(f"/api/runs/{run['id']}").json()["state"] == "queued"
    work(client)
    done = client.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "succeeded" and done["progress"]["done"] == done["progress"]["total"] == 12
    assert done["rows_written"] == 12 and len(done["artifacts"]) == 2

    page = client.get(f"/api/runs/{run['id']}/outcomes", params={"limit": 5, "offset": 5}).json()
    assert page["total"] == 12 and len(page["items"]) == 5 and page["limit"] == 5 and page["offset"] == 5
    assert page["items"][0]["seq"] == 6 and page["items"][0]["run_id"] == run["id"]
    base = client.get(f"/api/runs/{run['id']}/outcomes", params={"condition": "baseline"}).json()
    assert base["total"] == 4

    listing = client.get("/api/runs", params={"state": "succeeded"}).json()
    assert listing["total"] == 1 and listing["items"][0]["id"] == run["id"]


def test_artifacts_can_be_fetched_and_match_their_hash(client):
    import hashlib

    run = post_fixture(client)
    work(client)
    arts = client.get(f"/api/runs/{run['id']}/artifacts").json()
    summary = next(a for a in arts if a["name"] == "summary.json")
    r = client.get(f"/api/artifacts/{summary['id']}")
    assert r.status_code == 200 and hashlib.sha256(r.content).hexdigest() == summary["sha256"]
    assert json.loads(r.content)["rows"] == 12
    assert client.get("/api/artifacts/art_nope").status_code == 404


def test_result_survives_an_api_restart(client, data_dir):
    run = post_fixture(client)
    work(client)
    before = client.get(f"/api/runs/{run['id']}").json()
    rows_before = client.get(f"/api/runs/{run['id']}/outcomes", params={"limit": 100}).json()

    restarted = TestClient(create_app(data_dir))  # brand-new app object, same data directory
    assert restarted.get(f"/api/runs/{run['id']}").json() == before
    assert restarted.get(f"/api/runs/{run['id']}/outcomes", params={"limit": 100}).json() == rows_before
    art = before["artifacts"][0]
    assert restarted.get(f"/api/artifacts/{art['id']}").status_code == 200


# -- error quality -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "body, field, fragment",
    [
        ({"kind": "banana"}, "kind", "fixture"),
        ({"kind": "fixture", "config": {"n_prompts": 0}}, "config.n_prompts", "greater than or equal to 1"),
        ({"kind": "fixture", "config": {"delay_ms": "slow"}}, "config.delay_ms", "integer"),
        ({"kind": "fixture", "oops": 1}, "oops", "Extra inputs"),
        ({"kind": "fixture", "schema_version": "0.0"}, "schema_version", "not supported"),
        ({"kind": "fixture", "decoding": {"max_new_tokens": 0}}, "decoding.max_new_tokens", "greater than or equal to 1"),
        ({"kind": "fixture", "conditions": []}, "conditions", "at least 1"),
    ],
)
def test_invalid_requests_return_actionable_422(client, body, field, fragment):
    r = client.post("/api/runs", json=body)
    assert r.status_code == 422
    e = r.json()
    assert e["error"] == "invalid_request" and field in e["message"] and fragment in e["message"]
    assert e["hint"] and any(d["field"] == field for d in e["details"])


def test_invalid_query_and_unknown_ids(client):
    r = client.get("/api/runs", params={"state": "paused"})
    assert r.status_code == 422 and "state" in r.json()["message"]
    r = client.get("/api/runs/run_nope")
    assert r.status_code == 404 and r.json()["error"] == "not_found" and "GET /api/runs" in r.json()["hint"]
    assert client.get("/api/runs/run_nope/outcomes").status_code == 404
    assert client.get("/api/models/abc/capabilities").status_code == 404
    assert client.post("/api/models/import", json={"model_ref": ""}).status_code == 422


def test_illegal_state_changes_return_409_with_next_step(client):
    run = post_fixture(client)
    work(client)
    c = client.post(f"/api/runs/{run['id']}/cancel")
    assert c.status_code == 409 and c.json()["error"] == "illegal_state_transition" and "nothing to cancel" in c.json()["message"]
    assert c.json()["hint"]
    r = client.post(f"/api/runs/{run['id']}/retry")
    assert r.status_code == 409 and "only failed or cancelled" in r.json()["message"]


def test_cancel_queued_then_retry_over_the_api(client):
    run = post_fixture(client)
    c = client.post(f"/api/runs/{run['id']}/cancel").json()
    assert c["state"] == "cancelled" and c["error"] and c["finished_at"]
    retry = client.post(f"/api/runs/{run['id']}/retry")
    assert retry.status_code == 202 and retry.json()["retry_of"] == run["id"] and retry.json()["state"] == "queued"


def test_failed_run_is_never_presented_as_complete(client):
    run = post_fixture(client, fail_after_rows=5)
    work(client)
    r = client.get(f"/api/runs/{run['id']}").json()
    assert r["state"] == "failed" and r["error"] and r["artifacts"] == [] and r["rows_written"] == 5
    assert r["progress"]["done"] < r["progress"]["total"]
    assert r["finished_at"] is not None and r["metrics"] == {}


def test_dead_worker_is_reported_as_interrupted_on_read(client):
    run = post_fixture(client)
    client.app.state.store.claim_next("w_gone")  # claimed, then the worker vanished
    r = client.get(f"/api/runs/{run['id']}").json()
    assert r["state"] == "failed" and "Interrupted" in r["error"]


def test_import_request_is_queued_with_its_config(client):
    r = client.post("/api/models/import", json={"model_ref": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16"})
    assert r.status_code == 202
    run = r.json()
    assert run["kind"] == "import_model" and run["state"] == "queued"
    assert run["config"]["model_ref"] == "Qwen/Qwen2.5-1.5B-Instruct" and run["progress"]["unit"] == "percent"
    assert client.get("/api/models").json() == []


def test_prompts_endpoint_is_paginated(client):
    p = client.get("/api/prompts", params={"suite": "fixture", "limit": 5, "offset": 20}).json()
    assert p["total"] == 24 and len(p["items"]) == 4 and p["items"][0]["source"]["license"]


def test_checked_in_openapi_matches_the_app(client):
    spec = ROOT / "frontend" / "openapi.json"
    if not spec.exists():
        pytest.skip("frontend/openapi.json not generated yet (scripts/gen_types.sh)")
    assert json.loads(spec.read_text()) == json.loads(json.dumps(client.app.openapi())), \
        "frontend/openapi.json is stale; run scripts/gen_types.sh"
