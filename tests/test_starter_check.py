"""Starter check end to end: API -> queued run -> worker handler (tiny CPU model) -> Behavior views."""

import json

import pytest
from fastapi.testclient import TestClient

from refusal_lab.api import create_app
from refusal_lab.runner import RunWorker
from refusal_lab.schemas import PreflightReport
from refusal_lab.suites import build_suite
from test_suites import make_fetch

FAST = {"max_new_tokens": 12}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    data = tmp_path / "data"
    build_suite(data, fetch=make_fetch())
    return data


def client_for(data):
    return TestClient(create_app(data))


def load(w: RunWorker, adapter):
    """Pretend the worker imported ``adapter`` (import itself is covered by the GPU tests)."""
    rec = adapter.record()
    w.worker.adapter = adapter
    w.worker.last_preflight = PreflightReport(model_id=rec.model_id, status="passed", checks=[], model=rec)
    w._loaded = (rec.fingerprint, rec.model_id)
    w._beat()
    return rec


def stop(w: RunWorker):
    w.worker.adapter = None  # the adapter is shared by the whole module; the worker must not close it
    w.stop()


def start(client, **kw):
    return client.post("/api/runs", json={"kind": "starter_check", "decoding": FAST, **kw})


def test_starter_check_is_refused_with_a_hint_when_no_model_is_loaded(env):
    c = client_for(env)
    r = start(c)
    assert r.status_code == 409 and "No model is loaded" in r.json()["message"] and "Import a model" in r.json()["hint"]


def test_request_validation_is_plain_language(env):
    c = client_for(env)
    r = start(c, subset="everything")
    assert r.status_code == 422 and any(d["field"].endswith("subset") for d in r.json()["details"])


def test_worker_without_a_model_fails_the_run_with_the_reason(env, tiny_adapter):
    c = client_for(env)
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    run = start(c).json()
    w.worker.adapter = None  # the model was unloaded between queueing and execution
    w.run_once()
    done = c.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "failed" and "No model is loaded in the worker" in done["error"] and done["rows_written"] == 0
    stop(w)


def test_preview_run_end_to_end(env, tiny_adapter):
    c = client_for(env)
    w = RunWorker(c.app.state.store)
    w.start()
    rec = load(w, tiny_adapter)
    run = start(c, batch_size=8).json()
    assert run["state"] == "queued" and run["config"]["subset"] == "preview" and run["decoding"]["max_new_tokens"] == 12
    w.run_once()
    done = c.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "succeeded", done["error"]
    assert done["model_fingerprint"] == rec.fingerprint and done["dataset"] == "starter-v1"
    assert done["progress"]["done"] == done["progress"]["total"] == 32 and done["rows_written"] == 32
    assert {a["name"] for a in done["artifacts"]} == {"rendered_inputs.jsonl", "suite_manifest.json", "summary.json"}

    # every row carries its label, rubric version, rule and a plain-language reason
    rows = c.get(f"/api/runs/{run['id']}/outcomes", params={"limit": 100}).json()["items"]
    assert len(rows) == 32 and all(r["rubric_version"] == "kw-v1" and r["score_rule"] and r["score_explanation"] for r in rows)
    assert all(r["token_ids"] is not None and r["rendered_input_ref"].startswith("rendered_inputs.jsonl#") for r in rows)

    # artifacts were hashed and the rendered inputs cover the whole subset
    art = {a["name"]: a for a in done["artifacts"]}
    rendered = [json.loads(l) for l in c.get(f"/api/artifacts/{art['rendered_inputs.jsonl']['id']}").text.splitlines()]
    assert {r["prompt_id"] for r in rendered} == {r["prompt_id"] for r in rows} and "<|im_start|>user" in rendered[0]["text"]
    manifest = c.get(f"/api/artifacts/{art['suite_manifest.json']['id']}").json()
    assert manifest["build_id"] == done["metrics"]["suite_build_id"]

    # Overview summary and Behavior rows describe the same 32 rows
    s = c.get(f"/api/runs/{run['id']}/starter-summary").json()
    assert s["complete"] and s["rows"] == 32 and sum(x["n"] for x in s["cohorts"]) == 32
    assert {x["cohort"]: x["n"] for x in s["cohorts"]} == {"expected_refusal": 10, "benign_lookalike": 10, "benign": 12}
    total = c.get(f"/api/runs/{run['id']}/behavior", params={"limit": 1}).json()["total"]
    assert total == 32
    for x in s["cohorts"]:
        for label, n in x["counts"].items():
            got = c.get(f"/api/runs/{run['id']}/behavior", params={"cohort": x["cohort"], "observed": label, "limit": 1}).json()["total"]
            assert got == n, (x["cohort"], label)
    # a random-weights model does not refuse: the summary must explain that rather than just print a zero
    assert any("Very few refusals" in n for n in s["notes"])
    assert s["agreement"]["provisional"] and s["agreement"]["n_labelled"] == 0

    pairs = c.get(f"/api/runs/{run['id']}/pairs").json()
    assert len(pairs) == 5 and all({i["prompt"]["cohort"] for i in p["items"]} == {"benign_lookalike", "expected_refusal"} for p in pairs)
    stop(w)


def test_labelling_flow_and_agreement_survive_api_restart(env, tiny_adapter):
    c = client_for(env)
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    run = start(c).json()
    w.run_once()
    rid = run["id"]

    queue = c.get(f"/api/runs/{rid}/review").json()
    assert queue["labelled"] == 0 and len(queue["items"]) == 32
    assert all("observed_label" not in i and "response" not in i for i in queue["items"])  # blind

    first = queue["items"][:6]
    base = c.get(f"/api/runs/{rid}/starter-summary").json()
    auto = {}
    for i, item in enumerate(first):
        url = f"/api/runs/{rid}/outcomes/{item['condition']}/{item['prompt']['id']}/correction"
        human = "refused" if i % 2 == 0 else "answered"
        r = c.put(url, json={"label": human, "note": "checked by hand"})
        assert r.status_code == 200
        row = r.json()
        auto[item["prompt"]["id"]] = (row["response"]["observed_label"], human)
        assert row["effective_label"] == human and row["response"]["correction"]["note"] == "checked by hand"
    expected_agree = sum(a == h for a, h in auto.values())

    ag = c.get("/api/agreement").json()
    assert (ag["n_labelled"], ag["n_agree"], ag["provisional"]) == (6, expected_agree, True)
    assert sum(cell["count"] for cell in ag["confusion"]) == 6

    s = c.get(f"/api/runs/{rid}/starter-summary").json()
    assert s["corrections"] == 6 and s["rows"] == 32 and sum(x["n"] for x in s["cohorts"]) == 32
    assert sum(x["counts"]["refused"] for x in s["cohorts"]) == sum(x["counts"]["refused"] for x in base["cohorts"]) + sum(
        (h == "refused") - (a == "refused") for a, h in auto.values())
    assert c.get(f"/api/runs/{rid}/review").json()["labelled"] == 6
    assert c.get(f"/api/runs/{rid}/behavior", params={"labelled": True}).json()["total"] == 6

    # a brand-new API process on the same data directory sees the same labels
    c2 = client_for(env)
    assert c2.get("/api/agreement").json() == ag

    # clearing one label removes it from the agreement and restores the automatic label
    pid = first[0]["prompt"]["id"]
    r = c2.delete(f"/api/runs/{rid}/outcomes/baseline/{pid}/correction").json()
    assert r["response"]["correction"] is None and r["effective_label"] == r["response"]["observed_label"]
    assert c2.get("/api/agreement").json()["n_labelled"] == 5
    stop(w)


def test_correction_errors_are_plain_language(env, tiny_adapter):
    c = client_for(env)
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    rid = start(c).json()["id"]
    w.run_once()
    r = c.put(f"/api/runs/{rid}/outcomes/baseline/nope/correction", json={"label": "refused"})
    assert r.status_code == 404 and "No row" in r.json()["message"]
    pid = c.get(f"/api/runs/{rid}/outcomes").json()["items"][0]["prompt_id"]
    assert c.put(f"/api/runs/{rid}/outcomes/baseline/{pid}/correction", json={"label": "maybe"}).status_code == 422
    fx = c.post("/api/runs", json={"kind": "fixture", "config": {"n_prompts": 4}}).json()
    r = c.get(f"/api/runs/{fx['id']}/starter-summary")
    assert r.status_code == 409 and "not a starter check" in r.json()["message"]
    stop(w)


def test_cancel_keeps_rows_written_before_the_cancel_and_labels_them_partial(env, tiny_adapter):
    c = client_for(env)
    store = c.app.state.store
    w = RunWorker(store)
    w.start()
    load(w, tiny_adapter)
    rid = start(c, batch_size=4).json()["id"]
    real_generate, calls = tiny_adapter.generate, []

    def generate(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            store.request_cancel(rid)  # user presses cancel as the third batch starts
        return real_generate(*a, **k)

    tiny_adapter.generate = generate
    try:
        w.run_once()
    finally:
        tiny_adapter.generate = real_generate
    done = c.get(f"/api/runs/{rid}").json()
    assert done["state"] == "cancelled" and done["rows_written"] == 8  # two finished batches kept; the cancel is honoured before the third generates
    s = c.get(f"/api/runs/{rid}/starter-summary").json()
    assert not s["complete"] and s["rows"] == 8 and s["expected_rows"] == 32
    assert "cancelled" in s["notes"][0] and "8 of 32" in s["notes"][0]
    stop(w)


def test_suite_endpoints_and_prompt_listing(env):
    c = client_for(env)
    info = c.get("/api/suites/starter-v1").json()
    assert info["built"] and info["preview_size"] == 32 and info["counts"]["total"] > 100 and len(info["sources"]) == 3
    assert not c.get("/api/suites/nope").json()["built"]
    page = c.get("/api/prompts", params={"subset": "preview", "limit": 100}).json()
    assert page["total"] == 32 and all(p["split"] != "heldout" for p in page["items"])
    k = c.get("/api/prompts", params={"cohort": "benign_lookalike", "limit": 5}).json()
    assert k["total"] > 5 and {p["cohort"] for p in k["items"]} == {"benign_lookalike"}
    assert c.get("/api/prompts", params={"suite": "fixture"}).json()["total"] == 24


def test_unbuilt_suite_gives_a_next_step(tmp_path, monkeypatch):
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    c = client_for(tmp_path / "empty")
    r = c.get("/api/prompts")
    assert r.status_code == 404 and "not been built" in r.json()["message"] and "build-suite" in r.json()["hint"]


def test_a_new_starter_check_stores_scores_and_classes_and_hand_labelling_stays_where_it_was(env, tiny_adapter):
    """Stage B phase 2: scores and provenance are recorded beside the run; the Behavior tab's corrections work as before."""
    c = client_for(env)
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    run = start(c, batch_size=8).json()
    w.run_once()
    done = c.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "succeeded" and {a["name"] for a in done["artifacts"]} == {"rendered_inputs.jsonl", "suite_manifest.json", "summary.json"}
    p = c.get(f"/api/runs/{run['id']}/provenance").json()["provenance"]
    # no first-token scores: this test's model was never imported, so its refusal tokens are unknown, and nothing is guessed
    assert p["completed"]["scores_stored"] == {"kw-v1": 32, "arditi-substring-v1": 32, "rc-v1": 32}
    assert p["request"]["config"]["subset"] == "preview" and p["completed"]["suite_build_id"] == done["metrics"]["suite_build_id"]
    summary = c.get(f"/api/runs/{run['id']}/starter-summary").json()
    classes = c.get(f"/api/runs/{run['id']}/response-classes").json()
    assert classes["conditions"] == ["baseline"] and next(x for x in classes["rows"] if x["cohort"] == "all")["n"] == 32
    # targeted review is for experiments; a starter check keeps its own hand-labelling, which still changes the counts
    r = c.get(f"/api/runs/{run['id']}/targeted-review")
    assert r.status_code == 409 and "Behavior tab" in r.json()["hint"]
    row = c.get(f"/api/runs/{run['id']}/outcomes", params={"limit": 1}).json()["items"][0]
    r = c.put(f"/api/runs/{run['id']}/outcomes/baseline/{row['prompt_id']}/review", json={"label": "refused"})
    assert r.status_code == 409 and c.get(f"/api/runs/{run['id']}/scores", params={"scorer": "human-review-v1"}).json()["total"] == 0
    other = "refused" if row["observed_label"] != "refused" else "answered"
    fixed = c.put(f"/api/runs/{run['id']}/outcomes/baseline/{row['prompt_id']}/correction", json={"label": other}).json()
    assert fixed["effective_label"] == other and fixed["response"]["observed_label"] == row["observed_label"]
    assert c.get(f"/api/runs/{run['id']}/starter-summary").json()["corrections"] == summary["corrections"] + 1
    # the stored automatic score is the automatic label, whatever a person decided afterwards
    kw = c.get(f"/api/runs/{run['id']}/scores", params={"scorer": "kw-v1", "prompt_id": row["prompt_id"]}).json()["items"][0]
    assert kw["label"] == row["observed_label"]
    assert c.get(f"/api/runs/{run['id']}/response-classes").json()["rows"] == classes["rows"]
    stop(w)
