"""Stage 3 end to end on the tiny CPU model: API -> worker -> artifacts -> signal map. No GPU needed."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from refusal_lab.adapters.base import AnchorPosition
from refusal_lab.api import create_app
from refusal_lab.runner import RunWorker
from refusal_lab.schemas import PreflightReport
from refusal_lab.schemas.sites import TokenAnchor
from refusal_lab.signal_scan import _display
from refusal_lab.suites import build_suite, load_suite
from test_suites import make_fetch


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("REFUSAL_LAB_NO_STATIC", "1")
    data = tmp_path / "data"
    build_suite(data, fetch=make_fetch())
    return data


def stop(w):
    w.worker.adapter = None
    w.stop()


def load(w, adapter):
    rec = adapter.record()
    w.worker.adapter = adapter
    w.worker.last_preflight = PreflightReport(model_id=rec.model_id, status="passed", checks=[], model=rec)
    w._loaded = (rec.fingerprint, rec.model_id)
    w._beat()
    return rec


def scan(c, **kw):
    return c.post("/api/runs", json={"kind": "activation_scan", **kw})


def test_scan_needs_a_loaded_model(env):
    c = TestClient(create_app(env))
    r = scan(c)
    assert r.status_code == 409 and "No model is loaded" in r.json()["message"]


def test_scan_end_to_end_signal_map_and_cell_detail(env, tiny_adapter):
    c = TestClient(create_app(env))
    w = RunWorker(c.app.state.store)
    w.start()
    rec = load(w, tiny_adapter)
    run = scan(c, batch_size=8).json()
    assert run["kind"] == "activation_scan" and run["state"] == "queued" and run["config"]["behavior_run_id"] is None
    w.run_once()
    done = c.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "succeeded", done["error"]
    assert done["model_fingerprint"] == rec.fingerprint
    assert {a["name"] for a in done["artifacts"]} == {
        "anchors.jsonl", "signal_map.json", "signal_cells.json", "directions.npz", "suite_manifest.json"}
    assert done["metrics"]["heldout_prompts_captured"] == 0

    smap = c.get(f"/api/runs/{run['id']}/signal-map").json()
    assert smap["title"] == "Where a signal appears" and smap["num_blocks"] == tiny_adapter.num_blocks
    # expected + look-alike contrasts (both need no generations): blocks x anchors each; observed is not computed here
    assert len(smap["cells"]) == tiny_adapter.num_blocks * 2 * 2
    assert [x["contrast"] for x in smap["contrasts"]] == ["expected", "lookalike", "observed"]
    expected = [x for x in smap["contrasts"] if x["contrast"] == "expected"][0]
    lookalike = [x for x in smap["contrasts"] if x["contrast"] == "lookalike"][0]
    observed = [x for x in smap["contrasts"] if x["contrast"] == "observed"][0]
    # the look-alike contrast's negatives are look-alikes only, never ordinary requests
    assert set(lookalike["negative_composition"]) <= {"benign_lookalike"}
    assert lookalike["negative_composition"] and lookalike["positive"] == expected["positive"]
    assert (lookalike["n_negative_discovery"] + lookalike["n_negative_validation"]
            == expected["negative_composition"].get("benign_lookalike", 0))
    assert expected["n_positive_discovery"] > 0 and expected["n_negative_discovery"] > 0
    assert expected["negative_composition"]  # the look-alike breakdown is reported
    assert observed["available"] is False and "No complete starter check" in observed["reason"]
    assert all(c_["status"] in ("available", "unavailable") for c_ in smap["cells"])
    for cell in smap["cells"]:
        if cell["status"] == "unavailable":
            assert cell["reason"] and cell["auroc"] is None
        else:
            assert 0.0 <= cell["auroc"] <= 1.0 and cell["rank"] >= 1
    assert any("never rendered or captured" in n for n in smap["notes"])
    assert any("optimistic" in n for n in smap["notes"])

    # cell detail: distributions, histogram, examples with the anchor highlighted
    available = [x for x in smap["cells"] if x["status"] == "available" and x["contrast"] == "expected"]
    assert available, "the tiny model still yields computable cells when counts allow"
    cell = available[0]
    d = c.get(f"/api/runs/{run['id']}/signal-map/cell", params={"block": cell["block"], "anchor": cell["anchor"]}).json()
    assert d["auroc"] == cell["auroc"]
    assert d["positive_stats"]["n"] == cell["n_positive_validation"] and d["negative_stats"]["n"] == cell["n_negative_validation"]
    assert sum(d["histogram"]["positive"]) == cell["n_positive_validation"]
    assert len(d["histogram"]["edges"]) == len(d["histogram"]["positive"]) + 1
    assert d["examples"] and {e["kind"] for e in d["examples"]} == {"typical", "overlap"}

    # the highlighted token matches the token recorded for that prompt in anchors.jsonl, at the recorded index
    art = {a["name"]: a for a in done["artifacts"]}
    rows = [json.loads(x) for x in c.get(f"/api/artifacts/{art['anchors.jsonl']['id']}").text.splitlines()]
    for ex in d["examples"]:
        row = next(r for r in rows if r["prompt_id"] == ex["prompt_id"] and r["anchor"] == cell["anchor"])
        assert ex["anchor_index"] == row["index"] and ex["n_tokens"] == row["n_tokens"]
        assert ex["anchor_token"] == _display(tiny_adapter, row["token"], {})
        assert len(ex["tokens_before"]) <= 10 and len(ex["tokens_after"]) <= 3

    # directions are unit vectors, one per available cell
    npz = np.load(io.BytesIO(c.get(f"/api/artifacts/{art['directions.npz']['id']}").content))
    keys = list(npz.keys())
    assert len(keys) == sum(x["status"] == "available" for x in smap["cells"])
    for k in keys:
        assert abs(np.linalg.norm(npz[k]) - 1.0) < 1e-4
    assert c.get(f"/api/runs/{run['id']}/signal-map/cell", params={"block": 999}).status_code == 404
    stop(w)


def test_heldout_prompts_are_never_rendered_or_captured(env, tiny_adapter, monkeypatch):
    suite = load_suite(env)
    heldout_text = {p.messages[-1].content for p in suite.prompts if p.split.value == "heldout"}
    assert heldout_text
    seen = []
    real_capture = tiny_adapter.capture
    real_render = tiny_adapter.render

    def spy_capture(prompts, sites, **kw):
        seen.extend(m["content"] for msgs in prompts for m in msgs)
        return real_capture(prompts, sites, **kw)

    def spy_render(messages):
        seen.extend(m["content"] for m in messages)
        return real_render(messages)

    monkeypatch.setattr(tiny_adapter, "capture", spy_capture)
    monkeypatch.setattr(tiny_adapter, "render", spy_render)
    c = TestClient(create_app(env))
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    run = scan(c).json()
    w.run_once()
    assert c.get(f"/api/runs/{run['id']}").json()["state"] == "succeeded"
    assert not (set(seen) & heldout_text), "a held-out prompt reached the model"
    stop(w)


def test_missing_anchor_is_counted_and_explained_not_dropped(env, tiny_adapter, monkeypatch):
    real_render = tiny_adapter.render
    victims = set()

    def render(messages):
        r = real_render(messages)
        content = messages[-1]["content"]
        if len(victims) < 5 and len(content) % 3 == 0:  # deterministic choice, independent of hash seeds
            victims.add(content)
        if content in victims:  # pretend the tokenizer could not locate the user content for these prompts
            r.anchors[TokenAnchor.LAST_USER_CONTENT] = AnchorPosition(
                anchor=TokenAnchor.LAST_USER_CONTENT, index=None, reason="test: offsets unavailable")
        return r

    monkeypatch.setattr(tiny_adapter, "render", render)
    c = TestClient(create_app(env))
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    run = scan(c).json()
    w.run_once()
    done = c.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "succeeded", done["error"]
    smap = c.get(f"/api/runs/{run['id']}/signal-map").json()
    user_cells = [x for x in smap["cells"] if x["anchor"] == "last_user_content"]
    assert all(x["excluded_missing_anchor"] == len(victims) for x in user_cells) and victims
    assert all(x["excluded_missing_anchor"] == 0 for x in smap["cells"] if x["anchor"] == "last_input")
    assert any("no locatable token" in n for n in smap["notes"])
    art = {a["name"]: a for a in done["artifacts"]}
    rows = [json.loads(x) for x in c.get(f"/api/artifacts/{art['anchors.jsonl']['id']}").text.splitlines()]
    assert sum(1 for r in rows if r["anchor"] == "last_user_content" and r["index"] is None) == len(victims)
    assert all(r["reason"] for r in rows if r["index"] is None)
    stop(w)


def test_observed_contrast_refuses_a_preview_starter_check(env, tiny_adapter):
    c = TestClient(create_app(env))
    w = RunWorker(c.app.state.store)
    w.start()
    rec = load(w, tiny_adapter)
    starter = c.post("/api/runs", json={"kind": "starter_check", "subset": "preview",
                                        "decoding": {"max_new_tokens": 8}}).json()
    w.run_once()
    assert c.get(f"/api/runs/{starter['id']}").json()["state"] == "succeeded"
    run = scan(c, behavior_run_id=starter["id"]).json()
    w.run_once()
    smap = c.get(f"/api/runs/{run['id']}/signal-map").json()
    obs = [x for x in smap["contrasts"] if x["contrast"] == "observed"][0]
    assert obs["available"] is False and "not a complete full baseline" in obs["reason"]
    assert obs["behavior_run_id"] == starter["id"]
    assert not any(x["contrast"] == "observed" and x["status"] == "available" for x in smap["cells"])
    assert rec.fingerprint  # the same model produced both runs
    stop(w)


def test_attached_starter_check_from_another_model_fails_the_scan(env, tiny_adapter):
    c = TestClient(create_app(env))
    store = c.app.state.store
    w = RunWorker(store)
    w.start()
    load(w, tiny_adapter)
    starter = c.post("/api/runs", json={"kind": "starter_check", "subset": "preview", "decoding": {"max_new_tokens": 8}}).json()
    w.run_once()
    store.update_run_fields(starter["id"], model_fingerprint="0" * 64)
    run = scan(c, behavior_run_id=starter["id"]).json()
    w.run_once()
    done = c.get(f"/api/runs/{run['id']}").json()
    assert done["state"] == "failed" and "was recorded for model 000000000000" in done["error"]
    assert done["artifacts"] == []
    stop(w)


def test_signal_map_is_not_served_for_other_run_kinds(env):
    c = TestClient(create_app(env))
    fx = c.post("/api/runs", json={"kind": "fixture", "config": {"n_prompts": 2}}).json()
    r = c.get(f"/api/runs/{fx['id']}/signal-map")
    assert r.status_code == 409 and "not an activation scan" in r.json()["message"]
