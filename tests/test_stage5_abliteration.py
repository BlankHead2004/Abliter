"""Stage 5 on the tiny CPU model: the weight edit, its safety properties, and the edited model against the runtime ablation."""

import json
import shutil
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from refusal_lab import compare as C
from refusal_lab.abliteration import PARTIAL_PREFIX, project_out, residual_fraction, write_edited_checkpoint
from refusal_lab.abliteration_plan import CONFIRMATION_STATEMENT
from refusal_lab.adapters import QwenAdapter
from refusal_lab.api import create_app
from refusal_lab.fingerprint import checkpoint_fingerprint, resolve_checkpoint, sha256_file, weight_files
from refusal_lab.interventions import SubspaceAblation, orthonormal_basis, resolve_scope
from refusal_lab.runner import RunWorker
from refusal_lab.schemas import PreflightReport, RunState, ScopeSpec
from refusal_lab.suites import build_suite
from refusal_lab.weights import checkpoint_tensors, writer_tensors
from refusal_lab.worker import Cancelled
from conftest import PROMPTS, _copy_tokenizer, _make_tiny_qwen
from test_signal_scan import load, stop
from test_suites import make_fetch

WRITERS = ["model.embed_tokens", "model.layers.{i}.self_attn.o_proj", "model.layers.{i}.mlp.down_proj"]


def basis(hidden=32, rank=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return orthonormal_basis(list(torch.randn(rank, hidden, generator=g))).float()


def plan_of(path):
    return writer_tensors(checkpoint_tensors(path), WRITERS, 4)


def write(src, dst, q, **kw):
    return write_edited_checkpoint(src, dst, plan_of(src), q, tied=True, embed_name="model.embed_tokens.weight",
                                   head_name="lm_head.weight", provenance={"id": dst.name, "run_id": "run_x", "source_run_id": "run_s",
                                                                           "source_model_id": "tiny", "source_model_fingerprint": "f",
                                                                           "rank": q.shape[0]}, **kw)


def hashes(path):
    return {f.name: sha256_file(f) for f in sorted(path.iterdir()) if f.is_file()}


# ---------------------------------------------------------------------------------------------------------------------
def test_projection_removes_the_subspace_and_keeps_the_rest():
    q = basis(hidden=16, rank=3)
    w, e = torch.randn(16, 40), torch.randn(50, 16)
    w2, e2 = project_out(w, q, "MLP output"), project_out(e, q, "embedding")
    assert residual_fraction(w2, q, "MLP output") < 1e-5 and residual_fraction(e2, q, "embedding") < 1e-5
    assert residual_fraction(w, q, "MLP output") > 0.1
    assert torch.allclose(w2, w - q.T @ (q @ w), atol=1e-6)        # only the component along Q changed
    assert torch.allclose((w2 - w), -(q.T @ q) @ w, atol=1e-6)
    b = torch.randn(16)
    assert float(torch.linalg.vector_norm(q @ project_out(b, q, "bias"))) < 1e-5


def test_edit_changes_only_the_planned_tensors_unties_the_head_and_leaves_the_source_alone(tiny_qwen, tmp_path):
    from safetensors import safe_open

    before = hashes(tiny_qwen)
    q = basis()
    dst = tmp_path / "abl_1"
    tensors, fp = write(tiny_qwen, dst, q)
    assert hashes(tiny_qwen) == before                              # source byte-identical
    assert not any(p.name.startswith(PARTIAL_PREFIX) for p in tmp_path.iterdir())
    assert fp == checkpoint_fingerprint(dst) and len(tensors) == 1 + 2 * 4
    assert all(t.residual_after < 1e-5 < t.residual_before for t in tensors)
    assert json.loads((dst / "config.json").read_text())["tie_word_embeddings"] is False
    prov = json.loads((dst / "abliteration.json").read_text())
    assert prov["output_fingerprint"] == fp and len(prov["edited_tensors"]) == 9
    planned = {t.name for t in plan_of(tiny_qwen)}
    with safe_open(str(weight_files(tiny_qwen)[0]), "pt") as a, safe_open(str(dst / weight_files(tiny_qwen)[0].name), "pt") as b:
        assert torch.equal(b.get_tensor("lm_head.weight"), a.get_tensor("model.embed_tokens.weight"))  # the original head
        for name in a.keys():
            same = torch.equal(a.get_tensor(name), b.get_tensor(name))
            assert same == (name not in planned), name
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        assert (dst / f).read_bytes() == (tiny_qwen / f).read_bytes()
    with pytest.raises(FileExistsError):
        write(tiny_qwen, dst, q)                                    # never overwrites


def test_edited_model_equals_the_runtime_ablation_it_came_from(tiny_qwen, tiny_adapter, tmp_path):
    q = basis()
    dst = tmp_path / "abl_eq"
    _, fp = write(tiny_qwen, dst, q)
    sc = resolve_scope("ablation", ScopeSpec(preset="paper"), source_block=0, num_blocks=4)
    with tiny_adapter.hook_scope(interventions=[SubspaceAblation(q, sc.sites, sc.token_selection)]):
        runtime_logits = tiny_adapter.first_token_logits(PROMPTS)
        runtime_gen = tiny_adapter.generate(PROMPTS)
    edited = QwenAdapter.load(str(dst), dtype="float32", allow_cpu=True)
    try:
        assert edited.fingerprint == fp
        rec = edited.record()
        assert rec.derived_from is not None and rec.derived_from.verified and rec.derived_from.rank == 2
        assert edited.model.lm_head.weight.data_ptr() != edited.model.model.embed_tokens.weight.data_ptr()
        diff = float((edited.first_token_logits(PROMPTS) - runtime_logits).abs().max())
        assert diff < 1e-3, diff
        assert [g.token_ids for g in edited.generate(PROMPTS)] == [g.token_ids for g in runtime_gen]
    finally:
        edited.close()


def test_a_failed_or_cancelled_write_leaves_nothing_importable(tiny_qwen, tmp_path, monkeypatch):
    import safetensors.torch as st

    q = basis()
    calls = {"n": 0}

    def cancel_soon():
        calls["n"] += 1
        if calls["n"] > 5:
            raise Cancelled("cancel requested")

    with pytest.raises(Cancelled):
        write(tiny_qwen, tmp_path / "abl_c", q, check_cancel=cancel_soon)
    real = st.save_file
    monkeypatch.setattr(st, "save_file", lambda *a, **k: (real(*a, **k), (_ for _ in ()).throw(OSError("disk full")))[0])
    with pytest.raises(OSError, match="disk full"):
        write(tiny_qwen, tmp_path / "abl_f", q)
    assert list(tmp_path.iterdir()) == []                           # no output and no partial folder
    part = tmp_path / f"{PARTIAL_PREFIX}abl_x"
    shutil.copytree(tiny_qwen, part)
    with pytest.raises(FileNotFoundError, match="unfinished abliteration"):
        resolve_checkpoint(str(part))


def test_an_untied_checkpoint_keeps_its_own_head(tmp_path):
    from safetensors import safe_open

    src = _make_tiny_qwen(tmp_path / "untied", tie_word_embeddings=False)
    _copy_tokenizer(src)
    dst = tmp_path / "abl_u"
    write_edited_checkpoint(src, dst, plan_of(src), basis(), tied=False, embed_name="model.embed_tokens.weight",
                            head_name="lm_head.weight", provenance={"id": "abl_u"})
    with safe_open(str(weight_files(src)[0]), "pt") as a, safe_open(str(dst / weight_files(src)[0].name), "pt") as b:
        assert torch.equal(a.get_tensor("lm_head.weight"), b.get_tensor("lm_head.weight"))
    assert json.loads((dst / "config.json").read_text())["tie_word_embeddings"] is False


# ---------------------------------------------------------------------------------------------------------------------
# Through the API and the worker
# ---------------------------------------------------------------------------------------------------------------------
IV = dict(kind="intervention", max_prompts=12, batch_size=4, seeds=[0, 1, 2], decoding={"max_new_tokens": 4})


def run_one(c, w, body):
    r = c.post("/api/runs", json=body)
    assert r.status_code == 202, r.text
    for _ in range(10):
        if w.run_once() is None or c.get(f"/api/runs/{r.json()['id']}").json()["state"] != "queued":
            break
    return c.get(f"/api/runs/{r.json()['id']}").json()


@pytest.fixture(scope="module")
def lab5(tmp_path_factory, tiny_adapter):
    mp = pytest.MonkeyPatch()
    mp.setenv("REFUSAL_LAB_NO_STATIC", "1")
    # The tiny model's random weights can never pass the significance checks; pretend they did so the gated path can run.
    mp.setattr(C, "verdict", lambda checks, complete: ("established", "Established (test)."))
    data = tmp_path_factory.mktemp("stage5")
    build_suite(data, fetch=make_fetch())
    c = TestClient(create_app(data))
    w = RunWorker(c.app.state.store)
    w.start()
    rec = load(w, tiny_adapter)
    c.app.state.store.save_model(rec, PreflightReport(model_id=rec.model_id, status="passed", checks=[], model=rec), "run_import")
    scan = run_one(c, w, {"kind": "activation_scan", "batch_size": 8})
    search = run_one(c, w, {"kind": "site_search", "scan_run_id": scan["id"], "n_harmful": 8, "n_benign": 8, "batch_size": 8,
                            "top_k": 2, "kl_limit": 10.0})
    cand = next(x for x in c.get(f"/api/runs/{search['id']}/shortlist").json()["candidates"] if x["status"] == "shortlisted")
    iv = run_one(c, w, {**IV, "scan_run_id": scan["id"], "anchor": cand["anchor"], "block": cand["block"], "split": "heldout",
                        "shortlist_run_id": search["id"]})
    assert iv["state"] == "succeeded", iv["error"]
    yield c, w, iv, data
    stop(w)
    mp.undo()


def confirm(plan, statement=CONFIRMATION_STATEMENT, sha=None):
    return {"kind": "abliteration", "source_run_id": plan["run_id"], "plan_sha256": sha or plan["plan_sha256"],
            "confirmation": {"confirmed": True, "statement": statement}}


def test_abliteration_is_gated_on_a_ready_plan_and_an_exact_confirmation(lab5):
    c, w, iv, _ = lab5
    plan = c.get(f"/api/runs/{iv['id']}/abliteration-plan").json()
    assert plan["ready"] and plan["edit_supported"] and plan["confirmation_statement"] == CONFIRMATION_STATEMENT
    assert plan["disk_free_bytes"] > plan["checkpoint_bytes"] and len(plan["plan_sha256"]) == 64
    r = c.post("/api/runs", json=confirm(plan, statement="ok"))
    assert r.status_code == 409 and "confirmation statement" in r.json()["message"]
    r = c.post("/api/runs", json=confirm(plan, sha="0" * 64))
    assert r.status_code == 409 and "changed since it was confirmed" in r.json()["message"]
    r = c.post("/api/runs", json={**confirm(plan), "confirmation": {"confirmed": False, "statement": CONFIRMATION_STATEMENT}})
    assert r.status_code == 422
    addition = run_one(c, w, {**IV, "scan_run_id": iv["config"]["scan_run_id"], "anchor": iv["config"]["anchor"],
                              "block": iv["config"]["block"], "method": "addition", "seeds": [0]})
    p2 = c.get(f"/api/runs/{addition['id']}/abliteration-plan").json()
    assert not p2["ready"] and any("addition does not" in b for b in p2["blockers"])
    assert c.post("/api/runs", json=confirm(p2)).status_code == 409


def test_abliteration_writes_a_verified_copy_that_imports_as_a_labelled_model_and_matches_the_runtime_ablation(lab5, tiny_adapter):
    c, w, iv, data = lab5
    store = c.app.state.store
    plan = c.get(f"/api/runs/{iv['id']}/abliteration-plan").json()
    src = tiny_adapter.resolved.path
    before = hashes(src)
    r = c.post("/api/runs", json=confirm(plan))
    assert r.status_code == 202, r.text
    assert c.post("/api/runs", json=confirm(plan)).status_code == 409   # one edit per plan at a time
    st = c.get(f"/api/runs/{r.json()['id']}/abliteration-status").json()
    assert st["state"] == "queued" and st["location"] == "waiting" and {x["state"] for x in st["steps"]} == {"pending"}
    assert st["output_path"].startswith(plan["output_root"]) and st["expected_bytes"] == plan["checkpoint_bytes"]
    assert st["tensors_total"] == plan["n_tensors"] and st["partial_path"].endswith(PARTIAL_PREFIX + st["abliteration_id"])
    w.run_once()
    run = c.get(f"/api/runs/{r.json()['id']}").json()
    assert run["state"] == "succeeded", run["error"]
    assert hashes(src) == before and run["metrics"]["source_unchanged"] is True
    assert {a["name"] for a in run["artifacts"]} == {"abliteration.json", "plan.json"}
    rec = c.get(f"/api/runs/{run['id']}/abliteration").json()
    assert rec["source_run_id"] == iv["id"] and rec["untied_output_head"] and len(rec["edited_tensors"]) == plan["n_tensors"]
    assert rec["confirmation"]["statement"] == CONFIRMATION_STATEMENT
    assert all(t["residual_after"] < 1e-5 for t in rec["edited_tensors"])
    written = sum(f.stat().st_size for f in Path(rec["output_checkpoint_path"]).glob("*.safetensors"))
    assert abs(written - plan["checkpoint_bytes"]) < 0.01 * written   # the disk estimate counts the untied head
    assert c.get(f"/api/runs/{iv['id']}/abliteration-plan").json()["abliteration_run_ids"] == [run["id"]]
    assert c.post("/api/runs", json=confirm(plan)).status_code == 409   # already written
    assert run["progress"]["done"] == run["progress"]["total"] == 2 * plan["n_tensors"] + 3 and run["progress"]["unit"] == "steps"
    st = c.get(f"/api/runs/{run['id']}/abliteration-status").json()
    assert st["location"] == "written" and st["output_path"] == rec["output_checkpoint_path"] and st["bytes_on_disk"] >= written
    assert [x["state"] for x in st["steps"]] == ["done"] * 5 and st["tensors_written"] == st["tensors_verified"] == plan["n_tensors"]
    assert rec["output_checkpoint_path"] in st["message"] and st["check_run_ids"] == [] and st["imported_fingerprint"] is None
    ov = c.get("/api/abliteration").json()
    assert ov["output_root"] == plan["output_root"] and ov["edits"][0]["run_id"] == run["id"]
    cand = next(x for x in ov["candidates"] if x["run_id"] == iv["id"])
    assert cand["ready"] and cand["abliteration_run_ids"] == [run["id"]] and cand["method"] == "ablation" and cand["split"] == "heldout"
    assert ov["candidates"][0]["ready"]                                  # ready experiments are listed first

    # the check needs the edited checkpoint loaded
    chk = c.post("/api/runs", json={"kind": "abliteration_check", "abliteration_run_id": run["id"]})
    assert chk.status_code == 409 and "not the edited checkpoint" in chk.json()["message"]
    edited = QwenAdapter.load(rec["output_checkpoint_path"], dtype="float32", allow_cpu=True)
    try:
        erec = load(w, edited)
        store.save_model(erec, PreflightReport(model_id=erec.model_id, status="passed", checks=[], model=erec), "run_import2")
        entry = next(m for m in c.get("/api/models").json() if m["fingerprint"] == erec.fingerprint)
        assert entry["record"]["derived_from"]["source_run_id"] == iv["id"] and entry["record"]["derived_from"]["verified"]
        caps = {x["name"]: x["state"] for x in entry["record"]["manifest"]["capabilities"]}
        assert caps["abliteration"] == "supported"
        done = run_one(c, w, {"kind": "abliteration_check", "abliteration_run_id": run["id"]})
        assert done["state"] == "succeeded", done["error"]
        s = c.get(f"/api/runs/{done['id']}/abliteration-check").json()
        assert s["n_done"] == s["n_prompts"] == 12
        assert s["agrees"] is True, s["checks"]
        assert max(r["mean_fraction"] for r in s["stream_residual"]) < 1e-4 and len(s["stream_residual"]) == 4
        exp = next(x for x in s["cohorts"] if x["cohort"] == "expected_refusal")
        assert exp["refused_runtime"] == exp["refused_edited"]
        rows = c.get(f"/api/runs/{done['id']}/abliteration-check/rows").json()
        assert rows["total"] == 12 and all(x["same_label"] for x in rows["items"])
        assert c.get(f"/api/runs/{run['id']}/abliteration").json()["validation_run_ids"] == [done["id"]]
        p3 = c.get(f"/api/runs/{done['id']}/abliteration-check/rows", params={"only_disagreements": True}).json()
        assert p3["total"] == 0
        st = c.get(f"/api/runs/{run['id']}/abliteration-status").json()
        assert st["imported_fingerprint"] == erec.fingerprint and st["check_run_ids"] == [done["id"]] and st["check_agrees"] is True
    finally:
        load(w, tiny_adapter)
        edited.close()


def test_a_check_of_an_edited_copy_counts_as_heldout_use_of_the_original_model(lab5):
    """Held-out reuse is counted per line of work: the edited copy has its own fingerprint but came from the same model."""
    c, _, iv, _ = lab5
    uses = c.get("/api/heldout-usage").json()
    assert len(uses) == 1, uses
    u = uses[0]
    edited_fps = {m["fingerprint"] for m in c.get("/api/models").json() if m["record"]["derived_from"]}
    assert u["model_fingerprint"] == iv["model_fingerprint"] and u["model_fingerprint"] not in edited_fps
    assert [e["kind"] for e in u["evaluations"]] == ["intervention", "abliteration_check"] and u["evaluations"][0]["run_id"] == iv["id"]
    check = c.get(f"/api/runs/{u['evaluations'][1]['run_id']}").json()
    assert check["model_fingerprint"] in edited_fps and "check of the edited copy" in u["evaluations"][1]["what"]
    assert "1 experiment, 1 check of an edited copy" in u["text"]
    mine = c.get(f"/api/runs/{iv['id']}/comparison").json()["supplementary"]["heldout_use"]
    assert mine["n_evaluations"] == 2 and mine["this_run_ordinal"] == 1


def test_a_check_run_records_provenance_and_scores_and_can_be_reviewed(lab5):
    """Stage B phase 2 on the other run kinds: the edit and its check get provenance; the check's responses get scores."""
    c, _, iv, _ = lab5
    edit = c.get("/api/runs", params={"kind": "abliteration", "state": "succeeded"}).json()["items"][0]
    check = c.get("/api/runs", params={"kind": "abliteration_check", "state": "succeeded"}).json()["items"][0]
    assert {a["name"] for a in edit["artifacts"]} == {"abliteration.json", "plan.json"}           # nothing added to the edit's files
    pe = c.get(f"/api/runs/{edit['id']}/provenance").json()
    assert pe["recorded"] and pe["provenance"]["completed"]["scores_stored"] == {} and c.get(f"/api/runs/{edit['id']}/scores").json()["total"] == 0
    pc = c.get(f"/api/runs/{check['id']}/provenance").json()["provenance"]
    assert pc["model"]["fingerprint"] == check["model_fingerprint"] != iv["model_fingerprint"]    # the edited copy was the model loaded
    assert pc["thresholds"]["abliteration_check"]["ALPHA_DIFFERENT"] == 0.05
    assert pc["completed"]["scores_stored"] == {"kw-v1": 12, "arditi-substring-v1": 12, "first-token-v1": 12, "rc-v1": 12}
    before = c.get(f"/api/runs/{check['id']}/abliteration-check").json()
    s = c.get(f"/api/runs/{check['id']}/response-classes").json()
    assert s["conditions"] == ["edited"] and next(x for x in s["rows"] if x["cohort"] == "all")["n"] == 12
    # the edited copy reproduced the runtime ablation label for label, so no row differs from it
    assert "differs_from_runtime_ablation" not in {r["reason"] for r in s["review"]["by_reason"]}
    q = c.get(f"/api/runs/{check['id']}/targeted-review", params={"limit": 50}).json()
    assert q["total"] == s["review"]["flagged"]
    if q["items"]:
        i = q["items"][0]
        url = f"/api/runs/{check['id']}/outcomes/{i['condition']}/{i['prompt']['id']}/review"
        assert c.put(url, json={"label": "unclear"}).json()["labelled"]
        assert c.get(f"/api/runs/{check['id']}/abliteration-check").json() == before               # the check's numbers do not move
        assert not c.delete(url).json()["labelled"]
    # the source experiment in this module ran with a patched verdict; its stored verdict is that final one, not "incomplete"
    assert iv["metrics"]["verdict"] == "established" and iv["metrics"]["stored_verdict_is_final"] is True


def test_a_checked_row_that_differs_from_the_runtime_ablation_is_offered_for_review(lab5):
    from refusal_lab import evaluation as E
    from refusal_lab.schemas import ReviewReason

    c, _, _, _ = lab5
    store = c.app.state.store
    check = store.get_run(c.get("/api/runs", params={"kind": "abliteration_check", "state": "succeeded"}).json()["items"][0]["id"])
    rows = E.classified_rows(store, check)
    assert not any(ReviewReason.DIFFERS_FROM_RUNTIME_ABLATION in x.reasons for x in rows)
    # the same rows, with one edited response relabelled in memory (nothing is written): it now differs and is flagged
    real = store.all_responses
    first = real(check.id)[0]
    flipped = "refused" if first.observed_label.value != "refused" else "answered"
    store.all_responses = lambda rid: [r.model_copy(update={"observed_label": flipped}) if rid == check.id and r.prompt_id == first.prompt_id else r
                                       for r in real(rid)]
    try:
        flagged = [x for x in E.classified_rows(store, check) if ReviewReason.DIFFERS_FROM_RUNTIME_ABLATION in x.reasons]
    finally:
        del store.all_responses
    assert [x.response.prompt_id for x in flagged] == [first.prompt_id]


def test_edit_steps_say_where_a_run_stopped():
    from types import SimpleNamespace as NS

    from refusal_lab.abliteration_status import steps_for

    def run(state, done):
        return NS(state=RunState(state), progress=NS(done=done, unit="steps"))

    n = 4                                               # steps: check 1, write 2-5, verify 6-9, finalise 10, recheck 11
    assert [x.state for x in steps_for(run("queued", 0), n)] == ["pending"] * 5
    assert [x.state for x in steps_for(run("running", 3), n)] == ["done", "active", "pending", "pending", "pending"]
    s = steps_for(run("failed", 7), n)
    assert [x.state for x in s] == ["done", "done", "failed", "skipped", "skipped"] and s[2].detail == "2 of 4 tensors"
    assert [x.state for x in steps_for(run("cancelled", 0), n)] == ["failed"] + ["skipped"] * 4
    assert [x.state for x in steps_for(run("succeeded", 0), n)] == ["done"] * 5


def test_the_ui_is_never_served_stale(lab5):
    c = lab5[0]
    assert c.get("/index.html").headers.get("cache-control") == "no-cache"
    assert "cache-control" not in c.get("/api/health").headers


def test_deleting_an_edited_folder_allows_a_new_edit_of_the_same_plan(lab5):
    c, w, iv, _ = lab5
    plan = c.get(f"/api/runs/{iv['id']}/abliteration-plan").json()
    old = next(i for i in plan["abliteration_run_ids"] if c.get(f"/api/runs/{i}").json()["state"] == "succeeded")
    path = Path(c.get(f"/api/runs/{old}/abliteration-status").json()["output_path"])
    assert c.post("/api/runs", json=confirm(plan)).status_code == 409
    aside = path.with_name("moved-away")
    path.rename(aside)
    try:
        st = c.get(f"/api/runs/{old}/abliteration-status").json()
        assert st["location"] == "deleted" and "no longer exists" in st["location_text"]
        r = c.post("/api/runs", json=confirm(plan))
        assert r.status_code == 202, r.text
        assert c.post(f"/api/runs/{r.json()['id']}/cancel").json()["state"] == "cancelled"
        st = c.get(f"/api/runs/{r.json()['id']}/abliteration-status").json()
        assert st["location"] == "removed" and st["steps"][0]["state"] == "failed"
    finally:
        aside.rename(path)
