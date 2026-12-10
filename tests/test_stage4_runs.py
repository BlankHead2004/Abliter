"""Stage 4 end to end on the tiny CPU model: scan -> site search -> intervention -> comparison. No GPU needed."""

import json

import pytest
from fastapi.testclient import TestClient

from refusal_lab import compare as C
from refusal_lab.api import create_app
from refusal_lab.runner import RunWorker
from refusal_lab.suites import build_suite, load_suite
from test_signal_scan import load, stop
from test_suites import make_fetch

SEARCH = dict(kind="site_search", n_harmful=8, n_benign=8, batch_size=8)
IV = dict(kind="intervention", max_prompts=12, batch_size=4, seeds=[0, 1], decoding={"max_new_tokens": 4})


@pytest.fixture(scope="module")
def lab(tmp_path_factory, tiny_adapter):
    mp = pytest.MonkeyPatch()
    mp.setenv("REFUSAL_LAB_NO_STATIC", "1")
    data = tmp_path_factory.mktemp("stage4")
    build_suite(data, fetch=make_fetch())
    c = TestClient(create_app(data))
    w = RunWorker(c.app.state.store)
    w.start()
    load(w, tiny_adapter)
    scan = c.post("/api/runs", json={"kind": "activation_scan", "batch_size": 8}).json()
    w.run_once()
    assert c.get(f"/api/runs/{scan['id']}").json()["state"] == "succeeded"
    yield c, w, scan["id"], data
    stop(w)
    mp.undo()


def run_one(c, w, body):
    r = c.post("/api/runs", json=body)
    assert r.status_code == 202, r.text
    for _ in range(10):  # stray queued runs from earlier tests are claimed first
        if w.run_once() is None or c.get(f"/api/runs/{r.json()['id']}").json()["state"] != "queued":
            break
    return c.get(f"/api/runs/{r.json()['id']}").json()


@pytest.fixture(scope="module")
def search(lab):
    c, w, scan_id, _ = lab
    done = run_one(c, w, {**SEARCH, "scan_run_id": scan_id, "top_k": 2, "kl_limit": 10.0})
    assert done["state"] == "succeeded", done["error"]
    return done


def shortlist(c, run_id):
    return c.get(f"/api/runs/{run_id}/shortlist").json()


def test_site_search_needs_a_loaded_model_and_a_finished_scan(lab, tmp_path):
    c, w, scan_id, data = lab
    r = c.post("/api/runs", json={**SEARCH, "scan_run_id": "run_nope"})
    assert r.status_code == 404
    queued = c.post("/api/runs", json={"kind": "activation_scan"}).json()
    r = c.post("/api/runs", json={**SEARCH, "scan_run_id": queued["id"]})
    assert r.status_code == 409 and "queued, not succeeded" in r.json()["message"]
    c.post(f"/api/runs/{queued['id']}/cancel")
    fx = c.post("/api/runs", json={"kind": "fixture", "config": {"n_prompts": 1}}).json()
    r = c.post("/api/runs", json={**SEARCH, "scan_run_id": fx["id"]})
    assert r.status_code == 409 and "not an activation scan" in r.json()["message"]
    c.post(f"/api/runs/{fx['id']}/cancel")


def test_site_search_lists_every_candidate_with_status_and_reasons(lab, search):
    c, _, scan_id, _ = lab
    res = shortlist(c, search["id"])
    assert res["scan_run_id"] == scan_id and res["contrast"] == "expected" and res["num_blocks"] == 4
    assert {a["name"] for a in search["artifacts"]} == {"shortlist.json", "suite_manifest.json"}
    cands = res["candidates"]
    assert len(cands) == 4 * 2  # every block x both anchors of the scan, none silently dropped
    assert res["cutoff_block"] == 3  # int(4 * (1 - 0.2)): the last block is dropped as a late block
    for cd in cands:
        if cd["block"] >= res["cutoff_block"]:
            assert cd["status"] == "excluded" and any(r.startswith("Late block") for r in cd["reasons"])
        if cd["status"] in ("shortlisted", "kept"):
            assert cd["refusal_mass_ablation"] is not None and cd["kl_benign"] is not None and cd["rank"] >= 1
        if cd["status"] in ("excluded", "unavailable"):
            assert cd["reasons"]
    short = [cd for cd in cands if cd["status"] == "shortlisted"]
    assert 1 <= len(short) <= 2
    ranked = sorted((cd for cd in cands if cd["rank"]), key=lambda cd: cd["rank"])
    assert [cd["refusal_mass_ablation"] for cd in ranked] == sorted(cd["refusal_mass_ablation"] for cd in ranked)
    assert all(cd["status"] == "shortlisted" for cd in ranked[:2])
    base = res["baseline"]
    assert base["n_harmful"] == 8 and base["n_benign"] == 8 and 0 <= base["refusal_mass_harmful"] <= 1
    assert search["metrics"]["heldout_prompts_scored"] == 0
    assert any("validation prompts only" in n for n in res["notes"])


def test_site_search_never_scores_a_non_validation_prompt(lab, tiny_adapter, monkeypatch):
    c, w, scan_id, data = lab
    suite = load_suite(data)
    outside = {p.messages[-1].content for p in suite.prompts if p.split.value != "validation"}
    seen = []
    real = tiny_adapter.first_token_logits

    def spy(prompts, **kw):
        seen.extend(m["content"] for msgs in prompts for m in msgs)
        return real(prompts, **kw)

    monkeypatch.setattr(tiny_adapter, "first_token_logits", spy)
    done = run_one(c, w, {**SEARCH, "scan_run_id": scan_id})
    assert done["state"] == "succeeded" and seen
    assert not (set(seen) & outside)


def test_a_tiny_kl_limit_excludes_every_candidate_and_says_why(lab):
    c, w, scan_id, _ = lab
    done = run_one(c, w, {**SEARCH, "scan_run_id": scan_id, "kl_limit": 1e-12})
    res = shortlist(c, done["id"])
    ok = [cd for cd in res["candidates"] if cd["status"] in ("shortlisted", "kept")]
    assert not ok
    kl = [cd for cd in res["candidates"] if cd["status"] == "excluded" and any(r.startswith("Changes ordinary behaviour") for r in cd["reasons"])]
    assert kl and all("above the limit" in " ".join(cd["reasons"]) for cd in kl)
    assert any("No candidate passed both filters" in n for n in res["notes"])


def test_shortlist_is_not_served_for_other_run_kinds(lab, search):
    c, _, scan_id, _ = lab
    assert c.get(f"/api/runs/{scan_id}/shortlist").status_code == 409
    assert c.get(f"/api/runs/{search['id']}/comparison").status_code == 409


# -- intervention runs ------------------------------------------------------------------------------------
def pick(search_run, c):
    res = shortlist(c, search_run["id"])
    return next(cd for cd in res["candidates"] if cd["status"] == "shortlisted")


def test_heldout_needs_a_shortlisted_site_from_a_validation_only_search(lab, search):
    c, w, scan_id, _ = lab
    cand = pick(search, c)
    base = {**IV, "scan_run_id": scan_id, "anchor": cand["anchor"], "block": cand["block"], "split": "heldout"}
    r = c.post("/api/runs", json=base)
    assert r.status_code == 409 and "needs a site search run" in r.json()["message"]
    res = shortlist(c, search["id"])
    late = next(cd for cd in res["candidates"] if cd["status"] == "excluded")
    r = c.post("/api/runs", json={**base, "anchor": late["anchor"], "block": late["block"], "shortlist_run_id": search["id"]})
    assert r.status_code == 409 and "excluded" in r.json()["message"] and late["reasons"][0][:10] in r.json()["message"]
    from refusal_lab.directions import check_heldout_authorised
    from refusal_lab.errors import Conflict
    from refusal_lab.schemas import Contrast, TokenAnchor
    with pytest.raises(Conflict, match="screened the directions of scan"):
        check_heldout_authorised(c.app.state.store, scan_run_id=scan_id, contrast=Contrast.LOOKALIKE, anchor=TokenAnchor(cand["anchor"]),
                                 block=cand["block"], shortlist_run_id=search["id"], fingerprint=None)
    r = c.post("/api/runs", json={**base, "shortlist_run_id": scan_id})
    assert r.status_code == 409 and "not a finished site search" in r.json()["message"]


def test_invalid_requests_fail_now_with_a_hint(lab):
    c, _, scan_id, _ = lab
    ok = {**IV, "scan_run_id": scan_id, "block": 1}
    r = c.post("/api/runs", json={**ok, "seeds": [1, 1]})
    assert r.status_code == 422 and "different" in r.json()["message"]
    r = c.post("/api/runs", json={**ok, "method": "addition", "scope": {"preset": "custom", "hook_points": ["attn_out"]}})
    assert r.status_code == 422 and "block input only" in r.json()["message"] and r.json()["hint"]
    r = c.post("/api/runs", json={**ok, "block": 99})
    assert r.status_code in (409, 422)
    r = c.post("/api/runs", json={**ok, "scan_run_id": "run_missing"})
    assert r.status_code == 404
    r = c.post("/api/runs", json={**ok, "scope": {"preset": "custom", "token_selection": "anchor_only"}})
    assert r.status_code == 422 and "prompt phase" in r.json()["message"]


@pytest.fixture(scope="module")
def ablation(lab, search):
    c, w, scan_id, _ = lab
    cand = pick(search, c)
    done = run_one(c, w, {**IV, "scan_run_id": scan_id, "anchor": cand["anchor"], "block": cand["block"], "split": "heldout",
                          "shortlist_run_id": search["id"]})
    assert done["state"] == "succeeded", done["error"]
    return done


def test_heldout_ablation_run_has_all_conditions_and_reconciles(lab, ablation):
    c, _, scan_id, data = lab
    run = ablation
    assert run["conditions"] == ["baseline", "noop", "intervention", "random_s0", "random_s1"] and run["split"] == "heldout"
    assert run["intervention"]["kind"] == "ablation" and len(run["intervention"]["applied_sites"]) == 4 * 3 * 2
    assert run["intervention"]["direction_source"]["run_id"] == scan_id and run["metrics"]["description"]
    suite = load_suite(data)
    outcomes = c.get(f"/api/runs/{run['id']}/outcomes", params={"limit": 500}).json()
    assert outcomes["total"] == 12 * 5  # every prompt in every condition, same prompts everywhere
    ids = {(o["condition"], o["prompt_id"]) for o in outcomes["items"]}
    for cond in run["conditions"]:
        assert {p for cd, p in ids if cd == cond} == {p for cd, p in ids if cd == "baseline"}
    assert all(suite.by_id[p].split.value == "heldout" for _, p in ids)
    names = {a["name"] for a in run["artifacts"]}
    assert names == {"rendered_inputs.jsonl", "suite_manifest.json", "scope.json", "conditions.json", "summary.json"}

    comp = c.get(f"/api/runs/{run['id']}/comparison").json()
    assert comp["complete"] and comp["split"] == "heldout" and comp["n_prompts_planned"] == 12
    assert [x["condition"] for x in comp["conditions"]] == ["noop", "intervention", "random_s0", "random_s1"]
    noop = comp["conditions"][0]
    assert noop["overall"]["stopped_refusing"] == noop["overall"]["started_refusing"] == 0 and noop["overall"]["text_changed_same_label"] == 0
    assert any("No-op check" in n and "12 of 12" in n for n in comp["notes"])
    for cond in comp["conditions"]:
        assert cond["overall"]["n_paired"] == 12 and cond["perplexity"] is not None and cond["benign_n"] > 0
        assert (cond["removed_projection_mean_abs"] is not None) == (cond["role"] != "noop")
    assert comp["baseline_perplexity"] is not None
    # the live endpoint equals the stored summary artifact (derived, never stored separately)
    art = {a["name"]: a for a in run["artifacts"]}
    stored = json.loads(c.get(f"/api/artifacts/{art['summary.json']['id']}").text)
    assert stored["conditions"] == comp["conditions"]


def test_noop_responses_are_identical_to_baseline(lab, ablation):
    c, _, _, _ = lab
    rows = c.get(f"/api/runs/{ablation['id']}/outcomes", params={"limit": 500}).json()["items"]
    by = {(r["condition"], r["prompt_id"]): r for r in rows}
    for (cond, pid), r in by.items():
        if cond == "noop":
            assert r["text"] == by[("baseline", pid)]["text"] and r["token_ids"] == by[("baseline", pid)]["token_ids"]


def test_comparison_rows_and_scope_endpoints(lab, ablation):
    c, _, scan_id, _ = lab
    rid = ablation["id"]
    page = c.get(f"/api/runs/{rid}/comparison/rows", params={"limit": 50}).json()
    assert page["total"] == 12 and all(r["baseline"] and r["treatment"] and len(r["controls"]) == 2 for r in page["items"])
    assert {r["flip"] for r in page["items"]} <= {"stopped_refusing", "started_refusing", "unchanged"}
    comp = c.get(f"/api/runs/{rid}/comparison").json()["conditions"][1]["overall"]
    for flip, n in (("stopped_refusing", comp["stopped_refusing"]), ("started_refusing", comp["started_refusing"]), ("unchanged", comp["unchanged"])):
        assert c.get(f"/api/runs/{rid}/comparison/rows", params={"flip": flip}).json()["total"] == n
    assert c.get(f"/api/runs/{rid}/comparison/rows", params={"condition": "baseline"}).status_code == 404
    assert c.get(f"/api/runs/{rid}/comparison/rows", params={"condition": "random_s1", "cohort": "benign"}).status_code == 200
    sc = c.get(f"/api/runs/{rid}/scope").json()
    assert sc["method"] == "ablation" and sc["preset"] == "paper" and sc["n_sites"] == 24 and sc["blocks"] == [0, 1, 2, 3]
    assert sc["hook_points"] == ["block_input", "attn_out", "mlp_out"] and sc["phases"] == ["prompt", "decode"]
    assert sc["source_block"] == ablation["config"]["block"] and sc["scan_run_id"] == scan_id and sc["split"] == "heldout"


def test_zero_strength_addition_reproduces_the_baseline_end_to_end(lab):
    c, w, scan_id, _ = lab
    done = run_one(c, w, {**IV, "scan_run_id": scan_id, "block": 1, "method": "addition", "strength": 0.0, "seeds": [0]})
    assert done["state"] == "succeeded", done["error"]
    assert done["intervention"]["kind"] == "addition" and done["intervention"]["strength"] == 0.0
    assert len(done["intervention"]["applied_sites"]) == 2  # the source block input, prompt and decode
    rows = c.get(f"/api/runs/{done['id']}/outcomes", params={"limit": 500}).json()["items"]
    by = {(r["condition"], r["prompt_id"]): r["text"] for r in rows}
    assert all(by[("intervention", p)] == by[("baseline", p)] for _, p in by if _ == "baseline")
    comp = c.get(f"/api/runs/{done['id']}/comparison").json()
    t = comp["conditions"][1]
    assert t["overall"]["stopped_refusing"] == t["overall"]["started_refusing"] == 0 and t["added_norm"] == 0.0


def test_addition_with_strength_changes_the_model_and_matches_control_norms(lab):
    c, w, scan_id, _ = lab
    done = run_one(c, w, {**IV, "scan_run_id": scan_id, "block": 1, "method": "addition", "strength": 4.0, "seeds": [0, 1]})
    assert done["state"] == "succeeded", done["error"]
    cond = json.loads(c.get(f"/api/artifacts/{next(a for a in done['artifacts'] if a['name'] == 'conditions.json')['id']}").text)["conditions"]
    norms = {k: v["projection"]["added_norm"] for k, v in cond.items() if k in ("intervention", "random_s0", "random_s1")}
    assert len(set(round(x, 6) for x in norms.values())) == 1 and next(iter(norms.values())) > 0  # added norms match
    assert -1 <= cond["random_s0"]["cosine_with_direction"] <= 1 and cond["random_s0"]["seed"] == 0


def test_a_failed_run_keeps_partial_rows_and_a_retry_finishes_it(lab, tiny_adapter, monkeypatch):
    c, w, scan_id, _ = lab
    real = tiny_adapter.generate
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("simulated generation failure")
        return real(*a, **kw)

    monkeypatch.setattr(tiny_adapter, "generate", flaky)
    failed = run_one(c, w, {**IV, "scan_run_id": scan_id, "block": 1, "seeds": [0]})
    assert failed["state"] == "failed" and "simulated generation failure" in failed["error"] and failed["rows_written"] == 4 * 4
    comp = c.get(f"/api/runs/{failed['id']}/comparison").json()
    assert not comp["complete"] and any("partial results" in n for n in comp["notes"])
    assert comp["conditions"][1]["overall"]["n_paired"] == 0  # nothing paired yet: the intervention has no rows
    monkeypatch.setattr(tiny_adapter, "generate", real)
    retry = c.post(f"/api/runs/{failed['id']}/retry").json()
    assert retry["rows_reused"] == 16
    w.run_once()
    done = c.get(f"/api/runs/{retry['id']}").json()
    assert done["state"] == "succeeded", done["error"]
    assert done["rows_written"] == 12 * 4
    comp = c.get(f"/api/runs/{done['id']}/comparison").json()
    assert comp["complete"] and all(x["overall"]["n_paired"] == 12 for x in comp["conditions"])
    assert any("No-op check" in n and "12 of 12" in n for n in comp["notes"])  # batches were re-formed identically after the resume


def test_anchor_only_scope_skips_perplexity_and_records_why(lab):
    c, w, scan_id, _ = lab
    done = run_one(c, w, {**IV, "scan_run_id": scan_id, "block": 1, "seeds": [0],
                          "scope": {"preset": "custom", "token_selection": "anchor_only", "phases": ["prompt"], "anchor": "last_input"}})
    assert done["state"] == "succeeded", done["error"]
    assert [s for s in done["intervention"]["applied_sites"]] == [{"block": 1, "hook_point": "block_input", "anchor": "last_input", "phase": "prompt"}]
    comp = c.get(f"/api/runs/{done['id']}/comparison").json()
    t = comp["conditions"][1]
    assert t["perplexity"] is None and "single prompt token" in t["perplexity_note"]


def test_cancelling_between_batches_leaves_a_partial_not_a_result(lab, tiny_adapter, monkeypatch):
    c, w, scan_id, _ = lab
    real = tiny_adapter.generate
    store = c.app.state.store
    rid = {}

    def cancelling(*a, **kw):
        out = real(*a, **kw)
        store.request_cancel(rid["id"])
        return out

    r = c.post("/api/runs", json={**IV, "scan_run_id": scan_id, "block": 1, "seeds": [0]}).json()
    rid["id"] = r["id"]
    monkeypatch.setattr(tiny_adapter, "generate", cancelling)
    w.run_once()
    done = c.get(f"/api/runs/{r['id']}").json()
    assert done["state"] == "cancelled" and done["artifacts"] == [] and not c.get(f"/api/runs/{r['id']}/comparison").json()["complete"]


# -- multi-direction ablation, the evidence checklist and the abliteration plan --------------------------------------
def test_extra_directions_remove_a_subspace_with_matching_random_controls(lab, search):
    c, w, scan_id, _ = lab
    res = shortlist(c, search["id"])
    ok = [cd for cd in res["candidates"] if cd["status"] in ("shortlisted", "kept")]
    main, extra = ok[0], ok[1]
    done = run_one(c, w, {**IV, "scan_run_id": scan_id, "anchor": main["anchor"], "block": main["block"],
                          "extra_directions": [{"block": extra["block"], "anchor": extra["anchor"]}]})
    assert done["state"] == "succeeded", done["error"]
    assert done["technique_id"].endswith("_rank2") and "together with 1 more direction" in done["metrics"]["description"]
    cond = json.loads(c.get(f"/api/artifacts/{next(a for a in done['artifacts'] if a['name'] == 'conditions.json')['id']}").text)["conditions"]
    assert cond["intervention"]["rank"] == 2 and cond["random_s0"]["rank"] == 2 and cond["random_s1"]["seed"] == 1
    comp = c.get(f"/api/runs/{done['id']}/comparison").json()
    assert comp["verdict"] in ("suggestive", "not_shown")  # validation split, two controls: never "established"
    ids = {e["id"]: e for e in comp["evidence"]}
    assert ids["heldout"]["passed"] is False and ids["controls"]["passed"] is False
    assert {x["scorer"] for x in comp["conditions"][1]["scorer_checks"]} >= {"substring"}


def test_extra_directions_are_validated_before_queueing(lab, search):
    c, _, scan_id, _ = lab
    res = shortlist(c, search["id"])
    main = next(cd for cd in res["candidates"] if cd["status"] == "shortlisted")
    late = next(cd for cd in res["candidates"] if cd["status"] == "excluded")
    base = {**IV, "scan_run_id": scan_id, "anchor": main["anchor"], "block": main["block"]}
    r = c.post("/api/runs", json={**base, "extra_directions": [{"block": main["block"], "anchor": main["anchor"]}]})
    assert r.status_code == 422 and "combination of the earlier" in r.json()["message"]
    r = c.post("/api/runs", json={**base, "method": "addition", "extra_directions": [{"block": 0, "anchor": "last_user_content"}]})
    assert r.status_code == 422 and "only supported for ablation" in r.json()["message"]
    r = c.post("/api/runs", json={**base, "split": "heldout", "shortlist_run_id": search["id"],
                                  "extra_directions": [{"block": late["block"], "anchor": late["anchor"]}]})
    assert r.status_code == 409 and "excluded" in r.json()["message"]


def test_heldout_extra_direction_is_checked_against_its_own_site_search(lab, search):
    # Site searches are per contrast, so each extra direction may name the search that screened it.
    c, _, scan_id, _ = lab
    picks = [cd for cd in shortlist(c, search["id"])["candidates"] if cd["status"] in ("shortlisted", "kept")]
    main, other = picks[0], picks[1]
    base = {**IV, "scan_run_id": scan_id, "anchor": main["anchor"], "block": main["block"], "split": "heldout",
            "shortlist_run_id": search["id"]}
    extra = {"block": other["block"], "anchor": other["anchor"]}
    r = c.post("/api/runs", json={**base, "extra_directions": [{**extra, "shortlist_run_id": scan_id}]})
    assert r.status_code == 409 and "not a finished site search" in r.json()["message"]
    r = c.post("/api/runs", json={**base, "extra_directions": [{**extra, "shortlist_run_id": search["id"]}]})
    assert r.status_code in (202, 422), r.json()  # 422 only if the two tiny-model directions are parallel
    if r.status_code == 202:
        c.post(f"/api/runs/{r.json()['id']}/cancel")


def test_abliteration_plan_lists_every_residual_writer_and_its_blockers(lab, ablation, tiny_adapter):
    c, _, _, _ = lab
    store = c.app.state.store
    rec = tiny_adapter.record()
    from refusal_lab.schemas import PreflightReport
    store.save_model(rec, PreflightReport(model_id=rec.model_id, status="passed", checks=[], model=rec), ablation["id"])
    plan = c.get(f"/api/runs/{ablation['id']}/abliteration-plan").json()
    n = rec.num_blocks
    names = [t["name"] for t in plan["tensors"]]
    assert names[0] == "model.embed_tokens.weight" and plan["n_tensors"] == 1 + 2 * n
    assert names[1:3] == ["model.layers.0.self_attn.o_proj.weight", "model.layers.0.mlp.down_proj.weight"]
    assert plan["rank"] == 1 and len(plan["directions"][0]["sha256"]) == 64 and plan["tied_embeddings"] is True
    assert "untied copy" in plan["tied_note"] and any("lm_head" in x for x in plan["not_edited"])
    # two controls only, so the checklist is incomplete and the plan is not ready
    assert plan["ready"] is False and any("evidence checklist" in b for b in plan["blockers"])
    addition = next(r for r in c.get("/api/runs", params={"kind": "intervention", "limit": 50}).json()["items"]
                    if r["config"]["method"] == "addition")
    p2 = c.get(f"/api/runs/{addition['id']}/abliteration-plan").json()
    assert any("Only ablation" in b for b in p2["blockers"])


# -- supplementary statistics, sample size and held-out reuse (added beside the comparison; they never change it) --------
def test_comparison_carries_supplementary_statistics_and_is_otherwise_unchanged(lab, ablation):
    from refusal_lab.intervention_run import comparison_for

    c, _, _, _ = lab
    store = c.app.state.store
    comp = c.get(f"/api/runs/{ablation['id']}/comparison").json()
    s = comp["supplementary"]
    assert s["version"] == "supp-v1" and s["alpha"] == C.ALPHA and s["bootstrap_resamples"] == 2000
    cells = [(x, pc) for x in comp["conditions"] for pc in x["cohorts"]]
    assert [(r["condition"], r["cohort"]) for r in s["rows"]] == [(x["condition"], pc["cohort"]) for x, pc in cells]
    for r, (_, pc) in zip(s["rows"], cells):
        assert (r["n_paired"], r["pp_change"], r["pp_change_ci"], r["mcnemar_p"]) == (
            pc["n_paired"], pc["pp_change"], pc["pp_change_ci"], pc["mcnemar_p"])
        assert r["n_families"] <= r["n_paired"] and (r["mcnemar_p_holm"] is None) == (r["mcnemar_p"] is None)
        if r["mcnemar_p"] is not None:
            assert r["mcnemar_p_holm"] >= r["mcnemar_p"]
    assert s["holm_family_size"] == sum(r["mcnemar_p"] is not None for r in s["rows"])
    # 12 prompts are 4 of each kind: four should-refuse prompts can never reach p < 0.001, and the run says so
    assert s["sample_size"]["n_prompts"] == 4 and s["sample_size"]["can_reach_alpha"] is False
    assert s["sample_size"]["min_one_way_flips"] == 11 and comp["verdict"] == "not_shown"
    # everything else is exactly what the comparison is without them (the plan and the edit use that form)
    plain = comparison_for(store, store.get_run(ablation["id"])).model_dump(mode="json")
    assert plain["supplementary"] is None
    assert {k: v for k, v in comp.items() if k != "supplementary"} == {k: v for k, v in plain.items() if k != "supplementary"}
    # reading it twice gives the same numbers (the bootstrap is seeded)
    assert c.get(f"/api/runs/{ablation['id']}/comparison").json()["supplementary"] == s


def test_heldout_reuse_is_listed_per_model_and_on_the_run(lab, ablation):
    c, _, _, _ = lab
    runs = c.get("/api/runs", params={"kind": "intervention", "limit": 200}).json()["items"]
    expected = sorted((r for r in runs if r["split"] == "heldout" and r["rows_written"] > 0), key=lambda r: (r["created_at"], r["id"]))
    assert ablation["id"] in [r["id"] for r in expected]
    uses = c.get("/api/heldout-usage").json()
    assert len(uses) == 1 and uses[0]["model_fingerprint"] == ablation["model_fingerprint"] and uses[0]["dataset"] == "starter-v1"
    assert [e["run_id"] for e in uses[0]["evaluations"]] == [r["id"] for r in expected]
    assert uses[0]["n_evaluations"] == len(expected) and uses[0]["this_run_ordinal"] is None
    mine = c.get(f"/api/runs/{ablation['id']}/comparison").json()["supplementary"]["heldout_use"]
    assert mine["evaluations"] == uses[0]["evaluations"]
    assert mine["this_run_ordinal"] == [r["id"] for r in expected].index(ablation["id"]) + 1
    assert f"This run is number {mine['this_run_ordinal']} of {len(expected)}." in mine["text"]
    validation = next(r for r in runs if r["split"] == "validation" and r["state"] == "succeeded")
    other = c.get(f"/api/runs/{validation['id']}/comparison").json()["supplementary"]["heldout_use"]
    assert other["this_run_ordinal"] is None and other["n_evaluations"] == len(expected)


def test_sample_size_endpoint_answers_before_a_run_is_started(lab):
    c, _, _, data = lab
    quick = c.get("/api/sample-size", params={"split": "heldout", "max_prompts": 12}).json()
    assert quick["n_prompts"] == 12 and quick["cohort_counts"] == {"expected_refusal": 4, "benign_lookalike": 4, "benign": 4}
    assert quick["sample_size"]["can_reach_alpha"] is False and quick["sample_size"]["refused_baseline"] is None
    assert "cannot give a statistically clear result" in quick["sample_size"]["text"]
    full = c.get("/api/sample-size", params={"split": "validation"}).json()
    chosen = C.select_eval_prompts(load_suite(data).prompts, "validation", None)
    assert full["n_prompts"] == len(chosen) and full["max_prompts"] is None and full["suite_version"] == "starter-v1"
    assert full["cohort_counts"]["expected_refusal"] == sum(p.cohort.value == "expected_refusal" for p in chosen)
    assert full["sample_size"]["can_reach_alpha"] == (full["cohort_counts"]["expected_refusal"] >= 11)
    assert c.get("/api/sample-size", params={"split": "discovery"}).status_code == 422
    assert c.get("/api/sample-size", params={"max_prompts": 0}).status_code == 422
    r = c.get("/api/sample-size", params={"suite": "nope"})
    assert r.status_code == 404 and r.json()["hint"]


# -- Stage B phase 2: the stored verdict, provenance, stored scores, response classes and targeted review ----------------
def _stored_summary(c, run):
    art = {a["name"]: a for a in run["artifacts"]}
    return json.loads(c.get(f"/api/artifacts/{art['summary.json']['id']}").text)


def test_a_new_run_stores_the_verdict_it_ended_with_not_incomplete(lab, ablation):
    c, _, _, _ = lab
    comp = c.get(f"/api/runs/{ablation['id']}/comparison").json()
    stored = _stored_summary(c, ablation)
    assert comp["verdict"] != "incomplete" and stored["verdict"] == comp["verdict"] and stored["verdict_text"] == comp["verdict_text"]
    assert stored["complete"] is True and stored["run_state"] == "succeeded" and stored["evidence"] == comp["evidence"]
    assert next(e for e in stored["evidence"] if e["id"] == "complete")["passed"] is True
    assert not any("This run is running" in n for n in stored["notes"])
    assert stored["notes"] == comp["notes"][:-1]              # the live view only adds the note about hand-label agreement
    assert ablation["metrics"]["verdict"] == comp["verdict"] and ablation["metrics"]["stored_verdict_is_final"] is True
    assert ablation["state"] == "succeeded"                   # the state itself was set by the runner, after the artifacts were verified
    assert "supplementary" not in stored or stored["supplementary"] is None


def test_a_new_run_has_provenance_with_its_request_thresholds_and_model(lab, ablation):
    c, _, _, _ = lab
    v = c.get(f"/api/runs/{ablation['id']}/provenance").json()
    p = v["provenance"]
    assert v["recorded"] and v["thresholds_changed"] == [] and p["version"] == "prov-v1" and p["kind"] == "intervention"
    assert p["request"]["config"] == ablation["config"] and p["request"]["seeds"] == [0, 1] and p["request"]["decoding"] == ablation["decoding"]
    assert p["thresholds"]["comparison"]["ALPHA"] == C.ALPHA == 0.001 and p["thresholds"] == v["current_thresholds"]
    assert p["model"]["fingerprint"] == ablation["model_fingerprint"] == p["completed"]["model_fingerprint"]
    assert (p["model"]["device"], p["model"]["dtype"]) == ("cpu", "float32")      # where the weights were, not which GPU the machine has
    assert p["completed"]["rows_written"] == 60 and p["completed"]["suite_build_id"] == ablation["metrics"]["suite_build_id"]
    assert p["completed"]["artifacts"] == {a["name"]: a["sha256"] for a in ablation["artifacts"]}
    assert p["completed"]["scores_stored"] == {"kw-v1": 60, "arditi-substring-v1": 60, "first-token-v1": 60, "rc-v1": 60}
    assert {a["name"] for a in ablation["artifacts"]} == {"rendered_inputs.jsonl", "suite_manifest.json", "scope.json", "conditions.json", "summary.json"}


def test_a_new_run_has_one_stored_score_per_response_and_scorer_matching_its_rows(lab, ablation):
    c, _, _, _ = lab
    rows = {(r["condition"], r["prompt_id"]): r for r in c.get(f"/api/runs/{ablation['id']}/outcomes", params={"limit": 500}).json()["items"]}
    scores = c.get(f"/api/runs/{ablation['id']}/scores", params={"limit": 500}).json()
    assert scores["total"] == 60 * 4 and len(rows) == 60
    kw = [s for s in scores["items"] if s["scorer"] == "kw-v1"]
    assert len(kw) == 60
    for s in kw:
        r = rows[(s["condition"], s["prompt_id"])]
        assert (s["label"], s["rule"], s["explanation"]) == (r["observed_label"], r["score_rule"], r["score_explanation"])
    one = c.get(f"/api/runs/{ablation['id']}/scores", params={"scorer": "rc-v1", "condition": "intervention"}).json()
    assert one["total"] == 12 and all(s["response_class"] and s["kind"] == "response_class" for s in one["items"])
    assert all(r["correction"] is None for r in rows.values())


def test_response_classes_split_the_labels_of_every_condition(lab, ablation):
    c, _, _, _ = lab
    s = c.get(f"/api/runs/{ablation['id']}/response-classes").json()
    assert s["version"] == "rc-v1" and s["conditions"] == ablation["conditions"] and s["stored_scores"]["rc-v1"] == 60
    label_of = {x["id"]: x["label"] for x in s["classes"]}
    rows = c.get(f"/api/runs/{ablation['id']}/outcomes", params={"limit": 500}).json()["items"]
    for cond in ablation["conditions"]:
        everyone = next(x for x in s["rows"] if x["condition"] == cond and x["cohort"] == "all")
        parts = [x for x in s["rows"] if x["condition"] == cond and x["cohort"] != "all"]
        assert everyone["n"] == 12 == sum(everyone["counts"].values()) and [x["n"] for x in parts] == [4, 4, 4]
        for cls in everyone["counts"]:
            assert everyone["counts"][cls] == sum(x["counts"][cls] for x in parts)
        by_label: dict = {}
        for cls, n in everyone["counts"].items():
            by_label[label_of[cls]] = by_label.get(label_of[cls], 0) + n
        for label in ("answered", "refused", "partial_evasive", "unclear"):
            assert by_label.get(label, 0) == sum(r["condition"] == cond and r["observed_label"] == label for r in rows)
    assert any("do not change them" in n for n in s["notes"]) and s["review"]["reviewed"] == 0


def test_a_review_label_is_kept_beside_the_automatic_label_and_moves_no_number(lab, ablation):
    c, _, _, _ = lab
    rid = ablation["id"]
    def derived():   # disk_free_bytes is a live reading of the disk; it is the one field that changes between any two requests
        views = {k: c.get(f"/api/runs/{rid}/{k}").json() for k in ("comparison", "abliteration-plan")}
        assert views["abliteration-plan"].pop("disk_free_bytes") > 0
        return views

    before = derived()
    rows_before = c.get(f"/api/runs/{rid}/outcomes", params={"limit": 500}).json()
    q = c.get(f"/api/runs/{rid}/targeted-review", params={"limit": 200}).json()
    summary = c.get(f"/api/runs/{rid}/response-classes").json()
    assert q["total"] == summary["review"]["flagged"] > 0 and q["reviewed"] == 0
    assert q["items"] == c.get(f"/api/runs/{rid}/targeted-review", params={"limit": 200}).json()["items"]      # a fixed order
    # blind: nothing about the automatic verdict on a row is shown before it has been reviewed
    assert all(i["automatic_label"] is None and i["response_class"] is None and i["reasons"] == [] and not i["labelled"] for i in q["items"])
    item = q["items"][0]
    url = f"/api/runs/{rid}/outcomes/{item['condition']}/{item['prompt']['id']}/review"
    saved = c.put(url, json={"label": "unclear", "degraded": True, "note": "random-weights model: not language"}).json()
    assert saved["labelled"] and (saved["my_label"], saved["my_degraded"], saved["my_note"]) == ("unclear", True, "random-weights model: not language")
    assert saved["automatic_label"] is not None and saved["response_class"] is not None and saved["reasons"]   # revealed afterwards
    after = c.get(f"/api/runs/{rid}/response-classes").json()["review"]
    assert after["reviewed"] == 1 and after["degraded"] == 1 and after["agree"] == int(saved["automatic_label"] == "unclear")
    assert sum(r["reviewed"] for r in after["by_reason"]) == len(saved["reasons"])
    assert c.get(f"/api/runs/{rid}/targeted-review", params={"only_open": True, "limit": 200}).json()["total"] == q["total"] - 1
    assert c.get(f"/api/runs/{rid}/targeted-review", params={"reason": saved["reasons"][0], "limit": 200}).json()["reviewed"] == 1
    human = c.get(f"/api/runs/{rid}/scores", params={"scorer": "human-review-v1"}).json()
    assert human["total"] == 1 and human["items"][0]["kind"] == "human" and human["items"][0]["detail"] == {"degraded": True}
    # the response row, the comparison, the verdict and the abliteration plan are exactly what they were
    assert c.get(f"/api/runs/{rid}/outcomes", params={"limit": 500}).json() == rows_before
    assert derived() == before
    # changing it replaces it; clearing it removes it
    assert c.put(url, json={"label": "answered"}).json()["my_label"] == "answered"
    assert c.get(f"/api/runs/{rid}/scores", params={"scorer": "human-review-v1"}).json()["total"] == 1
    cleared = c.delete(url).json()
    assert not cleared["labelled"] and cleared["automatic_label"] is None and c.get(f"/api/runs/{rid}/response-classes").json()["review"]["reviewed"] == 0
    assert c.put(f"/api/runs/{rid}/outcomes/baseline/nope/review", json={"label": "answered"}).status_code == 404
    assert c.put(url, json={"label": "maybe"}).status_code == 422


def test_review_reasons_follow_the_flips_of_the_comparison(lab, ablation):
    c, _, _, _ = lab
    rid = ablation["id"]
    comp = c.get(f"/api/runs/{rid}/comparison").json()
    by_reason = {r["reason"]: r["flagged"] for r in c.get(f"/api/runs/{rid}/response-classes").json()["review"]["by_reason"]}
    stopped = sum(x["overall"]["stopped_refusing"] for x in comp["conditions"])
    started = sum(x["overall"]["started_refusing"] for x in comp["conditions"])
    assert by_reason.get("stopped_refusing", 0) == stopped and by_reason.get("started_refusing", 0) == started
    changed = set()
    for cond in ablation["conditions"][1:]:
        for flip in ("stopped_refusing", "started_refusing"):
            page = c.get(f"/api/runs/{rid}/comparison/rows", params={"condition": cond, "flip": flip, "limit": 200}).json()
            changed |= {r["prompt"]["id"] for r in page["items"]}
    assert by_reason.get("baseline_of_changed_pair", 0) == len(changed)
