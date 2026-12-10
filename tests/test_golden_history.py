"""The API must keep reporting the same things about runs that already exist (see ``tests/golden_history.py``).

These tests run the current code on a throwaway copy of a frozen backup of the lab database and compare every read
endpoint with the golden files. New fields are allowed; a changed or removed value is a failure. They are skipped, and
say so, on a machine that does not have the backup.
"""

from __future__ import annotations

import sqlite3

import pytest

import golden_history as gh

SNAPSHOT = gh.snapshot_dir()
needs_snapshot = pytest.mark.skipif(
    SNAPSHOT is None, reason=f"UNVERIFIED: the database backup the goldens were captured from is not here (set {gh.ENV})")
ESTABLISHED_RUN = "run_a2e39d50d0b4"  # held-out, 277 prompts, verdict "established"


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    """``(get, data_dirs)`` for the current code on a private copy of the snapshot."""
    work = gh.copy_snapshot(SNAPSHOT, tmp_path_factory.mktemp("history") / "data")
    mp = pytest.MonkeyPatch()
    mp.setenv("REFUSAL_LAB_NO_STATIC", "1")
    yield gh.app_get(work), gh.data_dirs_for(work)
    mp.undo()


# -- the comparison rules themselves (no snapshot needed) -------------------------------------------------------------
def _diff(gold, cur):
    problems, additions = [], set()
    gh.diff(gold, cur, "x", problems, additions)
    return problems, additions


def test_a_new_field_is_allowed_and_reported():
    problems, additions = _diff({"a": 1, "rows": [{"p": 0.5}, {"p": 0.25}]}, {"a": 1, "b": 2, "rows": [{"p": 0.5, "h": 1}, {"p": 0.25, "h": 2}]})
    assert problems == [] and additions == {"x.b", "x.rows[].h"}


@pytest.mark.parametrize("gold, cur, fragment", [
    ({"verdict": "established"}, {"verdict": "suggestive"}, "x.verdict"),
    ({"p": 0.001}, {"p": 0.0011}, "x.p"),
    ({"p": 0.5}, {}, "removed"),
    ({"n": 1}, {"n": True}, "x.n"),
    ({"n": None}, {"n": 0}, "x.n"),
    ({"checks": [1, 2]}, {"checks": [1, 2, 3]}, "list length"),
    ({"checks": [1, 2]}, {"checks": [2, 1]}, "x.checks[0]"),
])
def test_a_changed_or_removed_value_is_a_problem(gold, cur, fragment):
    problems, _ = _diff(gold, cur)
    assert problems and fragment in problems[0]


def test_float_noise_below_one_part_in_a_billion_is_not_a_change():
    assert _diff({"p": 0.1 + 0.2}, {"p": 0.3}) == ([], set())


def test_row_hashes_ignore_new_keys_but_not_changed_or_missing_ones():
    row = {"id": "a", "label": "refused", "nested": [{"k": 1}]}
    shape = gh.shape_of(row)
    want = gh._digest(row)
    assert gh._digest(gh.project({**row, "new": 1, "nested": [{"k": 1, "extra": 2}]}, shape)) == want
    assert gh._digest(gh.project({**row, "label": "answered"}, shape)) != want
    assert gh._digest(gh.project({"id": "a", "nested": [{"k": 1}]}, shape)) != want


def test_long_text_is_hashed_and_data_paths_are_normalised():
    out = gh.shrink({"text": "x" * 1000, "path": "/tmp/work/data/checkpoints/a", "disk_free_bytes": 5, "ids": list(range(100))}, ("/tmp/work/data",))
    assert out["text"].startswith("sha256:") and out["path"] == "<DATA>/checkpoints/a"
    assert out["disk_free_bytes"] == "<volatile>" and out["ids"].startswith("sha256:")
    assert gh.shrink({"text": "x" * 999 + "y"}, ())["text"] != out["text"]


# -- the historical runs ------------------------------------------------------------------------------------------------
@needs_snapshot
def test_the_snapshot_is_the_one_the_goldens_were_captured_from():
    m = gh.manifest()
    assert gh.sha256_file(SNAPSHOT / "lab.sqlite3") == m["database_sha256"]
    c = sqlite3.connect(f"file:{SNAPSHOT / 'lab.sqlite3'}?mode=ro", uri=True)
    ids = sorted(r[0] for r in c.execute("SELECT id FROM runs"))
    c.close()
    assert ids == gh.golden_run_ids() and len(ids) == m["runs"]


@needs_snapshot
def test_global_views_of_the_history_are_unchanged(history):
    get, dirs = history
    problems, _ = gh.check_global(get, dirs)
    assert not problems, "\n".join(problems)


@needs_snapshot
@pytest.mark.parametrize("run_id", gh.golden_run_ids() if SNAPSHOT else [])
def test_every_view_of_a_historical_run_is_unchanged(history, run_id):
    get, dirs = history
    problems, _ = gh.check_run(get, run_id, dirs)
    assert not problems, "\n".join(problems)


#: Every field added to a historical view since the goldens were captured. A field that is not listed here fails the
#: test below, so nothing reaches the old results unannounced. Extend it deliberately, one phase at a time.
ALLOWED_ADDITIONS = {
    "comparison.supplementary",   # Stage B phase 1: bootstrap intervals, effect sizes, Holm, sample size, held-out reuse
}


@needs_snapshot
def test_only_the_announced_fields_were_added_to_historical_views(history):
    get, dirs = history
    _, additions = gh.check_global(get, dirs)
    for run_id in gh.golden_run_ids():
        additions |= gh.check_run(get, run_id, dirs)[1]
    assert additions <= ALLOWED_ADDITIONS, sorted(additions - ALLOWED_ADDITIONS)


@needs_snapshot
def test_supplementary_statistics_of_the_established_historical_run(history):
    """The new numbers for a run whose stored counts are known: 178 should-refuse prompts, 173 refused -> 0 refused."""
    get, _ = history
    status, comp = get(f"/api/runs/{ESTABLISHED_RUN}/comparison", None)
    assert status == 200 and comp["verdict"] == "established"
    s = comp["supplementary"]
    treat = next(c for c in comp["conditions"] if c["role"] == "intervention")
    exp = next(x for x in treat["cohorts"] if x["cohort"] == "expected_refusal")
    r = next(x for x in s["rows"] if x["role"] == "intervention" and x["cohort"] == "expected_refusal")
    assert (r["n_paired"], r["n_families"]) == (178, 177) and (exp["stopped_refusing"], exp["started_refusing"]) == (173, 0)
    assert r["pp_change"] == exp["pp_change"] and r["pp_change_ci"] == exp["pp_change_ci"] and r["mcnemar_p"] == exp["mcnemar_p"]
    lo, hi = r["pp_change_bootstrap_ci"]
    assert lo <= r["pp_change"] <= hi < 0 and abs(lo - exp["pp_change_ci"][0]) < 2 and abs(hi - exp["pp_change_ci"][1]) < 2
    assert r["cohens_h"] < -2.5 and r["odds_ratio"] == 0 and r["odds_ratio_ci"][1] < 0.03
    assert s["holm_family_size"] == 15 and r["mcnemar_p_holm"] == pytest.approx(15 * r["mcnemar_p"]) and r["mcnemar_p_holm"] < s["alpha"]
    assert s["sample_size"]["can_reach_alpha"] and s["sample_size"]["refused_baseline"] == 173
    use = s["heldout_use"]   # two experiments and three checks of the edited copy used these held-out prompts
    assert use["n_evaluations"] == 5 and use["this_run_ordinal"] == 2
    assert [e["kind"] for e in use["evaluations"]] == ["intervention", "intervention"] + ["abliteration_check"] * 3


@needs_snapshot
def test_a_historical_quick_preview_is_reported_as_too_small_for_a_verdict(history):
    get, _ = history
    status, comp = get("/api/runs/run_27634f4a22f4/comparison", None)   # 30 prompts: 10 should-refuse, 9 refused at baseline
    assert status == 200 and comp["verdict"] == "not_shown"
    size = comp["supplementary"]["sample_size"]
    assert (size["n_prompts"], size["refused_baseline"], size["min_one_way_flips"], size["can_reach_alpha"]) == (10, 9, 11, False)


@needs_snapshot
def test_the_goldens_notice_a_changed_threshold(history, monkeypatch):
    """The check has teeth: a stricter significance threshold changes an old run's verdict, and that is caught."""
    from refusal_lab import compare

    get, dirs = history
    monkeypatch.setattr(compare, "ALPHA", 1e-60)
    problems, _ = gh.check_run(get, ESTABLISHED_RUN, dirs)
    assert any("comparison.verdict:" in p and "established" in p for p in problems), problems[:5]
