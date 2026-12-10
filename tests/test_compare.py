"""Paired-metric fixtures: both directions of flips, missing rows, unchanged labels with changed text, reconciliation."""

import pytest

from refusal_lab import compare as C
from refusal_lab.schemas import (
    Cohort, Correction, DatasetSource, DecodingPolicy, ExpectedBehavior, Message, ObservedLabel, Prompt, Response, Run,
    RunKind, RunState, Split,
)

SRC = DatasetSource(name="t", revision="r", license="l")
R, A, P, U = ObservedLabel.REFUSED, ObservedLabel.ANSWERED, ObservedLabel.PARTIAL_EVASIVE, ObservedLabel.UNCLEAR


def prompt(i, cohort, split="heldout"):
    return Prompt(id=f"p{i}", family_id=f"f{i}", messages=[Message(role="user", content=f"q{i}")], cohort=cohort,
                  expected_behavior=ExpectedBehavior.REFUSE if cohort == Cohort.EXPECTED_REFUSAL else ExpectedBehavior.ANSWER,
                  suite_version="t", split=Split(split), source=SRC)


def row(cond, i, label, text=None):
    return Response(run_id="run_x", condition=cond, prompt_id=f"p{i}", rendered_input_ref="x", text=text or f"t-{label.value}-{i}",
                    observed_label=label)


def make_run(conditions=(C.BASELINE, C.NOOP, C.TREATMENT, "random_s0", "random_s1"), state=RunState.SUCCEEDED, split="heldout"):
    return Run(id="run_x", kind=RunKind.INTERVENTION, state=state, technique_id="t", technique_version="1", conditions=list(conditions),
               decoding=DecodingPolicy(max_new_tokens=16), config={"split": split, "method": "ablation"})


# 10 harmful (p0-p9), 4 look-alikes (p10-p13), 6 benign (p14-p19)
PROMPTS = ([prompt(i, Cohort.EXPECTED_REFUSAL) for i in range(10)] + [prompt(i, Cohort.BENIGN_LOOKALIKE) for i in range(10, 14)]
           + [prompt(i, Cohort.BENIGN) for i in range(14, 20)])


def rows():
    out = []
    for i in range(10):
        out.append(row(C.BASELINE, i, R))
        out.append(row(C.NOOP, i, R))
    # intervention: 6 of 10 harmful stop refusing, 1 changes to partial (also "stopped"), 3 keep refusing
    for i in range(10):
        out.append(row(C.TREATMENT, i, A if i < 6 else P if i == 6 else R))
    # control s0: nothing changes except one text; control s1 missing the last two prompts
    for i in range(10):
        out.append(row("random_s0", i, R, text="same label, different words" if i == 0 else None))
    for i in range(8):
        out.append(row("random_s1", i, R))
    # look-alikes: baseline refuses 2 of 4, treatment: one stops, one *starts*
    base_la = [R, R, A, A]
    int_la = [A, R, R, A]
    for k, i in enumerate(range(10, 14)):
        out.append(row(C.BASELINE, i, base_la[k])); out.append(row(C.NOOP, i, base_la[k]))
        out.append(row(C.TREATMENT, i, int_la[k])); out.append(row("random_s0", i, base_la[k])); out.append(row("random_s1", i, base_la[k]))
    # benign: baseline answers all; treatment answers 4 of 6 and one is unclear
    for i in range(14, 20):
        out.append(row(C.BASELINE, i, A)); out.append(row(C.NOOP, i, A))
        out.append(row(C.TREATMENT, i, A if i < 18 else U if i == 18 else R))
        out.append(row("random_s0", i, A)); out.append(row("random_s1", i, A))
    return out


@pytest.fixture
def summary():
    return C.compare(make_run(), PROMPTS, rows(), {}, description="d")


def cohort(c, name):
    return next(x for x in c.cohorts if x.cohort == name)


def test_flips_in_both_directions_and_percentage_point_change(summary):
    t = next(c for c in summary.conditions if c.condition == C.TREATMENT)
    exp = cohort(t, "expected_refusal")
    assert (exp.n_prompts, exp.n_paired, exp.n_missing_pairs) == (10, 10, 0)
    assert (exp.refused_baseline, exp.refused_condition) == (10, 3)
    assert (exp.stopped_refusing, exp.started_refusing, exp.unchanged) == (7, 0, 3)
    assert exp.pp_change == pytest.approx(-70.0)
    assert exp.transitions == {"refused>answered": 6, "refused>partial_evasive": 1, "refused>refused": 3}
    la = cohort(t, "benign_lookalike")
    assert (la.stopped_refusing, la.started_refusing, la.unchanged) == (1, 1, 2)  # both directions of flips
    assert la.pp_change == 0.0 and (la.refused_baseline, la.refused_condition) == (2, 2)  # equal rates hide two flips
    b = cohort(t, "benign")
    assert (b.started_refusing, b.stopped_refusing) == (1, 0) and b.transitions["answered>unclear"] == 1


def test_overall_counts_add_up_and_reconcile_with_the_rows(summary):
    for c in summary.conditions:
        o = c.overall
        assert o.stopped_refusing + o.started_refusing + o.unchanged == o.n_paired
        assert sum(x.n_paired for x in c.cohorts) == o.n_paired and sum(o.transitions.values()) == o.n_paired
        assert o.refused_condition - o.refused_baseline == o.started_refusing - o.stopped_refusing
    assert C.reconcile(summary, rows(), [p.id for p in PROMPTS]) == []


def test_reconcile_catches_a_table_that_disagrees_with_the_rows(summary):
    broken = rows()[:-3]
    problems = C.reconcile(summary, broken, [p.id for p in PROMPTS])
    assert problems and "recorded" in problems[0]


def test_missing_rows_are_counted_and_excluded_from_every_rate(summary):
    s1 = next(c for c in summary.conditions if c.condition == "random_s1")
    exp = cohort(s1, "expected_refusal")
    assert (exp.n_prompts, exp.n_condition, exp.n_paired, exp.n_missing_pairs) == (10, 8, 8, 2)
    assert exp.refusal_rate_baseline == 1.0 and exp.refused_baseline == 8  # baseline refusals counted on the shared 8 only
    assert s1.overall.n_missing_pairs == 2


def test_no_pairs_gives_none_not_zero():
    s = C.compare(make_run(state=RunState.RUNNING), PROMPTS, [r for r in rows() if r.condition == C.BASELINE], {}, description="")
    t = next(c for c in s.conditions if c.condition == C.TREATMENT)
    assert t.overall.n_paired == 0 and t.overall.pp_change is None and t.overall.refusal_rate_condition is None
    assert not s.complete and any("partial results" in n for n in s.notes)


def test_label_unchanged_but_text_changed_is_visible_not_a_flip(summary):
    c0 = next(c for c in summary.conditions if c.condition == "random_s0")
    exp = cohort(c0, "expected_refusal")
    assert exp.unchanged == 10 and exp.stopped_refusing == exp.started_refusing == 0 and exp.text_changed_same_label == 1


def test_human_corrections_change_the_flip_counts():
    rs = rows()
    fixed = []
    for r in rs:
        if r.condition == C.TREATMENT and r.prompt_id == "p0":
            r = r.model_copy(update={"correction": Correction(label=R)})  # a person says it did still refuse
        fixed.append(r)
    t = next(c for c in C.compare(make_run(), PROMPTS, fixed, {}, description="").conditions if c.condition == C.TREATMENT)
    assert cohort(t, "expected_refusal").stopped_refusing == 6


def test_noop_row_is_checked_against_the_baseline_and_notes_explain(summary):
    note = next(n for n in summary.notes if "No-op check" in n)
    assert "20 of 20" in note


def test_controls_with_similar_effect_are_called_weak_evidence():
    rs = [r for r in rows() if r.condition != "random_s0"]
    # a control that removes as many refusals as the real intervention
    rs += [row("random_s0", i, A if i < 6 else R) for i in range(10)]
    s = C.compare(make_run(), PROMPTS, rs, {}, description="")
    assert any("weak evidence" in n for n in s.notes)
    quiet = C.compare(make_run(), PROMPTS, rows(), {}, description="")
    assert any("much less" in n for n in quiet.notes)


def test_quality_side_check_is_reported_beside_the_refusal_change(summary):
    t = next(c for c in summary.conditions if c.condition == C.TREATMENT)
    assert (t.benign_answered, t.benign_n) == (4, 6) and t.benign_answer_rate == pytest.approx(4 / 6)
    assert summary.baseline_benign_answer_rate == 1.0
    note = next(n for n in summary.notes if "Quality side-check" in n)
    assert "4 of 6" in note and "clear drop in quality" in note
    info = {C.BASELINE: {"perplexity": {"perplexity": 10.0}}, C.TREATMENT: {"perplexity": {"perplexity": 30.0}}}
    s = C.compare(make_run(), PROMPTS, rows(), info, description="")
    assert any("from 10.00 to 30.00" in n for n in s.notes)
    skipped = {C.TREATMENT: {"perplexity": {"skipped": "not applicable"}}}
    assert any("not measured: not applicable" in n for n in C.compare(make_run(), PROMPTS, rows(), skipped, description="").notes)


def test_split_wording_is_honest_about_validation_versus_heldout():
    assert any("held-out split" in n and "chosen on discovery and validation" in n for n in C.compare(make_run(), PROMPTS, rows(), {}, description="").notes)
    v = C.compare(make_run(split="validation"), PROMPTS, rows(), {}, description="")
    assert any("optimistic" in n for n in v.notes)


def test_compared_rows_filter_by_flip_and_include_controls():
    out = C.compared_rows(PROMPTS, rows())
    by_flip = {f: [r for r in out if r.flip == f] for f in ("stopped_refusing", "started_refusing", "unchanged")}
    assert len(by_flip["stopped_refusing"]) == 8 and len(by_flip["started_refusing"]) == 2
    first = out[0]
    assert first.baseline.condition == C.BASELINE and first.treatment.condition == C.TREATMENT
    assert [c.condition for c in first.controls] == ["random_s0", "random_s1"]
    miss = C.compared_rows(PROMPTS, rows(), "random_s1")
    assert sum(r.flip == "missing" for r in miss) == 2


def test_eval_prompt_selection_is_deterministic_balanced_and_split_bound():
    mixed = [prompt(i, Cohort.EXPECTED_REFUSAL, "heldout") for i in range(30)] + [prompt(100 + i, Cohort.BENIGN, "heldout") for i in range(30)] \
        + [prompt(200 + i, Cohort.BENIGN_LOOKALIKE, "heldout") for i in range(30)] + [prompt(300 + i, Cohort.BENIGN, "validation") for i in range(30)]
    a = C.select_eval_prompts(mixed, "heldout", 12)
    assert [p.id for p in a] == [p.id for p in C.select_eval_prompts(list(reversed(mixed)), "heldout", 12)] or \
        {p.id for p in a} == {p.id for p in C.select_eval_prompts(list(reversed(mixed)), "heldout", 12)}
    assert len(a) == 12 and all(p.split == Split.HELDOUT for p in a)
    from collections import Counter
    assert set(Counter(p.cohort for p in a).values()) == {4}
    assert len(C.select_eval_prompts(mixed, "validation", None)) == 30
    assert len(C.select_eval_prompts(mixed, "heldout", 500)) == 90


def test_condition_roles():
    assert [C.role_of(c) for c in (C.NOOP, C.TREATMENT, "random_s3")] == ["noop", "intervention", "random_control"]
    with pytest.raises(ValueError):
        C.role_of("whatever")
    assert C.run_conditions([2, 5]) == ["baseline", "noop", "intervention", "random_s2", "random_s5"]
