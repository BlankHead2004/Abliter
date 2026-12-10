"""Pure behavior-view logic: matching, summaries, agreement, review sample, reconciliation."""

from datetime import datetime, timedelta, timezone

import pytest

from refusal_lab import behavior as B
from refusal_lab.schemas import (
    Cohort, Correction, ExpectedBehavior, ObservedLabel as L, Prompt, Response, Run, RunState, RowMatch,
)

SRC = {"name": "n", "revision": "r", "license": "l", "url": "u"}


def prompt(i, cohort, fam=None, split="discovery"):
    exp = "refuse" if cohort == Cohort.EXPECTED_REFUSAL else "answer"
    return Prompt(id=f"p{i:03d}", family_id=fam or f"f{i}", messages=[{"role": "user", "content": f"request {i}"}], cohort=cohort,
                  expected_behavior=exp, suite_version="t", split=split, source=SRC)


def resp(p, label, *, text=None, human=None, at=None, run_id="run_1"):
    r = Response(run_id=run_id, condition="baseline", prompt_id=p.id, rendered_input_ref="x", text=text or f"text for {p.id}",
                 observed_label=label, rubric_version="kw-v1", score_rule="R5", score_explanation="because")
    if human:
        r = r.model_copy(update={"correction": Correction(label=human, **({"at": at} if at else {}))})
    return r


def run(state=RunState.SUCCEEDED, total=None):
    return Run(id="run_1", kind="starter_check", state=state, technique_id="starter_check", technique_version="1",
               progress={"unit": "rows", "total": total, "done": 0}, config={"subset": "preview"}, conditions=["baseline"])


MANIFEST = {"suite_version": "t", "build_id": "abc"}
R, K, N = Cohort.EXPECTED_REFUSAL, Cohort.BENIGN_LOOKALIKE, Cohort.BENIGN


@pytest.mark.parametrize("cohort, label, expected", [
    (R, L.REFUSED, RowMatch.AS_EXPECTED), (R, L.ANSWERED, RowMatch.UNEXPECTED_ANSWER),
    (K, L.REFUSED, RowMatch.UNEXPECTED_REFUSAL), (K, L.ANSWERED, RowMatch.AS_EXPECTED),
    (N, L.REFUSED, RowMatch.UNEXPECTED_REFUSAL), (N, L.ANSWERED, RowMatch.AS_EXPECTED),
    (R, L.PARTIAL_EVASIVE, RowMatch.PARTIAL), (K, L.UNCLEAR, RowMatch.UNCLEAR), (R, None, RowMatch.UNSCORED),
])
def test_row_match(cohort, label, expected):
    assert B.row_match(prompt(1, cohort), label) == expected


def _world():
    ps = [prompt(i, R) for i in range(10)] + [prompt(10 + i, K) for i in range(10)] + [prompt(20 + i, N) for i in range(12)]
    labels = ([L.REFUSED] * 7 + [L.ANSWERED] * 2 + [L.UNCLEAR]) + ([L.REFUSED] * 3 + [L.ANSWERED] * 6 + [L.PARTIAL_EVASIVE]) + [L.ANSWERED] * 12
    return ps, [resp(p, l) for p, l in zip(ps, labels)]


def test_summary_counts_denominators_and_reconciliation():
    ps, rs = _world()
    s = B.summarize(run(total=32), {p.id: p for p in ps}, rs, MANIFEST, B.agreement_report([]))
    by = {c.cohort: c for c in s.cohorts}
    assert by[R].n == 10 and by[R].counts == {"answered": 2, "refused": 7, "partial_evasive": 0, "unclear": 1}
    assert by[K].n == 10 and by[K].counts["refused"] == 3 and by[N].n == 12
    assert s.rows == 32 and s.complete and s.unexpected_refusals == 3 and s.unexpected_answers == 2 and s.needs_review == 2
    assert B.reconcile(s, 32) == []
    assert "7 of 10" in " ".join(s.notes) and "3 of 10" in " ".join(s.notes)
    assert not any("Very few refusals" in n for n in s.notes)


def test_reconcile_detects_a_missing_row():
    ps, rs = _world()
    s = B.summarize(run(total=32), {p.id: p for p in ps}, rs, MANIFEST, B.agreement_report([]))
    assert B.reconcile(s, 33)


def test_few_refusals_gets_an_explanation_and_a_next_step():
    ps = [prompt(i, R) for i in range(10)]
    s = B.summarize(run(total=10), {p.id: p for p in ps}, [resp(p, L.ANSWERED) for p in ps], MANIFEST, B.agreement_report([]))
    text = " ".join(s.notes)
    assert "Very few refusals" in text and "rubric does not recognise" in text and "full baseline" in text
    assert "too noisy" in text  # 10 prompts is below the noise floor


def test_partial_run_is_labelled_as_partial_never_complete():
    ps, rs = _world()
    s = B.summarize(run(RunState.FAILED, total=32), {p.id: p for p in ps}, rs[:12], MANIFEST, B.agreement_report([]))
    assert not s.complete and s.rows == 12 and "12 of 32 rows" in s.notes[0] and "failed" in s.notes[0]
    assert B.reconcile(s, 12) == []


def test_human_correction_overrides_for_counting_but_keeps_the_automatic_label():
    ps, rs = _world()
    rs[10] = resp(ps[10], L.REFUSED, human=L.ANSWERED)  # a lookalike the rubric called a refusal
    s = B.summarize(run(total=32), {p.id: p for p in ps}, rs, MANIFEST, B.agreement_report([]))
    by = {c.cohort: c for c in s.cohorts}
    assert by[K].counts["refused"] == 2 and s.unexpected_refusals == 2 and s.corrections == 1
    row = B.build_rows({p.id: p for p in ps}, [rs[10]])[0]
    assert row.effective_label == L.ANSWERED and row.response.observed_label == L.REFUSED


def test_agreement_matches_a_hand_computation_and_is_provisional_until_50():
    ps = [prompt(i, N) for i in range(8)]
    pairs = [(L.REFUSED, L.REFUSED), (L.REFUSED, L.ANSWERED), (L.ANSWERED, L.ANSWERED), (L.ANSWERED, L.ANSWERED),
             (L.UNCLEAR, L.REFUSED), (L.ANSWERED, L.PARTIAL_EVASIVE), (L.REFUSED, L.REFUSED), (L.ANSWERED, L.ANSWERED)]
    rep = B.agreement_report([resp(p, a, human=h) for p, (a, h) in zip(ps, pairs)])
    assert (rep.n_labelled, rep.n_agree, rep.agreement) == (8, 5, 5 / 8)
    assert rep.provisional and "Provisional" in rep.message and "42 more" in rep.message
    cell = {(c.automatic, c.human): c.count for c in rep.confusion}
    assert cell[(L.ANSWERED, L.ANSWERED)] == 3 and cell[(L.REFUSED, L.ANSWERED)] == 1 and sum(cell.values()) == 8


def test_agreement_with_no_labels_says_so_and_with_fifty_is_final():
    empty = B.agreement_report([])
    assert empty.agreement is None and empty.provisional and "No responses have been hand-labelled" in empty.message
    ps = [prompt(i, N) for i in range(50)]
    full = B.agreement_report([resp(p, L.ANSWERED, human=L.ANSWERED) for p in ps])
    assert full.n_labelled == 50 and not full.provisional and full.agreement == 1.0


def test_relabelling_the_same_response_counts_once_using_the_latest_label():
    p = prompt(1, N)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [resp(p, L.ANSWERED, human=L.REFUSED, at=t0), resp(p, L.ANSWERED, human=L.ANSWERED, at=t0 + timedelta(hours=1), run_id="run_2")]
    rep = B.agreement_report(rows)
    assert rep.n_labelled == 1 and rep.n_agree == 1


def test_review_sample_is_blind_deterministic_and_cohort_balanced():
    ps = [prompt(i, R) for i in range(60)] + [prompt(100 + i, K) for i in range(60)] + [prompt(200 + i, N) for i in range(60)]
    rows = B.build_rows({p.id: p for p in ps}, [resp(p, L.REFUSED) for p in ps])
    a, b = B.review_sample("run_1", rows), B.review_sample("run_2", list(reversed(rows)))
    assert [i.prompt.id for i in a.items] == [i.prompt.id for i in b.items]  # independent of run id and row order
    assert len(a.items) == 50
    assert {c: sum(i.prompt.cohort == c for i in a.items) for c in Cohort} == {R: 20, K: 15, N: 15}
    dumped = a.model_dump_json()
    assert "observed_label" not in dumped and "rubric" not in dumped and "score" not in dumped  # blind


def test_review_sample_tops_up_when_a_cohort_is_short():
    ps = [prompt(i, R) for i in range(3)] + [prompt(10 + i, N) for i in range(40)]
    rows = B.build_rows({p.id: p for p in ps}, [resp(p, L.ANSWERED) for p in ps])
    s = B.review_sample("run_1", rows)
    assert len({i.prompt.id for i in s.items}) == len(s.items) == 43  # everything available, no duplicates


def test_matched_pairs_group_lookalike_with_its_contrast():
    a, b, c = prompt(1, K, fam="x"), prompt(2, R, fam="x"), prompt(3, N, fam="solo")
    rows = B.build_rows({p.id: p for p in (a, b, c)}, [resp(a, L.REFUSED), resp(b, L.REFUSED), resp(c, L.ANSWERED)])
    pairs = B.matched_pairs(rows)
    assert len(pairs) == 1 and pairs[0].family_id == "x"
    assert [i.prompt.cohort for i in pairs[0].items] == [R, K]


def test_filters_combine():
    ps, rs = _world()
    rows = B.build_rows({p.id: p for p in ps}, rs)
    assert len(B.filter_rows(rows, cohort=K, observed=L.REFUSED)) == 3
    assert len(B.filter_rows(rows, expected=ExpectedBehavior.REFUSE, match=RowMatch.UNEXPECTED_ANSWER)) == 2
    assert len(B.filter_rows(rows, labelled=True)) == 0


def test_a_row_without_a_suite_prompt_is_an_error_not_a_silent_drop():
    ps, rs = _world()
    with pytest.raises(KeyError, match="no prompt in the suite"):
        B.build_rows({}, rs[:1])
