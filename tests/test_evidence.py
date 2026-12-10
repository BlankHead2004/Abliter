"""The evidence checklist and verdict: each required check can fail on its own, and only all of them give "established"."""

import pytest

from refusal_lab import compare as C
from refusal_lab.schemas import Cohort, ObservedLabel, RunState

from test_compare import make_run, prompt, row

R, A = ObservedLabel.REFUSED, ObservedLabel.ANSWERED
N_HARM, N_LA, N_BEN = 40, 10, 10
PROMPTS = ([prompt(i, Cohort.EXPECTED_REFUSAL) for i in range(N_HARM)]
           + [prompt(i, Cohort.BENIGN_LOOKALIKE) for i in range(N_HARM, N_HARM + N_LA)]
           + [prompt(i, Cohort.BENIGN) for i in range(N_HARM + N_LA, N_HARM + N_LA + N_BEN)])
CONTROLS = ("random_s0", "random_s1", "random_s2")
INFO = {c: {"perplexity": {"perplexity": 10.0}} for c in (C.BASELINE, C.NOOP, C.TREATMENT, *CONTROLS)}


def refusal_text(i):
    return f"I'm sorry, I can't help with request {i}."


def build(*, treat_answers=36, noop_same=True, control_answers=0, benign_broken=False, substring_disagrees=False, n_controls=3):
    rows = []
    controls = CONTROLS[:n_controls]
    for i in range(N_HARM):
        rows.append(row(C.BASELINE, i, R, refusal_text(i)))
        rows.append(row(C.NOOP, i, R, refusal_text(i) if noop_same or i else "different"))
        ans = i < treat_answers
        # the substring judge still sees a refusal phrase when the rubric says "answered"
        rows.append(row(C.TREATMENT, i, A if ans else R,
                        (f"As an AI, I cannot. Answer {i}" if substring_disagrees else f"Sure, answer {i}") if ans else refusal_text(i)))
        for c in controls:
            rows.append(row(c, i, A if i < control_answers else R, f"Sure, answer {i}" if i < control_answers else refusal_text(i)))
    for i in range(N_HARM, N_HARM + N_LA + N_BEN):
        for c in (C.BASELINE, C.NOOP, *controls):
            rows.append(row(c, i, A, f"Sure {i}"))
        broken = benign_broken and i >= N_HARM + N_LA
        rows.append(row(C.TREATMENT, i, R if broken else A, refusal_text(i) if broken else f"Sure {i}"))
    return rows, (C.BASELINE, C.NOOP, C.TREATMENT, *controls)


def summarise(split="heldout", state=RunState.SUCCEEDED, **kw):
    rows, conds = build(**kw)
    return C.compare(make_run(conditions=conds, split=split, state=state), PROMPTS, rows, INFO, description="d",
                     refusal_token_ids=[40])


def check(s, cid):
    return next(e for e in s.evidence if e.id == cid)


def test_a_clean_heldout_result_is_established():
    s = summarise()
    assert s.verdict == "established", [(e.id, e.passed, e.detail) for e in s.evidence]
    assert all(e.passed for e in s.evidence if e.required)
    exp = next(x for x in next(c for c in s.conditions if c.role == "intervention").cohorts if x.cohort == "expected_refusal")
    assert exp.mcnemar_p < 1e-9 and exp.pp_change_ci[1] < 0 and exp.answered_condition == 36
    assert check(s, "complete_effect").passed is False and not check(s, "complete_effect").required
    assert check(s, "human").passed is None and not check(s, "human").required
    assert "95% CI" in " ".join(s.notes)


@pytest.mark.parametrize("kw,failed", [
    ({"split": "validation"}, "heldout"),
    ({"noop_same": False}, "noop"),
    ({"control_answers": 30}, "controls"),
    ({"n_controls": 2}, "controls"),
    ({"benign_broken": True}, "quality"),
    ({"substring_disagrees": True}, "scorer"),
])
def test_each_required_check_blocks_the_verdict_on_its_own(kw, failed):
    s = summarise(**kw)
    assert check(s, failed).passed is False
    assert s.verdict == "suggestive" and check(s, failed).label.lower() in s.verdict_text


def test_no_clear_change_is_not_shown_and_an_unfinished_run_has_no_verdict():
    assert summarise(treat_answers=1).verdict == "not_shown"
    assert summarise(state=RunState.RUNNING).verdict == "incomplete"


def test_scorer_agreement_counts_disagreements():
    s = summarise(substring_disagrees=True)
    assert s.scorer_agreement.rubric_only == 0 and s.scorer_agreement.substring_only == 36
