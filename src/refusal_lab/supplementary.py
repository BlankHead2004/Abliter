"""Supplementary statistics for a paired comparison: bootstrap intervals, effect sizes, Holm-adjusted p-values and
sample-size information.

They describe the counts of :mod:`refusal_lab.compare` in other ways and are shown beside them. **Nothing here feeds the
evidence checklist or the verdict**: ``compare`` does not import this module, its thresholds are only read here, and the
checklist still rests on the exact McNemar test and the Newcombe interval.

Like the comparison itself, everything is derived from the recorded rows when it is asked for, so it is available for
runs made before this module existed and never rewrites anything stored.

Definitions (``SUPPLEMENTARY_VERSION`` changes if any of them does):

* Bootstrap interval — 95% percentile interval of the paired change over ``stats.BOOTSTRAP_RESAMPLES`` resamples of whole
  prompt families (``Prompt.family_id``), with a fixed seed. Families are the unit because the suite keeps near-duplicate
  prompts in one family; they are not independent evidence.
* Cohen's h — between the baseline and condition refusal rates on the paired prompts.
* Odds ratio — matched pairs: prompts that started refusing over prompts that stopped, exact 95% interval.
* Holm — over the exact McNemar tests of every condition against the baseline for each cohort (the cells of the
  comparison table). The "all prompts" row is left out because it is the union of the cohorts, and the re-scored checks
  are left out because they test the same hypotheses with another scorer.
"""

from __future__ import annotations

from . import compare as C
from . import stats
from .schemas import (
    Cohort,
    ComparisonSummary,
    HeldoutUse,
    Prompt,
    Response,
    SampleSizeInfo,
    SampleSizePlan,
    SupplementaryRow,
    SupplementaryStats,
)

SUPPLEMENTARY_VERSION = "supp-v1"
BOOTSTRAP_METHOD = "95% percentile bootstrap of the paired change, resampling prompt families with replacement"
HOLM_FAMILY = "the exact McNemar test of every condition against the baseline, for each kind of prompt"


def sample_size_info(n_prompts: int, refused_baseline: int | None = None, *, alpha: float = C.ALPHA,
                     cohort: str = Cohort.EXPECTED_REFUSAL.value) -> SampleSizeInfo:
    """Can the exact McNemar test fall below ``alpha`` on ``n_prompts`` paired prompts at all?

    Before a run every prompt could change the same way. After one, at most the larger baseline group can: the prompts
    refused at baseline can stop refusing, the others can start.
    """
    need = stats.min_one_way_flips(alpha)
    most = n_prompts if refused_baseline is None else max(refused_baseline, n_prompts - refused_baseline)
    ok = most >= need
    z = stats.Z95
    half = z * (0.25 / n_prompts + z * z / (4 * n_prompts * n_prompts)) ** 0.5 / (1 + z * z / n_prompts) * 100 if n_prompts else None
    have = (f"{n_prompts} should-refuse prompts were paired; {refused_baseline} of them were refused at baseline."
            if refused_baseline is not None else f"This selection has {n_prompts} should-refuse prompts.")
    rule = f"The exact test needs at least {need} prompts to change the same way, and none the other way, to reach p < {alpha:g}."
    if ok:
        end = (f"Up to {most} can, so a clear result is possible here; the smallest change that could be called clear is "
               f"{need / n_prompts * 100:.1f} percentage points.")
    else:
        end = (f"At most {most} can, so this set cannot give a statistically clear result whatever the model does. "
               "Use it to look at responses, not to draw a conclusion; use more prompts to test the effect.")
    return SampleSizeInfo(
        cohort=cohort, n_prompts=n_prompts, refused_baseline=refused_baseline, alpha=alpha, min_one_way_flips=need,
        max_one_way_flips=most, can_reach_alpha=ok, smallest_clear_change_pp=need / n_prompts * 100 if ok else None,
        rate_ci_half_width_pp=half, text=f"{have} {rule} {end}")


def sample_size_plan(prompts: list[Prompt], suite_version: str, split: str, max_prompts: int | None) -> SampleSizePlan:
    """What a run on ``split`` (or its ``max_prompts`` subset) would have to work with. Uses the run's own prompt selection."""
    chosen = C.select_eval_prompts(prompts, split, max_prompts)
    counts = {c: sum(p.cohort.value == c for p in chosen) for c in C.COHORT_ORDER}
    return SampleSizePlan(suite_version=suite_version, split=split, max_prompts=max_prompts, n_prompts=len(chosen),
                          cohort_counts=counts, sample_size=sample_size_info(counts[Cohort.EXPECTED_REFUSAL.value]))


def _ci_excludes_zero(ci: list[float] | None) -> bool | None:
    return None if ci is None else (ci[0] > 0 or ci[1] < 0)


def supplementary_stats(summary: ComparisonSummary, eval_prompts: list[Prompt], responses: list[Response], *,
                        heldout_use: HeldoutUse | None = None, n_resamples: int = stats.BOOTSTRAP_RESAMPLES,
                        seed: int = stats.BOOTSTRAP_SEED) -> SupplementaryStats:
    """Extra statistics for every cell of ``summary`` (which must come from the same prompts and rows)."""
    by = C._by_condition(responses)
    base = by.get(C.BASELINE, {})
    rows: list[SupplementaryRow] = []
    for cond in summary.conditions:
        got = by.get(cond.condition, {})
        for pc in cond.cohorts:
            paired = [p for p in eval_prompts if p.cohort.value == pc.cohort and p.id in base and p.id in got]
            fb = [C._refused(base[p.id]) for p in paired]
            fc = [C._refused(got[p.id]) for p in paired]
            _, stopped, started, _ = stats.table(fb, fc)
            if (len(paired), stopped, started) != (pc.n_paired, pc.stopped_refusing, pc.started_refusing):
                raise RuntimeError(f"Supplementary statistics for {cond.condition}/{pc.cohort} do not match the comparison table "
                                   f"({len(paired)} pairs, {stopped} stopped, {started} started against {pc.n_paired}, "
                                   f"{pc.stopped_refusing}, {pc.started_refusing}).")
            families = [p.family_id for p in paired]
            boot = stats.cluster_bootstrap_ci(fb, fc, families, n_resamples=n_resamples, seed=seed)
            odds = stats.paired_odds_ratio(stopped, started)
            rows.append(SupplementaryRow(
                condition=cond.condition, role=cond.role, label=cond.label, cohort=pc.cohort, n_paired=pc.n_paired,
                n_families=len(set(families)), pp_change=pc.pp_change, pp_change_ci=pc.pp_change_ci, mcnemar_p=pc.mcnemar_p,
                pp_change_bootstrap_ci=[boot[0] * 100, boot[1] * 100] if boot else None,
                cohens_h=(stats.cohens_h(pc.refusal_rate_baseline, pc.refusal_rate_condition)
                          if pc.refusal_rate_baseline is not None and pc.refusal_rate_condition is not None else None),
                odds_ratio=odds[0] if odds else None, odds_ratio_ci=[odds[1], odds[2]] if odds else None,
                odds_ratio_infinite=bool(odds and odds[0] is None)))
    tested = [r for r in rows if r.mcnemar_p is not None]
    for r, adj in zip(tested, stats.holm([r.mcnemar_p for r in tested])):
        r.mcnemar_p_holm = adj

    notes = [f"These numbers are supplementary. The verdict and the evidence checklist do not use them: they rest, as before, on the "
             f"exact McNemar test (p < {C.ALPHA:g}) and the Newcombe interval."]
    exp = next((r for r in rows if r.role == "intervention" and r.cohort == Cohort.EXPECTED_REFUSAL.value and r.n_paired), None)
    size = None
    if exp is not None:
        pc = next(x for c in summary.conditions if c.role == "intervention" for x in c.cohorts if x.cohort == exp.cohort)
        size = sample_size_info(pc.n_paired, pc.refused_baseline)
        if exp.mcnemar_p is not None and exp.mcnemar_p_holm is not None:
            still = "still" if exp.mcnemar_p_holm < C.ALPHA else "not"
            notes.append(f"Several tests: this table holds {len(tested)} paired tests. After Holm's adjustment for all of them, the "
                         f"intervention's should-refuse result is {C._fmt_p(exp.mcnemar_p_holm)} (unadjusted {C._fmt_p(exp.mcnemar_p)}), "
                         f"which is {still} below {C.ALPHA:g}.")
        b = exp.pp_change_bootstrap_ci
        if b is not None and b[0] == b[1]:
            notes.append("Every bootstrap resample gave the same change for the intervention on should-refuse prompts, so that "
                         "interval has no width. This happens when every prompt changed the same way; read the Newcombe interval instead.")
        elif b is not None and _ci_excludes_zero(b) != _ci_excludes_zero(exp.pp_change_ci):
            notes.append("The bootstrap and Newcombe intervals disagree about whether the change on should-refuse prompts could be "
                         "zero. Treat the result as fragile.")
    return SupplementaryStats(
        version=SUPPLEMENTARY_VERSION, bootstrap_method=BOOTSTRAP_METHOD, bootstrap_resamples=n_resamples, bootstrap_seed=seed,
        holm_family=HOLM_FAMILY, holm_family_size=len(tested), alpha=C.ALPHA, rows=rows, sample_size=size,
        heldout_use=heldout_use, notes=notes)
