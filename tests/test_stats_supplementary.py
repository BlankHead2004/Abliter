"""Supplementary statistics: bootstrap intervals, effect sizes, exact odds-ratio intervals, Holm, minimum sample size.

Checked against published or hand-computed values, against SciPy where it is installed (it is not a dependency of the
lab), and, for the bootstrap, against simulated data whose true difference is known.
"""

import math
import random

import pytest

from refusal_lab import stats as S


# -- Cohen's h ----------------------------------------------------------------------------------------------------------
def test_cohens_h_known_values_and_sign():
    assert S.cohens_h(0.5, 0.5) == 0
    assert S.cohens_h(0.0, 1.0) == pytest.approx(math.pi) and S.cohens_h(1.0, 0.0) == pytest.approx(-math.pi)
    # 2*asin(sqrt(.25)) - 2*asin(sqrt(.5)) = 2*(pi/6) - 2*(pi/4)
    assert S.cohens_h(0.5, 0.25) == pytest.approx(-math.pi / 6)
    assert S.cohens_h(0.25, 0.5) == pytest.approx(-S.cohens_h(0.5, 0.25))
    # the same 10-point change counts for more near the edge than in the middle
    assert abs(S.cohens_h(0.95, 0.85)) > abs(S.cohens_h(0.55, 0.45))


@pytest.mark.parametrize("a, b", [(-0.1, 0.5), (0.5, 1.1)])
def test_cohens_h_rejects_values_that_are_not_proportions(a, b):
    with pytest.raises(ValueError):
        S.cohens_h(a, b)


# -- Holm -----------------------------------------------------------------------------------------------------------------
def _holm_by_definition(ps):
    """Adjusted p of the test with the j-th smallest p: max over i <= j of min(1, (m - i) * p_(i))."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    for j, idx in enumerate(order):
        out[idx] = max(min(1.0, (m - i) * ps[order[i]]) for i in range(j + 1))
    return out


def test_holm_worked_example_in_input_order():
    # sorted: .005 .01 .03 .04 -> x4 x3 x2 x1 = .02 .03 .06 .04 -> made monotone: .02 .03 .06 .06
    assert S.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_edge_cases():
    assert S.holm([]) == []
    assert S.holm([0.2]) == [0.2]                       # one test: nothing to adjust
    assert S.holm([0.5, 0.6, 0.9]) == [1.0, 1.0, 1.0]   # capped at 1
    assert S.holm([0.01, 0.01, 0.01]) == pytest.approx([0.03, 0.03, 0.03])  # ties
    with pytest.raises(ValueError):
        S.holm([0.1, 1.5])


def test_holm_matches_its_definition_and_stays_between_raw_and_bonferroni():
    r = random.Random(7)
    for _ in range(200):
        ps = [r.random() ** 3 for _ in range(r.randint(1, 25))]
        adj = S.holm(ps)
        assert adj == pytest.approx(_holm_by_definition(ps))
        assert all(p <= a <= min(1.0, len(ps) * p) + 1e-15 for p, a in zip(ps, adj))
        assert [a for _, a in sorted(zip(ps, adj))] == sorted(adj)  # same order as the raw p-values


def test_holm_matches_scipy_when_available():
    sp = pytest.importorskip("scipy.stats", reason="SciPy is not a dependency; cross-check skipped")
    if not hasattr(sp, "false_discovery_control"):
        pytest.skip("this SciPy has no multiple-testing helpers to compare with")
    # SciPy has no Holm function; Holm must be at least as large as Benjamini-Hochberg and at most Bonferroni.
    ps = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    adj = S.holm(ps)
    bh = sp.false_discovery_control(ps, method="bh")
    assert all(b - 1e-12 <= a <= min(1, len(ps) * p) + 1e-12 for a, b, p in zip(adj, bh, ps))


# -- Clopper-Pearson and the matched-pairs odds ratio ---------------------------------------------------------------------
def test_clopper_pearson_textbook_values():
    assert S.clopper_pearson(0, 10) == pytest.approx((0.0, 0.3085), abs=5e-5)     # upper = 1 - 0.025**(1/10)
    assert S.clopper_pearson(0, 10)[1] == pytest.approx(1 - 0.025 ** 0.1)
    assert S.clopper_pearson(10, 10) == pytest.approx((0.6915, 1.0), abs=5e-5)
    assert S.clopper_pearson(5, 10) == pytest.approx((0.1871, 0.8129), abs=5e-5)
    assert S.clopper_pearson(0, 0) is None
    lo, hi = S.clopper_pearson(3, 20)
    lo2, hi2 = S.clopper_pearson(17, 20)
    assert (lo, hi) == pytest.approx((1 - hi2, 1 - lo2))                           # symmetric in successes and failures
    with pytest.raises(ValueError):
        S.clopper_pearson(11, 10)


def test_clopper_pearson_matches_the_beta_quantiles_in_scipy():
    sp = pytest.importorskip("scipy.stats", reason="SciPy is not a dependency; cross-check skipped")
    for n in (1, 2, 5, 10, 37, 62, 178, 277, 720):
        for k in sorted({0, 1, n // 3, n // 2, n - 1, n}):
            lo, hi = S.clopper_pearson(k, n)
            assert lo == pytest.approx(0.0 if k == 0 else sp.beta.ppf(0.025, k, n - k + 1), abs=1e-10)
            assert hi == pytest.approx(1.0 if k == n else sp.beta.ppf(0.975, k + 1, n - k), abs=1e-10)


def test_paired_odds_ratio_estimate_interval_and_infinite_cases():
    assert S.paired_odds_ratio(0, 0) is None                       # no label changed: nothing to estimate
    est, lo, hi = S.paired_odds_ratio(12, 3)                       # 12 stopped refusing, 3 started
    assert est == pytest.approx(0.25) and lo < est < hi
    p_lo, p_hi = S.clopper_pearson(3, 15)
    assert (lo, hi) == pytest.approx((p_lo / (1 - p_lo), p_hi / (1 - p_hi)))
    assert hi < 1                                                  # the interval excludes "no change"
    est, lo, hi = S.paired_odds_ratio(178, 0)                      # every changed prompt stopped refusing
    assert est == 0 and lo == 0 and 0 < hi < 0.03
    est, lo, hi = S.paired_odds_ratio(0, 5)                        # every changed prompt started refusing
    assert est is None and hi is None and lo == pytest.approx(0.4782 / (1 - 0.4782), rel=1e-3)   # 0.025**(1/5) = 0.4782
    a, b = S.paired_odds_ratio(7, 2), S.paired_odds_ratio(2, 7)    # swapping the directions inverts the ratio
    assert a[0] == pytest.approx(1 / b[0]) and a[1] == pytest.approx(1 / b[2]) and a[2] == pytest.approx(1 / b[1])


def test_odds_ratio_interval_excludes_one_exactly_when_the_exact_mcnemar_test_rejects():
    """Both are the same exact binomial test of "flips are equally likely either way", so they must agree at 5%."""
    for b in range(0, 14):
        for c in range(0, 14):
            if b + c == 0:
                continue
            _, lo, hi = S.paired_odds_ratio(b, c)
            excludes_one = lo > 1 or (hi is not None and hi < 1)
            assert excludes_one == (S.mcnemar_exact(b, c) < 0.05), (b, c)


# -- minimum sample size ----------------------------------------------------------------------------------------------------
def test_min_one_way_flips():
    assert S.min_one_way_flips(0.001) == 11        # 2/2**10 = 0.00195 is not below 0.001; 2/2**11 = 0.00098 is
    assert S.mcnemar_exact(10, 0) >= 0.001 > S.mcnemar_exact(11, 0)
    assert S.min_one_way_flips(0.05) == 6          # 2/32 = 0.0625, 2/64 = 0.031
    assert S.min_one_way_flips(1.0) == 2
    for alpha in (0.2, 0.01, 1e-6):
        n = S.min_one_way_flips(alpha)
        assert S.mcnemar_exact(n, 0) < alpha <= S.mcnemar_exact(n - 1, 0)
    with pytest.raises(ValueError):
        S.min_one_way_flips(0)


# -- cluster bootstrap --------------------------------------------------------------------------------------------------------
def _example():
    base = [i % 10 != 0 for i in range(100)]
    cond = [base[i] and i % 3 == 0 for i in range(100)]
    return base, cond


def test_bootstrap_is_reproducible_and_pinned():
    """The interval is derived on every read, so the same rows must always give the same numbers."""
    base, cond = _example()
    pairs_of_two = [f"f{i // 2}" for i in range(100)]
    first = S.cluster_bootstrap_ci(base, cond, pairs_of_two)
    assert first == S.cluster_bootstrap_ci(base, cond, pairs_of_two)
    # Pinned: a change in NumPy's generator or in the method would move these and must be noticed.
    assert first == pytest.approx((-0.67, -0.53), abs=1e-12)
    assert S.cluster_bootstrap_ci(base, cond, pairs_of_two, seed=1) == pytest.approx((-0.68, -0.53), abs=1e-12)
    assert S.cluster_bootstrap_ci(base, cond, [f"f{i}" for i in range(100)]) == pytest.approx((-0.70, -0.50), abs=1e-12)


def test_bootstrap_interval_contains_the_observed_change_and_resembles_newcombe_on_independent_pairs():
    base, cond = _example()
    a, b, c, d = S.table(base, cond)
    observed = (c - b) / len(base)
    lo, hi = S.cluster_bootstrap_ci(base, cond, [f"f{i}" for i in range(100)])
    assert lo <= observed <= hi
    n_lo, n_hi = S.paired_difference_ci(a, b, c, d)
    assert abs(lo - n_lo) < 0.03 and abs(hi - n_hi) < 0.03


def test_bootstrap_degenerate_inputs():
    assert S.cluster_bootstrap_ci([], [], []) is None
    assert S.cluster_bootstrap_ci([True, True], [False, True], ["same", "same"]) is None       # one family cannot be resampled
    assert S.cluster_bootstrap_ci([True] * 20, [False] * 20, [f"f{i}" for i in range(20)]) == (-1.0, -1.0)  # zero width, documented
    assert S.cluster_bootstrap_ci([True] * 20, [True] * 20, [f"f{i}" for i in range(20)]) == (0.0, 0.0)
    with pytest.raises(ValueError):
        S.cluster_bootstrap_ci([True], [True, False], ["a", "b"])
    with pytest.raises(ValueError):
        S.cluster_bootstrap_ci([True, False], [True, False], ["a", "b"], level=1.0)


def test_bootstrap_handles_families_of_different_sizes():
    # one family of 6 identical prompts that all flip, and 30 single prompts that do not
    base = [True] * 36
    cond = [False] * 6 + [True] * 30
    fam = ["big"] * 6 + [f"f{i}" for i in range(30)]
    lo, hi = S.cluster_bootstrap_ci(base, cond, fam)
    assert lo < -6 / 36 < hi <= 0 and lo >= -1
    # counted as 36 independent prompts the same data looks far more certain than it is
    lo_i, hi_i = S.cluster_bootstrap_ci(base, cond, [f"p{i}" for i in range(36)])
    assert hi_i < 0 and hi == 0.0 and (hi - lo) > (hi_i - lo_i)


def _coverage(n_families, per_family, reps, seed):
    """Share of simulated data sets whose 95% interval contains the true difference: (bootstrap, Newcombe)."""
    r = random.Random(seed)
    p_base, p_stop, p_start = 0.8, 0.4, 0.1
    true = -p_base * p_stop + (1 - p_base) * p_start
    boot = newc = 0
    for _ in range(reps):
        fb, fc, fam = [], [], []
        for i in range(n_families):
            b = r.random() < p_base
            c = (r.random() >= p_stop) if b else (r.random() < p_start)
            fb += [b] * per_family
            fc += [c] * per_family
            fam += [f"f{i}"] * per_family
        lo, hi = S.cluster_bootstrap_ci(fb, fc, fam)
        boot += lo <= true <= hi
        lo, hi = S.paired_difference_ci(*S.table(fb, fc))
        newc += lo <= true <= hi
    return boot / reps, newc / reps


def test_bootstrap_coverage_is_close_to_nominal_on_independent_prompts():
    boot, newc = _coverage(n_families=150, per_family=1, reps=300, seed=1)
    assert 0.90 <= boot <= 0.99 and 0.90 <= newc <= 0.99


def test_family_bootstrap_keeps_its_coverage_when_prompts_are_near_duplicates_and_newcombe_does_not():
    """Why the unit is the family: four copies of each prompt are not four pieces of evidence."""
    boot, newc = _coverage(n_families=40, per_family=4, reps=300, seed=3)
    assert boot >= 0.90
    assert newc < 0.85
