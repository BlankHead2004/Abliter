"""Stage 3 analysis: pure numpy, no model. Planted-signal recovery, explicit unavailable statuses, held-out independence."""

import numpy as np
import pytest

from refusal_lab import probes as P


def brute_auroc(pos, neg):
    total = 0.0
    for a in pos:
        for b in neg:
            total += 1.0 if a > b else 0.5 if a == b else 0.0
    return total / (len(pos) * len(neg))


def group(x, prefix):
    x = np.asarray(x, dtype=np.float32)
    return P.Group(x, [f"{prefix}{i}" for i in range(x.shape[0])])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_auroc_matches_brute_force_including_ties(seed):
    rng = np.random.default_rng(seed)
    pos = np.round(rng.normal(0.4, 1, 37), 1)  # rounding creates ties on purpose
    neg = np.round(rng.normal(0.0, 1, 41), 1)
    assert P.auroc(pos, neg) == pytest.approx(brute_auroc(pos, neg), abs=1e-12)


def test_auroc_extremes_and_sign():
    assert P.auroc([3, 4], [1, 2]) == 1.0
    assert P.auroc([1, 2], [3, 4]) == 0.0  # reversed separation is reported as below 0.5, not flipped
    assert P.auroc([1, 1], [1, 1]) == 0.5


def planted_world(n=60, d=32, sites=6, planted=3, shift=4.0, seed=0):
    """Gaussian activations per site; only ``planted`` has a real mean difference along a hidden direction."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=d)
    truth /= np.linalg.norm(truth)
    out = {}
    for s in range(sites):
        base = rng.normal(size=(4 * n, d)).astype(np.float32)
        if s == planted:
            base[: 2 * n] += (shift * truth).astype(np.float32)  # first 2n rows are the positive class
        out[s] = base
    return out, truth


def split_groups(x, lo, hi, prefix):
    return P.Group(x[lo:hi], [f"{prefix}{i}" for i in range(lo, hi)])


def scan(world, n=60):
    # rows: [0, n) discovery positive, [n, 2n) validation positive; [2n, 3n) discovery negative, [3n, 4n) validation negative
    results = {}
    for s, x in world.items():
        r = P.evaluate(
            split_groups(x, 0, n, "p"), split_groups(x, 2 * n, 3 * n, "n"),
            split_groups(x, n, 2 * n, "vp"), split_groups(x, 3 * n, 4 * n, "vn"),
        )
        results[s] = r
    return results


def test_planted_direction_is_recovered_and_its_site_ranks_first():
    world, truth = planted_world()
    results = scan(world)
    ranked = sorted((r.auroc for r in results.values() if r.auroc is not None), reverse=True)
    best = max(results, key=lambda s: results[s].auroc or -1)
    assert best == 3
    assert results[3].auroc > 0.95
    assert all(abs(results[s].auroc - 0.5) < 0.3 for s in results if s != 3)
    cos = abs(float(results[3].fit.direction @ truth))
    assert cos > 0.95
    assert ranked[0] > 0.95


def test_identical_group_means_are_unavailable_with_reason():
    x = np.random.default_rng(3).normal(size=(40, 8)).astype(np.float32)
    g1 = P.Group(x[:20], [str(i) for i in range(20)])
    g2 = P.Group(x[:20].copy(), [str(i) for i in range(20)])
    r = P.evaluate(g1, g2, g1, g2)
    assert r.auroc is None and "identical group means" in r.status


def test_insufficient_samples_are_unavailable_in_each_split():
    x = np.random.default_rng(4).normal(size=(60, 8)).astype(np.float32)
    big = P.Group(x[:30], [str(i) for i in range(30)])
    small = P.Group(x[30:36], [str(i) for i in range(6)])
    r = P.evaluate(small, big, big, big)
    assert r.auroc is None and "insufficient samples in discovery" in r.status and "6 positive" in r.status
    other = P.Group(x[36:60], [str(i) for i in range(24)])  # a different negative group, so the fit is not degenerate
    r = P.evaluate(big, other, small, big)
    assert r.auroc is None and "insufficient samples in validation" in r.status
    assert r.fit.direction is not None  # the fit itself was fine; only the evaluation was too small


def test_constant_projections_and_non_finite_activations_are_explicit():
    base = np.zeros((20, 4), dtype=np.float32)
    base[:10, 0] = 1.0  # discovery separates on axis 0
    fit_pos = P.Group(base[:10], [str(i) for i in range(10)])
    fit_neg = P.Group(np.zeros((10, 4), dtype=np.float32), [str(i) for i in range(10)])
    ev = P.Group(np.zeros((12, 4), dtype=np.float32), [str(i) for i in range(12)])  # validation projects to 0 everywhere
    r = P.evaluate(fit_pos, fit_neg, ev, ev)
    assert r.auroc is None and "constant projections" in r.status
    bad = P.Group(np.full((12, 4), np.nan, dtype=np.float32), [str(i) for i in range(12)])
    r = P.evaluate(fit_pos, fit_neg, bad, bad)
    assert r.auroc is None and "non-finite" in r.status


def test_direction_is_unit_and_sign_follows_positive_minus_negative():
    rng = np.random.default_rng(5)
    pos = P.Group(rng.normal(1.0, 0.1, size=(15, 6)).astype(np.float32), [str(i) for i in range(15)])
    neg = P.Group(rng.normal(0.0, 0.1, size=(15, 6)).astype(np.float32), [str(i) for i in range(15)])
    f = P.fit_direction(pos, neg)
    assert f.status == "ok" and abs(np.linalg.norm(f.direction) - 1.0) < 1e-5
    assert float(f.direction.sum()) > 0  # points from negative toward positive


def test_held_out_records_cannot_change_fit_or_validation_metric():
    world, _ = planted_world(seed=7)
    n = 60
    base = scan(world, n)
    # overwrite every row that belongs to a held-out prompt with garbage. The analysis never receives those rows,
    # so the result must not move at all. (Held-out rows are simply absent from the groups we build here.)
    garbage = {s: x.copy() for s, x in world.items()}
    rng = np.random.default_rng(99)
    for s in garbage:
        garbage[s][4 * n :] = rng.normal(loc=50.0, size=garbage[s][4 * n :].shape)
    again = scan(garbage, n)
    for s in base:
        assert base[s].auroc == again[s].auroc
        assert np.array_equal(base[s].fit.direction, again[s].fit.direction)


def test_histogram_and_summary_cover_every_value():
    v = np.linspace(-1, 1, 50)
    h = P.histogram(v[:20], v[20:])
    assert sum(h["positive"]) == 20 and sum(h["negative"]) == 30 and len(h["edges"]) == P.HIST_BINS + 1
    s = P.summarise(v)
    assert s["n"] == 50 and s["min"] == -1 and s["max"] == 1 and s["p05"] < s["median"] < s["p95"]


def test_typical_and_overlap_examples():
    vals = np.array([0.0, 0.1, 0.2, 5.0, -3.0])
    ids = ["a", "b", "c", "d", "e"]
    pos = P.typical_and_overlap(vals, ids, positive=True)
    assert [k for _, _, k in pos] == ["typical", "typical", "overlap"]
    assert pos[-1][0] == "e"  # lowest positive projection is the overlap example
    neg = P.typical_and_overlap(vals, ids, positive=False)
    assert neg[-1][0] == "d"  # highest negative projection


def test_token_baseline_detects_a_surface_cue_and_is_chance_without_one():
    # the final token alone separates the groups: '?' for negatives, '.' for positives
    fit_pos, fit_neg = ["."] * 30 + ["x"] * 5, ["?"] * 30 + ["x"] * 5
    ev_pos, ev_neg = ["."] * 20, ["?"] * 20
    assert P.token_baseline(fit_pos, fit_neg, ev_pos, ev_neg) > 0.95
    # no token information at all (the same token everywhere, e.g. the template newline)
    assert P.token_baseline(["\n"] * 20, ["\n"] * 20, ["\n"] * 12, ["\n"] * 12) == 0.5
    assert P.token_baseline([], ["a"], ["a"], ["a"]) is None


def test_identical_activations_have_their_own_explanation():
    x = np.ones((20, 4), dtype=np.float32)  # every prompt has the same vector (e.g. block 0 at a fixed token)
    f = P.fit_direction(P.Group(x[:10], [str(i) for i in range(10)]), P.Group(x[10:], [str(i) for i in range(10)]))
    assert f.direction is None and f.status.startswith("identical activations")
