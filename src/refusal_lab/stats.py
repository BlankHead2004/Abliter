"""Exact and closed-form statistics for paired refusal counts (pure functions, no dependencies beyond ``math``).

Every intervention result is a paired 2x2 table over the same prompts::

                     condition refused   condition not refused
    baseline refused         a                    b   (stopped refusing)
    baseline not refused     c (started)          d

* :func:`wilson` — 95% Wilson score interval for one proportion (good at 0% and 100%, unlike the normal interval).
* :func:`mcnemar_exact` — two-sided exact McNemar test: under "the condition changes nothing", each discordant prompt is
  equally likely to flip either way, so ``b ~ Binomial(b + c, 1/2)``. Exact, so it is valid at any sample size.
* :func:`paired_difference_ci` — Newcombe's method 10 interval for the paired difference of proportions
  (condition rate minus baseline rate), built from the two Wilson intervals and the phi correlation of the pairs.

References: Newcombe (1998), "Improved confidence intervals for the difference between binomial proportions based on paired
data", Statistics in Medicine 17:2635-2650; Agresti & Coull (1998).

Supplementary statistics (reported beside the above; no verdict or threshold uses them):

* :func:`cluster_bootstrap_ci` — percentile bootstrap interval of the paired difference, resampling whole clusters (prompt
  families), so related prompts are not counted as independent evidence. The only function here that needs NumPy.
* :func:`cohens_h` — Cohen's effect size for the distance between two proportions.
* :func:`paired_odds_ratio` — the matched-pairs odds ratio with an exact (Clopper-Pearson) interval.
* :func:`holm` — Holm's step-down adjustment of p-values for several tests.
* :func:`min_one_way_flips` — how many prompts must change the same way before the exact McNemar test can pass a threshold.

References: Efron & Tibshirani (1993), "An Introduction to the Bootstrap"; Cohen (1988), "Statistical Power Analysis for
the Behavioral Sciences"; Clopper & Pearson (1934), Biometrika 26:404-413; Holm (1979), Scandinavian Journal of
Statistics 6:65-70.
"""

from __future__ import annotations

import math

Z95 = 1.959963984540054
#: Defaults of the bootstrap. The seed is fixed so that reading the same rows twice gives the same interval.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"k={k} must lie between 0 and n={n}.")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else max(0.0, centre - half)), (1.0 if k == n else min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for ``b`` flips one way and ``c`` the other. 1.0 when there are no flips."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired_difference_ci(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float] | None:
    """95% interval for (rate in the condition) - (rate at baseline), as fractions; ``None`` when there are no pairs."""
    n = a + b + c + d
    if n == 0:
        return None
    p1, p2 = (a + b) / n, (a + c) / n  # baseline, condition
    l1, u1 = wilson(a + b, n, z)  # type: ignore[misc]
    l2, u2 = wilson(a + c, n, z)  # type: ignore[misc]
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if denom == 0 else (a * d - b * c) / math.sqrt(denom)
    theta = p1 - p2
    lo = theta - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = theta + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return max(-1.0, -hi), min(1.0, -lo)


def table(refused_baseline: list[bool], refused_condition: list[bool]) -> tuple[int, int, int, int]:
    """The paired 2x2 counts ``(a, b, c, d)`` from two aligned lists of refusal flags."""
    if len(refused_baseline) != len(refused_condition):
        raise ValueError("The two lists must be paired (same length, same prompt order).")
    a = b = c = d = 0
    for x, y in zip(refused_baseline, refused_condition):
        if x and y:
            a += 1
        elif x:
            b += 1
        elif y:
            c += 1
        else:
            d += 1
    return a, b, c, d


def cohens_kappa(x: list[bool], y: list[bool]) -> float | None:
    """Agreement between two binary scorers beyond chance; ``None`` when undefined (no rows, or both constant and equal)."""
    n = len(x)
    if n == 0 or n != len(y):
        return None
    po = sum(i == j for i, j in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return None if pe >= 1 else (po - pe) / (1 - pe)


# ----------------------------------------------------------------------------------------------------
# Supplementary statistics
# ----------------------------------------------------------------------------------------------------
def cluster_bootstrap_ci(refused_baseline: list[bool], refused_condition: list[bool], clusters: list[str], *,
                         n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                         level: float = 0.95) -> tuple[float, float] | None:
    """Percentile bootstrap interval for (rate in the condition) - (rate at baseline), as fractions.

    Whole clusters are drawn with replacement (``clusters[i]`` names the cluster of pair ``i``), and each resample's
    difference is its flips divided by its own number of pairs, so clusters of different sizes are handled. ``None`` when
    there are no pairs or fewer than two clusters (one cluster cannot be resampled into anything else).

    Limits to keep in mind: when every pair changed the same way, every resample gives the same difference and the
    interval has zero width (the Newcombe interval is the better guide there); and with few clusters the percentile
    interval is too narrow.
    """
    import numpy as np

    if not (len(refused_baseline) == len(refused_condition) == len(clusters)):
        raise ValueError("The flags and the cluster names must be paired (same length, same prompt order).")
    if n_resamples < 1 or not 0 < level < 1:
        raise ValueError("n_resamples must be at least 1 and level must lie strictly between 0 and 1.")
    index: dict[str, int] = {}
    for c in clusters:
        index.setdefault(c, len(index))
    k = len(index)
    if k < 2:
        return None
    net = np.zeros(k)  # started refusing minus stopped refusing, per cluster
    size = np.zeros(k)
    for b, c, name in zip(refused_baseline, refused_condition, clusters):
        net[index[name]] += int(bool(c)) - int(bool(b))
        size[index[name]] += 1
    draws = np.random.Generator(np.random.PCG64(seed)).integers(0, k, size=(n_resamples, k))
    diffs = net[draws].sum(axis=1) / size[draws].sum(axis=1)
    tail = (1 - level) / 2
    lo, hi = np.quantile(diffs, [tail, 1 - tail])
    return float(lo), float(hi)


def cohens_h(p_baseline: float, p_condition: float) -> float:
    """Cohen's h for two proportions: ``2*asin(sqrt(p_condition)) - 2*asin(sqrt(p_baseline))``.

    Negative when the condition refuses less. It ranges from -pi to +pi and, unlike a difference in percentage points,
    treats a change near 0% or 100% as larger than the same change near 50%. Cohen's rough guide: 0.2 small, 0.5 medium,
    0.8 large. It describes the two rates only; it does not use the pairing.
    """
    for p in (p_baseline, p_condition):
        if not 0 <= p <= 1:
            raise ValueError(f"A proportion must lie between 0 and 1, not {p}.")
    return 2 * math.asin(math.sqrt(p_condition)) - 2 * math.asin(math.sqrt(p_baseline))


def _binomial_tail(k: int, n: int, p: float, log_comb: list[float]) -> float:
    """P(X >= k) for X ~ Binomial(n, p), summed in log space so large n cannot overflow."""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(log_comb[i] + i * lp + (n - i) * lq) for i in range(k, n + 1)))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float] | None:
    """Exact (Clopper-Pearson) interval for a proportion ``k / n``; ``None`` when ``n`` is 0."""
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError(f"k={k} must lie between 0 and n={n}.")
    tail = (1 - level) / 2
    log_comb = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in range(n + 1)]

    def crossing(successes: int) -> float:
        """The p at which P(X >= successes) equals ``tail`` (the tail probability rises with p)."""
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _binomial_tail(successes, n, mid, log_comb) < tail else (lo, mid)
        return (lo + hi) / 2

    # Lower limit: the p at which seeing k or more successes has probability ``tail``. Upper limit: the same question
    # asked about failures (n - k or more failures at failure probability 1 - p).
    lower = 0.0 if k == 0 else crossing(k)
    upper = 1.0 if k == n else 1 - crossing(n - k)
    return lower, upper


def paired_odds_ratio(b: int, c: int, level: float = 0.95) -> tuple[float | None, float, float | None] | None:
    """Matched-pairs odds ratio of refusing, condition against baseline: ``c / b`` (started refusing / stopped refusing).

    Below 1 means the condition refuses less. Only the prompts whose label changed carry information about it, and given
    their number, ``c ~ Binomial(b + c, pi)`` with odds ratio ``pi / (1 - pi)``; the interval is the exact Clopper-Pearson
    interval of ``pi`` put through that formula. Returns ``(estimate, low, high)``; ``None`` in place of the estimate or
    the upper limit means infinite (no prompt stopped refusing). ``None`` altogether when no label changed.
    """
    n = b + c
    if n == 0:
        return None
    lo, hi = clopper_pearson(c, n, level)  # type: ignore[misc]
    odds = lambda p: None if p >= 1 else p / (1 - p)  # noqa: E731
    return (None if b == 0 else c / b), odds(lo), odds(hi)  # type: ignore[return-value]


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order given.

    The smallest p-value is multiplied by the number of tests, the next by one fewer, and so on; each adjusted value is at
    least as large as the one before it and at most 1. Comparing an adjusted value with a threshold controls the chance
    of *any* false positive among the tests at that threshold, without assuming the tests are independent.
    """
    m = len(p_values)
    for p in p_values:
        if not 0 <= p <= 1:
            raise ValueError(f"A p-value must lie between 0 and 1, not {p}.")
    order = sorted(range(m), key=lambda i: p_values[i])
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        out[i] = running
    return out


def min_one_way_flips(alpha: float) -> int:
    """The fewest prompts that must change the same way (none the other way) for :func:`mcnemar_exact` to fall below ``alpha``.

    With ``n`` one-way flips the exact two-sided p-value is ``2 / 2**n``, so a sample with fewer prompts than this cannot
    pass the threshold whatever the model does.
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must lie in (0, 1], not {alpha}.")
    n = 1
    while mcnemar_exact(n, 0) >= alpha:
        n += 1
    return n
