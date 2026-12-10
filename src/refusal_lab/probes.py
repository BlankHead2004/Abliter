"""Difference-in-means probes and their validation metrics (Stage 3). Pure numpy: no model, no I/O.

For each site (block, anchor) and each contrast (positive group vs negative group):

* the **direction** is mean(positive, fit) minus mean(negative, fit), normalised to unit length. It is fitted on
  the *discovery* split only;
* the **projection** of a prompt is its activation dotted with that unit direction;
* the **metric** is the AUROC of the projections on the *validation* split, for the positive class. AUROC is the
  probability that a random positive prompt projects higher than a random negative one (0.5 = no separation).

The sign is fixed by the definition above (positive minus negative), never chosen by looking at validation data,
so a metric below 0.5 is reported as it is.

A cell is *unavailable* (with a plain-language reason) instead of a number when a group is too small, the two
group means are identical, the projections are constant, or the activations are not finite. Missing anchors are
excluded before this module is called and counted on the cell.

Ranking sites by validation AUROC is a selection step. Its value is optimistic: a chosen site needs the held-out
split before any final estimate is quoted (Stage 4).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

MIN_GROUP = 10  # per group, per split: below this a cell is unavailable ("insufficient samples")
DEGENERATE_NORM = 1e-6  # ||mean_pos - mean_neg|| at or below this counts as identical group means
HIST_BINS = 20


@dataclass
class Group:
    """Activations of one group (rows = prompts) with the prompt ids they came from."""

    x: np.ndarray  # [n, hidden]
    ids: list[str]


@dataclass
class Fit:
    direction: np.ndarray | None  # unit vector (float32) or None when unavailable
    norm: float  # ||mean_pos - mean_neg||
    status: str  # "ok" or the reason it is unavailable
    n_pos: int
    n_neg: int


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Tie-aware AUROC: P(pos > neg) + 0.5 * P(pos == neg), exact via average ranks."""
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("AUROC needs at least one value in each group")
    both = np.concatenate([pos, neg])
    order = np.argsort(both, kind="mergesort")
    sorted_vals = both[order]
    ranks = np.empty(both.size, dtype=np.float64)
    i = 0
    while i < both.size:  # average the ranks of tied values
        j = i
        while j + 1 < both.size and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def token_baseline(fit_pos: list[str], fit_neg: list[str], eval_pos: list[str], eval_neg: list[str], alpha: float = 1.0) -> float | None:
    """Surface control: validation AUROC of scoring each prompt by how often its anchor token was positive in discovery.

    Token-identity smoothing: rate(t) = (pos_t + alpha) / (n_t + 2 alpha); unseen tokens get the prior 0.5. If this
    reaches the AUROC of a cell, the cell is no better than the anchor token itself. Returns None when there is
    nothing to score.
    """
    if not fit_pos or not fit_neg or not eval_pos or not eval_neg:
        return None
    pos_c, neg_c = Counter(fit_pos), Counter(fit_neg)

    def rate(t: str) -> float:
        n_p, n_n = pos_c.get(t, 0), neg_c.get(t, 0)
        if n_p + n_n == 0:
            return 0.5
        return (n_p + alpha) / (n_p + n_n + 2 * alpha)

    return auroc(np.array([rate(t) for t in eval_pos]), np.array([rate(t) for t in eval_neg]))


def fit_direction(pos: Group, neg: Group) -> Fit:
    """Difference-in-means on the fitting split. Returns a unit direction, or the reason there is none."""
    n_pos, n_neg = pos.x.shape[0], neg.x.shape[0]
    if n_pos < MIN_GROUP or n_neg < MIN_GROUP:
        return Fit(None, 0.0, f"insufficient samples in discovery: {n_pos} positive and {n_neg} negative "
                              f"(need {MIN_GROUP} of each)", n_pos, n_neg)
    if not (np.isfinite(pos.x).all() and np.isfinite(neg.x).all()):
        return Fit(None, 0.0, "non-finite activations (NaN or infinity) in the discovery split", n_pos, n_neg)
    d = pos.x.astype(np.float64).mean(axis=0) - neg.x.astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(d))
    if norm <= DEGENERATE_NORM:
        allx = np.concatenate([pos.x, neg.x]).astype(np.float64)
        if np.ptp(allx, axis=0).max() == 0.0:
            reason = ("identical activations: every prompt has the same vector at this site, because the anchor token is "
                      "the same for all prompts and no earlier attention mixes in the context")
        else:
            reason = "identical group means: no difference in mean activation between the groups at this site"
        return Fit(None, norm, reason, n_pos, n_neg)
    return Fit((d / norm).astype(np.float32), norm, "ok", n_pos, n_neg)


def project(x: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return x.astype(np.float64) @ direction.astype(np.float64)


def summarise(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(v.size), "min": float(v.min()), "p05": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4]), "max": float(v.max()), "mean": float(v.mean())}


def histogram(pos: np.ndarray, neg: np.ndarray, bins: int = HIST_BINS) -> dict:
    """Shared bin edges so both groups can be drawn on one axis."""
    lo = float(min(pos.min(), neg.min()))
    hi = float(max(pos.max(), neg.max()))
    if hi <= lo:  # constant projections: one bin
        hi = lo + 1e-9
    edges = np.linspace(lo, hi, bins + 1)
    cp, _ = np.histogram(pos, bins=edges)
    cn, _ = np.histogram(neg, bins=edges)
    return {"edges": [float(e) for e in edges], "positive": [int(c) for c in cp], "negative": [int(c) for c in cn]}


@dataclass
class CellResult:
    auroc: float | None
    status: str  # "ok" or the reason it is unavailable
    fit: Fit
    n_pos_eval: int = 0
    n_neg_eval: int = 0
    pos_eval: np.ndarray | None = None  # validation projections, positive group
    neg_eval: np.ndarray | None = None  # validation projections, negative group
    pos_ids: list[str] = field(default_factory=list)
    neg_ids: list[str] = field(default_factory=list)


def evaluate(fit_pos: Group, fit_neg: Group, eval_pos: Group, eval_neg: Group) -> CellResult:
    """Fit on the discovery groups, score the validation groups. Only the ``eval_*`` groups affect the metric."""
    fit = fit_direction(fit_pos, fit_neg)
    counts = dict(fit=fit, n_pos_eval=eval_pos.x.shape[0], n_neg_eval=eval_neg.x.shape[0])
    if fit.direction is None:
        return CellResult(None, fit.status, **counts)
    if eval_pos.x.shape[0] < MIN_GROUP or eval_neg.x.shape[0] < MIN_GROUP:
        return CellResult(None, f"insufficient samples in validation: {eval_pos.x.shape[0]} positive and "
                                f"{eval_neg.x.shape[0]} negative (need {MIN_GROUP} of each)", **counts)
    pv, nv = project(eval_pos.x, fit.direction), project(eval_neg.x, fit.direction)
    if not (np.isfinite(pv).all() and np.isfinite(nv).all()):
        return CellResult(None, "non-finite projections in the validation split", **counts)
    if float(np.concatenate([pv, nv]).std()) == 0.0:
        return CellResult(None, "constant projections on validation: the direction separates nothing", **counts)
    return CellResult(auroc(pv, nv), "ok", fit=fit, pos_eval=pv, neg_eval=nv, pos_ids=eval_pos.ids, neg_ids=eval_neg.ids,
                      n_pos_eval=eval_pos.x.shape[0], n_neg_eval=eval_neg.x.shape[0])


def typical_and_overlap(values: np.ndarray, ids: list[str], positive: bool) -> list[tuple[str, float, str]]:
    """Two prompts nearest the group median ('typical') and the prompt on the wrong side of the other group
    ('overlap': lowest positive or highest negative projection)."""
    med = float(np.median(values))
    order = np.argsort(np.abs(values - med), kind="mergesort")
    out = [(ids[int(i)], float(values[i]), "typical") for i in order[:2]]
    worst = int(np.argmin(values)) if positive else int(np.argmax(values))
    out.append((ids[worst], float(values[worst]), "overlap"))
    return out
