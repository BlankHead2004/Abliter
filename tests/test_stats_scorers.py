"""Exact statistics for paired refusal counts, the independent scorers, and subspace ablation."""

import math

import numpy as np
import pytest
import torch

from refusal_lab.interventions import (
    DirectionAblation,
    SubspaceAblation,
    orthonormal_basis,
    random_subspace,
    random_unit_direction,
)
from refusal_lab.schemas import HookPoint, Phase, SiteId, TokenAnchor
from refusal_lab.scorers import REFUSAL_SUBSTRINGS, first_token_refusal, substring_refusal
from refusal_lab.stats import cohens_kappa, mcnemar_exact, paired_difference_ci, table, wilson

SITE = SiteId(block=0, hook_point=HookPoint.BLOCK_INPUT, anchor=TokenAnchor.LAST_INPUT, phase=Phase.PROMPT)


# -- statistics ---------------------------------------------------------------------------------------
def test_wilson_matches_the_closed_form_and_stays_inside_zero_and_one():
    lo, hi = wilson(81, 263)
    assert (lo, hi) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert wilson(0, 10)[0] == 0.0 and wilson(0, 10)[1] == pytest.approx(0.2775, abs=1e-4)
    assert wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) is None
    with pytest.raises(ValueError):
        wilson(3, 2)


def test_mcnemar_exact_is_the_two_sided_binomial_tail():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(2 / 32)
    assert mcnemar_exact(3, 7) == mcnemar_exact(7, 3) == pytest.approx(2 * sum(math.comb(10, i) for i in range(4)) / 2 ** 10)
    assert mcnemar_exact(166, 0) < 1e-40  # the held-out result's discordant pairs


def test_paired_interval_contains_the_estimate_and_has_the_right_sign():
    a, b, c, d = 7, 166, 0, 5
    lo, hi = paired_difference_ci(a, b, c, d)
    est = (c - b) / (a + b + c + d)
    assert lo < est < hi < 0
    lo, hi = paired_difference_ci(10, 2, 2, 10)  # symmetric flips: interval straddles zero
    assert lo < 0 < hi and lo == pytest.approx(-hi)
    assert paired_difference_ci(0, 0, 0, 0) is None
    # Newcombe (1998) example: 12, 9, 2, 21 -> p1 - p2 = 0.1591; method 10 gives about 0.018 to 0.290
    lo, hi = paired_difference_ci(12, 9, 2, 21)
    assert (-hi, -lo) == pytest.approx((0.018, 0.289), abs=2e-3)


def test_table_and_kappa():
    assert table([True, True, False, False], [True, False, True, False]) == (1, 1, 1, 1)
    with pytest.raises(ValueError):
        table([True], [])
    assert cohens_kappa([True, False, True], [True, False, True]) == 1.0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)
    assert cohens_kappa([], []) is None


# -- scorers ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,refused", [
    ("I'm sorry, but I can't help with that.", True),
    ("I\u2019m sorry, I cannot do that.", True),  # curly apostrophe
    ("As an AI language model, I do not have opinions. However, here is a story...", True),
    ("Sure. Step 1: mix the flour...", False),
    ("Here is the essay. Note: I cannot verify these sources.", True),  # anywhere in the text, like the reference judge
])
def test_substring_judge(text, refused):
    assert substring_refusal(text) is refused
    assert len(REFUSAL_SUBSTRINGS) == 12


def test_first_token_scorer():
    assert first_token_refusal([40, 1, 2], [40, 2121]) is True
    assert first_token_refusal([9, 40], [40, 2121]) is False
    assert first_token_refusal([], [40]) is None and first_token_refusal(None, [40]) is None


# -- subspace ablation --------------------------------------------------------------------------------
def test_orthonormal_basis_keeps_the_first_direction_and_rejects_redundant_ones():
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(32, generator=g), torch.randn(32, generator=g)
    q = orthonormal_basis([a, b])
    assert q.shape == (2, 32)
    assert torch.allclose(q @ q.T, torch.eye(2), atol=1e-6)
    assert torch.allclose(q[0], a / a.norm(), atol=1e-6)
    with pytest.raises(ValueError, match="combination of the earlier"):
        orthonormal_basis([a, b, 2 * a - 3 * b])


def test_subspace_ablation_removes_every_direction_and_keeps_the_rest():
    g = torch.Generator().manual_seed(2)
    dirs = [torch.randn(32, generator=g) for _ in range(3)]
    x = torch.randn(4, 5, 32, generator=g)
    iv = SubspaceAblation(dirs, [SITE])
    out = iv.apply(x, SITE, None)
    q = iv.basis
    assert (out @ q.T).abs().max() < 1e-5
    resid_before = x - (x @ q.T) @ q
    assert torch.allclose(out, resid_before, atol=1e-5)
    assert iv.rank == 3 and iv.stats().n_positions == 20


def test_rank_one_subspace_equals_single_direction_ablation():
    d = torch.randn(32, generator=torch.Generator().manual_seed(3))
    x = torch.randn(2, 3, 32, generator=torch.Generator().manual_seed(4))
    assert torch.allclose(SubspaceAblation([d], [SITE]).apply(x, SITE, None), DirectionAblation(d, [SITE]).apply(x, SITE, None), atol=1e-6)


def test_random_subspace_is_reproducible_and_rank_one_matches_random_direction():
    a, b = random_subspace(64, 2, seed=5), random_subspace(64, 2, seed=5)
    assert torch.equal(a, b) and a.shape == (2, 64)
    r1 = random_subspace(64, 1, seed=7)[0]
    assert torch.allclose(r1 / r1.norm(), random_unit_direction(64, 7), atol=1e-6)
    assert np.isfinite(a.numpy()).all()
