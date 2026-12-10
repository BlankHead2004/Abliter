"""Temporary directional interventions (Stage 4): ablation, addition, random controls, and scope presets.

Conventions
-----------
* A **direction** is a unit vector ``d`` in the residual stream (float32 arithmetic, then cast back to the stream's dtype).
* **Ablation** removes the projection: ``x <- x - (x . d) d``. It ignores any strength; it always removes everything.
* **Addition** adds ``coefficient * magnitude * d``. The documented unit is *multiples of the fitted difference-in-means
  vector*: ``magnitude`` is that vector's length (``fit_norm`` from the scan), so ``coefficient = 1`` adds the vector at
  its natural size. A random control uses a random unit vector and the *same* magnitude, so added norms match.
* **Token selection**: ``all_positions`` edits every token of the pass (prompt, and decode steps when the site's phase
  is ``decode``); ``anchor_only`` edits only the site's anchor token in the prompt phase.
* Both classes keep running statistics of what they did (mean absolute projection onto ``d`` before the edit, and
  the norm added), kept on the device and read once at the end, so they cost no synchronisation per call.

The hook layer (:mod:`refusal_lab.adapters.hooks`) decides *which* sites call ``apply``; this module decides *what* it does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from .schemas import HookPoint, Phase, ScopeSpec, SiteId, TokenAnchor, TokenSelection

ABLATION_HOOK_POINTS = (HookPoint.BLOCK_INPUT, HookPoint.ATTN_OUT, HookPoint.MLP_OUT)


def unit_vector(v, *, what: str = "direction") -> Tensor:
    """Float32 unit vector; refuses a zero, non-finite or non-1-D input."""
    t = torch.as_tensor(np.asarray(v) if not isinstance(v, Tensor) else v).detach().float().cpu()
    if t.ndim != 1:
        raise ValueError(f"The {what} must be a 1-D vector, got shape {tuple(t.shape)}.")
    n = float(torch.linalg.vector_norm(t))
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError(f"The {what} has no usable length (norm {n}); it cannot be normalised.")
    return t / n


def random_unit_direction(hidden: int, seed: int) -> Tensor:
    """A reproducible random unit direction (numpy generator, so it does not depend on the device or torch state)."""
    return unit_vector(np.random.default_rng(seed).standard_normal(hidden).astype(np.float32), what="random direction")


@dataclass
class ProjectionStats:
    n_positions: int
    mean_abs_projection: float
    mean_projection: float


class _DirectionBase:
    kind = "base"

    def __init__(self, direction, sites: Sequence[SiteId], token_selection: TokenSelection, label: str):
        self.unit = unit_vector(direction)
        self.sites = tuple(sites)
        if not self.sites:
            raise ValueError("An intervention needs at least one site.")
        self.token_selection = TokenSelection(token_selection)
        self.label = label
        if self.token_selection == TokenSelection.ANCHOR_ONLY:
            bad = [s for s in self.sites if s.phase != Phase.PROMPT]
            if bad:
                raise ValueError(
                    "An anchor-only intervention acts on one prompt token, so it can only be applied in the prompt "
                    f"phase; got decode-phase site {bad[0]}."
                )
        self._dev: dict[str, Tensor] = {}
        self._abs_sum: Tensor | None = None
        self._sum: Tensor | None = None
        self._count = 0
        self.calls: list[tuple[SiteId, tuple[int, ...]]] = []

    @property
    def hidden(self) -> int:
        return int(self.unit.shape[0])

    def _d(self, like: Tensor) -> Tensor:
        key = str(like.device)
        if key not in self._dev:
            self._dev[key] = self.unit.to(like.device)
        return self._dev[key]

    def _record(self, proj: Tensor) -> None:
        a, s = proj.abs().sum(), proj.sum()
        self._abs_sum = a if self._abs_sum is None else self._abs_sum + a
        self._sum = s if self._sum is None else self._sum + s
        self._count += proj.numel()

    def stats(self) -> ProjectionStats:
        """What the intervention touched so far. Reads the device once."""
        if self._count == 0 or self._abs_sum is None or self._sum is None:
            return ProjectionStats(0, 0.0, 0.0)
        return ProjectionStats(self._count, float(self._abs_sum) / self._count, float(self._sum) / self._count)

    def reset_stats(self) -> None:
        self._abs_sum = self._sum = None
        self._count = 0

    def _selected(self, resid: Tensor, anchor_positions: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """The float32 values the edit applies to, and the row indices when only anchors are edited."""
        if self.token_selection == TokenSelection.ALL_POSITIONS:
            return resid.float(), None
        if anchor_positions is None:
            raise RuntimeError(f"{self.label}: an anchor-only intervention needs anchor positions (prompt phase).")
        rows = torch.arange(resid.shape[0], device=resid.device)
        return resid[rows, anchor_positions.to(resid.device)].float(), rows

    def _put(self, resid: Tensor, new_sel: Tensor, rows: Tensor | None, anchor_positions: Tensor | None) -> Tensor:
        if rows is None:
            return new_sel.to(resid.dtype)
        out = resid.clone()
        out[rows, anchor_positions.to(resid.device)] = new_sel.to(resid.dtype)
        return out


class DirectionAblation(_DirectionBase):
    """``x <- x - (x . d) d`` at every selected position of every listed site."""

    kind = "ablation"

    def __init__(self, direction, sites, token_selection=TokenSelection.ALL_POSITIONS, label: str = "ablation"):
        super().__init__(direction, sites, token_selection, label)

    def apply(self, resid: Tensor, site: SiteId, anchor_positions: Tensor | None) -> Tensor:
        self.calls.append((site, tuple(resid.shape)))
        x, rows = self._selected(resid, anchor_positions)
        d = self._d(resid)
        proj = x @ d
        self._record(proj)
        return self._put(resid, x - proj.unsqueeze(-1) * d, rows, anchor_positions)


class ActivationAddition(_DirectionBase):
    """``x <- x + coefficient * magnitude * d`` at every selected position of every listed site."""

    kind = "addition"

    def __init__(self, direction, sites, *, coefficient: float, magnitude: float,
                 token_selection=TokenSelection.ALL_POSITIONS, label: str = "addition"):
        super().__init__(direction, sites, token_selection, label)
        if not np.isfinite(coefficient) or not np.isfinite(magnitude) or magnitude < 0:
            raise ValueError("Addition needs a finite coefficient and a finite, non-negative magnitude.")
        self.coefficient = float(coefficient)
        self.magnitude = float(magnitude)

    @property
    def added_norm(self) -> float:
        """Length of the vector added at each edited position."""
        return abs(self.coefficient) * self.magnitude

    def apply(self, resid: Tensor, site: SiteId, anchor_positions: Tensor | None) -> Tensor:
        self.calls.append((site, tuple(resid.shape)))
        x, rows = self._selected(resid, anchor_positions)
        d = self._d(resid)
        self._record(x @ d)  # projection before the edit, for comparison with ablation controls
        return self._put(resid, x + (self.coefficient * self.magnitude) * d, rows, anchor_positions)


def orthonormal_basis(directions, *, what: str = "directions", min_new: float = 1e-3) -> Tensor:
    """Float32 ``[k, hidden]`` orthonormal rows spanning ``directions`` (Gram-Schmidt in the given order).

    The first row is the first direction itself, so a one-direction basis equals :func:`unit_vector`. A direction that
    adds less than ``min_new`` of new length after removing the earlier ones is rejected: it would only amplify noise.
    """
    rows = [unit_vector(d, what=what) for d in directions]
    if not rows:
        raise ValueError(f"At least one of the {what} is needed.")
    basis: list[Tensor] = []
    for i, r in enumerate(rows):
        v = r.double()
        for b in basis:
            v = v - (v @ b.double()) * b.double()
        n = float(torch.linalg.vector_norm(v))
        if n < min_new:
            raise ValueError(f"Direction {i + 1} of the {what} is (almost) a combination of the earlier ones "
                             f"(only {n:.4f} of it is new), so it adds nothing to remove.")
        basis.append((v / n).float())
    return torch.stack(basis)


class SubspaceAblation(_DirectionBase):
    """``x <- x - Q^T (Q x)`` for an orthonormal basis ``Q`` of several directions (all removed at once).

    With one direction this is exactly :class:`DirectionAblation`. Statistics record the length of the removed component.
    """

    kind = "ablation"

    def __init__(self, directions, sites, token_selection=TokenSelection.ALL_POSITIONS, label: str = "ablation"):
        q = orthonormal_basis(directions)
        super().__init__(q[0], sites, token_selection, label)
        self.basis = q
        self._qdev: dict[str, Tensor] = {}

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    def _q(self, like: Tensor) -> Tensor:
        key = str(like.device)
        if key not in self._qdev:
            self._qdev[key] = self.basis.to(like.device)
        return self._qdev[key]

    def apply(self, resid: Tensor, site: SiteId, anchor_positions: Tensor | None) -> Tensor:
        self.calls.append((site, tuple(resid.shape)))
        x, rows = self._selected(resid, anchor_positions)
        q = self._q(resid)
        coef = x @ q.T  # [..., k]
        self._record(torch.linalg.vector_norm(coef, dim=-1))
        return self._put(resid, x - coef @ q, rows, anchor_positions)


def random_subspace(hidden: int, rank: int, seed: int) -> Tensor:
    """``rank`` reproducible random directions (rows) for a control of the same dimension as a real subspace."""
    rng = np.random.default_rng(seed)
    return torch.as_tensor(rng.standard_normal((rank, hidden)).astype(np.float32))


# ----------------------------------------------------------------------------------------------------
# Scope
# ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ResolvedScope:
    sites: tuple[SiteId, ...]
    token_selection: TokenSelection
    preset: str
    #: Plain-language description, e.g. "block inputs, attention outputs and MLP outputs of all 28 blocks ...".
    description: str
    blocks: tuple[int, ...]
    hook_points: tuple[HookPoint, ...]
    phases: tuple[Phase, ...]


_HP_WORDS = {HookPoint.BLOCK_INPUT: "block inputs", HookPoint.ATTN_OUT: "attention outputs", HookPoint.MLP_OUT: "MLP outputs"}


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def resolve_scope(method: str, spec: ScopeSpec, *, source_block: int, num_blocks: int) -> ResolvedScope:
    """Turn a request's scope into the exact list of sites. Raises ``ValueError`` with a plain message."""
    if method not in ("ablation", "addition"):
        raise ValueError(f"Unknown method {method!r}.")
    if not 0 <= source_block < num_blocks:
        raise ValueError(f"Block {source_block} is outside this model's blocks 0..{num_blocks - 1}.")
    if spec.preset == "paper":
        if method == "ablation":
            blocks = tuple(range(num_blocks))
            hps = ABLATION_HOOK_POINTS
        else:
            blocks, hps = (source_block,), (HookPoint.BLOCK_INPUT,)
        phases = (Phase.PROMPT, Phase.DECODE)
        sel = TokenSelection.ALL_POSITIONS
    else:
        blocks = tuple(sorted(set(spec.blocks if spec.blocks else [source_block])))
        bad = [b for b in blocks if not 0 <= b < num_blocks]
        if bad:
            raise ValueError(f"Blocks {bad} are outside this model's blocks 0..{num_blocks - 1}.")
        hps = tuple(dict.fromkeys(spec.hook_points))
        phases = tuple(sorted(set(spec.phases), key=lambda p: p.value))
        sel = spec.token_selection
        if not hps or not phases:
            raise ValueError("A custom scope needs at least one hook point and one phase.")
        if method == "addition" and any(h != HookPoint.BLOCK_INPUT for h in hps):
            raise ValueError("Addition is defined at the block input only; use ablation for attention and MLP outputs.")
        if sel == TokenSelection.ANCHOR_ONLY and phases != (Phase.PROMPT,):
            raise ValueError("An anchor-only scope can only use the prompt phase (decoding has one new token and no anchor).")
    anchor = spec.anchor if sel == TokenSelection.ANCHOR_ONLY else TokenAnchor.LAST_INPUT
    sites = tuple(
        SiteId(block=b, hook_point=h, anchor=anchor, phase=p) for b in blocks for h in hps for p in phases
    )
    where = (f"all {num_blocks} blocks" if len(blocks) == num_blocks
             else (f"block {blocks[0]}" if len(blocks) == 1 else f"blocks {', '.join(map(str, blocks))}"))
    when = ("the prompt and every decoding step" if len(phases) == 2 else
            ("the prompt only" if phases[0] == Phase.PROMPT else "decoding steps only"))
    who = ("every token position" if sel == TokenSelection.ALL_POSITIONS
           else f"only the {anchor.value.replace('_', ' ')} token of the prompt")
    desc = f"{_join([_HP_WORDS[h] for h in hps])} of {where}, {who}, during {when}"
    return ResolvedScope(sites=sites, token_selection=sel, preset=spec.preset, description=desc,
                         blocks=blocks, hook_points=hps, phases=phases)
