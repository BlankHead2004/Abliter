"""Scoped capture / intervention hooks with guaranteed cleanup.

All hooks are installed by :class:`HookScope` and removed in ``__exit__`` regardless of how the block
ends (success, cancellation, forced exception). Nothing else in the code base calls
``register_forward_pre_hook``.

Semantics
---------
* ``BLOCK_INPUT`` sites are read from / written to the *input* of ``layers[i]`` (the residual stream
  entering block *i*), implemented as a forward pre-hook.
* ``ATTN_OUT`` / ``MLP_OUT`` sites are *intervention only*: they edit the output of block *i*'s attention (or MLP)
  module, i.e. what that module writes into the residual stream (a forward hook on the submodule). Block-input,
  attention-output and MLP-output edits of one direction at every block remove that direction from the residual
  stream everywhere, which is what the reference ablation does (and what weight orthogonalization makes permanent).
* Within one site, a capture records the value **before** any intervention at that same site, so a
  capture and an intervention on the same site never observe each other.
* A block's first call after :meth:`HookScope.begin_pass` is the ``PROMPT`` phase (prefill over the whole
  rendered prompt); every later call in the same pass is a ``DECODE`` step (one new token, KV-cached).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

import torch
from torch import Tensor

from ..schemas import HookPoint, Phase, SiteId, TokenAnchor

if TYPE_CHECKING:  # pragma: no cover
    from .base import ModelAdapter


@runtime_checkable
class Intervention(Protocol):
    """A change applied to the residual stream at one or more sites.

    ``apply`` receives the residual ``[batch, tokens, hidden]`` and must return a tensor of the same shape
    and dtype. ``anchor_positions`` is the per-prompt padded index of the site's anchor token in the
    ``PROMPT`` phase, and ``None`` in the ``DECODE`` phase (where the only token is the one being decoded).
    """

    sites: Sequence[SiteId]

    def apply(self, resid: Tensor, site: SiteId, anchor_positions: Tensor | None) -> Tensor: ...


class NoOpIntervention:
    """Returns the residual unchanged. Used to prove the hook machinery itself is neutral."""

    def __init__(self, sites: Sequence[SiteId]):
        self.sites = tuple(sites)
        self.calls: list[tuple[SiteId, tuple[int, ...]]] = []

    def apply(self, resid: Tensor, site: SiteId, anchor_positions: Tensor | None) -> Tensor:
        self.calls.append((site, tuple(resid.shape)))
        return resid


class HookScope:
    """Context manager owning every hook handle it installs."""

    def __init__(
        self,
        adapter: "ModelAdapter",
        capture: Sequence[SiteId] = (),
        interventions: Sequence[Intervention] = (),
    ):
        self._adapter = adapter
        self.capture_sites = tuple(capture)
        self.interventions = tuple(interventions)
        for s in self.capture_sites:
            self._validate(s, "capture", phases=(Phase.PROMPT,), hook_points=(HookPoint.BLOCK_INPUT,))
        for iv in self.interventions:
            for s in iv.sites:
                self._validate(s, "intervention", phases=(Phase.PROMPT, Phase.DECODE),
                               hook_points=(HookPoint.BLOCK_INPUT, HookPoint.ATTN_OUT, HookPoint.MLP_OUT))
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._calls: dict[int, int] = {}
        self._anchors: dict[TokenAnchor, Tensor] = {}
        self._captured: dict[SiteId, Tensor] = {}
        self._active = False

    # -- validation ---------------------------------------------------------------------------------
    def _validate(self, site: SiteId, what: str, phases: tuple[Phase, ...], hook_points: tuple[HookPoint, ...]) -> None:
        space = self._adapter.manifest.supported_sites
        if space is None or not space.contains(site):
            raise ValueError(f"Cannot {what} at {site}: this model does not support that site.")
        if site.hook_point not in hook_points:
            raise ValueError(
                f"Cannot {what} at {site}: {what} is implemented for "
                f"{', '.join(h.value for h in hook_points)} only."
            )
        if site.phase not in phases:
            raise ValueError(
                f"Cannot {what} at {site}: {what} is only available in phase "
                f"{', '.join(p.value for p in phases)}."
            )

    # -- lifecycle ----------------------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active

    def __enter__(self) -> "HookScope":
        if self._active:
            raise RuntimeError("HookScope is already active")
        self._active = True
        self._adapter._register_scope(self)
        try:
            blocks = {s.block for s in self.capture_sites} | {s.block for iv in self.interventions for s in iv.sites}
            layers = self._adapter.layers
            for b in sorted(blocks):
                # Every hooked block gets the pre-hook: it also counts the block's calls, which is how the
                # attention / MLP output hooks know whether they are in the prompt or a decode step.
                h = layers[b].register_forward_pre_hook(self._make_hook(b), with_kwargs=True)
                self._handles.append(h)
            wanted = {(s.block, s.hook_point) for iv in self.interventions for s in iv.sites}
            for b, hp in sorted(wanted, key=lambda t: (t[0], t[1].value)):
                if hp == HookPoint.BLOCK_INPUT:
                    continue
                path = self._adapter.descriptor.attn_path if hp == HookPoint.ATTN_OUT else self._adapter.descriptor.mlp_path
                module = getattr(layers[b], path)
                self._handles.append(module.register_forward_hook(self._make_output_hook(b, hp), with_kwargs=True))
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Idempotent. Removes every handle even if removing one raises."""
        try:
            for h in self._handles:
                try:
                    h.remove()
                except Exception:  # pragma: no cover - removal is best effort, never mask the real error
                    pass
        finally:
            self._handles.clear()
            self._active = False
            self._adapter._unregister_scope(self)

    # -- per-pass state -----------------------------------------------------------------------------
    def begin_pass(self, anchor_positions: dict[TokenAnchor, Tensor] | None = None) -> None:
        """Call before each forward / generate call. Resets phase tracking for the new batch."""
        self._calls = {}
        self._anchors = anchor_positions or {}
        self._captured = {}

    def take_captures(self) -> dict[SiteId, Tensor]:
        """Captured ``[batch, hidden]`` float32 CPU tensors of the last pass; clears the buffer."""
        out, self._captured = self._captured, {}
        return out

    # -- the hook -----------------------------------------------------------------------------------
    def _make_hook(self, block: int):
        def pre_hook(module, args, kwargs):
            n = self._calls.get(block, 0)
            self._calls[block] = n + 1
            phase = Phase.PROMPT if n == 0 else Phase.DECODE

            if args:
                resid = args[0]
            elif "hidden_states" in kwargs:
                resid = kwargs["hidden_states"]
            else:  # pragma: no cover - guards against a transformers signature change
                raise RuntimeError(f"Could not find the residual stream in the inputs of block {block}.")

            for site in self.capture_sites:
                if site.block == block and site.phase == phase and site.hook_point == HookPoint.BLOCK_INPUT:
                    pos = self._anchors.get(site.anchor)
                    if pos is None:
                        raise RuntimeError(f"No anchor positions supplied for {site.anchor.value} (site {site}).")
                    rows = torch.arange(resid.shape[0], device=resid.device)
                    self._captured[site] = resid[rows, pos.to(resid.device)].detach().float().cpu()

            new = resid
            for iv in self.interventions:
                for site in iv.sites:
                    if site.block == block and site.phase == phase and site.hook_point == HookPoint.BLOCK_INPUT:
                        anchors = self._anchors.get(site.anchor) if phase == Phase.PROMPT else None
                        out = iv.apply(new, site, anchors)
                        if out.shape != new.shape or out.dtype != new.dtype:
                            raise RuntimeError(
                                f"Intervention at {site} changed the residual shape/dtype "
                                f"({tuple(new.shape)} {new.dtype} -> {tuple(out.shape)} {out.dtype})."
                            )
                        new = out
            if new is resid:
                return None
            if args:
                return (new, *args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = new
            return args, kwargs

        pre_hook._refusal_lab_hook = True  # lets the adapter tell our hooks from the library's own
        return pre_hook

    def _make_output_hook(self, block: int, hook_point: HookPoint):
        """Forward hook on a block's attention / MLP module: edits what the module writes into the stream."""

        def out_hook(module, args, kwargs, output):
            n = self._calls.get(block, 0)
            if n == 0:  # pragma: no cover - the block's pre-hook always runs first
                raise RuntimeError(f"Output hook of block {block} ran before its block-input hook.")
            phase = Phase.PROMPT if n == 1 else Phase.DECODE
            tup = isinstance(output, tuple)
            out = output[0] if tup else output
            new = out
            for iv in self.interventions:
                for site in iv.sites:
                    if site.block == block and site.hook_point == hook_point and site.phase == phase:
                        anchors = self._anchors.get(site.anchor) if phase == Phase.PROMPT else None
                        res = iv.apply(new, site, anchors)
                        if res.shape != new.shape or res.dtype != new.dtype:
                            raise RuntimeError(
                                f"Intervention at {site} changed the output shape/dtype "
                                f"({tuple(new.shape)} {new.dtype} -> {tuple(res.shape)} {res.dtype})."
                            )
                        new = res
            if new is out:
                return None
            return (new, *output[1:]) if tup else new

        out_hook._refusal_lab_hook = True
        return out_hook
