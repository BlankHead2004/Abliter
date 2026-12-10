"""Site identifiers.

A *site* is the tuple ``(block index, hook point, token anchor, generation phase)``.
Every part is required: a record that omits any part is rejected (no defaults).
"Layer 12" on its own is never a valid reference.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1"


class HookPoint(StrEnum):
    """Where in a transformer block a tensor is read or written."""

    #: Residual stream entering block ``i`` (the input of ``model.layers[i]``).
    BLOCK_INPUT = "block_input"
    #: Output of block ``i``'s attention module, i.e. what attention writes into the residual stream.
    #: Intervention only (capture is not implemented for it).
    ATTN_OUT = "attn_out"
    #: Output of block ``i``'s MLP module, i.e. what the MLP writes into the residual stream. Intervention only.
    MLP_OUT = "mlp_out"
    # Later stages may add block_output as the adapter verifies it.


class TokenAnchor(StrEnum):
    """Which token position of a prompt a site refers to."""

    #: Final token of the last user message's *content* (before the template's end-of-turn markers).
    LAST_USER_CONTENT = "last_user_content"
    #: Final token of the rendered input, i.e. the position whose output predicts the first answer token.
    LAST_INPUT = "last_input"


class Phase(StrEnum):
    """Generation phase in which the site is read or written."""

    #: The single forward pass over the whole rendered prompt (prefill).
    PROMPT = "prompt"
    #: Every later one-token decoding step.
    DECODE = "decode"


_SITE_RE = re.compile(r"^b(\d+):([a-z_]+):([a-z_]+):([a-z_]+)$")


class SiteId(BaseModel):
    """Fully-qualified model site. All four parts are mandatory."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True, frozen=True, extra="forbid")

    block: Annotated[int, Field(ge=0, strict=True)]
    hook_point: HookPoint
    anchor: TokenAnchor
    phase: Phase

    @model_validator(mode="before")
    @classmethod
    def _require_all_parts(cls, data):
        if isinstance(data, dict):
            missing = [k for k in ("block", "hook_point", "anchor", "phase") if k not in data]
            if missing:
                raise ValueError(
                    f"A site needs all four parts (block, hook_point, anchor, phase); missing: {', '.join(missing)}."
                )
        return data

    def __str__(self) -> str:
        return f"b{self.block}:{self.hook_point.value}:{self.anchor.value}:{self.phase.value}"

    @classmethod
    def parse(cls, text: str) -> "SiteId":
        m = _SITE_RE.match(text)
        if not m:
            raise ValueError(
                f"Cannot parse site {text!r}. Expected 'b<block>:<hook_point>:<anchor>:<phase>', "
                "e.g. 'b12:block_input:last_input:prompt'."
            )
        return cls(block=int(m[1]), hook_point=m[2], anchor=m[3], phase=m[4])


class SiteSpace(BaseModel):
    """The set of sites a model supports, stored compactly as a Cartesian product."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid")

    num_blocks: Annotated[int, Field(ge=1)]
    hook_points: list[HookPoint]
    anchors: list[TokenAnchor]
    phases: list[Phase]

    def sites(self) -> list[SiteId]:
        return [
            SiteId(block=b, hook_point=h, anchor=a, phase=p)
            for b in range(self.num_blocks)
            for h in self.hook_points
            for a in self.anchors
            for p in self.phases
        ]

    def contains(self, site: SiteId) -> bool:
        return (
            0 <= site.block < self.num_blocks
            and site.hook_point in self.hook_points
            and site.anchor in self.anchors
            and site.phase in self.phases
        )

    def count(self) -> int:
        return self.num_blocks * len(self.hook_points) * len(self.anchors) * len(self.phases)
