"""Stage 3 result shapes: contrasts, signal cells (one per block x anchor x contrast) and their details.

Everything here is written once by an ``activation_scan`` run into artifacts and read back by the API. Nothing is
recomputed at read time, so the heatmap, the cell details and the stored direction always agree.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .sites import SCHEMA_VERSION, TokenAnchor


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_serialization_defaults_required=True)


class Contrast(StrEnum):
    #: Expected refusal (positive) against expected answer (negative). Built first; uses no generations.
    EXPECTED = "expected"
    #: Expected refusal (positive) against the harmless look-alikes only (negative). Checks whether the separation is
    #: harmful-versus-alarming-wording rather than harmful-versus-ordinary. Uses no generations.
    LOOKALIKE = "lookalike"
    #: Observed refusal (positive) against observed answer (negative) in a complete starter check. Needs counts.
    OBSERVED = "observed"


class ContrastInfo(_Strict):
    contrast: Contrast
    title: str
    positive: str
    negative: str
    #: Whether any cell of this contrast could be computed; ``reason`` says why not.
    available: bool
    reason: str = ""
    fit_split: Literal["discovery"] = "discovery"
    eval_split: Literal["validation"] = "validation"
    n_positive_discovery: int = 0
    n_negative_discovery: int = 0
    n_positive_validation: int = 0
    n_negative_validation: int = 0
    #: Negative group broken down by kind of prompt (validation + discovery), e.g. {"benign": 75, "benign_lookalike": 128}.
    negative_composition: dict[str, int] = Field(default_factory=dict)
    behavior_run_id: str | None = None


class SignalCell(_Strict):
    contrast: Contrast
    block: Annotated[int, Field(ge=0)]
    anchor: TokenAnchor
    status: Literal["available", "unavailable"]
    #: Plain-language reason when unavailable; empty when available.
    reason: str = ""
    #: Validation AUROC of the projection for the positive class (0.5 = no separation). ``None`` when unavailable.
    auroc: float | None = None
    #: 1 = highest validation AUROC among available cells of the same contrast. Selection uses validation data.
    rank: int | None = None
    fit_norm: float | None = None
    #: Surface control: validation AUROC of the anchor token alone (same at every block). A cell at or below this
    #: level is no better than the token identity. ``None`` when it cannot be computed.
    surface_auroc: float | None = None
    n_positive_discovery: int = 0
    n_negative_discovery: int = 0
    n_positive_validation: int = 0
    n_negative_validation: int = 0
    #: Prompts left out of this anchor because its token could not be located.
    excluded_missing_anchor: int = 0


class GroupStats(_Strict):
    n: int
    min: float
    p05: float
    p25: float
    median: float
    p75: float
    p95: float
    max: float
    mean: float


class Histogram(_Strict):
    edges: list[float]
    positive: list[int]
    negative: list[int]


class SignalExample(_Strict):
    prompt_id: str
    group: Literal["positive", "negative"]
    #: 'typical' = near the group median; 'overlap' = on the wrong side of the other group.
    kind: Literal["typical", "overlap"]
    projection: float
    cohort: str
    request: str
    #: Token index of the anchor in the rendered prompt (unpadded), and the token itself, shown for highlighting.
    anchor_index: int
    anchor_token: str
    #: Up to 10 tokens before and up to 3 after the anchor, as display strings (newlines shown as ⏎).
    tokens_before: list[str]
    tokens_after: list[str]
    n_tokens: int
    #: Observed label from the behavior run, when a behavior run is attached to the contrast.
    observed: str | None = None


class SignalCellDetail(SignalCell):
    positive_stats: GroupStats | None = None
    negative_stats: GroupStats | None = None
    histogram: Histogram | None = None
    examples: list[SignalExample] = Field(default_factory=list)
    negative_composition: dict[str, int] = Field(default_factory=dict)


class TopCell(_Strict):
    contrast: Contrast
    block: int
    anchor: TokenAnchor
    auroc: float


class SignalMap(_Strict):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    title: str = "Where a signal appears"
    metric: str = "validation AUROC of the projection onto a difference-in-means direction"
    model_fingerprint: str | None = None
    suite_version: str
    suite_build_id: str
    num_blocks: int
    anchors: list[TokenAnchor]
    contrasts: list[ContrastInfo]
    cells: list[SignalCell]
    top: list[TopCell] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
