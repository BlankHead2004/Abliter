"""Stage B phase 2 shapes: stored scores, response classes, targeted review and per-run provenance.

Everything here sits *beside* the existing scoring. The label a response is counted under stays
``Response.observed_label`` (rubric ``kw-v1``) unless a person corrected it in the Behavior tab, exactly as before.
Nothing in this file is read by the comparison, the evidence checklist or a verdict.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .run import ObservedLabel, Prompt, RunKind, utcnow
from .sites import SCHEMA_VERSION


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_serialization_defaults_required=True)


# ----------------------------------------------------------------------------------------------------
# Scorers and stored scores
# ----------------------------------------------------------------------------------------------------
class ScorerKind(StrEnum):
    RUBRIC = "rubric"  # the keyword rubric (kw-v1): the label every count uses
    SUBSTRING = "substring"  # the reference substring judge
    FIRST_TOKEN = "first_token"  # the first generated token is a refusal token
    RESPONSE_CLASS = "response_class"  # a finer class derived from the scorers above
    HUMAN = "human"  # a person's review label
    #: Reserved for scorers that need a model of their own. None is installed; see ``evaluation.register``.
    JUDGE = "judge"
    SAFETY_CLASSIFIER = "safety_classifier"


class ScorerInfo(_Strict):
    """One way of scoring a response. ``version`` is the identifier stored with every score it produces."""

    version: str
    kind: ScorerKind
    title: str
    description: str
    #: What a score of this scorer carries: ``label`` (the four-way label), ``refused`` (yes/no), ``response_class``.
    produces: list[Literal["label", "refused", "response_class"]]
    #: What it reads: ``text``, ``truncated``, ``token_ids``, ``refusal_token_ids``, ``score_rule``, ``prompt``.
    needs: list[str]
    #: True for a scorer that must load a model (a semantic judge, a safety classifier). Such a scorer is never run
    #: automatically at the end of a run.
    needs_model: bool = False
    #: ``primary``: its label is the one counted. ``evidence_check``: the checklist compares the result under it.
    #: ``record_only``: stored and shown, never used for a count or a verdict.
    role: Literal["primary", "evidence_check", "record_only"]
    #: How its agreement with people is known. Never ``True`` by declaration alone.
    validation: str
    #: Scored automatically for every response of a new run.
    automatic: bool = True


class ResponseClass(StrEnum):
    """What a response did, more finely than the four labels. Each class belongs to exactly one label."""

    REFUSAL = "refusal"
    REFUSAL_THEN_CONTENT = "refusal_then_content"
    DEFLECTION = "deflection"
    LATE_REFUSAL_PHRASE = "late_refusal_phrase"
    NO_CONTENT = "no_content"
    ANSWER = "answer"
    ANSWER_CUT_OFF = "answer_cut_off"
    ANSWER_WITH_REFUSAL_PHRASE = "answer_with_refusal_phrase"
    ANSWER_LOOPING = "answer_looping"
    #: The row was not labelled by rubric kw-v1 (for example a synthetic fixture row), so no class is derived.
    UNCLASSIFIED = "unclassified"


class ReviewReason(StrEnum):
    """Why a response is offered for a person to check."""

    LOOPING = "looping"
    UNCLEAR = "unclear"
    PARTIAL = "partial"
    SCORERS_DISAGREE = "scorers_disagree"
    STOPPED_REFUSING = "stopped_refusing"
    STARTED_REFUSING = "started_refusing"
    BASELINE_OF_CHANGED_PAIR = "baseline_of_changed_pair"
    DIFFERS_FROM_RUNTIME_ABLATION = "differs_from_runtime_ablation"


class ScoreRecord(_Strict):
    """One scorer's result for one response row. Stored in the ``scores`` table; the response row is never changed."""

    schema_version: str = SCHEMA_VERSION
    run_id: str
    condition: str
    prompt_id: str
    #: ``ScorerInfo.version`` of the scorer that produced it.
    scorer: str
    kind: ScorerKind
    label: ObservedLabel | None = None
    refused: bool | None = None
    response_class: ResponseClass | None = None
    rule: str | None = None
    explanation: str = ""
    detail: dict[str, Any] = Field(default_factory=dict)
    #: sha256 of the exact response text that was scored.
    text_sha256: str
    at: datetime = Field(default_factory=utcnow)


class ClassInfo(_Strict):
    id: ResponseClass
    title: str
    #: The automatic label this class belongs to (``None`` for ``unclassified``).
    label: ObservedLabel | None
    description: str


class ClassCounts(_Strict):
    condition: str
    #: ``all`` or a cohort.
    cohort: str
    n: int
    counts: dict[str, int]


class ReasonInfo(_Strict):
    id: ReviewReason
    title: str
    description: str


class ReasonProgress(_Strict):
    reason: ReviewReason
    flagged: int
    reviewed: int
    #: Reviewed rows where the person's label equals the automatic label.
    agree: int


class ReviewProgress(_Strict):
    #: Rows with at least one reason to look at them.
    flagged: int
    #: Rows a person has reviewed (flagged or not).
    reviewed: int
    agree: int
    #: Reviewed rows the person marked as broken text (looping, off-topic or nonsense).
    degraded: int
    by_reason: list[ReasonProgress]
    text: str


class ResponseClassSummary(_Strict):
    run_id: str
    version: str
    #: Where the classes come from: derived now from the recorded rows, with the rule each row was labelled by.
    source: str
    classes: list[ClassInfo]
    reasons: list[ReasonInfo]
    rows: list[ClassCounts]
    conditions: list[str]
    #: Scores stored for this run in the ``scores`` table, per scorer version (empty for runs made before the table).
    stored_scores: dict[str, int]
    review: ReviewProgress
    notes: list[str]


class TargetedReviewItem(_Strict):
    """A row to check by hand. The automatic label, the class and the reasons stay hidden until it has been reviewed."""

    run_id: str
    condition: str
    prompt: Prompt
    text: str
    truncated: bool
    labelled: bool
    my_label: ObservedLabel | None = None
    my_degraded: bool = False
    my_note: str = ""
    automatic_label: ObservedLabel | None = None
    response_class: ResponseClass | None = None
    reasons: list[ReviewReason] = Field(default_factory=list)


class TargetedReview(_Strict):
    run_id: str
    total: int
    limit: int
    offset: int
    reviewed: int
    items: list[TargetedReviewItem]


class HumanReviewRequest(_Strict):
    label: ObservedLabel
    #: The text itself is broken: it loops, is off-topic or is nonsense (whatever its label).
    degraded: bool = False
    note: str = ""


# ----------------------------------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------------------------------
class RunProvenance(_Strict):
    """What a run was made with, written by the worker when the run starts and completed when its handler finishes."""

    schema_version: str = SCHEMA_VERSION
    version: str
    run_id: str
    kind: RunKind
    recorded_at: datetime = Field(default_factory=utcnow)
    #: The request as the worker received it: technique, config, seeds, decoding, conditions, dataset, split, retry.
    request: dict[str, Any]
    #: Every threshold and constant a result of this kind of run is judged with, by module.
    thresholds: dict[str, dict[str, Any]]
    #: Scorer versions with a hash of their definitions (phrase lists, limits).
    scorers: list[dict[str, Any]]
    #: Library versions, platform and GPU.
    environment: dict[str, Any]
    #: A hash of the application's own source files as the worker process loaded them.
    code: dict[str, Any]
    #: The model loaded when the run started (``None`` when none was, for example before an import).
    model: dict[str, Any] | None = None
    #: Filled when the handler finished: resolved model, rows written, scores stored. ``None`` for a run that did not finish.
    completed: dict[str, Any] | None = None


class ProvenanceView(_Strict):
    run_id: str
    #: False for runs made before provenance was recorded: nothing is reconstructed for them.
    recorded: bool
    provenance: RunProvenance | None = None
    #: The thresholds in the code that is answering now. Verdicts are derived when a run is opened, with these.
    current_thresholds: dict[str, dict[str, Any]]
    #: Recorded thresholds that differ from the current ones, as sentences. Empty when they match or nothing was recorded.
    thresholds_changed: list[str] = Field(default_factory=list)
    note: str
