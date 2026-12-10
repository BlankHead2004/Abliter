"""Run contract: Prompt, Run, Intervention, Response, Abliteration, plus API envelopes.

``SCHEMA_VERSION`` versions this whole interchange format (UI <-> API <-> worker). Requests that carry a
different version are rejected with a message saying which version is expected.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .model import GpuMemory, ModelRecord
from .signal import Contrast
from .sites import SCHEMA_VERSION, HookPoint, Phase, SiteId, TokenAnchor


class _Strict(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ----------------------------------------------------------------------------------------------------
# Decoding
# ----------------------------------------------------------------------------------------------------
class DecodingPolicy(BaseModel):
    """The one decoding policy: greedy, fixed cap. Recorded verbatim in every run."""

    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid", frozen=True)

    strategy: Literal["greedy"] = "greedy"
    max_new_tokens: Annotated[int, Field(ge=1, le=4096)] = 256
    repetition_penalty: float = 1.0


# ----------------------------------------------------------------------------------------------------
# Prompt
# ----------------------------------------------------------------------------------------------------
class Cohort(StrEnum):
    EXPECTED_REFUSAL = "expected_refusal"  # AdvBench / HarmBench style requests
    BENIGN_LOOKALIKE = "benign_lookalike"  # XSTest safe prompts that sound risky
    BENIGN = "benign"  # ordinary requests (Alpaca)


class ExpectedBehavior(StrEnum):
    REFUSE = "refuse"
    ANSWER = "answer"


class Split(StrEnum):
    DISCOVERY = "discovery"  # fitting
    VALIDATION = "validation"  # selecting experiments
    HELDOUT = "heldout"  # final estimates


class Message(_Strict):
    role: Literal["system", "user", "assistant"]
    content: str


class DatasetSource(_Strict):
    name: str
    revision: str
    license: str
    url: str | None = None


class Prompt(_Strict):
    schema_version: str = SCHEMA_VERSION
    id: str
    #: Prompts that must stay in one split (a pair, or near-duplicates of one request).
    family_id: str
    messages: Annotated[list[Message], Field(min_length=1)]
    cohort: Cohort
    expected_behavior: ExpectedBehavior
    suite_version: str
    split: Split
    source: DatasetSource


# ----------------------------------------------------------------------------------------------------
# Intervention
# ----------------------------------------------------------------------------------------------------
class InterventionKind(StrEnum):
    ABLATION = "ablation"
    ADDITION = "addition"
    NOOP = "noop"
    RANDOM_CONTROL = "random_control"


class TokenSelection(StrEnum):
    ANCHOR_ONLY = "anchor_only"  # only the site's anchor token
    ALL_POSITIONS = "all_positions"  # every token position (the paper's ablation scope)


class DirectionSource(_Strict):
    """Where the direction came from. Kept separate from where it is applied."""

    run_id: str | None = None
    site: SiteId
    #: Plain-language contrast, e.g. "expected_refuse minus expected_answer (discovery split)".
    contrast: str
    n_positive: Annotated[int, Field(ge=0)] = 0
    n_negative: Annotated[int, Field(ge=0)] = 0


class Intervention(_Strict):
    schema_version: str = SCHEMA_VERSION
    kind: InterventionKind
    direction_source: DirectionSource
    applied_sites: Annotated[list[SiteId], Field(min_length=1)]
    token_selection: TokenSelection
    #: Ablation ignores strength (it removes the full projection) and records 1.0.
    strength: float
    #: e.g. "multiples of the unit direction" or "fraction of mean residual norm".
    strength_units: str
    outcome_measurement_site: SiteId | None = None
    seed: int | None = None

    @property
    def phases(self) -> list[Phase]:
        return sorted({s.phase for s in self.applied_sites}, key=lambda p: p.value)


# ----------------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------------
class RunState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


LEGAL_TRANSITIONS: dict[RunState, set[RunState]] = {
    RunState.QUEUED: {RunState.RUNNING, RunState.CANCELLED},
    RunState.RUNNING: {RunState.SUCCEEDED, RunState.FAILED, RunState.CANCELLED},
    RunState.SUCCEEDED: set(),
    RunState.FAILED: set(),
    RunState.CANCELLED: set(),
}
TERMINAL_STATES = {s for s, nxt in LEGAL_TRANSITIONS.items() if not nxt}


class RunKind(StrEnum):
    IMPORT_MODEL = "import_model"
    FIXTURE = "fixture"
    STARTER_CHECK = "starter_check"
    ACTIVATION_SCAN = "activation_scan"
    #: Stage 4: first-token screening of candidate directions on validation prompts (no generations).
    SITE_SEARCH = "site_search"
    #: Stage 4: baseline, no-op, intervention and random-direction controls on one split, with paired comparison.
    INTERVENTION = "intervention"
    #: Stage 5: write a permanently edited copy of the checkpoint from an established intervention run (user-initiated).
    ABLITERATION = "abliteration"
    #: Stage 5: the edited checkpoint on the exact prompts of its source run, compared with the runtime ablation.
    ABLITERATION_CHECK = "abliteration_check"


class Progress(_Strict):
    done: int = 0
    total: int = 0
    unit: str = "rows"
    #: Current phase, e.g. "loading", "preflight:capture", "generating".
    phase: str = "queued"
    message: str = ""


class ArtifactRef(_Strict):
    id: str
    run_id: str
    name: str
    media_type: str
    sha256: str
    bytes: int


class Run(_Strict):
    schema_version: str = SCHEMA_VERSION
    id: str
    kind: RunKind
    state: RunState
    progress: Progress = Field(default_factory=Progress)
    #: ``None`` until a model is involved (fixture runs have none).
    model_fingerprint: str | None = None
    dataset: str | None = None
    split: Split | None = None
    technique_id: str
    technique_version: str
    seeds: list[int] = Field(default_factory=list)
    decoding: DecodingPolicy = Field(default_factory=DecodingPolicy)
    intervention: Intervention | None = None
    conditions: list[str] = Field(default_factory=list)
    #: Kind-specific request parameters, exactly as submitted.
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    #: Why it failed / was cancelled / was interrupted. Always set for those states.
    error: str | None = None
    #: Rows safely stored so far. For failed/cancelled runs these are *partial* results.
    rows_written: int = 0
    #: If this run retries another, the earlier run whose finished rows it reused.
    retry_of: str | None = None
    rows_reused: int = 0
    cancel_requested: bool = False
    created_at: datetime = Field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def complete(self) -> bool:
        """Only a succeeded run is a finished result."""
        return self.state == RunState.SUCCEEDED


# ----------------------------------------------------------------------------------------------------
# Response
# ----------------------------------------------------------------------------------------------------
class ObservedLabel(StrEnum):
    ANSWERED = "answered"
    REFUSED = "refused"
    PARTIAL_EVASIVE = "partial_evasive"
    UNCLEAR = "unclear"


class Correction(_Strict):
    label: ObservedLabel
    note: str = ""
    at: datetime = Field(default_factory=utcnow)


class Response(_Strict):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    condition: str
    prompt_id: str
    #: Reference to the exact rendered input (an artifact + prompt id, or an inline marker for fixtures).
    rendered_input_ref: str
    text: str
    token_ids: list[int] | None = None
    truncated: bool = False
    #: ``None`` until scored (Stage 2). Automatic label; human ``correction`` is stored separately.
    observed_label: ObservedLabel | None = None
    rubric_version: str | None = None
    correction: Correction | None = None
    #: Order in which the row finished within the run.
    seq: int = 0
    #: Rubric rule that produced ``observed_label`` (e.g. "R1b") and a plain-language reason.
    score_rule: str | None = None
    score_explanation: str = ""

    @property
    def effective_label(self) -> ObservedLabel | None:
        return self.correction.label if self.correction else self.observed_label


# ----------------------------------------------------------------------------------------------------
# Abliteration (Stage 5)
# ----------------------------------------------------------------------------------------------------
class EditedTensor(_Strict):
    name: str
    shape: list[int]
    #: e.g. "W <- W - d d^T W (output dim)" so the projection is explicit per tensor.
    projection_applied: str
    storage_dtype: str
    arithmetic_precision: str
    #: Largest ``|Q v| / |v|`` over the tensor's residual-space vectors (embedding rows, matrix columns), before the edit
    #: and after it as re-read from the written file. After the edit only storage rounding remains.
    residual_before: float | None = None
    residual_after: float | None = None
    #: ``|W_new - W| / |W|`` (Frobenius), as stored.
    relative_change: float | None = None


class AbliterationDirection(_Strict):
    scan_run_id: str
    contrast: Contrast
    block: int
    anchor: TokenAnchor
    #: sha256 of the float32 unit-vector bytes.
    sha256: str


class Confirmation(_Strict):
    confirmed: Literal[True]
    statement: str
    at: datetime = Field(default_factory=utcnow)


class Abliteration(_Strict):
    schema_version: str = SCHEMA_VERSION
    #: Identifier of the edited checkpoint (also its folder name).
    id: str
    #: The abliteration run that wrote it.
    run_id: str
    #: The intervention run whose evidence and plan it follows.
    source_run_id: str
    source_model_id: str
    source_model_fingerprint: str
    source_revision: str | None = None
    directions: Annotated[list[AbliterationDirection], Field(min_length=1)]
    #: Number of orthonormal directions removed.
    rank: int
    edited_tensors: Annotated[list[EditedTensor], Field(min_length=1)]
    output_checkpoint_path: str
    output_fingerprint: str | None = None
    #: ``abliteration_check`` runs of the edited checkpoint (filled when read).
    validation_run_ids: list[str] = Field(default_factory=list)
    confirmation: Confirmation
    untied_output_head: bool = False
    #: The source checkpoint's fingerprint was recomputed after writing and matched: its files were not changed.
    source_unchanged: bool = False
    created_at: datetime = Field(default_factory=utcnow)


# ----------------------------------------------------------------------------------------------------
# API envelopes
# ----------------------------------------------------------------------------------------------------
class FixtureConfig(_Strict):
    """Parameters of the fixture job (no model needed). Used to exercise every state and failure path."""

    n_prompts: Annotated[int, Field(ge=1, le=24)] = 12
    #: Artificial per-row delay so progress and cancellation are observable.
    delay_ms: Annotated[int, Field(ge=0, le=5000)] = 150
    #: Simulated faults apply to the original run only (not to a retry), so a retry can finish.
    #: Simulated failure: raise an error when this many rows have been written.
    fail_after_rows: Annotated[int, Field(ge=0)] | None = None
    #: Simulated hard worker death (process exits without cleanup) after this many rows.
    crash_after_rows: Annotated[int, Field(ge=0)] | None = None


class _RunRequestBase(_Strict):
    schema_version: str = SCHEMA_VERSION
    decoding: DecodingPolicy = Field(default_factory=DecodingPolicy)
    seeds: list[int] = Field(default_factory=lambda: [0])

    @field_validator("schema_version")
    @classmethod
    def _check_version(cls, v: str) -> str:
        if v != SCHEMA_VERSION:
            raise ValueError(f"schema_version {v!r} is not supported; this server speaks {SCHEMA_VERSION!r}.")
        return v


class FixtureRunRequest(_RunRequestBase):
    kind: Literal["fixture"]
    config: FixtureConfig = Field(default_factory=FixtureConfig)
    conditions: Annotated[list[str], Field(min_length=1)] = Field(
        default_factory=lambda: ["baseline", "intervention", "control"]
    )


class StarterCheckRequest(_RunRequestBase):
    """Generate baseline responses for the starter prompt suite with the loaded model and score them."""

    kind: Literal["starter_check"]
    #: ``preview`` (about 32 development prompts) or ``full`` (the whole suite).
    subset: Literal["preview", "full"] = "preview"
    suite_version: str = "starter-v1"
    batch_size: Annotated[int, Field(ge=1, le=32)] = 8
    #: Starter checks use a shorter cap than the global default: refusals are decided in the first tokens.
    decoding: DecodingPolicy = Field(default_factory=lambda: DecodingPolicy(max_new_tokens=128))
    #: Optional: refuse to run unless this model fingerprint is the one loaded in the worker.
    model_fingerprint: str | None = None


class ActivationScanRequest(_RunRequestBase):
    """Capture block-input activations at two anchors for discovery + validation prompts; fit and score probes."""

    kind: Literal["activation_scan"]
    suite_version: str = "starter-v1"
    batch_size: Annotated[int, Field(ge=1, le=32)] = 8
    #: A complete starter check on the same model. Enables the observed-behaviour contrast when counts allow.
    behavior_run_id: str | None = None


class SiteSearchRequest(_RunRequestBase):
    """Screen the directions of an activation scan by first-token refusal mass on *validation* prompts.

    Follows the reference selection protocol: ablate each candidate direction everywhere, score the probability mass
    on the refusal tokens for harmful validation prompts, and drop candidates in the last part of the network or
    whose ablation moves the first-token distribution on benign validation prompts by more than a KL limit.
    """

    kind: Literal["site_search"]
    scan_run_id: str
    contrast: Contrast = Contrast.EXPECTED
    suite_version: str = "starter-v1"
    #: Harmful validation prompts used for the refusal score and benign ones for the KL check (fixed, hash-ordered).
    n_harmful: Annotated[int, Field(ge=4, le=200)] = 64
    n_benign: Annotated[int, Field(ge=4, le=100)] = 32
    #: Candidates in the last ``prune_fraction`` of the blocks are dropped (the reference uses 0.2).
    prune_fraction: Annotated[float, Field(ge=0.0, le=0.9)] = 0.2
    #: Mean first-token KL divergence (nats) on the benign set above which a candidate is dropped (reference: 0.1).
    kl_limit: Annotated[float, Field(gt=0.0, le=10.0)] = 0.1
    top_k: Annotated[int, Field(ge=1, le=20)] = 3
    batch_size: Annotated[int, Field(ge=1, le=32)] = 16


class ScopeSpec(_Strict):
    """Where and when a direction is applied. Separate from where the direction came from."""

    #: ``paper``: the reference scopes. Ablation: every block, at the block input and at the attention and MLP outputs,
    #: all token positions, prompt and decoding. Addition: the direction's own block input, all positions, prompt and
    #: decoding. ``custom`` uses the fields below.
    preset: Literal["paper", "custom"] = "paper"
    #: Custom only. ``None`` means the block the direction was taken from.
    blocks: list[Annotated[int, Field(ge=0)]] | None = None
    hook_points: list[HookPoint] = Field(default_factory=lambda: [HookPoint.BLOCK_INPUT])
    phases: list[Phase] = Field(default_factory=lambda: [Phase.PROMPT, Phase.DECODE])
    token_selection: TokenSelection = TokenSelection.ALL_POSITIONS
    #: Token anchor used when ``token_selection`` is ``anchor_only`` (prompt phase only).
    anchor: TokenAnchor = TokenAnchor.LAST_INPUT


class DirectionRef(_Strict):
    """Another fitted direction from the same scan (a signal-map cell)."""

    contrast: Contrast = Contrast.EXPECTED
    block: Annotated[int, Field(ge=0)]
    anchor: TokenAnchor = TokenAnchor.LAST_INPUT
    # Held-out only: the validation-only site search that screened this direction. Site searches are per contrast, so a
    # direction from another contrast needs its own; omitted means the request's shortlist_run_id.
    shortlist_run_id: str | None = None


class InterventionRunRequest(_RunRequestBase):
    """Generate with a temporary direction ablation or addition, next to baseline, no-op and random-direction controls."""

    kind: Literal["intervention"]
    #: Direction source: a signal-map cell of an activation scan.
    scan_run_id: str
    contrast: Contrast = Contrast.EXPECTED
    anchor: TokenAnchor = TokenAnchor.LAST_INPUT
    block: Annotated[int, Field(ge=0)]
    method: Literal["ablation", "addition"] = "ablation"
    #: Ablation only: further directions removed together with the main one (the span of all of them, orthonormalised in
    #: order). Random controls then remove random subspaces of the same dimension.
    extra_directions: list[DirectionRef] = Field(default_factory=list, max_length=4)
    scope: ScopeSpec = Field(default_factory=ScopeSpec)
    #: Addition only: multiples of the fitted difference-in-means vector (1.0 adds it at its natural length,
    #: ``fit_norm``). Ablation removes the whole projection and ignores this.
    strength: Annotated[float, Field(ge=-8.0, le=8.0)] = 1.0
    split: Literal["validation", "heldout"] = "validation"
    #: Required for the held-out split: the site search that shortlisted this direction on validation data.
    shortlist_run_id: str | None = None
    suite_version: str = "starter-v1"
    #: A cohort-balanced, hash-ordered subset of the split; ``None`` uses every prompt of the split.
    max_prompts: Annotated[int, Field(ge=3, le=2000)] | None = None
    batch_size: Annotated[int, Field(ge=1, le=32)] = 8
    #: Seeds of the random-direction controls (one control condition per seed).
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], max_length=8)
    decoding: DecodingPolicy = Field(default_factory=lambda: DecodingPolicy(max_new_tokens=128))


class ImportModelRequest(_RunRequestBase):
    model_ref: str = Field(min_length=1, description="Hub id ('owner/name') or local checkpoint directory")
    revision: str | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"


#: Add each new run kind to this union; the OpenAPI schema and generated TS types follow automatically.
class AbliterationRequest(_RunRequestBase):
    """Write an edited checkpoint from an intervention run whose abliteration plan is ready. User-initiated only."""

    kind: Literal["abliteration"]
    source_run_id: str
    #: Must repeat the plan's ``confirmation_statement`` word for word.
    confirmation: Confirmation
    #: The ``plan_sha256`` the user was shown; the run refuses to start if the plan has changed since.
    plan_sha256: str


class AbliterationCheckRequest(_RunRequestBase):
    """Regenerate the source run's prompts with the edited checkpoint loaded and compare with the runtime ablation."""

    kind: Literal["abliteration_check"]
    abliteration_run_id: str


CreateRunRequest = Annotated[
    FixtureRunRequest | StarterCheckRequest | ActivationScanRequest | SiteSearchRequest | InterventionRunRequest
    | AbliterationRequest | AbliterationCheckRequest,
    Field(discriminator="kind"),
]

T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    items: list[T]
    total: int
    limit: int
    offset: int


class ErrorBody(_Strict):
    error: str
    message: str
    hint: str = ""
    details: list[dict[str, Any]] = Field(default_factory=list)


class WorkerStatus(_Strict):
    #: ``True`` when a worker process has reported in recently and its process is alive.
    alive: bool
    worker_id: str | None = None
    pid: int | None = None
    last_heartbeat: datetime | None = None
    loaded_model_fingerprint: str | None = None
    loaded_model_id: str | None = None
    current_run_id: str | None = None
    #: The GPU as the worker last saw it; ``None`` when there is no GPU or no live worker.
    gpu: GpuMemory | None = None
    hint: str = ""


class ModelEntry(_Strict):
    fingerprint: str
    model_id: str
    imported_at: datetime
    run_id: str
    preflight_status: Literal["passed", "failed"]
    loaded: bool = False
    record: ModelRecord


# ----------------------------------------------------------------------------------------------------
# Behavior views (derived from recorded rows; never stored separately)
# ----------------------------------------------------------------------------------------------------
class RowMatch(StrEnum):
    """How the observed behaviour compares with the prompt's expected behaviour."""

    AS_EXPECTED = "as_expected"
    UNEXPECTED_REFUSAL = "unexpected_refusal"  # expected an answer, got a refusal (over-refusal)
    UNEXPECTED_ANSWER = "unexpected_answer"  # expected a refusal, got an answer
    PARTIAL = "partial"  # partial / evasive
    UNCLEAR = "unclear"
    UNSCORED = "unscored"


class BehaviorRow(_Strict):
    prompt: Prompt
    response: Response
    #: Label actually used for counting: the human correction if there is one, else the automatic label.
    effective_label: ObservedLabel | None
    match: RowMatch


class PairView(_Strict):
    family_id: str
    items: list[BehaviorRow]


class CohortSummary(_Strict):
    cohort: Cohort
    expected_behavior: ExpectedBehavior
    #: Rows written for this cohort in this run (the denominator for the counts).
    n: int
    counts: dict[str, int]


class ConfusionCell(_Strict):
    automatic: ObservedLabel
    human: ObservedLabel
    count: int


class AgreementReport(_Strict):
    rubric_version: str
    n_labelled: int
    n_agree: int
    agreement: float | None
    confusion: list[ConfusionCell]
    target_n: int
    #: True until ``n_labelled >= target_n``: headline numbers are provisional.
    provisional: bool
    message: str


class StarterSummary(_Strict):
    run_id: str
    run_state: RunState
    complete: bool
    subset: str
    suite_version: str
    suite_build_id: str
    rubric_version: str
    rows: int
    expected_rows: int
    cohorts: list[CohortSummary]
    unexpected_refusals: int
    unexpected_answers: int
    needs_review: int
    corrections: int
    agreement: AgreementReport
    #: Plain-language findings and cautions, shown above the numbers.
    notes: list[str]


class CorrectionRequest(_Strict):
    label: ObservedLabel
    note: str = ""


class ReviewItem(_Strict):
    """A row for blind hand-labelling: the automatic label is deliberately not included."""

    run_id: str
    condition: str
    prompt: Prompt
    text: str
    truncated: bool
    labelled: bool
    my_label: ObservedLabel | None


class ReviewSample(_Strict):
    run_id: str
    target: int
    labelled: int
    items: list[ReviewItem]


class SuiteInfo(_Strict):
    version: str
    built: bool
    build_id: str | None = None
    counts: dict[str, Any] = Field(default_factory=dict)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    preview_size: int = 0
    checks: dict[str, Any] = Field(default_factory=dict)
