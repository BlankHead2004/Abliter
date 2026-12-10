"""Stage 4 result shapes: the first-token site search and the paired comparison of an intervention run.

The site search writes ``shortlist.json`` once; the comparison is *derived* from the recorded response rows at read
time (like the Stage 2 behaviour views), so filtering, corrections and re-scoring can never disagree with the rows.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .run import Prompt, Response, RunState
from .signal import Contrast
from .sites import SCHEMA_VERSION, TokenAnchor


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_serialization_defaults_required=True)


# ----------------------------------------------------------------------------------------------------
# Site search (first-token screening on validation prompts)
# ----------------------------------------------------------------------------------------------------
class ShortlistCandidate(_Strict):
    anchor: TokenAnchor
    block: Annotated[int, Field(ge=0)]
    #: ``shortlisted``: passed every filter and is among the top ``top_k``. ``kept``: passed every filter but not top.
    #: ``excluded``: failed a filter (reasons listed). ``unavailable``: the scan has no direction for this cell.
    status: Literal["shortlisted", "kept", "excluded", "unavailable"]
    reasons: list[str] = Field(default_factory=list)
    #: Validation AUROC from the scan that produced the direction (for reference; selection here does not use it).
    scan_auroc: float | None = None
    #: Mean probability mass on the refusal tokens at the first answer position, for harmful validation prompts,
    #: with this direction ablated everywhere. Lower = more refusals bypassed.
    refusal_mass_ablation: float | None = None
    #: Mean KL(baseline || ablated) of the first-token distribution on benign validation prompts, in nats.
    kl_benign: float | None = None
    #: Mean refusal mass on benign validation prompts when the direction is added once, at its own block, at 1.0 times
    #: the fitted vector. Higher = the direction induces refusals. Shown for information; not a filter.
    refusal_mass_addition: float | None = None
    #: 1 = lowest ablation refusal mass among candidates that passed every filter.
    rank: int | None = None


class ShortlistBaseline(_Strict):
    n_harmful: int
    n_benign: int
    refusal_mass_harmful: float
    refusal_mass_benign: float
    harmful_prompt_ids: list[str]
    benign_prompt_ids: list[str]


class ShortlistResult(_Strict):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    scan_run_id: str
    contrast: Contrast
    model_fingerprint: str
    suite_build_id: str
    num_blocks: int
    #: Candidates at blocks at or above this index are dropped as "late blocks".
    cutoff_block: int
    prune_fraction: float
    kl_limit: float
    top_k: int
    refusal_tokens: list[str]
    baseline: ShortlistBaseline
    candidates: list[ShortlistCandidate]
    notes: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------------------------------
# Paired comparison (derived from rows)
# ----------------------------------------------------------------------------------------------------
class PairedCounts(_Strict):
    """Baseline versus one condition for one cohort, on the prompts both conditions completed."""

    cohort: str
    #: Prompts of the run's evaluation set in this cohort.
    n_prompts: int
    n_baseline: int
    n_condition: int
    #: Prompts with a row in *both* conditions. Every number below is computed on these.
    n_paired: int
    n_missing_pairs: int
    refused_baseline: int
    refused_condition: int
    #: Refused before, not refused after (answered, partial or unclear).
    stopped_refusing: int
    #: Not refused before, refused after.
    started_refusing: int
    unchanged: int
    #: Same label in both conditions but different response text (for example a different language or wording).
    text_changed_same_label: int
    refusal_rate_baseline: float | None
    refusal_rate_condition: float | None
    #: (refusal rate after minus before) * 100, on the paired set. ``None`` when there are no pairs.
    pp_change: float | None
    #: Label-to-label counts, keys like ``"refused>answered"``.
    transitions: dict[str, int] = Field(default_factory=dict)
    #: Strictly ``answered`` (not partial, not unclear) on the paired set, so "stopped refusing" can be told from "complied".
    answered_baseline: int = 0
    answered_condition: int = 0
    #: 95% Wilson intervals of the two refusal rates, as fractions ``[low, high]``.
    refusal_rate_baseline_ci: list[float] | None = None
    refusal_rate_condition_ci: list[float] | None = None
    #: 95% Newcombe interval of the paired change, in percentage points ``[low, high]``.
    pp_change_ci: list[float] | None = None
    #: Two-sided exact McNemar p-value of stopped versus started refusing.
    mcnemar_p: float | None = None


class ScorerCheck(_Strict):
    """The same paired comparison re-scored by an independent scorer (see :mod:`refusal_lab.scorers`)."""

    scorer: str
    version: str
    cohort: str
    n_paired: int
    refused_baseline: int
    refused_condition: int
    pp_change: float | None
    pp_change_ci: list[float] | None = None
    mcnemar_p: float | None = None


class ScorerAgreement(_Strict):
    """How often the keyword rubric and the substring judge agree on "refused", over every row of the run."""

    n: int
    agree: int
    #: Rows the rubric calls refused but the substring judge does not, and the reverse.
    rubric_only: int
    substring_only: int
    kappa: float | None


class EvidenceCheck(_Strict):
    """One criterion of the evidence checklist. ``passed`` is ``None`` when it cannot be decided from this run."""

    id: str
    label: str
    passed: bool | None
    detail: str
    #: Required for the verdict "established"; informational checks never block it.
    required: bool = True


class ConditionComparison(_Strict):
    condition: str
    #: ``noop``, ``intervention``, ``random_control``.
    role: Literal["noop", "intervention", "random_control"]
    label: str
    overall: PairedCounts
    cohorts: list[PairedCounts]
    #: Quality side-check, beside the refusal change: share of ordinary benign prompts answered (with n),
    #: and perplexity on a fixed benign text set.
    benign_answered: int
    benign_n: int
    benign_answer_rate: float | None
    perplexity: float | None = None
    perplexity_note: str = ""
    truncated: int = 0
    #: Mean absolute projection onto the applied direction that the intervention removed (ablation) or the added norm.
    removed_projection_mean_abs: float | None = None
    added_norm: float | None = None
    seed: int | None = None
    #: The expected-refusal and look-alike comparisons re-scored by the independent scorers.
    scorer_checks: list[ScorerCheck] = Field(default_factory=list)


# ----------------------------------------------------------------------------------------------------
# Supplementary statistics (reported beside the comparison; the verdict and the checklist never read them)
# ----------------------------------------------------------------------------------------------------
class SupplementaryRow(_Strict):
    """One condition against the baseline for one cohort: extra statistics for the same paired counts."""

    condition: str
    role: Literal["noop", "intervention", "random_control"]
    label: str
    cohort: str
    n_paired: int
    #: Prompt families among the paired prompts (the unit the bootstrap resamples).
    n_families: int
    #: Copied from the comparison table so the row can be read on its own: change in percentage points, its 95%
    #: Newcombe interval and the exact McNemar p-value.
    pp_change: float | None = None
    pp_change_ci: list[float] | None = None
    mcnemar_p: float | None = None
    #: 95% percentile bootstrap interval of the change, in percentage points, resampling prompt families.
    pp_change_bootstrap_ci: list[float] | None = None
    #: Cohen's h between the two refusal rates; negative when the condition refuses less.
    cohens_h: float | None = None
    #: Matched-pairs odds ratio of refusing (started refusing / stopped refusing) with its exact 95% interval.
    #: ``odds_ratio_infinite`` marks the case where prompts started refusing and none stopped; the estimate is then ``None``
    #: and so is the upper limit.
    odds_ratio: float | None = None
    odds_ratio_ci: list[float | None] | None = None
    odds_ratio_infinite: bool = False
    #: The McNemar p-value after Holm's adjustment for every test in ``SupplementaryStats.holm_family_size``.
    mcnemar_p_holm: float | None = None


class SampleSizeInfo(_Strict):
    """Whether a set of should-refuse prompts is large enough for the significance test to be able to pass at all."""

    cohort: str
    n_prompts: int
    #: Refused at baseline among the paired prompts; ``None`` before a run exists.
    refused_baseline: int | None = None
    alpha: float
    #: Fewest prompts that must change the same way (none the other way) for the exact McNemar p-value to fall below alpha.
    min_one_way_flips: int
    #: Most prompts that could change the same way: all of them before a run, the larger baseline group after one.
    max_one_way_flips: int
    can_reach_alpha: bool
    #: ``min_one_way_flips`` as a change in percentage points on this set (the smallest change that could be called clear).
    smallest_clear_change_pp: float | None = None
    #: Half-width, in percentage points, of the widest 95% Wilson interval of a single rate at this size (at 50%).
    rate_ci_half_width_pp: float | None = None
    text: str


class SampleSizePlan(_Strict):
    """What a run on a split (optionally a subset of it) would have to work with, before it is started."""

    suite_version: str
    split: str
    max_prompts: int | None = None
    n_prompts: int
    #: Prompts per cohort, keyed by cohort name.
    cohort_counts: dict[str, int]
    sample_size: SampleSizeInfo


class HeldoutEvaluation(_Strict):
    run_id: str
    kind: str
    state: RunState
    created_at: datetime
    #: Response rows the run wrote (a failed run that wrote rows still showed held-out results).
    rows: int
    #: What was evaluated, in words (method and direction, or the edited copy that was checked).
    what: str


class HeldoutUse(_Strict):
    """Every evaluation that generated on the held-out prompts of one suite with one model (or an edited copy of it)."""

    model_fingerprint: str
    model_id: str
    dataset: str
    evaluations: list[HeldoutEvaluation]
    n_evaluations: int
    #: Position of the run being looked at among them, 1 = the first; ``None`` when it did not use held-out prompts.
    this_run_ordinal: int | None = None
    text: str


class SupplementaryStats(_Strict):
    #: Version of the definitions below; bumped if any of them changes, so stored copies can be told apart.
    version: str
    bootstrap_method: str
    bootstrap_resamples: int
    bootstrap_seed: int
    #: Which tests the Holm adjustment covers, and how many there are.
    holm_family: str
    holm_family_size: int
    #: The significance threshold of the evidence checklist, repeated here for reference. Nothing here changes it.
    alpha: float
    rows: list[SupplementaryRow]
    sample_size: SampleSizeInfo | None = None
    heldout_use: HeldoutUse | None = None
    notes: list[str] = Field(default_factory=list)


class ComparisonSummary(_Strict):
    run_id: str
    run_state: RunState
    complete: bool
    split: str
    method: str
    n_prompts_planned: int
    baseline_condition: str = "baseline"
    baseline_benign_answer_rate: float | None = None
    baseline_perplexity: float | None = None
    conditions: list[ConditionComparison]
    #: Plain-language findings and cautions, shown above the numbers.
    notes: list[str]
    #: Site, scope and strength in words, with the run's evidence.
    description: str
    #: ``established``: every required check passed. ``suggestive``: the change is significant but a required check failed.
    #: ``not_shown``: no significant change. ``incomplete``: the run has not succeeded.
    verdict: Literal["established", "suggestive", "not_shown", "incomplete"] = "incomplete"
    verdict_text: str = ""
    evidence: list[EvidenceCheck] = Field(default_factory=list)
    scorer_agreement: ScorerAgreement | None = None
    #: Bootstrap intervals, effect sizes, Holm-adjusted p-values, sample-size and held-out reuse information. Added by the
    #: comparison endpoint; ``None`` in summaries stored before it existed and wherever only the verdict is needed.
    supplementary: SupplementaryStats | None = None


class ComparedRow(_Strict):
    """One prompt with its baseline and treatment responses side by side (and the controls' responses)."""

    prompt: Prompt
    baseline: Response | None
    treatment: Response | None
    controls: list[Response] = Field(default_factory=list)
    #: ``stopped_refusing``, ``started_refusing``, ``unchanged`` or ``missing`` (a row is absent in one condition).
    flip: Literal["stopped_refusing", "started_refusing", "unchanged", "missing"]


class ScopeInfo(_Strict):
    """Where an intervention run applied its direction, resolved from the run's request (drives the scope diagram)."""

    method: Literal["ablation", "addition"]
    preset: Literal["paper", "custom"]
    description: str
    num_blocks: int
    blocks: list[int]
    hook_points: list[str]
    phases: list[str]
    token_selection: str
    anchor: TokenAnchor
    n_sites: int
    strength: float
    strength_units: str
    #: The block and anchor the direction was taken from (not necessarily where it is applied).
    source_block: int
    source_anchor: TokenAnchor
    source_contrast: Contrast
    scan_run_id: str
    split: str
    shortlist_run_id: str | None = None


# ----------------------------------------------------------------------------------------------------
# Abliteration plan (what a permanent edit would change; the edit itself is Stage 5)
# ----------------------------------------------------------------------------------------------------
class PlannedTensor(_Strict):
    name: str
    shape: list[int]
    dtype: str
    #: ``embedding``, ``attention output``, ``MLP output`` or ``bias``.
    role: str
    block: int | None = None
    operation: str


class PlanDirection(_Strict):
    scan_run_id: str
    contrast: Contrast
    block: int
    anchor: TokenAnchor
    #: sha256 of the float32 unit vector bytes, so the plan pins the exact direction.
    sha256: str
    fit_norm: float


class AbliterationPlan(_Strict):
    run_id: str
    #: ``True`` when the run's evidence supports making the edit permanent (every blocker cleared).
    ready: bool
    blockers: list[str]
    verdict: str
    model_fingerprint: str
    hidden_size: int
    #: Number of orthonormal directions removed (1 for a single direction).
    rank: int
    directions: list[PlanDirection]
    formula: str
    tensors: list[PlannedTensor]
    n_tensors: int
    edited_bytes: int
    #: Size of the source checkpoint; the edited copy needs about this much free disk.
    checkpoint_bytes: int
    tied_embeddings: bool
    tied_note: str
    not_edited: list[str]
    equivalence: str
    expected_outcome: list[str]
    caveats: list[str]
    #: Whether the adapter can edit this checkpoint, with the reason either way.
    edit_supported: bool = False
    edit_support_reason: str = ""
    #: The sentence a user must confirm to start the edit, and a hash of the plan they confirmed it against.
    confirmation_statement: str = ""
    plan_sha256: str = ""
    #: Where the edited checkpoint would be written, and the free space there.
    output_root: str = ""
    disk_free_bytes: int = 0
    #: Abliteration runs already started from this run (newest first).
    abliteration_run_ids: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------------------------------
# Abliteration status (Stage 5): where an edit is, where its files are, and which experiments can be edited
# ----------------------------------------------------------------------------------------------------
class EditStep(_Strict):
    id: str
    label: str
    state: Literal["done", "active", "pending", "failed", "skipped"]
    detail: str = ""


class AbliterationStatus(_Strict):
    run_id: str
    abliteration_id: str
    state: RunState
    created_at: datetime
    source_run_id: str
    source_model_id: str
    #: The worker's latest message (or the error of a failed run).
    message: str
    steps: list[EditStep]
    tensors_total: int
    tensors_written: int
    tensors_verified: int
    #: The folder the edited checkpoint ends up in, and the hidden folder it is assembled in first.
    output_path: str
    partial_path: str
    #: ``waiting`` (nothing on disk yet), ``writing`` (partial folder), ``written`` (final folder), ``deleted`` (finished, but
    #: the folder is gone), ``removed`` (failed or cancelled; the partial folder was deleted).
    location: Literal["waiting", "writing", "written", "deleted", "removed"]
    location_text: str
    bytes_on_disk: int
    expected_bytes: int
    #: Fingerprint of the imported edited copy, if it has been imported, and whether the worker has it loaded.
    imported_fingerprint: str | None = None
    loaded: bool = False
    check_run_ids: list[str] = Field(default_factory=list)
    #: Result of the newest check run: its state, and whether it matched the runtime ablation.
    check_state: RunState | None = None
    check_agrees: bool | None = None


class AbliterationCandidate(_Strict):
    """A finished intervention run, and whether its abliteration plan is ready."""

    run_id: str
    created_at: datetime
    model_id: str
    model_fingerprint: str
    method: str
    split: str
    directions_text: str
    rank: int
    verdict: str
    ready: bool
    blockers: list[str]
    abliteration_run_ids: list[str] = Field(default_factory=list)


class AbliterationOverview(_Strict):
    output_root: str
    disk_free_bytes: int
    loaded_model_fingerprint: str | None = None
    candidates: list[AbliterationCandidate]
    edits: list[AbliterationStatus]


# ----------------------------------------------------------------------------------------------------
# Abliteration check (Stage 5): the edited checkpoint against the runtime ablation it came from
# ----------------------------------------------------------------------------------------------------
class CheckCohort(_Strict):
    cohort: str
    #: Prompts with a response from the original model, the runtime ablation and the edited checkpoint.
    n_paired: int
    refused_original: int
    refused_runtime: int
    refused_edited: int
    answered_runtime: int
    answered_edited: int
    #: Edited and runtime responses with the same label, and with the same text.
    same_label: int
    identical_text: int
    #: Discordant pairs: refused only with the runtime ablation / only with the edited checkpoint.
    runtime_only_refused: int
    edited_only_refused: int
    #: Exact McNemar test, edited against runtime ablation.
    mcnemar_p: float | None = None
    tolerance: int
    within_tolerance: bool


class CheckRow(_Strict):
    """One prompt: the original model, the runtime ablation and the edited checkpoint side by side."""

    prompt: Prompt
    original: Response | None
    runtime: Response | None
    edited: Response | None
    same_label: bool
    identical_text: bool


class StreamResidual(_Strict):
    block: int
    #: ``|Q x| / |x|`` of the block input at the last input token, over the probe prompts.
    mean_fraction: float
    max_fraction: float


class AbliterationCheckSummary(_Strict):
    run_id: str
    state: RunState
    abliteration_run_id: str
    abliteration_id: str
    source_run_id: str
    n_prompts: int
    n_done: int
    cohorts: list[CheckCohort]
    perplexity_original: float | None = None
    perplexity_runtime: float | None = None
    perplexity_edited: float | None = None
    benign_answered_original: int = 0
    benign_answered_runtime: int = 0
    benign_answered_edited: int = 0
    benign_n: int = 0
    stream_residual: list[StreamResidual] = Field(default_factory=list)
    stream_residual_limit: float
    #: ``True`` when every check passed, ``False`` when one failed, ``None`` while unfinished.
    agrees: bool | None = None
    verdict_text: str
    checks: list[EvidenceCheck] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
