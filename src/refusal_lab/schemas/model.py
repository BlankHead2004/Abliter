"""Model record, capability manifest and preflight report (Stage 1 slice of the run contract)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .sites import SCHEMA_VERSION, SiteSpace


class _Strict(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True, extra="forbid")


class CapabilityState(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


class Capability(_Strict):
    name: str
    state: CapabilityState
    reason: str = ""


class RefusalToken(_Strict):
    """A first-token that begins a refusal (used by the first-token score in Stage 4)."""

    text: str
    token_id: int


class CapabilityManifest(_Strict):
    capabilities: list[Capability]
    supported_sites: SiteSpace | None = None
    refusal_tokens: list[RefusalToken] = Field(default_factory=list)
    #: Free-form architecture facts that later stages need (e.g. ``tie_word_embeddings``).
    notes: dict[str, Any] = Field(default_factory=dict)

    def get(self, name: str) -> Capability:
        for c in self.capabilities:
            if c.name == name:
                return c
        raise KeyError(name)

    def supports(self, name: str) -> bool:
        try:
            return self.get(name).state == CapabilityState.SUPPORTED
        except KeyError:
            return False


class RuntimeVersions(_Strict):
    python: str
    torch: str
    #: ``None`` when torch is not a ROCm/HIP build.
    hip: str | None
    transformers: str
    #: Path and sha256 of the dependency lockfile that pins these versions.
    lockfile: str | None = None
    lockfile_sha256: str | None = None


class DeviceInfo(_Strict):
    device: str
    name: str
    total_vram_bytes: int
    free_vram_bytes: int
    gcn_arch: str | None = None


class GpuMemory(_Strict):
    """What the worker's GPU has, reported with every heartbeat (so the API never touches the GPU itself)."""

    name: str
    total_bytes: int
    free_bytes: int
    #: Memory the worker process holds (mostly the loaded model). An import unloads that model first, so it counts as available.
    held_by_worker_bytes: int = 0


class FitAlternative(_Strict):
    kind: Literal["dtype", "model"]
    #: What to put in the import form.
    model_ref: str
    dtype: Literal["bfloat16", "float16", "float32"]
    required_bytes: int
    note: str = ""


class ModelFitRequest(_Strict):
    model_ref: str = Field(min_length=1)
    revision: str | None = None
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"


class ModelFit(_Strict):
    """Will this model fit in the GPU's memory, before anything is downloaded or loaded?"""

    model_ref: str
    dtype: str
    #: ``unknown`` when the size or the GPU could not be read; ``message`` says why.
    verdict: Literal["fits", "tight", "too_big", "unknown"]
    message: str
    parameters: int | None = None
    #: Weights only, in ``dtype``.
    weight_bytes: int | None = None
    #: Weights plus working memory for generation (the same estimate the loader enforces).
    required_bytes: int | None = None
    #: Free GPU memory once the currently loaded model is unloaded.
    available_bytes: int | None = None
    gpu: GpuMemory | None = None
    model_type: str | None = None
    #: Whether the app can run this architecture, and whether its weights can be edited; with the reason when not.
    family_supported: bool | None = None
    family_note: str = ""
    editable: bool | None = None
    alternatives: list[FitAlternative] = []


class DerivedFrom(_Strict):
    """Set when the checkpoint was written by an abliteration run of this lab (read from its ``abliteration.json``)."""

    abliteration_id: str
    abliteration_run_id: str
    #: The intervention run whose evidence and plan the edit followed.
    source_run_id: str
    source_model_id: str
    source_model_fingerprint: str
    rank: int
    #: ``True`` when the weights on disk still have the fingerprint the abliteration recorded.
    verified: bool


class ModelRecord(_Strict):
    """Everything needed to say exactly which model, on which runtime, produced a result."""

    schema_version: str = SCHEMA_VERSION
    model_id: str
    source: Literal["hub", "local"]
    resolved_path: str
    #: Commit hash for Hub snapshots; ``None`` for local directories.
    revision: str | None
    #: ``True`` when ``revision`` is a full commit hash (reproducible); ``False`` for floating refs.
    revision_pinned: bool
    #: sha256 over config + weight-file content hashes (see ``fingerprint.py``).
    fingerprint: str
    family: str
    architecture: str
    num_blocks: int
    hidden_size: int
    tokenizer_fingerprint: str
    chat_template_fingerprint: str
    dtype: str
    device: DeviceInfo
    runtime: RuntimeVersions
    manifest: CapabilityManifest
    derived_from: DerivedFrom | None = None


class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"


class CheckResult(_Strict):
    name: str
    status: CheckStatus
    detail: str
    #: What the user should do next when the check fails.
    remedy: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class PreflightReport(_Strict):
    schema_version: str = SCHEMA_VERSION
    model_id: str
    #: ``passed`` only when no check failed.
    status: Literal["passed", "failed"]
    checks: list[CheckResult]
    model: ModelRecord | None = None
    #: Set when exact token equality is not achievable and the logit tolerance is used instead.
    determinism_mode: Literal["exact_tokens", "logit_tolerance", "unchecked"] = "unchecked"

    def check(self, name: str) -> CheckResult:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)


class HfTokenStatus(_Strict):
    """Whether a Hugging Face token is available for gated or private models. The token itself is never returned."""

    configured: bool
    #: ``environment`` (the HF_TOKEN variable), ``saved`` (stored by this app or huggingface_hub login) or ``none``.
    source: Literal["environment", "saved", "none"]
    account: str | None = None


class HfTokenRequest(_Strict):
    token: str = Field(min_length=1, max_length=512)
