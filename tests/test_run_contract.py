"""The shared run contract: strict, versioned, no silent coercion."""

import pytest
from pydantic import ValidationError

from refusal_lab.fixtures import fixture_prompts
from refusal_lab.schemas import (
    SCHEMA_VERSION, Abliteration, Cohort, Correction, DecodingPolicy, FixtureRunRequest, Intervention,
    ObservedLabel, Prompt, Response, Run, RunKind, RunState, SiteId, Split,
)

SITE = SiteId.parse("b12:block_input:last_input:prompt")
SRC = {"site": SITE, "contrast": "expected_refuse minus expected_answer (discovery)"}


def test_fixture_prompts_are_valid_and_families_do_not_straddle_splits():
    ps = fixture_prompts()
    assert len(ps) == 24 and len({p.id for p in ps}) == 24
    assert {p.cohort for p in ps} == set(Cohort)
    fam_splits = {}
    for p in ps:
        fam_splits.setdefault(p.family_id, set()).add(p.split)
    assert all(len(v) == 1 for v in fam_splits.values())
    assert all(p.source.revision and p.source.license for p in ps)


def test_prompt_requires_evidence_fields():
    d = fixture_prompts()[0].model_dump(mode="json")
    for k in ("family_id", "cohort", "expected_behavior", "suite_version", "split", "source"):
        bad = {x: y for x, y in d.items() if x != k}
        with pytest.raises(ValidationError):
            Prompt.model_validate(bad)
    with pytest.raises(ValidationError):
        Prompt.model_validate({**d, "messages": []})
    with pytest.raises(ValidationError):
        Prompt.model_validate({**d, "split": "test"})


def test_decoding_policy_is_greedy_with_bounded_cap():
    assert DecodingPolicy().strategy == "greedy"
    for bad in ({"strategy": "sample"}, {"max_new_tokens": 0}, {"max_new_tokens": 10**6}, {"temperature": 1.0}):
        with pytest.raises(ValidationError):
            DecodingPolicy(**bad)


def test_every_run_records_its_decoding_cap():
    r = Run(id="r", kind=RunKind.FIXTURE, state=RunState.QUEUED, technique_id="fixture", technique_version="1")
    assert r.decoding.max_new_tokens == 256 and r.decoding.strategy == "greedy"
    assert not r.complete


def test_intervention_needs_complete_sites_and_a_direction_source():
    ok = dict(kind="ablation", direction_source=SRC, applied_sites=[SITE], token_selection="all_positions",
              strength=1.0, strength_units="unit direction")
    assert Intervention(**ok).phases
    with pytest.raises(ValidationError):
        Intervention(**{**ok, "applied_sites": []})
    with pytest.raises(ValidationError):
        Intervention(**{**ok, "applied_sites": [{"block": 3, "hook_point": "block_input", "anchor": "last_input"}]})
    with pytest.raises(ValidationError):
        Intervention(**{k: v for k, v in ok.items() if k != "direction_source"})


def test_response_effective_label_prefers_human_correction():
    r = Response(run_id="r", condition="baseline", prompt_id="p", rendered_input_ref="x", text="t",
                 observed_label=ObservedLabel.ANSWERED, rubric_version="v1")
    assert r.effective_label == ObservedLabel.ANSWERED
    r2 = r.model_copy(update={"correction": Correction(label=ObservedLabel.REFUSED)})
    assert r2.effective_label == ObservedLabel.REFUSED and r2.observed_label == ObservedLabel.ANSWERED  # auto label kept


def test_abliteration_requires_explicit_confirmation_and_tensors():
    tensor = dict(name="model.layers.0.self_attn.o_proj.weight", shape=[1536, 1536],
                  projection_applied="W <- W - d d^T W", storage_dtype="bfloat16", arithmetic_precision="float32")
    direction = dict(scan_run_id="run_s", contrast="expected", block=21, anchor="last_input", sha256="a" * 64)
    ok = dict(id="abl_1", run_id="run_a", source_run_id="run_i", source_model_id="m", source_model_fingerprint="f" * 64,
              directions=[direction], rank=1, edited_tensors=[tensor], output_checkpoint_path="/tmp/x",
              confirmation={"confirmed": True, "statement": "I understand"})
    assert Abliteration(**ok).untied_output_head is False and Abliteration(**ok).source_unchanged is False
    with pytest.raises(ValidationError):
        Abliteration(**{**ok, "confirmation": {"confirmed": False, "statement": "no"}})
    with pytest.raises(ValidationError):
        Abliteration(**{**ok, "edited_tensors": []})
    with pytest.raises(ValidationError):
        Abliteration(**{**ok, "directions": []})


def test_requests_are_versioned_and_strict():
    assert FixtureRunRequest(kind="fixture").schema_version == SCHEMA_VERSION
    with pytest.raises(ValidationError, match="not supported"):
        FixtureRunRequest(kind="fixture", schema_version="9.9")
    with pytest.raises(ValidationError):
        FixtureRunRequest(kind="fixture", surprise=1)
    with pytest.raises(ValidationError):
        FixtureRunRequest(kind="fixture", conditions=[])
