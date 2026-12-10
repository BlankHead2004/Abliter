"""Local HTTP API. The API only submits runs and reads state; the worker process does the work."""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import behavior
from .. import compare as cmp
from ..directions import check_heldout_authorised_all, get_scan, load_request_directions, scan_num_blocks
from ..errors import Conflict, InvalidRequest, LabError, NotFound
from .. import abliteration as abl
from .. import abliteration_check as abl_check
from .. import abliteration_status as abl_status
from ..abliteration_plan import build_plan
from ..interventions import orthonormal_basis, resolve_scope
from ..intervention_run import comparison_for, parse_config as parse_intervention
from ..heldout import heldout_uses
from ..supplementary import sample_size_plan
from ..fixtures import fixture_prompts
from ..model_fit import check_fit
from .. import hf_access
from ..suites import SUITE_VERSION, load_suite, suite_exists
from ..schemas import (
    SCHEMA_VERSION,
    AbliterationPlan,
    ActivationScanRequest,
    ComparedRow,
    ComparisonSummary,
    HeldoutUse,
    HfTokenRequest,
    HfTokenStatus,
    ModelFit,
    ModelFitRequest,
    InterventionRunRequest,
    ScopeInfo,
    ShortlistResult,
    SiteSearchRequest,
    Contrast,
    SignalCellDetail,
    SignalMap,
    TokenAnchor,
    AgreementReport,
    BehaviorRow,
    CapabilityManifest,
    Cohort,
    Correction,
    CorrectionRequest,
    CreateRunRequest,
    ExpectedBehavior,
    FixtureRunRequest,
    ErrorBody,
    ImportModelRequest,
    ModelEntry,
    ObservedLabel,
    Page,
    PairView,
    PreflightReport,
    Prompt,
    Response,
    ReviewSample,
    RowMatch,
    Run,
    RunKind,
    RunState,
    SampleSizePlan,
    StarterSummary,
    SuiteInfo,
    WorkerStatus,
)
from ..schemas import (
    Abliteration,
    AbliterationCheckRequest,
    AbliterationCheckSummary,
    AbliterationOverview,
    AbliterationStatus,
    AbliterationRequest,
    CheckRow,
)
from ..schemas.run import ArtifactRef
from .. import evaluation, provenance
from ..schemas import (
    HumanReviewRequest,
    ProvenanceView,
    ResponseClassSummary,
    ReviewReason,
    ScoreRecord,
    ScorerInfo,
    TargetedReview,
    TargetedReviewItem,
)
from ..store import Store, new_run_id

FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"

_RUN_KIND_TAGS = {"fixture", "starter_check", "activation_scan", "site_search", "intervention"}
_ERRORS = {404: {"model": ErrorBody}, 409: {"model": ErrorBody}, 422: {"model": ErrorBody}}


def create_app(data_dir: str | Path | None = None) -> FastAPI:
    store = Store(data_dir)
    app = FastAPI(
        title="Refusal Behavior Lab API",
        version=SCHEMA_VERSION,
        description="Local API. Submits runs, reports progress by polling, serves outcomes and artifacts.",
        generate_unique_id_function=lambda route: route.name,
    )
    app.state.store = store

    # -- errors -------------------------------------------------------------------------------------
    @app.exception_handler(LabError)
    async def lab_error(_: Request, exc: LabError):
        return JSONResponse(status_code=exc.status, content=ErrorBody(error=exc.code, message=exc.message, hint=exc.hint).model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = []
        for e in exc.errors():
            parts = [str(x) for x in e["loc"] if x not in ("body", "query", "path")]
            if parts and parts[0] in _RUN_KIND_TAGS:  # the union tag is routing detail, not a field the caller wrote
                parts = parts[1:]
            if e["type"] in ("union_tag_invalid", "union_tag_not_found"):
                parts = ["kind"]
            loc = ".".join(parts)
            details.append({"field": loc or "(request)", "problem": e["msg"], "input": _short(e.get("input"))})
        first = details[0]
        hint = "See `details` for every problem. Fix the listed fields and resend."
        msg = f"The request is invalid: {first['field']}: {first['problem']}"
        if len(details) > 1:
            msg += f" (and {len(details) - 1} more)"
        return JSONResponse(status_code=422, content=ErrorBody(error="invalid_request", message=msg, hint=hint, details=details).model_dump())

    def _short(v):
        t = repr(v)
        return t if len(t) < 80 else t[:77] + "..."

    # -- health / worker ----------------------------------------------------------------------------
    @app.get("/api/health", tags=["system"])
    def health() -> dict:
        w = store.worker_status()
        return {"status": "ok", "schema_version": SCHEMA_VERSION, "worker_alive": w.alive}

    @app.get("/api/worker", tags=["system"])
    def get_worker() -> WorkerStatus:
        store.reap_interrupted()
        return store.worker_status()

    # -- models -------------------------------------------------------------------------------------
    @app.get("/api/models", tags=["models"])
    def list_models() -> list[ModelEntry]:
        return store.list_models()

    @app.post("/api/models/import", status_code=202, tags=["models"], responses=_ERRORS)
    def import_model(req: ImportModelRequest) -> Run:
        """Queue an import: the worker loads the model and runs preflight automatically."""
        run = Run(
            id=new_run_id(), kind=RunKind.IMPORT_MODEL, state=RunState.QUEUED, technique_id="import_model",
            technique_version="1", decoding=req.decoding, seeds=req.seeds,
            config={"model_ref": req.model_ref, "revision": req.revision, "dtype": req.dtype},
            progress={"unit": "percent", "phase": "queued"},
        )
        return store.create_run(run)

    # -- Hugging Face access (gated and private models) ---------------------------------------------
    @app.get("/api/settings/hf-token", tags=["settings"])
    def get_hf_token() -> HfTokenStatus:
        return hf_access.status()

    @app.put("/api/settings/hf-token", tags=["settings"], responses=_ERRORS)
    def put_hf_token(req: HfTokenRequest) -> HfTokenStatus:
        """Save a Hugging Face token (checked with the Hub first). Takes effect at once, in the API and the worker."""
        return hf_access.save(req.token)

    @app.delete("/api/settings/hf-token", tags=["settings"])
    def delete_hf_token() -> HfTokenStatus:
        return hf_access.clear()

    @app.post("/api/models/fit", tags=["models"])
    def model_fit(req: ModelFitRequest) -> ModelFit:
        """Whether a model would fit in the worker's GPU memory, with alternatives when it would not. Downloads nothing large."""
        status = store.worker_status()
        return check_fit(req, status.gpu if status.alive else None)

    @app.get("/api/models/{fingerprint}/capabilities", tags=["models"], responses=_ERRORS)
    def get_capabilities(fingerprint: str) -> CapabilityManifest:
        return store.get_model(fingerprint).record.manifest

    @app.get("/api/models/{fingerprint}/preflight", tags=["models"], responses=_ERRORS)
    def get_preflight(fingerprint: str) -> PreflightReport:
        return store.get_preflight(fingerprint)

    # -- prompts and suites -----------------------------------------------------------------------
    def _suite(version: str):
        if not suite_exists(store.data_dir, version):
            raise NotFound(f"The prompt suite {version!r} has not been built yet.",
                           "Start a starter check (the worker builds the suite first; this needs internet access once) "
                           "or run `refusal-lab build-suite`.")
        return load_suite(store.data_dir, version)

    @app.get("/api/suites/{version}", tags=["prompts"])
    def get_suite(version: str) -> SuiteInfo:
        if not suite_exists(store.data_dir, version):
            return SuiteInfo(version=version, built=False)
        m = _suite(version).manifest
        return SuiteInfo(version=version, built=True, build_id=m["build_id"], counts=m["counts"], sources=m["sources"],
                         preview_size=m["preview"]["size"], checks=m.get("checks", {}))

    @app.get("/api/prompts", tags=["prompts"], responses=_ERRORS)
    def list_prompts(suite: str = Query(SUITE_VERSION, description="Suite version, or 'fixture' for the synthetic test prompts"),
                     subset: str | None = Query(None, pattern="^(preview|full)$"), cohort: Cohort | None = None,
                     split: str | None = Query(None, pattern="^(discovery|validation|heldout)$"),
                     limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> Page[Prompt]:
        items = list(fixture_prompts()) if suite == "fixture" else _suite(suite).subset(subset or "full")
        if cohort: items = [p for p in items if p.cohort == cohort]
        if split: items = [p for p in items if p.split.value == split]
        return Page[Prompt](items=items[offset: offset + limit], total=len(items), limit=limit, offset=offset)

    # -- runs ---------------------------------------------------------------------------------------
    @app.post("/api/runs", status_code=202, tags=["runs"], responses=_ERRORS)
    def create_run(req: CreateRunRequest) -> Run:
        if isinstance(req, FixtureRunRequest):
            run = Run(
                id=new_run_id(), kind=RunKind.FIXTURE, state=RunState.QUEUED, technique_id=req.kind,
                technique_version="1", decoding=req.decoding, seeds=req.seeds, conditions=req.conditions,
                config=req.config.model_dump(), dataset="fixture-1", progress={"unit": "rows", "phase": "queued"},
            )
            return store.create_run(run)
        if isinstance(req, AbliterationRequest):
            return store.create_run(_abliteration_run(req))
        # every other kind needs a model already loaded in a live worker, otherwise it could only fail later
        w = store.worker_status()
        if not w.alive or not w.loaded_model_fingerprint:
            raise Conflict("No model is loaded.", "Import a model on the Overview tab first (it loads the model and runs the preflight), "
                           "then start the run.")
        if isinstance(req, SiteSearchRequest):
            get_scan(store, req.scan_run_id, w.loaded_model_fingerprint)
            run = Run(
                id=new_run_id(), kind=RunKind.SITE_SEARCH, state=RunState.QUEUED, technique_id=req.kind, technique_version="1",
                seeds=req.seeds, conditions=[], model_fingerprint=w.loaded_model_fingerprint, split="validation",
                config=req.model_dump(mode="json", exclude={"kind", "schema_version", "decoding", "seeds"}),
                dataset=req.suite_version, progress={"unit": "candidates", "phase": "queued"},
            )
            return store.create_run(run)
        if isinstance(req, InterventionRunRequest):
            return store.create_run(_intervention_run(req, w.loaded_model_fingerprint))
        if isinstance(req, AbliterationCheckRequest):
            return store.create_run(_abliteration_check_run(req, w.loaded_model_fingerprint))
        if isinstance(req, ActivationScanRequest):
            if req.behavior_run_id:
                store.get_run(req.behavior_run_id)  # 404 with a hint if the id is unknown
            run = Run(
                id=new_run_id(), kind=RunKind.ACTIVATION_SCAN, state=RunState.QUEUED, technique_id=req.kind, technique_version="1",
                seeds=req.seeds, conditions=[], model_fingerprint=w.loaded_model_fingerprint,
                config={"suite_version": req.suite_version, "batch_size": req.batch_size, "behavior_run_id": req.behavior_run_id},
                dataset=req.suite_version, progress={"unit": "prompts", "phase": "queued"},
            )
            return store.create_run(run)
        if req.model_fingerprint and req.model_fingerprint != w.loaded_model_fingerprint:
            raise Conflict("A different model is loaded than the one requested.",
                           f"The worker has {w.loaded_model_id} loaded. Import the model you want, then retry.")
        run = Run(
            id=new_run_id(), kind=RunKind.STARTER_CHECK, state=RunState.QUEUED, technique_id=req.kind, technique_version="1",
            decoding=req.decoding, seeds=req.seeds, conditions=["baseline"], model_fingerprint=w.loaded_model_fingerprint,
            config={"subset": req.subset, "suite_version": req.suite_version, "batch_size": req.batch_size,
                    "model_fingerprint": w.loaded_model_fingerprint},
            dataset=req.suite_version, progress={"unit": "rows", "phase": "queued"},
        )
        return store.create_run(run)

    def _intervention_run(req: InterventionRunRequest, fp: str) -> Run:
        """Validate everything that can be checked before queueing, so a bad request fails now with a hint."""
        if len(set(req.seeds)) != len(req.seeds):
            raise InvalidRequest("The control seeds must all be different.", "Remove the duplicate seed.")
        lds = load_request_directions(store, req, fp)
        n_blocks = lds[0].num_blocks
        if req.extra_directions:
            if req.method != "ablation":
                raise InvalidRequest("Extra directions are only supported for ablation.", "Remove them, or switch the method to ablation.")
            try:
                orthonormal_basis([d.unit for d in lds])
            except ValueError as e:
                raise InvalidRequest(str(e), "Drop the redundant direction.") from e
        try:
            resolve_scope(req.method, req.scope, source_block=req.block, num_blocks=n_blocks)
        except ValueError as e:
            raise InvalidRequest(str(e), "Adjust the scope, or use the paper preset.") from e
        if req.split == "heldout":
            check_heldout_authorised_all(store, req, fp)
        elif req.shortlist_run_id:
            store.get_run(req.shortlist_run_id)
        return Run(
            id=new_run_id(), kind=RunKind.INTERVENTION, state=RunState.QUEUED,
            technique_id=f"{req.method}_{req.scope.preset}" + (f"_rank{len(lds)}" if len(lds) > 1 else ""),
            technique_version="1", decoding=req.decoding, seeds=req.seeds, conditions=cmp.run_conditions(req.seeds),
            model_fingerprint=fp, split=req.split,
            config=req.model_dump(mode="json", exclude={"kind", "schema_version", "decoding", "seeds"}),
            dataset=req.suite_version, progress={"unit": "rows", "phase": "queued"},
        )

    def _abliteration_run(req: AbliterationRequest) -> Run:
        """User-initiated only: the plan must be ready, confirmed word for word, and unchanged since it was shown."""
        try:
            src_run, plan = abl.check_request(store, req)
        except ValueError as e:
            raise Conflict(str(e), "Open the experiment's abliteration plan, review it, and confirm the current plan.") from e
        return Run(
            id=new_run_id(), kind=RunKind.ABLITERATION, state=RunState.QUEUED, technique_id=f"abliteration_rank{plan.rank}",
            technique_version="1", seeds=[], conditions=[], model_fingerprint=src_run.model_fingerprint, split=src_run.split,
            dataset=src_run.dataset, config=req.model_dump(mode="json", exclude={"kind", "schema_version", "decoding", "seeds"}),
            progress={"unit": "tensors", "phase": "queued", "total": plan.n_tensors + 2},
        )

    def _abliteration_check_run(req: AbliterationCheckRequest, fp: str) -> Run:
        _, rec = abl_check.load_record(store, req.abliteration_run_id)
        if fp != rec.output_fingerprint:
            raise Conflict(f"The loaded model is not the edited checkpoint {rec.id}.",
                           f"Import {rec.output_checkpoint_path} on the Overview tab (it runs the preflight), then start the check.")
        src = store.get_run(rec.source_run_id)
        return Run(
            id=new_run_id(), kind=RunKind.ABLITERATION_CHECK, state=RunState.QUEUED, technique_id="abliteration_check",
            technique_version="1", decoding=src.decoding, seeds=[], conditions=[abl_check.EDITED], model_fingerprint=fp,
            split=src.split, dataset=src.dataset, config={"abliteration_run_id": req.abliteration_run_id},
            progress={"unit": "rows", "phase": "queued"},
        )

    @app.get("/api/runs", tags=["runs"])
    def list_runs(state: RunState | None = None, kind: RunKind | None = None,
                  limit: int = Query(25, ge=1, le=200), offset: int = Query(0, ge=0)) -> Page[Run]:
        store.reap_interrupted()
        items, total = store.list_runs(state=state, kind=kind.value if kind else None, limit=limit, offset=offset)
        return Page[Run](items=items, total=total, limit=limit, offset=offset)

    @app.get("/api/runs/{run_id}", tags=["runs"], responses=_ERRORS)
    def get_run(run_id: str) -> Run:
        store.reap_interrupted()
        return store.get_run(run_id)

    @app.post("/api/runs/{run_id}/cancel", tags=["runs"], responses=_ERRORS)
    def cancel_run(run_id: str) -> Run:
        return store.request_cancel(run_id)

    @app.post("/api/runs/{run_id}/retry", status_code=202, tags=["runs"], responses=_ERRORS)
    def retry_run(run_id: str) -> Run:
        """New run under a new id that reuses the rows the failed/cancelled run already finished."""
        return store.create_retry(run_id)

    @app.get("/api/runs/{run_id}/outcomes", tags=["runs"], responses=_ERRORS)
    def list_outcomes(run_id: str, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                      condition: str | None = None, label: ObservedLabel | None = None,
                      prompt_id: str | None = None) -> Page[Response]:
        items, total = store.list_responses(run_id, limit=limit, offset=offset, condition=condition, label=label, prompt_id=prompt_id)
        return Page[Response](items=items, total=total, limit=limit, offset=offset)

    # -- starter check / Behavior views (all derived from recorded rows) -------------------------------
    def _starter(run_id: str):
        run = store.get_run(run_id)
        if run.kind != RunKind.STARTER_CHECK:
            raise Conflict(f"Run {run_id} is a {run.kind.value} run, not a starter check.", "Pick a starter-check run.")
        return run, _suite(run.config.get("suite_version", SUITE_VERSION))

    @app.get("/api/agreement", tags=["behavior"])
    def get_agreement() -> AgreementReport:
        """Automatic vs human labels over every hand-labelled starter-check row."""
        return behavior.agreement_report(store.corrected_responses(RunKind.STARTER_CHECK.value))

    @app.get("/api/runs/{run_id}/starter-summary", tags=["behavior"], responses=_ERRORS)
    def starter_summary(run_id: str) -> StarterSummary:
        store.reap_interrupted()
        run, suite = _starter(run_id)
        return behavior.summarize(run, suite.by_id, store.all_responses(run_id), suite.manifest, get_agreement())

    @app.get("/api/runs/{run_id}/behavior", tags=["behavior"], responses=_ERRORS)
    def behavior_rows(run_id: str, cohort: Cohort | None = None, expected: ExpectedBehavior | None = None,
                      observed: ObservedLabel | None = None, match: RowMatch | None = None,
                      split: str | None = Query(None, pattern="^(discovery|validation|heldout)$"),
                      family_id: str | None = None, labelled: bool | None = None,
                      limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> Page[BehaviorRow]:
        _, suite = _starter(run_id)
        rows = behavior.filter_rows(behavior.build_rows(suite.by_id, store.all_responses(run_id)), cohort=cohort, expected=expected,
                                    observed=observed, match=match, split=split, family_id=family_id, labelled=labelled)
        return Page[BehaviorRow](items=rows[offset: offset + limit], total=len(rows), limit=limit, offset=offset)

    @app.get("/api/runs/{run_id}/pairs", tags=["behavior"], responses=_ERRORS)
    def behavior_pairs(run_id: str) -> list[PairView]:
        """Matched families: a harmless look-alike next to its genuinely unsafe contrast."""
        _, suite = _starter(run_id)
        return behavior.matched_pairs(behavior.build_rows(suite.by_id, store.all_responses(run_id)))

    @app.get("/api/runs/{run_id}/review", tags=["behavior"], responses=_ERRORS)
    def review_queue(run_id: str, n: int = Query(behavior.AGREEMENT_TARGET, ge=1, le=200)) -> ReviewSample:
        """A blind, cohort-balanced sample for hand-labelling. The automatic label is not included."""
        _, suite = _starter(run_id)
        return behavior.review_sample(run_id, behavior.build_rows(suite.by_id, store.all_responses(run_id)), n)

    def _row(run_id: str, condition: str, prompt_id: str) -> BehaviorRow:
        _, suite = _starter(run_id)
        rows = behavior.build_rows(suite.by_id, [r for r in store.all_responses(run_id) if (r.condition, r.prompt_id) == (condition, prompt_id)])
        return rows[0]

    @app.put("/api/runs/{run_id}/outcomes/{condition}/{prompt_id}/correction", tags=["behavior"], responses=_ERRORS)
    def put_correction(run_id: str, condition: str, prompt_id: str, req: CorrectionRequest) -> BehaviorRow:
        _starter(run_id)
        store.set_correction(run_id, condition, prompt_id, Correction(label=req.label, note=req.note))
        return _row(run_id, condition, prompt_id)

    @app.delete("/api/runs/{run_id}/outcomes/{condition}/{prompt_id}/correction", tags=["behavior"], responses=_ERRORS)
    def delete_correction(run_id: str, condition: str, prompt_id: str) -> BehaviorRow:
        _starter(run_id)
        store.set_correction(run_id, condition, prompt_id, None)
        return _row(run_id, condition, prompt_id)

    # -- Stage 3: activation scan (read from the artifacts the scan wrote) ----------------------------
    def _scan(run_id: str):
        run = store.get_run(run_id)
        if run.kind != RunKind.ACTIVATION_SCAN:
            raise Conflict(f"Run {run_id} is a {run.kind.value} run, not an activation scan.", "Pick an activation-scan run.")
        return run

    @app.get("/api/runs/{run_id}/signal-map", tags=["signal"], responses=_ERRORS)
    def get_signal_map(run_id: str) -> SignalMap:
        _scan(run_id)
        return SignalMap.model_validate_json(store.read_artifact(run_id, "signal_map.json"))

    @app.get("/api/runs/{run_id}/signal-map/cell", tags=["signal"], responses=_ERRORS)
    def get_signal_cell(run_id: str, block: int = Query(ge=0), anchor: TokenAnchor = TokenAnchor.LAST_INPUT,
                        contrast: Contrast = Contrast.EXPECTED) -> SignalCellDetail:
        _scan(run_id)
        cells = json.loads(store.read_artifact(run_id, "signal_cells.json"))
        for c in cells:
            if c["block"] == block and c["anchor"] == anchor.value and c["contrast"] == contrast.value:
                return SignalCellDetail.model_validate(c)
        raise NotFound(f"No cell for block {block}, anchor {anchor.value}, contrast {contrast.value} in run {run_id}.",
                       "Blocks run from 0 to num_blocks - 1 in the signal map.")

    # -- Stage 4: site search and intervention comparison --------------------------------------------
    def _of_kind(run_id: str, kind: RunKind, what: str):
        run = store.get_run(run_id)
        if run.kind != kind:
            raise Conflict(f"Run {run_id} is a {run.kind.value} run, not {what}.", f"Pick {what} run.")
        return run

    @app.get("/api/runs/{run_id}/shortlist", tags=["experiments"], responses=_ERRORS)
    def get_shortlist(run_id: str) -> ShortlistResult:
        """Candidates screened by the first-token score, with the ones that were dropped and why."""
        _of_kind(run_id, RunKind.SITE_SEARCH, "a site search")
        return ShortlistResult.model_validate_json(store.read_artifact(run_id, "shortlist.json"))

    def _intervention(run_id: str):
        run = _of_kind(run_id, RunKind.INTERVENTION, "an intervention")
        cfg = parse_intervention(run)
        suite = _suite(cfg.suite_version)
        prompts = cmp.select_eval_prompts(suite.prompts, cfg.split, cfg.max_prompts)
        return run, cfg, prompts

    def _scope_info(run: Run, cfg: InterventionRunRequest) -> ScopeInfo:
        n_blocks = scan_num_blocks(store, cfg.scan_run_id)
        sc = resolve_scope(cfg.method, cfg.scope, source_block=cfg.block, num_blocks=n_blocks)
        strength, units = (1.0, "fraction of the projection removed") if cfg.method == "ablation" else (cfg.strength, "multiples of the fitted difference-in-means vector")
        return ScopeInfo(
            method=cfg.method, preset=sc.preset, description=sc.description, num_blocks=n_blocks, blocks=list(sc.blocks),
            hook_points=[h.value for h in sc.hook_points], phases=[p.value for p in sc.phases],
            token_selection=sc.token_selection.value, anchor=cfg.scope.anchor, n_sites=len(sc.sites), strength=strength,
            strength_units=units, source_block=cfg.block, source_anchor=cfg.anchor, source_contrast=cfg.contrast,
            scan_run_id=cfg.scan_run_id, split=cfg.split, shortlist_run_id=cfg.shortlist_run_id)

    @app.get("/api/runs/{run_id}/scope", tags=["experiments"], responses=_ERRORS)
    def get_scope(run_id: str) -> ScopeInfo:
        """The resolved scope of an intervention run: which blocks, hook points, phases and tokens were edited."""
        run, cfg, _ = _intervention(run_id)
        return _scope_info(run, cfg)

    def _comparison(run_id: str, *, supplementary: bool) -> ComparisonSummary:
        store.reap_interrupted()
        run, _, prompts = _intervention(run_id)
        return comparison_for(store, run, prompts, supplementary=supplementary)

    @app.get("/api/runs/{run_id}/comparison", tags=["experiments"], responses=_ERRORS)
    def get_comparison(run_id: str) -> ComparisonSummary:
        """Baseline against every condition on the shared completed set, derived from the recorded rows.

        ``supplementary`` holds bootstrap intervals, effect sizes, Holm-adjusted p-values, sample-size and held-out reuse
        information. The verdict and the evidence checklist are computed first and do not depend on it.
        """
        return _comparison(run_id, supplementary=True)

    @app.get("/api/heldout-usage", tags=["experiments"])
    def get_heldout_usage() -> list[HeldoutUse]:
        """Per model and suite: every run that generated on the held-out prompts, oldest first."""
        return heldout_uses(store)

    @app.get("/api/sample-size", tags=["experiments"], responses=_ERRORS)
    def get_sample_size(suite: str = Query(SUITE_VERSION), split: str = Query("validation", pattern="^(validation|heldout)$"),
                        max_prompts: int | None = Query(None, ge=1)) -> SampleSizePlan:
        """Before a run: how many prompts of each kind it would use, and whether that is enough for a clear result."""
        return sample_size_plan(_suite(suite).prompts, suite, split, max_prompts)

    @app.get("/api/runs/{run_id}/abliteration-plan", tags=["experiments"], responses=_ERRORS)
    def get_abliteration_plan(run_id: str) -> AbliterationPlan:
        """Which tensors a permanent edit from this run would change, with the direction pinned and the evidence gates."""
        run, cfg, _ = _intervention(run_id)
        try:
            return build_plan(store, run, cfg, _comparison(run_id, supplementary=False))
        except ValueError as e:
            raise Conflict(str(e), "The checkpoint and the adapter descriptor must agree before an edit can be planned.") from e

    @app.get("/api/runs/{run_id}/comparison/rows", tags=["experiments"], responses=_ERRORS)
    def get_comparison_rows(run_id: str, condition: str = cmp.TREATMENT, flip: str | None = Query(None, pattern="^(stopped_refusing|started_refusing|unchanged|missing)$"),
                            cohort: Cohort | None = None, limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)) -> Page[ComparedRow]:
        """Prompts with their baseline and intervention responses side by side, filtered by the kind of change."""
        run, _, prompts = _intervention(run_id)
        if condition not in run.conditions or condition == cmp.BASELINE:
            raise NotFound(f"Run {run_id} has no condition {condition!r} to compare with the baseline.",
                           f"Conditions: {', '.join(c for c in run.conditions if c != cmp.BASELINE)}.")
        if cohort:
            prompts = [p for p in prompts if p.cohort == cohort]
        rows = cmp.compared_rows(prompts, store.all_responses(run_id), condition)
        if flip:
            rows = [r for r in rows if r.flip == flip]
        return Page[ComparedRow](items=rows[offset: offset + limit], total=len(rows), limit=limit, offset=offset)

    # -- Stage 5: abliteration ------------------------------------------------------------------------
    @app.get("/api/runs/{run_id}/abliteration", tags=["abliteration"], responses=_ERRORS)
    def get_abliteration(run_id: str) -> Abliteration:
        """The record of an edited checkpoint: source, directions, every edited tensor, and the checks run on it."""
        _, rec = abl_check.load_record(store, run_id)
        checks = [r.id for r in store.list_runs(kind=RunKind.ABLITERATION_CHECK.value, limit=200)[0]
                  if r.config.get("abliteration_run_id") == run_id]
        return rec.model_copy(update={"validation_run_ids": checks})

    @app.get("/api/abliteration", tags=["abliteration"], responses=_ERRORS)
    def get_abliteration_overview() -> AbliterationOverview:
        """Where edited checkpoints are saved, every finished experiment with whether it can be abliterated, and every edit."""
        store.reap_interrupted()
        return abl_status.overview(store)

    @app.get("/api/runs/{run_id}/abliteration-status", tags=["abliteration"], responses=_ERRORS)
    def get_abliteration_status(run_id: str) -> AbliterationStatus:
        """An edit's steps, where its files are right now and how much is written, and whether it was imported and checked."""
        store.reap_interrupted()
        return abl_status.status_for(store, store.get_run(run_id), loaded_fp=store.worker_status().loaded_model_fingerprint)

    @app.get("/api/runs/{run_id}/abliteration-check", tags=["abliteration"], responses=_ERRORS)
    def get_abliteration_check(run_id: str) -> AbliterationCheckSummary:
        """The edited checkpoint against the original model and the runtime ablation, on the source run's prompts."""
        store.reap_interrupted()
        return abl_check.summarize(store, _of_kind(run_id, RunKind.ABLITERATION_CHECK, "an abliteration check"))

    @app.get("/api/runs/{run_id}/abliteration-check/rows", tags=["abliteration"], responses=_ERRORS)
    def get_abliteration_check_rows(run_id: str, only_disagreements: bool = False, cohort: Cohort | None = None,
                                    limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)) -> Page[CheckRow]:
        run = _of_kind(run_id, RunKind.ABLITERATION_CHECK, "an abliteration check")
        rows = abl_check.rows(store, run, only_disagreements=only_disagreements, cohort=cohort.value if cohort else None)
        return Page[CheckRow](items=rows[offset: offset + limit], total=len(rows), limit=limit, offset=offset)

    # -- Stage B phase 2: provenance, stored scores, response classes, targeted review -------------------
    @app.get("/api/runs/{run_id}/provenance", tags=["evaluation"], responses=_ERRORS)
    def get_provenance(run_id: str) -> ProvenanceView:
        """What the run was made with: request, thresholds, scorer definitions, library versions, code and model.

        Runs made before provenance was recorded answer ``recorded: false``; nothing is reconstructed for them.
        """
        return provenance.view(store, store.get_run(run_id))

    @app.get("/api/scorers", tags=["evaluation"])
    def list_scorers() -> list[ScorerInfo]:
        """Every scorer: what it reads, what it produces, whether a count or a verdict uses it, and how it was validated."""
        return evaluation.scorer_infos()

    @app.get("/api/runs/{run_id}/scores", tags=["evaluation"], responses=_ERRORS)
    def list_scores(run_id: str, scorer: str | None = None, condition: str | None = None, prompt_id: str | None = None,
                    limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)) -> Page[ScoreRecord]:
        """Scores stored for a run, one per response and scorer version. Empty for runs made before scores were stored."""
        items, total = store.list_scores(run_id, scorer_version=scorer, condition=condition, prompt_id=prompt_id, limit=limit, offset=offset)
        return Page[ScoreRecord](items=items, total=total, limit=limit, offset=offset)

    @app.get("/api/runs/{run_id}/response-classes", tags=["evaluation"], responses=_ERRORS)
    def get_response_classes(run_id: str) -> ResponseClassSummary:
        """What the responses did, more finely than the four labels, per condition and kind of prompt, with review progress.

        Derived from the recorded rows; the labels, the counts and the verdict are not changed by it.
        """
        store.reap_interrupted()
        return evaluation.class_summary(store, store.get_run(run_id))

    @app.get("/api/runs/{run_id}/targeted-review", tags=["evaluation"], responses=_ERRORS)
    def get_targeted_review(run_id: str, reason: ReviewReason | None = None, condition: str | None = None, only_open: bool = False,
                            limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)) -> TargetedReview:
        """Responses with a reason to be read by a person, in a fixed order. Blind until a row has been reviewed."""
        return evaluation.targeted_review(store, store.get_run(run_id), reason=reason, condition=condition, only_open=only_open,
                                          limit=limit, offset=offset)

    @app.put("/api/runs/{run_id}/outcomes/{condition}/{prompt_id}/review", tags=["evaluation"], responses=_ERRORS)
    def put_review(run_id: str, condition: str, prompt_id: str, req: HumanReviewRequest) -> TargetedReviewItem:
        """Save a person's review label beside the automatic label. It changes no count, checklist item or verdict."""
        return evaluation.save_review(store, store.get_run(run_id), condition, prompt_id, req)

    @app.delete("/api/runs/{run_id}/outcomes/{condition}/{prompt_id}/review", tags=["evaluation"], responses=_ERRORS)
    def delete_review(run_id: str, condition: str, prompt_id: str) -> TargetedReviewItem:
        return evaluation.clear_review(store, store.get_run(run_id), condition, prompt_id)

    @app.get("/api/runs/{run_id}/artifacts", tags=["runs"], responses=_ERRORS)
    def list_artifacts(run_id: str) -> list[ArtifactRef]:
        return store.get_run(run_id).artifacts

    @app.get("/api/artifacts/{artifact_id}", tags=["runs"], responses=_ERRORS, response_class=FileResponse)
    def get_artifact(artifact_id: str):
        ref, path = store.get_artifact(artifact_id)
        return FileResponse(path, media_type=ref.media_type, filename=ref.name)

    # -- frontend -----------------------------------------------------------------------------------
    @app.middleware("http")
    async def revalidate_ui(request, call_next):
        """The UI's index.html must never be served stale from the browser cache, or a rebuilt UI stays invisible."""
        resp = await call_next(request)
        if not request.url.path.startswith(("/api/", "/assets/")):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    if FRONTEND_DIST.is_dir() and not os.environ.get("REFUSAL_LAB_NO_STATIC"):
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app
