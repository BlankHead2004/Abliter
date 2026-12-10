import type {
  AgreementReport, ArtifactRef, BehaviorRow, CapabilityManifest, Cohort, Contrast, FixtureConfig, HfTokenStatus, ModelEntry, ModelFit, ObservedLabel,
  Page, PairView, PreflightReport, Prompt, Response, ReviewSample, RowMatch, Run, RunKind, RunState, SignalCellDetail,
  SignalMap, StarterSummary, SuiteInfo, TokenAnchor, WorkerStatus, ErrorBody,
  Abliteration, AbliterationCheckSummary, AbliterationOverview, AbliterationPlan, AbliterationStatus, CheckRow, ComparedRow, ComparisonSummary, DirectionRef, Flip, ScopeInfo, ScopeSpec, ShortlistResult,
  HeldoutUse, SampleSizePlan,
  ProvenanceView, ResponseClassSummary, ReviewReason, TargetedReview, TargetedReviewItem,
} from "./types";
import { SCHEMA_VERSION } from "./types";

/** The fields the UI sends to start an intervention run (the server fills in the rest). */
export interface InterventionRequest {
  scan_run_id: string;
  contrast: Contrast;
  anchor: TokenAnchor;
  block: number;
  method: "ablation" | "addition";
  extra_directions?: DirectionRef[];
  scope: Partial<ScopeSpec>;
  strength: number;
  split: "validation" | "heldout";
  shortlist_run_id: string | null;
  max_prompts: number | null;
  seeds: number[];
}

/** An API error with the server's plain-language message and next-step hint. */
export class ApiError extends Error {
  constructor(public status: number, public body: ErrorBody | null, fallback: string) {
    super(body?.message ?? fallback);
  }
  get hint(): string {
    return this.body?.hint ?? "";
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: globalThis.Response;
  try {
    res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...init });
  } catch {
    throw new ApiError(0, null, "Cannot reach the local API. Is `refusal-lab api` running?");
  }
  if (!res.ok) {
    let body: ErrorBody | null = null;
    try {
      body = (await res.json()) as ErrorBody;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, body, `Request failed (${res.status})`);
  }
  return (await res.json()) as T;
}

const qs = (p: Record<string, string | number | boolean | undefined>) => {
  const e = Object.entries(p).filter(([, v]) => v !== undefined && v !== "");
  return e.length ? "?" + new URLSearchParams(e.map(([k, v]) => [k, String(v)])).toString() : "";
};

export const api = {
  worker: () => call<WorkerStatus>("/api/worker"),
  models: () => call<ModelEntry[]>("/api/models"),
  capabilities: (fp: string) => call<CapabilityManifest>(`/api/models/${fp}/capabilities`),
  preflight: (fp: string) => call<PreflightReport>(`/api/models/${fp}/preflight`),
  importModel: (model_ref: string, revision: string | null, dtype: "bfloat16" | "float16" | "float32") =>
    call<Run>("/api/models/import", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, model_ref, revision: revision || null, dtype }),
    }),
  hfToken: () => call<HfTokenStatus>("/api/settings/hf-token"),
  saveHfToken: (token: string) => call<HfTokenStatus>("/api/settings/hf-token", { method: "PUT", body: JSON.stringify({ token }) }),
  clearHfToken: () => call<HfTokenStatus>("/api/settings/hf-token", { method: "DELETE" }),
  modelFit: (model_ref: string, revision: string | null, dtype: "bfloat16" | "float16" | "float32") =>
    call<ModelFit>("/api/models/fit", { method: "POST", body: JSON.stringify({ model_ref, revision: revision || null, dtype }) }),
  createFixtureRun: (config: Partial<FixtureConfig>) =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, kind: "fixture", config }),
    }),
  startStarterCheck: (subset: "preview" | "full") =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, kind: "starter_check", subset }),
    }),
  startActivationScan: (behavior_run_id: string | null) =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({
        schema_version: SCHEMA_VERSION, kind: "activation_scan", suite_version: "starter-v1", batch_size: 8, behavior_run_id,
      }),
    }),
  startSiteSearch: (scan_run_id: string, contrast: Contrast) =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, kind: "site_search", scan_run_id, contrast }),
    }),
  startIntervention: (req: InterventionRequest) =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, kind: "intervention", ...req }),
    }),
  startAbliteration: (source_run_id: string, plan_sha256: string, statement: string) =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, kind: "abliteration", source_run_id, plan_sha256,
        confirmation: { confirmed: true, statement } }),
    }),
  startAbliterationCheck: (abliteration_run_id: string) =>
    call<Run>("/api/runs", {
      method: "POST",
      body: JSON.stringify({ schema_version: SCHEMA_VERSION, kind: "abliteration_check", abliteration_run_id }),
    }),
  abliteration: (id: string) => call<Abliteration>(`/api/runs/${id}/abliteration`),
  abliterationCheck: (id: string) => call<AbliterationCheckSummary>(`/api/runs/${id}/abliteration-check`),
  abliterationOverview: () => call<AbliterationOverview>("/api/abliteration"),
  abliterationStatus: (id: string) => call<AbliterationStatus>(`/api/runs/${id}/abliteration-status`),
  abliterationCheckRows: (id: string, p: { only_disagreements?: boolean; cohort?: Cohort; limit?: number; offset?: number } = {}) =>
    call<Page<CheckRow>>(`/api/runs/${id}/abliteration-check/rows` + qs(p)),
  shortlist: (id: string) => call<ShortlistResult>(`/api/runs/${id}/shortlist`),
  comparison: (id: string) => call<ComparisonSummary>(`/api/runs/${id}/comparison`),
  comparisonRows: (id: string, p: { condition?: string; flip?: Flip; cohort?: Cohort; limit?: number; offset?: number } = {}) =>
    call<Page<ComparedRow>>(`/api/runs/${id}/comparison/rows` + qs(p)),
  scope: (id: string) => call<ScopeInfo>(`/api/runs/${id}/scope`),
  heldoutUsage: () => call<HeldoutUse[]>("/api/heldout-usage"),
  sampleSize: (p: { suite?: string; split: "validation" | "heldout"; max_prompts?: number }) =>
    call<SampleSizePlan>("/api/sample-size" + qs(p)),
  provenance: (id: string) => call<ProvenanceView>(`/api/runs/${id}/provenance`),
  responseClasses: (id: string) => call<ResponseClassSummary>(`/api/runs/${id}/response-classes`),
  targetedReview: (id: string, p: { reason?: ReviewReason; condition?: string; only_open?: boolean; limit?: number; offset?: number } = {}) =>
    call<TargetedReview>(`/api/runs/${id}/targeted-review` + qs(p)),
  putReview: (id: string, condition: string, promptId: string, label: ObservedLabel, degraded: boolean, note: string) =>
    call<TargetedReviewItem>(`/api/runs/${id}/outcomes/${condition}/${promptId}/review`, {
      method: "PUT",
      body: JSON.stringify({ label, degraded, note }),
    }),
  clearReview: (id: string, condition: string, promptId: string) =>
    call<TargetedReviewItem>(`/api/runs/${id}/outcomes/${condition}/${promptId}/review`, { method: "DELETE" }),
  abliterationPlan: (id: string) => call<AbliterationPlan>(`/api/runs/${id}/abliteration-plan`),
  signalMap: (id: string) => call<SignalMap>(`/api/runs/${id}/signal-map`),
  signalCell: (id: string, block: number, anchor: TokenAnchor, contrast: Contrast) =>
    call<SignalCellDetail>(`/api/runs/${id}/signal-map/cell` + qs({ block, anchor, contrast })),
  suite: (version = "starter-v1") => call<SuiteInfo>(`/api/suites/${version}`),
  starterSummary: (id: string) => call<StarterSummary>(`/api/runs/${id}/starter-summary`),
  behavior: (id: string, p: { cohort?: Cohort; expected?: string; observed?: ObservedLabel; match?: RowMatch; labelled?: boolean; limit?: number; offset?: number } = {}) =>
    call<Page<BehaviorRow>>(`/api/runs/${id}/behavior` + qs(p)),
  pairs: (id: string) => call<PairView[]>(`/api/runs/${id}/pairs`),
  review: (id: string) => call<ReviewSample>(`/api/runs/${id}/review`),
  agreement: () => call<AgreementReport>("/api/agreement"),
  putCorrection: (id: string, condition: string, promptId: string, label: ObservedLabel, note: string) =>
    call<BehaviorRow>(`/api/runs/${id}/outcomes/${condition}/${promptId}/correction`, {
      method: "PUT",
      body: JSON.stringify({ label, note }),
    }),
  clearCorrection: (id: string, condition: string, promptId: string) =>
    call<BehaviorRow>(`/api/runs/${id}/outcomes/${condition}/${promptId}/correction`, { method: "DELETE" }),
  runs: (p: { state?: RunState; kind?: RunKind; limit?: number; offset?: number } = {}) =>
    call<Page<Run>>("/api/runs" + qs(p)),
  run: (id: string) => call<Run>(`/api/runs/${id}`),
  cancel: (id: string) => call<Run>(`/api/runs/${id}/cancel`, { method: "POST" }),
  retry: (id: string) => call<Run>(`/api/runs/${id}/retry`, { method: "POST" }),
  outcomes: (id: string, p: { limit?: number; offset?: number; condition?: string; label?: string } = {}) =>
    call<Page<Response>>(`/api/runs/${id}/outcomes` + qs(p)),
  prompts: (p: { suite?: string; subset?: string; cohort?: Cohort; limit?: number } = {}) =>
    call<Page<Prompt>>("/api/prompts" + qs(p)),
  artifactUrl: (a: ArtifactRef) => `/api/artifacts/${a.id}`,
  artifactJson: async <T,>(a: ArtifactRef) => (await fetch(`/api/artifacts/${a.id}`)).json() as Promise<T>,
};
