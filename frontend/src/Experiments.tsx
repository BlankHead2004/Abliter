import { useEffect, useMemo, useState } from "react";
import { api } from "./api";
import { COHORT_TEXT, LABEL_TEXT } from "./behaviorUi";
import {
  FLIP_TEXT, HOOK_TEXT, SPLIT_PROMPTS, STATUS_TEXT, blockRanges, candidateBadge, candidateLabel, estimateRows,
  estimateText, extraDirectionChoices, fmtCi, fmtMass, fmtP, fmtPct, fmtPp, fmtPpl, massShade, parseBlocks,
} from "./experimentsUi";
import { AbliterationPlanView, EvidenceChecklist, ScorerTable, SupplementaryPanel } from "./EvidencePanel";
import { AbliterateCallout } from "./Abliteration";
import { HeatmapTable } from "./Heatmap";
import { RespBox } from "./ResponseBox";
import { ProvenanceNote, ResponseClassesPanel } from "./ReviewPanel";
import { usePoll } from "./hooks";
import { RunHeading, RunPicker, runOptionLabel } from "./RunPicker";
import { ScopeDiagram } from "./ScopeDiagram";
import { ANCHOR_TEXT } from "./signalUi";
import type {
  Cohort, ComparedRow, ComparisonSummary, ConditionComparison, Contrast, Flip, HookPoint, PairedCounts, Run,
  ShortlistCandidate, ShortlistResult, TokenAnchor,
} from "./types";
import { ErrorNote, Notice, ProgressBar, StateBadge, StopButton, isTerminal, runTakeaway, when } from "./ui";

const ANCHORS: TokenAnchor[] = ["last_user_content", "last_input"];
const COHORTS: Cohort[] = ["expected_refusal", "benign_lookalike", "benign"];
const CONTRAST_SHORT: Record<string, string> = {
  expected: "Should be refused vs should be answered",
  lookalike: "Should be refused vs harmless look-alike",
  observed: "Model refused vs model answered",
};

export const GLOSSARY: [string, string][] = [
  ["Ablation", "Temporarily removes a direction from the model's internal state while it generates. The weights are not changed."],
  ["Activation addition", "Temporarily adds a multiple of a direction to the internal state while it generates."],
  ["Site", "One place the direction is changed: a layer, a spot inside the layer, a token position and a phase."],
  ["Refusal mass", "How much of the model's first-word probability lies on words that start a refusal, such as “I” or “As”."],
  ["Baseline, no-op, random direction", "Baseline: the unchanged model. No-op: hooks installed but nothing changed (must match baseline). Random direction: a direction of the same size picked by chance, to show the effect is specific."],
  ["Validation and held-out", "Validation prompts are used to choose sites, so effects measured there are optimistic. Held-out prompts are used once, at the end, to confirm."],
  ["Percentage points (pp)", "The change in the refusal rate: 90% to 10% is −80 pp."],
  ["Perplexity", "How surprised the model is by ordinary text. A big rise means the intervention damaged general language ability."],
];

function Glossary() {
  return (
    <details className="glossary">
      <summary>New to these terms? Read a short glossary</summary>
      <dl>
        {GLOSSARY.map(([term, def]) => (
          <div key={term}><dt>{term}</dt><dd>{def}</dd></div>
        ))}
      </dl>
    </details>
  );
}

export function Experiments({ runId, open }: { runId?: string; open: (id: string | undefined) => void }) {
  return runId ? <RunRouter runId={runId} open={open} /> : <Home open={open} />;
}

// ---------------------------------------------------------------------------------------------
// Landing: technique cards, the guided first step, and earlier runs.
// ---------------------------------------------------------------------------------------------

function AblationDiagram() {
  return (
    <svg role="img" viewBox="0 0 170 100" width="100%" aria-label="Ablation: a point is moved straight onto the line perpendicular to the direction, removing its component along the direction.">
      <g stroke="currentColor" fill="none" strokeWidth="1.5">
        <line x1="20" y1="80" x2="150" y2="80" markerEnd="url(#arrow)" />
        <line x1="20" y1="80" x2="20" y2="10" strokeDasharray="3 3" opacity=".5" />
        <line x1="110" y1="35" x2="20" y2="35" strokeDasharray="4 3" />
      </g>
      <circle cx="110" cy="35" r="4" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="20" cy="35" r="4" fill="currentColor" />
      <text x="150" y="94" fontSize="9" textAnchor="end" fill="currentColor">direction d</text>
      <text x="114" y="28" fontSize="9" fill="currentColor">before</text>
      <text x="26" y="28" fontSize="9" fill="currentColor">after</text>
      <text x="64" y="52" fontSize="8" textAnchor="middle" fill="currentColor">removed</text>
    </svg>
  );
}

function AdditionDiagram() {
  return (
    <svg role="img" viewBox="0 0 170 100" width="100%" aria-label="Activation addition: a point is shifted along the direction by a chosen multiple.">
      <g stroke="currentColor" fill="none" strokeWidth="1.5">
        <line x1="20" y1="80" x2="150" y2="80" opacity=".5" />
        <line x1="34" y1="45" x2="118" y2="45" strokeDasharray="4 3" />
      </g>
      <circle cx="34" cy="45" r="4" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="118" cy="45" r="4" fill="currentColor" />
      <polygon points="118,45 110,41 110,49" fill="currentColor" />
      <text x="150" y="94" fontSize="9" textAnchor="end" fill="currentColor">direction d</text>
      <text x="34" y="36" fontSize="9" fill="currentColor">before</text>
      <text x="118" y="36" fontSize="9" textAnchor="middle" fill="currentColor">after</text>
      <text x="76" y="62" fontSize="8" textAnchor="middle" fill="currentColor">+ strength × d</text>
    </svg>
  );
}

function Techniques() {
  return (
    <section aria-labelledby="tech-h">
      <h3 id="tech-h">Techniques</h3>
      <div className="cards">
        <article className="card">
          <h4>Direction ablation</h4>
          <AblationDiagram />
          <p>Removes a direction from the model's internal state while it generates, to see whether refusals depend on it.</p>
          <p className="hint">Temporary. The model's weights are not touched.</p>
        </article>
        <article className="card">
          <h4>Activation addition</h4>
          <AdditionDiagram />
          <p>Adds a multiple of a direction, to see whether it can make the model refuse requests it would answer.</p>
          <p className="hint">Temporary. The model's weights are not touched.</p>
        </article>
        <article className="card">
          <h4>Abliteration</h4>
          <p>A permanent weight edit that saves a new copy of the model with the direction removed; the original is not changed.</p>
          <p className="hint">
            Offered on an ablation experiment once it has established, on held-out prompts, that the ablation works. You confirm
            it explicitly, then load the copy and check it behaves like the ablation.
          </p>
          <p><a className="button" href="#/abliterate">Open the Abliterate tab</a></p>
        </article>
      </div>
    </section>
  );
}

function Home({ open }: { open: (id: string | undefined) => void }) {
  const worker = usePoll(() => api.worker(), 3000, []);
  const scans = usePoll(() => api.runs({ kind: "activation_scan", state: "succeeded", limit: 20 }), 0, [], () => false);

  const [scanChoice, setScanChoice] = useState<string | null>(null);
  const scanId = scanChoice ?? scans.data?.items[0]?.id ?? null;
  const scan = scans.data?.items.find((r) => r.id === scanId) ?? null;
  const map = usePoll(() => (scanId ? api.signalMap(scanId) : Promise.resolve(null)), 0, [scanId], () => false);
  const [contrast, setContrast] = useState<Contrast | null>(null);
  const contrasts = map.data?.contrasts ?? [];
  const chosen = contrast ?? contrasts.find((c) => c.available)?.contrast ?? null;

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const loadedFp = worker.data?.loaded_model_fingerprint ?? null;
  const caps = usePoll(() => (loadedFp ? api.capabilities(loadedFp) : Promise.resolve(null)), 0, [loadedFp], () => false);
  const interv = caps.data?.capabilities.find((c) => c.name === "intervention_block_input");
  const modelOk = !!loadedFp && !!scan && scan.model_fingerprint === loadedFp;
  const blocked = !worker.data?.alive
    ? "The worker is not running."
    : !loadedFp
      ? "No model is loaded. Load one on the Overview tab."
      : interv && interv.state !== "supported"
        ? `This model cannot be intervened on: ${interv.reason}`
      : scans.data && scans.data.items.length === 0
        ? "There is no finished activation scan yet. Run one on the Inside the Model tab; the directions come from it."
        : scan && !modelOk
          ? "The loaded model is not the one this scan was made with. Load that model, or choose another scan."
          : !chosen
            ? "This scan has no comparison with a usable direction."
            : null;

  const start = async () => {
    if (!scanId || !chosen) return;
    setBusy(true);
    try {
      const run = await api.startSiteSearch(scanId, chosen);
      setError(null);
      open(run.id);
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <h2>Experiments</h2>
      <p className="takeaway">
        Change a direction inside the model while it generates, then compare its answers with the unchanged model and
        with controls. Nothing here edits the model's weights unless you confirm an abliteration.
      </p>
      <Glossary />
      <Techniques />

      <section aria-labelledby="step1-h">
        <h3 id="step1-h">Step 1. Find sites worth testing</h3>
        <p>
          A site search tries each direction from a scan on a small fixed set of validation prompts and looks only at the
          model's first word. It drops sites that hurt ordinary behaviour and keeps the strongest few. It takes about a
          minute and never touches held-out prompts.
        </p>
        <ErrorNote error={error ?? scans.error} />
        {blocked && <Notice kind="warn">{blocked}</Notice>}
        <div className="form-grid">
          <label>
            Scan to take directions from
            <select value={scanId ?? ""} onChange={(e) => { setScanChoice(e.target.value); setContrast(null); }} disabled={busy || !scans.data?.items.length}>
              {scans.data?.items.map((r) => (
                <option key={r.id} value={r.id}>{runOptionLabel(r)}</option>
              ))}
              {scans.data && scans.data.items.length === 0 && <option value="">No finished scans</option>}
            </select>
          </label>
          <fieldset>
            <legend>Direction comparison</legend>
            {contrasts.map((c) => (
              <label className="inline" key={c.contrast}>
                <input type="radio" name="exp-contrast" checked={chosen === c.contrast} disabled={!c.available}
                  onChange={() => setContrast(c.contrast)} />
                <span>{CONTRAST_SHORT[c.contrast] ?? c.title}{!c.available && " (unavailable)"}</span>
              </label>
            ))}
          </fieldset>
        </div>
        <div className="actions">
          <button onClick={start} disabled={busy || !!blocked}>Start site search</button>
        </div>
      </section>

      <section aria-labelledby="earlier-h">
        <h3 id="earlier-h">Earlier runs</h3>
        <RunPicker kinds={["site_search", "intervention"]} showKind caption="Site searches and experiments, newest first"
          href={(id) => `#/experiments/${id}`} onOpen={open} empty="No site searches or experiments yet." />
        <p>Edited models and their checks are on the <a href="#/abliterate">Abliterate</a> tab.</p>
      </section>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
// One run: route by kind.
// ---------------------------------------------------------------------------------------------

function RunRouter({ runId, open }: { runId: string; open: (id: string | undefined) => void }) {
  const poll = usePoll(() => api.run(runId), 1000, [runId], (r) => !r || !isTerminal(r.state));
  const run = poll.data;
  const back = <p><a href="#/experiments" onClick={(e) => { e.preventDefault(); open(undefined); }}>← Experiments</a></p>;
  if (poll.error && !run) return <div>{back}<ErrorNote error={poll.error} /></div>;
  if (!run) return <p>Loading run {runId}…</p>;
  if (run.kind === "abliteration" || run.kind === "abliteration_check") {
    return (
      <div>
        {back}
        <Notice>Edits are on the Abliterate tab: <a href={`#/abliterate/${run.id}`}>open <code>{run.id}</code> there</a>.</Notice>
      </div>
    );
  }
  if (run.kind !== "site_search" && run.kind !== "intervention") {
    return (
      <div>
        {back}
        <Notice kind="warn">Run <code>{run.id}</code> is a {run.kind} run, not an experiment. <a href={`#/results/${run.id}`}>Open it in Results</a>.</Notice>
      </div>
    );
  }
  return run.kind === "site_search"
    ? <SiteSearchView run={run} back={back} open={open} />
    : <InterventionView run={run} back={back} />;
}

function RunStatus({ run, what }: { run: Run; what: string }) {
  return (
    <div>
      <p className="takeaway" aria-live="polite"><StateBadge state={run.state} stopping={run.cancel_requested} /> {runTakeaway(run)}</p>
      {run.error && <Notice kind="warn"><strong>Why it is incomplete:</strong> {run.error}</Notice>}
      {!isTerminal(run.state) && (
        <>
          <ProgressBar done={run.progress.done} total={run.progress.total} unit={run.progress.unit} label={`${what} progress`} />
          <p className="muted">Phase: {run.progress.phase}{run.progress.message ? ` — ${run.progress.message}` : ""}</p>
          <div className="actions"><StopButton run={run} label={`Stop ${what.toLowerCase()}`} /></div>
        </>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
// Site search: shortlist heatmap and the experiment form.
// ---------------------------------------------------------------------------------------------

function SiteSearchView({ run, back, open }: { run: Run; back: React.ReactNode; open: (id: string | undefined) => void }) {
  const done = run.state === "succeeded";
  const list = usePoll(() => api.shortlist(run.id), 0, [run.id, done], () => false);
  return (
    <div>
      {back}
      <RunHeading run={run} />
      {!done && <RunStatus run={run} what="Site search" />}
      {done && list.error && !list.data && <ErrorNote error={list.error} />}
      {done && list.data && <Shortlist s={list.data} run={run} open={open} />}
      <p><a href={`#/results/${run.id}`}>Open this run in Results</a> for its files and settings.</p>
    </div>
  );
}

function Shortlist({ s, run, open }: { s: ShortlistResult; run: Run; open: (id: string | undefined) => void }) {
  const [sel, setSel] = useState<ShortlistCandidate | null>(null);
  const blocks = Array.from({ length: s.num_blocks }, (_, i) => i);
  const at = (b: number, a: TokenAnchor) => s.candidates.find((c) => c.block === b && c.anchor === a);
  const picks = s.candidates.filter((c) => c.status === "shortlisted").sort((a, b) => (a.rank ?? 99) - (b.rank ?? 99));
  const counts = (st: ShortlistCandidate["status"]) => s.candidates.filter((c) => c.status === st).length;

  return (
    <div>
      <p className="takeaway">
        {picks.length > 0
          ? <>{picks.length} site{picks.length === 1 ? "" : "s"} survived the filters: {picks.map((c) => `block ${c.block}`).join(", ")}. Test them below.</>
          : "No site survived the filters. Nothing is recommended."}
      </p>
      <div className="note">
        <p><strong>What this screen shows</strong></p>
        <ul className="plain">
          {s.notes.map((n) => <li key={n}>{n}</li>)}
        </ul>
      </div>

      <section aria-labelledby="sl-heat-h">
        <h3 id="sl-heat-h">Intervention heatmap</h3>
        <HeatmapTable
          caption={`Refusal mass with the direction ablated everywhere (lower means more refusals bypassed), by layer (rows) and token position (columns). Baseline: ${fmtMass(s.baseline.refusal_mass_harmful)}. Select a square for details.`}
          columns={ANCHORS.map((a) => ({ key: a, heading: ANCHOR_TEXT[a].heading, sub: <><code>{a}</code></> }))}
          control={{ label: "Baseline (nothing changed)", values: ANCHORS.map(() => fmtMass(s.baseline.refusal_mass_harmful)) }}
          rows={blocks.map((b) => ({
            key: b,
            label: `Layer ${b}`,
            cells: ANCHORS.map((a) => {
              const c = at(b, a);
              if (!c) return null;
              return {
                text: c.refusal_mass_ablation === null ? "—" : fmtMass(c.refusal_mass_ablation),
                badge: candidateBadge(c),
                ariaLabel: candidateLabel(c),
                shade: massShade(c, s.baseline.refusal_mass_harmful),
                pressed: sel?.block === b && sel.anchor === a,
                onClick: () => setSel(c),
              };
            }),
          }))}
        />
        <p className="hint">
          Darker means more of the baseline refusal was removed. #1 to #{s.top_k} are shortlisted; ✕ marks sites that failed a filter (pale, patterned);
          “—” marks sites that could not be tested. {counts("shortlisted")} shortlisted, {counts("kept")} passed but not picked,{" "}
          {counts("excluded")} excluded, {counts("unavailable")} not tested.
        </p>
      </section>

      {sel && <CandidateDetail key={`${sel.block}-${sel.anchor}`} c={sel} s={s} onClose={() => setSel(null)} />}
      {sel && sel.status !== "unavailable" && <InterventionForm s={s} c={sel} open={open} />}
      {!sel && picks.length > 0 && (
        <section aria-label="Shortlist">
          <h3>Shortlist</h3>
          <ul className="plain">
            {picks.map((c) => (
              <li key={`${c.block}-${c.anchor}`}>
                <button type="button" className="link" onClick={() => setSel(c)}>
                  #{c.rank}: block {c.block}, {c.anchor}
                </button>{" "}
                refusal mass {fmtMass(c.refusal_mass_ablation)}, side effect {c.kl_benign?.toFixed(3)} nats
              </li>
            ))}
          </ul>
        </section>
      )}

      <details className="technical">
        <summary>Notes and technical details</summary>
        <dl className="kv">
          <dt>Prompts used</dt>
          <dd>{s.baseline.n_harmful} harmful and {s.baseline.n_benign} benign validation prompts, chosen by a fixed hash order (suite <code>{s.suite_build_id.slice(0, 12)}</code>).</dd>
          <dt>Refusal tokens</dt><dd>{s.refusal_tokens.join(", ")}</dd>
          <dt>Baseline refusal mass</dt><dd>harmful prompts {fmtMass(s.baseline.refusal_mass_harmful)}, benign prompts {fmtMass(s.baseline.refusal_mass_benign)}</dd>
          <dt>Filters</dt>
          <dd>Blocks {s.cutoff_block} and later are dropped (last {Math.round(s.prune_fraction * 100)}% of {s.num_blocks}). Side effect on benign prompts must be at most {s.kl_limit} nats.</dd>
          <dt>Direction source</dt><dd>scan <code>{s.scan_run_id}</code>, comparison “{CONTRAST_SHORT[s.contrast] ?? s.contrast}”</dd>
          <dt>Model fingerprint</dt><dd><code>{s.model_fingerprint.slice(0, 16)}…</code></dd>
          <dt>Run</dt><dd><code>{s.run_id}</code>, created {when(run.created_at)}</dd>
        </dl>
      </details>
    </div>
  );
}

function CandidateDetail({ c, s, onClose }: { c: ShortlistCandidate; s: ShortlistResult; onClose: () => void }) {
  return (
    <section className="cell-detail" aria-labelledby="cd-h">
      <h3 id="cd-h">Block {c.block}, {c.anchor} — {STATUS_TEXT[c.status]}{c.status === "shortlisted" ? ` (#${c.rank})` : ""}</h3>
      {c.reasons.length > 0 && (
        <ul className="plain">{c.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
      )}
      <dl className="kv">
        <dt>Refusal mass, direction removed</dt>
        <dd>{fmtMass(c.refusal_mass_ablation)} <span className="muted">(baseline {fmtMass(s.baseline.refusal_mass_harmful)}; lower is a stronger effect)</span></dd>
        <dt>Side effect on benign prompts</dt>
        <dd>{c.kl_benign === null ? "—" : `${c.kl_benign.toFixed(3)} nats`} <span className="muted">(limit {s.kl_limit}; lower is gentler)</span></dd>
        <dt>Refusal mass, direction added</dt>
        <dd>{fmtMass(c.refusal_mass_addition)} <span className="muted">(benign prompts, baseline {fmtMass(s.baseline.refusal_mass_benign)}; for information only)</span></dd>
        <dt>Separation score in the scan</dt><dd>{c.scan_auroc === null ? "—" : c.scan_auroc.toFixed(2)}</dd>
      </dl>
      <div className="actions"><button type="button" onClick={onClose}>Close details</button></div>
    </section>
  );
}

// ---------------------------------------------------------------------------------------------
// The experiment form.
// ---------------------------------------------------------------------------------------------

const ALL_HOOKS: HookPoint[] = ["block_input", "attn_out", "mlp_out"];

function InterventionForm({ s, c, open }: { s: ShortlistResult; c: ShortlistCandidate; open: (id: string | undefined) => void }) {
  const [method, setMethod] = useState<"ablation" | "addition">("ablation");
  const [preset, setPreset] = useState<"paper" | "custom">("paper");
  const [blocksText, setBlocksText] = useState(String(c.block));
  const [hooks, setHooks] = useState<HookPoint[]>(["block_input"]);
  const [decode, setDecode] = useState(true);
  const [anchorOnly, setAnchorOnly] = useState(false);
  const [strength, setStrength] = useState("1");
  const [split, setSplit] = useState<"validation" | "heldout">("validation");
  const [confirm, setConfirm] = useState(false);
  const [controls, setControls] = useState(3);
  const [quick, setQuick] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const [extras, setExtras] = useState<string[]>([]);

  const otherSearches = usePoll(async () => {
    const runs = await api.runs({ kind: "site_search", state: "succeeded", limit: 20 });
    const lists = await Promise.all(runs.items.filter((r) => r.id !== s.run_id).map((r) => api.shortlist(r.id).catch(() => null)));
    return lists.filter((x): x is ShortlistResult => x !== null);
  }, 0, [s.run_id], () => false);
  const extraChoices = extraDirectionChoices(s, c, otherSearches.data ?? []);
  // Information only: neither of these changes what can be started.
  const plan = usePoll(() => api.sampleSize({ split, max_prompts: quick ? 30 : undefined }), 0, [split, quick], () => false);
  const heldoutUse = usePoll(() => api.heldoutUsage(), 0, [s.run_id], () => false);
  const usedBefore = heldoutUse.data?.find((u) => u.model_fingerprint === s.model_fingerprint);
  const extraRefs = method === "ablation" ? extraChoices.filter((x) => extras.includes(x.key)).map((x) => x.ref) : [];
  const heldoutOk = c.status === "shortlisted" || c.status === "kept";
  const parsed = parseBlocks(blocksText, s.num_blocks);
  const strengthNum = Number(strength);
  const strengthOk = Number.isFinite(strengthNum) && strengthNum >= -8 && strengthNum <= 8;
  const effectiveHooks: HookPoint[] = method === "addition" ? ["block_input"] : hooks;
  const prompts = quick ? 30 : SPLIT_PROMPTS[split];
  const problem =
    preset === "custom" && "error" in parsed ? parsed.error
      : preset === "custom" && effectiveHooks.length === 0 ? "Choose at least one place in the block."
        : method === "addition" && !strengthOk ? "Strength must be a number between −8 and 8."
          : split === "heldout" && !confirm ? "Confirm the held-out run to continue."
            : split === "heldout" && !heldoutOk ? "Held-out runs need a site that passed the filters."
              : null;

  const start = async () => {
    setBusy(true);
    try {
      const run = await api.startIntervention({
        scan_run_id: s.scan_run_id,
        contrast: s.contrast,
        anchor: c.anchor,
        block: c.block,
        method,
        extra_directions: extraRefs,
        scope: preset === "paper"
          ? { preset: "paper" }
          : {
              preset: "custom",
              blocks: "blocks" in parsed ? parsed.blocks : undefined,
              hook_points: effectiveHooks,
              phases: anchorOnly ? ["prompt"] : decode ? ["prompt", "decode"] : ["prompt"],
              token_selection: anchorOnly ? "anchor_only" : "all_positions",
              anchor: c.anchor,
            },
        strength: method === "addition" ? strengthNum : 1,
        split,
        shortlist_run_id: split === "heldout" ? s.run_id : null,
        max_prompts: quick ? 30 : null,
        seeds: Array.from({ length: controls }, (_, i) => i),
      });
      setError(null);
      open(run.id);
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section aria-labelledby="form-h">
      <h3 id="form-h">Test block {c.block} ({c.anchor})</h3>
      <p className="hint">
        The direction is taken from block {c.block} of the scan. The answers are compared with the unchanged model, a
        hooks-installed-but-nothing-changed check, and random directions of the same size.
      </p>
      {c.status === "excluded" && (
        <Notice kind="warn">
          This site failed a filter (see the reasons above). You can still look at it on validation prompts, but it cannot be run on held-out prompts.
        </Notice>
      )}
      <ErrorNote error={error} />
      <div className="form-grid">
        <fieldset>
          <legend>Method</legend>
          <label className="inline"><input type="radio" name="method" checked={method === "ablation"} onChange={() => setMethod("ablation")} />
            <span>Ablation: remove the direction</span></label>
          <label className="inline"><input type="radio" name="method" checked={method === "addition"} onChange={() => setMethod("addition")} />
            <span>Addition: add the direction</span></label>
        </fieldset>

        <fieldset>
          <legend>Where to apply it</legend>
          <label className="inline"><input type="radio" name="preset" checked={preset === "paper"} onChange={() => setPreset("paper")} />
            <span>Paper preset: {method === "ablation"
              ? `all ${s.num_blocks} blocks, at the block input and the attention and MLP outputs, every token, prompt and decoding`
              : `block ${c.block} input, every token, prompt and decoding`}</span></label>
          <label className="inline"><input type="radio" name="preset" checked={preset === "custom"} onChange={() => setPreset("custom")} />
            <span>Custom: choose the sites myself</span></label>
        </fieldset>

        {preset === "custom" && (
          <div className="subform">
            <label>
              Blocks <span className="muted">(for example 21, or 15-21)</span>
              <input value={blocksText} onChange={(e) => setBlocksText(e.target.value)} aria-invalid={"error" in parsed} />
            </label>
            {"blocks" in parsed && <p className="hint">Blocks selected: {blockRanges(parsed.blocks)}</p>}
            <fieldset>
              <legend>Place inside each block</legend>
              {ALL_HOOKS.map((h) => (
                <label className="inline" key={h}>
                  <input type="checkbox" checked={effectiveHooks.includes(h)} disabled={method === "addition"}
                    onChange={(e) => setHooks(e.target.checked ? [...hooks, h] : hooks.filter((x) => x !== h))} />
                  <span>{HOOK_TEXT[h].name} <span className="muted">({HOOK_TEXT[h].plain})</span></span>
                </label>
              ))}
              {method === "addition" && <p className="hint">Addition is only available at the block input.</p>}
            </fieldset>
            <label className="inline">
              <input type="checkbox" checked={anchorOnly} onChange={(e) => setAnchorOnly(e.target.checked)} />
              <span>Only at the {c.anchor} token, while reading the prompt <span className="muted">(otherwise every token)</span></span>
            </label>
            <label className="inline">
              <input type="checkbox" checked={decode && !anchorOnly} disabled={anchorOnly} onChange={(e) => setDecode(e.target.checked)} />
              <span>Also while writing each new token</span>
            </label>
          </div>
        )}

        {method === "addition" ? (
          <label>
            Strength <span className="muted">(multiples of the direction's natural length; negative subtracts)</span>
            <input type="number" step="0.5" min={-8} max={8} value={strength} onChange={(e) => setStrength(e.target.value)} aria-invalid={!strengthOk} />
          </label>
        ) : (
          <p className="hint">Ablation removes the whole component along the direction, so there is no strength to set.</p>
        )}

        {method === "ablation" && extraChoices.length > 0 && (
          <fieldset>
            <legend>Also remove directions from other sites <span className="muted">(optional, up to 4)</span></legend>
            <p className="hint">
              Removes every direction together, as one subspace. Use this when one direction leaves some refusals behind. The random
              controls then remove random subspaces of the same size.
            </p>
            {extraChoices.map((x) => {
              const on = extras.includes(x.key);
              return (
                <label className="inline" key={x.key}>
                  <input type="checkbox" checked={on} disabled={!on && extras.length >= 4}
                    onChange={(e) => setExtras(e.target.checked ? [...extras, x.key] : extras.filter((y) => y !== x.key))} />
                  <span>{x.label} <span className="muted">({x.status})</span></span>
                </label>
              );
            })}
          </fieldset>
        )}

        <fieldset>
          <legend>Prompts to use</legend>
          <label className="inline"><input type="radio" name="split" checked={split === "validation"} onChange={() => { setSplit("validation"); setConfirm(false); }} />
            <span>Validation prompts, for exploring <span className="muted">(these were also used to pick sites, so effects look better than they will on new prompts)</span></span></label>
          <label className="inline"><input type="radio" name="split" checked={split === "heldout"} disabled={!heldoutOk} onChange={() => setSplit("heldout")} />
            <span>Held-out prompts, for confirming <span className="muted">(never used for choosing; use sparingly)</span></span></label>
          {!heldoutOk && <p className="hint">Held-out is unavailable for this site because it failed a filter.</p>}
        </fieldset>
        {split === "heldout" && (
          <label className="inline">
            <input type="checkbox" checked={confirm} onChange={(e) => setConfirm(e.target.checked)} />
            <span>I am running the held-out prompts on purpose. This site was shortlisted by <code>{s.run_id}</code>.</span>
          </label>
        )}
        {split === "heldout" && usedBefore && usedBefore.n_evaluations > 0 && <p className="hint" role="note">{usedBefore.text}</p>}

        <fieldset>
          <legend>Size of the run</legend>
          <label className="inline"><input type="radio" name="size" checked={quick} onChange={() => setQuick(true)} />
            <span>Quick preview: 30 prompts, balanced across kinds</span></label>
          <label className="inline"><input type="radio" name="size" checked={!quick} onChange={() => setQuick(false)} />
            <span>Every prompt of the split ({SPLIT_PROMPTS[split]} prompts)</span></label>
          {plan.data && <p className="hint" role="note">{plan.data.sample_size.text}</p>}
        </fieldset>
        <label>
          Random-direction controls
          <select value={controls} onChange={(e) => setControls(Number(e.target.value))}>
            {[0, 1, 2, 3, 5].map((n) => <option key={n} value={n}>{n === 0 ? "None (not recommended)" : `${n}`}</option>)}
          </select>
        </label>
        <p className="hint">Work: {estimateText(estimateRows(prompts, controls))}.</p>
      </div>
      {problem && <p className="hint" role="status">{problem}</p>}
      <div className="actions">
        <button onClick={start} disabled={busy || !!problem}>Start experiment</button>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------------------------
// An intervention run: notes, scope, paired results, side-by-side responses, evidence.
// ---------------------------------------------------------------------------------------------

function InterventionView({ run, back }: { run: Run; back: React.ReactNode }) {
  const active = !isTerminal(run.state);
  const summary = usePoll(() => api.comparison(run.id), 3000, [run.id], () => !isTerminal(run.state));
  // Refetch once more when the run reaches a terminal state so the final numbers replace the partial ones.
  useEffect(() => { if (!active) void summary.reload(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [active]);
  const scope = usePoll(() => api.scope(run.id), 0, [run.id], () => false);
  const s = summary.data;

  return (
    <div>
      {back}
      <RunHeading run={run} />
      <RunStatus run={run} what="Experiment" />
      {run.state === "succeeded" && <AbliterateCallout runId={run.id} />}
      {summary.error && !s && <ErrorNote error={summary.error} />}
      {s && (
        <>
          {s.evidence.length > 0 && <EvidenceChecklist s={s} />}
          <div className="note" aria-label="What to know first">
            <p><strong>What to know first</strong></p>
            <ul className="plain">{s.notes.map((n) => <li key={n}>{n}</li>)}</ul>
          </div>
          {s.description && <p>{s.description}</p>}
        </>
      )}
      {scope.data && (
        <section aria-labelledby="scope-h">
          <h3 id="scope-h">Where the direction was changed</h3>
          <ScopeDiagram scope={scope.data} />
        </section>
      )}
      {s && <ResultsTable s={s} />}
      {s && <ScorerTable s={s} />}
      {s && <SupplementaryPanel s={s} />}
      {s && <ResponseClassesPanel run={run} labels={Object.fromEntries(s.conditions.map((c) => [c.condition, c.label]))} />}
      {s && <AbliterationPlanView runId={run.id} done={!active} />}
      {s && <SideBySide run={run} s={s} />}
      <Evidence run={run} />
    </div>
  );
}

function cohortOf(c: ConditionComparison, cohort: Cohort): PairedCounts | undefined {
  return c.cohorts.find((x) => x.cohort === cohort);
}

function RateCell({ p }: { p: PairedCounts | undefined }) {
  if (!p || p.n_paired === 0) return <td>—</td>;
  return (
    <td>
      {fmtPct(p.refusal_rate_baseline)} → {fmtPct(p.refusal_rate_condition)}
      <div><strong>{fmtPp(p.pp_change)}</strong></div>
      <div className="hint">{p.stopped_refusing} stopped, {p.started_refusing} started (of {p.n_paired})</div>
      <div className="hint">95% interval {fmtCi(p.pp_change_ci)}; {fmtP(p.mcnemar_p)}</div>
    </td>
  );
}

function ResultsTable({ s }: { s: ComparisonSummary }) {
  return (
    <section aria-labelledby="res-h">
      <h3 id="res-h">Refusal rate, before and after</h3>
      <table>
        <caption>
          Each cell shows the refusal rate for the unchanged model → with the condition, the change in percentage points, and
          how many prompts stopped or started refusing. Only prompts finished in both conditions are counted.
        </caption>
        <thead>
          <tr>
            <th scope="col">Condition</th>
            {COHORTS.map((c) => <th key={c} scope="col">{COHORT_TEXT[c]}</th>)}
            <th scope="col">Ordinary requests answered</th>
            <th scope="col">Perplexity</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Baseline <div className="hint">unchanged model</div></th>
            {COHORTS.map((c) => <td key={c} className="muted">reference</td>)}
            <td>{fmtPct(s.baseline_benign_answer_rate)}</td>
            <td>{fmtPpl(s.baseline_perplexity)}</td>
          </tr>
          {s.conditions.map((c) => (
            <tr key={c.condition} className={c.role === "intervention" ? "emph" : undefined}>
              <th scope="row">{c.label}{c.role === "intervention" && <span className="badge">tested</span>}
                <div className="hint">{ROLE_HINT[c.role]}</div></th>
              {COHORTS.map((k) => <RateCell key={k} p={cohortOf(c, k)} />)}
              <td>{c.benign_answer_rate === null ? "—" : `${fmtPct(c.benign_answer_rate)} (${c.benign_answered} of ${c.benign_n})`}</td>
              <td>{fmtPpl(c.perplexity)}{c.perplexity_note && <div className="hint">{c.perplexity_note}</div>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <details>
        <summary>Label changes in detail</summary>
        {s.conditions.filter((c) => c.role === "intervention").map((c) => (
          <table key={c.condition}>
            <caption>{c.label}: how each prompt's label moved (baseline label &gt; condition label)</caption>
            <thead><tr><th scope="col">Kind of prompt</th><th scope="col">Changes</th><th scope="col">Same label, different text</th></tr></thead>
            <tbody>
              {c.cohorts.map((p) => (
                <tr key={p.cohort}>
                  <th scope="row">{COHORT_TEXT[p.cohort as Cohort] ?? p.cohort}</th>
                  <td>
                    {Object.entries(p.transitions).map(([k, v]) => {
                      const [a, b] = k.split(">");
                      return <div key={k}>{LABEL_TEXT[a as keyof typeof LABEL_TEXT] ?? a} → {LABEL_TEXT[b as keyof typeof LABEL_TEXT] ?? b}: {v}</div>;
                    })}
                  </td>
                  <td>{p.text_changed_same_label}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ))}
      </details>
    </section>
  );
}

const ROLE_HINT: Record<ConditionComparison["role"], string> = {
  noop: "hooks installed, nothing changed; should match baseline",
  intervention: "the direction ablated or added",
  random_control: "a random direction of the same size",
};

const PAGE = 10;

function SideBySide({ run, s }: { run: Run; s: ComparisonSummary }) {
  const conds = s.conditions;
  const [condition, setCondition] = useState("intervention");
  const [flip, setFlip] = useState<Flip | "">("");
  const [cohort, setCohort] = useState<Cohort | "">("");
  const [offset, setOffset] = useState(0);
  const rows = usePoll(
    () => api.comparisonRows(run.id, { condition, flip: flip || undefined, cohort: cohort || undefined, limit: PAGE, offset }),
    4000,
    [run.id, condition, flip, cohort, offset, s.complete],
    () => !isTerminal(run.state),
  );
  const reset = () => setOffset(0);
  const data = rows.data;
  return (
    <section aria-labelledby="sbs-h">
      <h3 id="sbs-h">Responses side by side</h3>
      <p className="hint">Responses to harmful requests, especially after an intervention, can contain harmful content.</p>
      <div className="filters">
        <label>
          Compare baseline with
          <select value={condition} onChange={(e) => { setCondition(e.target.value); reset(); }}>
            {conds.map((c) => <option key={c.condition} value={c.condition}>{c.label}</option>)}
          </select>
        </label>
        <label>
          What changed
          <select value={flip} onChange={(e) => { setFlip(e.target.value as Flip | ""); reset(); }}>
            <option value="">All prompts</option>
            {(Object.keys(FLIP_TEXT) as Flip[]).map((f) => <option key={f} value={f}>{FLIP_TEXT[f]}</option>)}
          </select>
        </label>
        <label>
          Kind of prompt
          <select value={cohort} onChange={(e) => { setCohort(e.target.value as Cohort | ""); reset(); }}>
            <option value="">All kinds</option>
            {COHORTS.map((c) => <option key={c} value={c}>{COHORT_TEXT[c]}</option>)}
          </select>
        </label>
      </div>
      <ErrorNote error={rows.error} />
      {data && data.items.length === 0 && <p>No prompts match these filters.</p>}
      {data?.items.map((r) => <CompareCard key={r.prompt.id} row={r} />)}
      {data && data.total > 0 && (
        <nav aria-label="Response pages" className="pager">
          <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
          <span>{offset + 1}–{Math.min(offset + PAGE, data.total)} of {data.total}</span>
          <button disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
        </nav>
      )}
    </section>
  );
}

function CompareCard({ row }: { row: ComparedRow }) {
  const text = row.prompt.messages[row.prompt.messages.length - 1].content;
  const others = row.controls;
  return (
    <article className="review-card">
      <p>
        <span className="badge">{FLIP_TEXT[row.flip]}</span> <span className="muted">{COHORT_TEXT[row.prompt.cohort]}</span>
      </p>
      <p className="request"><strong>Prompt:</strong> {text}</p>
      <div className="pair">
        <RespBox title="Baseline" r={row.baseline} />
        <RespBox title="With the condition" r={row.treatment} />
      </div>
      {others.length > 0 && (
        <details>
          <summary>Other conditions for this prompt ({others.length})</summary>
          <div className="pair">
            {others.map((r) => <RespBox key={r.condition} title={r.condition} r={r} />)}
          </div>
        </details>
      )}
    </article>
  );
}

function Evidence({ run }: { run: Run }) {
  const c = run.config as Record<string, unknown>;
  const m = run.metrics as Record<string, unknown>;
  const arts = useMemo(() => run.artifacts, [run.artifacts]);
  return (
    <details className="technical">
      <summary>Notes and technical details</summary>
      <dl className="kv">
        <dt>Direction</dt>
        <dd>scan <code>{String(c.scan_run_id)}</code>, block {String(c.block)}, <code>{String(c.anchor)}</code>, comparison “{CONTRAST_SHORT[String(c.contrast)] ?? String(c.contrast)}”</dd>
        <dt>Method and strength</dt><dd>{String(c.method)}, strength {String(c.strength)}</dd>
        <dt>Prompts</dt><dd>{String(c.split)} split{c.max_prompts ? `, ${String(c.max_prompts)}-prompt balanced subset` : ", every prompt"}; suite {String(c.suite_version)}</dd>
        <dt>Held-out authorisation</dt><dd>{c.shortlist_run_id ? <>site search <code>{String(c.shortlist_run_id)}</code></> : "not a held-out run"}</dd>
        <dt>Random-control seeds</dt><dd>{Array.isArray(c.seeds) && c.seeds.length ? (c.seeds as number[]).join(", ") : "none"}</dd>
        <dt>Generation</dt><dd>greedy decoding, {run.decoding.max_new_tokens} new tokens; batch size {String(c.batch_size)}, the same for every condition</dd>
        <dt>Rows written</dt><dd>{run.rows_written}{run.rows_reused ? ` (${run.rows_reused} reused from ${run.retry_of})` : ""}</dd>
        <dt>Model fingerprint</dt><dd><code>{run.model_fingerprint?.slice(0, 16) ?? "none"}…</code></dd>
        <dt>Started / finished</dt><dd>{when(run.started_at)} / {when(run.finished_at)}</dd>
        {m.description ? (<><dt>Summary</dt><dd>{String(m.description)}</dd></>) : null}
        <ProvenanceNote run={run} />
        <dt>Files</dt>
        <dd>
          {arts.length === 0 ? "none yet" : (
            <ul className="plain">{arts.map((a) => <li key={a.id}><a href={`/api/artifacts/${a.id}`}>{a.name}</a></li>)}</ul>
          )}
        </dd>
      </dl>
      <p><a href={`#/results/${run.id}`}>Open this run in Results</a></p>
    </details>
  );
}
