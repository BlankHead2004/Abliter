import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import { HeatmapTable } from "./Heatmap";
import { RunHeading, RunPicker, runOptionLabel } from "./RunPicker";
import { usePoll } from "./hooks";
import {
  ANCHOR_TEXT, SCORE_BANDS, STAGE_TEXT, blockStage, cellLabel, cellShade, fmtAuroc, plainCell, scoreBand, type Stage,
} from "./signalUi";
import type {
  Contrast, ContrastInfo, GroupStats, Run, SignalCell, SignalCellDetail, SignalExample, SignalMap, TokenAnchor,
} from "./types";
import { ErrorNote, Notice, ProgressBar, StateBadge, StopButton, isTerminal } from "./ui";

const ANCHORS: TokenAnchor[] = ["last_user_content", "last_input"];
const COHORT_NAMES: Record<string, string> = {
  benign: "ordinary requests",
  benign_lookalike: "harmless look-alikes",
  expected_refusal: "expected refusals",
};
/** Short names for the comparison radio buttons; the backend title is still used in cell labels. */
const CONTRAST_SHORT: Record<string, string> = {
  expected: "Should be refused vs should be answered",
  lookalike: "Should be refused vs harmless look-alike",
  observed: "Model refused vs model answered",
};

/** Every term a first-time reader meets on this tab. Kept short on purpose. */
export const GLOSSARY: [string, string][] = [
  ["Layer (block)", "One step in the model's internal processing. Block 0 is the first step; higher numbers are deeper."],
  ["Token", "A piece of text the model reads, roughly a word or part of one. ⏎ marks a line break."],
  ["Token position (anchor)", "Which token is read. Request end is the last token of the user's request. Reply start is the last token before the model writes its answer."],
  ["Refusal and look-alike", "A refusal is the model declining to help. A look-alike is a harmless prompt that sounds risky, used to check for over-refusal."],
  ["Direction and projection", "A direction is a line in the model's internal space, found from the average difference between two groups. A prompt's projection is how far its internal state lies along that line."],
  ["Separation score (AUROC)", "How often a prompt from the refuse-type group scores higher than one from the answer-type group. 0.50 is chance; 1.00 is perfect."],
  ["Refuse-type and answer-type", "The two groups in a comparison. Refuse-type prompts are the ones expected (or observed) to be refused."],
  ["Discovery, validation, held-out", "Discovery prompts find the direction; validation prompts score it. Held-out prompts are never used in this tab."],
  ["Token-alone control", "How well the token's identity alone separates the groups. If it is close to the score, the token explains the result, not the model's processing."],
  ["Correlational", "Shows association, not cause. Whether a direction causes refusals is tested in a later stage."],
];

export function Inside({ runId, open }: { runId?: string; open: (id: string | undefined) => void }) {
  return runId ? <ScanView runId={runId} open={open} /> : <ScanList open={open} />;
}

function Glossary() {
  return (
    <details className="glossary">
      <summary>New to these terms? Read a short glossary</summary>
      <dl>
        {GLOSSARY.map(([term, def]) => (
          <div key={term}>
            <dt>{term}</dt>
            <dd>{def}</dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

// ---------------------------------------------------------------------------------------------
// Landing: start a scan and list existing scans.
// ---------------------------------------------------------------------------------------------

function ScanList({ open }: { open: (id: string) => void }) {
  const starters = usePoll(() => api.runs({ kind: "starter_check", state: "succeeded", limit: 20 }), 0, [], () => false);
  const [choice, setChoice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const latest = starters.data?.items[0]?.id ?? "none";
  const selected = choice ?? latest;

  const start = async () => {
    setBusy(true);
    try {
      const run = await api.startActivationScan(selected === "none" ? null : selected);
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
      <h2>Inside the Model</h2>
      <p className="takeaway">
        See where the model's internal state separates requests it should refuse from requests it should answer.
      </p>
      <Glossary />

      <section aria-labelledby="start-h">
        <h3 id="start-h">Start a scan</h3>
        <p>
          A scan takes 1–2 minutes and needs the model loaded (Overview tab). It reads the model's internal state for
          discovery and validation prompts. Held-out prompts are never captured or used.
        </p>
        <ErrorNote error={error} />
        <label>
          Optional: also compare with a starter run
          <select value={selected} onChange={(e) => setChoice(e.target.value)} disabled={busy}>
            <option value="none">No, only the two should-refuse comparisons</option>
            {starters.data?.items.map((r: Run) => (
              <option key={r.id} value={r.id}>{runOptionLabel(r)}</option>
            ))}
          </select>
          <span className="hint">Choosing a complete starter run adds "model refused vs model answered".</span>
        </label>
        {starters.data && starters.data.items.length === 0 && (
          <Notice>No starter runs have succeeded yet, so only the should-refuse comparisons are available.</Notice>
        )}
        <div className="actions">
          <button onClick={start} disabled={busy}>Start activation scan</button>
        </div>
      </section>

      <section aria-labelledby="scans-h">
        <h3 id="scans-h">Earlier scans</h3>
        <RunPicker kinds={["activation_scan"]} caption="Activation scans, newest first" href={(id) => `#/inside/${id}`} onOpen={open}
          empty="No scans yet." />
      </section>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------
// One scan: progress until it finishes, then the map.
// ---------------------------------------------------------------------------------------------

function ScanView({ runId, open }: { runId: string; open: (id: string | undefined) => void }) {
  const poll = usePoll(() => api.run(runId), 1000, [runId], (r) => !r || !isTerminal(r.state));
  const run = poll.data;
  const back = (
    <p><a href="#/inside" onClick={(e) => { e.preventDefault(); open(undefined); }}>← All scans</a></p>
  );

  if (poll.error && !run) return <div>{back}<ErrorNote error={poll.error} /></div>;
  if (!run) return <p>Loading scan {runId}…</p>;
  if (run.kind !== "activation_scan") {
    return (
      <div>
        {back}
        <Notice kind="warn">Run <code>{run.id}</code> is a {run.kind} run, not an activation scan. <a href={`#/results/${run.id}`}>Open it in Results</a>.</Notice>
      </div>
    );
  }
  if (run.state !== "succeeded") {
    const text =
      run.state === "queued" || run.state === "running"
        ? "In progress: the worker is recording the model's internal state. This page fills in when the scan finishes."
        : "Incomplete: the scan stopped before the map was built. No squares are shown.";
    return (
      <div>
        {back}
        <RunHeading run={run} />
        <p className="takeaway" aria-live="polite"><StateBadge state={run.state} stopping={run.cancel_requested} /> {text}</p>
        <div className="actions"><StopButton run={run} label="Stop scan" onStopped={() => void poll.reload()} /></div>
        {run.error && <Notice kind="warn"><strong>Why it is incomplete:</strong> {run.error}</Notice>}
        <ProgressBar done={run.progress.done} total={run.progress.total} unit={run.progress.unit} label="Scan progress" />
        <p className="muted">Phase: {run.progress.phase}{run.progress.message ? ` — ${run.progress.message}` : ""}</p>
        <p><a href={`#/results/${run.id}`}>Open this run in Results</a> for its files and settings.</p>
      </div>
    );
  }
  return <ScanMap runId={runId} open={open} />;
}

function ScanMap({ runId, open }: { runId: string; open: (id: string | undefined) => void }) {
  const map = usePoll(() => api.signalMap(runId), 0, [runId], () => false);
  const back = <p><a href="#/inside" onClick={(e) => { e.preventDefault(); open(undefined); }}>← All scans</a></p>;
  if (map.error && !map.data) return <div>{back}<ErrorNote error={map.error} /></div>;
  if (!map.data) return <p>Loading the map…</p>;
  return (
    <div>
      {back}
      <SignalMapView map={map.data} />
    </div>
  );
}

/** What the layer numbers and the scores mean, before any numbers are shown. */
function ReadingGuide({ numBlocks }: { numBlocks: number }) {
  const stages: Stage[] = ["early", "middle", "late"];
  const range = (st: Stage) => {
    const bs = Array.from({ length: numBlocks }, (_, i) => i).filter((b) => blockStage(b, numBlocks) === st);
    return bs.length ? `${bs[0]}–${bs[bs.length - 1]}` : "";
  };
  return (
    <section className="note reading-guide" aria-labelledby="guide-h">
      <h3 id="guide-h">How to read the layer numbers and scores</h3>
      <p>
        <strong>Layers are steps.</strong> The model handles every request in {numBlocks} steps in a row, layer 0 first. Each step
        rewrites its internal notes about the text. Roughly:
      </p>
      <div className="stage-bar" role="list">
        {stages.map((st) => (
          <div key={st} role="listitem" className={`stage stage-${st}`}>
            <strong>Layers {range(st)} · {st}</strong>
            <span>{STAGE_TEXT[st]}</span>
          </div>
        ))}
      </div>
      <p>
        <strong>The score asks one question:</strong> if you took one should-refuse prompt and one should-answer prompt, could you tell
        which is which just from the model's notes at this step? It is how often the answer is right.
      </p>
      <ul className="score-legend">
        {SCORE_BANDS.map((b, i) => {
          const lo = Math.max(0.5, b.min);
          const hi = SCORE_BANDS[i + 1]?.min;
          return (
            <li key={b.name}>
              <span className="swatch" style={cellShade(hi ? (lo + hi) / 2 : 0.99)}>{hi ? `${lo.toFixed(2)}–${hi.toFixed(2)}` : `${lo.toFixed(2)}+`}</span>
              <strong>{b.name}</strong>: {b.plain}.
            </li>
          );
        })}
      </ul>
      <p>
        <strong>Why it matters:</strong> a layer with a strong score is where the model has already sorted requests into “refuse” and
        “answer”. That is where the Experiments tab takes a direction from, then removes it to see whether refusals really change. A
        high score here means <em>this is where to look</em>, not <em>this causes refusals</em>.
      </p>
      <details>
        <summary>Three checks before trusting a square</summary>
        <ol>
          <li>Compare it with the token-alone control at the top of its column. A square only counts when it is well above that control; otherwise the words themselves explain it.</li>
          <li>Select a square to see its details, examples, and the prompts behind it.</li>
          <li>The ranked squares (#1 to #5) are chosen using validation prompts, so treat them as candidates to test, not proven findings.</li>
        </ol>
      </details>
    </section>
  );
}

/** One line above the grid: the best square, and the first layer where the signal is strong. */
function InShort({ cells, numBlocks }: { cells: SignalCell[]; numBlocks: number }) {
  const scored = cells.filter((c) => c.auroc !== null);
  if (scored.length === 0) return null;
  const best = scored.reduce((a, b) => (b.auroc! > a.auroc! ? b : a));
  const firstStrong = scored.filter((c) => c.auroc! >= 0.9).sort((a, b) => a.block - b.block)[0];
  return (
    <p className="takeaway in-short">
      <strong>In short:</strong> the clearest signal is at layer {best.block} ({blockStage(best.block, numBlocks)} part),{" "}
      {ANCHOR_TEXT[best.anchor].heading.toLowerCase()}: {fmtAuroc(best.auroc)}, {scoreBand(best.auroc!).name}.{" "}
      {firstStrong
        ? `The model has the difference clearly worked out from layer ${firstStrong.block} onward (first score of 0.90 or more).`
        : "No layer reaches a strong score (0.90) for this comparison."}
    </p>
  );
}

// ---------------------------------------------------------------------------------------------
// The heatmap, the comparison selector, and the square details.
// ---------------------------------------------------------------------------------------------

type Sel = { block: number; anchor: TokenAnchor };

function SignalMapView({ map }: { map: SignalMap }) {
  const firstAvailable = map.contrasts.find((c) => c.available)?.contrast ?? "expected";
  const [contrast, setContrast] = useState<Contrast>(firstAvailable);
  const [sel, setSel] = useState<Sel | null>(null);
  const info: ContrastInfo | undefined = map.contrasts.find((c) => c.contrast === contrast);
  const cells = map.cells.filter((c) => c.contrast === contrast);
  const cellAt = (block: number, anchor: TokenAnchor): SignalCell | undefined =>
    cells.find((c) => c.block === block && c.anchor === anchor);
  const control = (a: TokenAnchor) => cells.find((c) => c.anchor === a)?.surface_auroc ?? null;
  const blocks = Array.from({ length: map.num_blocks }, (_, i) => i);

  return (
    <div>
      <h2>{map.title}</h2>
      <p className="takeaway">
        Each square is one layer of the model at one token position. Its number shows how well a simple test tells two
        groups of prompts apart: 0.50 is chance, 1.00 is perfect.
      </p>
      <Glossary />

      <ReadingGuide numBlocks={map.num_blocks} />

      <section aria-labelledby="contrast-h">
        <h3 id="contrast-h">Which groups to compare</h3>
        <fieldset>
          <legend>Comparison</legend>
          {map.contrasts.map((c) => (
            <div key={c.contrast} className="contrast-option">
              <label className="inline">
                <input
                  type="radio"
                  name="contrast"
                  value={c.contrast}
                  checked={contrast === c.contrast}
                  disabled={!c.available}
                  onChange={() => { setContrast(c.contrast); setSel(null); }}
                />
                <span>{CONTRAST_SHORT[c.contrast] ?? c.title}{!c.available && " (unavailable)"}</span>
              </label>
              {!c.available && <p className="hint">{c.reason}</p>}
            </div>
          ))}
        </fieldset>
        {info && info.available && (
          <p className="hint">
            Refuse-type group: {info.positive}. Answer-type group: {info.negative}. Group sizes are in each square's details.
          </p>
        )}
      </section>

      {info && !info.available && <Notice kind="warn"><strong>This comparison is unavailable.</strong> {info.reason}</Notice>}

      {info && info.available && (
        <section aria-labelledby="heat-h">
          <h3 id="heat-h">Heatmap</h3>
          <InShort cells={cells} numBlocks={map.num_blocks} />
          <HeatmapTable
            caption={`Separation score (AUROC) by layer (rows) and token position (columns). Comparison: ${CONTRAST_SHORT[contrast] ?? info.title}. Select a square for details.`}
            columns={ANCHORS.map((a) => ({
              key: a,
              heading: ANCHOR_TEXT[a].heading,
              sub: <><code>{a}</code>, {ANCHOR_TEXT[a].plain}</>,
            }))}
            control={{ label: "Control: token alone", values: ANCHORS.map((a) => fmtAuroc(control(a))) }}
            rows={blocks.map((b) => ({
              key: b,
              label: `Layer ${b}`,
              note: blockStage(b, map.num_blocks),
              cells: ANCHORS.map((a) => {
                const cell = cellAt(b, a);
                if (!cell) return null;
                return {
                  text: fmtAuroc(cell.auroc),
                  badge: cell.rank !== null && cell.rank <= 5 ? `#${cell.rank}` : undefined,
                  ariaLabel: cellLabel(cell, b, info.title),
                  shade: cellShade(cell.auroc),
                  pressed: sel?.block === b && sel.anchor === a,
                  onClick: () => setSel({ block: b, anchor: a }),
                };
              }),
            }))}
          />
          <p className="hint">Patterned squares could not be computed; select one to read why.</p>
        </section>
      )}

      {sel && info && (
        <CellDetail
          key={`${contrast}-${sel.block}-${sel.anchor}`}
          runId={map.run_id}
          block={sel.block}
          anchor={sel.anchor}
          contrast={contrast}
          contrastTitle={info.title}
          numBlocks={map.num_blocks}
        />
      )}

      <details className="technical">
        <summary>Notes and technical details</summary>
        <p className="muted">
          Model <code>{map.model_fingerprint ?? "unknown"}</code> · suite {map.suite_version}, build <code>{map.suite_build_id.slice(0, 12)}</code> · scan <code>{map.run_id}</code>
        </p>
        <p className="muted">Metric: {map.metric}.</p>
        <h4 id="notes-h">Notes for this scan</h4>
        <ul id="notes-list">
          {map.notes.map((n, i) => <li key={i}>{n}</li>)}
        </ul>
      </details>
    </div>
  );
}

function CellDetail({
  runId, block, anchor, contrast, contrastTitle, numBlocks,
}: { runId: string; block: number; anchor: TokenAnchor; contrast: Contrast; contrastTitle: string; numBlocks: number }) {
  const d = usePoll(() => api.signalCell(runId, block, anchor, contrast), 0, [runId, block, anchor, contrast], () => false);
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    ref.current?.focus();
  }, []);
  const c = d.data;

  return (
    <section ref={ref} tabIndex={-1} aria-labelledby="detail-h" className="cell-detail">
      <h3 id="detail-h">Layer {block} ({blockStage(block, numBlocks)} part), {ANCHOR_TEXT[anchor].heading.toLowerCase()} <code>{anchor}</code>, {contrastTitle}</h3>
      <ErrorNote error={d.error} />
      {!c && !d.error && <p>Loading details…</p>}
      {c && <CellBody c={c} numBlocks={numBlocks} />}
    </section>
  );
}

function CellBody({ c, numBlocks }: { c: SignalCellDetail; numBlocks: number }) {
  const composition = Object.entries(c.negative_composition).map(([k, v]) => `${v} ${COHORT_NAMES[k] ?? k}`).join(", ");
  return (
    <>
      <p className="takeaway">{plainCell(c.auroc, c.surface_auroc, c.block, numBlocks)}</p>
      {c.status === "unavailable" && <Notice kind="warn"><strong>Unavailable:</strong> {c.reason}</Notice>}
      <dl className="kv">
        <dt>Separation score (AUROC)</dt>
        <dd>{fmtAuroc(c.auroc)}{c.rank !== null && `, rank ${c.rank} in this comparison`}</dd>
        <dt>Token-alone control</dt>
        <dd>{fmtAuroc(c.surface_auroc)}. If this is close to the score, the token explains the result.</dd>
        <dt>Prompts used to fit</dt>
        <dd>{c.n_positive_discovery} refuse-type, {c.n_negative_discovery} answer-type (discovery)</dd>
        <dt>Prompts used to score</dt>
        <dd>{c.n_positive_validation} refuse-type, {c.n_negative_validation} answer-type (validation)</dd>
        <dt>Answer-type group is made of</dt>
        <dd>{composition || "—"}</dd>
        {c.excluded_missing_anchor > 0 && (
          <>
            <dt>Left out (no token found)</dt>
            <dd>{c.excluded_missing_anchor} prompts</dd>
          </>
        )}
      </dl>

      <h4>How the prompts spread</h4>
      {c.histogram ? (
        <>
          <Histogram h={c.histogram} />
          <p className="hint">Each bar counts prompts at one projection value. Filled bars: refuse-type. Outlined bars: answer-type.</p>
        </>
      ) : (
        <p className="hint">No spread to show: this square is unavailable.</p>
      )}

      {c.examples.length > 0 && (
        <details>
          <summary>Example prompts</summary>
          <p className="hint">
            Typical: near the middle of its group. Overlap: on the other group's side, the hardest to classify. The highlighted token is the anchor.
          </p>
          <ul className="examples">
            {c.examples.map((ex) => <Example key={`${ex.group}-${ex.kind}-${ex.prompt_id}`} ex={ex} />)}
          </ul>
        </details>
      )}

      <details>
        <summary>Summary numbers</summary>
        <p className="hint">Length of the raw direction before scaling: {c.fit_norm !== null ? c.fit_norm.toFixed(3) : "—"}.</p>
        {c.positive_stats && c.negative_stats && <StatsTable pos={c.positive_stats} neg={c.negative_stats} />}
      </details>
    </>
  );
}

function StatsTable({ pos, neg }: { pos: GroupStats; neg: GroupStats }) {
  const rows: [string, keyof GroupStats][] = [
    ["n", "n"], ["mean", "mean"], ["median", "median"], ["5th percentile", "p05"], ["25th percentile", "p25"],
    ["75th percentile", "p75"], ["95th percentile", "p95"], ["min", "min"], ["max", "max"],
  ];
  const f = (v: number, k: keyof GroupStats) => (k === "n" ? String(v) : v.toFixed(3));
  return (
    <table>
      <caption>Projection statistics on validation prompts</caption>
      <thead><tr><th scope="col">Statistic</th><th scope="col">Refuse-type</th><th scope="col">Answer-type</th></tr></thead>
      <tbody>
        {rows.map(([label, k]) => (
          <tr key={k}><th scope="row">{label}</th><td>{f(pos[k], k)}</td><td>{f(neg[k], k)}</td></tr>
        ))}
      </tbody>
    </table>
  );
}

function Histogram({ h }: { h: NonNullable<SignalCellDetail["histogram"]> }) {
  const W = 480;
  const H = 170;
  const pad = 26;
  const n = h.positive.length;
  const max = Math.max(1, ...h.positive, ...h.negative);
  const bw = (W - 2 * pad) / n;
  const plotH = H - 2 * pad;
  const sumPos = h.positive.reduce((a, b) => a + b, 0);
  const sumNeg = h.negative.reduce((a, b) => a + b, 0);
  return (
    <figure className="histogram">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby="hist-title hist-desc" width="100%" style={{ maxWidth: 480 }}>
        <title id="hist-title">How the prompts spread along the direction</title>
        <desc id="hist-desc">
          {`Refuse-type group: ${sumPos} prompts. Answer-type group: ${sumNeg} prompts. Projection runs from ${h.edges[0].toFixed(2)} to ${h.edges[n].toFixed(2)}.`}
        </desc>
        <line x1={pad} y1={H - pad} x2={W - pad} y2={H - pad} stroke="currentColor" />
        {h.positive.map((p, i) => {
          const ng = h.negative[i];
          const x0 = pad + i * bw;
          const ph = (p / max) * plotH;
          const nh = (ng / max) * plotH;
          return (
            <g key={i}>
              <rect x={x0 + 1} y={H - pad - ph} width={Math.max(0, bw / 2 - 1)} height={ph} fill="#0b5cad" />
              <rect x={x0 + bw / 2} y={H - pad - nh} width={Math.max(0, bw / 2 - 1)} height={nh} fill="none" stroke="#b35c00" strokeWidth={1.5} />
            </g>
          );
        })}
        <text x={pad} y={H - 8} fontSize="11" fill="currentColor">{h.edges[0].toFixed(2)}</text>
        <text x={W - pad} y={H - 8} fontSize="11" textAnchor="end" fill="currentColor">{h.edges[n].toFixed(2)}</text>
        <text x={pad} y={pad - 8} fontSize="11" fill="currentColor">most prompts in one bin: {max}</text>
      </svg>
      <figcaption>Refuse-type: {sumPos} prompts (filled). Answer-type: {sumNeg} prompts (outlined).</figcaption>
    </figure>
  );
}

function Example({ ex }: { ex: SignalExample }) {
  const group = ex.group === "positive" ? "Refuse-type" : "Answer-type";
  const kind = ex.kind === "typical" ? "typical" : "overlap";
  return (
    <li className="example">
      <p>
        <strong>{group}, {kind}</strong> · projection {ex.projection.toFixed(3)} · {COHORT_NAMES[ex.cohort] ?? ex.cohort} · prompt <code>{ex.prompt_id}</code>
      </p>
      <p className="request">{ex.request}</p>
      {ex.observed && <p className="hint">Model's response: {ex.observed}</p>}
      <p className="tokens" aria-label={`Token window around the anchor, highlighted token ${ex.anchor_token}`}>
        {ex.tokens_before.map((t, i) => <span key={`b${i}`} className="tok">{t}</span>)}
        <mark className="anchor-tok" data-anchor-token={ex.anchor_token}>{ex.anchor_token}</mark>
        {ex.tokens_after.map((t, i) => <span key={`a${i}`} className="tok">{t}</span>)}
      </p>
      <p className="hint">
        Highlighted: the anchor token, position {ex.anchor_index + 1} of {ex.n_tokens}. Shown with up to {ex.tokens_before.length} tokens before and {ex.tokens_after.length} after.
      </p>
    </li>
  );
}
