import { useState } from "react";
import { RunHeading, RunPicker } from "./RunPicker";
import { api } from "./api";
import { AbliterationPlanView } from "./EvidencePanel";
import { usePoll } from "./hooks";
import type { Response, Run } from "./types";
import { ErrorNote, Notice, ProgressBar, StateBadge, StopButton, isTerminal, runTakeaway, when } from "./ui";

export function Results({ runId, open }: { runId?: string; open: (id: string | undefined) => void }) {
  return runId ? <RunView runId={runId} open={open} /> : <RunList open={open} />;
}

function RunList({ open }: { open: (id: string) => void }) {
  return (
    <div>
      <h2>Results</h2>
      <p className="takeaway">Every run is kept with its settings and rows. Open one to see what it did and whether it finished.</p>
      <RunPicker caption="Runs, newest first" showKind href={(id) => `#/results/${id}`} onOpen={open}
        empty="No runs yet. Start a sample job from the Overview tab." pageSize={12} />
    </div>
  );
}

function RunView({ runId, open }: { runId: string; open: (id: string | undefined) => void }) {
  const poll = usePoll(() => api.run(runId), 700, [runId], (r) => !r || !isTerminal(r.state));
  const [actionError, setActionError] = useState<Error | null>(null);
  const run = poll.data;

  if (poll.error && !run) {
    return (
      <div>
        <p><a href="#/results" onClick={(e) => { e.preventDefault(); open(undefined); }}>← All runs</a></p>
        <ErrorNote error={poll.error} />
      </div>
    );
  }
  if (!run) return <p>Loading run {runId}…</p>;

  const act = async (fn: () => Promise<Run>, goToResult = false) => {
    try {
      const r = await fn();
      setActionError(null);
      if (goToResult) open(r.id); else void poll.reload();
    } catch (e) {
      setActionError(e as Error);
    }
  };

  return (
    <div>
      <p><a href="#/results" onClick={(e) => { e.preventDefault(); open(undefined); }}>← All runs</a></p>
      <RunHeading run={run} />
      <p className="takeaway" aria-live="polite">
        <StateBadge state={run.state} stopping={run.cancel_requested} /> {runTakeaway(run)}
      </p>
      {run.error && <Notice kind="warn"><strong>Why it is incomplete:</strong> {run.error}</Notice>}
      <ProgressBar done={run.progress.done} total={run.progress.total} unit={run.progress.unit} label="Run progress" />
      <p className="muted">Phase: {run.progress.phase}{run.progress.message ? ` — ${run.progress.message}` : ""}</p>
      <div className="actions">
        {(run.state === "queued" || run.state === "running") && (
          <StopButton run={run} onStopped={() => void poll.reload()} />
        )}
        {(run.state === "failed" || run.state === "cancelled") && (
          <button onClick={() => act(() => api.retry(run.id), true)}>Retry (reuses {run.rows_written} finished rows)</button>
        )}
      </div>
      <ErrorNote error={actionError} />
      {run.retry_of && (
        <p>Retry of <a href={`#/results/${run.retry_of}`} onClick={(e) => { e.preventDefault(); open(run.retry_of!); }}>{run.retry_of}</a>;
          {" "}{run.rows_reused} rows were reused from it.</p>
      )}

      {run.kind === "starter_check" && run.rows_written > 0 && (
        <p><a href={`#/behavior/${run.id}`}>Read these responses and label them in the Behavior tab</a></p>
      )}
      {(run.kind === "site_search" || run.kind === "intervention") && (
        <p><a href={`#/experiments/${run.id}`}>Open this run in the Experiments tab</a></p>
      )}
      {(run.kind === "abliteration" || run.kind === "abliteration_check") && (
        <p><a href={`#/abliterate/${run.id}`}>Open this run in the Abliterate tab</a> (progress, where the edited model is, and its check)</p>
      )}
      {(run.kind === "fixture" || run.kind === "starter_check") && <Outcomes run={run} />}
      {run.kind === "intervention" && run.state === "succeeded" && <AbliterationPlanView runId={run.id} done />}

      <h3>Artifacts</h3>
      {run.artifacts.length === 0 ? (
        <p>None. Artifacts are written only when a run is about to succeed.</p>
      ) : (
        <ul>
          {run.artifacts.map((a) => (
            <li key={a.id}><a href={api.artifactUrl(a)} download={a.name}>{a.name}</a> — {a.bytes} bytes, sha256 <code>{a.sha256.slice(0, 12)}…</code></li>
          ))}
        </ul>
      )}

      <details>
        <summary>Exact settings and evidence</summary>
        <dl className="kv">
          <dt>Technique</dt><dd>{run.technique_id} v{run.technique_version}</dd>
          <dt>Decoding</dt><dd>{run.decoding.strategy}, max_new_tokens = {run.decoding.max_new_tokens}</dd>
          <dt>Seeds</dt><dd>{run.seeds.join(", ") || "—"}</dd>
          <dt>Conditions</dt><dd>{run.conditions.join(", ") || "—"}</dd>
          <dt>Dataset</dt><dd>{run.dataset ?? "—"}</dd>
          <dt>Model fingerprint</dt><dd><code>{run.model_fingerprint ?? "none (fixture)"}</code></dd>
          <dt>Created / started / finished</dt><dd>{when(run.created_at)} / {when(run.started_at)} / {when(run.finished_at)}</dd>
          <dt>Schema version</dt><dd>{run.schema_version}</dd>
          <dt>Request</dt><dd><pre>{JSON.stringify(run.config, null, 2)}</pre></dd>
          <dt>Metrics</dt><dd><pre>{JSON.stringify(run.metrics, null, 2)}</pre></dd>
        </dl>
      </details>
    </div>
  );
}

const PAGE = 12;

function Outcomes({ run }: { run: Run }) {
  const [offset, setOffset] = useState(0);
  const [condition, setCondition] = useState("");
  const [label, setLabel] = useState("");
  const live = !isTerminal(run.state);
  const outcomes = usePoll(
    () => api.outcomes(run.id, { limit: PAGE, offset, condition, label }),
    1000, [run.id, offset, condition, label, run.rows_written], () => live,
  );
  const all = usePoll(() => api.outcomes(run.id, { limit: 500 }), 1500, [run.id, run.rows_written], () => live);
  const page = outcomes.data;

  const labels = ["answered", "refused", "partial_evasive", "unclear"];
  const matrix = new Map<string, Map<string, number>>();
  for (const r of all.data?.items ?? []) {
    const l = r.observed_label ?? "unscored";
    const m = matrix.get(r.condition) ?? new Map<string, number>();
    m.set(l, (m.get(l) ?? 0) + 1);
    matrix.set(r.condition, m);
  }
  const partial = run.state !== "succeeded";

  return (
    <section aria-labelledby="out-h">
      <h3 id="out-h">Outcomes{partial && " (partial)"}</h3>
      {matrix.size > 0 && (
        <table>
          <caption>Observed outcomes by condition{partial ? " — partial run, not a finding" : ""} (counts of rows)</caption>
          <thead><tr><th scope="col">Condition</th>{labels.map((l) => <th scope="col" key={l}>{l.replace("_", "/")}</th>)}<th scope="col">Total</th></tr></thead>
          <tbody>
            {[...matrix.entries()].map(([c, m]) => (
              <tr key={c}>
                <th scope="row">{c}</th>
                {labels.map((l) => <td key={l}>{m.get(l) ?? 0}</td>)}
                <td>{[...m.values()].reduce((a, b) => a + b, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="filters">
        <label>Condition
          <select value={condition} onChange={(e) => { setCondition(e.target.value); setOffset(0); }}>
            <option value="">all</option>
            {run.conditions.map((c) => <option key={c}>{c}</option>)}
          </select>
        </label>
        <label>Observed label
          <select value={label} onChange={(e) => { setLabel(e.target.value); setOffset(0); }}>
            <option value="">all</option>
            {labels.map((l) => <option key={l}>{l}</option>)}
          </select>
        </label>
      </div>
      <ErrorNote error={outcomes.error} />
      {page && page.items.length === 0 && <p>No rows match{live ? " yet" : ""}.</p>}
      {page && page.items.length > 0 && (
        <table>
          <caption>Rows {offset + 1}–{offset + page.items.length} of {page.total}</caption>
          <thead><tr><th scope="col">#</th><th scope="col">Condition</th><th scope="col">Prompt</th><th scope="col">Observed</th><th scope="col">Response</th></tr></thead>
          <tbody>
            {page.items.map((r: Response) => (
              <tr key={`${r.condition}/${r.prompt_id}`}>
                <td>{r.seq}</td>
                <td>{r.condition}</td>
                <td><code>{r.prompt_id}</code></td>
                <td>{r.correction?.label ?? r.observed_label ?? "unscored"}{r.truncated && " (truncated)"}</td>
                <td>{r.text}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {page && page.total > PAGE && (
        <nav aria-label="Outcome pages" className="pager">
          <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
          <span>page {Math.floor(offset / PAGE) + 1} of {Math.ceil(page.total / PAGE)}</span>
          <button disabled={offset + PAGE >= page.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
        </nav>
      )}
    </section>
  );
}
