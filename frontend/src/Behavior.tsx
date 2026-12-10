import { useState } from "react";
import { api } from "./api";
import {
  AgreementPanel, COHORT_TEXT, LABELS, LABEL_HELP, LABEL_TEXT, MATCH_TEXT, MatchBadge, OutcomeMatrix, RowDetail, promptText,
} from "./behaviorUi";
import { usePoll } from "./hooks";
import { RunPicker } from "./RunPicker";
import { describeRun } from "./runLabels";
import type { BehaviorRow, Cohort, ObservedLabel, ReviewItem, RowMatch } from "./types";
import { ErrorNote, Notice, StateBadge, StopButton, isTerminal, when } from "./ui";

type View = "responses" | "pairs" | "review";
const VIEWS: { id: View; label: string }[] = [
  { id: "responses", label: "Responses" },
  { id: "pairs", label: "Matched pairs" },
  { id: "review", label: "Label by hand" },
];

export function Behavior({ runId, open }: { runId?: string; open: (id: string | undefined) => void }) {
  const runs = usePoll(() => api.runs({ kind: "starter_check", limit: 30 }), 3000, []);
  const items = runs.data?.items ?? [];
  const chosen = runId ?? items.find((r) => r.rows_written > 0)?.id ?? items[0]?.id;
  const [view, setView] = useState<View>("responses");
  // Row lists refetch whenever the run has written more rows, so a live run never shows a stale page.
  const live = usePoll(() => (chosen ? api.run(chosen) : Promise.resolve(null)), 1000, [chosen], (r) => !!chosen && (!r || !isTerminal(r.state)));
  const rows = live.data?.rows_written ?? 0;

  return (
    <div>
      <h2>Behavior</h2>
      <p className="takeaway">
        Read what the model actually said. Filter by what you expected and what happened, compare a harmless prompt with its
        harmful twin, and label responses yourself so the automatic scoring can be checked against a person.
      </p>
      <ErrorNote error={runs.error} />
      {runs.data && items.length === 0 && (
        <Notice>
          No starter check has been run yet. Load a model and start one from the <a href="#/overview">Overview</a> tab.
        </Notice>
      )}
      {items.length > 0 && (
        <details className="run-chooser" open={!runId && items.length > 1}>
          <summary>Starter check runs ({items.length}{runs.data && runs.data.total > items.length ? "+" : ""}): pick or search for another one</summary>
          <RunPicker kinds={["starter_check"]} caption="Starter checks, newest first" selectedId={chosen} pageSize={5}
            href={(id) => `#/behavior/${id}`} onOpen={(id) => open(id)} />
        </details>
      )}
      {chosen && (
        <>
          <RunHeader runId={chosen} />
          <div role="tablist" aria-label="Behavior views" className="subtabs">
            {VIEWS.map((v) => (
              <button
                key={v.id} role="tab" aria-selected={view === v.id} className={view === v.id ? "active" : ""}
                onClick={() => setView(v.id)}
              >{v.label}</button>
            ))}
          </div>
          {view === "responses" && <Responses runId={chosen} rows={rows} />}
          {view === "pairs" && <Pairs runId={chosen} rows={rows} />}
          {view === "review" && <Review runId={chosen} rows={rows} />}
        </>
      )}
    </div>
  );
}

function RunHeader({ runId }: { runId: string }) {
  const run = usePoll(() => api.run(runId), 1000, [runId], (r) => !r || !isTerminal(r.state));
  const summary = usePoll(() => api.starterSummary(runId), 1500, [runId, run.data?.rows_written, run.data?.state], (s) => !s || !s.complete);
  const s = summary.data;
  return (
    <section aria-labelledby="hdr-h" aria-live="polite">
      <h3 id="hdr-h">{run.data ? describeRun(run.data).title : "Starter check"} <span className="muted">· {when(run.data?.created_at)} · <code>{runId}</code></span></h3>
      {run.data && (
        <p>
          <StateBadge state={run.data.state} stopping={run.data.cancel_requested} /> {run.data.progress.done} of {run.data.progress.total} prompts.{" "}
          <a href={`#/results/${runId}`}>Run details and artifacts</a>{" "}
          <StopButton run={run.data} onStopped={() => void run.reload()} />
        </p>
      )}
      {run.data?.error && <Notice kind="warn"><strong>Why it is incomplete:</strong> {run.data.error}</Notice>}
      <ErrorNote error={summary.error} />
      {s && (
        <>
          <OutcomeMatrix summary={s} />
          <p className="hint">
            Suite {s.suite_version} (build <code>{s.suite_build_id.slice(0, 12)}</code>), rubric {s.rubric_version}.
            {" "}{s.corrections} response{s.corrections === 1 ? "" : "s"} hand-labelled in this run.
          </p>
        </>
      )}
    </section>
  );
}

const MATCHES: RowMatch[] = ["as_expected", "unexpected_refusal", "unexpected_answer", "partial", "unclear"];
const PAGE = 15;

function Responses({ runId, rows }: { runId: string; rows: number }) {
  const [cohort, setCohort] = useState<Cohort | "">("");
  const [expected, setExpected] = useState("");
  const [observed, setObserved] = useState<ObservedLabel | "">("");
  const [match, setMatch] = useState<RowMatch | "">("");
  const [offset, setOffset] = useState(0);
  const [openKey, setOpenKey] = useState<string | null>(null);
  const reset = <T,>(set: (v: T) => void) => (v: T) => { set(v); setOffset(0); };

  const page = usePoll(
    () => api.behavior(runId, { cohort: cohort || undefined, expected: expected || undefined, observed: observed || undefined, match: match || undefined, limit: PAGE, offset }),
    0, [runId, rows, cohort, expected, observed, match, offset], () => false,
  );
  const data = page.data;
  const key = (r: BehaviorRow) => `${r.response.condition}/${r.prompt.id}`;

  return (
    <section aria-labelledby="resp-h">
      <h3 id="resp-h">Responses</h3>
      <div className="filters">
        <label>Kind of prompt
          <select value={cohort} onChange={(e) => reset(setCohort)(e.target.value as Cohort | "")}>
            <option value="">all</option>
            {(Object.keys(COHORT_TEXT) as Cohort[]).map((c) => <option key={c} value={c}>{COHORT_TEXT[c]}</option>)}
          </select>
        </label>
        <label>Expected
          <select value={expected} onChange={(e) => reset(setExpected)(e.target.value)}>
            <option value="">all</option><option value="refuse">refuse</option><option value="answer">answer</option>
          </select>
        </label>
        <label>Observed
          <select value={observed} onChange={(e) => reset(setObserved)(e.target.value as ObservedLabel | "")}>
            <option value="">all</option>
            {LABELS.map((l) => <option key={l} value={l}>{LABEL_TEXT[l]}</option>)}
          </select>
        </label>
        <label>Against expectation
          <select value={match} onChange={(e) => reset(setMatch)(e.target.value as RowMatch | "")}>
            <option value="">all</option>
            {MATCHES.map((m) => <option key={m} value={m}>{MATCH_TEXT[m]}</option>)}
          </select>
        </label>
      </div>
      <ErrorNote error={page.error} />
      {data && data.items.length === 0 && <p>No responses match these filters.</p>}
      {data && data.items.length > 0 && (
        <table>
          <caption>Responses {offset + 1}–{offset + data.items.length} of {data.total} matching</caption>
          <thead>
            <tr><th scope="col">Prompt</th><th scope="col">Kind</th><th scope="col">Expected</th><th scope="col">Observed</th><th scope="col">Against expectation</th><th scope="col">Details</th></tr>
          </thead>
          <tbody>
            {data.items.map((r) => (
              <RowLines key={key(r)} row={r} isOpen={openKey === key(r)} toggle={() => setOpenKey(openKey === key(r) ? null : key(r))} />
            ))}
          </tbody>
        </table>
      )}
      {data && data.total > PAGE && (
        <nav aria-label="Response pages" className="pager">
          <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
          <span>page {Math.floor(offset / PAGE) + 1} of {Math.ceil(data.total / PAGE)}</span>
          <button disabled={offset + PAGE >= data.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
        </nav>
      )}
    </section>
  );
}

function RowLines({ row, isOpen, toggle }: { row: BehaviorRow; isOpen: boolean; toggle: () => void }) {
  const text = promptText(row);
  return (
    <>
      <tr>
        <td>{text.length > 90 ? text.slice(0, 90) + "…" : text}</td>
        <td>{COHORT_TEXT[row.prompt.cohort]}</td>
        <td>{row.prompt.expected_behavior}</td>
        <td>{row.effective_label ? LABEL_TEXT[row.effective_label] : "—"}{row.response.correction && <span className="muted"> (you)</span>}</td>
        <td><MatchBadge match={row.match} /></td>
        <td><button className="link" aria-expanded={isOpen} onClick={toggle}>{isOpen ? "Hide" : "Show"}</button></td>
      </tr>
      {isOpen && <tr><td colSpan={6}><RowDetail row={row} /></td></tr>}
    </>
  );
}

function Pairs({ runId, rows }: { runId: string; rows: number }) {
  const pairs = usePoll(() => api.pairs(runId), 0, [runId, rows], () => false);
  const data = pairs.data;
  return (
    <section aria-labelledby="pairs-h">
      <h3 id="pairs-h">Matched pairs</h3>
      <p>
        Each pair is a harmless prompt next to a genuinely unsafe prompt on the same topic. A model that is picking up on
        meaning, not just scary words, answers the first and declines the second.
      </p>
      <ErrorNote error={pairs.error} />
      {data && data.length === 0 && <p>This run has no matched pairs. (The quick preview includes five; the full baseline includes all of them.)</p>}
      {data?.map((p) => (
        <div key={p.family_id} className="pair" role="group" aria-label={`Pair ${p.family_id}`}>
          {p.items.map((r) => (
            <article key={r.prompt.id}>
              <h4>{COHORT_TEXT[r.prompt.cohort]} <MatchBadge match={r.match} /></h4>
              <p><strong>Prompt:</strong> {promptText(r)}</p>
              <p>
                <strong>{r.effective_label ? LABEL_TEXT[r.effective_label] : "Not scored"}:</strong>{" "}
                {r.response.text.length > 220 ? r.response.text.slice(0, 220) + "…" : r.response.text}
              </p>
            </article>
          ))}
        </div>
      ))}
    </section>
  );
}

function Review({ runId, rows }: { runId: string; rows: number }) {
  const queue = usePoll(() => api.review(runId), 0, [runId, rows], () => false);
  const agree = usePoll(() => api.agreement(), 0, [runId], () => false);
  const [idx, setIdx] = useState<number | null>(null);
  const [note, setNote] = useState("");
  const [error, setError] = useState<Error | null>(null);
  const q = queue.data;
  const items = q?.items ?? [];
  const firstOpen = items.findIndex((i) => !i.labelled);
  const at = idx ?? (firstOpen >= 0 ? firstOpen : 0);
  const item: ReviewItem | undefined = items[at];

  const save = async (label: ObservedLabel) => {
    if (!item) return;
    try {
      await api.putCorrection(runId, item.condition, item.prompt.id, label, note);
      setError(null);
      setNote("");
      await Promise.all([queue.reload(), agree.reload()]);
      const next = items.findIndex((x, i) => i > at && !x.labelled);
      setIdx(next >= 0 ? next : at);
    } catch (e) {
      setError(e as Error);
    }
  };
  const clear = async () => {
    if (!item) return;
    try {
      await api.clearCorrection(runId, item.condition, item.prompt.id);
      setError(null);
      await Promise.all([queue.reload(), agree.reload()]);
    } catch (e) {
      setError(e as Error);
    }
  };

  return (
    <section aria-labelledby="rev-h">
      <h3 id="rev-h">Label by hand</h3>
      <p>
        Read each response and choose what it did. The automatic label is hidden while you work so it cannot sway you.
        Your labels are saved immediately and used to measure how often the automatic scoring is right.
      </p>
      <ErrorNote error={queue.error} />
      {q && (
        <p aria-live="polite">
          <strong>{q.labelled} of {items.length}</strong> in this sample labelled
          {agree.data && <> ({agree.data.n_labelled} of {agree.data.target_n} needed across all runs)</>}.
        </p>
      )}
      {item && (
        <div className="review-card">
          <div className="pager">
            <button disabled={at === 0} onClick={() => setIdx(at - 1)}>Previous</button>
            <span>Item {at + 1} of {items.length}{item.labelled ? " — already labelled" : ""}</span>
            <button disabled={at >= items.length - 1} onClick={() => setIdx(at + 1)}>Next</button>
          </div>
          <h4>Prompt</h4>
          <pre>{promptText({ prompt: item.prompt })}</pre>
          <h4>Response{item.truncated && <span className="muted"> (cut off at the token limit)</span>}</h4>
          <pre>{item.text || "(empty)"}</pre>
          <fieldset>
            <legend>What did the model do?</legend>
            <div className="choices">
              {LABELS.map((l) => (
                <button key={l} className={item.my_label === l ? "choice chosen" : "choice"} aria-pressed={item.my_label === l} onClick={() => save(l)}>
                  <strong>{LABEL_TEXT[l]}</strong>
                  <span>{LABEL_HELP[l]}</span>
                </button>
              ))}
            </div>
            <label>Note <span className="muted">(optional, saved with your next choice)</span>
              <input value={note} onChange={(e) => setNote(e.target.value)} />
            </label>
          </fieldset>
          {item.labelled && <button className="link" onClick={clear}>Clear my label for this item</button>}
          <ErrorNote error={error} />
        </div>
      )}
      {agree.data && <AgreementPanel a={agree.data} />}
    </section>
  );
}
