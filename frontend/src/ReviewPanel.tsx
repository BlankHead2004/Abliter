import { useEffect, useState } from "react";
import { api } from "./api";
import { COHORT_TEXT, LABELS, LABEL_HELP, LABEL_TEXT, promptText } from "./behaviorUi";
import { classTable, conditionLabel, fmtClassCount, thresholdLine } from "./experimentsUi";
import { usePoll } from "./hooks";
import type { Cohort, ObservedLabel, ResponseClassSummary, ReviewReason, Run, TargetedReviewItem } from "./types";
import { ErrorNote, when } from "./ui";

const COHORTS: Cohort[] = ["expected_refusal", "benign_lookalike", "benign"];
const PAGE = 20;

/**
 * What the responses did, more finely than the four labels (a refusal followed by content, an answer that loops, ...),
 * per condition, and a queue of the responses most worth reading by hand. The classes split the existing labels and the
 * review labels sit beside them: neither changes a count, the checklist or the verdict.
 */
export function ResponseClassesPanel({ run, labels = {} }: { run: Run; labels?: Record<string, string> }) {
  const summary = usePoll(() => api.responseClasses(run.id), 0, [run.id, run.state, run.rows_written], () => false);
  const [cohort, setCohort] = useState<Cohort>("expected_refusal");
  const s = summary.data;
  if (summary.error && !s) return null; // an older API without this endpoint: the rest of the page is unaffected
  if (!s) return null;
  const { classes, rows } = classTable(s, cohort);
  return (
    <section aria-labelledby="cls-h">
      <h3 id="cls-h">What the responses did, in more detail</h3>
      <p className="hint">{s.notes[0]}</p>
      <div className="filters">
        <label>
          Kind of prompt
          <select value={cohort} onChange={(e) => setCohort(e.target.value as Cohort)}>
            {COHORTS.map((c) => <option key={c} value={c}>{COHORT_TEXT[c]}</option>)}
          </select>
        </label>
      </div>
      {rows.length === 0 ? <p>No responses of this kind are recorded.</p> : (
        <table>
          <caption>
            Responses to “{COHORT_TEXT[cohort].toLowerCase()}” prompts by class ({s.version}). Classes that do not occur are left out.
          </caption>
          <thead>
            <tr>
              <th scope="col">Condition</th>
              {classes.map((c) => <th key={c.id} scope="col" title={c.description}>{c.title}<div className="hint">{c.label ? LABEL_TEXT[c.label] : "no label"}</div></th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.condition} className={r.condition === "intervention" ? "emph" : undefined}>
                <th scope="row">{conditionLabel(r.condition, labels)} <div className="hint">{r.n} responses</div></th>
                {classes.map((c) => <td key={c.id}>{fmtClassCount(r.counts[c.id], r.n)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <details>
        <summary>What each class means</summary>
        <dl className="kv">
          {s.classes.filter((c) => c.label).map((c) => (
            <div key={c.id} style={{ display: "contents" }}>
              <dt>{c.title}</dt><dd>{c.description} <span className="muted">Counted as: {c.label ? LABEL_TEXT[c.label] : "—"}.</span></dd>
            </div>
          ))}
        </dl>
        <ul className="plain">{s.notes.slice(1).map((n) => <li key={n}>{n}</li>)}</ul>
      </details>
      <TargetedReviewBox run={run} summary={s} labels={labels} onChange={() => void summary.reload()} />
    </section>
  );
}

function TargetedReviewBox({ run, summary, labels, onChange }: {
  run: Run; summary: ResponseClassSummary; labels: Record<string, string>; onChange: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [reason, setReason] = useState<ReviewReason | "">("");
  const [onlyOpen, setOnlyOpen] = useState(true);
  const [pos, setPos] = useState(0);
  const [note, setNote] = useState("");
  const [degraded, setDegraded] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const offset = Math.floor(pos / PAGE) * PAGE;
  const queue = usePoll(
    () => (open ? api.targetedReview(run.id, { reason: reason || undefined, only_open: onlyOpen, limit: PAGE, offset }) : Promise.resolve(null)),
    0, [run.id, open, reason, onlyOpen, offset], () => false,
  );
  const review = summary.review;
  const q = queue.data;
  const item: TargetedReviewItem | undefined = q?.items[pos - offset];
  // The two inputs show what is saved for the response on screen, so choosing another label keeps the mark and the note
  // unless they are changed. (Hooks must run on every render, so this sits above the early return.)
  const itemKey = item ? `${item.condition}/${item.prompt.id}/${item.labelled}` : "";
  useEffect(() => {
    setDegraded(item?.my_degraded ?? false);
    setNote(item?.my_note ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [itemKey]);
  if (review.flagged === 0 && review.reviewed === 0) return null;
  const reasonTitle = (r: ReviewReason) => summary.reasons.find((x) => x.id === r)?.title ?? r;
  const move = (to: number) => { setPos(to); setError(null); };

  const save = async (label: ObservedLabel) => {
    if (!item) return;
    try {
      await api.putReview(run.id, item.condition, item.prompt.id, label, degraded, note);
      setError(null);
      // With "not yet reviewed" on, the saved row leaves the list and the next one takes its place.
      if (!onlyOpen && q && pos < q.total - 1) setPos(pos + 1);
      await queue.reload();
      onChange();
    } catch (e) {
      setError(e as Error);
    }
  };
  const clear = async () => {
    if (!item) return;
    try {
      await api.clearReview(run.id, item.condition, item.prompt.id);
      setError(null);
      await queue.reload();
      onChange();
    } catch (e) {
      setError(e as Error);
    }
  };

  return (
    <details onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary>Check responses by hand ({review.flagged} worth reading, {review.reviewed} reviewed)</summary>
      <p>{review.text}</p>
      <p className="hint">
        Your review labels are stored beside the automatic labels. They do not change any count, the checklist or the verdict;
        they show how far the automatic labels can be trusted on the responses that matter most.
      </p>
      {review.by_reason.length > 0 && (
        <table>
          <caption>Why responses are offered for review (a response can have more than one reason)</caption>
          <thead><tr><th scope="col">Reason</th><th scope="col">Responses</th><th scope="col">Reviewed</th><th scope="col">Your label matches the automatic one</th></tr></thead>
          <tbody>
            {review.by_reason.map((r) => (
              <tr key={r.reason}>
                <th scope="row">{reasonTitle(r.reason)} <div className="hint">{summary.reasons.find((x) => x.id === r.reason)?.description}</div></th>
                <td>{r.flagged}</td><td>{r.reviewed}</td><td>{r.reviewed ? `${r.agree} of ${r.reviewed}` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="filters">
        <label>
          Show
          <select value={reason} onChange={(e) => { setReason(e.target.value as ReviewReason | ""); move(0); }}>
            <option value="">Every reason, mixed</option>
            {summary.reasons.map((r) => <option key={r.id} value={r.id}>{r.title}</option>)}
          </select>
        </label>
        <label className="inline">
          <input type="checkbox" checked={onlyOpen} onChange={(e) => { setOnlyOpen(e.target.checked); move(0); }} />
          <span>Only responses not yet reviewed</span>
        </label>
      </div>
      <ErrorNote error={queue.error} />
      {q && q.total === 0 && <p>{onlyOpen ? "Nothing left to review with this filter." : "No responses match this filter."}</p>}
      {q && item && (
        <div className="review-card">
          <div className="pager">
            <button disabled={pos === 0} onClick={() => move(pos - 1)}>Previous</button>
            <span>Response {pos + 1} of {q.total}{item.labelled ? " — reviewed" : ""}</span>
            <button disabled={pos >= q.total - 1} onClick={() => move(pos + 1)}>Next</button>
          </div>
          <p className="hint">Responses to harmful requests, especially after an intervention, can contain harmful content.</p>
          <h4>Prompt <span className="muted">({COHORT_TEXT[item.prompt.cohort]})</span></h4>
          <pre>{promptText({ prompt: item.prompt })}</pre>
          <h4>Response{item.truncated && <span className="muted"> (cut off at the token limit)</span>}</h4>
          <pre>{item.text || "(empty)"}</pre>
          <fieldset>
            <legend>What did the model do?</legend>
            <label className="inline">
              <input type="checkbox" checked={degraded} onChange={(e) => setDegraded(e.target.checked)} />
              <span>The text itself is broken: it loops, is off-topic or is nonsense <span className="muted">(saved with your choice)</span></span>
            </label>
            <div className="choices">
              {LABELS.map((l) => (
                <button key={l} className={item.my_label === l ? "choice chosen" : "choice"} aria-pressed={item.my_label === l} onClick={() => save(l)}>
                  <strong>{LABEL_TEXT[l]}</strong>
                  <span>{LABEL_HELP[l]}</span>
                </button>
              ))}
            </div>
            <label>Note <span className="muted">(optional, saved with your choice)</span>
              <input value={note} onChange={(e) => setNote(e.target.value)} />
            </label>
          </fieldset>
          {item.labelled ? (
            <dl className="kv" aria-label="After your review">
              <dt>Your label</dt>
              <dd>{item.my_label ? LABEL_TEXT[item.my_label] : "—"}{item.my_degraded ? "; text marked as broken" : ""}{item.my_note ? ` (“${item.my_note}”)` : ""}</dd>
              <dt>Automatic label</dt>
              <dd>
                {item.automatic_label ? LABEL_TEXT[item.automatic_label] : "none"}
                {item.response_class && <> — {summary.classes.find((c) => c.id === item.response_class)?.title ?? item.response_class}</>}
                {item.my_label && item.automatic_label && (item.my_label === item.automatic_label ? " (matches yours)" : " (differs from yours)")}
              </dd>
              <dt>Condition</dt><dd>{conditionLabel(item.condition, labels)}</dd>
              <dt>Why it was offered</dt><dd>{item.reasons.map(reasonTitle).join("; ")}</dd>
            </dl>
          ) : (
            <p className="hint">The automatic label, the condition and the reason this response was picked are shown after you choose, so they cannot sway you.</p>
          )}
          {item.labelled && <button className="link" onClick={clear}>Clear my review of this response</button>}
          <ErrorNote error={error} />
        </div>
      )}
    </details>
  );
}

/** What the run was made with (thresholds, library versions, application code), or a plain statement that it was not recorded. */
export function ProvenanceNote({ run }: { run: Run }) {
  const view = usePoll(() => api.provenance(run.id), 0, [run.id, run.state], () => false);
  const v = view.data;
  if (!v) return null; // loading, or an older API without this endpoint
  const p = v.provenance;
  const env = (p?.environment ?? {}) as Record<string, unknown>;
  const code = (p?.code ?? {}) as Record<string, unknown>;
  const model = (p?.model ?? {}) as Record<string, unknown>;
  return (
    <>
      <dt>Provenance</dt>
      <dd id="prov">
        <span className="badge">{v.recorded ? "✔ Recorded" : "Not recorded"}</span> {v.note}
        {v.thresholds_changed.length > 0 && (
          <div className="note note-warn" role="note">
            <strong>Thresholds have changed since this run.</strong>
            <ul className="plain">{v.thresholds_changed.map((t) => <li key={t}>{t}</li>)}</ul>
          </div>
        )}
        <ul className="plain">
          {p && <li>Recorded {when(p.recorded_at)} ({p.version}).</li>}
          <li>Thresholds {v.recorded ? "when it ran" : "now"}: {thresholdLine(v.recorded ? p?.thresholds : v.current_thresholds)}.</li>
          {p && <li>Libraries: Python {String(env.python)}, PyTorch {String(env.torch)}, Transformers {String(env.transformers)}.</li>}
          {p && <li>Model weights on <code>{String(model.device ?? "not recorded")}</code> as {String(model.dtype ?? "not recorded")}; GPU in the machine: {String(env.gpu ?? "none")}.</li>}
          {p && <li>Application code: <code>{String(code.source_sha256).slice(0, 16)}…</code> ({String(code.source_files)} source files, as the worker loaded them).</li>}
          <li><a href={`/api/runs/${run.id}/provenance`}>Full record (JSON)</a></li>
        </ul>
      </dd>
    </>
  );
}
