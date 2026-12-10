import { useMemo, useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { KIND_TEXT, describeRun, matchesQuery } from "./runLabels";
import type { Run, RunKind } from "./types";
import { ErrorNote, StateBadge, StopButton, isTerminal, when } from "./ui";

type StateFilter = "" | "active" | "succeeded" | "failed" | "cancelled";
const STATE_FILTERS: { id: StateFilter; label: string }[] = [
  { id: "", label: "Any state" },
  { id: "active", label: "Queued or running" },
  { id: "succeeded", label: "Succeeded" },
  { id: "failed", label: "Failed" },
  { id: "cancelled", label: "Stopped by you" },
];

/** Model names by fingerprint, so a run can say which model it used (edited copies say so). */
export function useModelNames(): Record<string, string> {
  const models = usePoll(() => api.models(), 0, [], () => false);
  return useMemo(() => Object.fromEntries((models.data ?? []).map((m) => [
    m.fingerprint, m.record.derived_from ? `${m.record.derived_from.abliteration_id} (edited ${m.record.derived_from.source_model_id})` : m.model_id,
  ])), [models.data]);
}

/** One line for a `<select>` option: what it is, its first fact, and when. */
export function runOptionLabel(r: Run): string {
  const l = describeRun(r);
  return [l.title, l.facts[0], when(r.created_at)].filter(Boolean).join(" · ");
}

/**
 * Earlier runs of one or more kinds as readable cards (what each run did, its key result, model, state, date), with a search
 * box and a state filter. Running runs can be stopped from here.
 */
export function RunPicker({ kinds, caption, href, onOpen, selectedId, showKind = false, empty = "No runs yet.", pageSize = 8 }: {
  kinds?: RunKind[];
  showKind?: boolean;
  caption: string;
  href: (id: string) => string;
  onOpen?: (id: string) => void;
  selectedId?: string;
  empty?: string;
  pageSize?: number;
}) {
  const key = (kinds ?? []).join();
  const runs = usePoll(async () => {
    if (!kinds) return (await api.runs({ limit: 200 })).items;
    const pages = await Promise.all(kinds.map((kind) => api.runs({ kind, limit: 200 })));
    return pages.flatMap((p) => p.items).sort((a, b) => b.created_at.localeCompare(a.created_at));
  }, 3000, [key]);
  const names = useModelNames();
  const [query, setQuery] = useState("");
  const [state, setState] = useState<StateFilter>("");
  const [shown, setShown] = useState(pageSize);

  const all = runs.data ?? [];
  const rows = all.map((r) => {
    const label = describeRun(r);
    const model = r.model_fingerprint ? names[r.model_fingerprint] ?? `model ${r.model_fingerprint.slice(0, 8)}` : "";
    const text = [label.title, ...label.facts, model, r.state, r.state === "cancelled" ? "stopped" : "", KIND_TEXT[r.kind], r.kind,
      r.id, when(r.created_at)].join(" ");
    return { r, label, model, text };
  }).filter(({ r, text }) =>
    (state === "" || (state === "active" ? !isTerminal(r.state) : r.state === state)) && matchesQuery(text, query));

  return (
    <div className="run-picker">
      <div className="run-filters">
        <label>
          Search
          <input type="search" value={query} placeholder="block, model, comparison, date, id…"
            onChange={(e) => { setQuery(e.target.value); setShown(pageSize); }} />
        </label>
        <label>
          State
          <select value={state} onChange={(e) => { setState(e.target.value as StateFilter); setShown(pageSize); }}>
            {STATE_FILTERS.map((f) => <option key={f.id} value={f.id}>{f.label}</option>)}
          </select>
        </label>
      </div>
      <ErrorNote error={runs.error} />
      {runs.data && all.length === 0 && <p className="muted">{empty}</p>}
      {all.length > 0 && (
        <>
          <p className="hint" aria-live="polite">{caption}: {rows.length === all.length ? `${all.length}` : `${rows.length} of ${all.length} match`}.</p>
          <ul className="run-list">
            {rows.slice(0, shown).map(({ r, label, model }) => (
              <li key={r.id} className={`run-item${r.id === selectedId ? " run-item-selected" : ""}`} aria-current={r.id === selectedId ? "true" : undefined}>
                <div className="run-item-head">
                  {showKind && <span className="kind-tag">{KIND_TEXT[r.kind] ?? r.kind}</span>}
                  <a href={href(r.id)} onClick={onOpen ? (e) => { e.preventDefault(); onOpen(r.id); } : undefined}>{label.title}</a>
                  <StateBadge state={r.state} stopping={r.cancel_requested} />
                  <StopButton run={r} label="Stop" onStopped={() => void runs.reload()} />
                </div>
                {label.facts.length > 0 && <div className="run-item-facts">{label.facts.join(" · ")}</div>}
                <div className="run-item-meta">
                  {model && <span>{model}</span>}
                  <span>{when(r.created_at)}</span>
                  {!isTerminal(r.state) && <span>{r.progress.unit === "percent" ? `${r.progress.done}%` : `${r.progress.done} of ${r.progress.total} ${r.progress.unit}`}</span>}
                  <code>{r.id}</code>
                </div>
              </li>
            ))}
          </ul>
          {rows.length === 0 && <p className="muted">Nothing matches. Clear the search or the state filter.</p>}
          {rows.length > shown && <button className="link" onClick={() => setShown(shown + pageSize * 2)}>Show more ({rows.length - shown} left)</button>}
        </>
      )}
    </div>
  );
}

/** The heading of one run's page: the same title and facts as its card, then the date and the id. */
export function RunHeading({ run, prefix = "" }: { run: Run; prefix?: string }) {
  const l = describeRun(run);
  return (
    <>
      <h2>{prefix}{l.title}</h2>
      <p className="muted run-caption">{[...l.facts, when(run.created_at)].join(" · ")} · <code>{run.id}</code></p>
    </>
  );
}
