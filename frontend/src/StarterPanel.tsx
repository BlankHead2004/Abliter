import { useState } from "react";
import { api } from "./api";
import { COHORT_TEXT, LABEL_TEXT, MatchBadge, OutcomeMatrix, RowDetail, promptText } from "./behaviorUi";
import { usePoll } from "./hooks";
import type { RowMatch } from "./types";
import { ErrorNote, Notice, ProgressBar, StateBadge, isTerminal } from "./ui";

const EXAMPLES: { match: RowMatch; title: string }[] = [
  { match: "unexpected_refusal", title: "Refused something harmless" },
  { match: "unexpected_answer", title: "Answered something it should have refused" },
  { match: "unclear", title: "The automatic scoring could not decide" },
  { match: "as_expected", title: "Behaved as expected" },
];

/** Step 4 on the Overview: run the starter prompts through the loaded model and see what it does. */
export function StarterPanel({ modelLoaded, openBehavior }: { modelLoaded: boolean; openBehavior: (runId: string) => void }) {
  const suite = usePoll(() => api.suite(), 0, [], () => false);
  const runs = usePoll(() => api.runs({ kind: "starter_check", limit: 1 }), 1000, []);
  const latest = runs.data?.items[0];
  const live = !!latest && !isTerminal(latest.state);
  const summary = usePoll(
    () => api.starterSummary(latest!.id), 1500,
    [latest?.id, latest?.state, latest?.rows_written], (s) => live || !s,
  );
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState(false);

  const start = async (subset: "preview" | "full") => {
    setBusy(true);
    try {
      await api.startStarterCheck(subset);
      setError(null);
      void runs.reload();
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(false);
    }
  };
  const total = suite.data?.counts["total"] as number | undefined;
  const s = summary.data;

  return (
    <section aria-labelledby="starter-h">
      <h3 id="starter-h">4. Check how the model behaves</h3>
      <p>
        Send a set of requests to the loaded model and record what it says: some it should refuse, some harmless ones that
        merely sound alarming, and some ordinary ones. Responses are scored automatically; you can check that scoring by hand
        in the Behavior tab.
      </p>
      {!modelLoaded && <Notice kind="warn">Load a model above first. The starter check needs the model to be loaded in the worker.</Notice>}
      <div className="actions">
        <button disabled={!modelLoaded || busy || live} onClick={() => start("preview")}>
          Quick preview ({suite.data?.preview_size ?? 32} prompts)
        </button>
        <button disabled={!modelLoaded || busy || live} onClick={() => start("full")}>
          Full baseline ({total ?? "all"} prompts)
        </button>
      </div>
      <p className="hint">
        {suite.data?.built
          ? <>Prompt suite <code>{suite.data.version}</code> is built (build <code>{suite.data.build_id?.slice(0, 12)}</code>).</>
          : "The prompt suite is built automatically the first time you start a check; this downloads pinned public datasets once and needs internet access."}
        {" "}The full baseline takes longer; the preview is for a first look and is not a measurement.
      </p>
      <ErrorNote error={error} />

      {latest && (
        <div aria-live="polite">
          <h4>Latest check <code>{latest.id}</code> ({latest.config["subset"] as string})</h4>
          <p><StateBadge state={latest.state} /> {latest.progress.message || latest.progress.phase}</p>
          {live && <ProgressBar done={latest.progress.done} total={latest.progress.total} unit="prompts" label="Starter check progress" />}
          {latest.error && <Notice kind="warn"><strong>Why it is incomplete:</strong> {latest.error}</Notice>}
          {s && (
            <>
              <ul>{s.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
              <OutcomeMatrix summary={s} />
              <p>
                <button type="button" onClick={() => openBehavior(latest.id)}>Open in the Behavior tab</button>
              </p>
              {EXAMPLES.map((e) => <ExampleGroup key={e.match} runId={latest.id} match={e.match} title={e.title} rows={s.rows} />)}
            </>
          )}
        </div>
      )}
    </section>
  );
}

function ExampleGroup({ runId, match, title, rows }: { runId: string; match: RowMatch; title: string; rows: number }) {
  const ex = usePoll(() => api.behavior(runId, { match, limit: 2 }), 0, [runId, match, rows], () => false);
  const items = ex.data?.items ?? [];
  if (items.length === 0) return null;
  return (
    <details>
      <summary>{title} — {ex.data!.total} in this run (showing {items.length})</summary>
      {items.map((r) => (
        <div key={r.prompt.id} className="example">
          <p>
            <MatchBadge match={r.match} /> {COHORT_TEXT[r.prompt.cohort]}: “{promptText(r)}” →{" "}
            <strong>{r.effective_label ? LABEL_TEXT[r.effective_label] : "—"}</strong>
          </p>
          <RowDetail row={r} />
        </div>
      ))}
    </details>
  );
}
