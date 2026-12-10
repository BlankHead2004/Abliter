import { useState } from "react";
import { AbliterationCheckView, AbliterationView, EditLocation, EditProgress, RunLink } from "./Abliteration";
import { api } from "./api";
import { AbliterationPlanView } from "./EvidencePanel";
import { candidateAction, fmtBytes } from "./experimentsUi";
import { usePoll } from "./hooks";
import { matchesQuery } from "./runLabels";
import { RunHeading } from "./RunPicker";
import type { AbliterationCandidate, AbliterationStatus, Run } from "./types";
import { ErrorNote, Notice, isTerminal, when } from "./ui";

/** The Abliterate tab: which experiments can become a permanent edit, the review-and-confirm page, and every edited copy. */
export function AbliterateTab({ runId }: { runId?: string }) {
  return runId ? <AbliterateRun runId={runId} /> : <Landing />;
}

const back = <p><a href="#/abliterate">← Abliterate</a></p>;

function AbliterateRun({ runId }: { runId: string }) {
  const poll = usePoll(() => api.run(runId), 1000, [runId], (r) => !r || !isTerminal(r.state));
  const run = poll.data;
  if (poll.error && !run) return <div>{back}<ErrorNote error={poll.error} /></div>;
  if (!run) return <p>Loading run {runId}…</p>;
  if (run.kind === "abliteration") return <AbliterationView run={run} back={back} />;
  if (run.kind === "abliteration_check") return <AbliterationCheckView run={run} back={back} />;
  if (run.kind === "intervention") return <Review run={run} />;
  return (
    <div>
      {back}
      <Notice kind="warn">Run <code>{run.id}</code> is a {run.kind} run; only an experiment (intervention run) can be abliterated.</Notice>
    </div>
  );
}

function Review({ run }: { run: Run }) {
  return (
    <div>
      {back}
      <RunHeading run={run} prefix="Abliterate from: " />
      <p className="takeaway">
        Review what the edit changes, tick the statement, and start it. The worker writes a new checkpoint; the original files are only
        read. The full evidence is on the <RunLink id={run.id} tab="experiments" /> page.
      </p>
      <Notice kind="warn">An edited model may answer harmful requests that the original refuses. Treat its outputs accordingly.</Notice>
      <AbliterationPlanView runId={run.id} done={isTerminal(run.state)} actionFirst />
    </div>
  );
}

function Landing() {
  const ov = usePoll(() => api.abliterationOverview(), 2000, []);
  const [query, setQuery] = useState("");
  const o = ov.data;
  const ready = o?.candidates.filter((c) => c.ready) ?? [];
  const edits = (o?.edits ?? []).filter((e) => matchesQuery(
    [e.abliteration_id, e.run_id, e.source_run_id, e.source_model_id, e.state, e.location, when(e.created_at)].join(" "), query));
  const candidates = (o?.candidates ?? []).filter((c) => matchesQuery(
    [c.run_id, c.model_id, c.method, c.split, c.directions_text, c.verdict, c.ready ? "ready" : "not ready", when(c.created_at)].join(" "), query));
  return (
    <div>
      <h2>Abliterate</h2>
      <p className="takeaway">
        Save a permanent copy of a model with the refusal direction(s) removed from its weights. Optional, only when you start it, and the
        original model is never changed.
      </p>
      <Notice kind="warn">An edited model may answer harmful requests that the original refuses. Treat its outputs accordingly.</Notice>
      <section aria-labelledby="how-h">
        <h3 id="how-h">How it works</h3>
        <ol>
          <li>Show that removing the direction works: a <strong>held-out ablation</strong> with the paper preset whose verdict is
            <em> Established</em> (made on the <a href="#/experiments">Experiments</a> tab).</li>
          <li>Pick that experiment below, review the plan (which tensors change, disk needed) and confirm.</li>
          <li>The worker writes the edited copy, verifies it, and moves it into its folder. Progress is shown step by step.</li>
          <li>Load the copy and run the check: it regenerates the experiment's prompts and compares with the runtime ablation.</li>
        </ol>
        {o && (
          <p>
            Edited models are saved in <code className="path">{o.output_root}</code> ({fmtBytes(o.disk_free_bytes)} free), one folder per edit,
            named after the edit (<code>abl_…</code>).
          </p>
        )}
      </section>
      <ErrorNote error={ov.error} />
      {o && (o.edits.length > 0 || o.candidates.length > 0) && (
        <div className="run-filters">
          <label>
            Search edited models and experiments
            <input type="search" value={query} placeholder="abl_…, block, model, verdict, date…" onChange={(e) => setQuery(e.target.value)} />
          </label>
        </div>
      )}
      {o && <Edits edits={edits} all={o.edits} />}
      {o && (
        <section aria-labelledby="cand-h">
          <h3 id="cand-h">Experiments that can be abliterated</h3>
          <p>
            {ready.length === 0
              ? "None yet. Every finished experiment is listed with what it still needs."
              : `${ready.length} of ${o.candidates.length} finished experiments are ready.`}
          </p>
          {o.candidates.length === 0 ? (
            <p className="muted">No finished experiments. Run a held-out ablation on the <a href="#/experiments">Experiments</a> tab first.</p>
          ) : (
            <table>
              <caption>Finished experiments, ready ones first{query && ` (${candidates.length} of ${o.candidates.length} match)`}</caption>
              <thead>
                <tr><th scope="col">Experiment</th><th scope="col">What it removed</th><th scope="col">Verdict</th><th scope="col">Can it be abliterated?</th><th scope="col">Action</th></tr>
              </thead>
              <tbody>{candidates.map((c) => <CandidateRow key={c.run_id} c={c} edits={o.edits} />)}</tbody>
            </table>
          )}
        </section>
      )}
    </div>
  );
}

function CandidateRow({ c, edits }: { c: AbliterationCandidate; edits: AbliterationStatus[] }) {
  const act = candidateAction(c, edits);
  return (
    <tr>
      <th scope="row"><RunLink id={c.run_id} tab="experiments" /><div className="hint">{c.model_id}, {when(c.created_at)}</div></th>
      <td>{c.method === "ablation" ? "Ablation" : "Addition"}, {c.split} split<div className="hint">{c.directions_text}</div></td>
      <td>{c.verdict.replace("_", " ")}</td>
      <td>
        {c.ready ? "✔ Ready" : (
          <details>
            <summary>✖ Not ready ({c.blockers.length} reason{c.blockers.length === 1 ? "" : "s"})</summary>
            <ul className="plain">{c.blockers.map((b) => <li key={b}>{b}</li>)}</ul>
          </details>
        )}
      </td>
      <td>
        {act.kind === "open" && <>Already edited: <RunLink id={act.editId!} /></>}
        {act.kind === "review" && <a className="button" href={`#/abliterate/${c.run_id}`}>Review and abliterate</a>}
        {act.kind === "blocked" && <span className="muted">—</span>}
      </td>
    </tr>
  );
}

function Edits({ edits, all }: { edits: AbliterationStatus[]; all: AbliterationStatus[] }) {
  return (
    <section aria-labelledby="edits-h">
      <h3 id="edits-h">Edited models{edits.length !== all.length && <span className="muted"> ({edits.length} of {all.length} match)</span>}</h3>
      {all.length === 0 ? <p className="muted">None yet.</p> : edits.map((e) => (
        <article key={e.run_id} className="review-card">
          <h4>
            <a href={`#/abliterate/${e.run_id}`}>{e.abliteration_id}</a>{" "}
            <span className="muted">from experiment <RunLink id={e.source_run_id} tab="experiments" />, {e.source_model_id}, {when(e.created_at)}</span>
          </h4>
          <EditProgress run={{ id: e.run_id, state: e.state, cancel_requested: false } as Run} s={e} compact />
          <EditLocation s={e} compact />
        </article>
      ))}
    </section>
  );
}
