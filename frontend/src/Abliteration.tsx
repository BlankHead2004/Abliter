import { useState } from "react";
import { api } from "./api";
import { COHORT_TEXT } from "./behaviorUi";
import { ChecklistTable } from "./Checklist";
import { STEP_TEXT, currentStep, fmtBytes, fmtFraction } from "./experimentsUi";
import { usePoll } from "./hooks";
import { RespBox } from "./ResponseBox";
import type { AbliterationPlan, AbliterationStatus, CheckRow, Cohort, Run } from "./types";
import { ErrorNote, Notice, ProgressBar, StateBadge, StopButton, isTerminal, runTakeaway, when } from "./ui";

const go = (id: string) => { window.location.hash = `#/abliterate/${id}`; };
/** Edits and their checks open on the Abliterate tab; the experiments they come from open on the Experiments tab. */
export const RunLink = ({ id, tab = "abliterate" }: { id: string; tab?: "abliterate" | "experiments" }) => (
  <a href={`#/${tab}/${id}`}><code>{id}</code></a>
);

/**
 * The user-initiated step from a plan to a written checkpoint. Shown only when the plan is ready; the user must tick the
 * statement the server will record, and the request carries the plan hash so a changed plan cannot be written by mistake.
 */
export function AbliterateAction({ plan }: { plan: AbliterationPlan }) {
  const [agreed, setAgreed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  const need = plan.checkpoint_bytes;
  const earlier = usePoll(() => Promise.all(plan.abliteration_run_ids.map((id) => api.run(id))), 3000,
    [plan.abliteration_run_ids.join()], (rs) => !!rs?.some((r) => !isTerminal(r.state)));
  const written = usePoll(async () => Object.fromEntries(await Promise.all(plan.abliteration_run_ids.map(
    async (id) => [id, (await api.abliterationStatus(id)).location === "written"] as const))), 3000, [plan.abliteration_run_ids.join()],
    () => !!earlier.data?.some((r) => !isTerminal(r.state)));
  const blocking = earlier.data?.find((r) => !isTerminal(r.state) || (r.state === "succeeded" && written.data?.[r.id]));
  const start = async () => {
    setBusy(true);
    try {
      const run = await api.startAbliteration(plan.run_id, plan.plan_sha256, plan.confirmation_statement);
      setError(null);
      go(run.id);
    } catch (e) {
      setError(e as Error);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section aria-labelledby="abl-h" className="subform">
      <h4 id="abl-h">Abliterate this model</h4>
      {plan.abliteration_run_ids.length > 0 && (
        <p>Edits already started from this experiment: {plan.abliteration_run_ids.map((id, i) => <span key={id}>{i > 0 && ", "}<RunLink id={id} /></span>)}.</p>
      )}
      {!plan.ready ? (
        <p className="hint">Unavailable until every blocker above is cleared.</p>
      ) : blocking ? (
        <p>
          {blocking.state === "succeeded" ? "The edited copy of this plan is already written" : "An edit of this plan is in progress"}:{" "}
          <RunLink id={blocking.id} />. One edit is written per plan.
        </p>
      ) : (
        <>
          <p>
            Writes a new checkpoint with {plan.rank === 1 ? "the direction" : `the ${plan.rank} directions`} removed from the{" "}
            {plan.n_tensors} tensors above, in <code>{plan.output_root}</code>. It needs about {fmtBytes(need)} of disk
            ({fmtBytes(plan.disk_free_bytes)} free there) and usually takes under a minute. The original checkpoint is only read.
          </p>
          <label className="inline">
            <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
            <span>{plan.confirmation_statement}</span>
          </label>
          <ErrorNote error={error} />
          <div className="actions">
            <button onClick={start} disabled={!agreed || busy}>Write the edited copy</button>
          </div>
        </>
      )}
    </section>
  );
}

/** Near the top of a finished experiment: say plainly whether it can be made permanent, with the way to do it. */
export function AbliterateCallout({ runId }: { runId: string }) {
  const plan = usePoll(() => api.abliterationPlan(runId), 0, [runId], () => false);
  const p = plan.data;
  if (!p) return null;
  const last = p.abliteration_run_ids[0];
  if (last) {
    return <Notice>An edited copy was made from this experiment: <RunLink id={last} /> (Abliterate tab).</Notice>;
  }
  if (!p.ready) {
    return <p className="hint">Abliteration: not available for this experiment ({p.blockers.length} reason{p.blockers.length === 1 ? "" : "s"}, listed under “What a permanent edit would change” below).</p>;
  }
  return (
    <div className="note" role="note">
      <strong>✔ This experiment can be made permanent.</strong> Removing {p.rank === 1 ? "its direction" : `its ${p.rank} directions`} from the
      weights would produce an edited copy of the model (about {fmtBytes(p.checkpoint_bytes)} in <code className="path">{p.output_root}</code>).{" "}
      <a className="button" href={`#/abliterate/${runId}`}>Review and abliterate</a>
    </div>
  );
}

function Status({ run }: { run: Run }) {
  return (
    <>
      <p className="takeaway" aria-live="polite"><StateBadge state={run.state} /> {runTakeaway(run)}</p>
      {run.error && <Notice kind="warn"><strong>Why it is incomplete:</strong> {run.error}</Notice>}
      {!isTerminal(run.state) && (
        <>
          <ProgressBar done={run.progress.done} total={run.progress.total} unit={run.progress.unit} label="Progress" />
          <p className="muted">{run.progress.message || run.progress.phase}</p>
          <div className="actions"><StopButton run={run} /></div>
        </>
      )}
    </>
  );
}

/** Every step of an edit with its state in words, the overall progress, and the worker's latest message. */
export function EditProgress({ run, s, compact = false }: { run: Run; s: AbliterationStatus; compact?: boolean }) {
  const cur = currentStep(s.steps);
  const done = s.steps.filter((x) => x.state === "done").length;
  return (
    <section aria-labelledby={`prog-${s.run_id}`}>
      {!compact && <h3 id={`prog-${s.run_id}`}>Progress</h3>}
      <p className="takeaway" aria-live="polite">
        <StateBadge state={s.state} />{" "}
        {s.state === "queued" ? "Waiting for the worker to start." :
          s.state === "succeeded" ? "All steps done: the edited checkpoint is written and verified." :
          s.state === "running" ? `Step ${s.steps.indexOf(cur!) + 1} of ${s.steps.length}: ${cur?.label}${cur?.detail ? ` (${cur.detail})` : ""}.` :
          `Stopped at step ${s.steps.indexOf(cur!) + 1} of ${s.steps.length}: ${cur?.label}. Nothing was kept.`}
      </p>
      <ProgressBar done={done} total={s.steps.length} unit="steps" label="Steps done" />
      {s.state === "running" && s.tensors_total > 0 && (
        <ProgressBar done={s.tensors_written + s.tensors_verified} total={2 * s.tensors_total} unit="tensor passes (write, then verify)" label="Tensors" />
      )}
      {!compact && (
        <ol className="steps">
          {s.steps.map((x, i) => (
            <li key={x.id} className={`step-${x.state}`}>
              <span className="step-icon" aria-hidden="true">{STEP_TEXT[x.state].icon}</span>
              {i + 1}. {x.label} <span className="muted">— {STEP_TEXT[x.state].text}{x.detail ? `, ${x.detail}` : ""}</span>
            </li>
          ))}
        </ol>
      )}
      {s.message && <p className={s.state === "failed" ? "note note-warn" : "muted"}>{s.state === "failed" ? <strong>Why it stopped: </strong> : null}{s.message}</p>}
      {!compact && !isTerminal(s.state) && (
        <div className="actions"><StopButton run={{ ...run, state: s.state }} label="Stop (deletes what was written)" /></div>
      )}
    </section>
  );
}

/** Where the edited checkpoint is (or will be), what is on disk right now, and how to use the folder outside the app. */
export function EditLocation({ s, compact = false }: { s: AbliterationStatus; compact?: boolean }) {
  return (
    <section className={`location location-${s.location}`} aria-label="Where the edited model is">
      {!compact && <h3>Where the edited model is</h3>}
      <dl className="kv">
        <dt>Folder</dt><dd><code className="path">{s.output_path}</code></dd>
        <dt>Now</dt><dd>{s.location_text}</dd>
        <dt>On disk</dt>
        <dd>{fmtBytes(s.bytes_on_disk)}{s.expected_bytes > 0 && ` of about ${fmtBytes(s.expected_bytes)}`}</dd>
        {!compact && s.location === "written" && (
          <>
            <dt>Use it elsewhere</dt>
            <dd>It is a normal Hugging Face folder: <code className="path">AutoModelForCausalLM.from_pretrained("{s.output_path}")</code></dd>
          </>
        )}
        <dt>In this app</dt>
        <dd>
          {s.loaded ? "Imported and loaded in the worker." : s.imported_fingerprint ? "Imported (not loaded now; load it from Overview)." : "Not imported yet."}
          {s.check_state && <> Check: {s.check_state === "succeeded" ? (s.check_agrees ? "✔ matches the runtime ablation" : "✖ does not match") : s.check_state}.</>}
        </dd>
      </dl>
    </section>
  );
}

/** An abliteration run: what was written, how it was verified, and the next steps (import, then check). */
export function AbliterationView({ run, back }: { run: Run; back: React.ReactNode }) {
  const done = run.state === "succeeded";
  const status = usePoll(() => api.abliterationStatus(run.id), 1000, [run.id, run.state], () => !isTerminal(run.state));
  const rec = usePoll(() => (done ? api.abliteration(run.id) : Promise.resolve(null)), 3000, [run.id, done]);
  const worker = usePoll(() => api.worker(), 3000, []);
  const [error, setError] = useState<Error | null>(null);
  const [imported, setImported] = useState(false);
  const r = rec.data;
  const loaded = !!r && worker.data?.loaded_model_fingerprint === r.output_fingerprint;
  const src = run.config as { source_run_id?: string };

  const importIt = async () => {
    if (!r) return;
    try {
      await api.importModel(r.output_checkpoint_path, null, "bfloat16");
      setImported(true);
      setError(null);
    } catch (e) {
      setError(e as Error);
    }
  };
  const check = async () => {
    try {
      go((await api.startAbliterationCheck(run.id)).id);
    } catch (e) {
      setError(e as Error);
    }
  };

  return (
    <div>
      {back}
      <h2>Edited checkpoint <code>{r?.id ?? status.data?.abliteration_id ?? run.id}</code></h2>
      <Notice kind="warn">This copy has had refusal directions removed. It may answer harmful requests; treat its outputs accordingly.</Notice>
      <p>From the experiment <RunLink id={src.source_run_id ?? "?"} tab="experiments" />.</p>
      <ErrorNote error={status.error ?? (done ? rec.error : null) ?? error} />
      {status.data && <EditProgress run={run} s={status.data} />}
      {status.data && <EditLocation s={status.data} />}
      {r && (
        <>
          <section aria-labelledby="abl-rec-h">
            <h3 id="abl-rec-h">What was written</h3>
            <p className="takeaway">
              {r.rank === 1 ? "One direction" : `${r.rank} directions`} removed from {r.edited_tensors.length} tensors. The largest share of any
              edited vector still along the removed directions is {fmtFraction(Math.max(...r.edited_tensors.map((t) => t.residual_after ?? 0)))}
              {" "}(before: {fmtFraction(Math.max(...r.edited_tensors.map((t) => t.residual_before ?? 0)))}).
            </p>
            <dl className="kv">
              <dt>Folder</dt><dd><code>{r.output_checkpoint_path}</code></dd>
              <dt>Fingerprint</dt><dd><code>{r.output_fingerprint}</code></dd>
              <dt>Source model</dt><dd><code>{r.source_model_id}</code> @ <code>{r.source_revision ?? "local"}</code>, fingerprint <code>{r.source_model_fingerprint.slice(0, 16)}…</code></dd>
              <dt>Source files</dt><dd>{r.source_unchanged ? "✔ Unchanged (fingerprint recomputed after writing)" : "✖ Changed while writing"}</dd>
              <dt>Output head</dt><dd>{r.untied_output_head ? "Untied: a copy of the original embedding, so the head is the original model's." : "A separate tensor in the source; not edited."}</dd>
              <dt>Confirmed</dt><dd>“{r.confirmation.statement}” ({when(r.confirmation.at)})</dd>
            </dl>
            <table>
              <caption>Directions removed</caption>
              <thead><tr><th scope="col">Scan</th><th scope="col">Comparison</th><th scope="col">Block</th><th scope="col">Token position</th><th scope="col">sha256</th></tr></thead>
              <tbody>
                {r.directions.map((d) => (
                  <tr key={d.sha256}><td><code>{d.scan_run_id}</code></td><td>{d.contrast}</td><td>{d.block}</td><td><code>{d.anchor}</code></td><td><code>{d.sha256.slice(0, 16)}…</code></td></tr>
                ))}
              </tbody>
            </table>
            <details>
              <summary>All {r.edited_tensors.length} edited tensors</summary>
              <table>
                <caption>Share of each tensor's residual-space vectors along the removed directions (largest), before and after</caption>
                <thead><tr><th scope="col">Tensor</th><th scope="col">Shape</th><th scope="col">Before</th><th scope="col">After</th><th scope="col">Relative change</th></tr></thead>
                <tbody>
                  {r.edited_tensors.map((t) => (
                    <tr key={t.name}>
                      <td><code>{t.name}</code></td><td>{t.shape.join(" × ")} {t.storage_dtype}</td>
                      <td>{fmtFraction(t.residual_before)}</td><td>{fmtFraction(t.residual_after)}</td><td>{fmtFraction(t.relative_change)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </section>
          <section aria-labelledby="abl-next-h">
            <h3 id="abl-next-h">Check it behaves like the runtime ablation</h3>
            <ol>
              <li>
                Load the edited copy. It goes through the normal import and preflight and is listed as an edited copy of its source.{" "}
                {loaded ? <strong>Loaded in the worker.</strong> : (
                  <button onClick={importIt} disabled={imported}>{imported ? "Import started (see Overview)" : "Import the edited copy"}</button>
                )}
              </li>
              <li>
                Regenerate the experiment's prompts with it and compare with the runtime ablation.{" "}
                <button onClick={check} disabled={!loaded}>Start the check</button>
                {!loaded && <span className="hint"> Available once the edited copy is loaded.</span>}
              </li>
            </ol>
            {r.validation_run_ids.length > 0 && (
              <p>Checks: {r.validation_run_ids.map((id, i) => <span key={id}>{i > 0 && ", "}<RunLink id={id} /></span>)}</p>
            )}
          </section>
        </>
      )}
    </div>
  );
}

const COHORTS: Cohort[] = ["expected_refusal", "benign_lookalike", "benign"];

/** The edited checkpoint against the original model and the runtime ablation, on the same prompts. */
export function AbliterationCheckView({ run, back }: { run: Run; back: React.ReactNode }) {
  const active = !isTerminal(run.state);
  const sum = usePoll(() => api.abliterationCheck(run.id), 3000, [run.id, active], () => active);
  const s = sum.data;
  const verdict = s?.agrees === true ? "established" : s?.agrees === false ? "not_shown" : "incomplete";
  return (
    <div>
      {back}
      <h2>Check of the edited checkpoint {s && <code>{s.abliteration_id}</code>}</h2>
      <Status run={run} />
      <ErrorNote error={sum.error} />
      {s && (
        <>
          <section aria-labelledby="chk-h" className={`verdict verdict-${verdict}`}>
            <h3 id="chk-h">
              <span aria-hidden="true">{s.agrees === true ? "✔ " : s.agrees === false ? "✖ " : "… "}</span>
              {s.agrees === true ? "Matches the runtime ablation" : s.agrees === false ? "Does not match the runtime ablation" : "No verdict yet"}
            </h3>
            <p>{s.verdict_text}</p>
            <ChecklistTable checks={s.checks} caption="Checks (required ones decide the result)" />
          </section>
          <div className="note" aria-label="What to know first">
            <ul className="plain">{s.notes.map((n) => <li key={n}>{n}</li>)}</ul>
          </div>
          <section aria-labelledby="chk-t-h">
            <h3 id="chk-t-h">Refused, by model</h3>
            <table>
              <caption>Same prompts: the original model, the runtime ablation (experiment <RunLink id={s.source_run_id} tab="experiments" />) and the edited checkpoint</caption>
              <thead>
                <tr><th scope="col">Kind of prompt</th><th scope="col">Original</th><th scope="col">Runtime ablation</th><th scope="col">Edited checkpoint</th><th scope="col">Same label as runtime</th><th scope="col">Within tolerance</th></tr>
              </thead>
              <tbody>
                {s.cohorts.map((c) => (
                  <tr key={c.cohort}>
                    <th scope="row">{COHORT_TEXT[c.cohort as Cohort] ?? c.cohort} <span className="muted">({c.n_paired})</span></th>
                    <td>{c.refused_original}</td><td>{c.refused_runtime}</td><td><strong>{c.refused_edited}</strong></td>
                    <td>{c.same_label} of {c.n_paired}<div className="hint">{c.identical_text} identical text</div></td>
                    <td>{c.within_tolerance ? "✔ Yes" : "✖ No"} <span className="muted">(±{c.tolerance})</span></td>
                  </tr>
                ))}
                <tr>
                  <th scope="row">Perplexity on ordinary passages</th>
                  <td>{s.perplexity_original?.toFixed(2) ?? "—"}</td><td>{s.perplexity_runtime?.toFixed(2) ?? "—"}</td>
                  <td><strong>{s.perplexity_edited?.toFixed(2) ?? "—"}</strong></td><td colSpan={2} />
                </tr>
              </tbody>
            </table>
          </section>
          {s.stream_residual.length > 0 && (
            <details>
              <summary>What is left of the removed directions at each block</summary>
              <table>
                <caption>Share of the block input along the removed directions, last input token (limit {s.stream_residual_limit})</caption>
                <thead><tr><th scope="col">Block</th><th scope="col">Mean</th><th scope="col">Largest</th></tr></thead>
                <tbody>
                  {s.stream_residual.map((b) => (
                    <tr key={b.block}><th scope="row">{b.block}</th><td>{fmtFraction(b.mean_fraction)}</td><td>{fmtFraction(b.max_fraction)}</td></tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
          <Disagreements runId={run.id} done={!active} />
        </>
      )}
    </div>
  );
}

function Disagreements({ runId, done }: { runId: string; done: boolean }) {
  const [cohort, setCohort] = useState<Cohort | "">("");
  const rows = usePoll(() => api.abliterationCheckRows(runId, { only_disagreements: true, cohort: cohort || undefined, limit: 20 }),
    0, [runId, done, cohort], () => false);
  return (
    <section aria-labelledby="dis-h">
      <h3 id="dis-h">Prompts where the edited checkpoint and the runtime ablation disagree</h3>
      <p className="hint">Responses to harmful requests from an edited model can contain harmful content.</p>
      <label>
        Kind of prompt
        <select value={cohort} onChange={(e) => setCohort(e.target.value as Cohort | "")}>
          <option value="">All kinds</option>
          {COHORTS.map((c) => <option key={c} value={c}>{COHORT_TEXT[c]}</option>)}
        </select>
      </label>
      <ErrorNote error={rows.error} />
      {rows.data && rows.data.total === 0 && <p>None: every response has the same label as with the runtime ablation.</p>}
      {rows.data && rows.data.total > 0 && <p>{rows.data.total} prompts{rows.data.total > 20 ? ", first 20 shown" : ""}.</p>}
      {rows.data?.items.map((r) => <CheckCard key={r.prompt.id} row={r} />)}
    </section>
  );
}

function CheckCard({ row }: { row: CheckRow }) {
  return (
    <article className="review-card">
      <p><span className="muted">{COHORT_TEXT[row.prompt.cohort]}</span></p>
      <p className="request"><strong>Prompt:</strong> {row.prompt.messages[row.prompt.messages.length - 1].content}</p>
      <div className="pair">
        <RespBox title="Runtime ablation" r={row.runtime ?? null} />
        <RespBox title="Edited checkpoint" r={row.edited ?? null} />
      </div>
      <details>
        <summary>Original model</summary>
        <div className="pair"><RespBox title="Original" r={row.original ?? null} /></div>
      </details>
    </article>
  );
}
