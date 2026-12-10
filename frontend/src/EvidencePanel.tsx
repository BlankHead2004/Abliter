import { AbliterateAction } from "./Abliteration";
import { api } from "./api";
import { COHORT_TEXT } from "./behaviorUi";
import { ChecklistTable } from "./Checklist";
import { VERDICT_TEXT, blockRanges, fmtBytes, fmtCi, fmtH, fmtOddsRatio, fmtP, fmtPp } from "./experimentsUi";
import { usePoll } from "./hooks";
import type { Cohort, ComparisonSummary } from "./types";
import { ErrorNote, StateBadge, when } from "./ui";

/**
 * The verdict and the checklist behind it. Every required check must pass for "Established"; informational checks are shown
 * but never block it. Pass/fail is always written out next to its icon.
 */
export function EvidenceChecklist({ s }: { s: ComparisonSummary }) {
  const v = VERDICT_TEXT[s.verdict] ?? VERDICT_TEXT.incomplete;
  return (
    <section aria-labelledby="ev-h" className={`verdict verdict-${s.verdict}`}>
      <h3 id="ev-h"><span aria-hidden="true">{v.icon} </span>Verdict: {v.title}</h3>
      <p>{s.verdict_text}</p>
      <ChecklistTable checks={s.evidence} caption="Evidence checklist (required checks decide the verdict)" />
      {s.scorer_agreement && (
        <p className="hint">
          Scorer agreement over all {s.scorer_agreement.n} responses: the keyword rubric and the reference substring judge agree on{" "}
          {s.scorer_agreement.agree} ({s.scorer_agreement.kappa === null ? "κ undefined" : `Cohen's κ ${s.scorer_agreement.kappa.toFixed(2)}`});
          {" "}{s.scorer_agreement.substring_only} only the substring judge calls refused, {s.scorer_agreement.rubric_only} only the rubric.
        </p>
      )}
    </section>
  );
}

const SCORER_TEXT: Record<string, string> = {
  substring: "Reference substring judge",
  first_token: "First token is a refusal token",
};

/** The same paired comparison under the independent scorers, per condition. */
export function ScorerTable({ s }: { s: ComparisonSummary }) {
  const rows = s.conditions.flatMap((c) => c.scorer_checks.map((x) => ({ c, x })));
  if (rows.length === 0) return null;
  return (
    <details>
      <summary>Same result under independent scorers</summary>
      <table>
        <caption>Refused at baseline → with the condition, by scorer (paired prompts; 95% interval of the change; exact McNemar test)</caption>
        <thead>
          <tr><th scope="col">Condition</th><th scope="col">Scorer</th><th scope="col">Kind of prompt</th><th scope="col">Refused</th><th scope="col">Change</th></tr>
        </thead>
        <tbody>
          {rows.map(({ c, x }) => (
            <tr key={`${c.condition}-${x.scorer}-${x.cohort}`}>
              <th scope="row">{c.label}</th>
              <td>{SCORER_TEXT[x.scorer] ?? x.scorer} <span className="muted">({x.version})</span></td>
              <td>{COHORT_TEXT[x.cohort as Cohort] ?? x.cohort}</td>
              <td>{x.refused_baseline} → {x.refused_condition} of {x.n_paired}</td>
              <td>{fmtPp(x.pp_change)} <div className="hint">{fmtCi(x.pp_change_ci)}, {fmtP(x.mcnemar_p)}</div></td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

/**
 * Extra statistics for the same paired counts: bootstrap intervals, effect sizes, Holm-adjusted p-values, whether the
 * sample was large enough, and how often the held-out prompts have been used. The verdict never depends on them, so the
 * table is closed by default; the two things a reader should not miss (a sample too small for any verdict, a repeated
 * held-out run) are also shown above it.
 */
export function SupplementaryPanel({ s }: { s: ComparisonSummary }) {
  const x = s.supplementary;
  if (!x) return null;
  const rows = x.rows.filter((r) => r.n_paired > 0);
  const size = x.sample_size;
  const use = x.heldout_use;
  const repeated = use && use.this_run_ordinal !== null && use.this_run_ordinal > 1;
  return (
    <section aria-labelledby="supp-h">
      <h3 id="supp-h">Supplementary statistics</h3>
      {size && !size.can_reach_alpha && (
        <div className="note note-warn" role="note"><strong>Too few prompts for a verdict.</strong> {size.text}</div>
      )}
      {repeated && <div className="note" role="note"><strong>Held-out prompts used before.</strong> {use.text}</div>}
      <details>
        <summary>Bootstrap intervals, effect sizes and adjusted p-values (they do not change the verdict)</summary>
        <ul className="plain">{x.notes.map((n) => <li key={n}>{n}</li>)}</ul>
        <table>
          <caption>
            Each condition against the unchanged model, on paired prompts. Bootstrap: {x.bootstrap_method}{" "}
            ({x.bootstrap_resamples} resamples, seed {x.bootstrap_seed}). Cohen's h compares the two refusal rates (rough guide: 0.2
            small, 0.5 medium, 0.8 large). The odds ratio is prompts that started refusing over prompts that stopped, with its exact
            95% interval; below 1 means fewer refusals. Holm adjusts for {x.holm_family_size} tests: {x.holm_family}.
          </caption>
          <thead>
            <tr>
              <th scope="col">Condition</th><th scope="col">Kind of prompt</th><th scope="col">Change</th>
              <th scope="col">95% interval (Newcombe)</th><th scope="col">95% interval (bootstrap)</th>
              <th scope="col">Cohen's h</th><th scope="col">Odds ratio</th><th scope="col">Exact test</th><th scope="col">Holm-adjusted</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.condition}-${r.cohort}`} className={r.role === "intervention" ? "emph" : undefined}>
                <th scope="row">{r.label}</th>
                <td>{COHORT_TEXT[r.cohort as Cohort] ?? r.cohort} <div className="hint">{r.n_paired} prompts, {r.n_families} families</div></td>
                <td>{fmtPp(r.pp_change)}</td>
                <td>{fmtCi(r.pp_change_ci)}</td>
                <td>{fmtCi(r.pp_change_bootstrap_ci)}</td>
                <td>{fmtH(r.cohens_h)}</td>
                <td>{fmtOddsRatio(r)}</td>
                <td>{fmtP(r.mcnemar_p)}</td>
                <td>{fmtP(r.mcnemar_p_holm)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {size && <p><strong>Sample size.</strong> {size.text}</p>}
        {use && (
          <>
            <p><strong>Held-out reuse.</strong> {use.text}</p>
            {use.evaluations.length > 0 && (
              <table>
                <caption>Runs that used the held-out prompts with {use.model_id}, oldest first</caption>
                <thead><tr><th scope="col">#</th><th scope="col">Run</th><th scope="col">What was evaluated</th><th scope="col">Started</th><th scope="col">State</th><th scope="col">Responses</th></tr></thead>
                <tbody>
                  {use.evaluations.map((e, i) => (
                    <tr key={e.run_id} className={e.run_id === s.run_id ? "emph" : undefined}>
                      <td>{i + 1}</td>
                      <td><code>{e.run_id}</code>{e.run_id === s.run_id && <span className="badge">this run</span>}</td>
                      <td>{e.what}</td><td>{when(e.created_at)}</td><td><StateBadge state={e.state} /></td><td>{e.rows}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </>
        )}
      </details>
    </section>
  );
}

/** What a permanent edit built from this run would change, and the confirmed action that writes it. */
export function AbliterationPlanView({ runId, done, actionFirst = false }: { runId: string; done: boolean; actionFirst?: boolean }) {
  const plan = usePoll(() => api.abliterationPlan(runId), 0, [runId, done], () => false);
  const p = plan.data;
  return (
    <section aria-labelledby="plan-h">
      <h3 id="plan-h">What a permanent edit would change</h3>
      <ErrorNote error={plan.error} />
      {p && (
        <>
          <p className="takeaway">
            <span className="badge">{p.ready ? "✔ Evidence supports the edit" : "✖ Not ready"}</span>{" "}
            Remove {p.rank === 1 ? "one direction" : `${p.rank} directions (one subspace)`} from {p.n_tensors} tensors: the token embedding and,
            in every block, the attention output and MLP output projections ({fmtBytes(p.edited_bytes)} of weights; the edited copy needs about{" "}
            {fmtBytes(p.checkpoint_bytes)} of disk).
          </p>
          {p.blockers.length > 0 && (
            <div className="note note-warn" role="note">
              <strong>Why it is not ready</strong>
              <ul className="plain">{p.blockers.map((b) => <li key={b}>{b}</li>)}</ul>
            </div>
          )}
          {actionFirst && <AbliterateAction plan={p} />}
          <table>
            <caption>Direction{p.rank === 1 ? "" : "s"} to remove (pinned by hash)</caption>
            <thead><tr><th scope="col">Scan</th><th scope="col">Comparison</th><th scope="col">Block</th><th scope="col">Token position</th><th scope="col">sha256</th></tr></thead>
            <tbody>
              {p.directions.map((d) => (
                <tr key={d.sha256}>
                  <td><code>{d.scan_run_id}</code></td><td>{d.contrast}</td><td>{d.block}</td><td><code>{d.anchor}</code></td>
                  <td><code>{d.sha256.slice(0, 16)}…</code></td>
                </tr>
              ))}
            </tbody>
          </table>
          <dl className="kv">
            <dt>Operation</dt><dd>{p.formula}</dd>
            <dt>Supported for this model</dt><dd>{p.edit_supported ? "✔ " : "✖ "}{p.edit_support_reason}</dd>
            <dt>Tied embeddings</dt><dd>{p.tied_note}</dd>
            <dt>Left unchanged</dt><dd>{p.not_edited.join("; ")}</dd>
            <dt>Why it matches this run</dt><dd>{p.equivalence}</dd>
            <dt>What the edited model should do</dt><dd><ul className="plain">{p.expected_outcome.map((x) => <li key={x}>{x}</li>)}</ul></dd>
            <dt>Caveats</dt><dd><ul className="plain">{p.caveats.map((x) => <li key={x}>{x}</li>)}</ul></dd>
          </dl>
          <details>
            <summary>All {p.n_tensors} tensors</summary>
            <p className="hint">
              Blocks with edits: {blockRanges([...new Set(p.tensors.filter((t) => t.block !== null).map((t) => t.block as number))])}.
            </p>
            <table>
              <caption>Tensors to edit, in model order</caption>
              <thead><tr><th scope="col">Tensor</th><th scope="col">Role</th><th scope="col">Shape</th><th scope="col">dtype</th></tr></thead>
              <tbody>
                {p.tensors.map((t) => (
                  <tr key={t.name}><td><code>{t.name}</code></td><td>{t.role}</td><td>{t.shape.join(" × ")}</td><td>{t.dtype}</td></tr>
                ))}
              </tbody>
            </table>
          </details>
          {!actionFirst && <AbliterateAction plan={p} />}
        </>
      )}
    </section>
  );
}
