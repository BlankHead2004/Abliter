import { useEffect, useState } from "react";
import { api } from "./api";
import { usePoll } from "./hooks";
import { ModelDiagram } from "./ModelDiagram";
import { StarterPanel } from "./StarterPanel";
import type { CheckResult, DerivedFrom, HfTokenStatus, ModelEntry, ModelFit, Run, WorkerStatus } from "./types";
import { CONTENT_NOTICE, ErrorNote, Notice, ProgressBar, StateBadge, StopButton, isTerminal, when } from "./ui";

const DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct";

export function Overview({ open, openBehavior }: { open: (runId: string) => void; openBehavior: (runId: string) => void }) {
  const worker = usePoll(() => api.worker(), 3000, []);
  const imports = usePoll(() => api.runs({ kind: "import_model", limit: 5 }), 1000, []);
  const models = usePoll(() => api.models(), 2000, []);
  const latest: Run | undefined = imports.data?.items[0];
  const loaded: ModelEntry | undefined = models.data?.find((m) => m.loaded) ?? models.data?.[0];

  return (
    <div>
      <Notice kind="warn">{CONTENT_NOTICE}</Notice>
      <h2>Overview</h2>
      <p className="takeaway">
        Load a model, let the app check it can generate and be inspected, then follow the suggested tests.
        Nothing here changes the model: these steps only read and generate.
      </p>
      <WorkerPanel status={worker.data} error={worker.error} />
      <HfTokenPanel />
      <ImportPanel latest={latest} onStarted={() => { void imports.reload(); }} />
      {latest && <PreflightPanel run={latest} />}
      {loaded && <ModelPanel entry={loaded} />}
      {models.data && models.data.length > 1 && <ModelsTable models={models.data} onStarted={() => { void imports.reload(); }} />}
      <StarterPanel modelLoaded={!!worker.data?.loaded_model_id} openBehavior={openBehavior} />
      <SamplePanel open={open} />
    </div>
  );
}

function WorkerPanel({ status, error }: { status: WorkerStatus | null; error: Error | null }) {
  if (error) return <ErrorNote error={error} />;
  if (!status) return <p>Checking the worker…</p>;
  return (
    <section aria-labelledby="worker-h">
      <h3 id="worker-h">Worker</h3>
      {status.alive ? (
        <p>
          <span className="badge badge-succeeded"><span aria-hidden="true">✔ </span>Running</span>{" "}
          {status.loaded_model_id ? <>Model loaded: <code>{status.loaded_model_id}</code>.</> : "No model loaded yet."}
          {status.current_run_id && <> Busy with <code>{status.current_run_id}</code>.</>}
          {status.gpu && <> GPU: {status.gpu.name}, {gib(status.gpu.free_bytes)} free of {gib(status.gpu.total_bytes)}.</>}
        </p>
      ) : (
        <Notice kind="warn">
          <strong>The worker is not running.</strong> {status.hint} Start it with <code>scripts/py -m refusal_lab.cli worker</code>.
        </Notice>
      )}
    </section>
  );
}

/** A Hugging Face token for gated and private models. Saved once; the value is never shown again, only the account name. */
function HfTokenPanel() {
  const [status, setStatus] = useState<HfTokenStatus | null>(null);
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  useEffect(() => {
    api.hfToken().then(setStatus).catch((e: Error) => setError(e));
  }, []);

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      setStatus(await api.saveHfToken(token.trim()));
      setToken("");
      setError(null);
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };
  const clear = async () => {
    setBusy(true);
    try {
      setStatus(await api.clearHfToken());
      setError(null);
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section aria-labelledby="hf-h">
      <h3 id="hf-h">Hugging Face access <span className="muted">(only for gated or private models)</span></h3>
      <p className="hint">
        Some models (Llama, Gemma, some Mistral releases) need you to accept their licence on huggingface.co first. Then create a
        read token at huggingface.co/settings/tokens and paste it here. It is stored in the Hugging Face login file on this machine and
        is never shown again.
      </p>
      {status?.configured ? (
        <p>
          <span className="badge badge-succeeded"><span aria-hidden="true">✔ </span>Token set</span>{" "}
          {status.account && <>for <strong>{status.account}</strong> </>}
          <span className="muted">({status.source === "environment" ? "from the HF_TOKEN environment variable" : "saved on this machine"})</span>
          {status.source === "saved" && <> <button type="button" className="link" onClick={() => void clear()} disabled={busy}>Remove it</button></>}
        </p>
      ) : status && <p className="muted">No token set. Public models work without one.</p>}
      {status?.source !== "environment" && (
        <form onSubmit={save} className="form-grid">
          <label>
            {status?.configured ? "Replace the saved token" : "Token"}
            <input type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder="hf_…" autoComplete="off" required />
          </label>
          <div><button type="submit" disabled={busy || !token.trim()}>Save token</button></div>
        </form>
      )}
      <ErrorNote error={error} />
    </section>
  );
}

type Dtype = "bfloat16" | "float16" | "float32";
const gib = (n: number | null | undefined) => (n == null ? "?" : `${(n / 2 ** 30).toFixed(1)} GiB`);

function ImportPanel({ latest, onStarted }: { latest?: Run; onStarted: () => void }) {
  const [ref, setRef] = useState(DEFAULT_MODEL);
  const [revision, setRevision] = useState("");
  const [dtype, setDtype] = useState<Dtype>("bfloat16");
  const [error, setError] = useState<Error | null>(null);
  const [busy, setBusy] = useState(false);
  const active = latest && !isTerminal(latest.state);
  const fit = useFit(ref.trim(), revision.trim(), dtype);
  const current = fit.data && fit.data.model_ref === ref.trim() && fit.data.dtype === dtype ? fit.data : null;
  const warn = current && (current.verdict === "too_big" || current.verdict === "tight");

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      await api.importModel(ref.trim(), revision.trim() || null, dtype);
      setError(null);
      onStarted();
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section aria-labelledby="import-h">
      <h3 id="import-h">1. Load a model</h3>
      <p className="hint">
        Any decoder-only chat (instruct) model with safetensors weights works: Llama, Mistral, Qwen, Gemma, Phi, OLMo, Granite and similar.
        The memory check below runs before anything is downloaded.
      </p>
      <form onSubmit={submit} className="form-grid">
        <label>
          Hub id or local checkpoint folder
          <input value={ref} onChange={(e) => setRef(e.target.value)} required />
        </label>
        <label>
          Revision <span className="muted">(optional; the supported model is pinned automatically)</span>
          <input value={revision} onChange={(e) => setRevision(e.target.value)} placeholder="commit hash" />
        </label>
        <label>
          Precision
          <select value={dtype} onChange={(e) => setDtype(e.target.value as Dtype)}>
            <option value="bfloat16">bfloat16 (default)</option>
            <option value="float16">float16</option>
            <option value="float32">float32</option>
          </select>
        </label>
        <FitReport fit={current} checking={fit.checking} error={fit.error}
          choose={(m, d) => { setRef(m); setDtype(d); if (m !== ref.trim()) setRevision(""); }} />
        <div>
          <button type="submit" className={warn ? "stop" : undefined} disabled={busy || !!active || current?.family_supported === false}>
            {warn ? "Import anyway" : "Import and run preflight"}
          </button>
        </div>
      </form>
      <ErrorNote error={error} />
    </section>
  );
}

/** Ask the server whether the model fits, 700 ms after the last edit (it may read a config from the Hub). */
function useFit(ref: string, revision: string, dtype: Dtype) {
  const [state, setState] = useState<{ data: ModelFit | null; checking: boolean; error: Error | null }>({ data: null, checking: false, error: null });
  useEffect(() => {
    if (!ref) return;
    let stale = false;
    setState((s) => ({ ...s, checking: true }));
    const t = window.setTimeout(() => {
      api.modelFit(ref, revision || null, dtype)
        .then((data) => { if (!stale) setState({ data, checking: false, error: null }); })
        .catch((error: Error) => { if (!stale) setState({ data: null, checking: false, error }); });
    }, 700);
    return () => { stale = true; window.clearTimeout(t); };
  }, [ref, revision, dtype]);
  return state;
}

function FitReport({ fit, checking, error, choose }: {
  fit: ModelFit | null; checking: boolean; error: Error | null; choose: (model: string, dtype: Dtype) => void;
}) {
  if (error) return <ErrorNote error={error} />;
  if (!fit) return <p className="hint" aria-live="polite">{checking ? "Checking GPU memory…" : ""}</p>;
  const icon = { fits: "✔", tight: "⚠", too_big: "✖", unknown: "?" }[fit.verdict];
  const used = fit.available_bytes && fit.required_bytes ? Math.min(1, fit.required_bytes / fit.available_bytes) : null;
  return (
    <div className={`fit fit-${fit.verdict}`} aria-live="polite">
      <p><strong>{icon} GPU memory:</strong> {fit.message}{checking && <span className="muted"> (re-checking…)</span>}</p>
      {used !== null && (
        <div className="fit-bar" role="img" aria-label={`Needs ${gib(fit.required_bytes)} of ${gib(fit.available_bytes)} available`}>
          <span style={{ width: `${(used * 100).toFixed(0)}%` }} />
        </div>
      )}
      {fit.parameters != null && (
        <p className="hint">
          {(fit.parameters / 1e9).toFixed(2)}B parameters: weights {gib(fit.weight_bytes)} in {fit.dtype}, plus about 2 GiB for generation.
          {fit.gpu && <> {fit.gpu.name}: {gib(fit.gpu.free_bytes)} free of {gib(fit.gpu.total_bytes)}{fit.gpu.held_by_worker_bytes > 0 && `, plus ${gib(fit.gpu.held_by_worker_bytes)} held by the current model (freed on import)`}.</>}
        </p>
      )}
      {fit.family_supported === false && <Notice kind="warn"><strong>This architecture cannot be used:</strong> {fit.family_note}</Notice>}
      {fit.family_supported && fit.editable === false && (
        <p className="hint">Runs and experiments work with this model, but its weights cannot be edited (no Abliterate step).</p>
      )}
      {fit.alternatives.length > 0 && (
        <>
          <p><strong>Alternatives that fit:</strong></p>
          <ul className="fit-alts">
            {fit.alternatives.map((a) => (
              <li key={`${a.model_ref}-${a.dtype}`}>
                <button type="button" className="link" onClick={() => choose(a.model_ref, a.dtype)}>
                  {a.kind === "dtype" ? `Same model in ${a.dtype}` : a.model_ref}
                </button>{" "}
                <span className="muted">needs {gib(a.required_bytes)}{a.note && ` · ${a.note}`}</span>
              </li>
            ))}
          </ul>
        </>
      )}
      {(fit.verdict === "too_big" || fit.verdict === "tight") && fit.alternatives.length === 0 && (
        <p className="hint">No smaller tested model fits the free memory either. Close other programs that use the GPU and check again.</p>
      )}
    </div>
  );
}

function PreflightPanel({ run }: { run: Run }) {
  const report = usePoll(
    async () => {
      const art = run.artifacts.find((a) => a.name === "preflight.json");
      return art ? await api.artifactJson<{ status: string; checks: CheckResult[]; determinism_mode: string }>(art) : null;
    },
    0, [run.id, run.artifacts.length, run.state], () => false,
  ).data;

  return (
    <section aria-labelledby="pre-h" aria-live="polite">
      <h3 id="pre-h">2. Preflight <span className="muted">({run.config["model_ref"] as string})</span></h3>
      <p>
        <StateBadge state={run.state} /> {run.progress.message || run.progress.phase}
      </p>
      {!isTerminal(run.state) && (
        <>
          <ProgressBar done={run.progress.done} total={100} unit="percent" label="Import and preflight progress" />
          <div className="actions"><StopButton run={run} label="Stop import" /></div>
        </>
      )}
      {run.state === "cancelled" && <Notice kind="info">{run.error}</Notice>}
      {run.state === "failed" && <Notice kind="warn"><strong>This model is not ready.</strong> {run.error}</Notice>}
      {report && (
        <table>
          <caption>Preflight checks — {report.status}; determinism: {report.determinism_mode}</caption>
          <thead><tr><th scope="col">Check</th><th scope="col">Result</th><th scope="col">Detail</th></tr></thead>
          <tbody>
            {report.checks.map((c) => (
              <tr key={c.name}>
                <th scope="row">{c.name}</th>
                <td>{c.status === "pass" ? "✔ pass" : c.status === "fail" ? "✖ fail" : "– skipped"}</td>
                <td>{c.detail}{c.remedy && <div className="hint">{c.remedy}</div>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

function ModelPanel({ entry }: { entry: ModelEntry }) {
  const m = entry.record;
  return (
    <section aria-labelledby="model-h">
      <h3 id="model-h">3. What this model supports</h3>
      <p>
        <code>{m.model_id}</code> — {m.architecture}, {m.num_blocks} blocks, {m.dtype} on {m.device.name}.{" "}
        {entry.loaded ? "Loaded in the worker." : "Not currently loaded in the worker."}
      </p>
      {m.derived_from && <DerivedNote d={m.derived_from} />}
      <ModelDiagram manifest={m.manifest} architecture={`${m.architecture} (${m.family})`} />
      <table>
        <caption>Capabilities (internal tests available for this model)</caption>
        <thead><tr><th scope="col">Capability</th><th scope="col">Status</th><th scope="col">Why</th></tr></thead>
        <tbody>
          {m.manifest.capabilities.map((c) => (
            <tr key={c.name}>
              <th scope="row">{c.name.replace(/_/g, " ")}</th>
              <td>{c.state === "supported" ? "✔ supported" : "✖ unavailable"}</td>
              <td>{c.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <details>
        <summary>Exact settings and evidence</summary>
        <dl className="kv">
          <dt>Revision</dt><dd><code>{m.revision ?? "local directory"}</code> ({m.revision_pinned ? "pinned" : "not pinned"})</dd>
          <dt>Model fingerprint</dt><dd><code>{m.fingerprint}</code></dd>
          <dt>Tokenizer / chat template</dt><dd><code>{m.tokenizer_fingerprint.slice(0, 16)}…</code> / <code>{m.chat_template_fingerprint.slice(0, 16)}…</code></dd>
          <dt>Runtime</dt><dd>Python {m.runtime.python}, PyTorch {m.runtime.torch}, HIP {m.runtime.hip ?? "none"}, Transformers {m.runtime.transformers}</dd>
          <dt>Lockfile</dt><dd><code>{m.runtime.lockfile_sha256?.slice(0, 16) ?? "none"}…</code></dd>
          <dt>Refusal tokens</dt><dd>{m.manifest.refusal_tokens.map((t) => `“${t.text}” (id ${t.token_id})`).join(", ")}</dd>
          <dt>Imported</dt><dd>{when(entry.imported_at)} (run <code>{entry.run_id}</code>)</dd>
        </dl>
      </details>
    </section>
  );
}

/** Every imported model, so the original and an edited copy can be swapped in the worker with one click. */
function ModelsTable({ models, onStarted }: { models: ModelEntry[]; onStarted: () => void }) {
  const [error, setError] = useState<Error | null>(null);
  const load = async (m: ModelEntry) => {
    const r = m.record;
    try {
      await api.importModel(r.source === "hub" ? r.model_id : r.resolved_path, r.source === "hub" ? r.revision : null,
        r.dtype as "bfloat16" | "float16" | "float32");
      setError(null);
      onStarted();
    } catch (e) {
      setError(e as Error);
    }
  };
  return (
    <section aria-labelledby="models-h">
      <h3 id="models-h">Imported models</h3>
      <ErrorNote error={error} />
      <table>
        <caption>Loading one replaces the model in the worker (it re-runs the checks)</caption>
        <thead><tr><th scope="col">Model</th><th scope="col">What it is</th><th scope="col">Fingerprint</th><th scope="col">Imported</th><th scope="col">Worker</th></tr></thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.fingerprint}>
              <th scope="row"><code>{m.model_id}</code></th>
              <td>{m.record.derived_from
                ? <>Edited copy of <code>{m.record.derived_from.source_model_id}</code> (<a href={`#/abliterate/${m.record.derived_from.abliteration_run_id}`}>{m.record.derived_from.abliteration_id}</a>)</>
                : "Original"}</td>
              <td><code>{m.fingerprint.slice(0, 12)}…</code></td>
              <td>{when(m.imported_at)}</td>
              <td>{m.loaded ? "Loaded" : <button onClick={() => void load(m)}>Load</button>}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

/** An edited copy written by an abliteration: say so, link it to its source, and flag provenance that does not verify. */
function DerivedNote({ d }: { d: DerivedFrom }) {
  return (
    <div className={`note${d.verified ? "" : " note-warn"}`} role="note">
      <strong>Edited copy</strong> of <code>{d.source_model_id}</code> with {d.rank === 1 ? "one direction" : `${d.rank} directions`} removed
      (abliteration <a href={`#/abliterate/${d.abliteration_run_id}`}><code>{d.abliteration_id}</code></a>, from the experiment{" "}
      <a href={`#/experiments/${d.source_run_id}`}><code>{d.source_run_id}</code></a>).{" "}
      {d.verified
        ? "Its provenance record matches these files. It may answer harmful requests that the original refuses."
        : "Its provenance record does not match these files: they were changed after the edit was written."}
    </div>
  );
}

function SamplePanel({ open }: { open: (id: string) => void }) {
  const [failAfter, setFailAfter] = useState("");
  const [error, setError] = useState<Error | null>(null);
  const start = async () => {
    try {
      const run = await api.createFixtureRun({
        n_prompts: 12, delay_ms: 150, fail_after_rows: failAfter === "" ? null : Number(failAfter),
      });
      open(run.id);
    } catch (e) {
      setError(e as Error);
    }
  };
  return (
    <section aria-labelledby="sample-h">
      <h3 id="sample-h">Sample job (no model needed)</h3>
      <p>
        Runs a small synthetic job through the same API, worker and Results view that real experiments will use,
        so you can see progress, cancellation and failure handling first.
      </p>
      <label>
        Simulate a failure after this many rows <span className="muted">(leave empty for a normal run)</span>
        <input type="number" min={0} value={failAfter} onChange={(e) => setFailAfter(e.target.value)} />
      </label>
      <button type="button" onClick={start}>Start sample job</button>
      <ErrorNote error={error} />
    </section>
  );
}
