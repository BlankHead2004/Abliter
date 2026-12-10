import { useState, type ReactNode } from "react";
import { ApiError, api } from "./api";
import type { Run, RunState } from "./types";

export const CONTENT_NOTICE =
  "Content notice: this app runs locally and stores generated responses without redaction. Responses to harmful requests, especially after an intervention or abliteration, can contain harmful content.";

export const isTerminal = (s: RunState) => s === "succeeded" || s === "failed" || s === "cancelled";

const STATE_TEXT: Record<RunState, string> = {
  queued: "Queued",
  running: "Running",
  succeeded: "Succeeded",
  failed: "Failed",
  cancelled: "Stopped by you",
};

/** State is always shown as text (and an icon), never by colour alone. A running run asked to stop says so. */
export function StateBadge({ state, stopping = false }: { state: RunState; stopping?: boolean }) {
  const icon = { queued: "…", running: "▶", succeeded: "✔", failed: "✖", cancelled: "■" }[state];
  const text = stopping && !isTerminal(state) ? "Stopping…" : STATE_TEXT[state];
  return (
    <span className={`badge badge-${state}`}>
      <span aria-hidden="true">{icon} </span>
      {text}
    </span>
  );
}

/**
 * Stops a queued or running run. Rows already saved are kept as partial results and the run is marked "Stopped by you".
 * Renders nothing once the run has finished.
 */
export function StopButton({ run, label = "Stop run", onStopped }: {
  run: Pick<Run, "id" | "state" | "cancel_requested">; label?: string; onStopped?: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<Error | null>(null);
  if (isTerminal(run.state)) return null;
  const stopping = busy || run.cancel_requested;
  const stop = async () => {
    setBusy(true);
    try {
      await api.cancel(run.id);
      setError(null);
      onStopped?.();
    } catch (e) {
      setError(e as Error);
      setBusy(false);
    }
  };
  return (
    <>
      <button className="stop" onClick={stop} disabled={stopping} title="Stop this run; rows saved so far are kept as partial results">
        {stopping ? "Stopping…" : label}
      </button>
      <ErrorNote error={error} />
    </>
  );
}

export function ProgressBar({ done, total, unit, label }: { done: number; total: number; unit: string; label: string }) {
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  return (
    <div>
      <progress max={Math.max(total, 1)} value={done} aria-label={label} />
      <span className="progress-text">
        {unit === "percent" ? `${done}%` : `${done} of ${total} ${unit} (${pct}%)`}
      </span>
    </div>
  );
}

export function ErrorNote({ error }: { error: Error | null }) {
  if (!error) return null;
  const hint = error instanceof ApiError ? error.hint : "";
  return (
    <div role="alert" className="note note-error">
      <strong>Something went wrong.</strong> {error.message}
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

export function Notice({ children, kind = "info" }: { children: ReactNode; kind?: "info" | "warn" }) {
  return (
    <div className={`note note-${kind}`} role={kind === "warn" ? "note" : undefined}>
      {children}
    </div>
  );
}

/** The plain-language one-liner shown first for any run. */
export function runTakeaway(run: Run): string {
  const { done, total, unit } = run.progress;
  switch (run.state) {
    case "queued":
      return "Waiting for the worker to pick this run up.";
    case "running":
      if (run.cancel_requested) return "Stopping: the worker finishes the current step, keeps the rows saved so far and marks the run stopped.";
      return `In progress: ${done} of ${total} ${unit} finished so far. Results below are partial until it succeeds.`;
    case "succeeded":
      return run.rows_written > 0
        ? `Complete: all ${run.rows_written} rows were written and the artifacts were verified.`
        : "Complete: the artifacts were verified.";
    case "failed":
      return `Incomplete. This run failed with ${run.rows_written} rows saved. Treat those rows as partial results, not findings.`;
    case "cancelled":
      return `Stopped by you with ${run.rows_written} rows saved. Treat those rows as partial results, not findings.`;
  }
}

export function when(iso: string | null | undefined): string {
  return iso ? new Date(iso).toLocaleString() : "—";
}
