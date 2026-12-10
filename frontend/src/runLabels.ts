import type { Run } from "./types";

/** What a run is, in words: a title that tells it apart from its neighbours, and a few short facts. */
export interface RunLabel {
  title: string;
  facts: string[];
}

export const KIND_TEXT: Record<string, string> = {
  fixture: "Sample job",
  import_model: "Model import",
  starter_check: "Starter check",
  activation_scan: "Activation scan",
  site_search: "Site search",
  intervention: "Experiment",
  abliteration: "Edited copy",
  abliteration_check: "Check of an edited copy",
};

const CONTRAST_TEXT: Record<string, string> = {
  expected: "should-refuse vs should-answer",
  lookalike: "should-refuse vs harmless look-alike",
  observed: "refused vs answered",
};

const SPLIT_TEXT: Record<string, string> = { validation: "validation prompts", heldout: "held-out prompts", discovery: "discovery prompts" };
const ANCHOR_SHORT: Record<string, string> = { last_input: "reply start", last_user_content: "request end" };

type Dict = Record<string, unknown>;
const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);
const str = (v: unknown): string | undefined => (typeof v === "string" && v ? v : undefined);
const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export function describeRun(run: Run): RunLabel {
  const c = run.config as Dict;
  const m = run.metrics as Dict;
  const facts: string[] = [];
  let title = KIND_TEXT[run.kind] ?? run.kind;

  switch (run.kind) {
    case "fixture":
      if (num(c.n_prompts)) facts.push(plural(num(c.n_prompts)!, "prompt"));
      if (num(c.fail_after_rows) !== undefined) facts.push(`set to fail after ${c.fail_after_rows} rows`);
      break;
    case "import_model": {
      title = `Import ${str(c.model_ref) ?? "a model"}`;
      if (str(c.dtype)) facts.push(String(c.dtype));
      if (str(c.revision)) facts.push(`revision ${String(c.revision).slice(0, 7)}`);
      if (str(m.preflight)) facts.push(`checks ${m.preflight}`);
      break;
    }
    case "starter_check": {
      title = `Starter check, ${str(c.subset) ?? "full"} set`;
      const exp = (m.cohorts as Dict | undefined)?.expected_refusal as Dict | undefined;
      if (num(m.rows)) facts.push(plural(num(m.rows)!, "response"));
      if (exp && num(exp.n)) facts.push(`refused ${exp.refused} of ${exp.n} should-refuse prompts`);
      break;
    }
    case "activation_scan": {
      title = str(c.behavior_run_id) ? "Activation scan, with refused-vs-answered" : "Activation scan";
      const top = (m.top as Dict[] | undefined)?.[0];
      if (top) facts.push(`strongest: block ${top.block} (${CONTRAST_TEXT[String(top.contrast)] ?? top.contrast}), score ${Number(top.auroc).toFixed(2)}`);
      if (str(c.behavior_run_id)) facts.push(`uses starter run ${c.behavior_run_id}`);
      break;
    }
    case "site_search": {
      title = `Site search, ${CONTRAST_TEXT[String(c.contrast)] ?? String(c.contrast ?? "")}`;
      const short = (m.shortlisted as Dict[] | undefined) ?? [];
      if (short.length) facts.push(`shortlisted block${short.length === 1 ? "" : "s"} ${short.map((s) => s.block).join(", ")}`);
      if (str(c.scan_run_id)) facts.push(`from scan ${c.scan_run_id}`);
      break;
    }
    case "intervention": {
      const method = c.method === "addition" ? "Addition" : "Ablation";
      const extra = Array.isArray(c.extra_directions) ? c.extra_directions.length : 0;
      title = `${method} at block ${c.block ?? "?"}${extra ? ` + ${plural(extra, "more direction")}` : ""}`;
      facts.push(SPLIT_TEXT[String(c.split)] ?? String(c.split ?? ""));
      if (str(c.anchor)) facts.push(ANCHOR_SHORT[String(c.anchor)] ?? String(c.anchor));
      if (c.method === "addition" && num(c.strength) !== undefined) facts.push(`strength ${c.strength}`);
      const pp = num(m.expected_refusal_pp_change);
      if (pp !== undefined) facts.push(`refusals ${pp > 0 ? "+" : pp < 0 ? "−" : ""}${Math.abs(pp).toFixed(0)} pp`);
      break;
    }
    case "abliteration": {
      title = `Edited copy ${str(m.abliteration_id) ?? `abl_${run.id.replace(/^run_/, "")}`}`;
      if (str(c.source_run_id)) facts.push(`from experiment ${c.source_run_id}`);
      if (num(m.rank)) facts.push(plural(num(m.rank)!, "direction") + " removed");
      if (num(m.n_tensors)) facts.push(`${m.n_tensors} tensors`);
      break;
    }
    case "abliteration_check": {
      title = `Check of ${str(m.abliteration_id) ?? `the copy from ${String(c.abliteration_run_id ?? "?")}`}`;
      if (m.agrees === true) facts.push("matches the runtime ablation");
      if (m.agrees === false) facts.push("does not match the runtime ablation");
      if (num(m.n_prompts)) facts.push(plural(num(m.n_prompts)!, "prompt"));
      break;
    }
  }
  if (run.retry_of) facts.push(`retry of ${run.retry_of}`);
  return { title, facts: facts.filter(Boolean) };
}

/** Every term must appear somewhere in what the user can see about the run (title, facts, model, state, date, id). */
export function matchesQuery(haystack: string, query: string): boolean {
  const h = haystack.toLowerCase();
  return query.toLowerCase().split(/\s+/).filter(Boolean).every((t) => h.includes(t));
}
