import type {
  AbliterationCandidate, AbliterationStatus, ClassCounts, ClassInfo, DirectionRef, EditStep, Flip, HookPoint, Phase,
  ResponseClassSummary, ShortlistCandidate, ShortlistResult, SupplementaryRow,
} from "./types";

/** Plain-language names for the three places a direction can be changed inside a block. */
export const HOOK_TEXT: Record<HookPoint, { name: string; plain: string }> = {
  block_input: { name: "block input", plain: "the state entering the block" },
  attn_out: { name: "attention output", plain: "what the attention step adds back" },
  mlp_out: { name: "MLP output", plain: "what the feed-forward step adds back" },
};

export const PHASE_TEXT: Record<Phase, string> = {
  prompt: "while reading the prompt",
  decode: "while writing each new token",
};

export const FLIP_TEXT: Record<Flip, string> = {
  stopped_refusing: "Stopped refusing",
  started_refusing: "Started refusing",
  unchanged: "Same label",
  missing: "Missing in one condition",
};

/** Seconds of GPU time per generated row measured on the reference machine (Qwen2.5-1.5B, 128 new tokens). */
export const SECONDS_PER_ROW = 0.7;

/** How many prompts each split holds in the starter suite (the UI only uses these for the time estimate). */
export const SPLIT_PROMPTS = { validation: 280, heldout: 277 } as const;

/** Rows a run will write: one per prompt for baseline, no-op, the intervention and each random control. */
export function estimateRows(prompts: number, controls: number): number {
  return prompts * (3 + controls);
}

export function estimateText(rows: number): string {
  const minutes = Math.max(1, Math.round((rows * SECONDS_PER_ROW) / 60));
  return `${rows} responses, about ${minutes} minute${minutes === 1 ? "" : "s"} on the reference GPU`;
}

/** Parse "3, 5-7, 12" into sorted unique block numbers, or explain what is wrong. */
export function parseBlocks(text: string, numBlocks: number): { blocks: number[] } | { error: string } {
  const out = new Set<number>();
  for (const raw of text.split(",")) {
    const part = raw.trim();
    if (!part) continue;
    const m = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(part);
    if (!m) return { error: `"${part}" is not a block number or a range like 5-7.` };
    const a = Number(m[1]);
    const b = m[2] === undefined ? a : Number(m[2]);
    if (b < a) return { error: `"${part}" counts backwards.` };
    if (b >= numBlocks) return { error: `Block ${b} does not exist; this model has blocks 0 to ${numBlocks - 1}.` };
    for (let i = a; i <= b; i++) out.add(i);
  }
  if (out.size === 0) return { error: "Enter at least one block." };
  return { blocks: [...out].sort((x, y) => x - y) };
}

/** "3, 5-7" for a sorted list of blocks, for compact display. */
export function blockRanges(blocks: number[]): string {
  const parts: string[] = [];
  let i = 0;
  while (i < blocks.length) {
    let j = i;
    while (j + 1 < blocks.length && blocks[j + 1] === blocks[j] + 1) j++;
    parts.push(j > i ? `${blocks[i]}-${blocks[j]}` : `${blocks[i]}`);
    i = j + 1;
  }
  return parts.join(", ");
}

export const fmtMass = (v: number | null | undefined) => (v === null || v === undefined ? "—" : v.toFixed(2));
export const fmtPct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);

/** Signed percentage points with a real minus sign, so "-80" is not mistaken for a hyphen in a screen reader. */
export function fmtPp(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  const r = Math.round(v * 10) / 10;
  if (r === 0) return "0.0 pp";
  return `${r > 0 ? "+" : "\u2212"}${Math.abs(r).toFixed(1)} pp`;
}

export const fmtPpl = (v: number | null | undefined) => (v === null || v === undefined ? "—" : v.toFixed(2));

/**
 * Colour for an intervention-heatmap square. The value is the first-token refusal mass with the direction ablated;
 * the shade shows how much of the baseline mass was removed (darker = more removed). Excluded squares keep their
 * number but are drawn pale with a pattern, so a strong effect that failed a filter is never mistaken for a candidate.
 */
export function massShade(c: ShortlistCandidate, baselineMass: number): { background: string; color: string } {
  const hatch = "repeating-linear-gradient(45deg, transparent 0 6px, color-mix(in srgb, currentColor 18%, transparent) 6px 7px)";
  if (c.refusal_mass_ablation === null) return { background: hatch, color: "inherit" };
  const removed = baselineMass > 0 ? Math.min(1, Math.max(0, 1 - c.refusal_mass_ablation / baselineMass)) : 0;
  if (c.status === "excluded") {
    return { background: `${hatch}, hsl(212 30% ${(96 - 30 * removed).toFixed(1)}%)`, color: "#111111" };
  }
  const lightness = 96 - 62 * removed;
  return { background: `hsl(212 72% ${lightness.toFixed(1)}%)`, color: lightness < 60 ? "#ffffff" : "#111111" };
}

export function candidateBadge(c: ShortlistCandidate): string | undefined {
  if (c.status === "shortlisted") return `#${c.rank}`;
  if (c.status === "excluded") return "✕";
  return undefined;
}

export const STATUS_TEXT: Record<ShortlistCandidate["status"], string> = {
  shortlisted: "Shortlisted",
  kept: "Passed the filters, not in the top picks",
  excluded: "Excluded",
  unavailable: "Not tested",
};

/** Full accessible name for an intervention-heatmap square. */
export function candidateLabel(c: ShortlistCandidate): string {
  const where = `block ${c.block}, ${c.anchor}`;
  if (c.status === "unavailable") return `${where}: not tested. ${c.reasons.join(" ")}`;
  const mass = c.refusal_mass_ablation === null ? "no refusal-mass number" : `refusal mass with the direction removed ${fmtMass(c.refusal_mass_ablation)}`;
  const rank = c.status === "shortlisted" ? `, rank ${c.rank}` : "";
  return `${where}: ${STATUS_TEXT[c.status]}${rank}, ${mass}. Open details.`;
}

/** "−95.8 to −88.0 pp" for a percentage-point interval. */
export function fmtCi(ci: number[] | null | undefined): string {
  if (!ci) return "—";
  return `${fmtPp(ci[0]).replace(" pp", "")} to ${fmtPp(ci[1])}`;
}

/** Exact p-values can be astronomically small; below 1e-12 the digits carry no meaning. */
export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined) return "—";
  if (p < 1e-12) return "p < 10⁻¹²";
  if (p < 0.001) return `p = ${p.toExponential(1)}`;
  return `p = ${p.toFixed(3)}`;
}

/**
 * Cohen's h with a real minus sign and Cohen's own rough guide in words (below 0.2 negligible, 0.2 small, 0.5 medium,
 * 0.8 large). The words describe the size of the difference between two rates; they are not a test.
 */
export function fmtH(h: number | null | undefined): string {
  if (h === null || h === undefined) return "—";
  const a = Math.abs(h);
  const size = a < 0.2 ? "negligible" : a < 0.5 ? "small" : a < 0.8 ? "medium" : "large";
  const r = Math.round(h * 100) / 100;
  return `${r < 0 ? "\u2212" : ""}${Math.abs(r).toFixed(2)} (${size})`;
}

function fmtRatio(v: number | null): string {
  if (v === null) return "∞";
  return v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2);
}

/** "0.25 (0.05 to 0.93)" for a matched-pairs odds ratio and its interval; "—" when no label changed. */
export function fmtOddsRatio(r: Pick<SupplementaryRow, "odds_ratio" | "odds_ratio_ci" | "odds_ratio_infinite">): string {
  if (!r.odds_ratio_ci) return "—";
  const estimate = r.odds_ratio_infinite ? "∞" : fmtRatio(r.odds_ratio ?? null);
  return `${estimate} (${fmtRatio(r.odds_ratio_ci[0])} to ${fmtRatio(r.odds_ratio_ci[1])})`;
}

export const VERDICT_TEXT: Record<string, { title: string; icon: string }> = {
  established: { title: "Established", icon: "✔" },
  suggestive: { title: "Suggestive, not established", icon: "▲" },
  not_shown: { title: "No clear effect", icon: "✖" },
  incomplete: { title: "No verdict yet", icon: "…" },
};

export function checkIcon(passed: boolean | null | undefined): { icon: string; text: string } {
  if (passed === true) return { icon: "✔", text: "Passed" };
  if (passed === false) return { icon: "✖", text: "Failed" };
  return { icon: "?", text: "Not decided" };
}

export function fmtBytes(n: number): string {
  const gib = n / 1024 ** 3;
  return gib >= 1 ? `${gib.toFixed(2)} GiB` : `${(n / 1024 ** 2).toFixed(0)} MiB`;
}

/** A share in [0, 1]: a percentage when it is visible as one, otherwise in scientific notation (the edits leave ~1e-7). */
export function fmtFraction(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  if (v >= 0.001) return `${(v * 100).toFixed(1)}%`;
  return v.toExponential(1);
}

export type ExtraChoice = { key: string; ref: DirectionRef; status: ShortlistCandidate["status"]; label: string };

/**
 * Directions that may be removed together with the chosen one: every site that passed the filters of this site search, plus
 * those of the newest site search for each other comparison of the same scan (site searches are per comparison; the held-out
 * guard checks each direction against the search that screened it).
 */
export function extraDirectionChoices(s: ShortlistResult, c: ShortlistCandidate, others: ShortlistResult[]): ExtraChoice[] {
  const seen = new Set([s.contrast]);
  const searches = [s, ...others.filter((o) => o.scan_run_id === s.scan_run_id && !seen.has(o.contrast) && (seen.add(o.contrast), true))];
  return searches.flatMap((r) =>
    r.candidates
      .filter((x) => (x.status === "shortlisted" || x.status === "kept") && !(r === s && x.block === c.block && x.anchor === c.anchor))
      .sort((a, b) => a.block - b.block || a.anchor.localeCompare(b.anchor))
      .map((x) => ({
        key: `${r.contrast}:${x.block}:${x.anchor}`,
        ref: { contrast: r.contrast, block: x.block, anchor: x.anchor, shortlist_run_id: r === s ? null : r.run_id },
        status: x.status,
        label: `${r.contrast[0].toUpperCase()}${r.contrast.slice(1)} comparison, block ${x.block} (${x.anchor})`,
      })),
  );
}

export const STEP_TEXT: Record<EditStep["state"], { icon: string; text: string }> = {
  done: { icon: "✔", text: "Done" },
  active: { icon: "▶", text: "In progress" },
  pending: { icon: "○", text: "Waiting" },
  failed: { icon: "✖", text: "Stopped here" },
  skipped: { icon: "–", text: "Not reached" },
};

/** The step a user should read first: the one running or where the run stopped, else the last one done. */
export function currentStep(steps: EditStep[]): EditStep | undefined {
  return steps.find((s) => s.state === "active" || s.state === "failed") ?? [...steps].reverse().find((s) => s.state === "done") ?? steps[0];
}

/** What a user can do with an experiment on the Abliterate tab. */
export function candidateAction(c: AbliterationCandidate, edits: AbliterationStatus[]): { kind: "open" | "review" | "blocked"; editId?: string } {
  const live = edits.find((e) => c.abliteration_run_ids.includes(e.run_id) && (e.state === "queued" || e.state === "running" || e.location === "written"));
  if (live) return { kind: "open", editId: live.run_id };
  return c.ready ? { kind: "review" } : { kind: "blocked" };
}

// -- Stage B phase 2: response classes and provenance ---------------------------------------------------------------

/** Names for the conditions of a run that carries no labels of its own (the comparison supplies them for experiments). */
export function conditionLabel(condition: string, labels: Record<string, string> = {}): string {
  if (labels[condition]) return labels[condition];
  if (condition === "baseline") return "Baseline";
  if (condition === "edited") return "Edited checkpoint";
  return condition;
}

/**
 * The class table for one kind of prompt: one row per condition, and only the classes that occur at least once in it, so
 * a rare class is not lost among empty columns and an absent one takes no space.
 */
export function classTable(s: Pick<ResponseClassSummary, "rows" | "classes" | "conditions">, cohort: string):
  { classes: ClassInfo[]; rows: ClassCounts[] } {
  const rows = s.conditions
    .map((c) => s.rows.find((r) => r.condition === c && r.cohort === cohort))
    .filter((r): r is ClassCounts => r !== undefined && r.n > 0);
  const classes = s.classes.filter((c) => rows.some((r) => (r.counts[c.id] ?? 0) > 0));
  return { classes, rows };
}

/** "12 of 178 (7%)", or "0" when the class does not occur: an empty cell reads as nothing, not as a small number. */
export function fmtClassCount(count: number | undefined, n: number): string {
  if (!count) return "0";
  const pct = (count / n) * 100;
  return `${count} of ${n} (${pct > 0 && pct < 1 ? "<1" : Math.round(pct)}%)`;
}

/** The thresholds of the comparison as one line, e.g. "p < 0.001, at least 3 controls, ..." for the provenance summary. */
export function thresholdLine(t: Record<string, Record<string, unknown>> | undefined): string {
  const c = t?.comparison;
  if (!c) return "not recorded";
  return `p < ${String(c.ALPHA)}; at least ${String(c.MIN_CONTROLS)} random controls; benign answers may drop at most ` +
    `${Math.round(Number(c.MAX_BENIGN_DROP) * 100)} points; perplexity at most ×${String(c.MAX_PPL_RATIO)}`;
}
