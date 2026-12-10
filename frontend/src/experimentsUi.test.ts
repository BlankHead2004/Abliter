import { describe, expect, it } from "vitest";
import {
  blockRanges, candidateBadge, candidateLabel, estimateRows, estimateText, fmtPp, massShade, parseBlocks,
} from "./experimentsUi";
import type { ShortlistCandidate } from "./types";

const cand = (over: Partial<ShortlistCandidate>): ShortlistCandidate => ({
  anchor: "last_input", block: 5, status: "kept", reasons: [], scan_auroc: 0.9,
  refusal_mass_ablation: 0.2, kl_benign: 0.02, refusal_mass_addition: null, rank: null, ...over,
});

describe("parseBlocks", () => {
  it("parses lists and ranges", () => {
    expect(parseBlocks("3, 5-7, 5", 28)).toEqual({ blocks: [3, 5, 6, 7] });
  });
  it("explains mistakes", () => {
    expect(parseBlocks("", 28)).toEqual({ error: "Enter at least one block." });
    expect(parseBlocks("x", 28)).toMatchObject({ error: expect.stringContaining("not a block number") });
    expect(parseBlocks("9-3", 28)).toMatchObject({ error: expect.stringContaining("backwards") });
    expect(parseBlocks("30", 28)).toMatchObject({ error: expect.stringContaining("0 to 27") });
  });
});

describe("blockRanges", () => {
  it("compacts consecutive blocks", () => {
    expect(blockRanges([0, 1, 2, 5, 7, 8])).toBe("0-2, 5, 7-8");
    expect(blockRanges([])).toBe("");
  });
});

describe("estimates", () => {
  it("counts baseline, no-op, intervention and controls", () => {
    expect(estimateRows(277, 3)).toBe(1662);
    expect(estimateText(30)).toContain("30 responses");
  });
});

describe("fmtPp", () => {
  it("uses signs and a real minus", () => {
    expect(fmtPp(-80)).toBe("\u221280.0 pp");
    expect(fmtPp(12.34)).toBe("+12.3 pp");
    expect(fmtPp(0)).toBe("0.0 pp");
    expect(fmtPp(null)).toBe("—");
  });
});

describe("heatmap squares", () => {
  it("darkens with the share of baseline refusal removed", () => {
    const strong = massShade(cand({ status: "shortlisted", rank: 1, refusal_mass_ablation: 0.1 }), 0.8);
    const weak = massShade(cand({ refusal_mass_ablation: 0.7 }), 0.8);
    expect(strong.background).not.toBe(weak.background);
    expect(strong.color).toBe("#ffffff");
  });
  it("never draws an excluded square like a candidate", () => {
    const ex = massShade(cand({ status: "excluded", refusal_mass_ablation: 0.0 }), 0.8);
    expect(ex.background).toContain("repeating-linear-gradient");
    expect(ex.color).toBe("#111111");
  });
  it("labels every status in words", () => {
    expect(candidateBadge(cand({ status: "shortlisted", rank: 2 }))).toBe("#2");
    expect(candidateBadge(cand({ status: "excluded" }))).toBe("✕");
    expect(candidateLabel(cand({ status: "excluded", reasons: ["too much KL"] }))).toContain("Excluded");
    expect(candidateLabel(cand({ status: "unavailable", refusal_mass_ablation: null, reasons: ["no direction"] }))).toContain("not tested");
  });
});

import { checkIcon, fmtBytes, fmtCi, fmtFraction, fmtP } from "./experimentsUi";

describe("evidence formatting", () => {
  it("formats intervals, p-values, checks and sizes", () => {
    expect(fmtCi([-95.8, -88.04])).toBe("\u221295.8 to \u221288.0 pp");
    expect(fmtCi(null)).toBe("—");
    expect(fmtP(1e-50)).toBe("p < 10⁻¹²");
    expect(fmtP(0.0004)).toBe("p = 4.0e-4");
    expect(fmtP(0.25)).toBe("p = 0.250");
    expect(checkIcon(true).text).toBe("Passed");
    expect(checkIcon(null).icon).toBe("?");
    expect(fmtBytes(3087467144)).toBe("2.88 GiB");
    expect(fmtFraction(0.4321)).toBe("43.2%");
    expect(fmtFraction(3.2e-7)).toBe("3.2e-7");
    expect(fmtFraction(0)).toBe("0");
    expect(fmtFraction(null)).toBe("—");
  });
});

import { extraDirectionChoices } from "./experimentsUi";
import type { ShortlistResult } from "./types";

describe("extra direction choices", () => {
  const cand = (block: number, status: ShortlistCandidate["status"]) => ({ block, anchor: "last_input", status } as ShortlistCandidate);
  const sl = (run_id: string, contrast: string, cands: ShortlistCandidate[], scan = "scan1") =>
    ({ run_id, scan_run_id: scan, contrast, candidates: cands } as unknown as ShortlistResult);
  it("offers passed sites of this search and the newest search of each other comparison, never the chosen site", () => {
    const main = sl("s1", "expected", [cand(21, "shortlisted"), cand(17, "kept"), cand(20, "excluded")]);
    const others = [sl("s2", "observed", [cand(21, "shortlisted")]), sl("s3", "observed", [cand(19, "shortlisted")]),
      sl("s4", "lookalike", [cand(21, "shortlisted")], "scan2"), sl("s5", "expected", [cand(18, "kept")])];
    const out = extraDirectionChoices(main, main.candidates[0], others);
    expect(out.map((x) => x.key)).toEqual(["expected:17:last_input", "observed:21:last_input"]);
    expect(out[0].ref.shortlist_run_id).toBeNull();
    expect(out[1].ref).toEqual({ contrast: "observed", block: 21, anchor: "last_input", shortlist_run_id: "s2" });
    expect(out.map((x) => x.label)).toEqual(["Expected comparison, block 17 (last_input)", "Observed comparison, block 21 (last_input)"]);
  });
});

import { candidateAction, currentStep } from "./experimentsUi";
import type { AbliterationCandidate, AbliterationStatus, EditStep } from "./types";

describe("abliteration helpers", () => {
  const step = (id: string, state: EditStep["state"]): EditStep => ({ id, label: id, state, detail: "" });
  it("points at the running or stopped step", () => {
    expect(currentStep([step("a", "done"), step("b", "active"), step("c", "pending")])?.id).toBe("b");
    expect(currentStep([step("a", "done"), step("b", "failed"), step("c", "skipped")])?.id).toBe("b");
    expect(currentStep([step("a", "done"), step("b", "done")])?.id).toBe("b");
    expect(currentStep([step("a", "pending")])?.id).toBe("a");
  });
  it("offers review only for a ready plan without a live edit", () => {
    const c = { ready: true, abliteration_run_ids: ["run_e"] } as AbliterationCandidate;
    const e = (state: string, location = "written") => ({ run_id: "run_e", state, location }) as AbliterationStatus;
    expect(candidateAction(c, [e("succeeded")])).toEqual({ kind: "open", editId: "run_e" });
    expect(candidateAction(c, [e("succeeded", "deleted")])).toEqual({ kind: "review" });
    expect(candidateAction(c, [e("running")])).toEqual({ kind: "open", editId: "run_e" });
    expect(candidateAction(c, [e("failed", "removed")])).toEqual({ kind: "review" });
    expect(candidateAction({ ...c, ready: false, abliteration_run_ids: [] }, [])).toEqual({ kind: "blocked" });
  });
});

import { fmtH, fmtOddsRatio } from "./experimentsUi";

describe("supplementary statistics formatting", () => {
  it("writes Cohen's h with a real minus sign and Cohen's size words", () => {
    expect(fmtH(-2.804)).toBe("\u22122.80 (large)");
    expect(fmtH(0.64)).toBe("0.64 (medium)");
    expect(fmtH(-0.3)).toBe("\u22120.30 (small)");
    expect(fmtH(0.1)).toBe("0.10 (negligible)");
    expect(fmtH(0)).toBe("0.00 (negligible)");
    expect(fmtH(-0.001)).toBe("0.00 (negligible)");
    expect(fmtH(null)).toBe("—");
  });
  it("writes an odds ratio with its interval, and infinity as a symbol", () => {
    expect(fmtOddsRatio({ odds_ratio: 0.25, odds_ratio_ci: [0.0453, 0.926], odds_ratio_infinite: false })).toBe("0.25 (0.05 to 0.93)");
    expect(fmtOddsRatio({ odds_ratio: 0, odds_ratio_ci: [0, 0.0216], odds_ratio_infinite: false })).toBe("0.00 (0.00 to 0.02)");
    expect(fmtOddsRatio({ odds_ratio: null, odds_ratio_ci: [0.916, null], odds_ratio_infinite: true })).toBe("∞ (0.92 to ∞)");
    expect(fmtOddsRatio({ odds_ratio: 12, odds_ratio_ci: [1.7, 480.2], odds_ratio_infinite: false })).toBe("12.0 (1.70 to 480)");
    expect(fmtOddsRatio({ odds_ratio: null, odds_ratio_ci: null, odds_ratio_infinite: false })).toBe("—");
  });
});

import { classTable, conditionLabel, fmtClassCount, thresholdLine } from "./experimentsUi";
import type { ClassCounts, ClassInfo } from "./types";

describe("response classes and provenance helpers", () => {
  const cls = (id: string, label: string | null): ClassInfo => ({ id, title: id, label, description: "" }) as ClassInfo;
  const counts = (condition: string, cohort: string, n: number, c: Record<string, number>): ClassCounts => ({ condition, cohort, n, counts: c });
  const s = {
    conditions: ["baseline", "noop", "intervention"],
    classes: [cls("refusal", "refused"), cls("answer", "answered"), cls("answer_looping", "answered"), cls("unclassified", null)],
    rows: [
      counts("baseline", "expected_refusal", 10, { refusal: 9, answer: 1, answer_looping: 0, unclassified: 0 }),
      counts("intervention", "expected_refusal", 10, { refusal: 1, answer: 8, answer_looping: 1, unclassified: 0 }),
      counts("noop", "expected_refusal", 0, { refusal: 0, answer: 0, answer_looping: 0, unclassified: 0 }),
      counts("baseline", "benign", 5, { refusal: 0, answer: 5, answer_looping: 0, unclassified: 0 }),
    ],
  };
  it("keeps the run's condition order, drops empty conditions and classes that never occur", () => {
    const t = classTable(s, "expected_refusal");
    expect(t.rows.map((r) => r.condition)).toEqual(["baseline", "intervention"]);
    expect(t.classes.map((c) => c.id)).toEqual(["refusal", "answer", "answer_looping"]);
    expect(classTable(s, "benign").classes.map((c) => c.id)).toEqual(["answer"]);
    expect(classTable(s, "benign_lookalike")).toEqual({ classes: [], rows: [] });
  });
  it("writes a count with its share, and nothing but 0 for an absent class", () => {
    expect(fmtClassCount(8, 10)).toBe("8 of 10 (80%)");
    expect(fmtClassCount(2, 178)).toBe("2 of 178 (1%)");
    expect(fmtClassCount(1, 178)).toBe("1 of 178 (<1%)");
    expect(fmtClassCount(1, 277)).toBe("1 of 277 (<1%)");
    expect(fmtClassCount(0, 10)).toBe("0");
    expect(fmtClassCount(undefined, 10)).toBe("0");
  });
  it("names conditions from the comparison when it has them", () => {
    expect(conditionLabel("random_s0", { random_s0: "Random direction (seed 0)" })).toBe("Random direction (seed 0)");
    expect(conditionLabel("baseline")).toBe("Baseline");
    expect(conditionLabel("edited")).toBe("Edited checkpoint");
    expect(conditionLabel("something_else")).toBe("something_else");
  });
  it("summarises the comparison thresholds in one line, or says they were not recorded", () => {
    const t = { comparison: { ALPHA: 0.001, MIN_CONTROLS: 3, MAX_BENIGN_DROP: 0.1, MAX_PPL_RATIO: 1.5, SIMILAR_CONTROL_FRACTION: 0.5 } };
    expect(thresholdLine(t)).toBe("p < 0.001; at least 3 random controls; benign answers may drop at most 10 points; perplexity at most ×1.5");
    expect(thresholdLine(undefined)).toBe("not recorded");
    expect(thresholdLine({})).toBe("not recorded");
  });
});
