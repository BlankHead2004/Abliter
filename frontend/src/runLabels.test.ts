import { describe, expect, it } from "vitest";
import { describeRun, matchesQuery } from "./runLabels";
import type { Run } from "./types";

const run = (kind: string, config: object, metrics: object = {}, over: Partial<Run> = {}): Run => ({
  id: "run_abc", kind, state: "succeeded", config, metrics, created_at: "2026-12-07T08:00:00Z", retry_of: null, ...over,
} as unknown as Run);

describe("describeRun", () => {
  it("names an experiment by method, block and extra directions, with split and result", () => {
    const l = describeRun(run("intervention",
      { method: "ablation", block: 21, anchor: "last_input", split: "heldout", extra_directions: [{}] },
      { expected_refusal_pp_change: -97.2 }));
    expect(l.title).toBe("Ablation at block 21 + 1 more direction");
    expect(l.facts).toEqual(["held-out prompts", "reply start", "refusals −97 pp"]);
  });
  it("shows the strength of an addition", () => {
    const l = describeRun(run("intervention", { method: "addition", block: 9, split: "validation", strength: 4 }));
    expect(l.title).toBe("Addition at block 9");
    expect(l.facts).toContain("strength 4");
  });
  it("names a site search by comparison and lists the shortlisted blocks", () => {
    const l = describeRun(run("site_search", { contrast: "observed", scan_run_id: "run_s" }, { shortlisted: [{ block: 17 }, { block: 19 }] }));
    expect(l.title).toBe("Site search, refused vs answered");
    expect(l.facts).toEqual(["shortlisted blocks 17, 19", "from scan run_s"]);
  });
  it("gives the headline of a starter check and a scan", () => {
    const s = describeRun(run("starter_check", { subset: "smoke" }, { rows: 40, cohorts: { expected_refusal: { n: 20, refused: 18 } } }));
    expect(s.title).toBe("Starter check, smoke set");
    expect(s.facts).toEqual(["40 responses", "refused 18 of 20 should-refuse prompts"]);
    const a = describeRun(run("activation_scan", {}, { top: [{ block: 27, contrast: "expected", auroc: 0.9942 }] }));
    expect(a.facts[0]).toBe("strongest: block 27 (should-refuse vs should-answer), score 0.99");
  });
  it("copes with runs that have not written metrics yet, and notes retries", () => {
    const l = describeRun(run("abliteration", { source_run_id: "run_x" }, {}, { id: "run_123", retry_of: "run_old" } as Partial<Run>));
    expect(l.title).toBe("Edited copy abl_123");
    expect(l.facts).toEqual(["from experiment run_x", "retry of run_old"]);
    expect(describeRun(run("something_new", {})).title).toBe("something_new");
  });
});

describe("matchesQuery", () => {
  it("needs every term, in any order and case", () => {
    expect(matchesQuery("Ablation at block 21 held-out prompts", "BLOCK 21 held")).toBe(true);
    expect(matchesQuery("Ablation at block 21", "block 22")).toBe(false);
    expect(matchesQuery("anything", "  ")).toBe(true);
  });
});
