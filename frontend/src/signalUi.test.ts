import { describe, expect, it } from "vitest";
import { blockStage, cellLabel, cellShade, countText, fmtAuroc, plainCell, scoreBand } from "./signalUi";
import type { SignalCell } from "./types";

const base: SignalCell = {
  anchor: "last_input", auroc: 0.9, block: 14, contrast: "expected", excluded_missing_anchor: 0, fit_norm: 1,
  n_negative_discovery: 20, n_negative_validation: 12, n_positive_discovery: 30, n_positive_validation: 18,
  rank: 3, reason: "", status: "available", surface_auroc: 0.5,
};

describe("signal UI helpers", () => {
  it("prints two decimals and an em dash for missing values", () => {
    expect(fmtAuroc(0.9)).toBe("0.90");
    expect(fmtAuroc(0.955)).toMatch(/^0\.9[56]$/);
    expect(fmtAuroc(null)).toBe("—");
  });

  it("darkens with AUROC and switches text colour for dark cells", () => {
    const low = cellShade(0.5);
    const high = cellShade(1);
    expect(low.background).toMatch(/hsl\(212 72% 96/);
    expect(high.background).toMatch(/hsl\(212 72% 34/);
    expect(low.color).toBe("#111111");
    expect(high.color).toBe("#ffffff");
  });

  it("unavailable cells are patterned, not blank", () => {
    expect(cellShade(null).background).toContain("repeating-linear-gradient");
  });

  it("accessible label carries the value, rank, and reason without colour", () => {
    expect(cellLabel(base, 14, "expected")).toBe(
      "block 14, last_input, expected: separation score (AUROC) 0.90, rank 3 in this comparison. Open details.",
    );
    const off = { ...base, status: "unavailable" as const, auroc: null, reason: "identical activations: every prompt has the same vector" };
    expect(cellLabel(off, 0, "observed")).toContain("unavailable. identical activations");
  });

  it("pluralises counts", () => {
    expect(countText(1, "prompt")).toBe("1 prompt");
    expect(countText(0, "prompt")).toBe("0 prompts");
  });
});

describe("plain-language reading", () => {
  it("splits the model into thirds", () => {
    expect([0, 9, 10, 18, 19, 27].map((b) => blockStage(b, 28))).toEqual(["early", "early", "middle", "middle", "late", "late"]);
  });
  it("names score bands", () => {
    expect(scoreBand(0.52).name).toBe("no signal");
    expect(scoreBand(0.8).name).toBe("clear");
    expect(scoreBand(0.99).name).toBe("near perfect");
  });
  it("says whether the token alone explains the score", () => {
    expect(plainCell(0.99, 0.6, 21, 28)).toContain("99 times out of 100");
    expect(plainCell(0.99, 0.6, 21, 28)).toContain("model's own processing");
    expect(plainCell(0.9, 0.88, 3, 28)).toContain("words themselves explain this");
    expect(plainCell(null, null, 3, 28)).toContain("could not be scored");
  });
});
