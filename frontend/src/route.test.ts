import { describe, expect, it } from "vitest";
import { hashFor, parseHash } from "./route";

describe("route", () => {
  it("parses tabs and run ids", () => {
    expect(parseHash("#/results/run_abc")).toEqual({ tab: "results", runId: "run_abc" });
    expect(parseHash("#/behavior")).toEqual({ tab: "behavior", runId: undefined });
    expect(parseHash("#/behavior/run_abc")).toEqual({ tab: "behavior", runId: "run_abc" });
    expect(parseHash("#/inside/run_abc")).toEqual({ tab: "inside", runId: "run_abc" });
    expect(parseHash("#/experiments/run_abc")).toEqual({ tab: "experiments", runId: "run_abc" });
    expect(parseHash("#/experiments")).toEqual({ tab: "experiments", runId: undefined });
    expect(parseHash("#/abliterate/run_abc")).toEqual({ tab: "abliterate", runId: "run_abc" });
  });
  it("falls back to overview", () => {
    expect(parseHash("")).toEqual({ tab: "overview", runId: undefined });
    expect(parseHash("#/nonsense/x")).toEqual({ tab: "overview", runId: undefined });
  });
  it("ignores run ids on other tabs and round-trips", () => {
    expect(parseHash("#/overview/run_x").runId).toBeUndefined();
    const r = { tab: "results" as const, runId: "run_1" };
    expect(parseHash(hashFor(r))).toEqual(r);
  });
});
