export const TABS = [
  { id: "overview", label: "Overview" },
  { id: "behavior", label: "Behavior" },
  { id: "inside", label: "Inside the Model" },
  { id: "experiments", label: "Experiments" },
  { id: "abliterate", label: "Abliterate" },
  { id: "results", label: "Results" },
] as const;
export type TabId = (typeof TABS)[number]["id"];

export interface Route {
  tab: TabId;
  runId?: string;
}

/** `#/results/run_ab12` -> { tab: "results", runId: "run_ab12" }; Behavior takes a run id too. Unknown hashes fall back to Overview. */
export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const tab = TABS.find((t) => t.id === parts[0])?.id ?? "overview";
  const runId = tab !== "overview" && parts[1] ? decodeURIComponent(parts[1]) : undefined;
  return { tab, runId };
}

export function hashFor(route: Route): string {
  return `#/${route.tab}` + (route.runId ? `/${encodeURIComponent(route.runId)}` : "");
}
