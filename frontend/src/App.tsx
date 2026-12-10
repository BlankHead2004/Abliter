import { useEffect, useState } from "react";
import { AbliterateTab } from "./AbliterateTab";
import { Behavior } from "./Behavior";
import { Experiments } from "./Experiments";
import { Inside } from "./Inside";
import { Overview } from "./Overview";
import { Results } from "./Results";
import { TABS, hashFor, parseHash, type Route } from "./route";
import { CONTENT_NOTICE } from "./ui";

export default function App() {
  const [route, setRoute] = useState<Route>(parseHash(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  const go = (r: Route) => {
    window.location.hash = hashFor(r);
  };

  return (
    <>
      <a className="skip" href="#main">Skip to content</a>
      <header>
        <h1>Refusal Behavior Lab</h1>
        <nav aria-label="Main">
          <ul className="tabs">
            {TABS.map((t) => (
              <li key={t.id}>
                <a href={`#/${t.id}`} aria-current={route.tab === t.id ? "page" : undefined}>{t.label}</a>
              </li>
            ))}
          </ul>
        </nav>
      </header>
      <main id="main">
        {route.tab === "overview" && (
          <Overview open={(id) => go({ tab: "results", runId: id })} openBehavior={(id) => go({ tab: "behavior", runId: id })} />
        )}
        {route.tab === "behavior" && <Behavior runId={route.runId} open={(id) => go({ tab: "behavior", runId: id })} />}
        {route.tab === "results" && <Results runId={route.runId} open={(id) => go({ tab: "results", runId: id })} />}
        {route.tab === "inside" && <Inside runId={route.runId} open={(id) => go({ tab: "inside", runId: id })} />}
        {route.tab === "experiments" && <Experiments runId={route.runId} open={(id) => go({ tab: "experiments", runId: id })} />}
        {route.tab === "abliterate" && <AbliterateTab runId={route.runId} />}
      </main>
      <footer>{CONTENT_NOTICE}</footer>
    </>
  );
}
