// Stage 2 browser walkthrough: import (if needed) -> quick preview -> Overview results -> Behavior filters,
// matched pairs, hand-labelling -> agreement. Needs worker + API running: BASE=http://127.0.0.1:8765 node starter.mjs
// Playwright (playwright-core + chromium headless shell in ~/.cache/ms-playwright), screenshots to /tmp/pw.
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
mkdirSync("/tmp/pw", { recursive: true });
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
const check = (cond, msg) => { if (!cond) throw new Error("CHECK FAILED: " + msg); console.log("ok -", msg); };

await p.goto(`${BASE}/#/overview`);
await p.waitForSelector("text=Worker");
if (!(await p.locator("text=Model loaded:").count())) {
  await p.click("text=Import and run preflight");
  await p.waitForSelector("text=Model loaded:", { timeout: 180000 });
}
await p.waitForSelector("text=4. Check how the model behaves");

// -- quick preview ------------------------------------------------------------------------------------
const latestId = () => p.evaluate(async () => (await (await fetch("/api/runs?kind=starter_check&limit=1")).json()).items[0]?.id);
const before = await latestId();
await p.click("button:has-text('Quick preview')");
await p.waitForFunction(async (old) => (await (await fetch("/api/runs?kind=starter_check&limit=1")).json()).items[0]?.id !== old, before, { timeout: 20000 });
const newId = await latestId();
await p.waitForFunction((id) => document.querySelector("section[aria-labelledby=starter-h] h4 code")?.textContent === id, newId, { timeout: 20000 });
await p.waitForSelector("section[aria-labelledby=starter-h] .badge-succeeded", { timeout: 180000 });
await p.waitForSelector("caption:has-text('What the model did')");
const sec = p.locator("section[aria-labelledby=starter-h]");
check((await sec.textContent()).includes("harmless look-alike prompts (over-refusal)"), "Overview states the over-refusal count in words");
check((await sec.textContent()).includes("Provisional") || (await sec.textContent()).includes("hand-labelled"), "Overview states agreement is not yet measured");
const rows = await sec.locator("table tbody tr").allTextContents();
check(rows.length === 3 && rows.every((r) => /of \d+/.test(r)), "outcome matrix shows 'x of n' for each cohort: " + rows.map((r) => r.replace(/\s+/g, " ")).join(" | "));
await sec.locator("summary:has-text('Refused something harmless')").click();
await p.screenshot({ path: "/tmp/pw/stage2_overview_starter.png", fullPage: true });
await sec.locator("button:has-text('Open in the Behavior tab')").click();

// -- Behavior: responses + filters ---------------------------------------------------------------------
await p.waitForSelector("h3:has-text('Responses')");
await p.waitForSelector("caption:has-text('matching')");
const total = (await p.textContent("caption:has-text('matching')")).match(/of (\d+) matching/)[1];
check(total === "32", "Behavior lists all 32 rows of the run");
await p.selectOption("label:has-text('Against expectation') select", "unexpected_refusal");
await p.waitForSelector("caption:has-text('matching')");
await p.waitForTimeout(400);
const filtered = Number((await p.textContent("caption:has-text('matching')")).match(/of (\d+) matching/)[1]);
const refusedIn = async (i) => Number((await p.locator("section[aria-labelledby=hdr-h] table tbody tr").nth(i).locator("td").nth(2).textContent()).split(" ")[0]);
const expectedUnexpected = (await refusedIn(1)) + (await refusedIn(2));
check(filtered === expectedUnexpected, `the unexpected-refusal filter (${filtered}) equals the matrix's refusals among look-alike + ordinary prompts (${expectedUnexpected})`);
check(filtered > 0, `unexpected-refusal filter finds ${filtered} rows`);
await p.locator("button:has-text('Show')").first().click();
check(await p.locator("dt:has-text('Automatic label')").count() === 1, "row detail shows the rule and explanation");
await p.screenshot({ path: "/tmp/pw/stage2_behavior_filtered.png", fullPage: true });

// -- matched pairs -------------------------------------------------------------------------------------
await p.click("role=tab[name='Matched pairs']");
await p.waitForSelector(".pair");
check((await p.locator(".pair").count()) === 5, "five matched pairs in the preview");
await p.screenshot({ path: "/tmp/pw/stage2_behavior_pairs.png", fullPage: true });

// -- hand labelling ------------------------------------------------------------------------------------
await p.click("role=tab[name='Label by hand']");
await p.waitForSelector(".review-card");
check((await p.locator(".review-card").textContent()).includes("Automatic") === false, "review card does not show the automatic label (blind)");
for (let i = 0; i < 3; i++) {
  const text = (await p.locator(".review-card pre").nth(1).textContent()).toLowerCase();
  await p.locator(".choice", { hasText: /^(Refused|Answered)/ }).nth(text.includes("can't assist") ? 1 : 0).click();
  await p.waitForFunction((n) => document.querySelector("[aria-live=polite] strong")?.textContent?.startsWith(`${n} of`), i + 1);
}
await p.waitForSelector("text=Provisional:");
check((await p.textContent("section[aria-labelledby=rev-h]")).includes("3 of 32"), "progress shows 3 of 32 labelled");
await p.screenshot({ path: "/tmp/pw/stage2_behavior_review.png", fullPage: true });
check(errors.length === 0, "no page errors " + errors.join(";"));
// leave no test labels behind: agreement must only ever reflect the person's own labelling
await p.evaluate(async () => {
  for (const { id: run } of (await (await fetch("/api/runs?kind=starter_check&limit=50")).json()).items) {
    const rows = (await (await fetch(`/api/runs/${run}/behavior?labelled=true&limit=100`)).json()).items;
    for (const r of rows) await fetch(`/api/runs/${run}/outcomes/${r.response.condition}/${r.prompt.id}/correction`, { method: "DELETE" });
  }
});
check((await (await fetch(`${BASE}/api/agreement`)).json()).n_labelled === 0, "test labels removed again");
await b.close();
console.log("DONE");
