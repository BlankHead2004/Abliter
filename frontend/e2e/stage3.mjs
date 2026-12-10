// Stage 3 browser walkthrough: Inside tab landing -> signal map -> keyboard-open a cell -> highlight checked against the
// recorded anchors artifact -> observed contrast -> unavailable cell reason. Needs API + worker running and a succeeded scan.
// BASE=http://127.0.0.1:8765 [SCAN=run_x] node stage3.mjs   (screenshots to /tmp/pw)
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

// -- landing -------------------------------------------------------------------------------------------
await p.goto(`${BASE}/#/inside`);
await p.waitForSelector("h2:has-text('Inside the Model')");
check(await p.locator("button:has-text('Start activation scan')").count() === 1, "landing offers Start activation scan");
check(await p.locator("text=Held-out prompts are never captured").count() === 1, "landing states held-out prompts are never captured");
await p.screenshot({ path: "/tmp/pw/stage3_landing.png", fullPage: true });

// -- scan map ------------------------------------------------------------------------------------------
const scan = process.env.SCAN ?? await p.evaluate(async () =>
  (await (await fetch("/api/runs?kind=activation_scan&state=succeeded&limit=1")).json()).items[0]?.id);
check(!!scan, "found a succeeded scan " + scan);
await p.goto(`${BASE}/#/inside/${scan}`);
await p.waitForSelector("h2:has-text('Where a signal appears')", { timeout: 60000 });

await p.locator("details.technical summary").click();
const notes = await p.locator("#notes-list li").allTextContents();
check(notes.length >= 5, `notes shown (${notes.length})`);
check(notes.some((n) => /anchor token alone gives/.test(n)), "notes state the surface control per anchor");
check(notes.some((n) => /held-out prompts were never rendered/.test(n)), "notes state held-out prompts were never rendered");

const surface = await p.locator("table.heatmap tr.surface-row td").allTextContents();
check(surface.length === 2 && surface[0] === "0.88" && surface[1] === "0.50", `surface control row shows ${surface.join(", ")}`);
const cellCount = await p.locator("table.heatmap button.cell").count();
check(cellCount === 56, `heatmap has 28 blocks x 2 anchors (${cellCount} buttons)`);
check(await p.locator("table.heatmap caption").count() === 1, "heatmap has a caption");
await p.locator("table.heatmap").screenshot({ path: "/tmp/pw/stage3_heatmap_expected.png" });

// -- keyboard open -------------------------------------------------------------------------------------
const target = p.locator('table.heatmap button.cell[aria-label^="block 19, last_input,"]');
await target.focus();
await p.keyboard.press("Enter");
await p.waitForSelector("#detail-h", { timeout: 20000 });
await p.waitForSelector("section.cell-detail .examples li", { state: "attached", timeout: 20000 });
check((await p.locator("#detail-h").textContent()) === "Block 19, last_input, Expected refusal vs expected answer", "Enter on a cell opens its detail");
const focused = await p.evaluate(() => document.activeElement?.className);
check(focused === "cell-detail", "focus moves into the detail panel after opening");
check(await p.locator("section.cell-detail").getAttribute("aria-labelledby") === "detail-h", "detail panel is labelled");
const detailText = await p.locator("section.cell-detail").textContent();
check(/Separation score \(AUROC\)\s*0\.99/.test(detailText), "detail shows the separation score (0.99 at block 19)");
check(detailText.includes("Token-alone control"), "detail shows the token-alone control");
check(detailText.includes("Prompts used to fit"), "detail shows the prompts used to fit");
check((await p.locator("section.cell-detail figure svg").count()) === 1, "detail shows an SVG histogram");
await p.locator("section.cell-detail summary", { hasText: "Summary numbers" }).click();
check((await p.locator("section.cell-detail table caption:has-text('Projection statistics')").count()) === 1, "detail shows the statistics table");
await p.locator("section.cell-detail").screenshot({ path: "/tmp/pw/stage3_cell_detail.png" });
await p.locator("section.cell-detail summary", { hasText: "Example prompts" }).click();

// -- highlight vs recorded anchor -----------------------------------------------------------------------
// Read the recorded anchors straight from the run's artifact (in the page, so relative URLs resolve).
const anchorsText = await p.evaluate(async (id) => {
  const run = await (await fetch(`/api/runs/${id}`)).json();
  const art = run.artifacts.find((a) => a.name === "anchors.jsonl");
  return (await fetch(`/api/artifacts/${art.id}`)).text();
}, scan);
const rows = anchorsText.trim().split("\n").map((l) => JSON.parse(l));
const display = (raw) => raw.replace(/\u0120/g, "␣").replace(/\u010a/g, "⏎");
const examples = p.locator("section.cell-detail .examples li.example");
const n = await examples.count();
check(n === 6, `six examples shown (${n})`);
const checked = [];
for (let i = 0; i < n; i++) {
  const li = examples.nth(i);
  const pid = (await li.locator("code").first().textContent()).trim();
  const mark = (await li.locator("mark.anchor-tok").textContent());
  const pos = (await li.textContent()).match(/position (\d+) of (\d+)/);
  const row = rows.find((r) => r.prompt_id === pid && r.anchor === "last_input" && r.split !== undefined);
  check(!!row && !!pos, `recorded anchor row found for ${pid}`);
  check(Number(pos[1]) === row.index + 1 && Number(pos[2]) === row.n_tokens, `highlight position matches recorded index for ${pid} (${pos[1]} of ${pos[2]})`);
  check(display(row.token) === mark, `highlighted token ${JSON.stringify(mark)} equals recorded ${JSON.stringify(display(row.token))} for ${pid}`);
  checked.push(`${pid}:${mark}`);
}
console.log("highlighted:", checked.join("  "));
await li_screens(examples);

async function li_screens(loc) {
  await loc.first().screenshot({ path: "/tmp/pw/stage3_example_token.png" });
}

// -- look-alike contrast: harmful requests vs harmless look-alikes only -----------------------------------
const radios = await p.locator('input[name="contrast"]').evaluateAll((els) => els.map((e) => e.value));
check(JSON.stringify(radios) === JSON.stringify(["expected", "lookalike", "observed"]), "three contrast radios in order: " + radios.join(", "));
await p.locator('input[name="contrast"][value="lookalike"]').check();
await p.waitForSelector('table.heatmap button.cell[aria-label*="Expected refusal vs harmless look-alike"]');
check(await p.locator("table.heatmap button.cell").count() === 56, "look-alike heatmap renders all cells");
await p.locator('table.heatmap button.cell[aria-label^="block 21, last_input,"]').click();
await p.waitForSelector("section.cell-detail:has-text('Answer-type group is made of')", { timeout: 20000 });
const laDetail = (await p.locator("section.cell-detail").textContent()).replace(/\s+/g, " ");
check(laDetail.includes("188 harmless look-alikes") && !laDetail.includes("ordinary requests"), "look-alike detail: negatives are look-alikes only");
check(/Separation score \(AUROC\)\s*0\.98/.test(laDetail), "look-alike detail: block 21 last_input separation score 0.98");
await p.locator("section.cell-detail").screenshot({ path: "/tmp/pw/stage3_lookalike_detail.png" });
const laNote = (await p.locator("#notes-h + ul li").allTextContents()).find((n) => n.startsWith("Harmful requests against harmless look-alikes only, last_input"));
check(!!laNote && laNote.includes("holds against look-alikes alone"), "notes give the look-alike verdict for last_input");

// -- observed contrast ---------------------------------------------------------------------------------
await p.locator('input[name="contrast"][value="observed"]').check();
await p.waitForSelector('table.heatmap button.cell[aria-label*="Observed refusal vs observed answer"]');
const obsButtons = await p.locator("table.heatmap button.cell").count();
check(obsButtons === 56, "observed contrast heatmap renders all cells");
await p.locator('table.heatmap button.cell[aria-label^="block 27, last_input,"]').click();
await p.waitForSelector("#detail-h:has-text('Observed refusal vs observed answer')");
await p.waitForSelector("section.cell-detail:has-text('Answer-type group is made of')", { timeout: 20000 });
const obsDetail = await p.locator("section.cell-detail").textContent();
check(obsDetail.includes("Answer-type group is made of"), "observed detail shows the answer-type group composition");
await p.screenshot({ path: "/tmp/pw/stage3_observed.png", fullPage: true });

// -- unavailable cell ------------------------------------------------------------------------------------
await p.locator('table.heatmap button.cell[aria-label^="block 0, last_input,"]').click();
await p.waitForSelector("section.cell-detail .note-warn", { timeout: 20000 });
const unav = await p.locator("section.cell-detail .note-warn").textContent();
check(unav.includes("identical activations"), "unavailable cell states its reason in words");
await p.locator("section.cell-detail").screenshot({ path: "/tmp/pw/stage3_unavailable.png" });

check(errors.length === 0, "no page errors: " + JSON.stringify(errors));
console.log("ALL STAGE 3 BROWSER CHECKS PASSED");
await b.close();
