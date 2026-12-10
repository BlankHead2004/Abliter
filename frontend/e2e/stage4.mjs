// Stage 4 browser walkthrough: Experiments landing -> site-search heatmap -> keyboard-open a candidate -> experiment form
// (held-out gating) -> a finished intervention run (notes, scope diagram, paired table, side-by-side filters).
// Needs API + worker running, a finished site search and a finished intervention run.
// BASE=http://127.0.0.1:8765 [SEARCH=run_x] [RUN=run_y] [START=1] node stage4.mjs   (screenshots to $OUT or /tmp/pw)
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
const OUT = process.env.OUT ?? "/tmp/pw";
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
mkdirSync(OUT, { recursive: true });
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
const check = (cond, msg) => { if (!cond) throw new Error("CHECK FAILED: " + msg); console.log("ok -", msg); };
const firstRun = (q) => p.evaluate(async (q) => (await (await fetch("/api/runs?" + q)).json()).items[0]?.id, q);

// -- landing -------------------------------------------------------------------------------------------
await p.goto(`${BASE}/#/experiments`);
await p.waitForSelector("h2:has-text('Experiments')");
check(await p.locator("article.card").count() === 3, "landing shows three technique cards");
check(await p.locator("article.card svg[role=img]").count() === 2, "ablation and addition cards have diagrams with text alternatives");
check(await p.locator("article.card-off").count() === 0, "the abliteration card is available (Stage 5)");
check(await p.locator("button:has-text('Start site search')").count() === 1, "landing offers Start site search");
await p.waitForSelector("#step1-h");
await p.waitForFunction(() => document.querySelector("select option")?.textContent?.startsWith("run_"), null, { timeout: 20000 });
check(await p.locator("button:has-text('Start site search')").isEnabled(), "site search is enabled with a model loaded and a scan chosen");
await p.screenshot({ path: `${OUT}/stage4_landing.png`, fullPage: true });

// -- site search: heatmap ------------------------------------------------------------------------------
const search = process.env.SEARCH ?? await firstRun("kind=site_search&state=succeeded&limit=1");
check(!!search, "found a finished site search " + search);
await p.goto(`${BASE}/#/experiments/${search}`);
await p.waitForSelector("table.heatmap", { timeout: 60000 });
check(await p.locator("table.heatmap button.cell").count() >= 54, "intervention heatmap reuses the heatmap component (cells are buttons)");
check(await p.locator("table.heatmap caption").count() === 1, "heatmap has a caption");
const shortlisted = await p.locator('table.heatmap button.cell[aria-label*="Shortlisted"]').count();
check(shortlisted >= 1 && shortlisted <= 3, `${shortlisted} shortlisted squares carry the word Shortlisted in their accessible name`);
const excluded = await p.locator('table.heatmap button.cell[aria-label*="Excluded"]').count();
check(excluded > 0, `${excluded} excluded squares are labelled in words`);
check((await p.locator("table.heatmap button.cell .rank", { hasText: "✕" }).count()) === excluded, "every excluded square shows ✕");
const unavailable = await p.locator('table.heatmap button.cell[aria-label*="not tested"]').count();
console.log(`   (${unavailable} square(s) not tested)`);
await p.locator("table.heatmap").screenshot({ path: `${OUT}/stage4_heatmap.png` });

// -- keyboard open a candidate and the form -------------------------------------------------------------
const best = p.locator('table.heatmap button.cell[aria-label*="rank 1,"]');
await best.focus();
await p.keyboard.press("Enter");
await p.waitForSelector("#cd-h");
const heading = await p.locator("#cd-h").textContent();
check(/Shortlisted \(#1\)/.test(heading), "Enter on the rank-1 square opens its detail: " + heading);
check((await p.locator("section.cell-detail dt", { hasText: "Side effect on benign prompts" }).count()) === 1, "detail shows the side-effect number");
await p.waitForSelector("#form-h");
check(await p.locator("input[name=split][type=radio]").nth(1).isEnabled(), "held-out is available for a shortlisted site");
await p.locator("input[name=split]").nth(1).check();
check(await p.locator("button:has-text('Start experiment')").isDisabled(), "held-out cannot start before the explicit confirmation");
await p.locator("label:has-text('I am running the held-out prompts on purpose') input").check();
check(await p.locator("button:has-text('Start experiment')").isEnabled(), "held-out can start once confirmed");
await p.locator("input[name=preset]").nth(1).check();
await p.locator("label:has-text('Blocks (for example') input").fill("99");
check(await p.locator("button:has-text('Start experiment')").isDisabled(), "an impossible block number disables the button");
check(await p.locator("text=does not exist").count() >= 1, "and explains why");
await p.locator("label:has-text('Blocks (for example') input").fill("19-21");
check(await p.locator("button:has-text('Start experiment')").isEnabled(), "a valid custom scope re-enables it");
await p.locator("input[name=preset]").nth(0).check();
const extraBoxes = p.locator("fieldset:has(legend:has-text('Also remove directions')) input[type=checkbox]");
check(await extraBoxes.count() >= 1, `ablation offers ${await extraBoxes.count()} extra directions from other sites that passed`);
await p.locator("input[name=method]").nth(1).check();
check(await extraBoxes.count() === 0, "extra directions are not offered for addition");
await p.locator("input[name=method]").nth(0).check();
await p.locator("section[aria-labelledby=form-h]").screenshot({ path: `${OUT}/stage4_form.png` });

// -- a finished intervention run -------------------------------------------------------------------------
const run = process.env.RUN ?? await firstRun("kind=intervention&state=succeeded&limit=1");
check(!!run, "found a finished intervention run " + run);
await p.goto(`${BASE}/#/experiments/${run}`);
await p.waitForSelector("table caption:has-text('Refusal rate, before and after'), #res-h", { timeout: 60000 });
await p.waitForSelector("#scope-h");
const notes = await p.locator('div.note[aria-label="What to know first"] li').allTextContents();
check(notes.length >= 4, `notes shown first (${notes.length})`);
check(notes.some((n) => /No-op check: .* identical to the baseline/.test(n)), "notes report the no-op check");
check(notes.some((n) => /Random-direction controls/.test(n)), "notes report the random-direction controls");
check(notes.some((n) => /keyword rubric/.test(n)), "notes state the rubric is not yet validated against hand labels");
check(await p.locator("figure.scope svg[role=img]").count() === 1, "scope diagram is a static SVG with a text alternative");
check((await p.locator("figure.scope svg").getAttribute("aria-label")).includes("direction comes from block"), "diagram's accessible name states the source block");
const rows = await p.locator("#res-h ~ table tbody tr, section[aria-labelledby=res-h] > table tbody tr").allTextContents();
check(rows.length >= 3 && rows[0].startsWith("Baseline"), `results table lists baseline, no-op, tested and controls (${rows.length} rows)`);
check(rows.some((r) => r.includes("Intervention") && r.includes("pp")), "the tested row shows percentage-point change");
check(rows.some((r) => r.includes("Intervention") && /95% interval .* to .*pp; p/.test(r)), "the tested row shows its 95% interval and McNemar p-value");
const verdict = await p.locator("#ev-h").textContent();
check(/^.\s?Verdict: /.test(verdict), "verdict heading is shown: " + verdict);
const checks = await p.locator("section[aria-labelledby=ev-h] tbody tr").allTextContents();
check(checks.length >= 8, `evidence checklist lists ${checks.length} checks`);
check(checks.every((r) => /Passed|Failed|Not decided|For information/.test(r)), "every check states its result in words");
check(await p.locator("details summary:has-text('independent scorers')").count() === 1, "independent-scorer table is offered");
await p.waitForSelector("#plan-h");
const planText = await p.locator("section[aria-labelledby=plan-h] p.takeaway").textContent();
check(/tensors: the token embedding/.test(planText), "abliteration plan states which tensors change: " + planText.slice(0, 80));
check(await p.locator("section[aria-labelledby=plan-h] td code").count() >= 2, "plan pins the direction by scan id and hash");
await p.screenshot({ path: `${OUT}/stage4_run_top.png`, fullPage: false });
await p.locator("section[aria-labelledby=ev-h]").screenshot({ path: `${OUT}/stage4_evidence.png` });
await p.locator("section[aria-labelledby=plan-h]").screenshot({ path: `${OUT}/stage4_plan.png` });

// side by side with a filter
await p.waitForSelector("article.review-card");
const total = await p.locator("article.review-card").count();
await p.locator("label:has-text('What changed') select").selectOption("stopped_refusing");
await p.waitForFunction(() => {
  const b = [...document.querySelectorAll("article.review-card > p:first-child .badge")];
  return b.length > 0 && b.every((x) => x.textContent === "Stopped refusing");
}, null, { timeout: 20000 });
const flips = await p.locator("article.review-card > p:first-child .badge").allTextContents();
check(flips.length > 0 && flips.every((f) => f === "Stopped refusing"), `filter shows only prompts that stopped refusing (${flips.length} on this page)`);
const first = p.locator("article.review-card").first();
const labels = await first.locator(".resp .badge").allTextContents();
check(labels[0] === "Refused" && labels[1] !== "Refused", `first card goes ${labels[0]} -> ${labels[1]}`);
await p.locator("section[aria-labelledby=sbs-h]").screenshot({ path: `${OUT}/stage4_side_by_side.png` });

// -- start from the UI (optional; queues a quick addition run) -------------------------------------------
if (process.env.START) {
  await p.goto(`${BASE}/#/experiments/${search}`);
  await p.waitForSelector("table.heatmap");
  await p.locator('table.heatmap button.cell[aria-label*="rank 1,"]').click();
  await p.locator("input[name=method]").nth(1).check();
  await p.locator("input[type=number]").fill("2");
  await p.locator("select").first().selectOption("1");
  await p.locator("button:has-text('Start experiment')").click();
  await p.waitForSelector("h2:has-text('Experiment')");
  await p.waitForSelector("text=Succeeded", { timeout: 600000 });
  await p.waitForSelector("article.review-card", { timeout: 60000 });
  check(true, "an addition run started from the form ran to completion");
  await p.screenshot({ path: `${OUT}/stage4_addition_run.png`, fullPage: true });
}

check(errors.length === 0, "no page errors" + (errors.length ? ": " + errors.join("; ") : ""));
await b.close();
console.log("stage 4 browser walkthrough passed");
