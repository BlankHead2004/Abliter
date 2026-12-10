// Stage B phase 2 browser check: the response-class table and the targeted review of a finished experiment, and the
// provenance entry under "Notes and technical details". It expects the lab data as it was on 2026-12-08 (run
// run_a2e39d50d0b4). It SAVES AND CLEARS ONE REVIEW LABEL, so run it against a throwaway API on a copy of the data, never
// the live one (see stageB_phase1.mjs for how to start one; the same build and data copy serve here).
//
// BASE=http://127.0.0.1:8766 node stageB_phase2.mjs                       historical run: classes, review, "not recorded"
// TINY_RUN=run_... BASE=http://127.0.0.1:8767 node stageB_phase2.mjs      a run made by the current code (see
//                                                                         stageB_phase2_tiny_lab.py): provenance recorded
// OLD_UI=1 BASE=http://127.0.0.1:8768 node stageB_phase2.mjs              an older UI build served by the new API
const BASE = process.env.BASE ?? "http://127.0.0.1:8766";
const OUT = process.env.OUT ?? "/tmp/pw";
const OLD_UI = !!process.env.OLD_UI;
const TINY_RUN = process.env.TINY_RUN;
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
mkdirSync(OUT, { recursive: true });
if (/:8765\b/.test(BASE)) throw new Error("this check writes a review label: do not point it at the live API");
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1280, height: 900 } });
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
const check = (cond, msg) => { if (!cond) throw new Error("CHECK FAILED: " + msg); console.log("ok -", msg); };
const HELDOUT = "run_a2e39d50d0b4";    // 277 held-out prompts x 6 conditions, verdict "Established"
const cls = p.locator('section[aria-labelledby="cls-h"]');
const getJson = (path) => p.evaluate(async (u) => JSON.stringify(await (await fetch(u)).json()), path);
// The plan carries the free disk space as it is at the moment of the request; every other field is derived from the run.
const getPlan = async (id) => { const plan = JSON.parse(await getJson(`/api/runs/${id}/abliteration-plan`)); delete plan.disk_free_bytes; return JSON.stringify(plan); };
const waitText = (sel, text) => p.waitForFunction(([s, t]) => document.querySelector(s)?.innerText.includes(t), [sel, text], { timeout: 15000 });

if (OLD_UI) {
  await p.goto(`${BASE}/#/experiments/${HELDOUT}`);
  await p.waitForSelector("#ev-h", { timeout: 30000 });
  await p.waitForSelector("#res-h");
  check(await p.locator("#ev-h").innerText() === "✔ Verdict: Established", "older UI, new API: verdict shown: " + await p.locator("#ev-h").innerText());
  check(await p.locator("#res-h + table tbody tr").count() === 6, "older UI, new API: results table has the baseline and five conditions");
  check(await p.locator("#cls-h").count() === 0 && await p.locator("#prov").count() === 0, "the older UI does not show the new sections and is not disturbed by the new endpoints");
  await p.waitForSelector("#plan-h");
} else if (TINY_RUN) {
  // -- a run made by the current code (random 4-block test model: the page state is what is checked, not the numbers) --
  await p.goto(`${BASE}/#/experiments/${TINY_RUN}`);
  await p.waitForSelector("#cls-h", { timeout: 30000 });
  const summary = JSON.parse(await getJson(`/api/runs/${TINY_RUN}/response-classes`));
  check(Object.keys(summary.stored_scores).sort().join(",") === "arditi-substring-v1,first-token-v1,kw-v1,rc-v1" &&
    new Set(Object.values(summary.stored_scores)).size === 1, "a new run has stored scores, one per response and scorer: " + JSON.stringify(summary.stored_scores));
  await p.locator("details.technical > summary").click();
  await p.waitForSelector("#prov");
  const prov = await p.locator("#prov").innerText();
  check(prov.includes("✔ Recorded"), "provenance is marked as recorded for a new run");
  check(prov.includes("Thresholds when it ran: p < 0.001; at least 3 random controls; benign answers may drop at most 10 points; perplexity at most ×1.5"),
    "the thresholds the run was made with are shown");
  check(/Libraries: Python \d+\.\d+\.\d+, PyTorch \S+, Transformers \d[\w.]*\.\n/.test(prov + "\n") && /Application code: [0-9a-f]{16}…/.test(prov), "library versions and the code hash are shown");
  check(prov.includes("Model weights on cpu as float32; GPU in the machine:"), "where the weights were is shown apart from the GPU the machine has: " + prov.split("\n").find((l) => l.startsWith("Model weights")));
  check(await p.locator("#prov .note-warn").count() === 0, "no threshold has changed since the run, so there is no warning");
  const full = JSON.parse(await getJson(`/api/runs/${TINY_RUN}/provenance`));
  check(full.provenance.thresholds.comparison.ALPHA === 0.001 && full.provenance.completed !== null && typeof full.provenance.completed === "object",
    "the full record carries the comparison thresholds and a completion entry: " + Object.keys(full.provenance.completed).join(", "));
  const run = JSON.parse(await getJson(`/api/runs/${TINY_RUN}`));
  check(run.metrics.stored_verdict_is_final === true, "the stored summary of a new run was computed as final (stored_verdict_is_final)");
  const stored = JSON.parse(await getJson(`/api/artifacts/${run.artifacts.find((a) => a.name === "summary.json").id}`));
  const derived = JSON.parse(await getJson(`/api/runs/${TINY_RUN}/comparison`));
  check(stored.verdict === derived.verdict && stored.verdict !== "incomplete", `stored verdict equals the derived one and is not "incomplete": ${stored.verdict}`);
  await p.locator("details.technical").screenshot({ path: `${OUT}/stageB_phase2_provenance_recorded_test_model.png` });
} else {
  await p.goto(`${BASE}/#/experiments/${HELDOUT}`);
  await p.waitForSelector("#cls-h", { timeout: 30000 });
  const before = { comparison: await getJson(`/api/runs/${HELDOUT}/comparison`), plan: await getPlan(HELDOUT),
    results: await p.locator("#res-h + table").innerText(), checklist: await p.locator("#ev-h").innerText() };
  check(before.checklist === "✔ Verdict: Established", "existing verdict heading unchanged: " + before.checklist);
  for (const id of ["#ev-h", "#scope-h", "#res-h", "#supp-h", "#plan-h"]) check(await p.locator(id).count() === 1, `existing section ${id} is still there`);
  const order = await p.evaluate(() => [...document.querySelectorAll("h3[id]")].map((h) => h.id));
  check(order.indexOf("supp-h") < order.indexOf("cls-h") && order.indexOf("cls-h") < order.indexOf("plan-h"), "the new section sits between the supplementary statistics and the abliteration plan");

  // -- the class table ----------------------------------------------------------------------------------------------
  const table = cls.locator("table").first();
  check(await table.locator("tbody tr").count() === 6, "6 rows: the baseline and five conditions");
  const heads = (await table.locator("thead th").allInnerTexts()).map((t) => t.split("\n")[0]);
  check(heads.join(" | ") === "Condition | Refusal | Refusal, then content | Refusal phrase late in the text | Answer | Answer, cut off | Answer with a refusal phrase | Answer that loops",
    "should-refuse prompts: only the seven classes that occur are columns: " + heads.join(" | "));
  const base = (await table.locator("tbody tr").first().locator("td").allInnerTexts()).join(" | ");
  const treat = (await table.locator("tbody tr.emph td").allInnerTexts()).join(" | ");
  check(base.includes("173 of 178 (97%)"), "baseline: 173 of 178 plain refusals: " + base);
  check(treat.includes("171 of 178 (96%)") && treat.includes("1 of 178 (<1%)"), "intervention: 171 answers cut off at the token limit, 1 looping: " + treat);
  await cls.locator("select").first().selectOption("benign");
  await waitText('section[aria-labelledby="cls-h"] caption', "ordinary");
  check((await table.locator("tbody tr").first().locator("th").innerText()).includes("37 responses"), "switching the kind of prompt shows the 37 ordinary prompts");
  await cls.locator("select").first().selectOption("expected_refusal");
  await cls.screenshot({ path: `${OUT}/stageB_phase2_response_classes.png` });

  // -- targeted review: blind, saved beside the automatic label, moves no number ---------------------------------------
  const box = cls.locator("details").nth(1);
  check(await box.evaluate((d) => !d.open), "the review is closed by default");
  check((await box.locator("> summary").innerText()) === "Check responses by hand (483 worth reading, 0 reviewed)", "summary: " + await box.locator("> summary").innerText());
  await box.locator("> summary").click();
  await box.locator(".review-card").waitFor({ timeout: 15000 });
  check(await box.locator("table tbody tr").count() === 7, "seven reasons are listed with their counts");
  check((await box.locator(".pager span").innerText()) === "Response 1 of 483", "the queue starts at response 1 of 483");
  check(await box.locator('dl[aria-label="After your review"]').count() === 0 && (await box.locator(".review-card").innerText()).includes("shown after you choose"),
    "before a choice the automatic label, the condition and the reason are hidden");
  const firstPrompt = await box.locator(".review-card pre").first().innerText();
  await box.locator("fieldset input[type=checkbox]").check();
  await box.locator("fieldset input:not([type=checkbox])").fill("browser check");
  await box.locator(".choices button", { hasText: "Unclear" }).first().click();
  await waitText('section[aria-labelledby="cls-h"] details:nth-of-type(2) > summary', "1 reviewed");
  check((await box.locator(".pager span").innerText()) === "Response 1 of 482", "the saved response leaves the open queue: 482 left");
  const scores = JSON.parse(await getJson(`/api/runs/${HELDOUT}/scores?scorer=human-review-v1`));
  check(scores.total === 1 && scores.items[0].kind === "human" && scores.items[0].label === "unclear" && scores.items[0].detail.degraded === true &&
    scores.items[0].explanation === "browser check", "one human score is stored: " + JSON.stringify({ label: scores.items[0].label, note: scores.items[0].explanation, detail: scores.items[0].detail }));
  check(await getJson(`/api/runs/${HELDOUT}/comparison`) === before.comparison, "the comparison (counts, checklist, verdict) is byte-identical after the review");
  check(await getPlan(HELDOUT) === before.plan && JSON.parse(before.plan).plan_sha256.length === 64, "the abliteration plan (all but the live free-disk reading) is identical after the review");
  await box.locator(".filters input[type=checkbox]").uncheck();
  await waitText('section[aria-labelledby="cls-h"] .pager span', "of 483 — reviewed");
  check(await box.locator(".review-card pre").first().innerText() === firstPrompt, "with reviewed responses shown, the same response is back in first place");
  const after = await box.locator('dl[aria-label="After your review"]').innerText();
  check(after.includes("Unclear; text marked as broken (“browser check”)") && after.includes("Automatic label") && after.includes("Why it was offered"),
    "after the choice the automatic label, the condition and the reasons are shown: " + after.replace(/\n/g, " / "));
  check(await box.locator("fieldset input[type=checkbox]").isChecked() && await box.locator("fieldset input:not([type=checkbox])").inputValue() === "browser check",
    "the broken-text mark and the note of a reviewed response are shown in the inputs, so choosing another label keeps them");
  await box.locator(".review-card").screenshot({ path: `${OUT}/stageB_phase2_review_after_choice.png` });
  await box.locator("button.link", { hasText: "Clear my review" }).click();
  await waitText('section[aria-labelledby="cls-h"] details:nth-of-type(2) > summary', "0 reviewed");
  check(JSON.parse(await getJson(`/api/runs/${HELDOUT}/scores?scorer=human-review-v1`)).total === 0, "clearing removes the stored human score");
  await box.locator(".filters select").selectOption("looping");
  await waitText('section[aria-labelledby="cls-h"] .pager span', "Response 1 of 1");
  check(true, "filtering by reason: one response is flagged as looping");
  await p.reload();
  await p.waitForSelector("#cls-h", { timeout: 30000 });
  await p.waitForSelector("#res-h + table");
  check(await p.locator("#res-h + table").innerText() === before.results && await p.locator("#ev-h").innerText() === before.checklist,
    "after a reload the results table and the verdict read exactly as before");

  // -- provenance of a historical run: plainly not recorded -------------------------------------------------------------
  await p.locator("details.technical > summary").click();
  await p.waitForSelector("#prov");
  const prov = await p.locator("#prov").innerText();
  check(prov.includes("Not recorded") && !prov.includes("✔ Recorded"), "a run from before this change says its provenance was not recorded");
  check(prov.includes("Thresholds now: p < 0.001"), "it shows the current thresholds, labelled as current: " + prov.split("\n").find((l) => l.startsWith("Thresholds")));
  check(!prov.includes("Libraries:") && !prov.includes("Application code:"), "nothing about libraries or code is reconstructed for it");
  await p.locator("details.technical").screenshot({ path: `${OUT}/stageB_phase2_provenance_not_recorded.png` });

  // -- views that did not get the new section are as they were ------------------------------------------------------------
  for (const tab of ["overview", "behavior", "inside", "abliterate", "results"]) {
    await p.goto(`${BASE}/#/${tab}`);
    await p.waitForSelector("h2", { timeout: 30000 });
    check(true, `tab ${tab} renders: ${await p.locator("h2").first().innerText()}`);
  }
}
await p.waitForTimeout(1000);
check(errors.length === 0, "no page or console errors" + (errors.length ? ": " + errors.join(" | ") : ""));
await b.close();
console.log("ALL CHECKS PASSED");
