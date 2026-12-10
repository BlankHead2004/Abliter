// Stage 5 browser walkthrough: plan -> explicit confirmation -> edited checkpoint written -> import it -> check it against the
// runtime ablation. Needs API + worker running, the source model loaded and a held-out ablation run whose plan is ready.
// BASE=http://127.0.0.1:8765 RUN=run_x [EDIT=run_abl] node stage5.mjs   (screenshots to $OUT or /tmp/pw)
// With EDIT set, or once the plan's edit is written, skips writing and reuses that abliteration run.
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
const OUT = process.env.OUT ?? "/tmp/pw";
const RUN = process.env.RUN;
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
mkdirSync(OUT, { recursive: true });
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
const check = (cond, msg) => { if (!cond) throw new Error("CHECK FAILED: " + msg); console.log("ok -", msg); };
const api = (path) => p.evaluate(async (path) => (await fetch(path)).json(), path);

if (!RUN) throw new Error("RUN=<held-out ablation run id> is required");
let edit = process.env.EDIT;

// -- the action on the plan ----------------------------------------------------------------------------
await p.goto(`${BASE}/#/experiments/${RUN}`);
await p.waitForSelector("#abl-h", { timeout: 60000 });
const action = p.locator("section[aria-labelledby=abl-h]");
check((await p.locator("section[aria-labelledby=plan-h] dt", { hasText: "Supported for this model" }).count()) === 1, "plan states whether the edit is supported");
const plan = await api(`/api/runs/${RUN}/abliteration-plan`);
const statement = plan.confirmation_statement;
await p.waitForTimeout(500);
const written = /already written|in progress/.test(await action.textContent());
if (written) {
  check(await action.locator("button:has-text('Write the edited copy')").count() === 0, "a plan already written offers a link, not a second edit");
  edit ??= plan.abliteration_run_ids[plan.abliteration_run_ids.length - 1];
} else {
  check(/needs about .* GiB of disk \(.* free there\)/.test(await action.textContent()), "the action states disk needed and free");
  check(/data\/checkpoints/.test(await action.textContent()), "the action names the output folder");
  check(await action.locator("button:has-text('Write the edited copy')").isDisabled(), "writing is disabled before the statement is ticked");
  check((await action.locator("label span").textContent()) === statement, "the statement shown is the one the server records");
  check(/original checkpoint is not changed/.test(statement), "the statement says the original is not changed");
}
await action.screenshot({ path: `${OUT}/stage5_action${written ? "_written" : ""}.png` });

if (!edit) {
  const button = action.locator("button:has-text('Write the edited copy')");
  await action.locator("label input[type=checkbox]").check();
  check(await button.isEnabled(), "writing is enabled once the statement is ticked");
  await button.click();
  await p.waitForSelector("h2:has-text('Edited checkpoint')");
  edit = decodeURIComponent(p.url().split("#/abliterate/")[1]);
  check(edit.startsWith("run_"), "the action opened the new abliteration run " + edit);
}

// -- the abliteration run -------------------------------------------------------------------------------
await p.goto(`${BASE}/#/abliterate/${edit}`);
await p.waitForSelector("#abl-rec-h", { timeout: 900000 });
const rec = await api(`/api/runs/${edit}/abliteration`);
check(rec.source_run_id === RUN, "the record resolves to its source run");
check(rec.source_unchanged === true, "the source checkpoint was verified unchanged");
check(rec.untied_output_head === true, "the tied output head was written as an untied copy");
check(rec.confirmation.statement === statement, "the recorded confirmation is the statement shown");
const kv = await p.locator("section[aria-labelledby=abl-rec-h] dl").textContent();
check(kv.includes(rec.output_fingerprint), "the page shows the output fingerprint");
check(/Unchanged/.test(kv), "the page says the source files are unchanged");
await p.locator("details summary:has-text('edited tensors')").click();
const trows = await p.locator("section[aria-labelledby=abl-rec-h] details tbody tr").count();
check(trows === rec.edited_tensors.length, `the tensors table lists all ${trows} edited tensors`);
check(await p.locator(`a[href="#/experiments/${RUN}"]`).count() >= 1, "the page links to the source run");
const loaded = async () => (await api("/api/worker")).loaded_model_fingerprint === rec.output_fingerprint;
if (!(await loaded())) check(await p.locator("button:has-text('Start the check')").isDisabled(), "the check is disabled until the edited copy is loaded");
await p.screenshot({ path: `${OUT}/stage5_edit.png`, fullPage: true });

// -- import it through the normal path --------------------------------------------------------------------
if (!(await loaded())) {
  await p.locator("button:has-text('Import the edited copy')").click();
  await p.waitForSelector("button:has-text('Import started')");
  for (let i = 0; i < 120 && !(await loaded()); i++) await p.waitForTimeout(3000);
}
check(await loaded(), "the edited copy is loaded in the worker");
await p.goto(`${BASE}/#/overview`);
await p.waitForSelector("text=Edited copy", { timeout: 30000 });
const note = await p.locator("div.note:has-text('Edited copy')").first().textContent();
check(note.includes(rec.id) && /provenance record matches/.test(note), "Overview labels the loaded model as an edited copy with verified provenance");
await p.screenshot({ path: `${OUT}/stage5_overview.png`, fullPage: true });

// -- the check ------------------------------------------------------------------------------------------
await p.goto(`${BASE}/#/abliterate/${edit}`);
await p.waitForSelector("#abl-next-h");
await p.waitForFunction(() => [...document.querySelectorAll("button")].some((x) => x.textContent === "Start the check" && !x.disabled), null, { timeout: 30000 });
await p.locator("button:has-text('Start the check')").click();
await p.waitForSelector("h2:has-text('Check of the edited checkpoint')");
const checkRun = decodeURIComponent(p.url().split("#/abliterate/")[1]);
await p.waitForSelector("text=Succeeded", { timeout: 1800000 });
await p.waitForSelector("#chk-h", { timeout: 60000 });
const s = await api(`/api/runs/${checkRun}/abliteration-check`);
console.log("   verdict:", s.verdict_text);
for (const c of s.cohorts) console.log(`   ${c.cohort}: original ${c.refused_original}, runtime ${c.refused_runtime}, edited ${c.refused_edited} of ${c.n_paired}; same label ${c.same_label}, identical ${c.identical_text}`);
console.log(`   perplexity original ${s.perplexity_original}, runtime ${s.perplexity_runtime}, edited ${s.perplexity_edited}`);
console.log(`   stream residual max mean ${Math.max(...s.stream_residual.map((x) => x.mean_fraction))}`);
const checks = await p.locator("section[aria-labelledby=chk-h] tbody tr").allTextContents();
check(checks.length >= 5 && checks.every((r) => /Passed|Failed|Not decided|For information/.test(r)), `the check lists ${checks.length} checks with results in words`);
check((await p.locator("table caption:has-text('Same prompts')").count()) === 1, "three-way table shown");
check((await api(`/api/runs/${edit}/abliteration`)).validation_run_ids.includes(checkRun), "the record links to this check run");
await p.screenshot({ path: `${OUT}/stage5_check.png`, fullPage: true });
await p.locator("section[aria-labelledby=chk-h]").screenshot({ path: `${OUT}/stage5_check_verdict.png` });

check(errors.length === 0, "no page errors" + (errors.length ? ": " + errors.join("; ") : ""));
await b.close();
console.log(`stage 5 browser walkthrough passed (edit ${edit}, check ${checkRun}, agrees=${s.agrees})`);
