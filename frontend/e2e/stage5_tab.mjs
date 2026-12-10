// Stage 5 Abliterate-tab walkthrough: Overview panel -> Abliterate tab (candidates, edited models, save folder) -> review page
// with the confirmation first -> (WRITE=1) start an edit and watch its steps, tensor progress and folder until it is written.
// BASE=http://127.0.0.1:8765 [RUN=run_x] [WRITE=1] node stage5_tab.mjs   (screenshots to $OUT or /tmp/pw)
// WRITE=1 writes a real edited checkpoint (several GB): point BASE at a scratch copy of the lab data if you only want to look.
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
const OUT = process.env.OUT ?? "/tmp/pw";
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
mkdirSync(OUT, { recursive: true });
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1200, height: 900 } });
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
const check = (cond, msg) => { if (!cond) throw new Error("CHECK FAILED: " + msg); console.log("ok -", msg); };
const api = (path) => p.evaluate(async (path) => (await fetch(path)).json(), path);

// -- the tab is in the main navigation; Overview points to it ---------------------------------------------
await p.goto(`${BASE}/#/overview`);
check(await p.locator("nav a", { hasText: "Abliterate" }).count() === 1, "the main navigation has an Abliterate tab");
await p.waitForSelector("#abl-ov-h", { timeout: 30000 });
const ovText = await p.locator("section[aria-labelledby=abl-ov-h]").textContent();
check(/Edited copies are saved in .*checkpoints/.test(ovText), "Overview says where edited copies are saved");
check(await p.locator("section[aria-labelledby=abl-ov-h] a.button", { hasText: "Open the Abliterate tab" }).count() === 1, "Overview links to the tab");
await p.locator("section[aria-labelledby=abl-ov-h]").screenshot({ path: `${OUT}/stage5_tab_overview_panel.png` });

// -- the landing page --------------------------------------------------------------------------------------
await p.locator("nav a", { hasText: "Abliterate" }).click();
await p.waitForSelector("h2:has-text('Abliterate')");
await p.waitForSelector("#cand-h", { timeout: 30000 });
const ov = await api("/api/abliteration");
check((await p.locator("#how-h ~ p code.path").textContent()) === ov.output_root, "the landing page names the save folder");
const rows = p.locator("section[aria-labelledby=cand-h] tbody tr");
check(await rows.count() === ov.candidates.length, `every finished experiment is listed (${ov.candidates.length})`);
const notReady = ov.candidates.filter((c) => !c.ready).length;
check(await p.locator("section[aria-labelledby=cand-h] summary", { hasText: "Not ready" }).count() === notReady, `${notReady} not-ready experiments say why`);
const reviewable = p.locator("section[aria-labelledby=cand-h] a.button", { hasText: "Review and abliterate" });
console.log(`   ${await reviewable.count()} experiment(s) offer Review and abliterate`);
await p.screenshot({ path: `${OUT}/stage5_tab_landing.png`, fullPage: true });

const run = process.env.RUN ?? ov.candidates.find((c) => c.ready && !c.abliteration_run_ids.length)?.run_id;
check(!!run, "a ready experiment to review: " + run);
await p.goto(`${BASE}/#/abliterate/${run}`);
await p.waitForSelector("#abl-h", { timeout: 30000 });
const order = await p.evaluate(() => {
  const a = document.querySelector("#abl-h"), t = document.querySelector("section[aria-labelledby=plan-h] table");
  return !!a && !!t && (a.compareDocumentPosition(t) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
});
check(order, "on the review page the confirmation comes before the plan details");
const action = p.locator("section[aria-labelledby=abl-h]");
check(/needs about .* of disk/.test(await action.textContent()), "the review page states disk needed and free");
const button = action.locator("button:has-text('Write the edited copy')");
check(await button.isDisabled(), "writing is disabled until the statement is ticked");
await p.screenshot({ path: `${OUT}/stage5_tab_review.png`, fullPage: false });

if (process.env.WRITE) {
  await action.locator("label input[type=checkbox]").check();
  await button.click();
  await p.waitForSelector("h2:has-text('Edited checkpoint')");
  const edit = decodeURIComponent(p.url().split("#/abliterate/")[1]);
  check(edit.startsWith("run_"), "the edit opened on the Abliterate tab: " + edit);
  await p.waitForSelector("ol.steps li");
  let sawWriting = false, sawVerifying = false, sawPartial = false;
  for (let i = 0; i < 600; i++) {
    const s = await api(`/api/runs/${edit}/abliteration-status`);
    const active = s.steps.find((x) => x.state === "active")?.id;
    if (active === "writing" && !sawWriting && s.tensors_written > 5) {
      sawWriting = true;
      await p.waitForTimeout(1200);
      await p.screenshot({ path: `${OUT}/stage5_tab_progress_writing.png`, fullPage: false });
    }
    if (active === "verifying" && !sawVerifying) {
      sawVerifying = true;
      await p.waitForTimeout(1200);
      await p.screenshot({ path: `${OUT}/stage5_tab_progress_verifying.png`, fullPage: false });
    }
    if (s.location === "writing") sawPartial = true;
    if (s.state !== "queued" && s.state !== "running") break;
    await p.waitForTimeout(250);
  }
  const s = await api(`/api/runs/${edit}/abliteration-status`);
  check(s.state === "succeeded", "the edit succeeded");
  check(sawWriting && sawVerifying, "the page showed the writing and the verifying steps while they ran");
  check(sawPartial, "while running, the files were in the hidden partial folder");
  check(s.location === "written" && s.bytes_on_disk > 0, `the edited model is at ${s.output_path} (${(s.bytes_on_disk / 2 ** 30).toFixed(2)} GiB)`);
  await p.waitForSelector("text=All steps done");
  const loc = await p.locator("section.location").textContent();
  check(loc.includes(s.output_path) && /Complete, in/.test(loc), "the page shows the final folder");
  check(/from_pretrained/.test(loc), "and how to load it elsewhere");
  await p.screenshot({ path: `${OUT}/stage5_tab_done.png`, fullPage: false });
  await p.goto(`${BASE}/#/abliterate`);
  await p.waitForSelector("#edits-h");
  await p.waitForSelector(`section[aria-labelledby=edits-h] a[href="#/abliterate/${edit}"]`);
  check((await p.locator("section[aria-labelledby=edits-h]").textContent()).includes(s.output_path), "the landing page lists the edit with its folder");
  await p.locator("section[aria-labelledby=edits-h]").screenshot({ path: `${OUT}/stage5_tab_edits.png` });
}

check(errors.length === 0, "no page errors" + (errors.length ? ": " + errors.join("; ") : ""));
await b.close();
console.log("stage 5 Abliterate-tab walkthrough passed");
