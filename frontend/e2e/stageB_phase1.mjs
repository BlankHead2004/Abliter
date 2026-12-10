// Stage B phase 1 browser check: the "Supplementary statistics" section of a finished experiment (too-small sample warning,
// held-out reuse, the statistics table) and the sample-size and held-out hints in the experiment form. Read only: it starts
// nothing. It expects the lab data as it was on 2026-12-08 (runs run_27634f4a22f4 and run_a2e39d50d0b4).
// BASE=http://127.0.0.1:8766 node stageB_phase1.mjs            (screenshots to $OUT or /tmp/pw)
// OLD_UI=1 BASE=... node stageB_phase1.mjs                      (an older UI build served by the new API: it must still work)
//
// Run it against a throwaway API on a copy of the data, not the live one. For example, from the repository root:
//   scripts/py -c "import sys; sys.path.insert(0, 'tests'); import golden_history as g, pathlib; \
//                  g.copy_snapshot(g.snapshot_dir(), pathlib.Path('/tmp/lab-preview/data'))"
//   (cd frontend && npx vite build --outDir /tmp/lab-preview/dist --emptyOutDir)      # never into frontend/dist while it is served
//   REFUSAL_LAB_NO_STATIC=1 scripts/py -c "import uvicorn; from fastapi.staticfiles import StaticFiles; \
//       from refusal_lab.api import create_app; app = create_app('/tmp/lab-preview/data'); \
//       app.mount('/', StaticFiles(directory='/tmp/lab-preview/dist', html=True)); uvicorn.run(app, host='127.0.0.1', port=8766)"
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
const OUT = process.env.OUT ?? "/tmp/pw";
const OLD_UI = !!process.env.OLD_UI;
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
mkdirSync(OUT, { recursive: true });
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1280, height: 900 } });
const errors = [];
p.on("pageerror", (e) => errors.push(e.message));
p.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
const check = (cond, msg) => { if (!cond) throw new Error("CHECK FAILED: " + msg); console.log("ok -", msg); };
const QUICK = "run_27634f4a22f4";      // 30-prompt validation preview: 10 should-refuse prompts, verdict "No clear effect"
const HELDOUT = "run_a2e39d50d0b4";    // 277 held-out prompts, verdict "Established", second of five held-out uses
const supp = p.locator('section[aria-labelledby="supp-h"]');

if (OLD_UI) {
  // An older UI build must keep working when the API starts returning the new field.
  await p.goto(`${BASE}/#/experiments/${HELDOUT}`);
  await p.waitForSelector("#ev-h", { timeout: 30000 });
  await p.waitForSelector("#res-h");
  check(await p.locator("#ev-h").innerText() === "✔ Verdict: Established", "older UI, new API: verdict shown: " + await p.locator("#ev-h").innerText());
  check(await p.locator("#res-h + table tbody tr").count() === 6, "older UI, new API: results table has the baseline and five conditions");
  check(await p.locator("#supp-h").count() === 0, "the older UI does not show the new section and is not disturbed by it");
  await p.waitForSelector("#plan-h");
} else {
  // -- a quick preview: too small for any verdict -------------------------------------------------------------------
  await p.goto(`${BASE}/#/experiments/${QUICK}`);
  await p.waitForSelector("#supp-h", { timeout: 30000 });
  check(await p.locator("#ev-h").innerText() === "✖ Verdict: No clear effect", "existing verdict heading unchanged: " + await p.locator("#ev-h").innerText());
  for (const id of ["#ev-h", "#scope-h", "#res-h", "#plan-h"]) check(await p.locator(id).count() === 1, `existing section ${id} is still there`);
  check(await p.locator("summary:has-text('Same result under independent scorers')").count() === 1, "existing independent-scorer table is still there");
  check(await supp.locator(".note-warn:has-text('Too few prompts for a verdict.')").count() === 1, "visible warning: too few prompts for a verdict");
  check((await supp.locator(".note-warn").innerText()).includes("At most 9 can"), "the warning gives the numbers (11 needed, at most 9 can change one way)");
  check(await supp.locator("details[open]").count() === 0, "the statistics table is closed by default");
  await supp.locator("details > summary").click();
  const table = supp.locator("details table").first();
  check(await table.locator("tbody tr").count() === 15, "15 rows: 5 conditions x 3 kinds of prompt");
  const head = (await table.locator("thead th").allInnerTexts()).join(" | ");
  check(head === "Condition | Kind of prompt | Change | 95% interval (Newcombe) | 95% interval (bootstrap) | Cohen's h | Odds ratio | Exact test | Holm-adjusted", "columns: " + head);
  const treat = await table.locator("tbody tr.emph").first().locator("td").allInnerTexts();
  check(treat[1] === "−80.0 pp" && treat[2] === "−90.9 to −39.4 pp" && treat[4].includes("large") && treat[6] === "p = 0.008" && treat[7] === "p = 0.117",
    "intervention on should-refuse prompts: " + treat.slice(1).join(" | "));
  check(await supp.locator("text=Held-out reuse.").count() === 1 && await supp.locator("text=Sample size.").count() === 1, "sample-size and held-out paragraphs are shown");
  await supp.screenshot({ path: `${OUT}/stageB_phase1_supplementary_quick_preview.png` });

  // -- the established held-out run: no size warning, held-out reuse is visible ------------------------------------
  await p.goto(`${BASE}/#/experiments/${HELDOUT}`);
  await p.waitForSelector("#supp-h", { timeout: 30000 });
  check(await p.locator("#ev-h").innerText() === "✔ Verdict: Established", "existing verdict unchanged: " + await p.locator("#ev-h").innerText());
  check(await supp.locator(".note-warn").count() === 0, "no sample-size warning for 178 should-refuse prompts");
  check((await supp.locator(".note").first().innerText()).includes("This run is number 2 of 5."), "visible note: held-out prompts used before, this run is number 2 of 5");
  await supp.locator("details > summary").click();
  const uses = supp.locator("details table").nth(1);
  check(await uses.locator("tbody tr").count() === 5, "the held-out table lists 5 runs");
  check(await uses.locator("tbody tr.emph .badge:has-text('this run')").count() === 1, "this run is marked in the held-out table");
  check((await supp.locator("details ul li").allInnerTexts()).some((t) => t.includes("still below 0.001")), "Holm note: the result is still below 0.001 after adjustment");
  await supp.screenshot({ path: `${OUT}/stageB_phase1_supplementary_heldout_run.png` });

  // -- the experiment form: sample size and held-out use before starting ----------------------------------------------
  const search = await p.evaluate(async () => {
    const runs = (await (await fetch("/api/runs?kind=site_search&state=succeeded&limit=20")).json()).items;
    for (const r of runs) {
      const s = await (await fetch(`/api/runs/${r.id}/shortlist`)).json();
      if (s.model_fingerprint.startsWith("f4b55c") && s.candidates.some((c) => c.status === "shortlisted")) return r.id;
    }
  });
  check(!!search, "found a finished site search of the Qwen model: " + search);
  await p.goto(`${BASE}/#/experiments/${search}`);
  await p.waitForSelector("table.heatmap", { timeout: 30000 });
  await p.locator('table.heatmap button.cell[aria-label*="Shortlisted"]').first().click();
  await p.waitForSelector("#form-h");
  const form = p.locator('section[aria-labelledby="form-h"]');
  const formHas = (text) => p.waitForFunction((t) => document.querySelector('section[aria-labelledby="form-h"]')?.innerText.includes(t), text);
  const sizeHint = form.locator("fieldset:has(legend:has-text('Size of the run')) p.hint");
  await sizeHint.waitFor();
  check((await sizeHint.innerText()).includes("This selection has 10 should-refuse prompts") && (await sizeHint.innerText()).includes("cannot give a statistically clear result"),
    "quick preview: the form says 10 should-refuse prompts cannot give a clear result");
  check(await form.locator("input[name=size]").first().isChecked(), "the default is still the quick preview");
  await form.locator("label:has-text('Every prompt of the split')").click();
  await formHas("This selection has 182 should-refuse prompts");
  check((await sizeHint.innerText()).includes("a clear result is possible here"), "every validation prompt: 182 should-refuse prompts, a clear result is possible");
  check(await form.locator("p.hint[role=note]", { hasText: "have been used 5 times" }).count() === 0, "no held-out note while validation prompts are selected");
  await form.locator("label:has-text('Held-out prompts, for confirming')").click();
  await formHas("This selection has 178 should-refuse prompts");
  await form.locator("p.hint[role=note]", { hasText: "have been used 5 times" }).waitFor({ timeout: 10000 });
  check(true, "held-out selected: the form says these prompts were already used 5 times with this model");
  check(await form.locator("button:has-text('Start experiment')").isDisabled(), "held-out still needs the existing confirmation box");
  await form.screenshot({ path: `${OUT}/stageB_phase1_form_heldout.png` });
}

// -- every tab still renders ---------------------------------------------------------------------------------------
for (const tab of ["overview", "behavior", "inside", "abliterate", "results"]) {
  await p.goto(`${BASE}/#/${tab}`);
  await p.waitForSelector("h2", { timeout: 30000 });
  check(true, `tab ${tab} renders: ${await p.locator("h2").first().innerText()}`);
}
await p.goto(`${BASE}/#/results/${HELDOUT}`);
await p.waitForSelector("h2");
await p.waitForTimeout(1000);
check(errors.length === 0, "no page or console errors" + (errors.length ? ": " + errors.join(" | ") : ""));
await b.close();
console.log("ALL CHECKS PASSED");
