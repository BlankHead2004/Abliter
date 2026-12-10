// Browser smoke test (playwright-core + the Playwright chromium headless shell in ~/.cache/ms-playwright).
// Needs the worker and API running: BASE=http://127.0.0.1:8765 node restart_cancel.mjs
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
import { chromium } from "playwright-core";
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
// 1. open the earlier completed run by id, in a fresh browser, after the API restart
await p.goto(`${BASE}/#/results/${process.env.RUN_ID}`);
await p.waitForSelector("text=Complete: all 36 rows");
console.log("REOPENED", await p.textContent("caption >> nth=0"));
await p.screenshot({ path: "/tmp/pw/reopened.png", fullPage: true });
// 2. cancel a running job from the UI
await p.goto(`${BASE}/#/overview`);
await p.click("text=Start sample job");
await p.waitForSelector("text=In progress");
await p.click("text=Stop run");
await p.waitForSelector("text=Stopped by you with", { timeout: 15000 });
console.log("CANCELLED", (await p.textContent(".note-warn")).slice(0, 120));
await b.close();
