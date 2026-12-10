// Browser smoke test (playwright-core + the Playwright chromium headless shell in ~/.cache/ms-playwright).
// Needs the worker and API running: BASE=http://127.0.0.1:8765 node flow.mjs
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
import { chromium } from "playwright-core";
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
p.on("pageerror", e => console.log("PAGEERROR", e.message));
p.on("console", m => { if (m.type()==="error") console.log("CONSOLE", m.text()); });
await p.goto(`${BASE}/#/overview`);
await p.waitForSelector("text=Sample job");
await p.screenshot({ path: "/tmp/pw/overview.png", fullPage: true });
await p.click("text=Start sample job");
await p.waitForURL(/#\/results\/run_/);
const id = p.url().split("/").pop();
console.log("RUN", id);
await p.waitForSelector("text=Complete: all 36 rows", { timeout: 20000 });
await p.screenshot({ path: "/tmp/pw/result.png", fullPage: true });
// failure + retry
await p.goto(`${BASE}/#/overview`);
await p.fill('input[type=number]', "5");
await p.click("text=Start sample job");
await p.waitForURL(/#\/results\/run_/);
await p.waitForSelector("text=Incomplete. This run failed", { timeout: 20000 });
console.log("FAILED_RUN", p.url().split("/").pop());
await p.screenshot({ path: "/tmp/pw/failed.png", fullPage: true });
await p.click("text=Retry");
await p.waitForSelector("text=Complete: all 36 rows", { timeout: 20000 });
console.log("RETRY_RUN", p.url().split("/").pop(), await p.textContent("text=rows were reused"));
await b.close();
