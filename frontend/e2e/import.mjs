// Browser smoke test (playwright-core + the Playwright chromium headless shell in ~/.cache/ms-playwright).
// Needs the worker and API running: BASE=http://127.0.0.1:8765 node import.mjs
const BASE = process.env.BASE ?? "http://127.0.0.1:8000";
import { chromium } from "playwright-core";
const exe = process.env.HOME + "/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell";
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1100, height: 900 } });
p.on("pageerror", e => console.log("PAGEERROR", e.message));
await p.goto(`${BASE}/#/overview`);
await p.click("text=Import and run preflight");
await p.waitForSelector("text=3. What this model supports", { timeout: 120000 });
await p.waitForSelector("text=Preflight checks", { timeout: 20000 });
await p.screenshot({ path: "/tmp/pw/model.png", fullPage: true });
console.log("OK", await p.textContent("caption >> nth=0"));
await b.close();
