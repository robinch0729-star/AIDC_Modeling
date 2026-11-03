import { chromium } from 'file:///C:/Users/Myungsuk/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs';
import fs from 'node:fs/promises';

const out = 'D:/DC_modeling/aidc-dfl-doe-research/outputs/cooling_reference_audit_v1';
const preview = 'D:/DC_modeling/.tmp/cooling_reference_audit_v1';
await fs.mkdir(preview, { recursive: true });
const browser = await chromium.launch({ headless: true, executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', args: ['--disable-gpu'] });
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  await page.goto(`file:///${out}/report_ko.html`, { waitUntil: 'load' });
  const check = await page.evaluate(() => ({
    title: document.title, pageWidth: document.documentElement.scrollWidth, viewportWidth: innerWidth,
    headings: [...document.querySelectorAll('h2')].map(e => e.textContent),
    tables: [...document.querySelectorAll('table')].map(e => ({ width: e.getBoundingClientRect().width, rows: e.rows.length })),
    bodyHeight: document.body.scrollHeight,
  }));
  if (check.pageWidth > check.viewportWidth) throw new Error(JSON.stringify(check));
  await page.screenshot({ path: `${preview}/report_top.png` });
  await page.locator('h2').nth(2).scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${preview}/report_equations.png` });
  await page.locator('h2').nth(3).scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${preview}/report_parameters.png` });
  await page.evaluate(() => scrollTo(0, document.body.scrollHeight - 1000));
  await page.screenshot({ path: `${preview}/report_bottom.png` });
  await fs.writeFile(`${out}/layout_check.json`, JSON.stringify(check, null, 2));
  console.log(JSON.stringify(check));
} finally { await browser.close(); }
