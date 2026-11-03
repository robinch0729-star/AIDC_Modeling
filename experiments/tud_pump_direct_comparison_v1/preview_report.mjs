import { chromium } from 'file:///C:/Users/Myungsuk/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright/index.mjs';
import fs from 'node:fs/promises';

const out = 'D:/DC_modeling/aidc-dfl-doe-research/outputs/tud_pump_direct_comparison_v1';
const preview = 'D:/DC_modeling/.tmp/tud_pump_direct_comparison_v1';
await fs.mkdir(preview, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  args: ['--disable-gpu'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  await page.goto(`file:///${out}/report_ko.html`, { waitUntil: 'load' });
  const check = await page.evaluate(() => ({
    title: document.title,
    pageWidth: document.documentElement.scrollWidth,
    viewportWidth: innerWidth,
    images: Array.from(document.images, i => ({ src: i.getAttribute('src'), complete: i.complete, width: i.naturalWidth })),
    headings: Array.from(document.querySelectorAll('h1,h2'), e => e.textContent),
    tables: Array.from(document.querySelectorAll('table'), e => ({ width: e.getBoundingClientRect().width, rows: e.rows.length })),
    bodyHeight: document.body.scrollHeight,
  }));
  if (check.pageWidth > check.viewportWidth || check.images.some(i => !i.complete || !i.width)) {
    throw new Error(JSON.stringify(check));
  }
  await page.screenshot({ path: `${preview}/report_top.png` });
  await page.evaluate(() => scrollTo(0, document.body.scrollHeight * .45));
  await page.screenshot({ path: `${preview}/report_middle.png` });
  await page.evaluate(() => scrollTo(0, Math.max(0, document.body.scrollHeight - 1000)));
  await page.screenshot({ path: `${preview}/report_bottom.png` });
  console.log(JSON.stringify(check));
} finally {
  await browser.close();
}
