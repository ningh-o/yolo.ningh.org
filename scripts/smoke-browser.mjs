#!/usr/bin/env node
/**
 * Headless browser smoke test. Requires a running dev or preview server and
 * Playwright's Chromium/Chrome. This is a maintainer check, not part of the
 * static app.
 *
 *   pnpm preview &
 *   pnpm smoke
 *
 * The server picks its own port and records it in `.vite-server.json`, which
 * this script reads; set BASE_URL to target a server started another way.
 * Env: CHROME_PATH, BASE_URL, SMOKE_SHOTS (default .playwright).
 */
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { chromium } from 'playwright-core';
import { findServerUrl } from './server-url.mjs';

const baseUrl = await findServerUrl();
const chromePath = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const shotDir = process.env.SMOKE_SHOTS ?? '.playwright';
await mkdir(shotDir, { recursive: true });

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  await page.addInitScript(() => window.localStorage.setItem('yolo-lab-language', 'en'));
  const errors = [];
  page.on('pageerror', (error) => errors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(`console: ${message.text().slice(0, 300)}`);
  });

  const routes = [
    // The home h1 renders across a <br>, so match the first sentence.
    ['/', 'Understand the family'],
    ['/playground', 'Playground'],
    ['/zoo', 'Model zoo'],
    ['/learn', 'Curriculum'],
    // One lesson and one course page: the prerendered content pages are the
    // largest part of the site and used to be smoke-blind.
    ['/learn/boxes-and-coordinates', 'Boxes'],
    ['/learn/course/foundations', 'Foundations'],
    ['/timeline', 'Evolution'],
    ['/compare', 'Compare'],
    ['/glossary', 'Glossary'],
    ['/about', 'About'],
  ];
  const report = [];
  for (const [route, expected] of routes) {
    const response = await page.goto(`${baseUrl}${route}`, { waitUntil: 'networkidle' });
    await page.waitForTimeout(400);
    const heading =
      (await page
        .locator('h1')
        .first()
        .textContent()
        .catch(() => '')) ?? '';
    const status = response?.status() ?? 0;
    const normalized = heading.replace(/\s+/g, ' ').trim();
    // A page that returns 200 with the shell's fallback heading is still broken.
    const ok = status < 400 && normalized.toLowerCase().includes(expected.toLowerCase());
    report.push({ route, status, heading: normalized, ok });
    if (!ok) errors.push(`route ${route} (expected "${expected}"): HTTP ${status}, heading "${normalized}"`);
    await page.screenshot({
      path: path.join(shotDir, `${route === '/' ? 'overview' : route.slice(1).replace(/\//g, '-')}.png`),
      fullPage: true,
    });
  }

  // Exercise the inference path through the playground UI when possible.
  await page.goto(`${baseUrl}/playground?model=yolo11n`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(1200);
  const canvases = await page.locator('canvas').count();
  const bodyText = await page.locator('body').innerText();
  const hasModel = bodyText.includes('YOLO11n');
  const liveOk = canvases > 0 && hasModel;
  report.push({ route: '/playground (live)', canvases, hasModel, ok: liveOk });
  if (!liveOk) {
    errors.push(
      `the playground for ?model=yolo11n rendered ${canvases} canvas element(s); YOLO11n label present: ${hasModel}`,
    );
  }

  // Task heads and the compiled-model section: `pnpm smoke:litert` is the runtime
  // gate for all 17 bundled graphs, so this pass only proves the inventory and the
  // local compile entry point reached the UI.
  const TASK_HEAD_IDS = [
    'yolo11n-pose',
    'yolo11n-obb',
    'yolo11n-seg',
    'yolo11n-cls',
    'yolo26n-pose',
    'yolo26n-obb',
    'yolo26n-cls',
    'yolo26n-sem',
    'yolo26n-depth',
  ];
  await page.goto(`${baseUrl}/playground?model=yolo11n-pose`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(1200);
  // The task chip follows the model, and the picker follows the chip: a pose
  // deep link must filter out the detect presets and the other task heads.
  const poseText = await page.locator('body').innerText();
  const taskFilterActive = !poseText.includes('YOLO11m') && !poseText.includes('yolo11n-seg');
  report.push({ route: '/playground (task filter)', ok: taskFilterActive });
  if (!taskFilterActive) errors.push('a pose deep link did not filter the model picker');
  await page
    .getByRole('button', { name: /^检测$|^Detection$/ })
    .first()
    .click();
  await page.waitForTimeout(400);
  // Detect mode lists detection presets only; task heads are one chip away.
  const detectText = await page.locator('body').innerText();
  const detectClean = detectText.includes('YOLO11m') && !detectText.includes('yolo11n-pose');
  report.push({ route: '/playground (detect presets)', ok: detectClean });
  if (!detectClean) errors.push('detect mode must list presets without task heads');

  // Every task chip keeps the family tabs; reading both family tabs must
  // surface all bundled heads of that task.
  /** @type {[string, string[]][]} */
  const TASK_CHIPS = [
    ['Pose', ['yolo11n-pose', 'yolo26n-pose']],
    ['OBB', ['yolo11n-obb', 'yolo26n-obb']],
    ['Instance segmentation', ['yolo11n-seg']],
    ['Classification', ['yolo11n-cls', 'yolo26n-cls']],
    ['Semantic segmentation', ['yolo26n-sem']],
    ['Depth', ['yolo26n-depth']],
  ];
  const listed = new Set();
  for (const [chip, ids] of TASK_CHIPS) {
    await page.getByRole('button', { name: chip, exact: true }).first().click();
    await page.waitForTimeout(300);
    // The task filter hides families without a head for the task, so walk
    // whichever family tabs survived it instead of assuming YOLO26 exists.
    const familyTabs = (await page.getByRole('tab').allInnerTexts())
      .map((label) => label.trim())
      .filter((label) => /^yolo/i.test(label));
    let text = '';
    for (const label of familyTabs) {
      await page.getByRole('tab', { name: label, exact: true }).first().click();
      await page.waitForTimeout(350);
      // A tab only lists its own family, so accumulate instead of reading the
      // last tab's text and hoping the selected model still names the others.
      text += await page.locator('body').innerText();
    }
    for (const id of ids) {
      if (text.includes(id)) listed.add(id);
    }
  }
  report.push({ route: '/playground (task heads)', listed: listed.size });
  if (listed.size !== TASK_HEAD_IDS.length) {
    errors.push(`playground picker listed ${listed.size}/${TASK_HEAD_IDS.length} task heads`);
  }
  await page
    .getByRole('tab', { name: /local \.pt|本地 \.pt|my models|我的模型|yours/i })
    .first()
    .click();
  await page.waitForTimeout(300);
  const yoursText = await page.locator('body').innerText();
  const compileEntry = /add \.pt|添加 \.pt/i.test(yoursText);
  report.push({ route: '/playground (compile entry)', ok: compileEntry });
  if (!compileEntry) errors.push('the playground picker has no .pt compile entry');

  // Model zoo: the compile surface for an uploaded .pt lives in "Your models".
  await page.goto(`${baseUrl}/zoo`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(600);
  const zooText = await page.locator('body').innerText();
  const zooOk = /your models/i.test(zooText) && /add a \.pt model/i.test(zooText);
  report.push({ route: '/zoo (compile surface)', ok: zooOk });
  if (!zooOk) errors.push('the model zoo is missing its .pt compile surface');

  // Long lesson chips used to widen glossary cards beyond a phone viewport;
  // body overflow-x:hidden then clipped their contents with no way to read them.
  const glossaryWidths = [];
  for (const width of [360, 768, 901]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto(`${baseUrl}/glossary`, { waitUntil: 'networkidle' });
    const documentWidth = await page.evaluate(() => document.documentElement.scrollWidth);
    glossaryWidths.push({ width, documentWidth });
    if (width === 360) {
      await page.screenshot({ path: path.join(shotDir, 'glossary-mobile.png'), fullPage: true });
    }
  }
  const glossaryFits = glossaryWidths.every(({ width, documentWidth }) => documentWidth <= width);
  report.push({ route: '/glossary (responsive)', widths: glossaryWidths, ok: glossaryFits });
  if (!glossaryFits) errors.push(`glossary overflows a narrow viewport: ${JSON.stringify(glossaryWidths)}`);

  await writeFile(
    path.join(shotDir, 'report.json'),
    `${JSON.stringify({ baseUrl, report, errors, generatedAt: new Date().toISOString() }, null, 2)}\n`,
  );

  for (const line of report) console.log(JSON.stringify(line));
  if (errors.length > 0) {
    console.error('\nErrors:');
    for (const error of errors) console.error(`- ${error}`);
    process.exitCode = 1;
  } else {
    console.log('\nSmoke passed.');
  }
} finally {
  await browser.close();
}
