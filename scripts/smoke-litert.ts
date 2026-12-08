#!/usr/bin/env node
/**
 * Headless LiteRT smoke test.
 *
 * Loads, compiles and runs every graph in `public/litert/manifest.json` through
 * the real Playground page: 8 COCO detectors plus 9 task heads. For each model
 * it records the reported accelerator, compile/warm timings, the output tensor
 * shapes and whether every output value is finite, then checks the shapes
 * against the layout the decoder expects for that task.
 *
 * It also proves the two failure modes the UI has to survive:
 *  - a browser without WebGPU (navigator.gpu hidden) reports the WASM backend
 *    instead of claiming WebGPU;
 *  - a build whose manifest lacks a preset shows the load error, not a crash.
 *
 *   pnpm build && pnpm preview &
 *   pnpm smoke:litert
 *
 * Env: BASE_URL (overrides the recorded dev/preview server), CHROME_PATH,
 * LITERT_SMOKE_ONLY (substring filter).
 */
/// <reference lib="dom" />
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { type Browser, chromium, type Page } from 'playwright-core';
import { COCO_CLASSES } from '@/lib/inference/coco';
import {
  expectedOutputLayout,
  formatShape,
  isTaskHead,
  type LitertManifest,
  outputMatches,
  parseLitertManifest,
} from '@/lib/inference/litert-assets';
import { findServerUrl } from './server-url.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const baseUrl = await findServerUrl();
const chromePath = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const only = process.env.LITERT_SMOKE_ONLY ?? '';
const loadTimeoutMs = Number(process.env.LITERT_SMOKE_TIMEOUT_MS ?? 300_000);

/** Keep the dense OBB demo readable; the app unit tests pin the same default. */
const MAX_READABLE_OBB_DETECTIONS = 40;

/** The inventory the lab claims to ship. A missing id fails the run. */
const EXPECTED_IDS = [
  'yolov5nu',
  'yolov5su',
  'yolov8n',
  'yolov8s',
  'yolo11n',
  'yolo11s',
  'yolo26n',
  'yolo26s',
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

interface ModelReport {
  id: string;
  task: string;
  backend: string;
  delegation: string;
  compileMs: number | null;
  warmMs: number | null;
  outputs: number[][];
  finite: boolean;
  objects: number | null;
  shapesMatch: boolean;
  errors: string[];
}

function parseMs(text: string): number | null {
  const match = text.match(/([\d.]+)\s*ms/);
  return match ? Number(match[1]) : null;
}

function parseShapes(text: string): number[][] {
  return [...text.matchAll(/\[([\d,\s]+)\]/g)].map((match) =>
    match[1]!
      .split(',')
      .map((part) => Number(part.trim()))
      .filter((value) => Number.isFinite(value)),
  );
}

async function readManifest(): Promise<LitertManifest> {
  const raw = await readFile(path.join(root, 'public/litert/manifest.json'), 'utf8').catch(() => null);
  if (!raw) throw new Error('public/litert/manifest.json is missing. Run pnpm prepare:litert first.');
  const manifest = parseLitertManifest(JSON.parse(raw));
  if (!manifest) throw new Error('public/litert/manifest.json is malformed.');
  const ids = new Set(manifest.models.map((model) => model.id));
  const missing = EXPECTED_IDS.filter((id) => !ids.has(id));
  if (missing.length > 0) throw new Error(`manifest is missing ${missing.join(', ')}`);
  return manifest;
}

interface RuntimeSnapshot {
  backend: string;
  delegation: string;
  compile: string;
  warm: string;
  task: string;
  outputs: string;
  values: string;
  objects: number | null;
  errorText: string | null;
}

async function readRuntime(page: Page): Promise<RuntimeSnapshot> {
  return page.evaluate(() => {
    const read = (key: string) => document.querySelector(`[data-runtime="${key}"]`)?.textContent?.trim() ?? '';
    const body = document.body.innerText;
    const objects = body.match(/(\d+)\s+objects/);
    const failure = /MODEL FAILED TO LOAD/.test(body);
    return {
      backend: read('backend'),
      delegation: read('delegation'),
      compile: read('compile'),
      warm: read('warm'),
      task: read('task'),
      outputs: read('outputs'),
      values: read('values'),
      objects: objects ? Number(objects[1]) : null,
      errorText: failure
        ? body.slice(body.indexOf('MODEL FAILED TO LOAD'), body.indexOf('MODEL FAILED TO LOAD') + 400)
        : null,
    };
  });
}

/** A page that starts in English, so the smoke reads stable labels. */
async function englishPage(browser: Browser): Promise<{ close: () => Promise<void>; page: Page }> {
  const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  await context.addInitScript(() => window.localStorage.setItem('yolo-lab-language', 'en'));
  const page = await context.newPage();
  return { close: () => context.close(), page };
}

async function openModel(page: Page, id: string, query = ''): Promise<void> {
  // A model deep link is the user's explicit Run action: the page opens the
  // first sample registered for that task. Do not click zidane.jpg here — OBB,
  // semantic and depth intentionally use different samples.
  await page.goto(`${baseUrl}/playground?model=${id}${query}`, { waitUntil: 'networkidle', timeout: 60_000 });
}

async function waitForRuntime(page: Page, id: string): Promise<void> {
  await page
    .waitForFunction(
      () => {
        const body = document.body.innerText;
        if (/MODEL FAILED TO LOAD/.test(body)) return true;
        const values = document.querySelector('[data-runtime="values"]')?.textContent?.trim() ?? '';
        return values.length > 0 && values !== '—';
      },
      { timeout: loadTimeoutMs },
    )
    .catch(() => {
      throw new Error(`${id}: the runtime never reported a finished load`);
    });
}

async function runModel(page: Page, manifest: LitertManifest, id: string, query = ''): Promise<ModelReport> {
  const asset = manifest.models.find((model) => model.id === id);
  if (!asset) throw new Error(`${id}: not in the manifest`);
  const errors: string[] = [];
  await openModel(page, id, query);
  await waitForRuntime(page, id);
  const snapshot = await readRuntime(page);
  if (snapshot.errorText) {
    throw new Error(
      `${id}: the page reported a load failure: ${snapshot.errorText.replace(/\s+/g, ' ').slice(0, 200)}`,
    );
  }
  // A still image runs exactly one inference; wait for that frame's numbers.
  if (!isTaskHead(asset.task)) {
    await page
      .waitForFunction(
        () => {
          const body = document.body.innerText;
          return /\d+\s+objects/.test(body) && /Inference\s+[\d.]+/.test(body.replace(/\n/g, ' '));
        },
        { timeout: 60_000 },
      )
      .catch(() => errors.push('no inference frame was reported'));
  }

  if (asset.task === 'obb') {
    const maxDet = Number(await page.getByRole('slider', { name: 'Maximum detections' }).inputValue());
    if (maxDet !== MAX_READABLE_OBB_DETECTIONS) {
      errors.push(`OBB default maximum detections is ${maxDet}, expected ${MAX_READABLE_OBB_DETECTIONS}`);
    }
  }

  const runtime = await readRuntime(page);
  const outputs = parseShapes(runtime.outputs);
  const expected = expectedOutputLayout(asset.task, {
    inputSize: asset.inputSize,
    labelCount: asset.classes ?? COCO_CLASSES.length,
  });
  const shapesMatch =
    outputs.length === expected.length && expected.every((spec, index) => outputMatches(spec, outputs[index] ?? []));
  if (!shapesMatch) {
    errors.push(
      `output shapes ${outputs.map(formatShape).join(' · ') || '(none)'} do not match ${expected
        .map((spec) => (spec.kind === 'head' ? `[1, ${spec.channels}, ${spec.anchors}]` : spec.kind))
        .join(' · ')}`,
    );
  }
  if (!/^(all finite|values valid)$/.test(runtime.values))
    errors.push(`output values are not all finite (${runtime.values})`);
  if (runtime.backend !== 'WEBGPU' && runtime.backend !== 'WASM') errors.push(`unknown backend ${runtime.backend}`);
  if (!isTaskHead(asset.task) && (runtime.objects ?? 0) === 0) {
    errors.push('no detection appeared on the bundled sample image');
  }

  return {
    id,
    task: asset.task,
    backend: runtime.backend.toLowerCase(),
    delegation: runtime.delegation,
    compileMs: parseMs(runtime.compile),
    warmMs: parseMs(runtime.warm),
    outputs,
    finite: /^(all finite|values valid)$/.test(runtime.values),
    objects: runtime.objects,
    shapesMatch,
    errors,
  };
}

/** Report the backend rule: WebGPU only when the graph is fully accelerated. */
function checkBackendRule(report: ModelReport, webgpuAvailable: boolean): string | null {
  const fully = /^(full|fully accelerated)$/.test(report.delegation);
  const expected = webgpuAvailable && fully ? 'webgpu' : 'wasm';
  if (report.backend !== expected) {
    return `${report.id}: reported ${report.backend} but navigator.gpu=${webgpuAvailable} and delegation=${report.delegation} require ${expected}`;
  }
  return null;
}

/**
 * The CPU runtime. Headless Chrome always exposes `navigator.gpu` - including in
 * the worker realm, which a page-level init script cannot patch - so the CPU path
 * is pinned with the documented `?backend=wasm` switch. The "no adapter API means
 * WASM" rule itself is unit tested in litert-assets.test.ts.
 */
async function checkWasmFallback(browser: Browser, manifest: LitertManifest): Promise<ModelReport> {
  const { close, page } = await englishPage(browser);
  const pageErrors: string[] = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  const report = await runModel(page, manifest, 'yolo11n', '&backend=wasm');
  if (report.backend !== 'wasm') report.errors.push(`CPU runtime reported ${report.backend}`);
  if (/^(full|fully accelerated)$/.test(report.delegation) && report.backend !== 'wasm')
    report.errors.push('delegation contradicted the backend');
  for (const error of pageErrors) report.errors.push(`pageerror: ${error}`);
  await close();
  return report;
}

async function checkMissingAsset(browser: Browser): Promise<string | null> {
  const { close, page } = await englishPage(browser);
  const pageErrors: string[] = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  // Serve an empty inventory: every preset must show the error state, not crash.
  await page.route('**/litert/manifest.json', (route) =>
    route.fulfill({ json: { format: 'litert-manifest/1', inputSize: 640, models: [] } }),
  );
  await openModel(page, 'yolo11n');
  const shown = await page
    .waitForFunction(() => /MODEL FAILED TO LOAD/.test(document.body.innerText), { timeout: 60_000 })
    .then(() => true)
    .catch(() => false);
  const text = await page.evaluate(() => document.body.innerText.replace(/\s+/g, ' '));
  await close();
  if (pageErrors.length > 0) return `missing-asset state threw: ${pageErrors.join('; ')}`;
  if (!shown) return `missing-asset state never appeared (page said: ${text.slice(0, 200)})`;
  // The message has to name the graph the user asked for, not just fail generically.
  if (!/yolo11n\.tflite is not part of this build/.test(text)) {
    const callout = text.slice(
      Math.max(0, text.indexOf('MODEL FAILED TO LOAD')),
      text.indexOf('MODEL FAILED TO LOAD') + 300,
    );
    return `missing-asset state does not name the missing graph (callout: ${callout})`;
  }
  return null;
}

const manifest = await readManifest();
const selected = manifest.models.filter((model) => only === '' || model.id.includes(only));
const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
});
try {
  const { page } = await englishPage(browser);
  const consoleErrors: string[] = [];
  page.on('pageerror', (error) => consoleErrors.push(`pageerror: ${error.message}`));
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(`console: ${message.text().slice(0, 200)}`);
  });
  await page.goto(`${baseUrl}/playground`, { waitUntil: 'networkidle', timeout: 60_000 });
  const webgpuAvailable = await page.evaluate(() => typeof navigator.gpu !== 'undefined');

  const failures: string[] = [];
  const models: ModelReport[] = [];
  for (const asset of selected) {
    try {
      const report = await runModel(page, manifest, asset.id);
      const rule = checkBackendRule(report, webgpuAvailable);
      if (rule) report.errors.push(rule);
      if (report.errors.length > 0) failures.push(...report.errors.map((error) => `${asset.id}: ${error}`));
      models.push(report);
      console.log(
        `[litert] ${asset.id.padEnd(14)} ${asset.task.padEnd(6)} ${report.backend.padEnd(6)} ` +
          `compile ${String(report.compileMs ?? '?').padStart(6)} ms  warm ${String(report.warmMs ?? '?').padStart(7)} ms  ` +
          `outputs ${report.outputs.map(formatShape).join(' · ')}${report.errors.length > 0 ? `  !! ${report.errors[0]}` : ''}`,
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      failures.push(`${asset.id}: ${message}`);
      console.log(`[litert] ${asset.id.padEnd(14)} FAILED ${message}`);
    }
  }

  let wasmFallback: ModelReport | null = null;
  try {
    wasmFallback = await checkWasmFallback(browser, manifest);
    if (wasmFallback.errors.length > 0) failures.push(...wasmFallback.errors.map((error) => `wasm-fallback: ${error}`));
    console.log(
      `[litert] wasm-fallback  (?backend=wasm) ${wasmFallback.backend} warm ${wasmFallback.warmMs ?? '?'} ms  ` +
        `outputs ${wasmFallback.outputs.map(formatShape).join(' · ')}`,
    );
  } catch (error) {
    failures.push(`wasm-fallback: ${error instanceof Error ? error.message : String(error)}`);
  }

  const missingAssetFailure = await checkMissingAsset(browser);
  if (missingAssetFailure) failures.push(`missing-asset: ${missingAssetFailure}`);
  else console.log('[litert] missing-asset    error state rendered without a page error');

  if (consoleErrors.length > 0) failures.push(...consoleErrors.map((error) => `page: ${error}`));

  console.log(
    JSON.stringify(
      {
        baseUrl,
        webgpuAvailable,
        models,
        wasmFallback,
        missingAssetOk: missingAssetFailure === null,
        failures,
        ok: failures.length === 0,
      },
      null,
      1,
    ),
  );
  if (failures.length > 0) process.exitCode = 1;
} finally {
  await browser.close();
}
