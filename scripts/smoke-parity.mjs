#!/usr/bin/env node
/**
 * Exporter parity gate: engine graph vs. the `.tflite` it is exported to.
 *
 * The Fine-tune room trains the engine graph and then runs the exported
 * `.tflite` on LiteRT, so the two runtimes have to agree. This gate proves it
 * per bundled graph in a real browser:
 *
 *  - the reference is the engine executor (TensorFlow.js WebGPU, fp32) running
 *    `public/engine/<id>.json` + its weight parts on the deterministic input
 *    defined in `scripts/parity-runtime.ts`;
 *  - the candidate is the same graph exported with `exportTfliteModel` and run on
 *    LiteRT twice: WASM (XNNPACK fp32) and WebGPU (fp16 kernels);
 *  - WASM passes when the maximum absolute difference is below 1e-2 (640-px
 *    units) or the relative difference is below 1e-5;
 *  - WebGPU passes when the cosine similarity is at least 0.9999, because its
 *    kernels are fp16 and cannot be expected to be bit-identical.
 *
 * The browser module is bundled here with Vite (`scripts/parity-runtime.ts`) and
 * injected into the page, so the gate uses the exporter, the executor and the
 * LiteRT session the app ships — not a copy.
 *
 *   pnpm build && pnpm preview &
 *   pnpm smoke:parity
 *
 * Env: BASE_URL (overrides the recorded dev/preview server), CHROME_PATH,
 * PARITY_SMOKE_ONLY (substring filter), PARITY_SMOKE_TIMEOUT_MS (per model).
 */
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { build } from 'vite';
import { findServerUrl } from './server-url.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const baseUrl = await findServerUrl();
const chromePath = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const only = process.env.PARITY_SMOKE_ONLY ?? '';
const modelTimeoutMs = Number(process.env.PARITY_SMOKE_TIMEOUT_MS ?? 600_000);

/** The inventory the lab claims to ship; a missing id fails the run. */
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

/** Absolute tolerance for the fp32 reference, in the model's own input units. */
const MAX_ABS_DIFF = 1e-2;
/** Relative tolerance, used when a tensor's magnitudes make the absolute one tight. */
const MAX_RELATIVE_DIFF = 1e-5;
/** WebGPU runs most kernels in fp16: cosine similarity instead of a bit compare. */
const MIN_COSINE = 0.9999;

/** Bundle the browser half once; it is the whole harness's device code. */
async function bundleRuntime() {
  const outDir = await mkdtemp(path.join(tmpdir(), 'parity-runtime-'));
  const entry = path.join(root, 'scripts/parity-runtime.ts');
  await build({
    configFile: false,
    logLevel: 'silent',
    resolve: { alias: { '@': path.join(root, 'app'), '@content': path.join(root, 'content') } },
    define: { 'import.meta.env.BASE_URL': JSON.stringify('/') },
    build: {
      target: 'esnext',
      outDir,
      emptyOutDir: true,
      minify: true,
      lib: { entry, formats: ['es'], fileName: () => 'parity-runtime.js' },
      rollupOptions: { output: { inlineDynamicImports: true } },
    },
  });
  const file = path.join(outDir, 'parity-runtime.js');
  return { file, cleanup: () => rm(outDir, { recursive: true, force: true }) };
}

/** Worst case over every output tensor of a runtime. */
function worst(runtime) {
  if (!runtime) return null;
  return {
    backend: runtime.backend,
    fullyAccelerated: runtime.fullyAccelerated,
    maxAbsDiff: Math.max(...runtime.outputs.map((output) => output.maxAbsDiff)),
    relativeDiff: Math.max(...runtime.outputs.map((output) => output.relativeDiff)),
    cosine: Math.min(...runtime.outputs.map((output) => output.cosine)),
    finite: runtime.outputs.every((output) => output.finite),
  };
}

function judge(report) {
  const failures = [];
  if (report.error) {
    failures.push(report.error);
    return failures;
  }
  if (report.engineBackend !== 'webgpu') {
    failures.push(`the engine reference ran on ${report.engineBackend}, not WebGPU`);
  }
  const wasm = worst(report.wasm);
  if (!wasm) {
    failures.push('the WASM run produced no numbers');
  } else {
    if (wasm.backend !== 'wasm') failures.push(`the WASM request reported ${wasm.backend}`);
    if (!wasm.finite) failures.push('the WASM run emitted a non-finite value');
    if (wasm.maxAbsDiff >= MAX_ABS_DIFF && wasm.relativeDiff >= MAX_RELATIVE_DIFF) {
      failures.push(
        `WASM maxDiff ${wasm.maxAbsDiff.toExponential(3)} >= ${MAX_ABS_DIFF} ` +
          `and relative ${wasm.relativeDiff.toExponential(3)} >= ${MAX_RELATIVE_DIFF}`,
      );
    }
  }
  const webgpu = worst(report.webgpu);
  if (!webgpu) {
    failures.push('the WebGPU run produced no numbers');
  } else {
    if (webgpu.backend !== 'webgpu') {
      failures.push(`the WebGPU request fell back to ${webgpu.backend} (delegated: ${webgpu.fullyAccelerated})`);
    }
    if (!webgpu.finite) failures.push('the WebGPU run emitted a non-finite value');
    if (webgpu.cosine < MIN_COSINE) {
      failures.push(`WebGPU cosine ${webgpu.cosine.toFixed(6)} < ${MIN_COSINE}`);
    }
  }
  return failures;
}

const format = (value, digits = 3) =>
  value === null || value === undefined ? '—' : Number(value).toExponential(digits);

async function main() {
  const { file, cleanup } = await bundleRuntime();
  const source = await readFile(file, 'utf8');
  await cleanup();

  const browser = await chromium.launch({
    executablePath: chromePath,
    headless: true,
    args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
  });
  const pageErrors = [];
  const models = [];
  const failures = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.on('pageerror', (error) => pageErrors.push(`pageerror: ${error.message}`));
    page.on('console', (message) => {
      if (message.type() === 'error') pageErrors.push(`console: ${message.text().slice(0, 300)}`);
    });
    await page.route('**/parity-runtime.js', (route) =>
      route.fulfill({ status: 200, contentType: 'text/javascript', body: source }),
    );
    // A prerendered page that loads no model of its own: the harness only needs
    // the origin, so nothing else competes for the WebGPU device.
    await page.goto(`${baseUrl}/about`, { waitUntil: 'domcontentloaded', timeout: 60_000 });
    await page.addScriptTag({ url: '/parity-runtime.js', type: 'module' });
    await page.waitForFunction(() => /** @type {any} */ (window).__parity !== undefined, undefined, {
      timeout: 120_000,
    });
    const engineBackend = await page.evaluate(() => /** @type {any} */ (window).__parity.engineBackend());
    console.log(`[parity] engine reference backend: ${engineBackend}`);
    if (engineBackend !== 'webgpu') {
      failures.push(`the engine reference is on ${engineBackend}; this gate needs WebGPU`);
    }

    const selected = EXPECTED_IDS.filter((id) => only === '' || id.includes(only));
    for (const id of selected) {
      let report;
      try {
        report = await page.evaluate(
          ({ modelId, timeout }) =>
            Promise.race([
              /** @type {any} */ (window).__parity.run(modelId),
              new Promise((_, reject) => setTimeout(() => reject(new Error('timed out')), timeout)),
            ]),
          { modelId: id, timeout: modelTimeoutMs },
        );
      } catch (error) {
        report = { id, error: error instanceof Error ? error.message : String(error) };
      }
      const modelFailures = judge(report);
      const wasm = worst(report.wasm);
      const webgpu = worst(report.webgpu);
      models.push({ ...report, failures: modelFailures });
      if (modelFailures.length > 0) failures.push(...modelFailures.map((failure) => `${id}: ${failure}`));
      if (report.error) {
        console.log(`[parity] ${id.padEnd(14)} failed: ${report.error}`);
      } else {
        console.log(
          `[parity] ${id.padEnd(14)} ${String(report.task ?? '?').padEnd(8)} ` +
            `export ${report.exportMs.toFixed(1).padStart(5)} ms ${String(report.exportBytes).padStart(9)} B ` +
            `${String(report.exportOperators).padStart(4)} ops  ` +
            `WASM max ${format(wasm?.maxAbsDiff).padStart(9)} rel ${format(wasm?.relativeDiff).padStart(9)}  ` +
            `WebGPU cos ${webgpu ? webgpu.cosine.toFixed(6) : '—'} ${webgpu?.backend ?? ''}` +
            `${modelFailures.length > 0 ? `  !! ${modelFailures[0]}` : ''}`,
        );
      }
    }
  } finally {
    await browser.close();
  }

  failures.push(...pageErrors);
  const ok = failures.length === 0;
  console.log(
    JSON.stringify(
      {
        baseUrl,
        thresholds: { maxAbsDiff: MAX_ABS_DIFF, maxRelativeDiff: MAX_RELATIVE_DIFF, minCosine: MIN_COSINE },
        models,
        failures,
        ok,
      },
      null,
      1,
    ),
  );
  if (!ok) process.exitCode = 1;
}

await main();
