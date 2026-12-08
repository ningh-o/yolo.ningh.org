#!/usr/bin/env node
/**
 * Browser backend smoke test for the TensorFlow.js side of the engine.
 *
 * Loads a page from the running site, injects the packaged tfjs bundles, serves
 * the backend's wasm binaries from `node_modules`, then tries every backend in
 * preference order with a small matmul and convolution whose results are known.
 * A backend that cannot start is reported, not fatal — only a run where nothing
 * works exits non-zero.
 *
 * TensorFlow.js is a devDependency, so the built site no longer emits its wasm
 * files; the gate serves them from the package instead of requiring a build
 * artifact that does not exist.
 *
 *   pnpm preview &   # or pnpm dev
 *   pnpm smoke:backends
 *
 * Env: BASE_URL (overrides the recorded dev/preview server), CHROME_PATH.
 */
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { findServerUrl } from './server-url.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const baseUrl = await findServerUrl();
const chromePath = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

/** Packaged UMD bundles: `tf` first, then the backends that register into it. */
const BUNDLES = [
  ['tfjs', 'node_modules/@tensorflow/tfjs/dist/tf.min.js'],
  ['webgpu', 'node_modules/@tensorflow/tfjs-backend-webgpu/dist/tf-backend-webgpu.min.js'],
  ['wasm', 'node_modules/@tensorflow/tfjs-backend-wasm/dist/tf-backend-wasm.min.js'],
];

/** The wasm binaries `setWasmPaths` asks for; served from the package via page.route. */
const WASM_DIR = path.join(root, 'node_modules/@tensorflow/tfjs-backend-wasm/dist');
const WASM_FILES = ['tfjs-backend-wasm.wasm', 'tfjs-backend-wasm-simd.wasm', 'tfjs-backend-wasm-threaded-simd.wasm'];
const WASM_PREFIX = '/tfjs-wasm/';

const missingWasm = WASM_FILES.filter((name) => !existsSync(path.join(WASM_DIR, name)));
if (missingWasm.length > 0) {
  console.error(
    `[smoke-backends] missing wasm binaries in node_modules/@tensorflow/tfjs-backend-wasm/dist, run pnpm install:\n- ${missingWasm.join('\n- ')}`,
  );
  process.exit(1);
}

const BACKENDS = ['webgpu', 'wasm', 'webgl', 'cpu'];

function describeError(error) {
  return error instanceof Error ? error.message : String(error);
}

const bundlePaths = BUNDLES.map(([label, relative]) => [label, path.join(root, relative)]);
const missing = bundlePaths.filter(([, file]) => !existsSync(file)).map(([, file]) => file);
if (missing.length > 0) {
  console.error(`[smoke-backends] missing bundles, run pnpm install:\n- ${missing.join('\n- ')}`);
  process.exit(1);
}

async function probeAssets(page) {
  return page.evaluate(
    async (urls) => {
      const results = [];
      for (const url of urls) {
        try {
          const response = await fetch(url);
          // `bytes` verifies the whole file is served, not just the headers.
          const bytes = (await response.arrayBuffer()).byteLength;
          results.push({ url, status: response.status, bytes, ok: response.ok && bytes > 0 });
        } catch (error) {
          results.push({ url, status: 0, ok: false, reason: String(error) });
        }
      }
      return results;
    },
    WASM_FILES.map((name) => `${WASM_PREFIX}${name}`),
  );
}

async function probeBackends(page, names) {
  return page.evaluate(
    async ({ backends, wasmPrefix }) => {
      const tf = globalThis.tf;
      if (!tf) return [];
      const results = [];
      for (const name of backends) {
        const result = { backend: name, ok: false };
        try {
          result.registered = Boolean(typeof tf.findBackendFactory === 'function' && tf.findBackendFactory(name));
          // The binaries are injected from node_modules via page.route, never
          // fetched from a CDN or expected from the build output.
          if (name === 'wasm' && tf.wasm && typeof tf.wasm.setWasmPaths === 'function') {
            tf.wasm.setWasmPaths(wasmPrefix);
          }
          const startedAt = performance.now();
          const accepted = await tf.setBackend(name);
          if (!accepted) {
            result.reason = 'setBackend() returned false';
            results.push(result);
            continue;
          }
          await tf.ready();
          result.active = tf.getBackend();

          const left = tf.tensor2d([
            [1, 2, 3],
            [4, 5, 6],
          ]);
          const right = tf.tensor2d([
            [1, 0],
            [0, 1],
            [2, 2],
          ]);
          const product = tf.matMul(left, right); // [[7, 8], [16, 17]]
          const matmul = Array.from(product.dataSync());

          const image = tf.ones([1, 4, 4, 1]);
          const kernel = tf.ones([2, 2, 1, 1], 'float32');
          const convoluted = tf.conv2d(image, kernel, 1, 'valid'); // 3x3 of 4
          const conv = Array.from(convoluted.dataSync());

          tf.dispose([left, right, product, image, kernel, convoluted]);
          result.matmul = matmul;
          result.conv = conv;
          result.checks = {
            matmul: matmul.length === 4 && matmul[0] === 7 && matmul[3] === 17,
            conv: conv.length === 9 && conv.every((value) => value === 4),
          };
          result.ok = result.checks.matmul && result.checks.conv && result.active === name;
          result.ms = Math.round(performance.now() - startedAt);
          if (!result.ok) result.reason = 'operation results differ from the reference values';
        } catch (error) {
          result.reason = error instanceof Error ? error.message : String(error);
        }
        results.push(result);
      }
      return results;
    },
    { backends: names, wasmPrefix: WASM_PREFIX },
  );
}

const browser = await chromium.launch({
  executablePath: chromePath,
  headless: true,
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
});

const report = { baseUrl, scripts: [], assets: [], backends: [], ok: false };

try {
  const page = await browser.newPage();
  // Serve the devDependency's wasm binaries at the prefix `setWasmPaths` reads,
  // so the gate works against a dev or preview server with no build artifacts.
  await page.route(`**${WASM_PREFIX}*.wasm`, async (route) => {
    const name = path.basename(new URL(route.request().url()).pathname);
    const file = path.join(WASM_DIR, name);
    if (!WASM_FILES.includes(name) || !existsSync(file)) {
      await route.fulfill({ status: 404, body: 'not found' });
      return;
    }
    await route.fulfill({ status: 200, contentType: 'application/wasm', body: readFileSync(file) });
  });
  const response = await page.goto(baseUrl, { waitUntil: 'domcontentloaded' });
  if (!response?.ok()) {
    throw new Error(`${baseUrl} answered ${response?.status() ?? 'nothing'}`);
  }

  report.assets = await probeAssets(page);

  for (const [label, file] of bundlePaths) {
    const entry = { bundle: label, file: path.relative(root, file) };
    try {
      await page.addScriptTag({ path: file });
      entry.ok = true;
    } catch (error) {
      entry.ok = false;
      entry.reason = describeError(error);
    }
    report.scripts.push(entry);
  }

  const hasTf = await page.evaluate(() => Boolean(globalThis.tf));
  if (!hasTf) {
    report.error = 'the tfjs bundle did not define a global tf';
  } else {
    report.backends = await probeBackends(page, BACKENDS);
  }
  report.ok = report.backends.some((backend) => backend.ok);
} catch (error) {
  report.error = describeError(error);
} finally {
  await browser.close();
}

console.log(JSON.stringify(report, null, 2));

const missingAssets = report.assets.filter((asset) => !asset.ok);
if (missingAssets.length > 0) {
  console.error(
    `\n[tfjs-wasm] ${missingAssets.length} backend binary/binaries could not be served from ${WASM_PREFIX} — ` +
      'the page.route injection failed.',
  );
}
const failedBundles = report.scripts.filter((script) => !script.ok);
if (failedBundles.length > 0) {
  console.error(`[smoke-backends] bundles failed to load: ${failedBundles.map((s) => s.bundle).join(', ')}`);
}
if (!report.ok) {
  console.error('[smoke-backends] no backend completed the reference operations.');
  process.exitCode = 1;
}
