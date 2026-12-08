#!/usr/bin/env node
/**
 * Keep the model weights out of git while a build still ships them.
 *
 * Two kinds of file are pinned by `assets.lock.json`:
 *  - the official Ultralytics `.pt` checkpoints in `.assets-pt/`, which
 *    `pnpm prepare:engine` compiles into graph JSON + weight parts and the
 *    browser compiles into LiteRT on upload;
 *  - the published LiteRT artifacts in `public/litert/`: every `.tflite` file
 *    and its ≤20 MiB parts.
 *
 *   node scripts/sync-assets.mjs lock            # rewrite the lock from disk
 *   node scripts/sync-assets.mjs fetch [--force] [--profile dev|release|present]
 *   node scripts/sync-assets.mjs verify [--profile dev|release|present]
 *   node scripts/sync-assets.mjs pack            # stage the published LiteRT set
 *
 * A profile names a subset from `assets/models.json`; `present` selects the
 * models whose official `.pt` checkpoint is already in `.assets-pt`, which is
 * how a checkout restores graphs for the checkpoints it has. No profile means
 * every locked file. `YOLO_MODELS=id,id` narrows `fetch` and `verify` to those
 * ids (and takes precedence over `--profile`).
 * `fetch` is a no-op when every file is already present with the locked size,
 * so a developer keeps their local weights and CI downloads them once (the
 * workflow caches `.assets-pt` + `public/litert` by lock hash). It also deletes
 * any `*.tflite*` under `public/litert` that the lock does not name, so a
 * re-split release cannot leave stale parts behind.
 *
 * The base URL comes from `YOLO_ASSETS_BASE_URL`, else `baseUrl` in the lock.
 * Assets are only ever written after their SHA-256 matches.
 */
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  entryInScope,
  isLitertFile,
  litertNamesToPrune,
  parseModelOverride,
  presentModelIds,
  profileModelIds,
} from './asset-rules.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const lockFile = path.join(root, 'assets.lock.json');
const stagingDir = path.join(root, '.assets-release');
const DEFAULT_BASE_URL = 'https://github.com/ningh-o/yolo.ningh.org/releases/download/assets-v1/';

/** Directories whose large files are published separately from the repository. */
const LITERT_DIR = 'public/litert';
/** Checkpoint cache: official `.pt` files are the source for the engine graphs. */
const PT_DIR = '.assets-pt';
const PT_INVENTORY = 'assets/models.json';
const PT_RELEASE = process.env.YOLO_PT_RELEASE ?? 'v8.4.0';
const PT_URL_BASE = `https://github.com/ultralytics/assets/releases/download/${PT_RELEASE}/`;

const sha256 = (buffer) => createHash('sha256').update(buffer).digest('hex');
const mib = (bytes) => `${(bytes / 1024 / 1024).toFixed(1)} MiB`;

/**
 * Null means every locked file; otherwise the set of model ids to include.
 * `YOLO_MODELS=id,id` is the explicit override. `present` means the models
 * whose official `.pt` checkpoint is already in `.assets-pt`, so a checkout can
 * restore the published graphs for the checkpoints it already has.
 */
async function selectedModelIds(profile) {
  const override = parseModelOverride(process.env.YOLO_MODELS);
  if (override.length > 0) {
    const inventory = await readJson(path.join(root, PT_INVENTORY), { models: [] });
    const known = new Set(inventory.models ?? []);
    const unknown = override.filter((id) => !known.has(id));
    if (unknown.length > 0) {
      console.warn(`[assets] YOLO_MODELS names ${unknown.join(', ')}, which assets/models.json does not list`);
    }
    return new Set(override);
  }
  if (!profile || profile === 'all') return null;
  if (profile === 'present') {
    return presentModelIds(await readdir(path.join(root, PT_DIR)).catch(() => []));
  }
  const inventory = await readJson(path.join(root, PT_INVENTORY), { models: [] });
  try {
    return profileModelIds(inventory, profile);
  } catch (error) {
    console.error(`[assets] ${error instanceof Error ? error.message : error}`);
    process.exit(1);
  }
}

async function readJson(file, fallback) {
  try {
    return JSON.parse(await readFile(file, 'utf8'));
  } catch {
    return fallback;
  }
}

async function listWeightFiles() {
  const files = [];
  for (const name of (await readdir(path.join(root, LITERT_DIR)).catch(() => [])).sort()) {
    if (!isLitertFile(name)) continue;
    files.push({ path: `${LITERT_DIR}/${name}` });
  }
  // The engine graphs are compiled from these official checkpoints at build
  // time; only the checkpoints are fetched.
  const inventory = await readJson(path.join(root, PT_INVENTORY), { models: [] });
  for (const modelId of inventory.models ?? []) {
    files.push({ path: `${PT_DIR}/${modelId}.pt`, url: `${PT_URL_BASE}${modelId}.pt` });
  }
  return files;
}

async function lock(options) {
  const baseUrl = options.baseUrl ?? (await readJson(lockFile, {}))?.baseUrl ?? DEFAULT_BASE_URL;
  const files = [];
  for (const { path: filePath, url } of await listWeightFiles()) {
    const full = path.join(root, filePath);
    let info;
    try {
      info = await stat(full);
    } catch {
      const hint = filePath.startsWith(`${PT_DIR}/`)
        ? 'place the official checkpoint in `.assets-pt/` (or run `pnpm assets:fetch` for a file the lock already lists)'
        : 'run `pnpm prepare:litert` (or `pnpm assets:fetch` for an already-published graph) to stage it';
      console.error(
        `[assets] cannot lock ${filePath}: the file is missing. Please ${hint}, then run \`pnpm assets:lock\` again.`,
      );
      process.exit(1);
    }
    // Always hash: a same-size re-export must not keep the previous digest, or
    // the publish gate rejects the bytes the maintainer just generated.
    const digest = sha256(await readFile(full));
    // Keep the per-file source URL so a checkpoint can come from Ultralytics
    // while the published LiteRT graphs come from this project's release.
    files.push({ path: filePath, bytes: info.size, sha256: digest, ...(url ? { url } : {}) });
  }
  if (files.length === 0) {
    console.error('[assets] no weight files found; run the export scripts first');
    process.exit(1);
  }
  // `.assets-pt` alone would make this pass while the published graph inventory
  // is empty; the lock then has no LiteRT entry to fetch or verify.
  const litertFiles = files.filter((entry) => entry.path.startsWith(`${LITERT_DIR}/`)).length;
  const inventory = await readJson(path.join(root, PT_INVENTORY), { models: [] });
  if ((inventory.models ?? []).length > 0 && litertFiles === 0) {
    console.error(
      '[assets] no public/litert/*.tflite files found; run `pnpm prepare:litert` before `pnpm assets:lock`',
    );
    process.exit(1);
  }
  const total = files.reduce((sum, entry) => sum + entry.bytes, 0);
  await writeFile(lockFile, `${JSON.stringify({ format: 'yolo-assets-lock/1', baseUrl, files }, null, 2)}\n`);
  console.log(`[assets] wrote assets.lock.json: ${files.length} files, ${mib(total)}`);
}

function baseUrlOf(lockData) {
  // An empty CI variable must not override the lock's default with "".
  const override = process.env.YOLO_ASSETS_BASE_URL?.trim();
  const base = override || lockData.baseUrl;
  if (!base) {
    console.error('[assets] no base URL: set YOLO_ASSETS_BASE_URL or run `pnpm assets:lock`');
    process.exit(1);
  }
  return base.endsWith('/') ? base : `${base}/`;
}

async function download(entry, base) {
  // `.pt` checkpoints come from the official Ultralytics release. Older locks
  // did not persist their URL, so keep a safe fallback instead of asking the
  // project release for a file it never publishes.
  const url =
    entry.url ??
    (entry.path.startsWith(`${PT_DIR}/`)
      ? `${PT_URL_BASE}${path.basename(entry.path)}`
      : `${base}${path.basename(entry.path)}`);
  const response = await fetch(url).catch((cause) => {
    throw new Error(`cannot reach ${url} (${cause instanceof Error ? cause.message : cause})`);
  });
  if (!response.ok) {
    throw new Error(
      `${url} answered HTTP ${response.status}. Publish the weight release (see docs/model-assets.md) ` +
        'or set YOLO_ASSETS_BASE_URL to a mirror.',
    );
  }
  return Buffer.from(await response.arrayBuffer());
}

/**
 * Delete staged LiteRT files the lock does not name. A re-release can flip a
 * graph between `x.tflite` and `x.tflite.part-NN`; without this, the old names
 * survive and `prepare:litert` can concatenate a stale part into the new graph.
 */
async function pruneLitert(lockData) {
  const stale = litertNamesToPrune(await readdir(path.join(root, LITERT_DIR)).catch(() => []), lockData);
  for (const name of stale) {
    await rm(path.join(root, LITERT_DIR, name), { force: true });
  }
  if (stale.length > 0) {
    console.log(`[assets] removed ${stale.length} staged LiteRT file(s) the lock does not name`);
  }
}

async function fetchAssets(options) {
  const lockData = await readJson(lockFile, null);
  if (!lockData?.files?.length) {
    console.error('[assets] assets.lock.json is missing; run `pnpm assets:lock`');
    process.exit(1);
  }
  const base = baseUrlOf(lockData);
  const selected = await selectedModelIds(options.profile);
  let downloaded = 0;
  let downloadedBytes = 0;
  let missing = 0;
  let skipped = 0;
  let checked = 0;
  for (const entry of lockData.files) {
    if (!entryInScope(entry.path, selected)) {
      skipped++;
      continue;
    }
    checked++;
    const full = path.join(root, entry.path);
    const info = await stat(full).catch(() => null);
    if (!options.force && info?.size === entry.bytes) {
      // Hash even when the size matches: a restored CI cache or a partial copy
      // can keep the size and change the bytes, and a wrong weight file is
      // worse than a slow build.
      const digest = sha256(await readFile(full));
      if (digest === entry.sha256) continue;
      console.warn(`[assets] ${entry.path} does not match the lock; re-downloading`);
    } else if (!info) {
      missing++;
    }
    const body = await download(entry, base);
    if (body.byteLength !== entry.bytes) {
      throw new Error(`${entry.path}: downloaded ${body.byteLength} bytes, lock says ${entry.bytes} (stale release?)`);
    }
    const digest = sha256(body);
    if (digest !== entry.sha256) {
      throw new Error(`${entry.path}: sha256 ${digest} does not match the lock ${entry.sha256}`);
    }
    await mkdir(path.dirname(full), { recursive: true });
    await writeFile(full, body);
    downloaded++;
    downloadedBytes += body.byteLength;
  }
  await pruneLitert(lockData);
  if (downloaded > 0) {
    console.log(
      `[assets] fetched ${downloaded} file(s), ${mib(downloadedBytes)}` +
        (skipped > 0 ? ` (${skipped} file(s) outside the selected profile skipped)` : ''),
    );
  } else if (missing === 0) {
    console.log(
      `[assets] all ${checked} selected weight file(s) are present` +
        (skipped > 0 ? ` (${skipped} skipped outside the profile)` : ''),
    );
  }
}

async function verifyAssets(options) {
  const lockData = await readJson(lockFile, null);
  if (!lockData?.files?.length) {
    console.error('[assets] assets.lock.json is missing; run `pnpm assets:lock`');
    process.exit(1);
  }
  const selected = await selectedModelIds(options.profile);
  let failures = 0;
  let checked = 0;
  for (const entry of lockData.files) {
    if (!entryInScope(entry.path, selected)) continue;
    checked++;
    const full = path.join(root, entry.path);
    const info = await stat(full).catch(() => null);
    if (!info) {
      console.error(`[assets] missing ${entry.path}; run \`pnpm assets:fetch\``);
      failures++;
      continue;
    }
    if (info.size !== entry.bytes) {
      console.error(`[assets] ${entry.path} is ${info.size} bytes, lock says ${entry.bytes}`);
      failures++;
      continue;
    }
    const digest = sha256(await readFile(full));
    if (digest !== entry.sha256) {
      console.error(`[assets] ${entry.path} sha256 does not match the lock`);
      failures++;
    }
  }
  if (failures > 0) {
    console.error(`[assets] ${failures} weight file(s) failed verification`);
    process.exit(1);
  }
  console.log(`[assets] ${checked} weight file(s) verified`);
}

async function pack() {
  const lockData = await readJson(lockFile, null);
  if (!lockData?.files?.length) {
    console.error('[assets] assets.lock.json is missing; run `pnpm assets:lock`');
    process.exit(1);
  }
  const litertFiles = lockData.files.filter((entry) => entry.path.startsWith(`${LITERT_DIR}/`));
  if (litertFiles.length === 0) {
    console.error('[assets] the lock has no public/litert entries; run `pnpm prepare:litert` and `pnpm assets:lock`');
    process.exit(1);
  }
  await rm(stagingDir, { recursive: true, force: true });
  await mkdir(stagingDir, { recursive: true });
  const names = new Set();
  for (const entry of litertFiles) {
    const name = path.basename(entry.path);
    if (names.has(name)) {
      console.error(`[assets] two locked files share the basename ${name}; the release would overwrite one`);
      process.exit(1);
    }
    names.add(name);
    const source = path.join(root, entry.path);
    const info = await stat(source).catch(() => null);
    if (!info || info.size !== entry.bytes) {
      console.error(`[assets] ${entry.path} is missing or has the wrong size; run \`pnpm assets:fetch\` first`);
      process.exit(1);
    }
    if (sha256(await readFile(source)) !== entry.sha256) {
      console.error(`[assets] ${entry.path} does not match the lock sha256; run \`pnpm assets:fetch\` first`);
      process.exit(1);
    }
    await copyFile(source, path.join(stagingDir, name));
  }
  // The release is graphs + inventory + the lock that pins them. The `.pt`
  // checkpoints stay on ultralytics/assets and the runtime ships with the app.
  for (const file of [`${LITERT_DIR}/manifest.json`, 'assets.lock.json']) {
    const source = path.join(root, file);
    const info = await stat(source).catch(() => null);
    if (!info?.isFile()) {
      console.error(`[assets] ${file} is missing; run \`pnpm prepare:litert\` before \`pnpm assets:pack\``);
      process.exit(1);
    }
    await copyFile(source, path.join(stagingDir, path.basename(file)));
  }
  const total = litertFiles.reduce((sum, entry) => sum + entry.bytes, 0);
  console.log(
    `[assets] staged ${litertFiles.length} LiteRT file(s) + manifest.json + assets.lock.json (${mib(total)}) in .assets-release/`,
  );
  console.log('[assets] publish them with:');
  console.log(
    '  gh release create assets-v1 .assets-release/* --title "Model assets" --notes "Pinned by assets.lock.json"  # first publish only',
  );
  console.log(
    '  gh release upload assets-v1 .assets-release/* --clobber                                                 # later updates',
  );
}

const args = process.argv.slice(2);
let profile = process.env.YOLO_ASSETS_PROFILE;
const positional = [];
for (let index = 0; index < args.length; index++) {
  const arg = args[index];
  if (arg === '--profile') {
    profile = args[++index];
    continue;
  }
  if (arg.startsWith('--profile=')) {
    profile = arg.slice('--profile='.length);
    continue;
  }
  positional.push(arg);
}
const action = positional.find((arg) => !arg.startsWith('--')) ?? 'fetch';
const options = {
  force: positional.includes('--force'),
  profile,
};
if (action === 'lock') await lock(options);
else if (action === 'fetch') await fetchAssets(options);
else if (action === 'verify') await verifyAssets(options);
else if (action === 'pack') await pack();
else {
  console.error(`[assets] unknown action "${action}"; use lock, fetch, verify or pack`);
  process.exit(1);
}
