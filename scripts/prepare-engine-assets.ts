#!/usr/bin/env node
/**
 * Compile the bundled engine graphs from the official `.pt` checkpoints.
 *
 * The `.pt` files are fetched by `scripts/sync-assets.mjs` (pinned by
 * `assets.lock.json`); this script turns each one into `<id>.json` +
 * `<id>.bin` under `public/engine/` using the same `importPtCheckpoint` path the
 * Engine room uses for an upload, so a bundled graph is exactly what a `.pt`
 * upload produces. The weights stay fp32 in the engine blob (the checkpoint
 * stores fp16) and a graph larger than 20 MiB is split, because a static host
 * caps a file at 25 MiB.
 *
 * Verified against the previous Python export: identical node/initializer
 * counts, identical weight sizes and bit-identical outputs (maxDiff 0,
 * cosine 1.0) for yolov5nu / yolov8n / yolo11n / yolo26n.
 *
 *   node scripts/sync-assets.mjs fetch   # .pt checkpoints + .tflite graphs
 *   pnpm prepare:engine                  # this script
 */
import { createHash } from 'node:crypto';
import { readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { EngineDType, EngineGraph, EngineModelManifestEntry, EngineTask } from '../app/lib/engine/core/types';
import { importPtCheckpoint, PT_IMPORTER_VERSION } from '../app/lib/engine/import/pt';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const engineDir = path.join(root, 'public/engine');
const templateDir = path.join(engineDir, 'templates');
const ptDir = path.join(root, '.assets-pt');
const inventoryFile = path.join(root, 'assets/models.json');
const manifestFile = path.join(engineDir, 'manifest.json');
const PART_BYTES = 20 * 1024 * 1024;
const DTYPE_BYTES: Record<EngineDType, number> = { float32: 4, int32: 4, int64: 8, bool: 1 };

const FAMILY_ORDER: Record<EngineGraph['family'], number> = { v5u: 0, v8: 1, v11: 2, v26: 3 };
const TASK_ORDER: Record<EngineTask, number> = {
  detect: 0,
  pose: 1,
  obb: 2,
  segment: 3,
  classify: 4,
  semantic: 5,
  depth: 6,
};
const SIZE_ORDER: Record<EngineGraph['size'], number> = { n: 0, s: 1, m: 2, l: 3, x: 4 };

function fail(message: string): never {
  console.error(`[engine] ${message}`);
  process.exit(1);
}

const sha256 = (buffer: Buffer) => createHash('sha256').update(buffer).digest('hex');

/** A task head needs one label per output class; the checkpoint carries them. */
function labelsOf(modelId: string, labels: readonly string[] | undefined, graph: EngineGraph): string[] {
  if (!labels || labels.length !== graph.numClasses) {
    fail(`${modelId}: the checkpoint has ${labels?.length ?? 0} labels for ${graph.numClasses} classes`);
  }
  return [...labels];
}

/**
 * `importPtCheckpoint` resolves the topology through `fetch`. Point that at the
 * bundled templates on disk so the build reads the same files the browser does.
 */
globalThis.fetch = (async (input: string | URL | Request) => {
  const name = String(input).split('/').pop() ?? '';
  const body = await readFile(path.join(templateDir, name)).catch(() => null);
  if (!body) return new Response('missing', { status: 404 });
  return new Response(body, { status: 200 });
}) as typeof fetch;

const inventory = JSON.parse(await readFile(inventoryFile, 'utf8')) as {
  models: string[];
  profiles?: Record<string, string[]>;
};
if (!Array.isArray(inventory.models) || inventory.models.length === 0) {
  fail(`${path.relative(root, inventoryFile)} lists no models`);
}

/**
 * Compile only the models whose `.pt` is on disk. A dev checkout may fetch a
 * subset; the engine manifest then describes exactly that subset, and a missing
 * model is simply "not in this build" in the UI. `YOLO_MODELS` narrows further
 * (comma-separated); a named value that has no checkpoint is a hard error, so a
 * typo cannot silently produce an empty build.
 */
const explicitModels = (process.env.YOLO_MODELS ?? '')
  .split(',')
  .map((id) => id.trim())
  .filter(Boolean);
const models: string[] = [];
for (const modelId of explicitModels.length > 0 ? explicitModels : inventory.models) {
  const ptInfo = await stat(path.join(ptDir, `${modelId}.pt`)).catch(() => null);
  if (explicitModels.length > 0 && !ptInfo) {
    fail(`${modelId}: missing ${path.relative(root, path.join(ptDir, `${modelId}.pt`))}; run \`pnpm assets:fetch\``);
  }
  if (ptInfo) models.push(modelId);
}
if (models.length === 0) {
  console.warn(
    '[engine] no .pt checkpoints on disk; writing an empty engine manifest. ' +
      'Run `pnpm assets:fetch --profile dev` (or fetch a specific model) to enable bundled presets.',
  );
}

const entries: EngineModelManifestEntry[] = [];
const written = new Set<string>();
let reused = 0;
const force = process.env.YOLO_FORCE_ENGINE === '1' || process.argv.includes('--force');
const previousManifest = await readFile(manifestFile, 'utf8')
  .then((text) => JSON.parse(text) as { models?: EngineModelManifestEntry[] })
  .catch(() => null);
const previousById = new Map((previousManifest?.models ?? []).map((entry) => [entry.modelId, entry]));

/**
 * Reuse a compiled graph only when its outputs are still on disk, newer than
 * the checkpoint, and built from the current importer version and template.
 * Importing and exporting every graph on each `pnpm dev` is the expensive
 * part; the cache makes a warm start cheap. `YOLO_FORCE_ENGINE=1` (or
 * `--force`) rebuilds after an importer change.
 */
async function cacheKeyOf(modelId: string): Promise<string | undefined> {
  const template = await readFile(path.join(templateDir, `${modelId}.json`)).catch(() => null);
  if (!template) return undefined;
  return `${PT_IMPORTER_VERSION}:${sha256(template)}`;
}

async function cachedEntry(
  modelId: string,
  graphFile: string,
  ptFile: string,
  cacheKey: string | undefined,
): Promise<EngineModelManifestEntry | null> {
  if (force || !cacheKey) return null;
  const cached = previousById.get(modelId);
  if (!cached || cached.cacheKey !== cacheKey) return null;
  const graphInfo = await stat(graphFile).catch(() => null);
  const ptInfo = await stat(ptFile).catch(() => null);
  if (!graphInfo || !ptInfo || ptInfo.mtimeMs > graphInfo.mtimeMs) return null;
  let names: string[];
  let weightBytes: number;
  try {
    const graph = JSON.parse(await readFile(graphFile, 'utf8')) as EngineGraph;
    names = graph.weightParts ?? [];
    weightBytes = graph.weightBytes;
  } catch {
    return null;
  }
  if (names.length === 0 || weightBytes !== cached.weightBytes) return null;
  let total = 0;
  for (const name of names) {
    const info = await stat(path.join(engineDir, name)).catch(() => null);
    if (!info) return null;
    total += info.size;
  }
  return total === weightBytes ? cached : null;
}

for (const modelId of models) {
  const ptFile = path.join(ptDir, `${modelId}.pt`);
  const graphFile = path.join(engineDir, `${modelId}.json`);
  const cacheKey = await cacheKeyOf(modelId);
  const cached = await cachedEntry(modelId, graphFile, ptFile, cacheKey);
  if (cached) {
    entries.push(cached);
    reused++;
    written.add(`${modelId}.json`);
    for (const name of JSON.parse(await readFile(graphFile, 'utf8')).weightParts ?? []) written.add(name);
    continue;
  }
  const raw = await readFile(ptFile);
  const imported = await importPtCheckpoint(
    raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
    `${modelId}.pt`,
  );
  const graph: EngineGraph = imported.graph;
  const task = graph.task;
  let weights: Buffer;
  {
    graph.modelId = modelId;
    // The bundled detection graphs predate the task metadata; keep the
    // convention (`task` omitted means detection) so the asset check and the
    // catalogue agree.
    if (graph.task === 'detect') delete graph.task;
    // The importer keeps the template's per-tensor offsets and pads the blob to
    // 8 bytes; the bundled convention is one contiguous blob.
    const source = Buffer.from(imported.weights);
    const total = graph.initializers.reduce(
      (sum, initializer) => sum + initializer.length * DTYPE_BYTES[initializer.dtype],
      0,
    );
    weights = Buffer.alloc(total);
    let offset = 0;
    for (const initializer of graph.initializers) {
      const bytes = initializer.length * DTYPE_BYTES[initializer.dtype];
      source.copy(weights, offset, initializer.offset, initializer.offset + bytes);
      initializer.offset = offset;
      offset += bytes;
    }
    graph.weightBytes = weights.byteLength;

    const parts: string[] = [];
    if (weights.byteLength > PART_BYTES) {
      for (let index = 0, start = 0; start < weights.byteLength; index++, start += PART_BYTES) {
        const name = `${modelId}.bin.part-${String(index).padStart(2, '0')}`;
        const slice = weights.subarray(start, Math.min(start + PART_BYTES, weights.byteLength));
        await writeFile(path.join(engineDir, name), slice);
        written.add(name);
        parts.push(name);
      }
      // A single leftover `.bin` would otherwise be served next to the parts.
      await rm(path.join(engineDir, `${modelId}.bin`), { force: true });
    } else {
      await writeFile(path.join(engineDir, `${modelId}.bin`), weights);
      written.add(`${modelId}.bin`);
      for (const name of await readdir(engineDir)) {
        if (name.startsWith(`${modelId}.bin.part-`)) await rm(path.join(engineDir, name), { force: true });
      }
      parts.push(`${modelId}.bin`);
    }
    graph.weightParts = parts;
    await writeFile(graphFile, JSON.stringify(graph));
    written.add(`${modelId}.json`);
  }

  const graphBytes = (await stat(graphFile)).size;
  entries.push({
    modelId,
    family: graph.family,
    size: graph.size,
    numClasses: graph.numClasses,
    inputSize: graph.inputSize,
    graphBytes,
    weightBytes: weights.byteLength,
    weightParts: graph.weightParts.length,
    sha256: sha256(weights),
    ...(cacheKey ? { cacheKey } : {}),
    ...(task && task !== 'detect' ? { task, labels: labelsOf(modelId, imported.info.labels, graph) } : {}),
  });
}

// Drop assets that no longer belong to the inventory (removed model, changed
// part count, an old single-file blob).
const keep = new Set(['manifest.json', 'templates', ...written]);
for (const name of await readdir(engineDir)) {
  if (keep.has(name)) continue;
  if (!/\.(json|bin)$|\.bin\.part-\d+$/.test(name)) continue;
  await rm(path.join(engineDir, name), { force: true });
}

entries.sort((a, b) => {
  const family = FAMILY_ORDER[a.family] - FAMILY_ORDER[b.family];
  if (family !== 0) return family;
  const task = TASK_ORDER[a.task ?? 'detect'] - TASK_ORDER[b.task ?? 'detect'];
  if (task !== 0) return task;
  const size = SIZE_ORDER[a.size] - SIZE_ORDER[b.size];
  if (size !== 0) return size;
  return a.modelId.localeCompare(b.modelId);
});
const manifestJson = `${JSON.stringify({ format: 'yolo-engine-manifest/1', models: entries }, null, 2)}\n`;
await writeFile(manifestFile, manifestJson);
// Vite refuses `import` from inside `public/`, but the catalog needs the
// manifest synchronously during render. Ship an importable copy inside app/;
// scripts/check-engine-assets.mjs verifies it matches the served one.
const importableCopy = path.join(root, 'app/lib/engine/manifest.generated.json');
await writeFile(importableCopy, manifestJson);

const total = entries.reduce((sum, entry) => sum + entry.weightBytes, 0);
console.log(
  `[engine] ${entries.length} bundled graph(s) (${reused} cached, ${entries.length - reused} compiled; ` +
    `${(total / 1048576).toFixed(1)} MiB weights)`,
);
