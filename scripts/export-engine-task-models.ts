#!/usr/bin/env node
/**
 * Bundle the `n`-sized task graphs (pose, OBB, segmentation, classification,
 * semantic, depth) from the official Ultralytics `.pt` checkpoints.
 *
 * This runs the *same* importer the Engine room uses for an uploaded `.pt`, so
 * a bundled task graph is byte-for-byte the graph a user would get by uploading
 * the checkpoint: template topology, BatchNorm folded into Conv, non-trainable
 * constants copied from the template, labels taken from the checkpoint.
 *
 *   YOLO_PT_DIR=/path/to/weights pnpm engine:export:task
 *
 * Each model is written as `public/engine/<id>.json` plus one `<id>.bin` weight
 * blob. Every `n` graph is below 20 MiB, so none of them needs the part-file
 * split that the `s` detection graphs use; the script asserts that.
 *
 * Maintainer-only: the `.pt` checkpoints are not in the repository.
 */
import { createHash } from 'node:crypto';
import { readdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { EngineDType, EngineGraph, EngineModelManifestEntry, EngineTask } from '../app/lib/engine/core/types';
import { importPtCheckpoint } from '../app/lib/engine/import/pt';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const engineDir = path.join(root, 'public/engine');
const templateDir = path.join(engineDir, 'templates');
const manifestFile = path.join(engineDir, 'manifest.json');
const MAX_PART_BYTES = 20 * 1024 * 1024;

/**
 * Task graphs shipped for the demo: the smallest size of each supported head.
 * Segmentation has YOLO11 templates only (docs/tasks.md), and YOLO26 ships no
 * `-seg` template, so `yolo26n-seg` cannot be compiled from `.pt`.
 */
const MODELS = [
  'yolo11n-pose',
  'yolo11n-obb',
  'yolo11n-seg',
  'yolo11n-cls',
  'yolo26n-pose',
  'yolo26n-obb',
  'yolo26n-cls',
  'yolo26n-sem',
  'yolo26n-depth',
] as const;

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
  console.error(`[engine:task] ${message}`);
  process.exit(1);
}

const ptDir = process.env.YOLO_PT_DIR;
if (!ptDir) {
  fail('YOLO_PT_DIR is required: point it at the directory holding the official .pt checkpoints');
}

/**
 * `importPtCheckpoint` resolves the graph template through `fetch`. Point that
 * at the files on disk so the script reads the same bundled template the
 * browser would.
 */
const fetchStub = (async (input: string | URL | Request) => {
  const name = String(input).split('/').pop() ?? '';
  if (!name.endsWith('.json')) throw new Error(`Unexpected fetch during export: ${String(input)}`);
  const body = await readFile(path.join(templateDir, name)).catch(() => null);
  if (!body) return new Response('missing', { status: 404 });
  return new Response(body, { status: 200 });
}) as typeof fetch;
globalThis.fetch = fetchStub;

const entries: EngineModelManifestEntry[] = [];
for (const id of MODELS) {
  const file = path.join(ptDir, `${id}.pt`);
  const info = await stat(file).catch(() => null);
  if (!info) fail(`${id}: missing checkpoint at ${file}`);

  const raw = await readFile(file);
  const buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const imported = await importPtCheckpoint(buffer, `${id}.pt`);
  const graph: EngineGraph = imported.graph;
  const labels = imported.info.labels ?? [];
  if (graph.task === undefined || graph.task === 'detect') fail(`${id}: template has no task metadata`);
  if (labels.length !== graph.numClasses) {
    fail(`${id}: checkpoint has ${labels.length} labels for ${graph.numClasses} classes`);
  }

  // The importer names an upload after its template and a timestamp; a bundled
  // asset needs a stable id and one weight file.
  graph.modelId = id;
  graph.weightParts = [`${id}.bin`];

  // The browser importer keeps the template's per-tensor offsets and rounds the
  // blob up to 8 bytes, which leaves gaps. The bundled convention is one
  // contiguous blob whose length is exactly the sum of the initializers, so
  // repack it here instead of shipping bytes the check (and the loader) have to
  // treat as padding.
  const source = Buffer.from(imported.weights);
  const bytesPerElement: Record<EngineDType, number> = { float32: 4, int32: 4, int64: 8, bool: 1 };
  const totalBytes = graph.initializers.reduce(
    (sum, initializer) => sum + initializer.length * bytesPerElement[initializer.dtype],
    0,
  );
  const packed = Buffer.alloc(totalBytes);
  let offset = 0;
  for (const initializer of graph.initializers) {
    const bytes = initializer.length * bytesPerElement[initializer.dtype];
    source.copy(packed, offset, initializer.offset, initializer.offset + bytes);
    initializer.offset = offset;
    offset += bytes;
  }
  graph.weightBytes = packed.byteLength;

  const graphText = JSON.stringify(graph);
  const weights = packed;
  if (weights.byteLength > MAX_PART_BYTES) {
    fail(
      `${id}: ${(weights.byteLength / 1048576).toFixed(1)} MiB weights exceed the ${MAX_PART_BYTES / 1048576} MiB ` +
        'single-file budget; split it and teach the catalog about parts first',
    );
  }

  await writeFile(path.join(engineDir, `${id}.json`), graphText);
  await writeFile(path.join(engineDir, `${id}.bin`), weights);

  const entry: EngineModelManifestEntry = {
    modelId: id,
    family: graph.family,
    size: graph.size,
    numClasses: graph.numClasses,
    inputSize: graph.inputSize,
    graphBytes: Buffer.byteLength(graphText),
    weightBytes: weights.byteLength,
    weightParts: 1,
    sha256: createHash('sha256').update(weights).digest('hex'),
    task: graph.task,
    labels,
  };
  entries.push(entry);
  console.log(
    `[engine:task] ${id.padEnd(16)} ${graph.task.padEnd(9)} ${String(graph.numClasses).padStart(4)} classes ` +
      `${(weights.byteLength / 1048576).toFixed(1).padStart(5)} MiB  ${(entry.graphBytes / 1024).toFixed(0)} KiB graph`,
  );
}

const manifest = JSON.parse(await readFile(manifestFile, 'utf8')) as {
  format: 'yolo-engine-manifest/1';
  models: EngineModelManifestEntry[];
};
const replaced = new Set(entries.map((entry) => entry.modelId));
manifest.models = [...manifest.models.filter((entry) => !replaced.has(entry.modelId)), ...entries].sort((a, b) => {
  const family = FAMILY_ORDER[a.family] - FAMILY_ORDER[b.family];
  if (family !== 0) return family;
  const task = TASK_ORDER[a.task ?? 'detect'] - TASK_ORDER[b.task ?? 'detect'];
  if (task !== 0) return task;
  const size = SIZE_ORDER[a.size] - SIZE_ORDER[b.size];
  if (size !== 0) return size;
  return a.modelId.localeCompare(b.modelId);
});
await writeFile(manifestFile, `${JSON.stringify(manifest, null, 2)}\n`);
// `engine:check` compares the public manifest with this importable copy, so a
// task export must update both or the next check fails.
await writeFile(path.join(root, 'app/lib/engine/manifest.generated.json'), `${JSON.stringify(manifest, null, 2)}\n`);

// Re-read what was written: a manifest that disagrees with the files breaks the
// deploy check, and a truncated blob would only surface in the browser.
for (const entry of entries) {
  const graphBytes = (await stat(path.join(engineDir, `${entry.modelId}.json`))).size;
  const weightBytes = (await stat(path.join(engineDir, `${entry.modelId}.bin`))).size;
  if (graphBytes !== entry.graphBytes || weightBytes !== entry.weightBytes) {
    fail(`${entry.modelId}: written sizes disagree with the manifest entry`);
  }
}
const stray = (await readdir(engineDir)).filter((name) => /\.bin\.part-\d+$/.test(name) && name.startsWith('yolo26n-'));
if (stray.length > 0) fail(`unexpected part files for task graphs: ${stray.join(', ')}`);

console.log(`[engine:task] ${entries.length} task graphs bundled; manifest now lists ${manifest.models.length}`);
