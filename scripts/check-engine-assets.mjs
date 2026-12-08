#!/usr/bin/env node
/**
 * Validate the engine graph assets under public/engine.
 *
 * Checks the manifest shape, the required model ids, every graph JSON, the
 * weight parts and their byte accounting. The rules mirror
 * `EngineGraph`/`EngineManifest` in app/lib/engine/core/types.ts:
 *
 *  - a graph lists initializers in blob order with contiguous offsets;
 *  - `length * dtype bytes` of every initializer stays inside weightBytes;
 *  - only float32 Conv filter/bias and MatMul weight initializers are trainable;
 *  - weights arrive as parts of at most 20 MiB (Cloudflare caps files at 25 MiB);
 *  - every node input resolves to the graph input, an initializer or an earlier
 *    node output, and every op is executable by the runtime;
 *  - every operator a bundled template uses is both executable and mapped by
 *    `app/lib/engine/export/op-map.ts`, so an `.pt` upload cannot fail to
 *    compile on an op this check never looked at.
 *
 * `sha256` in a manifest entry is the digest of the concatenated weight blob.
 *
 *   node scripts/check-engine-assets.mjs
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const engineDir = path.join(root, 'public/engine');
const manifestFile = path.join(engineDir, 'manifest.json');

const MAX_PART_BYTES = 20 * 1024 * 1024;
const MAX_ASSET_BYTES = 25 * 1024 * 1024;

const REQUIRED_MODEL_IDS = [
  'yolov5nu',
  'yolov5su',
  'yolov8n',
  'yolov8s',
  'yolo11n',
  'yolo11s',
  'yolo26n',
  'yolo26s',
  // `n` task heads, bundled so every task has a runnable demo.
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

const TASKS = new Set(['detect', 'pose', 'segment', 'obb', 'classify', 'semantic', 'depth']);

/** Output count and input size a bundled head may use. */
const TASK_SHAPE = {
  detect: { inputSizes: [640], outputs: [1] },
  pose: { inputSizes: [640], outputs: [1] },
  obb: { inputSizes: [640], outputs: [1] },
  segment: { inputSizes: [640], outputs: [2] },
  // The `.cls` head is trained at 224 px; the others use the detector canvas.
  classify: { inputSizes: [224, 640], outputs: [1] },
  semantic: { inputSizes: [640], outputs: [1] },
  depth: { inputSizes: [640], outputs: [1] },
};

const FAMILIES = new Set(['v5u', 'v8', 'v11', 'v26']);
const SIZES = new Set(['n', 's', 'm', 'l', 'x']);
const DTYPE_BYTES = { float32: 4, int64: 8, int32: 4, bool: 1 };
/**
 * The executor is the source of truth for the operator set: both dispatch
 * switches are parsed out of the runtime instead of maintaining a second list
 * that drifts (which is exactly how `ConvTranspose`/`Clip`/`Exp` ended up
 * "unsupported" here while the browser ran them).
 */
function implementedOps(file, functionName) {
  const source = readFileSync(file, 'utf8');
  const start = source.indexOf(`export function ${functionName}`);
  if (start < 0) throw new Error(`Cannot find ${functionName} in ${file}`);
  const body = source.slice(start, source.indexOf('\n}\n', start));
  return [...body.matchAll(/case '([^']+)':/g)].map((match) => match[1]);
}

const SUPPORTED_OPS = new Set([
  ...implementedOps(path.join(root, 'app/lib/engine/core/ops.ts'), 'executeNode'),
  ...implementedOps(path.join(root, 'app/lib/engine/core/ops-extra.ts'), 'executeExtraNode'),
]);

/**
 * The exporter's operator map, parsed from `export/op-map.ts` for the same
 * reason: a graph that builds green but has no TFLite mapping fails only when a
 * visitor compiles it. Every op in a bundled template has to be mappable.
 */
const EXPORTED_OPS = (() => {
  const source = readFileSync(path.join(root, 'app/lib/engine/export/op-map.ts'), 'utf8');
  const start = source.indexOf('export const ENGINE_OP_MAP');
  if (start < 0) throw new Error('Cannot find ENGINE_OP_MAP in export/op-map.ts');
  const body = source.slice(start, source.indexOf('\n};\n', start));
  return new Set([...body.matchAll(/^ {2}(\w+): \{/gm)].map((match) => match[1]));
})();

const failures = [];
const warnings = [];

const fail = (message) => {
  failures.push(message);
};

const isInt = (value) => Number.isInteger(value);
const isString = (value) => typeof value === 'string';
const isStringArray = (value) => Array.isArray(value) && value.every(isString);
const isIntArray = (value) => Array.isArray(value) && value.every(isInt);

async function readJson(file) {
  const text = await readFile(file, 'utf8');
  return JSON.parse(text);
}

function checkAttr(modelId, node, name, value) {
  const where = `${modelId}: node ${node.name}.${name}`;
  if (typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean') return;
  if (Array.isArray(value) && value.every((item) => typeof item === 'number' || typeof item === 'string')) return;
  fail(`${where} has an unsupported attribute value ${JSON.stringify(value)}`);
}

function checkNodeReferences(modelId, graph) {
  const available = new Set([graph.inputName, ...graph.initializers.map((info) => info.name)]);
  for (const node of graph.nodes) {
    if (!isString(node.name) || node.name.length === 0) {
      fail(`${modelId}: a ${node.opType} node has no name`);
    }
    if (!SUPPORTED_OPS.has(node.opType)) {
      fail(`${modelId}: node ${node.name} uses unsupported op ${node.opType}`);
    }
    // The graph has to be exportable too: an op the executor implements but the
    // exporter cannot map only fails later, when a visitor compiles the model.
    if (!EXPORTED_OPS.has(node.opType)) {
      fail(
        `${modelId}: node ${node.name} uses ${node.opType}, which has no mapping in ` +
          'app/lib/engine/export/op-map.ts, so compiling this graph would fail',
      );
    }
    if (!isStringArray(node.inputs) || !isStringArray(node.outputs)) {
      fail(`${modelId}: node ${node.name} has malformed inputs/outputs`);
      continue;
    }
    if (node.outputs.length === 0) fail(`${modelId}: node ${node.name} produces nothing`);
    for (const input of node.inputs) {
      if (input === '') continue; // optional input, e.g. the Resize roi tensor.
      if (!available.has(input)) {
        fail(`${modelId}: node ${node.name} reads ${input} before it is defined`);
      }
    }
    for (const output of node.outputs) {
      if (available.has(output)) fail(`${modelId}: tensor ${output} is defined twice`);
      available.add(output);
    }
    for (const [name, value] of Object.entries(node.attrs)) checkAttr(modelId, node, name, value);
  }
  for (const name of graph.outputNames) {
    if (!available.has(name)) fail(`${modelId}: graph output ${name} is never produced`);
  }
  return available;
}

function checkInitializers(modelId, graph, blobBytes) {
  let offset = 0;
  const names = new Set();
  for (const info of graph.initializers) {
    if (!isString(info.name) || info.name.length === 0) {
      fail(`${modelId}: initializer without a name`);
      continue;
    }
    if (names.has(info.name)) fail(`${modelId}: duplicate initializer ${info.name}`);
    names.add(info.name);
    if (!(info.dtype in DTYPE_BYTES)) {
      fail(`${modelId}: initializer ${info.name} has unsupported dtype ${info.dtype}`);
      continue;
    }
    if (!isIntArray(info.dims) || info.dims.some((dim) => dim < 0)) {
      fail(`${modelId}: initializer ${info.name} has malformed dims`);
      continue;
    }
    if (!isInt(info.length) || info.length < 0) {
      fail(`${modelId}: initializer ${info.name} has malformed length`);
      continue;
    }
    const expected = info.dims.reduce((product, dim) => product * dim, 1);
    if (expected !== info.length) {
      fail(`${modelId}: initializer ${info.name} dims ${JSON.stringify(info.dims)} do not match length ${info.length}`);
    }
    if (info.offset !== offset) {
      fail(`${modelId}: initializer ${info.name} starts at ${info.offset}, expected ${offset}`);
    }
    if (typeof info.trainable !== 'boolean') {
      fail(`${modelId}: initializer ${info.name} has no boolean trainable flag`);
    }
    if (info.trainable && info.dtype !== 'float32') {
      fail(`${modelId}: initializer ${info.name} is trainable but ${info.dtype}`);
    }
    offset += info.length * DTYPE_BYTES[info.dtype];
  }
  if (offset !== blobBytes) {
    fail(`${modelId}: initializer bytes ${offset} do not add up to weightBytes ${blobBytes}`);
  }
  return names;
}

function checkTrainable(modelId, graph, initializerNames) {
  const trainable = new Set(graph.initializers.filter((info) => info.trainable).map((info) => info.name));
  const expected = new Set();
  const referenced = new Set();
  for (const node of graph.nodes) {
    for (const input of node.inputs) {
      if (initializerNames.has(input)) referenced.add(input);
    }
    if (node.opType === 'Conv' || node.opType === 'ConvTranspose') {
      if (node.inputs.length > 1 && node.inputs[1]) expected.add(node.inputs[1]);
      if (node.inputs.length > 2 && node.inputs[2]) expected.add(node.inputs[2]);
    } else if (node.opType === 'MatMul' || node.opType === 'Gemm') {
      // The `.cls` head ends in `Gemm` (a dense layer), not a bare MatMul.
      if (node.inputs.length > 1 && node.inputs[1]) expected.add(node.inputs[1]);
      if (node.inputs.length > 2 && node.inputs[2]) expected.add(node.inputs[2]);
    }
  }
  for (const name of expected) {
    if (!initializerNames.has(name)) continue; // Computed activation, not a weight.
    if (!trainable.has(name)) fail(`${modelId}: weight ${name} feeds Conv/ConvTranspose/MatMul but is not trainable`);
  }
  for (const name of trainable) {
    // A learned tensor may feed other ops too (the depth head's `cal_b` is an
    // Add bias); it only has to be part of the graph, not a stray constant.
    if (!referenced.has(name)) fail(`${modelId}: ${name} is marked trainable but is not a graph input`);
  }
}

function checkWeightParts(modelId, graph, entry) {
  if (!isStringArray(graph.weightParts) || graph.weightParts.length === 0) {
    fail(`${modelId}: weightParts must list at least one part`);
    return [];
  }
  if (graph.weightParts.length !== entry.weightParts) {
    fail(`${modelId}: graph lists ${graph.weightParts.length} parts, manifest says ${entry.weightParts}`);
  }
  if (new Set(graph.weightParts).size !== graph.weightParts.length) {
    fail(`${modelId}: weightParts contains duplicates`);
  }
  const expectedName = (index, count) =>
    count === 1 ? `${modelId}.bin` : `${modelId}.bin.part-${String(index).padStart(2, '0')}`;
  graph.weightParts.forEach((name, index) => {
    if (name !== expectedName(index, graph.weightParts.length)) {
      fail(
        `${modelId}: weight part ${index} is named ${name}, expected ${expectedName(index, graph.weightParts.length)}`,
      );
    }
    if (path.basename(name) !== name) fail(`${modelId}: weight part ${name} must be a bare filename`);
  });
  return graph.weightParts;
}

async function checkModel(entry) {
  const modelId = entry.modelId;
  if (typeof modelId !== 'string' || modelId.length === 0) {
    fail('manifest entry without a modelId');
    return null;
  }
  if (!FAMILIES.has(entry.family)) fail(`${modelId}: unknown family ${entry.family}`);
  if (!SIZES.has(entry.size)) fail(`${modelId}: unknown size ${entry.size}`);
  const task = entry.task ?? 'detect';
  if (!TASKS.has(task)) fail(`${modelId}: unknown task ${String(entry.task)}`);
  if (task !== 'detect') {
    if (!Array.isArray(entry.labels)) fail(`${modelId}: a ${task} graph needs a labels list`);
    else if (entry.labels.length !== entry.numClasses) {
      fail(`${modelId}: ${entry.labels.length} labels for ${entry.numClasses} classes`);
    }
  }
  if (task === 'detect' && entry.numClasses !== 80) {
    fail(`${modelId}: detections must emit 80 COCO classes, found ${entry.numClasses}`);
  }
  if (!isInt(entry.numClasses) || entry.numClasses <= 0) fail(`${modelId}: numClasses must be positive`);
  if (!TASK_SHAPE[task].inputSizes.includes(entry.inputSize)) {
    fail(
      `${modelId}: a ${task} graph uses input ${entry.inputSize}, expected ${TASK_SHAPE[task].inputSizes.join(' or ')}`,
    );
  }
  if (!isInt(entry.graphBytes) || entry.graphBytes <= 0) fail(`${modelId}: graphBytes must be positive`);
  if (!isInt(entry.weightBytes) || entry.weightBytes <= 0) fail(`${modelId}: weightBytes must be positive`);
  if (!isString(entry.sha256) || !/^[0-9a-f]{64}$/.test(entry.sha256)) {
    fail(`${modelId}: sha256 must be a 64 character hex digest`);
  }

  const graphFile = path.join(engineDir, `${modelId}.json`);
  const graphInfo = await stat(graphFile).catch(() => null);
  if (!graphInfo) {
    fail(`${modelId}: graph file ${path.basename(graphFile)} is missing`);
    return null;
  }
  if (graphInfo.size !== entry.graphBytes) {
    fail(`${modelId}: graph file is ${graphInfo.size} bytes, manifest says ${entry.graphBytes}`);
  }
  const graph = await readJson(graphFile).catch((error) => {
    fail(`${modelId}: graph JSON is not parseable (${error.message})`);
    return null;
  });
  if (!graph) return null;

  if (graph.format !== 'yolo-engine/1') fail(`${modelId}: graph format ${graph.format} is not yolo-engine/1`);
  if (graph.modelId !== modelId) fail(`${modelId}: graph declares modelId ${graph.modelId}`);
  if (graph.family !== entry.family) fail(`${modelId}: graph family ${graph.family} != manifest ${entry.family}`);
  if (graph.size !== entry.size) fail(`${modelId}: graph size ${graph.size} != manifest ${entry.size}`);
  if (graph.numClasses !== entry.numClasses) fail(`${modelId}: graph numClasses != manifest`);
  if (graph.inputSize !== entry.inputSize) fail(`${modelId}: graph inputSize != manifest`);
  if (!isString(graph.inputName) || graph.inputName.length === 0) fail(`${modelId}: graph inputName missing`);
  if (!isStringArray(graph.outputNames) || !TASK_SHAPE[task].outputs.includes(graph.outputNames.length)) {
    fail(`${modelId}: a ${task} graph must declare ${TASK_SHAPE[task].outputs.join(' or ')} output name(s)`);
  }
  if (task === 'detect' && graph.task !== undefined) fail(`${modelId}: detection graph must omit task`);
  if (task !== 'detect' && graph.task !== task) {
    fail(`${modelId}: graph task ${String(graph.task)} != manifest task ${task}`);
  }
  if (!Array.isArray(graph.nodes) || graph.nodes.length === 0) fail(`${modelId}: graph has no nodes`);
  if (!Array.isArray(graph.initializers) || graph.initializers.length === 0) {
    fail(`${modelId}: graph has no initializers`);
  }
  if (graph.weightBytes !== entry.weightBytes) fail(`${modelId}: graph weightBytes != manifest`);

  const initializerNames = checkInitializers(modelId, graph, entry.weightBytes);
  checkNodeReferences(modelId, graph);
  checkTrainable(modelId, graph, initializerNames);
  const parts = checkWeightParts(modelId, graph, entry);

  let total = 0;
  const hash = createHash('sha256');
  for (const name of parts) {
    const partFile = path.join(engineDir, name);
    const info = await stat(partFile).catch(() => null);
    if (!info) {
      fail(`${modelId}: weight part ${name} is missing`);
      continue;
    }
    if (!info.isFile()) {
      fail(`${modelId}: weight part ${name} is not a file`);
      continue;
    }
    if (info.size > MAX_PART_BYTES) fail(`${modelId}: ${name} is ${info.size} bytes, over the 20 MiB part limit`);
    if (info.size > MAX_ASSET_BYTES) fail(`${modelId}: ${name} is over the 25 MiB static asset limit`);
    total += info.size;
    hash.update(await readFile(partFile));
  }
  if (total !== entry.weightBytes) {
    fail(`${modelId}: parts total ${total} bytes, manifest says ${entry.weightBytes}`);
  }
  if (hash.digest('hex') !== entry.sha256) {
    fail(`${modelId}: concatenated weight sha256 does not match the manifest`);
  }
  return graph.initializers.length;
}

/**
 * Every bundled template has to be runnable *and* exportable. The browser path
 * turns a `.pt` into a graph from one of these templates and then compiles it to
 * LiteRT, so an operator that only one of the two accepts ships broken.
 */
async function checkTemplates() {
  const dir = path.join(engineDir, 'templates');
  const names = (await readdir(dir).catch(() => [])).filter((name) => name.endsWith('.json')).sort();
  if (names.length === 0) {
    fail('public/engine/templates has no templates');
    return 0;
  }
  for (const name of names) {
    const template = await readJson(path.join(dir, name)).catch((error) => {
      fail(`template ${name} is not parseable (${error.message})`);
      return null;
    });
    if (!template) continue;
    if (!Array.isArray(template.nodes)) {
      fail(`template ${name} has no node list`);
      continue;
    }
    for (const node of template.nodes) {
      if (!SUPPORTED_OPS.has(node.opType)) {
        fail(`template ${name}: node ${node.name} uses ${node.opType}, which the executor does not implement`);
      }
      if (!EXPORTED_OPS.has(node.opType)) {
        fail(
          `template ${name}: node ${node.name} uses ${node.opType}, which has no mapping in ` +
            'app/lib/engine/export/op-map.ts, so compiling that checkpoint would fail',
        );
      }
    }
  }
  return names.length;
}

async function main() {
  const manifestInfo = await stat(manifestFile).catch(() => null);
  if (!manifestInfo) {
    console.error(`[engine] missing ${path.relative(root, manifestFile)}; run \`pnpm prepare:engine\``);
    process.exitCode = 1;
    return;
  }
  const manifest = await readJson(manifestFile);
  if (manifest.format !== 'yolo-engine-manifest/1') {
    fail(`manifest format ${manifest.format} is not yolo-engine-manifest/1`);
  }
  // The catalog statically imports the app-side copy (Vite forbids imports
  // from `public/`); it must be the same document the site serves.
  const importableCopy = path.join(root, 'app/lib/engine/manifest.generated.json');
  const copyText = await readFile(importableCopy, 'utf8').catch(() => null);
  if (copyText === null) {
    fail('app/lib/engine/manifest.generated.json is missing; run `pnpm prepare:engine`');
  } else if (copyText !== (await readFile(manifestFile, 'utf8'))) {
    fail('app/lib/engine/manifest.generated.json differs from public/engine/manifest.json');
  }
  if (!Array.isArray(manifest.models)) {
    fail('manifest.models must be an array');
    process.exitCode = 1;
    return;
  }

  const seen = new Set();
  for (const entry of manifest.models) {
    if (seen.has(entry.modelId)) fail(`manifest lists ${entry.modelId} twice`);
    seen.add(entry.modelId);
  }
  // A dev checkout may compile only a subset. `YOLO_MODELS` names exactly what
  // the caller asked for; `YOLO_ASSETS_PROFILE=release` (used by the release
  // build) enforces the full inventory; a bare dev run validates whatever the
  // manifest lists instead of demanding models nobody fetched.
  const explicit = (process.env.YOLO_MODELS ?? '')
    .split(',')
    .map((id) => id.trim())
    .filter(Boolean);
  const release = process.env.YOLO_ASSETS_PROFILE === 'release' || process.argv.includes('--release');
  const required = release
    ? REQUIRED_MODEL_IDS
    : explicit.length > 0
      ? REQUIRED_MODEL_IDS.filter((id) => explicit.includes(id))
      : [];
  for (const modelId of required) {
    if (!seen.has(modelId)) fail(`manifest is missing required model ${modelId}`);
  }
  const extra = manifest.models.map((entry) => entry.modelId).filter((id) => !REQUIRED_MODEL_IDS.includes(id));

  let weightBytes = 0;
  let graphBytes = 0;
  let initializers = 0;
  for (const entry of manifest.models) {
    initializers += (await checkModel(entry)) ?? 0;
    weightBytes += entry.weightBytes ?? 0;
    graphBytes += entry.graphBytes ?? 0;
  }
  const templates = await checkTemplates();

  const expected = new Set(['manifest.json', 'templates']);
  for (const entry of manifest.models) {
    expected.add(`${entry.modelId}.json`);
    const graph = await readJson(path.join(engineDir, `${entry.modelId}.json`)).catch(() => null);
    for (const name of graph?.weightParts ?? []) expected.add(name);
  }
  for (const name of await readdir(engineDir)) {
    if (name.startsWith('.')) continue; // Finder metadata, not an engine asset
    if (!expected.has(name)) fail(`public/engine/${name} is not referenced by the manifest`);
  }
  for (const name of expected) {
    if (name === 'templates') {
      const dir = await stat(path.join(engineDir, name)).catch(() => null);
      if (!dir?.isDirectory()) fail('public/engine/templates is missing');
      continue;
    }
    if (!(await stat(path.join(engineDir, name)).catch(() => null))) {
      fail(`public/engine/${name} is missing`);
    }
  }

  const lines = [
    `[engine] manifest=${manifest.models.length} models graph=${(graphBytes / 1024).toFixed(1)} KiB ` +
      `weights=${(weightBytes / 1048576).toFixed(1)} MiB tensors=${initializers} templates=${templates}`,
  ];
  for (const entry of manifest.models) {
    const graph = await readJson(path.join(engineDir, `${entry.modelId}.json`));
    const parts = graph.weightParts.join(', ');
    lines.push(
      `[engine]   ${entry.modelId.padEnd(8)} ${entry.family.padEnd(3)} ${String(entry.size)} ` +
        `${String(graph.nodes.length).padStart(3)} nodes ${String(graph.initializers.length).padStart(3)} tensors ` +
        `${(entry.graphBytes / 1024).toFixed(1).padStart(7)} KiB graph ${(entry.weightBytes / 1048576).toFixed(1).padStart(6)} MiB weights [${parts}]`,
    );
  }
  console.log(lines.join('\n'));
  if (extra.length > 0) warnings.push(`[engine] unexpected models beyond the engine set: ${extra.join(', ')}`);
  for (const warning of warnings) console.warn(warning);
  if (failures.length > 0) {
    for (const failure of failures) console.error(`[engine] ${failure}`);
    console.error(`[engine] ${failures.length} failure(s)`);
    process.exitCode = 1;
  }
}

await main();
