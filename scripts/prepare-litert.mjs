#!/usr/bin/env node
/**
 * Stage the LiteRT browser runtime and the bundled `.tflite` graphs.
 *
 *   pnpm prepare:litert
 *
 * Two generated trees, both git-ignored:
 *  - `public/litert/wasm/`  the Emscripten runtime from `@litertjs/core`
 *    (relaxed-SIMD `internal` plus the `compat_internal` fallback; `loadLiteRt`
 *    picks one from the browser's feature detection).
 *  - `public/litert/`       the bundled `.tflite` files. A file larger than
 *    Cloudflare's 25 MiB static-asset limit is split into parts, and the
 *    manifest lists the parts so the worker can reassemble it.
 *
 * `public/litert/manifest.json` is the inventory the app trusts: it is generated
 * from the files actually present, never hand-edited. The script is idempotent:
 * unchanged bytes are not rewritten.
 *
 * Three sources, in order:
 *  - `LITERT_ASSET_DIR` (default `/tmp/litert-all`) holding freshly exported
 *    `.tflite` files, which are copied and split here;
 *  - else the `.tflite` files already staged in `public/litert`, which is how a
 *    checkout that ran `pnpm assets:fetch` (release artifacts) gets its
 *    manifest rebuilt without the Python exporter;
 *  - else an empty inventory, which the app renders as "not in this build".
 *
 * Env: `LITERT_ASSET_DIR` overrides the export directory,
 * `LITERT_MAX_PART_BYTES` the split size.
 */
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { litertFileOf, lockedLitertParts as lockedPartsOf } from './asset-rules.mjs';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const publicDir = path.join(root, 'public/litert');
const wasmDir = path.join(publicDir, 'wasm');
const sourceDir = path.resolve(process.env.LITERT_ASSET_DIR ?? '/tmp/litert-all');
const coreWasmDir = path.join(root, 'node_modules/@litertjs/core/wasm');
const manifestFile = path.join(publicDir, 'manifest.json');
/** Cloudflare rejects a static asset over 25 MiB; leave headroom per part. */
const MAX_PART_BYTES = Number(process.env.LITERT_MAX_PART_BYTES ?? 20 * 1024 * 1024);
const DEFAULT_INPUT_SIZE = 640;
const FORMAT = 'litert-manifest/1';

function fail(message) {
  console.error(`[litert] ${message}`);
  process.exit(1);
}

if (!Number.isInteger(MAX_PART_BYTES) || MAX_PART_BYTES <= 0 || MAX_PART_BYTES > 25 * 1024 * 1024) {
  fail(
    `LITERT_MAX_PART_BYTES must be an integer between 1 and 26214400 (25 MiB); got ${process.env.LITERT_MAX_PART_BYTES}`,
  );
}

/**
 * The published file names, grouped by graph id: `yolo11n.tflite` and its
 * `part-NN` slices. Comparing names (not just ids) is what catches a re-split or
 * a stale part before it is concatenated into a corrupt graph.
 */
async function lockedLitertParts() {
  const lock = await readFile(path.join(root, 'assets.lock.json'), 'utf8')
    .then((raw) => JSON.parse(raw))
    .catch(() => null);
  return lockedPartsOf(lock);
}

/** `loadLiteRt(directory)` can pick either variant; serve both js and wasm. */
const WASM_VARIANTS = ['internal', 'compat_internal'];

/** Task suffix → head. Ids without a suffix are COCO detectors. */
const TASK_SUFFIXES = [
  ['-pose', 'pose'],
  ['-obb', 'obb'],
  ['-seg', 'seg'],
  ['-cls', 'cls'],
  ['-sem', 'sem'],
  ['-depth', 'depth'],
];

function taskForId(id) {
  for (const [suffix, task] of TASK_SUFFIXES) {
    if (id.endsWith(suffix)) return task;
  }
  return 'detect';
}

/**
 * Read the input and output tensor shapes from a `.tflite` flatbuffer.
 *
 * The manifest must describe the graph on disk, not the id convention: a
 * misnamed file or a re-export at another size must fail here rather than in
 * the browser, where the runtime only sees an opaque byte array.
 */
function readTfliteLayout(bytes) {
  if (new TextDecoder().decode(bytes.subarray(4, 8)) !== 'TFL3') {
    throw new Error('missing the TFL3 file identifier');
  }
  const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u16 = (position) => data.getUint16(position, true);
  const u32 = (position) => data.getUint32(position, true);
  const i32 = (position) => data.getInt32(position, true);
  const table = (position) => {
    const vtable = position - i32(position);
    return { pos: position, vtable, vtableSize: u16(vtable) };
  };
  const field = (entry, id) => {
    const slot = 4 + id * 2;
    if (slot >= entry.vtableSize) return null;
    const offset = u16(entry.vtable + slot);
    return offset === 0 ? null : entry.pos + offset;
  };
  const vectorStart = (entry, id) => {
    const offset = field(entry, id);
    return offset === null ? 0 : offset + u32(offset);
  };
  const ints = (entry, id) => {
    const start = vectorStart(entry, id);
    const count = start === 0 ? 0 : u32(start);
    return Array.from({ length: count }, (_, index) => i32(start + 4 + index * 4));
  };
  const tables = (entry, id) => {
    const start = vectorStart(entry, id);
    const count = start === 0 ? 0 : u32(start);
    return Array.from({ length: count }, (_, index) => {
      const item = start + 4 + index * 4;
      return table(item + u32(item));
    });
  };

  const model = table(u32(0));
  const subgraph = tables(model, 2)[0];
  if (!subgraph) throw new Error('the flatbuffer has no subgraph');
  const tensors = tables(subgraph, 0);
  const inputs = ints(subgraph, 1);
  const outputs = ints(subgraph, 2);
  const shapeOf = (index) => {
    const tensor = tensors[index];
    if (!tensor) throw new Error(`the flatbuffer references missing tensor ${index}`);
    return ints(tensor, 0);
  };
  return { input: shapeOf(inputs[0]), outputs: outputs.map(shapeOf) };
}

/** Input side length, accepting NHWC `[1,S,S,3]` and NCHW `[1,3,S,S]`. */
function inputSizeOf(layout) {
  const [batch, a, b, c] = layout.input;
  if (layout.input.length !== 4 || batch !== 1) {
    throw new Error(`unsupported input [${layout.input.join(', ')}]`);
  }
  let size;
  if (c === 3) size = a === b ? a : null;
  else if (a === 3) size = b === c ? b : null;
  else size = null;
  if (!size || !Number.isInteger(size) || size <= 0) {
    throw new Error(`unsupported input [${layout.input.join(', ')}]; expected a square RGB tensor`);
  }
  return size;
}

/** Reject a graph whose output does not match the task its id claims. */
function validateTaskLayout(id, task, layout) {
  const output = layout.outputs[0] ?? [];
  const channels = output[1] ?? 0;
  const ok =
    task === 'detect'
      ? output.length === 3 && channels > 5
      : task === 'pose'
        ? output.length === 3 && channels === 56
        : task === 'obb'
          ? output.length === 3 && channels === 20
          : task === 'seg'
            ? layout.outputs.length >= 2 && output.length === 3 && (layout.outputs[1]?.length ?? 0) === 4
            : task === 'cls'
              ? output.length === 2 && channels > 1
              : task === 'sem'
                ? output.length === 4 && channels > 1
                : task === 'depth'
                  ? output.length === 4 && channels === 1
                  : false;
  if (!ok) {
    throw new Error(
      `${id} is labelled ${task} but emits [${layout.outputs.map((dims) => `[${dims.join(', ')}]`).join(', ')}]`,
    );
  }
  return channels;
}

/** Published class count for the tasks where the worker needs it. */
function classCountOf(task, channels) {
  if (task === 'sem') return channels;
  if (task === 'cls') return channels;
  if (task === 'depth') return 1;
  if (task === 'detect') return channels - 4;
  if (task === 'obb') return channels - 5;
  if (task === 'seg') return channels - 4 - 32;
  return null;
}

async function fileSize(file) {
  try {
    return (await stat(file)).size;
  } catch {
    return null;
  }
}

/** Write `content` only when it differs, so a repeated run touches nothing. */
async function writeIfChanged(target, content) {
  const previous = await readFile(target, 'utf8').catch(() => null);
  if (previous === content) return false;
  await writeFile(target, content);
  return true;
}

async function fileSha256(file) {
  return createHash('sha256')
    .update(await readFile(file))
    .digest('hex');
}

async function stageWasm() {
  await mkdir(wasmDir, { recursive: true });
  let copied = 0;
  for (const variant of WASM_VARIANTS) {
    for (const extension of ['js', 'wasm']) {
      const name = `litert_wasm_${variant}.${extension}`;
      const source = path.join(coreWasmDir, name);
      const target = path.join(wasmDir, name);
      const sourceSize = await fileSize(source);
      if (sourceSize === null) {
        throw new Error(`[litert] missing runtime file in @litertjs/core: ${path.relative(root, source)}`);
      }
      if ((await fileSize(target)) === sourceSize && (await fileSha256(target)) === (await fileSha256(source))) {
        continue;
      }
      await copyFile(source, target);
      copied++;
    }
  }
  return { copied, total: WASM_VARIANTS.length * 2 };
}

/** Split a `.tflite` into `file.part-NN` chunks no larger than the deploy limit. */
async function splitModel(source, target) {
  const buffer = await readFile(source);
  const parts = [];
  for (let offset = 0, index = 0; offset < buffer.byteLength; offset += MAX_PART_BYTES, index++) {
    const name = `${path.basename(target)}.part-${String(index).padStart(2, '0')}`;
    const part = buffer.subarray(offset, Math.min(offset + MAX_PART_BYTES, buffer.byteLength));
    const partPath = path.join(publicDir, name);
    // Compare the bytes, not the size: a same-size re-export must overwrite the
    // stale part or the manifest digest would describe bytes that are not on
    // disk, and the worker's per-model integrity check would reject it.
    const previous = await readFile(partPath).catch(() => null);
    if (!previous?.equals(part)) await writeFile(partPath, part);
    parts.push(name);
  }
  // The unsplit file would be rejected at deploy time; drop a stale copy.
  await rm(target, { force: true });
  return parts;
}

/**
 * Rebuild the manifest from the artifacts already staged in `public/litert`.
 * This is the path a fresh checkout takes after `pnpm assets:fetch` restored the
 * published release files: the bytes are on disk, only the inventory is derived.
 */
async function stageFromPublished() {
  const names = await readdir(publicDir).catch(() => []);
  const locked = await lockedLitertParts();
  const groups = new Map();
  for (const name of names.sort()) {
    const parsed = litertFileOf(name);
    if (!parsed) continue;
    const parts = groups.get(parsed.id) ?? [];
    parts.push(name);
    groups.set(parsed.id, parts);
  }
  if (groups.size === 0) {
    console.warn(
      `[litert] no exported graphs at ${sourceDir} and nothing staged in public/litert. ` +
        'Run scripts/export-tflite.py or `pnpm assets:fetch`; the app will report the missing assets instead of loading a preset.',
    );
    const changed = await writeIfChanged(
      manifestFile,
      `${JSON.stringify({ format: FORMAT, inputSize: DEFAULT_INPUT_SIZE, models: [] }, null, 2)}\n`,
    );
    return { count: 0, bytes: 0, split: 0, written: changed ? 1 : 0 };
  }
  const entries = [];
  for (const [id, parts] of groups) {
    // The lock is the contract. Any extra, missing or renamed part means this
    // tree was split differently (or a stale part survived a re-release), and
    // concatenating it would produce a graph no lock verified. Fail instead.
    const lockedNames = locked.get(id);
    const staged = new Set(parts);
    const matchesLock =
      lockedNames !== undefined &&
      lockedNames.size === staged.size &&
      [...staged].every((name) => lockedNames.has(name));
    if (!matchesLock) {
      fail(
        `public/litert/${id} holds ${[...staged].sort().join(', ')} but assets.lock.json pins ` +
          `${lockedNames ? [...lockedNames].sort().join(', ') : 'nothing for this id'}. ` +
          'Delete the stale files or run `pnpm assets:fetch --force`, then retry.',
      );
    }
    const selected = [...staged].sort();
    const buffers = [];
    const digest = createHash('sha256');
    let bytes = 0;
    for (const part of selected) {
      const partBytes = await readFile(path.join(publicDir, part));
      buffers.push(partBytes);
      digest.update(partBytes);
      bytes += partBytes.byteLength;
    }
    const task = taskForId(id);
    let layout;
    try {
      layout = readTfliteLayout(Buffer.concat(buffers));
    } catch (error) {
      fail(`${id}: cannot read the TFLite header (${error instanceof Error ? error.message : error})`);
    }
    const channels = validateTaskLayout(id, task, layout);
    const classes = classCountOf(task, channels);
    entries.push({
      id,
      file: `${id}.tflite`,
      task,
      inputSize: inputSizeOf(layout),
      ...(classes !== null ? { classes } : {}),
      bytes,
      sha256: digest.digest('hex'),
      parts: selected,
    });
  }
  entries.sort((left, right) => left.id.localeCompare(right.id));

  // Publish only the names this manifest references. Without this, a stale
  // part (or the unsplit copy of a split graph) survives a re-run and the next
  // `stageFromPublished` would list it again.
  const expected = new Set(entries.flatMap((entry) => entry.parts));
  for (const name of names) {
    if (name === 'wasm' || name === 'manifest.json') continue;
    if (!expected.has(name)) await rm(path.join(publicDir, name), { force: true, recursive: true });
  }
  const changed = await writeIfChanged(
    manifestFile,
    `${JSON.stringify({ format: FORMAT, inputSize: DEFAULT_INPUT_SIZE, models: entries }, null, 2)}\n`,
  );
  return {
    count: entries.length,
    bytes: entries.reduce((sum, entry) => sum + entry.bytes, 0),
    split: entries.filter((entry) => entry.parts.length > 1).length,
    written: changed ? 1 : 0,
  };
}

async function stageModels() {
  const entries = [];
  const sourceInfo = await stat(sourceDir).catch(() => null);
  if (!sourceInfo?.isDirectory()) return stageFromPublished();

  const names = (await readdir(sourceDir)).filter((name) => name.endsWith('.tflite')).sort();
  if (names.length === 0) {
    // A stale empty export directory must not block a checkout that already has
    // published graphs staged; rebuilding from what is present is lossless.
    console.warn(`[litert] ${sourceDir} holds no .tflite files; using the graphs already staged in public/litert.`);
    return stageFromPublished();
  }
  // The orphan cleanup below deletes every staged graph this export did not
  // rebuild, so a partial export must fail instead of silently dropping the
  // other models from the manifest.
  const lockedIds = new Set((await lockedLitertParts()).keys());
  const exportedIds = new Set(names.map((name) => name.slice(0, -'.tflite'.length)));
  const missing = [...lockedIds].filter((id) => !exportedIds.has(id)).sort();
  if (missing.length > 0) {
    fail(
      `${sourceDir} is missing ${missing.length} locked graph(s): ${missing.join(', ')}. ` +
        `Refusing to replace ${lockedIds.size} staged graph(s) with ${names.length}; export every model or remove the lock entry deliberately.`,
    );
  }
  let written = 0;
  let split = 0;
  const expected = new Set();
  for (const name of names) {
    const source = path.join(sourceDir, name);
    const target = path.join(publicDir, name);
    const id = name.slice(0, -'.tflite'.length);
    const sourceBytes = await readFile(source);
    const bytes = sourceBytes.byteLength;
    const sha256 = createHash('sha256').update(sourceBytes).digest('hex');
    const task = taskForId(id);
    let layout;
    try {
      layout = readTfliteLayout(sourceBytes);
    } catch (error) {
      fail(`${id}: cannot read the TFLite header (${error instanceof Error ? error.message : error})`);
    }
    const channels = validateTaskLayout(id, task, layout);
    const classes = classCountOf(task, channels);
    const parts = bytes > MAX_PART_BYTES ? await splitModel(source, target) : [name];
    if (bytes > MAX_PART_BYTES) {
      split++;
    } else {
      // A same-size re-export must replace the stale bytes, or the manifest
      // digest (taken from the source export) would not describe the file on
      // disk and the worker would reject every load of that model.
      const previous = await readFile(target).catch(() => null);
      if (!previous?.equals(sourceBytes)) {
        await writeFile(target, sourceBytes);
        written++;
      }
    }
    for (const part of parts) expected.add(part);
    entries.push({
      id,
      file: name,
      task,
      inputSize: inputSizeOf(layout),
      ...(classes !== null ? { classes } : {}),
      bytes,
      sha256,
      parts,
    });
  }

  // A model that is no longer exported must not leave orphaned data on disk.
  for (const name of await readdir(publicDir)) {
    if (name === 'wasm' || name === 'manifest.json') continue;
    if (!expected.has(name)) await rm(path.join(publicDir, name), { force: true, recursive: true });
  }

  entries.sort((left, right) => left.id.localeCompare(right.id));
  const manifest = {
    format: FORMAT,
    inputSize: DEFAULT_INPUT_SIZE,
    models: entries,
  };
  const changed = await writeIfChanged(manifestFile, `${JSON.stringify(manifest, null, 2)}\n`);
  return {
    count: entries.length,
    bytes: entries.reduce((sum, entry) => sum + entry.bytes, 0),
    split,
    written: written + (changed ? 1 : 0),
  };
}

await mkdir(publicDir, { recursive: true });
const wasm = await stageWasm();
const models = await stageModels();
const mib = (bytes) => `${(bytes / 1024 / 1024).toFixed(1)} MiB`;
if (models) {
  console.log(
    `[litert] ${models.count} model(s), ${mib(models.bytes)}, ${models.split} split into ${mib(MAX_PART_BYTES)} parts; ${wasm.copied} runtime file(s) staged`,
  );
  if (models.written > 0) console.log(`[litert] wrote ${models.written} changed file(s) into public/litert`);
}
