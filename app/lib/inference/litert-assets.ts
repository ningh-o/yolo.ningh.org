/**
 * The LiteRT asset contract.
 *
 * `scripts/prepare-litert.mjs` writes `public/litert/manifest.json` from the
 * `.tflite` files present in the build; this module is the only reader of that
 * manifest and the only place that turns a preset id into a URL, an accelerator
 * or an expected output layout. Everything here is pure (no fetch, no worker,
 * no WebGPU) so the contract is unit tested without a browser.
 *
 * Output layouts are measured from the official Ultralytics exports pinned in
 * this build and re-checked by `pnpm smoke:litert`; they are not copied from a
 * paper. A head keeps the raw anchor-free layout, so letterbox/decode/NMS stay
 * in `decoder.ts`.
 */

export type LitertTask = 'detect' | 'pose' | 'obb' | 'seg' | 'cls' | 'sem' | 'depth';

export const LITERT_TASKS: readonly LitertTask[] = ['detect', 'pose', 'obb', 'seg', 'cls', 'sem', 'depth'];

export const LITERT_MANIFEST_FORMAT = 'litert-manifest/1';

/** `loadLiteRt(directory)` picks one of these from the browser's SIMD support. */
export const LITERT_WASM_VARIANTS = ['internal', 'compat_internal'] as const;

/** Directory under the app base URL that holds the runtime and the graphs. */
export const LITERT_DIR = 'litert/';
export const LITERT_WASM_DIR = 'litert/wasm/';

export interface LitertAsset {
  /** Preset id, e.g. `yolo11n` or `yolo26n-depth`. */
  id: string;
  /** Logical file name, e.g. `yolo11n.tflite`. Also the declared byte source. */
  file: string;
  task: LitertTask;
  /** Published class count when the graph itself carries it (semantic, depth, cls). */
  classes?: number;
  inputSize: number;
  bytes: number;
  sha256: string;
  /** Files to fetch and concatenate; one entry unless the graph was split. */
  parts: string[];
}

export interface LitertManifest {
  format: string;
  inputSize: number;
  models: LitertAsset[];
}

/** Suffix → task, checked longest first so `-cls` cannot shadow another suffix. */
const TASK_SUFFIXES: ReadonlyArray<readonly [string, LitertTask]> = [
  ['-pose', 'pose'],
  ['-obb', 'obb'],
  ['-seg', 'seg'],
  ['-cls', 'cls'],
  ['-sem', 'sem'],
  ['-depth', 'depth'],
];

/** A detection head (`yolo11n`) or a task head (`yolo11n-pose`). */
export function taskForModelId(id: string): LitertTask {
  for (const [suffix, task] of TASK_SUFFIXES) {
    if (id.endsWith(suffix)) return task;
  }
  return 'detect';
}

/** Task heads run through the runtime but do not produce detections. */
export function isTaskHead(task: LitertTask): boolean {
  return task !== 'detect';
}

/** Does this id name a task head (`yolo11n-pose`) rather than a detector? */
export function isTaskModelId(id: string): boolean {
  return isTaskHead(taskForModelId(id));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readAsset(value: unknown): LitertAsset | null {
  if (!isRecord(value)) return null;
  const { id, file, task, classes, inputSize, bytes, sha256, parts } = value;
  if (typeof id !== 'string' || id.length === 0) return null;
  if (typeof file !== 'string' || file.length === 0) return null;
  if (typeof inputSize !== 'number' || !Number.isFinite(inputSize) || inputSize <= 0) return null;
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) return null;
  if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(sha256)) return null;
  if (!Array.isArray(parts) || parts.length === 0) return null;
  if (!parts.every((part) => typeof part === 'string' && part.length > 0)) return null;
  const resolvedTask =
    typeof task === 'string' && (LITERT_TASKS as readonly string[]).includes(task)
      ? (task as LitertTask)
      : taskForModelId(id);
  if (classes !== undefined && (typeof classes !== 'number' || !Number.isInteger(classes) || classes <= 0)) {
    return null;
  }
  return {
    id,
    file,
    task: resolvedTask,
    ...(classes === undefined ? {} : { classes }),
    inputSize,
    bytes,
    sha256,
    parts: parts as string[],
  };
}

/**
 * Validate the manifest a build actually shipped. A malformed manifest is the
 * same situation as a missing one: the caller shows the "asset not in this
 * build" state, so `null` is the whole error surface.
 */
export function parseLitertManifest(value: unknown): LitertManifest | null {
  if (!isRecord(value)) return null;
  if (value.format !== LITERT_MANIFEST_FORMAT) return null;
  if (typeof value.inputSize !== 'number' || !Number.isFinite(value.inputSize) || value.inputSize <= 0) return null;
  if (!Array.isArray(value.models)) return null;
  const models: LitertAsset[] = [];
  const seen = new Set<string>();
  for (const entry of value.models) {
    const asset = readAsset(entry);
    if (!asset) return null;
    if (seen.has(asset.id)) return null;
    seen.add(asset.id);
    models.push(asset);
  }
  return { format: value.format, inputSize: value.inputSize, models };
}

export function litertAsset(manifest: LitertManifest | null, id: string): LitertAsset | null {
  return manifest?.models.find((model) => model.id === id) ?? null;
}

export function litertIds(manifest: LitertManifest | null): Set<string> {
  return new Set(manifest?.models.map((model) => model.id) ?? []);
}

/** Absolute URLs for every part of an asset, in reassembly order. */
export function litertAssetUrls(asset: LitertAsset, baseUrl: string): string[] {
  const base = new URL(LITERT_DIR, baseUrl);
  return asset.parts.map((part) => new URL(part, base).toString());
}

/** Absolute runtime directory for `loadLiteRt`. */
export function litertWasmBase(baseUrl: string): string {
  return new URL(LITERT_WASM_DIR, baseUrl).toString();
}

/**
 * The accelerator to compile for. `webgpu` is only requested when the realm
 * exposes an adapter API; `preferred: 'wasm'` comes from the UI's backend
 * selector, and the worker never upgrades that on its own.
 */
export function chooseAccelerator(preferred: 'auto' | 'wasm', webgpu: boolean): 'webgpu' | 'wasm' {
  return preferred === 'wasm' || !webgpu ? 'wasm' : 'webgpu';
}

/**
 * What to report as the backend after compilation.
 *
 * LiteRT silently falls back to WASM when a graph cannot be fully delegated on
 * a browser without JSPI, so `backend` must describe the model that is actually
 * resident: it is only `webgpu` when the compiled model is fully accelerated.
 */
export function reportedBackend(requested: 'webgpu' | 'wasm', fullyAccelerated: boolean): 'webgpu' | 'wasm' {
  return requested === 'webgpu' && fullyAccelerated ? 'webgpu' : 'wasm';
}

/**
 * Run an attempt on the requested accelerator, retrying once on WASM when a
 * requested WebGPU session fails. Compilation, the warm-up runs and the first
 * real dispatch all go through this rule: a device that compiles but cannot
 * execute must not leave the worker pinned to it. A WASM failure is final.
 */
export async function withWasmFallback<T>(
  requested: 'webgpu' | 'wasm',
  attempt: (accelerator: 'webgpu' | 'wasm') => Promise<T>,
): Promise<{ value: T; accelerator: 'webgpu' | 'wasm' }> {
  try {
    return { value: await attempt(requested), accelerator: requested };
  } catch (error) {
    if (requested === 'wasm') throw error;
    return { value: await attempt('wasm'), accelerator: 'wasm' };
  }
}

/** Anchor-free head widths of the COCO task exports in this build. */
export const POSE_CHANNELS = 4 + 1 + 17 * 3;
export const OBB_CHANNELS = 4 + 1 + 15;
export const SEG_MASK_CHANNELS = 32;
export const CLS_CLASSES = 1000;
/** YOLO strides whose grids make up the anchor axis at the export size. */
export const HEAD_STRIDES = [8, 16, 32] as const;

export function headAnchors(inputSize: number): number {
  return HEAD_STRIDES.reduce((sum, stride) => sum + (inputSize / stride) ** 2, 0);
}

export type LitertOutputSpec =
  | { kind: 'head'; channels: number; anchors: number }
  | { kind: 'classes'; classes: number }
  | { kind: 'mask'; channels: number | null; size: number };

/**
 * The output tensors a task's exported graph must produce. A `null` channel
 * count means the head width depends on the model's own class list, which the
 * manifest does not carry; the spatial grid and rank are still asserted.
 */
export function expectedOutputLayout(
  task: LitertTask,
  options: { inputSize: number; labelCount: number },
): LitertOutputSpec[] {
  const anchors = headAnchors(options.inputSize);
  const classes = options.labelCount;
  switch (task) {
    case 'detect':
      return [{ kind: 'head', channels: 4 + classes, anchors }];
    case 'pose':
      return [{ kind: 'head', channels: POSE_CHANNELS, anchors }];
    case 'obb':
      return [{ kind: 'head', channels: OBB_CHANNELS, anchors }];
    case 'seg':
      return [
        { kind: 'head', channels: 4 + classes + SEG_MASK_CHANNELS, anchors },
        { kind: 'mask', channels: SEG_MASK_CHANNELS, size: options.inputSize / 4 },
      ];
    case 'cls':
      return [{ kind: 'classes', classes: CLS_CLASSES }];
    case 'sem':
      return [{ kind: 'mask', channels: options.labelCount, size: options.inputSize }];
    case 'depth':
      return [{ kind: 'mask', channels: 1, size: options.inputSize }];
  }
}

/** Does a reported tensor shape match one expected spec? */
export function outputMatches(spec: LitertOutputSpec, dims: readonly number[]): boolean {
  if (dims[0] !== 1) return false;
  switch (spec.kind) {
    case 'head':
      return dims.length === 3 && dims[1] === spec.channels && dims[2] === spec.anchors;
    case 'classes':
      return dims.length === 2 && dims[1] === spec.classes;
    case 'mask':
      return (
        dims.length === 4 &&
        dims[2] === spec.size &&
        dims[3] === spec.size &&
        (spec.channels === null || dims[1] === spec.channels)
      );
  }
}

/** Compact `[1, 84, 8400]` rendering used by the UI and the smoke report. */
export function formatShape(dims: readonly number[]): string {
  return `[${dims.join(', ')}]`;
}
