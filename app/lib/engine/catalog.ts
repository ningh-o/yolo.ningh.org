/**
 * Typed access to the generated engine graph assets in `public/engine/`.
 *
 * The manifest is imported statically, so the prerenderer and the browser read
 * the same build-time inventory and no fetch happens during render. It is the
 * app-side copy (`manifest.generated.json`, written by `pnpm prepare:engine`
 * alongside the served `public/engine/manifest.json`) because Vite refuses
 * `import` statements that reach into `public/`. The
 * weight-part filenames follow the exporter convention (`<id>.bin` for a single
 * part, `<id>.bin.part-NN` when split); `scripts/check-engine-assets.mjs` and
 * the catalog test keep that convention and the files in sync.
 */

import type { EngineGraph, EngineManifest, EngineModelManifestEntry, EngineTask } from './core/types';
import manifestFile from './manifest.generated.json';

/** Directory holding `<modelId>.json` and its weight parts, relative to the site base. */
export const ENGINE_BASE_PATH = `${import.meta.env.BASE_URL}engine/`;

export interface EngineModelInfo {
  readonly modelId: string;
  readonly family: EngineGraph['family'];
  readonly size: EngineGraph['size'];
  readonly label: string;
  readonly numClasses: number;
  readonly inputSize: number;
  readonly graphBytes: number;
  readonly weightBytes: number;
  /** Number of weight parts; every part must be downloaded. */
  readonly weightParts: number;
  /** SHA-256 of the concatenated weight blob, as written by the exporter. */
  readonly weightsSha256: string;
  /** Annotation task; detection when omitted. */
  readonly task: EngineTask;
  /**
   * Class names in graph order. The inference adapter needs exactly
   * `numClasses` of them, but a task graph is not COCO: `-cls` carries 1000
   * ImageNet names and `-obb` 15 DOTA names.
   */
  readonly labels?: readonly string[];
  /** Graph JSON URL, e.g. `/engine/yolov8n.json`. */
  readonly graphUrl: string;
  /** Weight part URLs; all of them are required and must be concatenated in order. */
  readonly weightUrls: readonly string[];
}

const FAMILIES: readonly EngineGraph['family'][] = ['v5u', 'v8', 'v11', 'v26'];
const SIZES: readonly EngineGraph['size'][] = ['n', 's', 'm', 'l', 'x'];

/** Manifest entry whose digest the exporter always writes. */
export type EngineModelEntry = EngineModelManifestEntry & { sha256: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isFamily(value: unknown): value is EngineGraph['family'] {
  return typeof value === 'string' && (FAMILIES as readonly string[]).includes(value);
}

function isSize(value: unknown): value is EngineGraph['size'] {
  return typeof value === 'string' && (SIZES as readonly string[]).includes(value);
}

function requirePositiveInt(value: unknown, context: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value <= 0) {
    throw new Error(`${context} must be a positive integer`);
  }
  return value;
}

const TASKS: readonly EngineTask[] = ['detect', 'pose', 'segment', 'obb', 'classify', 'semantic', 'depth'];

function isTask(value: unknown): value is EngineTask {
  return typeof value === 'string' && (TASKS as readonly string[]).includes(value);
}

/** `-pose`, `-obb`, ... suffix a task graph carries in its id. */
export function engineTaskOf(modelId: string): EngineTask {
  if (modelId.endsWith('-pose')) return 'pose';
  if (modelId.endsWith('-obb')) return 'obb';
  if (modelId.endsWith('-seg')) return 'segment';
  if (modelId.endsWith('-cls')) return 'classify';
  if (modelId.endsWith('-sem')) return 'semantic';
  if (modelId.endsWith('-depth')) return 'depth';
  return 'detect';
}

function parseEntry(value: unknown, index: number): EngineModelEntry {
  if (!isRecord(value)) throw new Error(`engine manifest: entry ${index} is not an object`);
  const modelId = value.modelId;
  if (typeof modelId !== 'string' || modelId.length === 0) {
    throw new Error(`engine manifest: entry ${index} has no modelId`);
  }
  const { family, size, sha256 } = value;
  if (!isFamily(family)) throw new Error(`engine manifest: ${modelId} has family ${String(family)}`);
  if (!isSize(size)) throw new Error(`engine manifest: ${modelId} has size ${String(size)}`);
  if (typeof sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(sha256)) {
    throw new Error(`engine manifest: ${modelId} has an invalid sha256`);
  }
  const numClasses = requirePositiveInt(value.numClasses, `engine manifest: ${modelId} numClasses`);
  const task = value.task === undefined ? undefined : value.task;
  if (task !== undefined && !isTask(task)) {
    throw new Error(`engine manifest: ${modelId} has task ${String(task)}`);
  }
  const labels = value.labels === undefined ? undefined : value.labels;
  if (labels !== undefined) {
    if (!Array.isArray(labels) || labels.some((label) => typeof label !== 'string' || label.length === 0)) {
      throw new Error(`engine manifest: ${modelId} labels must be non-empty strings`);
    }
    if (labels.length !== numClasses) {
      throw new Error(`engine manifest: ${modelId} has ${labels.length} labels for ${numClasses} classes`);
    }
  }
  if (task !== undefined && task !== 'detect' && labels === undefined) {
    throw new Error(`engine manifest: ${modelId} is a ${task} graph without labels`);
  }
  return {
    modelId,
    family,
    size,
    numClasses,
    inputSize: requirePositiveInt(value.inputSize, `engine manifest: ${modelId} inputSize`),
    graphBytes: requirePositiveInt(value.graphBytes, `engine manifest: ${modelId} graphBytes`),
    weightBytes: requirePositiveInt(value.weightBytes, `engine manifest: ${modelId} weightBytes`),
    weightParts: requirePositiveInt(value.weightParts, `engine manifest: ${modelId} weightParts`),
    sha256,
    ...(task === undefined ? {} : { task }),
    ...(labels === undefined ? {} : { labels: labels as string[] }),
  };
}

function parseManifest(value: unknown): { format: 'yolo-engine-manifest/1'; models: EngineModelEntry[] } {
  if (!isRecord(value)) throw new Error('engine manifest: not an object');
  if (value.format !== 'yolo-engine-manifest/1') {
    throw new Error(`engine manifest: unexpected format ${String(value.format)}`);
  }
  if (!Array.isArray(value.models)) throw new Error('engine manifest: models is not an array');
  const seen = new Set<string>();
  const models = value.models.map((entry, index) => {
    const parsed = parseEntry(entry, index);
    if (seen.has(parsed.modelId)) throw new Error(`engine manifest: ${parsed.modelId} is listed twice`);
    seen.add(parsed.modelId);
    return parsed;
  });
  return { format: 'yolo-engine-manifest/1', models };
}

const manifest = parseManifest(manifestFile);

export const ENGINE_MANIFEST: EngineManifest = manifest;

export function engineModelLabel(family: EngineGraph['family'], size: EngineGraph['size']): string {
  switch (family) {
    case 'v5u':
      return `YOLOv5${size}u`;
    case 'v8':
      return `YOLOv8${size}`;
    case 'v11':
      return `YOLO11${size}`;
    case 'v26':
      return `YOLO26${size}`;
  }
}

/** Weight part filenames as staged by `scripts/prepare-engine-assets.ts`. */
export function engineWeightPartNames(modelId: string, weightParts: number): string[] {
  if (weightParts === 1) return [`${modelId}.bin`];
  return Array.from({ length: weightParts }, (_, index) => `${modelId}.bin.part-${String(index).padStart(2, '0')}`);
}

/** Full picker label: the family/size name plus a task suffix for task graphs. */
export function engineModelTitle(entry: Pick<EngineModelEntry, 'modelId' | 'family' | 'size'>): string {
  const task = engineTaskOf(entry.modelId);
  const base = engineModelLabel(entry.family, entry.size);
  return task === 'detect' ? base : `${base}-${entry.modelId.slice(entry.modelId.lastIndexOf('-') + 1)}`;
}

function toModelInfo(entry: EngineModelEntry): EngineModelInfo {
  return {
    modelId: entry.modelId,
    family: entry.family,
    size: entry.size,
    label: engineModelTitle(entry),
    task: entry.task ?? engineTaskOf(entry.modelId),
    ...(entry.labels === undefined ? {} : { labels: entry.labels }),
    numClasses: entry.numClasses,
    inputSize: entry.inputSize,
    graphBytes: entry.graphBytes,
    weightBytes: entry.weightBytes,
    weightParts: entry.weightParts,
    weightsSha256: entry.sha256,
    graphUrl: `${ENGINE_BASE_PATH}${entry.modelId}.json`,
    weightUrls: engineWeightPartNames(entry.modelId, entry.weightParts).map((name) => `${ENGINE_BASE_PATH}${name}`),
  };
}

/** Every bundled engine model, in manifest order. */
export const ENGINE_MODELS: readonly EngineModelInfo[] = manifest.models.map(toModelInfo);

export function getEngineModel(modelId: string): EngineModelInfo | undefined {
  return ENGINE_MODELS.find((model) => model.modelId === modelId);
}
