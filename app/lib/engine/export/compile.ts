/**
 * Compile a model this browser owns into the `.tflite` artifact the inference
 * worker runs.
 *
 * An uploaded official-architecture `.pt` is turned into an engine graph by
 * `importPtCheckpoint` (bundled templates + the checkpoint's own tensors), then
 * goes through `compileGraphToTflite` and lands in `yolo-engine` as a
 * `CompiledModelMeta` plus the artifact bytes, so a reload can run the model
 * again without re-converting anything.
 *
 * The export is synchronous and can take a second or two for a 600-node graph;
 * the caller renders the reported phase instead of freezing a progress bar at
 * the last step.
 */

import { sha256Hex } from '@/lib/hash';
import { COCO_CLASSES } from '@/lib/inference/coco';
import { getEngineModel } from '../catalog';
import type { EngineGraph } from '../core/types';
import { importPtCheckpoint } from '../import/pt';
import { createCompiledModel, getCompiledModel, getCompiledModelBytes, listCompiledModels } from '../store';
import { type CompiledModelMeta, compiledModelMeta, compileGraphToTflite } from './local-model';

/** Which step the compile is on, so the UI can say what is happening. */
export type CompilePhase = 'import' | 'export' | 'store';

export interface CompileProgress {
  phase: CompilePhase;
  /** Fraction of the current download, when the phase is a download. */
  loaded: number;
  total: number;
}

export interface CompileOptions {
  onProgress?: (progress: CompileProgress) => void;
}

export interface CompilePtResult {
  meta: CompiledModelMeta;
  /** True when an identical source was already compiled and nothing was stored. */
  reused: boolean;
}

/** The stored artifact compiled from the same `.pt` bytes, if any. */
export function findCompiledModelBySource(
  models: readonly CompiledModelMeta[],
  sourceSha256: string,
): CompiledModelMeta | undefined {
  return models.find((model) => model.sourceSha256 === sourceSha256);
}

/** A storage quota failure from IndexedDB, under any of the browsers' names. */
export function isQuotaFailure(error: unknown): boolean {
  if (typeof error !== 'object' || error === null) return false;
  const name = (error as { name?: unknown }).name;
  return name === 'QuotaExceededError' || name === 'UnknownError';
}

/** Export `graph`+`weights`, cache the artifact and return its metadata. */
async function storeCompiledArtifact(
  graph: EngineGraph,
  weights: ArrayBuffer,
  options: {
    name: string;
    sourceName: string;
    source: CompiledModelMeta['source'];
    labels: readonly string[];
    sourceSha256: string;
  },
  onProgress?: (progress: CompileProgress) => void,
): Promise<CompiledModelMeta> {
  onProgress?.({ phase: 'export', loaded: 0, total: graph.weightBytes });
  // Let the "Creating the LiteRT model" phase paint before the synchronous
  // export blocks the main thread.
  await new Promise((resolve) => setTimeout(resolve, 0));
  const artifact = compileGraphToTflite(graph, weights);
  const meta = compiledModelMeta(graph, artifact, options);
  onProgress?.({ phase: 'store', loaded: artifact.byteLength, total: artifact.byteLength });
  // `exportTfliteModel` already returns its own slice; only copy when the view
  // does not own an exact-length buffer, so a large artifact is not duplicated.
  const buffer =
    artifact.buffer instanceof ArrayBuffer &&
    artifact.byteOffset === 0 &&
    artifact.byteLength === artifact.buffer.byteLength
      ? artifact.buffer
      : Uint8Array.from(artifact).buffer;
  try {
    await createCompiledModel(meta, buffer);
  } catch (error) {
    if (isQuotaFailure(error)) {
      throw new Error(
        'Not enough storage in this browser for this compiled model. Delete a compiled model in Your models or choose a smaller checkpoint.',
      );
    }
    throw error;
  }
  return meta;
}

/**
 * Class names for an uploaded checkpoint. A `.pt`'s own `names` field is not
 * reliable for every release (some carry a single stray entry), so the bundled
 * model's list wins, then COCO for an 80-class graph, then generated names.
 * The count always equals the graph's class count — the exporter and the
 * detector both require it.
 */
function labelsForPt(templateId: string, numClasses: number, fromCheckpoint: string[] | undefined): string[] {
  const catalogued = getEngineModel(templateId)?.labels;
  if (catalogued && catalogued.length === numClasses) return [...catalogued];
  if (fromCheckpoint && fromCheckpoint.length === numClasses) return [...fromCheckpoint];
  if (numClasses === COCO_CLASSES.length) return COCO_CLASSES.slice();
  return Array.from({ length: numClasses }, (_, index) => `class_${index}`);
}

/**
 * Compile an uploaded official `.pt` checkpoint. The importer rejects
 * architectures without a bundled template, so a custom module fails here with
 * its own message instead of producing a graph the exporter cannot map.
 */
export async function compilePtModel(
  buffer: ArrayBuffer,
  fileName: string,
  options: CompileOptions = {},
): Promise<CompilePtResult> {
  const onProgress = options.onProgress;
  onProgress?.({ phase: 'import', loaded: 0, total: buffer.byteLength });
  const sourceSha256 = await sha256Hex(buffer);
  // The same checkpoint compiled twice must not cost a second full artifact.
  // A stored record whose bytes are missing or short is not reusable: compiling
  // fresh is the only way out of the "compile it again" loop.
  const existing = findCompiledModelBySource(await listCompiledModels(), sourceSha256);
  if (existing) {
    const stored = await getCompiledModelBytes(existing.id);
    if (stored && existing.bytes > 0 && stored.byteLength === existing.bytes) return { meta: existing, reused: true };
  }

  const imported = await importPtCheckpoint(buffer, fileName);
  const name = fileName.replace(/\.(pt|pth|ckpt)$/i, '');
  const labels = labelsForPt(imported.info.templateId, imported.info.numClasses, imported.info.labels);
  // The packed weights and the graph are all the export needs; release the
  // fp32 checkpoint tensors first so a large compile does not hold ~2× them.
  imported.info.stateDict.clear();
  const meta = await storeCompiledArtifact(
    imported.graph,
    imported.weights,
    {
      name,
      sourceName: fileName,
      source: 'pt',
      labels,
      sourceSha256,
    },
    onProgress,
  );
  return { meta, reused: false };
}

/** The artifact bytes for the inference worker, or a clear error. */
export async function compiledModelBytes(id: string): Promise<ArrayBuffer> {
  const meta = await getCompiledModel(id);
  if (!meta) throw new Error('That compiled model is no longer stored in this browser.');
  const bytes = await getCompiledModelBytes(id);
  if (!bytes || bytes.byteLength === 0) {
    throw new Error('The compiled LiteRT bytes for this model are missing. Compile it again.');
  }
  if (bytes.byteLength !== meta.bytes) {
    throw new Error(`The stored LiteRT bytes for this model are ${bytes.byteLength}/${meta.bytes}; compile it again.`);
  }
  return bytes;
}
