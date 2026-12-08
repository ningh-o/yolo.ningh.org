/**
 * Engine graph → LiteRT artifact, for the models *this browser* produces.
 *
 * The `.pt` importer ends up with an official architecture graph plus a weight
 * blob. LiteRT cannot read either, so the pair is converted with
 * `exportTfliteModel` and cached in IndexedDB; the inference worker then loads
 * the artifact exactly like a bundled preset.
 *
 * This module is the pure half: metadata, validation and the byte merge. It has
 * no fetch, no IndexedDB and no worker, so the conversion contract is unit
 * tested without a browser (`compile.ts` owns the orchestration).
 */

import type { LitertTask } from '@/lib/inference/litert-assets';
import type { DecoderKind } from '@/lib/types';
import { uid } from '@/lib/vision';
import type { EngineGraph, EngineTask } from '../core/types';
import { exportTfliteModel } from './tflite';

/** Where a compiled artifact came from: an uploaded official `.pt`. */
export type CompiledModelSource = 'pt';

/**
 * One cached `.tflite` artifact. Everything the inference worker needs to load
 * it (labels, task, input size, decoder) travels with the bytes; nothing about
 * a local model is inferred from a file name.
 */
export interface CompiledModelMeta {
  id: string;
  name: string;
  sourceName: string;
  source: CompiledModelSource;
  /** Engine graph model id the artifact was exported from. */
  modelId: string;
  labels: string[];
  task: LitertTask;
  inputSize: number;
  decoder: Exclude<DecoderKind, 'auto'>;
  /** `.tflite` byte length. */
  bytes: number;
  createdAt: number;
  /** SHA-256 of the source `.pt` bytes, so re-uploads can reuse the artifact. */
  sourceSha256?: string;
}

const LITERT_TASK_BY_ENGINE_TASK: Record<EngineTask, LitertTask> = {
  detect: 'detect',
  pose: 'pose',
  segment: 'seg',
  obb: 'obb',
  classify: 'cls',
  semantic: 'sem',
  depth: 'depth',
};

/** The head the compiled artifact carries, as the worker's task vocabulary. */
export function litertTaskForGraph(graph: EngineGraph): LitertTask {
  return LITERT_TASK_BY_ENGINE_TASK[graph.task ?? 'detect'];
}

/**
 * The decoder the detection path uses on a compiled artifact's output. Task
 * heads never reach the decoder, but the postprocessor still needs a value.
 */
export function decoderForGraph(graph: EngineGraph): Exclude<DecoderKind, 'auto'> {
  return graph.outputLayout === 'end2end' ? 'end2end' : 'yolov8';
}

/** Export the graph and its checkpoint weights as LiteRT bytes. */
export function compileGraphToTflite(graph: EngineGraph, weights: ArrayBuffer): Uint8Array {
  const { bytes } = exportTfliteModel({ graph, weights });
  if (bytes.byteLength === 0) throw new Error('The exporter produced an empty model.');
  return bytes;
}

export interface CompileLocalModelOptions {
  name: string;
  sourceName: string;
  source: CompiledModelSource;
  labels: readonly string[];
  id?: string;
  createdAt?: number;
  sourceSha256?: string;
}

/** Metadata for a freshly exported artifact, checked against its graph. */
export function compiledModelMeta(
  graph: EngineGraph,
  artifact: Uint8Array,
  options: CompileLocalModelOptions,
): CompiledModelMeta {
  const labels = [...options.labels];
  if (labels.length !== graph.numClasses) {
    throw new Error(
      `The graph emits ${graph.numClasses} classes but ${labels.length} labels were supplied for the compiled model.`,
    );
  }
  return {
    id: options.id ?? uid('local'),
    name: options.name,
    sourceName: options.sourceName,
    source: options.source,
    modelId: graph.modelId,
    labels,
    task: litertTaskForGraph(graph),
    inputSize: graph.inputSize,
    decoder: decoderForGraph(graph),
    bytes: artifact.byteLength,
    createdAt: options.createdAt ?? Date.now(),
    ...(options.sourceSha256 ? { sourceSha256: options.sourceSha256 } : {}),
  };
}
