/**
 * Detector adapters for the playground. COCO presets (LiteRT `.tflite`) and
 * task heads (pose, obb, seg, cls, semantic, depth) load through the inference
 * worker, exactly like a model this browser compiled from a `.pt`
 * checkpoint: the worker only ever sees a `.tflite` artifact.
 */

import { getEngineModel } from '@/lib/engine/catalog';
import { compiledModelBytes } from '@/lib/engine/export/compile';
import { getCompiledModel } from '@/lib/engine/store';
import { type Language, pick } from '@/lib/i18n';
import {
  detect as detectInWorker,
  disposeModel,
  type LoadProgress,
  loadedModel,
  loadModel,
} from '@/lib/inference/client';
import { isTaskHead, isTaskModelId, type LitertTask, taskForModelId } from '@/lib/inference/litert-assets';
import type { RuntimeReport } from '@/lib/inference/protocol';
import { findPreset } from '@/lib/model-catalog';
import type { DetectOptions, InferenceResult } from '@/lib/types';

export type { LoadProgress };

export type ModelSelection = { kind: 'preset'; id: string } | { kind: 'local'; id: string };

export interface PlaygroundEngine {
  /** Which family of selection produced this engine. */
  kind: ModelSelection['kind'];
  name: string;
  labels: string[];
  inputSize: number;
  backend: string;
  /** LiteRT head of the resident graph. */
  task: LitertTask | null;
  /** Load-time measurement and the real accelerator. */
  report: RuntimeReport | null;
  detect(source: HTMLCanvasElement | HTMLVideoElement, options: Partial<DetectOptions>): Promise<InferenceResult>;
  dispose(): void;
}

function engineFrom(
  info: { name: string; labels: string[]; inputSize: number; backend: string; report: RuntimeReport | null },
  task: LitertTask | null,
): Omit<PlaygroundEngine, 'kind'> {
  return {
    name: info.name,
    labels: info.labels,
    inputSize: info.inputSize,
    backend: info.backend,
    task,
    report: info.report,
    detect: (source, options) => detectInWorker(source, options),
    dispose: () => disposeModel(),
  };
}

async function createPlaygroundEngine(
  selection: ModelSelection,
  language: Language,
  enginePreference: 'auto' | 'wasm',
  onProgress?: (progress: LoadProgress) => void,
): Promise<PlaygroundEngine> {
  if (selection.kind === 'preset') {
    const preset = findPreset(selection.id);
    if (preset) {
      // m/l/x stay in the catalogue for reference; the build ships n/s graphs.
      if (preset.size !== 'n' && preset.size !== 's') {
        throw new Error(
          pick(
            language,
            `${preset.label} is in the catalogue but not built in. Add the official .pt as a local model in the model zoo.`,
            `${preset.label} 只在目录中，尚未内置。请在模型库中把官方 .pt 添加为本地模型。`,
          ),
        );
      }
      const info = await loadModel({ kind: 'preset', model: preset, engine: enginePreference }, onProgress);
      return { kind: 'preset', ...engineFrom(info, info.report?.task ?? 'detect') };
    }
    if (isTaskModelId(selection.id)) {
      // Class names come from the engine inventory (DOTA / ImageNet / the sem
      // taxonomy); the LiteRT manifest does not duplicate them.
      const labels = getEngineModel(selection.id)?.labels ?? [];
      const info = await loadModel(
        {
          kind: 'task',
          id: selection.id,
          label: selection.id,
          task: taskForModelId(selection.id),
          labels: [...labels],
          engine: enginePreference,
        },
        onProgress,
      );
      return { kind: 'preset', ...engineFrom(info, info.report?.task ?? taskForModelId(selection.id)) };
    }
    throw new Error(pick(language, `Unknown preset "${selection.id}".`, `未知的预置模型“${selection.id}”。`));
  }

  const meta = await getCompiledModel(selection.id);
  if (!meta) {
    throw new Error(
      pick(
        language,
        'That compiled model is no longer stored. Compile it again in the model zoo.',
        '这个已编译模型不再存储在本浏览器中。请在模型库重新编译。',
      ),
    );
  }
  const buffer = await compiledModelBytes(meta.id);
  const info = await loadModel(
    {
      kind: 'buffer',
      name: meta.name,
      buffer,
      labels: meta.labels,
      inputSize: meta.inputSize,
      decoder: meta.decoder,
      task: meta.task,
      engine: enginePreference,
      ref: { kind: 'local', id: meta.id },
    },
    onProgress,
  );
  return { kind: 'local', ...engineFrom(info, meta.task) };
}

let cachedEngine: { key: string; promise: Promise<PlaygroundEngine> } | null = null;
let residentEngine: PlaygroundEngine | null = null;
let progressListener: ((progress: LoadProgress) => void) | null = null;

function selectionKey(selection: ModelSelection, enginePreference: 'auto' | 'wasm'): string {
  return `${selection.kind}:${selection.id}:${enginePreference}`;
}

/** The resident worker only knows which model it holds, not which backend asked. */
function modelSelectionKey(selection: ModelSelection): string {
  return `${selection.kind}:${selection.id}`;
}

/**
 * The cached promise is reusable only when it was requested by this exact
 * selection *and* the worker still holds that model. The resident key carries no
 * backend, so it is compared with the model half of the cache key; comparing it
 * with the full key never matched and reloaded on every StrictMode remount.
 */
export function canReuseCachedEngine(
  cachedKey: string | null,
  requestKey: string,
  residentKey: string | null,
  modelKey: string,
): boolean {
  return cachedKey === requestKey && residentKey === modelKey;
}

/** The page forwards load progress here; it survives a StrictMode remount. */
export function setEngineProgressListener(listener: ((progress: LoadProgress) => void) | null): void {
  progressListener = listener;
}

/**
 * One load per selection per tab. React StrictMode mounts the page twice in
 * development, and the worker can only own one model, so a second `init`
 * request would race the first. Sharing the promise keeps a remount from
 * starting a duplicate load.
 *
 * The cache is only valid while the worker still holds the same model. Another
 * room (the autolabel panel) loads straight through the inference client, which
 * replaces the resident model without touching this cache; a cached promise
 * would then describe a model the worker no longer runs, and the label list and
 * class filter on screen would belong to the previous one.
 *
 * The previous resident is disposed synchronously *before* the new load is
 * requested: the worker then sees `dispose` followed by `init` in order. A load
 * that is still in flight when the selection changes is not disposed on
 * arrival — the next `init` releases that model inside the worker.
 */
export function engineForSelection(
  selection: ModelSelection,
  language: Language = 'en',
  enginePreference: 'auto' | 'wasm' = 'auto',
): Promise<PlaygroundEngine> {
  const key = selectionKey(selection, enginePreference);
  const modelKey = modelSelectionKey(selection);
  const resident = loadedModel();
  const residentKey = resident ? `${resident.ref.kind}:${resident.ref.id}` : null;
  const cached = cachedEngine;
  if (cached && canReuseCachedEngine(cached.key, key, residentKey, modelKey)) return cached.promise;

  // A cache entry whose model was replaced elsewhere cannot be trusted; drop it
  // so this call reloads, and let the stale promise dispose itself on arrival.
  cachedEngine = null;
  const previous = residentEngine;
  residentEngine = null;
  previous?.dispose();

  const promise = createPlaygroundEngine(selection, language, enginePreference, (progress) =>
    progressListener?.(progress),
  );
  const entry = { key, promise };
  cachedEngine = entry;
  promise.then(
    (engine) => {
      if (cachedEngine === entry) residentEngine = engine;
      else engine.dispose();
    },
    () => {
      if (cachedEngine === entry) cachedEngine = null;
    },
  );
  return promise;
}

/** True when the resident graph produces detections (task heads do not). */
export function isDetectionEngine(engine: PlaygroundEngine | null): boolean {
  if (!engine) return true;
  return engine.task === null || !isTaskHead(engine.task);
}
