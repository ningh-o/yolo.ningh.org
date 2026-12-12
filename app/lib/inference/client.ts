/**
 * Main-thread facade for the inference worker. One model is resident at a
 * time; frames are transferred as ImageBitmaps so the UI thread never pays
 * for pixel copies twice.
 *
 * Bundled presets are LiteRT `.tflite` graphs resolved through the build's
 * `litert/manifest.json`; a model this browser compiled from a `.pt` is
 * handed to the worker as the artifact's bytes.
 *
 * State lives in an explicit client object so the supersede/error paths can be
 * exercised with a fake worker; the module-level functions are the one
 * production instance.
 */

import { type LitertAsset, type LitertTask, litertAsset, litertAssetUrls } from '@/lib/inference/litert-assets';
import { loadLitertManifest } from '@/lib/model-assets';
import type {
  DecoderKind,
  DetectOptions,
  InferenceResult,
  LoadedModelInfo,
  ModelRef,
  RuntimePresetModel,
} from '@/lib/types';
import { COCO_CLASSES } from './coco';
import { downloadHttpError, downloadNetworkError } from './download';
import type { LoadPhase, RuntimeReport, WorkerRequest, WorkerResponse } from './protocol';

export type LoadSource =
  | { kind: 'preset'; model: RuntimePresetModel; engine?: 'auto' | 'wasm' }
  | {
      /** A task head that has a `.tflite` graph but no catalogue metrics. */
      kind: 'task';
      id: string;
      label: string;
      task: LitertTask;
      /** Class names in graph order (DOTA / ImageNet / the sem taxonomy). */
      labels?: string[];
      engine?: 'auto' | 'wasm';
    }
  | {
      /** A `.tflite` compiled in this browser, cached in `yolo-engine`. */
      kind: 'buffer';
      engine?: 'auto' | 'wasm';
      name: string;
      buffer: ArrayBuffer;
      labels: string[];
      inputSize: number;
      decoder: Exclude<DecoderKind, 'auto'>;
      task: LitertTask | null;
      ref: ModelRef;
    };

export interface LoadProgress {
  loaded: number;
  total: number;
  phase: LoadPhase;
}

/** What a finished load reports back: identity plus the runtime measurement. */
export interface LoadedModel extends LoadedModelInfo {
  /** LiteRT compile/warm timings and the accelerator actually used. */
  report: RuntimeReport | null;
}

/** The subset of `Worker` the client depends on, so tests can supply a fake. */
export interface WorkerLike {
  postMessage(message: WorkerRequest, transfer?: Transferable[]): void;
  onmessage: ((event: MessageEvent<WorkerResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  terminate(): void;
}

interface Pending {
  resolve: (value: never) => void;
  reject: (reason: Error) => void;
  /** Per-frame watchdog, cleared as soon as the request settles. */
  timeout?: ReturnType<typeof setTimeout>;
}

/**
 * How long a load may stay *silent*. The worker reports download progress and
 * heartbeats while it boots the runtime, so this only trips when the worker is
 * genuinely wedged; a slow 20 MB download keeps resetting it. It sits above the
 * downloader's own failure window (three `STALL_TIMEOUT_MS` windows, ~60 s) so
 * a dead connection is reported by the downloader, with its file name.
 */
const LOAD_IDLE_TIMEOUT_MS = 90_000;
const DETECT_TIMEOUT_MS = 30_000;
const CRASH_MESSAGE = 'The inference worker crashed. Reload the model to continue.';
const DETECT_STALLED_MESSAGE = 'The model stopped responding; reload it to continue.';
const LOAD_STALLED_MESSAGE = 'Loading the model stalled. Check the connection and retry.';
const INVENTORY_MESSAGE = 'Could not load the LiteRT model inventory. Check your connection and try again.';

interface LoadMeta {
  ref: ModelRef;
  name: string;
  labels: string[];
  inputSize: number;
  decoder: Exclude<DecoderKind, 'auto'>;
  task: LitertTask | null;
}

export interface InferenceClient {
  loadModel(source: LoadSource, onProgress?: (progress: LoadProgress) => void): Promise<LoadedModel>;
  detect(
    source: ImageBitmap | Blob | HTMLCanvasElement | HTMLVideoElement,
    options?: Partial<DetectOptions>,
  ): Promise<InferenceResult>;
  detectUrl(url: string, options?: Partial<DetectOptions>): Promise<InferenceResult>;
  loadedModel(): LoadedModel | null;
  disposeModel(): void;
  terminate(): void;
}

function baseUrl(): string {
  return new URL(import.meta.env.BASE_URL || '/', window.location.origin).toString();
}

/** The preset's graph in the build's LiteRT inventory, or a clear error. */
async function resolveLitertAsset(id: string, file: string): Promise<LitertAsset> {
  // The manifest cache drops a failed fetch, so a second read retries once
  // before a transient error is allowed to fail the load.
  const manifest = (await loadLitertManifest()) ?? (await loadLitertManifest());
  if (!manifest) throw new Error(INVENTORY_MESSAGE);
  const asset = litertAsset(manifest, id);
  if (!asset) {
    throw new Error(`${file} is not part of this build. Compile your own .pt in the model zoo to run it here.`);
  }
  return asset;
}

async function toBitmap(source: ImageBitmap | Blob | HTMLCanvasElement | HTMLVideoElement): Promise<ImageBitmap> {
  if (typeof ImageBitmap !== 'undefined' && source instanceof ImageBitmap) return source;
  const isVideo = typeof HTMLVideoElement !== 'undefined' && source instanceof HTMLVideoElement;
  try {
    if (source instanceof Blob) return await createImageBitmap(source);
    return await createImageBitmap(source as CanvasImageSource);
  } catch {
    throw new Error(
      isVideo
        ? "This video's codec is not supported by this browser. Try an H.264 MP4 or WebM."
        : 'This image could not be decoded.',
    );
  }
}

function loadMeta(source: LoadSource): LoadMeta {
  if (source.kind === 'preset') {
    return {
      ref: { kind: 'preset', id: source.model.id },
      name: source.model.label,
      labels: COCO_CLASSES.slice(),
      inputSize: source.model.inputSize,
      decoder: source.model.decoder,
      task: 'detect',
    };
  }
  if (source.kind === 'task') {
    return {
      ref: { kind: 'preset', id: source.id },
      name: source.label,
      labels: source.labels ?? [],
      inputSize: 640,
      decoder: 'yolov8',
      task: source.task,
    };
  }
  return {
    ref: source.ref,
    name: source.name,
    labels: source.labels,
    inputSize: source.inputSize,
    decoder: source.decoder,
    task: source.task,
  };
}

export function createInferenceClient(spawn: () => WorkerLike): InferenceClient {
  let worker: WorkerLike | null = null;
  let nextId = 1;
  let loadRequestId = 0;
  let progressHandler: ((progress: LoadProgress) => void) | null = null;
  /** Re-arms the current load's idle watchdog; set while a load is pending. */
  let touchLoadWatchdog: (() => void) | null = null;
  let pendingLoadMeta: LoadMeta | null = null;
  let loaded: LoadedModel | null = null;
  const pending = new Map<number, Pending>();
  /** Init requests still awaiting `ready`, so a superseding load can settle them. */
  const pendingLoads = new Set<number>();

  /** Settle a pending request and stop its watchdog. */
  function takePending(id: number): Pending | undefined {
    const entry = pending.get(id);
    if (!entry) return undefined;
    pending.delete(id);
    if (entry.timeout !== undefined) clearTimeout(entry.timeout);
    return entry;
  }

  /**
   * A crashed, stalled or deliberately terminated worker is not reusable:
   * reject everything it owes, then drop it so the next load spawns a fresh
   * one instead of posting into a dead message loop.
   */
  function shutdown(message: string): void {
    const instance = worker;
    worker = null;
    loaded = null;
    progressHandler = null;
    pendingLoadMeta = null;
    pendingLoads.clear();
    instance?.terminate();
    const error = new Error(message);
    for (const entry of pending.values()) {
      if (entry.timeout !== undefined) clearTimeout(entry.timeout);
      entry.reject(error);
    }
    pending.clear();
  }

  function ensureWorker(): WorkerLike {
    if (worker) return worker;
    worker = spawn();
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const message = event.data;
      if (message.type === 'progress') {
        if (message.requestId === loadRequestId) {
          // Bytes and heartbeats are the liveness signal: only silence is a stall.
          touchLoadWatchdog?.();
          progressHandler?.({ loaded: message.loaded, total: message.total, phase: message.phase });
        }
        return;
      }
      if (message.type === 'ready') {
        const entry = takePending(message.requestId);
        if (!entry) return;
        pendingLoads.delete(message.requestId);
        // A load that was superseded while it was downloading must not install
        // itself over the newer selection's metadata.
        if (message.requestId !== loadRequestId) {
          entry.reject(new Error('Superseded by a newer model load.'));
          return;
        }
        if (!pendingLoadMeta) {
          entry.reject(new Error('The model finished loading but its metadata was lost.'));
          return;
        }
        loaded = {
          ...pendingLoadMeta,
          backend: message.info.backend,
          loadMs: message.info.loadMs,
          report: message.info.report,
        };
        progressHandler = null;
        (entry.resolve as (value: LoadedModel) => void)(loaded);
        return;
      }
      if (message.type === 'result') {
        const entry = takePending(message.id);
        if (!entry) return;
        const result: InferenceResult = {
          detections: message.detections,
          ...(message.extras ? { extras: message.extras } : {}),
          width: message.width,
          height: message.height,
          timing: message.timing,
          backend: message.backend,
        };
        (entry.resolve as (value: InferenceResult) => void)(result);
        return;
      }
      if (message.type === 'error') {
        const id = message.id ?? message.requestId;
        if (id !== undefined) {
          const entry = takePending(id);
          if (entry) {
            pendingLoads.delete(id);
            entry.reject(new Error(message.message));
          }
        }
        // Only the current generation may clear the load state: an error from
        // a load that was already superseded must not strand the new one.
        if (message.requestId !== undefined && message.requestId === loadRequestId) {
          progressHandler = null;
          pendingLoadMeta = null;
        }
      }
    };
    worker.onerror = () => {
      // The event's message is browser-specific; users get the stable sentence.
      shutdown(CRASH_MESSAGE);
    };
    return worker;
  }

  async function loadModel(source: LoadSource, onProgress?: (progress: LoadProgress) => void): Promise<LoadedModel> {
    const prepareAndLoad = async (): Promise<LoadedModel> => {
      const meta = loadMeta(source);

      // Resolve the graph before touching the resident model: a build without the
      // asset reports an error and leaves whatever is loaded in place.
      const prepared =
        source.kind === 'buffer'
          ? { kind: 'buffer' as const, source }
          : {
              kind: 'litert' as const,
              asset: await resolveLitertAsset(
                source.kind === 'preset' ? source.model.id : source.id,
                `${source.kind === 'preset' ? source.model.id : source.id}.tflite`,
              ),
            };
      if (prepared.kind === 'litert') meta.inputSize = prepared.asset.inputSize;

      const instance = ensureWorker();
      const requestId = nextId++;
      // Abandon every older load: the worker will skip its `ready`, so its promise
      // has to be settled here or the caller would wait forever.
      for (const older of pendingLoads) {
        const entry = pending.get(older);
        if (!entry) continue;
        pending.delete(older);
        entry.reject(new Error('Superseded by a newer model load.'));
      }
      pendingLoads.clear();
      loadRequestId = requestId;
      progressHandler = onProgress ?? null;
      pendingLoadMeta = meta;

      const engine = source.engine ?? 'auto';
      const message: WorkerRequest =
        prepared.kind === 'buffer'
          ? {
              type: 'init',
              requestId,
              task: meta.task,
              ref: meta.ref,
              name: meta.name,
              labels: meta.labels,
              inputSize: meta.inputSize,
              decoder: meta.decoder,
              source: { kind: 'buffer', buffer: prepared.source.buffer },
              baseUrl: baseUrl(),
              preferredBackend: engine,
            }
          : {
              type: 'init',
              requestId,
              task: prepared.asset.task,
              ref: meta.ref,
              name: meta.name,
              labels: meta.labels,
              inputSize: meta.inputSize,
              decoder: meta.decoder,
              // Every asset lists its parts; a graph under the deploy limit has one.
              source: {
                kind: 'chunks',
                parts: litertAssetUrls(prepared.asset, baseUrl()),
                bytes: prepared.asset.bytes,
                sha256: prepared.asset.sha256,
              },
              baseUrl: baseUrl(),
              preferredBackend: engine,
            };

      return new Promise<LoadedModel>((resolve, reject) => {
        pending.set(requestId, { resolve: resolve as (value: never) => void, reject });
        if (message.type === 'init') pendingLoads.add(requestId);
        try {
          if (message.type === 'init' && message.source.kind === 'buffer') {
            instance.postMessage(message, [message.source.buffer]);
          } else {
            instance.postMessage(message);
          }
        } catch (error) {
          // A detached/reused buffer fails synchronously; settle instead of
          // leaving the load watchdog to fire later.
          const entry = takePending(requestId);
          pendingLoads.delete(requestId);
          entry?.reject(error instanceof Error ? error : new Error(String(error)));
        }
      });
    };

    // A wedged worker must not leave the caller waiting for a message that
    // never comes, so the load is watched for *silence*: every progress report
    // or heartbeat re-arms the timer, and only a long silence is a stall.
    let watchdog: ReturnType<typeof setTimeout> | undefined;
    let settled = false;
    let armWatchdog: (() => void) | null = null;
    const stalled = new Promise<never>((_resolve, reject) => {
      const arm = () => {
        if (settled) return;
        if (watchdog !== undefined) clearTimeout(watchdog);
        watchdog = setTimeout(() => {
          if (settled) return;
          settled = true;
          reject(new Error(LOAD_STALLED_MESSAGE));
          shutdown(LOAD_STALLED_MESSAGE);
        }, LOAD_IDLE_TIMEOUT_MS);
      };
      armWatchdog = arm;
      touchLoadWatchdog = arm;
      arm();
    });
    try {
      return await Promise.race([prepareAndLoad(), stalled]);
    } finally {
      settled = true;
      // Only the current load owns the shared hook: a superseded load settling
      // late must not disarm its replacement's watchdog.
      if (touchLoadWatchdog === armWatchdog) touchLoadWatchdog = null;
      if (watchdog !== undefined) clearTimeout(watchdog);
    }
  }

  async function detect(
    source: ImageBitmap | Blob | HTMLCanvasElement | HTMLVideoElement,
    options: Partial<DetectOptions> = {},
  ): Promise<InferenceResult> {
    // Once the worker is gone (crash, timeout, restart) every frame must fail
    // fast with the actionable sentence instead of the "load a model" prompt a
    // retrying caller would loop on forever.
    if (!worker) throw new Error(CRASH_MESSAGE);
    if (!loaded) throw new Error('Load a model before running inference.');
    const bitmap = await toBitmap(source);
    const instance = worker;
    if (!instance) throw new Error(CRASH_MESSAGE);
    if (!loaded) throw new Error('Load a model before running inference.');
    const id = nextId++;
    const message: WorkerRequest = {
      type: 'detect',
      id,
      bitmap,
      conf: options.conf ?? 0.25,
      iou: options.iou ?? 0.45,
      maxDet: options.maxDet ?? 100,
      ...(options.classes ? { classes: options.classes } : {}),
    };
    return new Promise<InferenceResult>((resolve, reject) => {
      // A wedged dispatch must not freeze the live loop: recycle the worker and
      // tell the user to reload the model.
      const timeout = setTimeout(() => {
        if (!pending.has(id)) return;
        shutdown(DETECT_STALLED_MESSAGE);
      }, DETECT_TIMEOUT_MS);
      pending.set(id, { resolve: resolve as (value: never) => void, reject, timeout });
      try {
        instance.postMessage(message, [bitmap]);
      } catch (error) {
        // A detached bitmap fails synchronously; settle instead of letting the
        // frame watchdog recycle a healthy worker later.
        const entry = takePending(id);
        entry?.reject(error instanceof Error ? error : new Error(String(error)));
      }
    });
  }

  async function detectUrl(url: string, options?: Partial<DetectOptions>): Promise<InferenceResult> {
    let response: Response;
    try {
      response = await fetch(url);
    } catch {
      throw downloadNetworkError(url);
    }
    if (!response.ok) throw downloadHttpError(url, response.status);
    return detect(await response.blob(), options);
  }

  function disposeModel(): void {
    // Tag the dispose with the generation being released so the worker can
    // ignore it when a newer load already owns the session.
    if (worker) worker.postMessage({ type: 'dispose', requestId: loadRequestId } satisfies WorkerRequest);
    loaded = null;
  }

  function terminate(): void {
    shutdown('The inference worker was terminated.');
  }

  return { loadModel, detect, detectUrl, loadedModel: () => loaded, disposeModel, terminate };
}

const defaultClient = createInferenceClient(
  () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }) as unknown as WorkerLike,
);

export const loadModel = defaultClient.loadModel;
export const detect = defaultClient.detect;
export const detectUrl = defaultClient.detectUrl;
export const loadedModel = defaultClient.loadedModel;
export const disposeModel = defaultClient.disposeModel;
export const terminateWorker = defaultClient.terminate;

export interface InferenceCapabilities {
  webgpu: boolean;
  crossOriginIsolated: boolean;
  cores: number;
}

let capabilityCache: InferenceCapabilities | null = null;

/** Runtime capabilities, probed once per tab. */
export function capabilities(): InferenceCapabilities {
  if (capabilityCache) return capabilityCache;
  const nav = navigator as Navigator & { gpu?: unknown };
  capabilityCache = {
    webgpu: typeof nav.gpu !== 'undefined',
    crossOriginIsolated: typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated,
    cores: navigator.hardwareConcurrency || 1,
  };
  return capabilityCache;
}
