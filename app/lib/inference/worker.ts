/// <reference lib="webworker" />

/**
 * The inference worker.
 *
 * Every model runs on LiteRT (`.tflite` graphs): WebGPU when the realm exposes
 * an adapter, XNNPACK/WASM otherwise. Bundled presets are fetched from the
 * build's inventory; a `.tflite` this browser compiled from a `.pt` arrives as
 * bytes. One model is resident at a time; a new `init` disposes the previous
 * one.
 *
 * The message protocol lives in `protocol.ts`; `client.ts` is the only caller.
 */

import type { DecoderKind } from '@/lib/types';
import type { Letterbox } from '@/lib/vision';
import { decodeDetections, type OutputTensor } from './decoder';
import { fetchParts, verifyModelBytes } from './download';
import { graphCacheKey, readCachedGraph, writeCachedGraph } from './graph-cache';
import { isTaskHead, type LitertTask, litertWasmBase } from './litert-assets';
import { createLitertRuntime, type LitertRuntime } from './litert-session';
import type { RuntimeReport, WorkerRequest, WorkerResponse } from './protocol';
import { decodeTaskHead, type TaskDecodeOutcome, taskDecodeTransferables } from './task-decode';

const scope = self as unknown as {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(message: WorkerResponse, transfer?: Transferable[]): void;
};

/** A compiled model plus the one call the worker makes on it. */
interface Resident {
  backend: 'webgpu' | 'wasm';
  /** Compile/warm timings, real accelerator and output shapes. */
  report: RuntimeReport | null;
  infer(data: Float32Array): Promise<{ outputs: OutputTensor[]; inferenceMs: number }>;
  dispose(): Promise<void>;
}

let resident: Resident | null = null;
let labels: string[] = [];
let inputSize = 640;
let decoder: DecoderKind = 'auto';
let task: LitertTask | null = null;
let name = '';
let initialized = false;
/** Generation of the init request that owns the module state above. */
let activeRequestId = 0;
/** Inits are serialized: two concurrent loads would interleave their globals. */
let initQueue: Promise<void> = Promise.resolve();
/** Detects run one at a time; disposing must wait for the current frame. */
let detectQueue: Promise<void> = Promise.resolve();
/** Aborts the download of an init a newer selection replaced. */
let fetchAbort: AbortController | null = null;
/**
 * Smoothed depth range across frames. A per-frame min/max makes the colour map
 * flicker when an object enters or leaves; the decoder updates this EMA and
 * the next frame quantises against it.
 */
let depthRange: { min: number; max: number } | null = null;
/** Frame size that `depthRange` belongs to; a new still image starts fresh. */
let depthFrame: { width: number; height: number } | null = null;

/** How often the worker tells the main thread it is still alive while loading. */
const RUNTIME_HEARTBEAT_MS = 4_000;

function post(message: WorkerResponse, transfer?: Transferable[]): void {
  scope.postMessage(message, transfer);
}

async function readModelBytes(
  request: Extract<WorkerRequest, { type: 'init' }>,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  if (request.source.kind === 'buffer') {
    const bytes = new Uint8Array(request.source.buffer);
    if (bytes.byteLength === 0) throw new Error('The model file is empty.');
    return bytes;
  }
  const source = request.source;
  // A bundled graph is downloaded once per browser: the manifest digest is the
  // cache key, so a release that replaces the file is downloaded again.
  const key = graphCacheKey(request.ref, source);
  if (key) {
    const cached = await readCachedGraph(key);
    if (cached) {
      post({ type: 'progress', requestId: request.requestId, phase: 'model', loaded: key.bytes, total: key.bytes });
      return cached;
    }
  }
  const bytes = await fetchParts({
    parts: source.parts,
    totalBytes: source.bytes,
    ...(signal ? { signal } : {}),
    onProgress: (loaded, total) =>
      post({ type: 'progress', requestId: request.requestId, phase: 'model', loaded, total }),
  });
  await verifyModelBytes(bytes, source.bytes, source.sha256);
  if (key) await writeCachedGraph(key, bytes);
  return bytes;
}

function hasWebGpu(): boolean {
  const nav = self.navigator as Navigator & { gpu?: unknown };
  return typeof nav.gpu !== 'undefined';
}

// ---------------------------------------------------------------------------
// Init / detect / dispose
// ---------------------------------------------------------------------------

async function disposeResident(): Promise<void> {
  const previous = resident;
  resident = null;
  initialized = false;
  depthRange = null;
  depthFrame = null;
  if (!previous) return;
  try {
    await previous.dispose();
  } catch {
    // Releasing a half-built model must not block the next load.
  }
}

async function init(request: Extract<WorkerRequest, { type: 'init' }>, signal?: AbortSignal): Promise<void> {
  const started = performance.now();
  if (request.requestId !== activeRequestId) return;
  // A detect may still be reading the resident model; releasing it underneath
  // a running inference touches freed memory.
  await detectQueue;
  if (request.requestId !== activeRequestId) return;
  await disposeResident();
  labels = request.labels;
  inputSize = request.inputSize;
  decoder = request.decoder;
  task = request.task;
  name = request.name;

  const bytes = await readModelBytes(request, signal);
  // A newer selection can arrive during the download; do not compile a model
  // nobody is waiting for.
  if (request.requestId !== activeRequestId) return;

  // The runtime bootstrap downloads the ~12 MB wasm and is the longest part of
  // a first load, so it gets its own phase; `compile` starts only once the
  // runtime is loaded (the callback fires inside `createLitertRuntime`).
  post({ type: 'progress', requestId: request.requestId, phase: 'runtime', loaded: 0, total: 0 });

  // Nothing inside the bootstrap reports bytes, and a slow wasm download is not
  // a stalled one: the heartbeat is what keeps the main thread's idle watchdog
  // from recycling a worker that is still making progress.
  let heartbeat: ReturnType<typeof setInterval> | undefined;
  const stopHeartbeat = () => {
    if (heartbeat === undefined) return;
    clearInterval(heartbeat);
    heartbeat = undefined;
  };
  heartbeat = setInterval(() => {
    if (request.requestId !== activeRequestId) return;
    post({ type: 'progress', requestId: request.requestId, phase: 'runtime', loaded: 0, total: 0 });
  }, RUNTIME_HEARTBEAT_MS);

  let runtime: LitertRuntime;
  try {
    runtime = await createLitertRuntime({
      bytes,
      wasmBase: litertWasmBase(request.baseUrl),
      preferred: request.preferredBackend,
      webgpu: hasWebGpu(),
      inputSize,
      task,
      onRuntimeReady: () => {
        stopHeartbeat();
        post({ type: 'progress', requestId: request.requestId, phase: 'compile', loaded: 0, total: 0 });
      },
    });
  } finally {
    stopHeartbeat();
  }
  if (request.requestId !== activeRequestId) {
    // A newer init arrived while this one was compiling; its own load owns the
    // session now, so release this generation instead of leaking it.
    try {
      await runtime.dispose();
    } catch {
      // Disposing a superseded runtime must not mask the newer load.
    }
    return;
  }
  resident = {
    backend: runtime.report.backend,
    report: runtime.report,
    infer: (data) => runtime.infer(data),
    dispose: async () => runtime.dispose(),
  };
  initialized = true;
  post({
    type: 'ready',
    requestId: request.requestId,
    info: {
      name,
      backend: resident.backend,
      loadMs: Math.round(performance.now() - started),
      report: resident.report,
    },
  });
}

/** One preprocess canvas per worker: a 640² frame otherwise allocates ~1.6 MB each time. */
let preprocessCanvas: OffscreenCanvas | null = null;
let preprocessContext: OffscreenCanvasRenderingContext2D | null = null;
let preprocessSize = 0;

function preprocess(bitmap: ImageBitmap): { data: Float32Array; lb: Letterbox } {
  // Older Safari/iOS lacks OffscreenCanvas entirely; without this guard every
  // frame fails with a raw ReferenceError instead of an actionable sentence.
  if (typeof OffscreenCanvas === 'undefined') {
    throw new Error('This browser cannot run the inference worker (OffscreenCanvas is unavailable).');
  }
  const size = inputSize;
  if (!preprocessCanvas || preprocessSize !== size) {
    preprocessCanvas = new OffscreenCanvas(size, size);
    preprocessContext = preprocessCanvas.getContext('2d', { willReadFrequently: true });
    preprocessSize = size;
  }
  const ctx = preprocessContext;
  if (!ctx) throw new Error('This browser cannot run the inference worker (OffscreenCanvas is unavailable).');
  const scale = Math.min(size / bitmap.width, size / bitmap.height);
  const drawW = Math.round(bitmap.width * scale);
  const drawH = Math.round(bitmap.height * scale);
  const padX = Math.floor((size - drawW) / 2);
  const padY = Math.floor((size - drawH) / 2);
  ctx.fillStyle = '#727272';
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(bitmap, padX, padY, drawW, drawH);
  const pixels = ctx.getImageData(0, 0, size, size).data;
  const data = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let p = 0, i = 0; p < pixels.length; p += 4, i++) {
    data[i] = pixels[p]! / 255;
    data[plane + i] = pixels[p + 1]! / 255;
    data[plane * 2 + i] = pixels[p + 2]! / 255;
  }
  return {
    data,
    lb: {
      scale,
      padX,
      padY,
      size,
      srcWidth: bitmap.width,
      srcHeight: bitmap.height,
    },
  };
}

async function detect(request: Extract<WorkerRequest, { type: 'detect' }>): Promise<void> {
  const current = resident;
  if (!current || !initialized) throw new Error('No model is loaded.');
  const { bitmap, conf, iou, maxDet, classes } = request;
  const preStart = performance.now();
  const { data, lb } = preprocess(bitmap);
  const preprocessMs = performance.now() - preStart;

  const { outputs, inferenceMs } = await current.infer(data);
  // A run-time WebGPU failure makes the runtime rebuild on WASM; report the
  // backend that actually produced this frame.
  current.backend = current.report?.backend ?? current.backend;

  const postStart = performance.now();
  // Task heads decode into detections with task attachments (pose keypoints,
  // rotated boxes, instance masks) or, for the dense heads, a frame-level
  // extras payload; the detector layout decoder only runs for real detectors.
  let decoded: TaskDecodeOutcome;
  if (task && isTaskHead(task)) {
    if (task === 'depth') {
      // A different source size is a different image; its first frame must not
      // inherit the previous image's colour scale.
      if (depthFrame?.width !== bitmap.width || depthFrame?.height !== bitmap.height) depthRange = null;
      depthFrame = { width: bitmap.width, height: bitmap.height };
    }
    decoded = decodeTaskHead(task, outputs, {
      labels,
      inputSize,
      letterbox: lb,
      conf,
      iou,
      maxDet,
      ...(depthRange ? { depthRange } : {}),
      ...(classes ? { classes } : {}),
    });
    if (decoded.depthRange) depthRange = decoded.depthRange;
  } else {
    decoded = {
      detections: decodeDetections(outputs, {
        labels,
        inputSize,
        decoder,
        letterbox: lb,
        conf,
        iou,
        maxDet,
        ...(classes ? { classes } : {}),
      }),
    };
  }
  const postprocessMs = performance.now() - postStart;

  post(
    {
      type: 'result',
      id: request.id,
      detections: decoded.detections,
      ...(decoded.extras ? { extras: decoded.extras } : {}),
      width: bitmap.width,
      height: bitmap.height,
      backend: current.backend,
      timing: {
        preprocessMs,
        inferenceMs,
        postprocessMs,
        totalMs: preprocessMs + inferenceMs + postprocessMs,
      },
    },
    task && isTaskHead(task) ? taskDecodeTransferables(decoded) : [],
  );
}

function enqueueDetect(request: Extract<WorkerRequest, { type: 'detect' }>): Promise<void> {
  const run = detectQueue.then(() => detect(request));
  detectQueue = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

scope.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  if (request.type === 'init') {
    activeRequestId = request.requestId;
    // Stop a replaced download instead of paying for bytes nobody will run.
    fetchAbort?.abort();
    const controller = new AbortController();
    fetchAbort = controller;
    initQueue = initQueue
      .then(() => init(request, controller.signal))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        post({
          type: 'error',
          requestId: request.requestId,
          message: error instanceof Error ? error.message : String(error),
        });
      })
      .finally(() => {
        if (fetchAbort === controller) fetchAbort = null;
      });
    return;
  }
  if (request.type === 'detect') {
    const bitmap = request.bitmap;
    enqueueDetect(request)
      .catch((error: unknown) => {
        post({
          type: 'error',
          id: request.id,
          message: error instanceof Error ? error.message : String(error),
        });
      })
      .finally(() => {
        bitmap.close?.();
      });
    return;
  }
  if (request.type === 'dispose') {
    // Ignore a dispose from a superseded engine: it must not release the
    // model the current generation is using.
    if (request.requestId !== activeRequestId) return;
    initQueue = initQueue.then(async () => {
      if (request.requestId !== activeRequestId) return;
      // Never free a compiled model while a frame is reading it.
      await detectQueue;
      if (request.requestId !== activeRequestId) return;
      await disposeResident();
    });
  }
};
