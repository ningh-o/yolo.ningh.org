import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { WorkerRequest, WorkerResponse } from './protocol';

const mocks = vi.hoisted(() => ({
  createLitertRuntime: vi.fn(),
  ensureRuntime: vi.fn(),
}));

vi.mock('./litert-session', () => ({
  ensureRuntime: mocks.ensureRuntime,
  createLitertRuntime: mocks.createLitertRuntime,
}));

const RUNTIME = {
  report: {
    backend: 'wasm',
    requested: 'wasm',
    fullyAccelerated: false,
    compileMs: 1,
    warmMs: 1,
    outputs: [],
    task: 'detect',
  },
  inputSize: 640,
  infer: async () => ({ outputs: [], inferenceMs: 1 }),
  dispose: async () => undefined,
};

const postMessage = vi.fn();

function initRequest(): Extract<WorkerRequest, { type: 'init' }> {
  return {
    type: 'init',
    requestId: 1,
    task: 'detect',
    ref: { kind: 'preset', id: 'yolo11n' },
    name: 'YOLO11n',
    labels: ['person'],
    inputSize: 640,
    decoder: 'yolov8',
    source: { kind: 'buffer', buffer: new ArrayBuffer(8) },
    baseUrl: 'https://example.test/',
    preferredBackend: 'auto',
  };
}

function messageHandler(): (event: MessageEvent<WorkerRequest>) => void {
  const handler = (globalThis as unknown as { onmessage?: (event: MessageEvent<WorkerRequest>) => void }).onmessage;
  if (!handler) throw new Error('worker did not install an onmessage handler');
  return handler;
}

describe('worker load phases', () => {
  beforeEach(async () => {
    vi.resetModules();
    postMessage.mockReset();
    vi.stubGlobal('postMessage', postMessage);
    mocks.ensureRuntime.mockReset();
    mocks.ensureRuntime.mockResolvedValue(undefined);
    mocks.createLitertRuntime.mockReset();
    mocks.createLitertRuntime.mockImplementation(async (options: { onRuntimeReady?: () => void }) => {
      options.onRuntimeReady?.();
      return RUNTIME;
    });
    await import('./worker');
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('reports runtime before the runtime bootstrap and compile after it', async () => {
    messageHandler()({ data: initRequest() } as MessageEvent<WorkerRequest>);

    await vi.waitFor(() => {
      expect(postMessage.mock.calls.some(([message]) => (message as WorkerResponse).type === 'ready')).toBe(true);
    });

    const events = postMessage.mock.calls.map(([message]) => message as WorkerResponse);
    const phases = events.map((message) => (message.type === 'progress' ? message.phase : message.type));
    expect(phases).toEqual(['runtime', 'compile', 'ready']);
    // The runtime phase is posted before the runtime bootstrap begins; only
    // the callback inside it may move the label to "compile".
    expect(postMessage.mock.invocationCallOrder[0]).toBeLessThan(
      mocks.createLitertRuntime.mock.invocationCallOrder[0]!,
    );
  });

  it('rejects a frame with the OffscreenCanvas sentence when the API is missing', async () => {
    const handler = messageHandler();
    handler({ data: initRequest() } as MessageEvent<WorkerRequest>);
    await vi.waitFor(() => {
      expect(postMessage.mock.calls.some(([message]) => (message as WorkerResponse).type === 'ready')).toBe(true);
    });

    vi.stubGlobal('OffscreenCanvas', undefined);
    const detect = {
      type: 'detect',
      id: 7,
      bitmap: { width: 8, height: 8, close: vi.fn() },
      conf: 0.25,
      iou: 0.45,
      maxDet: 100,
    } as unknown as WorkerRequest;
    handler({ data: detect } as MessageEvent<WorkerRequest>);

    await vi.waitFor(() => {
      const failure = postMessage.mock.calls
        .map(([message]) => message as WorkerResponse)
        .find((message) => message.type === 'error');
      expect(failure?.type === 'error' ? failure.message : null).toBe(
        'This browser cannot run the inference worker (OffscreenCanvas is unavailable).',
      );
    });
  });
});
