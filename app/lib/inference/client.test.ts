import { beforeEach, describe, expect, it, vi } from 'vitest';
import { loadLitertManifest } from '@/lib/model-assets';
import type { RuntimePresetModel } from '@/lib/types';
import { createInferenceClient, type InferenceClient, type LoadSource, type WorkerLike } from './client';
import type { LitertManifest } from './litert-assets';
import type { WorkerRequest, WorkerResponse } from './protocol';

vi.mock('@/lib/model-assets', () => ({ loadLitertManifest: vi.fn() }));

const manifestMock = vi.mocked(loadLitertManifest);

type InitRequest = Extract<WorkerRequest, { type: 'init' }>;

class FakeWorker implements WorkerLike {
  onmessage: ((event: MessageEvent<WorkerResponse>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  readonly posted: WorkerRequest[] = [];
  terminated = false;

  postMessage(message: WorkerRequest): void {
    this.posted.push(message);
  }

  terminate(): void {
    this.terminated = true;
  }

  receive(message: WorkerResponse): void {
    this.onmessage?.({ data: message } as MessageEvent<WorkerResponse>);
  }

  crash(message = 'the worker crashed'): void {
    this.onerror?.({ message } as ErrorEvent);
  }
}

function bufferSource(name: string): LoadSource {
  return {
    kind: 'buffer',
    name,
    buffer: new ArrayBuffer(8),
    labels: ['a'],
    inputSize: 640,
    decoder: 'yolov8',
    task: 'detect',
    ref: { kind: 'local', id: name },
  };
}

const PRESET: RuntimePresetModel = {
  id: 'yolo11n',
  family: 'yolo11',
  label: 'YOLO11n',
  size: 'n',
  inputSize: 640,
  decoder: 'yolov8',
  paramsM: 2.6,
  gflops: 6.5,
  map5095: 39.5,
  file: 'yolo11n.tflite',
  ptUrl: 'https://example.test/yolo11n.pt',
  license: 'AGPL-3.0',
};

const MANIFEST: LitertManifest = {
  format: 'litert-manifest/1',
  inputSize: 640,
  models: [
    {
      id: 'yolo11n',
      file: 'yolo11n.tflite',
      task: 'detect',
      inputSize: 640,
      bytes: 8,
      sha256: 'a'.repeat(64),
      parts: ['yolo11n.tflite'],
    },
  ],
};

function inits(worker: FakeWorker): InitRequest[] {
  return worker.posted.filter((message): message is InitRequest => message.type === 'init');
}

function ready(worker: FakeWorker, requestId: number, name = 'a'): void {
  worker.receive({
    type: 'ready',
    requestId,
    info: { name, backend: 'wasm', loadMs: 1, report: null },
  });
}

async function loadedClient(worker: FakeWorker): Promise<InferenceClient> {
  const client = createInferenceClient(() => worker);
  const load = client.loadModel(bufferSource('a'));
  const [request] = inits(worker);
  ready(worker, request!.requestId);
  await load;
  return client;
}

function tick(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

beforeEach(() => {
  manifestMock.mockReset();
});

describe('inference client load lifecycle', () => {
  it('does not let a superseded load error strand the current load', async () => {
    const worker = new FakeWorker();
    const client = createInferenceClient(() => worker);

    const first = client.loadModel(bufferSource('a')).catch((error: Error) => error);
    const second = client.loadModel(bufferSource('b'));
    const [requestA, requestB] = inits(worker);

    // A is already abandoned; its late failure must not clear B's metadata.
    worker.receive({ type: 'error', requestId: requestA!.requestId, message: 'download failed' });
    ready(worker, requestB!.requestId, 'b');

    await expect(second).resolves.toMatchObject({ name: 'b', backend: 'wasm' });
    await expect(first).resolves.toBeInstanceOf(Error);
  });

  it('ignores a ready from a generation that was already superseded', async () => {
    const worker = new FakeWorker();
    const client = createInferenceClient(() => worker);

    const first = client.loadModel(bufferSource('a')).catch((error: Error) => error);
    const second = client.loadModel(bufferSource('b'));
    const [requestA, requestB] = inits(worker);

    ready(worker, requestA!.requestId, 'a');
    let secondSettled = false;
    void second.then(() => {
      secondSettled = true;
    });
    await tick();
    expect(secondSettled).toBe(false);

    ready(worker, requestB!.requestId, 'b');
    await expect(second).resolves.toMatchObject({ name: 'b' });
    await expect(first).resolves.toBeInstanceOf(Error);
  });

  it('rejects the current load when its own init fails', async () => {
    const worker = new FakeWorker();
    const client = createInferenceClient(() => worker);
    const load = client.loadModel(bufferSource('a'));
    const [request] = inits(worker);

    worker.receive({ type: 'error', requestId: request!.requestId, message: 'compile failed' });

    await expect(load).rejects.toThrow('compile failed');
    expect(client.loadedModel()).toBeNull();
  });

  it('rejects every pending request when the worker crashes and drops it', async () => {
    const worker = new FakeWorker();
    const client = createInferenceClient(() => worker);
    const load = client.loadModel(bufferSource('a'));

    worker.crash('boom');

    await expect(load).rejects.toThrow('The inference worker crashed. Reload the model to continue.');
    expect(worker.terminated).toBe(true);
    expect(client.loadedModel()).toBeNull();
  });

  it('rejects later frames immediately after a crash and respawns for a load', async () => {
    const workers: FakeWorker[] = [];
    const client = createInferenceClient(() => {
      const worker = new FakeWorker();
      workers.push(worker);
      return worker;
    });
    const load = client.loadModel(bufferSource('a'));
    workers[0]!.crash('boom');
    await expect(load).rejects.toThrow('The inference worker crashed. Reload the model to continue.');

    await expect(client.detect(new Blob(['x']))).rejects.toThrow(
      'The inference worker crashed. Reload the model to continue.',
    );

    const next = client.loadModel(bufferSource('b'));
    expect(workers).toHaveLength(2);
    ready(workers[1]!, inits(workers[1]!)[0]!.requestId, 'b');
    await expect(next).resolves.toMatchObject({ name: 'b' });
  });

  it('rejects pending requests instead of hanging when terminated', async () => {
    const worker = new FakeWorker();
    const client = createInferenceClient(() => worker);
    const load = client.loadModel(bufferSource('a'));

    client.terminate();

    await expect(load).rejects.toThrow(/terminated/);
  });
});

describe('inference client manifest failures', () => {
  it('retries a failed manifest once before loading a preset', async () => {
    manifestMock.mockResolvedValueOnce(null).mockResolvedValueOnce(MANIFEST);
    const worker = new FakeWorker();
    const client = createInferenceClient(() => worker);

    const load = client.loadModel({ kind: 'preset', model: PRESET });
    await vi.waitFor(() => expect(inits(worker)).toHaveLength(1));
    const [request] = inits(worker);
    ready(worker, request!.requestId, 'YOLO11n');

    await expect(load).resolves.toMatchObject({ inputSize: 640, name: 'YOLO11n' });
    expect(manifestMock).toHaveBeenCalledTimes(2);
  });

  it('reports a dedicated inventory message when the manifest cannot be read', async () => {
    manifestMock.mockResolvedValue(null);
    const client = createInferenceClient(() => new FakeWorker());

    await expect(client.loadModel({ kind: 'preset', model: PRESET })).rejects.toThrow(
      'Could not load the LiteRT model inventory. Check your connection and try again.',
    );
    expect(manifestMock).toHaveBeenCalledTimes(2);
  });
});

describe('inference client watchdogs', () => {
  it('recycles a silent load, and lets the next load spawn a worker', async () => {
    vi.useFakeTimers();
    try {
      const workers: FakeWorker[] = [];
      const client = createInferenceClient(() => {
        const worker = new FakeWorker();
        workers.push(worker);
        return worker;
      });

      const load = client.loadModel(bufferSource('a'));
      const stalled = expect(load).rejects.toThrow('Loading the model stalled. Check the connection and retry.');
      await vi.advanceTimersByTimeAsync(90_000);
      await stalled;

      expect(workers[0]!.terminated).toBe(true);
      expect(client.loadedModel()).toBeNull();

      const next = client.loadModel(bufferSource('b'));
      expect(workers).toHaveLength(2);
      ready(workers[1]!, inits(workers[1]!)[0]!.requestId, 'b');
      await expect(next).resolves.toMatchObject({ name: 'b' });
    } finally {
      vi.useRealTimers();
    }
  });

  it('keeps a slow load alive as long as the worker reports progress', async () => {
    vi.useFakeTimers();
    try {
      const worker = new FakeWorker();
      const client = createInferenceClient(() => worker);

      const load = client.loadModel(bufferSource('a'));
      const request = inits(worker)[0]!;
      // Ten minutes of a slow download: a fixed timeout would have killed it.
      for (let step = 1; step <= 20; step++) {
        worker.receive({ type: 'progress', requestId: request.requestId, phase: 'model', loaded: step, total: 20 });
        await vi.advanceTimersByTimeAsync(30_000);
      }
      expect(worker.terminated).toBe(false);

      ready(worker, request.requestId, 'a');
      await expect(load).resolves.toMatchObject({ name: 'a' });
    } finally {
      vi.useRealTimers();
    }
  });

  it('keeps the replacement load watched when a superseded load settles late', async () => {
    vi.useFakeTimers();
    try {
      const worker = new FakeWorker();
      const client = createInferenceClient(() => worker);

      const first = client.loadModel(bufferSource('a')).catch((error: Error) => error);
      const second = client.loadModel(bufferSource('b'));
      const stalled = expect(second).rejects.toThrow('Loading the model stalled. Check the connection and retry.');
      // The superseded load rejects at once and clears its own watchdog.
      expect(await first).toBeInstanceOf(Error);
      expect(worker.terminated).toBe(false);

      // The replacement must still be recycled when it goes quiet.
      await vi.advanceTimersByTimeAsync(90_000);
      await stalled;
      expect(worker.terminated).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it('times out a stalled frame and rejects later frames immediately', async () => {
    vi.useFakeTimers();
    try {
      const worker = new FakeWorker();
      const client = await loadedClient(worker);
      vi.stubGlobal(
        'createImageBitmap',
        vi.fn(async () => ({ width: 8, height: 8, close: vi.fn() })),
      );

      const frame = client.detect(new Blob(['x']));
      const stalled = expect(frame).rejects.toThrow('The model stopped responding; reload it to continue.');
      await vi.advanceTimersByTimeAsync(30_000);
      await stalled;

      expect(worker.terminated).toBe(true);
      expect(client.loadedModel()).toBeNull();
      await expect(client.detect(new Blob(['x']))).rejects.toThrow(
        'The inference worker crashed. Reload the model to continue.',
      );
    } finally {
      vi.unstubAllGlobals();
      vi.useRealTimers();
    }
  });

  it('wraps an image-decode failure in the stable sentence', async () => {
    const worker = new FakeWorker();
    const client = await loadedClient(worker);
    vi.stubGlobal(
      'createImageBitmap',
      vi.fn(async () => {
        throw new Error('bad bytes');
      }),
    );
    try {
      await expect(client.detect(new Blob(['x']))).rejects.toThrow('This image could not be decoded.');
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
