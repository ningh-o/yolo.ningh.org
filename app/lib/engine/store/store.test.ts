import 'fake-indexeddb/auto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { CompiledModelMeta } from '../export/local-model';
import {
  clearCachedGraphs,
  createCompiledModel,
  deleteCachedGraph,
  deleteCompiledModel,
  GRAPH_CACHE_BUDGET_BYTES,
  getCachedGraph,
  getCompiledModel,
  getCompiledModelBytes,
  getEngineDb,
  listCachedGraphs,
  listCompiledModels,
  putCachedGraph,
  resetEngineData,
} from './index';

const model: CompiledModelMeta = {
  id: 'local_1',
  name: 'Uploaded detector',
  sourceName: 'yolov8n.pt',
  source: 'pt',
  modelId: 'yolov8n',
  labels: ['a', 'b'],
  task: 'detect',
  inputSize: 640,
  decoder: 'yolov8',
  bytes: 4,
  createdAt: 5,
};

const DIGEST_A = 'a'.repeat(64);
const DIGEST_B = 'b'.repeat(64);

function bytes(...values: number[]): Uint8Array {
  return new Uint8Array(values);
}

beforeEach(async () => {
  await resetEngineData();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('engine database', () => {
  it('creates the compiled-model and graph-cache stores on a fresh database', async () => {
    const db = await getEngineDb();
    expect(Array.from(db.objectStoreNames).sort()).toEqual([
      'compiledBytes',
      'compiledModels',
      'graphBytes',
      'graphCache',
    ]);
  });
});

describe('compiled LiteRT models', () => {
  it('stores artifact metadata and bytes together', async () => {
    await createCompiledModel(model, new Uint8Array([1, 2, 3, 4]).buffer);
    expect(await listCompiledModels()).toMatchObject([{ id: model.id, labels: ['a', 'b'], task: 'detect' }]);
    expect(await getCompiledModel(model.id)).toMatchObject({ inputSize: 640, bytes: 4 });
    expect(Array.from(new Uint8Array((await getCompiledModelBytes(model.id))!))).toEqual([1, 2, 3, 4]);
    await deleteCompiledModel(model.id);
    expect(await getCompiledModel(model.id)).toBeUndefined();
    expect(await getCompiledModelBytes(model.id)).toBeUndefined();
  });

  it('clears compiled artifacts on a reset', async () => {
    await createCompiledModel({ ...model, id: 'local_2', bytes: 2 }, new Uint8Array([9, 9]).buffer);
    expect(await listCompiledModels()).toHaveLength(1);
    await resetEngineData();
    expect(await listCompiledModels()).toHaveLength(0);
  });
});

describe('bundled graph cache', () => {
  it('returns the bytes only for the digest and length they were stored under', async () => {
    const graph = bytes(1, 2, 3, 4);
    await expect(putCachedGraph('yolo11n', DIGEST_A, graph)).resolves.toBe(true);

    const stored = await getCachedGraph('yolo11n', DIGEST_A, 4);
    expect(stored && Array.from(new Uint8Array(stored))).toEqual([1, 2, 3, 4]);
    // A release that replaces the graph changes the digest: the old copy is not
    // served, and a shorter entry is not trusted either.
    expect(await getCachedGraph('yolo11n', DIGEST_B, 4)).toBeNull();
    expect(await getCachedGraph('yolo11n', DIGEST_A, 5)).toBeNull();
    expect(await getCachedGraph('yolo26n', DIGEST_A, 4)).toBeNull();
  });

  it('replaces the entry of a model when the digest changes', async () => {
    await putCachedGraph('yolo11n', DIGEST_A, bytes(1, 1));
    await putCachedGraph('yolo11n', DIGEST_B, bytes(2, 2));
    expect(await getCachedGraph('yolo11n', DIGEST_A, 2)).toBeNull();
    const current = await getCachedGraph('yolo11n', DIGEST_B, 2);
    expect(current && Array.from(new Uint8Array(current))).toEqual([2, 2]);
  });

  it('evicts the least recently used graph past the byte budget', async () => {
    // Distinct timestamps: two writes in the same millisecond must not tie the
    // eviction order.
    let clock = 1_000;
    vi.spyOn(Date, 'now').mockImplementation(() => (clock += 1));

    await putCachedGraph('first', DIGEST_A, bytes(1, 1), 4);
    await putCachedGraph('second', DIGEST_B, bytes(2, 2), 4);
    // Reading `first` must protect it from the next eviction.
    expect(await getCachedGraph('first', DIGEST_A, 2)).not.toBeNull();
    await putCachedGraph('third', DIGEST_A, bytes(3, 3), 4);

    expect((await listCachedGraphs()).map((graph) => graph.id)).toEqual(['third', 'first']);
    expect(await getCachedGraph('second', DIGEST_B, 2)).toBeNull();
  });

  it('refuses a graph that cannot fit the budget instead of evicting everything', async () => {
    await putCachedGraph('yolo11n', DIGEST_A, bytes(1, 1), 100);
    await expect(putCachedGraph('yolo11s', DIGEST_B, bytes(1, 2, 3, 4, 5), 4)).resolves.toBe(false);
    expect((await listCachedGraphs()).map((graph) => graph.id)).toEqual(['yolo11n']);
  });

  it('drops a single entry and every entry on request', async () => {
    await putCachedGraph('yolo11n', DIGEST_A, bytes(1), GRAPH_CACHE_BUDGET_BYTES);
    await putCachedGraph('yolo26n', DIGEST_B, bytes(2));
    await deleteCachedGraph('yolo11n');
    expect(await getCachedGraph('yolo11n', DIGEST_A, 1)).toBeNull();
    expect(await getCachedGraph('yolo26n', DIGEST_B, 1)).not.toBeNull();

    await clearCachedGraphs();
    expect(await listCachedGraphs()).toEqual([]);
    expect(await getCachedGraph('yolo26n', DIGEST_B, 1)).toBeNull();
  });

  it('clears the bundled graphs on a reset', async () => {
    await putCachedGraph('yolo11n', DIGEST_A, bytes(1, 2));
    await resetEngineData();
    expect(await listCachedGraphs()).toEqual([]);
    expect(await getCachedGraph('yolo11n', DIGEST_A, 2)).toBeNull();
  });

  it('stores an exact window of a larger buffer', async () => {
    const backing = new Uint8Array([0, 1, 2, 3, 4, 5]);
    const window = backing.subarray(2, 5);
    await putCachedGraph('yolo11n', DIGEST_A, window);
    const stored = await getCachedGraph('yolo11n', DIGEST_A, 3);
    expect(stored && Array.from(new Uint8Array(stored))).toEqual([2, 3, 4]);
  });
});
