import 'fake-indexeddb/auto';
import { IDBFactory } from 'fake-indexeddb';
import { openDB } from 'idb';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/**
 * Schema v2 added the bundled-graph cache. A visitor who already compiled a
 * model has a version-1 database, and the upgrade must keep those artifacts
 * instead of failing the open (which would hide every compiled model).
 */

const OLD_META = {
  id: 'local_v1',
  name: 'Compiled before the cache',
  sourceName: 'yolov8n.pt',
  source: 'pt',
  modelId: 'yolov8n',
  labels: ['a'],
  task: 'detect',
  inputSize: 640,
  decoder: 'yolov8',
  bytes: 2,
  createdAt: 7,
} as const;

async function openVersionOne(): Promise<void> {
  const db = await openDB('yolo-engine', 1, {
    upgrade(database) {
      const store = database.createObjectStore('compiledModels', { keyPath: 'id' });
      store.createIndex('by-created', 'createdAt');
      database.createObjectStore('compiledBytes');
    },
  });
  await db.put('compiledModels', OLD_META);
  await db.put('compiledBytes', new Uint8Array([1, 2]).buffer, OLD_META.id);
  db.close();
}

describe('engine database upgrade', () => {
  beforeEach(() => {
    // A private factory keeps this suite's databases away from every other one.
    vi.stubGlobal('indexedDB', new IDBFactory());
    vi.resetModules();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('adds the graph cache to a version-1 database and keeps its compiled models', async () => {
    await openVersionOne();

    const store = await import('./index');
    const db = await store.getEngineDb();

    expect(db.version).toBe(store.ENGINE_DB_VERSION);
    expect(Array.from(db.objectStoreNames).sort()).toEqual([
      'compiledBytes',
      'compiledModels',
      'graphBytes',
      'graphCache',
    ]);
    expect(await store.listCompiledModels()).toMatchObject([{ id: OLD_META.id, labels: ['a'] }]);
    expect((await store.getCompiledModelBytes(OLD_META.id))?.byteLength).toBe(2);
    // The new store is usable right away.
    expect(await store.putCachedGraph('yolo11n', 'a'.repeat(64), new Uint8Array([3]))).toBe(true);
  });
});
