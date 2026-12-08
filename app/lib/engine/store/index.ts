/**
 * IndexedDB persistence for the models this browser compiled.
 *
 * Uploaded `.pt` artifacts compiled to `.tflite` for LiteRT live here, in their
 * own database.
 */

import { type DBSchema, type IDBPDatabase, openDB } from 'idb';
import type { CompiledModelMeta } from '../export/local-model';

interface EngineDb extends DBSchema {
  /** Uploaded `.pt` artifacts compiled to `.tflite` for LiteRT. */
  compiledModels: {
    key: string;
    value: CompiledModelMeta;
    indexes: { 'by-created': number };
  };
  compiledBytes: {
    key: string;
    value: ArrayBuffer;
  };
}

export type EngineDatabase = IDBPDatabase<EngineDb>;

let dbPromise: Promise<EngineDatabase> | null = null;

export function getEngineDb(): Promise<EngineDatabase> {
  if (dbPromise) return dbPromise;
  let opened: Promise<EngineDatabase>;
  const reset = () => {
    if (dbPromise === opened) dbPromise = null;
  };
  opened = openDB<EngineDb>('yolo-engine', 1, {
    upgrade(db) {
      const store = db.createObjectStore('compiledModels', { keyPath: 'id' });
      store.createIndex('by-created', 'createdAt');
      db.createObjectStore('compiledBytes');
    },
    blocked() {
      // Another tab holds the old schema; the open only settles once it closes.
    },
    blocking() {
      // A newer tab is upgrading: release this connection and reopen lazily.
      void opened.then((db) => db.close()).catch(() => undefined);
      reset();
    },
    terminated() {
      reset();
    },
  });
  dbPromise = opened;
  // A transient open failure (blocked upgrade, private mode) must not poison
  // every later call for the rest of the tab's life.
  opened.catch(reset);
  return opened;
}

export async function createCompiledModel(meta: CompiledModelMeta, bytes: ArrayBuffer): Promise<void> {
  const db = await getEngineDb();
  const tx = db.transaction(['compiledModels', 'compiledBytes'], 'readwrite');
  await tx.objectStore('compiledModels').put(meta);
  await tx.objectStore('compiledBytes').put(bytes, meta.id);
  await tx.done;
}

export async function listCompiledModels(): Promise<CompiledModelMeta[]> {
  const db = await getEngineDb();
  const models = await db.getAll('compiledModels');
  return models.sort((a, b) => b.createdAt - a.createdAt);
}

export async function getCompiledModel(id: string): Promise<CompiledModelMeta | undefined> {
  const db = await getEngineDb();
  return db.get('compiledModels', id);
}

export async function getCompiledModelBytes(id: string): Promise<ArrayBuffer | undefined> {
  const db = await getEngineDb();
  return db.get('compiledBytes', id);
}

export async function deleteCompiledModel(id: string): Promise<void> {
  const db = await getEngineDb();
  const tx = db.transaction(['compiledModels', 'compiledBytes'], 'readwrite');
  await tx.objectStore('compiledModels').delete(id);
  await tx.objectStore('compiledBytes').delete(id);
  await tx.done;
}

export async function resetEngineData(): Promise<void> {
  const db = await getEngineDb();
  const tx = db.transaction(['compiledModels', 'compiledBytes'], 'readwrite');
  for (const name of ['compiledModels', 'compiledBytes'] as const) {
    await tx.objectStore(name).clear();
  }
  await tx.done;
}

export type { CompiledModelMeta } from '../export/local-model';
