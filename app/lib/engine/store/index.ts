/**
 * IndexedDB persistence for everything this browser keeps between visits.
 *
 * Two kinds of artifact live here:
 *
 * - `compiledModels` / `compiledBytes`: the `.tflite` this browser compiled from
 *   a `.pt`, kept next to its labels, task, input size and decoder;
 * - `graphCache` / `graphBytes`: a `.tflite` the build ships, downloaded once
 *   and kept under the manifest's SHA-256 so the next visit does not pay for it
 *   again.
 *
 * Schema version 2 added the graph cache; version 1 databases upgrade in place,
 * so a visitor who already compiled models keeps them.
 */

import { type DBSchema, type IDBPDatabase, openDB } from 'idb';
import type { CompiledModelMeta } from '../export/local-model';

export const ENGINE_DB_NAME = 'yolo-engine';
export const ENGINE_DB_VERSION = 2;

/** Bytes of bundled graphs kept on the device; least recently used go first. */
export const GRAPH_CACHE_BUDGET_BYTES = 128 * 1024 * 1024;

/** One cached bundled graph. The bytes live in `graphBytes` under the same id. */
export interface CachedGraphMeta {
  /** LiteRT manifest id (`yolo11n`, `yolo11n-pose`). */
  id: string;
  /** Manifest digest of the assembled `.tflite`; a new release changes it. */
  sha256: string;
  bytes: number;
  /** Last load that used the entry, for LRU eviction. */
  lastUsed: number;
}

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
  /** Bundled LiteRT graphs this browser already downloaded. */
  graphCache: {
    key: string;
    value: CachedGraphMeta;
    indexes: { 'by-used': number };
  };
  graphBytes: {
    key: string;
    value: ArrayBuffer;
  };
}

export type EngineDatabase = IDBPDatabase<EngineDb>;

let dbPromise: Promise<EngineDatabase> | null = null;

/**
 * Create everything a database needs, from whatever version it is at. Exported
 * so the upgrade path is testable without a browser.
 */
export function engineUpgrade(db: IDBPDatabase<EngineDb>, oldVersion: number): void {
  if (oldVersion < 1) {
    const store = db.createObjectStore('compiledModels', { keyPath: 'id' });
    store.createIndex('by-created', 'createdAt');
    db.createObjectStore('compiledBytes');
  }
  if (oldVersion < 2) {
    const graphs = db.createObjectStore('graphCache', { keyPath: 'id' });
    graphs.createIndex('by-used', 'lastUsed');
    db.createObjectStore('graphBytes');
  }
}

export function getEngineDb(): Promise<EngineDatabase> {
  if (dbPromise) return dbPromise;
  let opened: Promise<EngineDatabase>;
  const reset = () => {
    if (dbPromise === opened) dbPromise = null;
  };
  opened = openDB<EngineDb>(ENGINE_DB_NAME, ENGINE_DB_VERSION, {
    upgrade(db, oldVersion) {
      engineUpgrade(db, oldVersion);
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

/**
 * A stored bundled graph, or `null` when there is none for this digest and
 * length. A digest that does not match means the release replaced the file, so
 * the entry is dead weight and is not returned.
 */
export async function getCachedGraph(id: string, sha256: string, bytes: number): Promise<ArrayBuffer | null> {
  const db = await getEngineDb();
  const meta = await db.get('graphCache', id);
  if (!meta || meta.sha256 !== sha256 || meta.bytes !== bytes) return null;
  const stored = await db.get('graphBytes', id);
  if (!stored || stored.byteLength !== bytes) return null;
  try {
    // Touch the entry so the budget keeps what is actually being run.
    await db.put('graphCache', { ...meta, lastUsed: Date.now() });
  } catch {
    // A failed touch costs eviction order, not the bytes the caller needs.
  }
  return stored;
}

/** Exact-length copy: an `ArrayBuffer` view may be larger than its window. */
function exactBuffer(bytes: Uint8Array): ArrayBuffer {
  if (bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength) {
    return bytes.buffer as ArrayBuffer;
  }
  return bytes.slice().buffer;
}

async function writeGraphEntry(meta: CachedGraphMeta, bytes: ArrayBuffer): Promise<void> {
  const db = await getEngineDb();
  const tx = db.transaction(['graphCache', 'graphBytes'], 'readwrite');
  await tx.objectStore('graphCache').put(meta);
  await tx.objectStore('graphBytes').put(bytes, meta.id);
  await tx.done;
}

async function deleteGraphEntries(ids: string[]): Promise<void> {
  if (ids.length === 0) return;
  const db = await getEngineDb();
  const tx = db.transaction(['graphCache', 'graphBytes'], 'readwrite');
  for (const id of ids) {
    await tx.objectStore('graphCache').delete(id);
    await tx.objectStore('graphBytes').delete(id);
  }
  await tx.done;
}

/**
 * Keep the cache inside its budget, dropping the least recently used entries.
 * A read-only or full quota surfaces as a rejection; the caller ignores it
 * because eviction is housekeeping, not part of a load.
 */
async function enforceGraphBudget(budget: number): Promise<void> {
  const db = await getEngineDb();
  const metas = await db.getAll('graphCache');
  let total = metas.reduce((sum, meta) => sum + meta.bytes, 0);
  if (total <= budget) return;
  const doomed: string[] = [];
  for (const meta of metas.sort((a, b) => a.lastUsed - b.lastUsed)) {
    if (total <= budget) break;
    doomed.push(meta.id);
    total -= meta.bytes;
  }
  await deleteGraphEntries(doomed);
}

/**
 * Store a bundled graph under its manifest digest. Answers whether the bytes
 * are now cached; a full quota, private mode or a blocked upgrade is a "no"
 * the caller carries on from, never an error that fails the model load.
 */
export async function putCachedGraph(
  id: string,
  sha256: string,
  bytes: Uint8Array,
  budget: number = GRAPH_CACHE_BUDGET_BYTES,
): Promise<boolean> {
  // A graph that can never fit the budget is not worth a write that would
  // evict everything else and then drop itself.
  if (bytes.byteLength > budget) return false;
  const meta: CachedGraphMeta = { id, sha256, bytes: bytes.byteLength, lastUsed: Date.now() };
  const buffer = exactBuffer(bytes);
  try {
    await writeGraphEntry(meta, buffer);
  } catch {
    // Make room once: everything but this graph is expendable, and the retry
    // either fits or reports that this browser will not cache it.
    try {
      const db = await getEngineDb();
      const others = (await db.getAll('graphCache')).map((entry) => entry.id).filter((other) => other !== id);
      await deleteGraphEntries(others);
      await writeGraphEntry(meta, buffer);
    } catch {
      return false;
    }
  }
  try {
    await enforceGraphBudget(budget);
  } catch {
    // Housekeeping only; the entry itself is stored.
  }
  return true;
}

export async function listCachedGraphs(): Promise<CachedGraphMeta[]> {
  const db = await getEngineDb();
  const graphs = await db.getAll('graphCache');
  return graphs.sort((a, b) => b.lastUsed - a.lastUsed);
}

export async function deleteCachedGraph(id: string): Promise<void> {
  await deleteGraphEntries([id]);
}

export async function clearCachedGraphs(): Promise<void> {
  const db = await getEngineDb();
  const ids = (await db.getAll('graphCache')).map((meta) => meta.id);
  await deleteGraphEntries(ids);
}

export async function resetEngineData(): Promise<void> {
  const db = await getEngineDb();
  const tx = db.transaction(['compiledModels', 'compiledBytes', 'graphCache', 'graphBytes'], 'readwrite');
  for (const name of ['compiledModels', 'compiledBytes', 'graphCache', 'graphBytes'] as const) {
    await tx.objectStore(name).clear();
  }
  await tx.done;
}

export type { CompiledModelMeta } from '../export/local-model';
