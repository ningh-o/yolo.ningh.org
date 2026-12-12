/**
 * The bundled-graph cache the inference worker reads before the network.
 *
 * A `.tflite` this build ships is downloaded once per browser: the second load
 * reads it from `yolo-engine` and hands the bytes straight to LiteRT. The key is
 * the manifest's SHA-256, so a release that replaces a graph invalidates the old
 * copy instead of compiling stale weights, and a stored byte string that fails
 * its own digest is dropped and downloaded again.
 *
 * Everything here is best effort in the caching direction only: a browser that
 * refuses IndexedDB (private mode, blocked storage, full quota) still loads the
 * model from the network, it simply does not remember it.
 */

import { deleteCachedGraph, getCachedGraph, putCachedGraph } from '@/lib/engine/store';
import { sha256Hex } from '@/lib/hash';
import type { ModelRef } from '@/lib/types';
import type { InitSourceChunks } from './protocol';

export interface GraphCacheKey {
  /** Manifest id, which is also the `preset` model ref id. */
  id: string;
  sha256: string;
  /** Assembled `.tflite` length declared by the manifest. */
  bytes: number;
}

/** A cache identity for a bundled graph; `null` when the source is not one. */
export function graphCacheKey(ref: ModelRef, source: InitSourceChunks): GraphCacheKey | null {
  if (ref.kind !== 'preset' || !source.sha256) return null;
  return { id: ref.id, sha256: source.sha256, bytes: source.bytes };
}

/**
 * The cached graph for this key, verified against the manifest digest. Answers
 * `null` for a miss, a replaced release, a short write or a storage failure; the
 * caller's next step is the same in every case, so they are not distinguished.
 */
export async function readCachedGraph(key: GraphCacheKey): Promise<Uint8Array | null> {
  try {
    const stored = await getCachedGraph(key.id, key.sha256, key.bytes);
    if (!stored) return null;
    const bytes = new Uint8Array(stored);
    const digest = await sha256Hex(bytes);
    if (digest !== key.sha256) {
      // Corruption or a half-written entry: never compile bytes we cannot prove.
      await deleteCachedGraph(key.id).catch(() => undefined);
      return null;
    }
    return bytes;
  } catch {
    return null;
  }
}

/** Store a graph the worker just downloaded and verified. Never throws. */
export async function writeCachedGraph(key: GraphCacheKey, bytes: Uint8Array): Promise<boolean> {
  try {
    return await putCachedGraph(key.id, key.sha256, bytes);
  } catch {
    return false;
  }
}
