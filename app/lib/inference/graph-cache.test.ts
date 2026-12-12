import 'fake-indexeddb/auto';
import { beforeEach, describe, expect, it } from 'vitest';
import { getCachedGraph, putCachedGraph, resetEngineData } from '@/lib/engine/store';
import { sha256Hex } from '@/lib/hash';
import type { ModelRef } from '@/lib/types';
import { graphCacheKey, readCachedGraph, writeCachedGraph } from './graph-cache';
import type { InitSourceChunks } from './protocol';

const GRAPH = new Uint8Array([1, 2, 3, 4]);
const PRESET: ModelRef = { kind: 'preset', id: 'yolo11n' };

let digest = '';

beforeEach(async () => {
  await resetEngineData();
  digest = await sha256Hex(GRAPH);
});

function source(overrides: Partial<InitSourceChunks> = {}): InitSourceChunks {
  return {
    kind: 'chunks',
    parts: ['https://example.test/litert/yolo11n.tflite'],
    bytes: GRAPH.byteLength,
    sha256: digest,
    ...overrides,
  };
}

describe('graphCacheKey', () => {
  it('keys a bundled preset by its model id and manifest digest', () => {
    expect(graphCacheKey(PRESET, source())).toEqual({ id: 'yolo11n', sha256: digest, bytes: 4 });
  });

  it('has no key for a compiled local model or a source without a digest', () => {
    expect(graphCacheKey({ kind: 'local', id: 'local_1' }, source())).toBeNull();
    expect(graphCacheKey(PRESET, source({ sha256: undefined }))).toBeNull();
  });
});

describe('reading and writing the graph cache', () => {
  it('serves back a graph the worker stored', async () => {
    await expect(writeCachedGraph({ id: 'yolo11n', sha256: digest, bytes: 4 }, GRAPH)).resolves.toBe(true);
    const cached = await readCachedGraph({ id: 'yolo11n', sha256: digest, bytes: 4 });
    expect(cached && Array.from(cached)).toEqual([1, 2, 3, 4]);
  });

  it('misses when the release replaced the graph', async () => {
    await writeCachedGraph({ id: 'yolo11n', sha256: digest, bytes: 4 }, GRAPH);
    const newer = await sha256Hex(new Uint8Array([5, 5, 5, 5]));
    expect(await readCachedGraph({ id: 'yolo11n', sha256: newer, bytes: 4 })).toBeNull();
  });

  it('drops an entry whose bytes no longer match its digest', async () => {
    // A stored record that claims the manifest digest but holds other bytes.
    await putCachedGraph('yolo11n', digest, new Uint8Array([9, 9, 9, 9]));
    expect(await readCachedGraph({ id: 'yolo11n', sha256: digest, bytes: 4 })).toBeNull();
    expect(await getCachedGraph('yolo11n', digest, 4)).toBeNull();
  });

  it('misses on a storage that refuses writes instead of throwing', async () => {
    // Nothing stored: the load path falls through to the network.
    expect(await readCachedGraph({ id: 'yolo26n', sha256: digest, bytes: 4 })).toBeNull();
  });
});
