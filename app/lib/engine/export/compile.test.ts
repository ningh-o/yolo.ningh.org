/**
 * The browser orchestration of the compile pipeline: import an uploaded `.pt`,
 * export it, and cache both metadata and bytes in `yolo-engine`.
 *
 * `fetch` is stubbed with the files in `public/engine`, so this exercises the
 * real graph path (manifest → graph JSON → weight parts) without a network.
 * The artifact itself is checked through `compiledModelBytes`, which is exactly
 * what the inference worker receives.
 */

import 'fake-indexeddb/auto';
import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { afterAll, afterEach, beforeEach, describe, expect, it } from 'vitest';
import { sha256Hex } from '@/lib/hash';
import { createCompiledModel, getCompiledModel, listCompiledModels, resetEngineData } from '../store';
import { compiledModelBytes, compilePtModel, findCompiledModelBySource, isQuotaFailure } from './compile';
import type { CompiledModelMeta } from './local-model';

const originalFetch = globalThis.fetch;

/**
 * Serve `/engine/...` from the checkout, so no test touches the network. The
 * importer also fetches `/engine/templates/<id>.json`, so the path below the
 * engine root is kept rather than just the file name.
 */
function stubEngineAssetsFetch(): void {
  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    const clean = url.split('?')[0] ?? '';
    const relative = clean.slice(clean.indexOf('/engine/') + '/engine/'.length);
    const bytes = await readFile(path.join(process.cwd(), 'public/engine', relative)).catch(() => null);
    if (!bytes) return new Response(null, { status: 404 });
    return new Response(new Uint8Array(bytes), {
      status: 200,
      headers: { 'content-type': relative.endsWith('.json') ? 'application/json' : 'application/octet-stream' },
    });
  }) as typeof fetch;
}

beforeEach(async () => {
  await resetEngineData();
});

afterEach(() => {
  globalThis.fetch = originalFetch;
});

afterAll(() => {
  globalThis.fetch = originalFetch;
});

describe('compilePtModel', () => {
  // The official checkpoints are fetched by `pnpm assets:fetch`, not committed;
  // a checkout without them skips this rather than failing.
  const ptFile = path.join(process.cwd(), '.assets-pt/yolov8n.pt');
  const hasPt = existsSync(ptFile);

  it.skipIf(!hasPt)(
    'compiles an uploaded official .pt and keeps its labels',
    async () => {
      stubEngineAssetsFetch();
      const bytes = await readFile(ptFile);
      const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      const result = await compilePtModel(buffer, 'yolov8n.pt');
      expect(result.reused).toBe(false);
      expect(result.meta).toMatchObject({
        source: 'pt',
        sourceName: 'yolov8n.pt',
        name: 'yolov8n',
        task: 'detect',
      });
      expect(result.meta.sourceSha256).toMatch(/^[0-9a-f]{64}$/);
      expect(result.meta.labels).toHaveLength(80);
      expect(result.meta.inputSize).toBe(640);
      const stored = await getCompiledModel(result.meta.id);
      expect(stored?.labels).toEqual(result.meta.labels);
      const artifact = await compiledModelBytes(result.meta.id);
      expect(new TextDecoder().decode(new Uint8Array(artifact).subarray(4, 8))).toBe('TFL3');

      // The same checkpoint uploaded again reuses the stored artifact instead
      // of writing a second full copy.
      const again = await compilePtModel(buffer.slice(0), 'renamed.pt');
      expect(again.reused).toBe(true);
      expect(again.meta.id).toBe(result.meta.id);
      expect(await listCompiledModels()).toHaveLength(1);
    },
    120_000,
  );

  it('rejects a file that is not an official-architecture checkpoint', async () => {
    stubEngineAssetsFetch();
    const text = new TextEncoder().encode('not a checkpoint');
    await expect(compilePtModel(text.slice().buffer, 'custom.pt')).rejects.toThrow();
  });

  it.skipIf(!hasPt)(
    'compiles fresh when a dedupe hit has short bytes',
    async () => {
      stubEngineAssetsFetch();
      const bytes = await readFile(ptFile);
      const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      const sourceSha256 = await sha256Hex(buffer);
      await createCompiledModel(
        {
          id: 'local_broken',
          name: 'Broken',
          sourceName: 'yolov8n.pt',
          source: 'pt',
          modelId: 'yolov8n',
          labels: Array.from({ length: 80 }, (_, index) => `class_${index}`),
          task: 'detect',
          inputSize: 640,
          decoder: 'yolov8',
          bytes: 999,
          createdAt: 1,
          sourceSha256,
        },
        new Uint8Array([1, 2, 3, 4]).buffer,
      );

      const result = await compilePtModel(buffer, 'yolov8n.pt');
      expect(result.reused).toBe(false);
      expect(result.meta.id).not.toBe('local_broken');
      expect(result.meta.bytes).toBeGreaterThan(4);
    },
    120_000,
  );
});

describe('storage quota failures', () => {
  it('recognises the browsers quota error names', () => {
    expect(isQuotaFailure({ name: 'QuotaExceededError' })).toBe(true);
    expect(isQuotaFailure({ name: 'UnknownError' })).toBe(true);
    expect(isQuotaFailure(new Error('boom'))).toBe(false);
    expect(isQuotaFailure(null)).toBe(false);
    expect(isQuotaFailure('QuotaExceededError')).toBe(false);
  });
});

describe('source dedupe', () => {
  const model = (id: string, sourceSha256: string): CompiledModelMeta => ({
    id,
    name: id,
    sourceName: 'x.pt',
    source: 'pt',
    modelId: 'yolov8n',
    labels: [],
    task: 'detect',
    inputSize: 640,
    decoder: 'yolov8',
    bytes: 1,
    createdAt: 0,
    sourceSha256,
  });

  it('finds a stored artifact by its source digest', () => {
    const digest = 'a'.repeat(64);
    const models = [model('local_a', 'b'.repeat(64)), model('local_b', digest)];
    expect(findCompiledModelBySource(models, digest)?.id).toBe('local_b');
    expect(findCompiledModelBySource(models, 'c'.repeat(64))).toBeUndefined();
  });
});

describe('compiled artifact loading', () => {
  it('rejects a missing record', async () => {
    await expect(compiledModelBytes('local_absent')).rejects.toThrow(/no longer stored/);
  });

  it('does not hand the worker bytes that disagree with the metadata', async () => {
    await createCompiledModel(
      {
        id: 'local_short',
        name: 'Short',
        sourceName: 'short.pt',
        source: 'pt',
        modelId: 'yolo11n',
        labels: ['a'],
        task: 'detect',
        inputSize: 640,
        decoder: 'yolov8',
        bytes: 128,
        createdAt: 4,
      },
      new Uint8Array([1, 2, 3, 4]).buffer,
    );
    await expect(compiledModelBytes('local_short')).rejects.toThrow(/compile it again/);
  });
});
