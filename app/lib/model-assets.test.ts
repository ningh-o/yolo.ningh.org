import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LITERT_MANIFEST_FORMAT } from './inference/litert-assets';

const MANIFEST = {
  format: LITERT_MANIFEST_FORMAT,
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

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as unknown as Response;
}

describe('litert manifest cache', () => {
  beforeEach(() => {
    vi.resetModules();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('does not cache a failed fetch and retries on the next call', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({}, 503))
      .mockResolvedValueOnce(jsonResponse(MANIFEST));
    vi.stubGlobal('fetch', fetchMock);
    const { loadLitertManifest } = await import('./model-assets');

    await expect(loadLitertManifest()).resolves.toBeNull();
    const manifest = await loadLitertManifest();
    expect(manifest?.models.map((model) => model.id)).toEqual(['yolo11n']);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('does not cache a network rejection and retries on the next call', async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValueOnce(new TypeError('Failed to fetch'))
      .mockResolvedValueOnce(jsonResponse(MANIFEST));
    vi.stubGlobal('fetch', fetchMock);
    const { loadLitertManifest } = await import('./model-assets');

    await expect(loadLitertManifest()).resolves.toBeNull();
    await expect(loadLitertManifest()).resolves.toMatchObject({ inputSize: 640 });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('treats a malformed manifest as a failed read', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(jsonResponse({ format: 'something-else' }))
      .mockResolvedValueOnce(jsonResponse(MANIFEST));
    vi.stubGlobal('fetch', fetchMock);
    const { loadLitertManifest } = await import('./model-assets');

    await expect(loadLitertManifest()).resolves.toBeNull();
    await expect(loadLitertManifest()).resolves.not.toBeNull();
  });

  it('caches one successful parse for the tab', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(MANIFEST));
    vi.stubGlobal('fetch', fetchMock);
    const { loadLitertManifest } = await import('./model-assets');

    const first = await loadLitertManifest();
    const second = await loadLitertManifest();
    expect(second).toBe(first);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
