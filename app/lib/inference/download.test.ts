import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchParts, INTEGRITY_ERROR, verifyModelBytes } from './download';

/** A minimal Response stand-in: only the fields the downloader reads. */
function response(body: Uint8Array | null, status: number): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    body: null,
    arrayBuffer: async () => body!.buffer,
  } as unknown as Response;
}

const PART = 'https://example.test/litert/yolo11s.tflite.part-00';

function streamResponse(chunks: Uint8Array[], status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    body: new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        controller.close();
      },
    }),
  } as unknown as Response;
}

describe('fetchParts', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('retries a 5xx response and succeeds on the next attempt', async () => {
    const payload = new Uint8Array([1, 2, 3, 4]);
    const fetchMock = vi.fn().mockResolvedValueOnce(response(null, 503)).mockResolvedValueOnce(response(payload, 200));
    vi.stubGlobal('fetch', fetchMock);

    const bytes = await fetchParts({ parts: [PART], totalBytes: payload.byteLength });
    expect(Array.from(bytes)).toEqual([1, 2, 3, 4]);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('retries a network rejection and then fails with the stable sentence', async () => {
    const fetchMock = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'));
    vi.stubGlobal('fetch', fetchMock);

    await expect(fetchParts({ parts: [PART], totalBytes: 4 })).rejects.toThrow(
      'Could not download yolo11s.tflite.part-00 (network).',
    );
    // One initial attempt plus two retries.
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it('does not retry a permanent 4xx and names the file', async () => {
    const fetchMock = vi.fn().mockResolvedValue(response(null, 404));
    vi.stubGlobal('fetch', fetchMock);

    await expect(fetchParts({ parts: [PART], totalBytes: 4 })).rejects.toThrow(
      'Could not download yolo11s.tflite.part-00 (HTTP 404).',
    );
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('rejects a short reassembly as an integrity failure', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(new Uint8Array([1, 2, 3]), 200)));

    await expect(fetchParts({ parts: [PART], totalBytes: 4 })).rejects.toThrow(INTEGRITY_ERROR);
  });

  it('streams every part, concatenates them and reports the final total', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(streamResponse([new Uint8Array([1, 2]), new Uint8Array([3])]))
      .mockResolvedValueOnce(streamResponse([new Uint8Array([4])]));
    vi.stubGlobal('fetch', fetchMock);
    const progress: Array<[number, number]> = [];

    const bytes = await fetchParts({
      parts: [PART, `${PART}-01`],
      totalBytes: 4,
      onProgress: (loaded, total) => progress.push([loaded, total]),
    });

    expect(Array.from(bytes)).toEqual([1, 2, 3, 4]);
    expect(progress.at(-1)).toEqual([4, 4]);
  });
});

describe('verifyModelBytes', () => {
  it('accepts the manifest digest and rejects any other bytes', async () => {
    const bytes = new Uint8Array([1, 2, 3]);
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const sha256 = Array.from(new Uint8Array(digest))
      .map((byte) => byte.toString(16).padStart(2, '0'))
      .join('');

    await expect(verifyModelBytes(bytes, 3, sha256)).resolves.toBeUndefined();
    await expect(verifyModelBytes(bytes, 3, 'b'.repeat(64))).rejects.toThrow(INTEGRITY_ERROR);
    await expect(verifyModelBytes(bytes, 4, sha256)).rejects.toThrow(INTEGRITY_ERROR);
  });
});
