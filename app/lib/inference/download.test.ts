import { afterEach, describe, expect, it, vi } from 'vitest';
import { DOWNLOAD_ATTEMPTS, downloadHttpError, fetchParts, INTEGRITY_ERROR, verifyModelBytes } from './download';

const PART = 'https://example.test/litert/yolo11s.tflite.part-00';

/** A minimal Response stand-in: only the fields the downloader reads. */
function response(body: Uint8Array | null, status: number, headers: Record<string, string> = {}): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers(headers),
    body: null,
    arrayBuffer: async () => body!.buffer,
  } as unknown as Response;
}

function streamResponse(chunks: Uint8Array[], status = 200, headers: Record<string, string> = {}): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers(headers),
    body: new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        controller.close();
      },
    }),
  } as unknown as Response;
}

/**
 * A body that delivers its chunks and then never ends, so only the stall
 * watchdog can finish it. Aborting the attempt errors the stream, exactly as a
 * real fetch body behaves.
 */
function stallingResponse(chunks: Uint8Array[], signal: AbortSignal | undefined): Response {
  return {
    ok: true,
    status: 200,
    headers: new Headers({ 'accept-ranges': 'bytes', etag: '"v1"' }),
    body: new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        signal?.addEventListener('abort', () => {
          try {
            controller.error(new DOMException('Aborted', 'AbortError'));
          } catch {
            // The stream already finished; nothing to abort.
          }
        });
      },
    }),
  } as unknown as Response;
}

/** A body that delivers its chunks and then fails mid-stream. */
function brokenResponse(chunks: Uint8Array[], status = 200, headers: Record<string, string> = {}): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers(headers),
    body: new ReadableStream({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        setTimeout(() => controller.error(new TypeError('connection reset')), 0);
      },
    }),
  } as unknown as Response;
}

function rangeHeaders(init: RequestInit | undefined): Record<string, string> {
  const headers = new Headers(init?.headers);
  const out: Record<string, string> = {};
  headers.forEach((value, key) => {
    out[key] = value;
  });
  return out;
}

function rangeStart(init: RequestInit | undefined): number {
  const value = new Headers(init?.headers).get('range');
  const match = value?.match(/bytes=(\d+)-/);
  return match?.[1] !== undefined ? Number(match[1]) : 0;
}

describe('fetchParts', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    vi.useRealTimers();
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
    expect(fetchMock).toHaveBeenCalledTimes(DOWNLOAD_ATTEMPTS);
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

  it('aborts a silent attempt and resumes the part with a range request', async () => {
    vi.useFakeTimers();
    const first = new Uint8Array([1, 2]);
    const second = new Uint8Array([3, 4]);
    const calls: RequestInit[] = [];
    let attempt = 0;
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      calls.push(init ?? {});
      attempt += 1;
      if (attempt === 1) return Promise.resolve(stallingResponse([first], init?.signal ?? undefined));
      return Promise.resolve(
        streamResponse([second], 206, {
          'accept-ranges': 'bytes',
          'content-range': 'bytes 2-3/4',
        }),
      );
    });
    vi.stubGlobal('fetch', fetchMock);

    let result: Uint8Array | null = null;
    const run = fetchParts({ parts: [PART], totalBytes: 4, stallMs: 1_000 }).then((bytes) => {
      result = bytes;
    });
    // The first attempt delivers two bytes and then goes quiet.
    await vi.advanceTimersByTimeAsync(1_000);
    await vi.advanceTimersByTimeAsync(1_000);
    await run;

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(rangeHeaders(calls[0])).toEqual({});
    expect(rangeHeaders(calls[1])).toEqual({ range: 'bytes=2-', 'if-range': '"v1"' });
    expect(Array.from(result!)).toEqual([1, 2, 3, 4]);
  });

  it('restarts a part when the host ignores the range request', async () => {
    vi.useFakeTimers();
    const calls: RequestInit[] = [];
    let attempt = 0;
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      calls.push(init ?? {});
      attempt += 1;
      if (attempt === 1)
        return Promise.resolve(brokenResponse([new Uint8Array([1, 2])], 200, { 'accept-ranges': 'bytes' }));
      // A 200 answer to `Range` means "here is the whole file".
      return Promise.resolve(streamResponse([new Uint8Array([1, 2, 3, 4])], 200, { 'accept-ranges': 'bytes' }));
    });
    vi.stubGlobal('fetch', fetchMock);
    const progress: number[] = [];

    const run = fetchParts({
      parts: [PART],
      totalBytes: 4,
      onProgress: (loaded) => progress.push(loaded),
    });
    await vi.advanceTimersByTimeAsync(1_000);
    const bytes = await run;

    expect(rangeHeaders(calls[1])).toEqual({ range: 'bytes=2-' });
    // The partial buffer was dropped, not concatenated with the full body.
    expect(Array.from(bytes)).toEqual([1, 2, 3, 4]);
    expect(progress).toContain(0);
  });

  it('never gives up while a slow part keeps making progress', async () => {
    vi.useFakeTimers();
    const pieces = [new Uint8Array([0, 1]), new Uint8Array([2, 3]), new Uint8Array([4, 5])];
    const calls: RequestInit[] = [];
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      calls.push(init ?? {});
      const start = rangeStart(init);
      if (start >= 6) return Promise.resolve(response(null, 416));
      return Promise.resolve(
        brokenResponse([pieces[start / 2]!], 206, {
          'accept-ranges': 'bytes',
          'content-range': `bytes ${start}-${start + 1}/6`,
        }),
      );
    });
    vi.stubGlobal('fetch', fetchMock);

    const run = fetchParts({ parts: [PART], totalBytes: 6 });
    // Every failure delivered two bytes, so the attempt budget never runs out.
    await vi.advanceTimersByTimeAsync(5_000);
    const bytes = await run;

    expect(Array.from(bytes)).toEqual([0, 1, 2, 3, 4, 5]);
    expect(calls.map(rangeStart)).toEqual([0, 2, 4, 6]);
  });

  it('names a silent connection instead of blaming the network', async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      'fetch',
      vi.fn((_url: string, init?: RequestInit) => Promise.resolve(stallingResponse([], init?.signal ?? undefined))),
    );

    const run = fetchParts({ parts: [PART], totalBytes: 4, stallMs: 500 });
    const failure = expect(run).rejects.toThrow('Could not download yolo11s.tflite.part-00 (no data received).');
    // Three silent attempts with the retry delays between them.
    await vi.advanceTimersByTimeAsync(5_000);
    await failure;
  });

  it('caps retries on a non-resumable host that keeps dropping mid-stream', async () => {
    vi.useFakeTimers();
    const calls: RequestInit[] = [];
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      calls.push(init ?? {});
      // No `Accept-Ranges` header, matching Cloudflare Workers static assets.
      return Promise.resolve(brokenResponse([new Uint8Array([1, 2])], 200, { etag: '"v1"' }));
    });
    vi.stubGlobal('fetch', fetchMock);

    const run = fetchParts({ parts: [PART], totalBytes: 4 });
    const failure = expect(run).rejects.toThrow('Could not download yolo11s.tflite.part-00 (network).');
    await vi.advanceTimersByTimeAsync(5_000);
    await failure;

    expect(fetchMock).toHaveBeenCalledTimes(DOWNLOAD_ATTEMPTS);
    // Never sends Range headers to a host that did not advertise byte ranges.
    expect(calls.map(rangeHeaders)).toEqual([{}, {}, {}]);
  });

  it('caps retries when a host advertises ranges but answers 200 and drops mid-stream', async () => {
    vi.useFakeTimers();
    const calls: RequestInit[] = [];
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      calls.push(init ?? {});
      return Promise.resolve(brokenResponse([new Uint8Array([1, 2])], 200, { 'accept-ranges': 'bytes', etag: '"v1"' }));
    });
    vi.stubGlobal('fetch', fetchMock);

    const run = fetchParts({ parts: [PART], totalBytes: 4 });
    const failure = expect(run).rejects.toThrow('Could not download yolo11s.tflite.part-00 (network).');
    await vi.advanceTimersByTimeAsync(5_000);
    await failure;

    // Attempt 1 records the range header; attempt 2 probes Range and learns the
    // host ignores it (200 for the same ETag); subsequent retries stop sending Range.
    expect(fetchMock).toHaveBeenCalledTimes(DOWNLOAD_ATTEMPTS + 1);
    expect(rangeHeaders(calls[1])).toEqual({ range: 'bytes=2-', 'if-range': '"v1"' });
    expect(rangeHeaders(calls[2])).toEqual({});
  });
});

describe('download errors', () => {
  it('names the file and the status for a permanent failure', () => {
    expect(downloadHttpError(PART, 404).message).toBe('Could not download yolo11s.tflite.part-00 (HTTP 404).');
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
