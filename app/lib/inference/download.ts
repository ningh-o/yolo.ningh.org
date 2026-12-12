/**
 * Model-part downloads shared by the worker and the LiteRT bootstrap.
 *
 * A split graph is fetched part by part and concatenated in manifest order. Two
 * rules keep a slow connection from being mistaken for a dead one:
 *
 * - the watchdog measures *silence*, not speed. An attempt that delivers no
 *   bytes for `STALL_TIMEOUT_MS` is aborted; a 20 MB part on a slow link is
 *   never cancelled for being slow.
 * - when the host serves byte ranges, a retry resumes where the aborted attempt
 *   stopped (`Range: bytes=N-`) so a dropped connection does not restart the
 *   file, and kept forward progress refreshes the retry budget. On hosts
 *   without range support, retries restart from byte zero and stop after
 *   `DOWNLOAD_ATTEMPTS` failures. The assembled bytes are still checked against
 *   the manifest's length and SHA-256, so a resume can never compile a mixture
 *   of two releases.
 *
 * A 4xx is permanent. Progress is throttled to fewer than 10 posts per second.
 */

import { sha256Hex } from '@/lib/hash';

export const INTEGRITY_ERROR = 'The model download failed its integrity check.';

/** Abort an attempt that delivered nothing for this long; the retry resumes. */
export const STALL_TIMEOUT_MS = 20_000;

/** Consecutive silent attempts before a part is reported as failed. */
export const DOWNLOAD_ATTEMPTS = 3;

const RETRY_DELAY_MS = 200;
const PROGRESS_INTERVAL_MS = 100;

export interface FetchPartsOptions {
  parts: string[];
  totalBytes: number;
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number) => void;
  /** Per-attempt silence budget; tests shorten it. */
  stallMs?: number;
}

/** A failure worth retrying, carrying which sentence the last attempt earns. */
class RetryableFailure extends Error {
  constructor(readonly kind: 'network' | 'stalled') {
    super(kind);
    this.name = 'RetryableFailure';
  }
}

/** A 4xx: the file is gone or forbidden, and a retry would ask the same question. */
class PermanentFailure extends Error {
  constructor(readonly failure: Error) {
    super(failure.message);
    this.name = 'PermanentFailure';
  }
}

function fileName(url: string): string {
  const withoutQuery = url.split(/[?#]/, 1)[0] ?? url;
  const name = withoutQuery.slice(withoutQuery.lastIndexOf('/') + 1);
  return name || url;
}

export function downloadHttpError(url: string, status: number): Error {
  return new Error(`Could not download ${fileName(url)} (HTTP ${status}).`);
}

export function downloadNetworkError(url: string): Error {
  return new Error(`Could not download ${fileName(url)} (network).`);
}

/** The connection went quiet: distinct from a refused one, same retry advice. */
export function downloadStalledError(url: string): Error {
  return new Error(`Could not download ${fileName(url)} (no data received).`);
}

function abortError(): Error {
  const error = new Error('The download was aborted.');
  error.name = 'AbortError';
  return error;
}

function waitForRetry(attempt: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS * attempt));
}

function concat(chunks: Uint8Array[], length: number): Uint8Array {
  const merged = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

/** Response headers, tolerant of the minimal stand-ins the tests supply. */
function header(response: Response, name: string): string | null {
  const headers = (response as { headers?: Headers }).headers;
  return typeof headers?.get === 'function' ? headers.get(name) : null;
}

function contentRangeStart(response: Response): number | null {
  const value = header(response, 'content-range');
  const match = value?.match(/^bytes\s+(\d+)-/i);
  return match?.[1] !== undefined ? Number(match[1]) : null;
}

interface PartBuffer {
  chunks: Uint8Array[];
  loaded: number;
}

/** Read a response body into the part buffer, re-arming the watchdog per chunk. */
async function appendBody(response: Response, state: PartBuffer, onAppend: () => void, arm: () => void): Promise<void> {
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    state.chunks.push(bytes);
    state.loaded += bytes.byteLength;
    onAppend();
    return;
  }
  const reader = response.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value || value.byteLength === 0) continue;
      arm();
      state.chunks.push(value);
      state.loaded += value.byteLength;
      onAppend();
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // The stream is already errored; the outer catch classifies the failure.
    }
  }
}

/**
 * Download one part, resuming with `Range` when the host supports it. Bytes
 * received before a failure are kept and the next attempt asks for the
 * remainder; a host without range support (or one that ignores the range or
 * serves a different file, which `If-Range` catches) restarts the part from
 * byte zero, and the progress report restarts with it.
 */
async function fetchPart(
  url: string,
  signal: AbortSignal | undefined,
  onChunk: (loaded: number) => void,
  stallMs: number,
): Promise<Uint8Array> {
  const state: PartBuffer = { chunks: [], loaded: 0 };
  let etag: string | null = null;
  let resumable = false;
  let highWater = 0;
  let misses = 0;
  let lastFailure: 'network' | 'stalled' = 'network';

  const reset = () => {
    state.chunks = [];
    state.loaded = 0;
    onChunk(0);
  };

  for (;;) {
    misses += 1;
    let restarted = false;
    let stalled = false;
    const attempt = new AbortController();
    const abort = () => attempt.abort();
    if (signal?.aborted) throw abortError();
    signal?.addEventListener('abort', abort, { once: true });

    let stallTimer: ReturnType<typeof setTimeout> | undefined;
    const arm = () => {
      if (stallTimer !== undefined) clearTimeout(stallTimer);
      stallTimer = setTimeout(() => {
        stalled = true;
        attempt.abort();
      }, stallMs);
    };
    const disarm = () => {
      if (stallTimer !== undefined) clearTimeout(stallTimer);
      stallTimer = undefined;
    };

    try {
      // Nothing to resume from on a host without ranges: start the file over so
      // the next attempt is not sent a meaningless offset.
      if (state.loaded > 0 && !resumable) {
        reset();
        restarted = true;
      }
      const resuming = state.loaded > 0;
      const headers = new Headers();
      if (resuming) {
        headers.set('Range', `bytes=${state.loaded}-`);
        if (etag) headers.set('If-Range', etag);
      }
      arm();
      const init: RequestInit = { signal: attempt.signal };
      if (resuming) init.headers = headers;
      const response = await fetch(url, init);

      if (response.status === 416 && state.loaded > 0) {
        // The host has nothing past what we hold; the length check upstream
        // decides whether the part was already complete.
        return concat(state.chunks, state.loaded);
      }
      if (!response.ok) {
        if (response.status < 500) throw new PermanentFailure(downloadHttpError(url, response.status));
        throw new RetryableFailure('network');
      }

      const responseEtag = header(response, 'etag');
      const etagChanged = Boolean(etag && responseEtag && responseEtag !== etag);
      etag = responseEtag ?? etag;
      const ranges = header(response, 'accept-ranges')?.toLowerCase().includes('bytes') ?? false;
      resumable = resumable || ranges || response.status === 206;
      if (state.loaded > 0 && (response.status !== 206 || contentRangeStart(response) !== state.loaded)) {
        // The host ignored the range or the file changed under us: this body
        // starts at byte zero. Stop advertising range support if the host
        // ignored our range for the same entity.
        if (resuming && !etagChanged) resumable = false;
        reset();
        restarted = true;
      }

      await appendBody(response, state, () => onChunk(state.loaded), arm);
      disarm();
      return concat(state.chunks, state.loaded);
    } catch (error) {
      disarm();
      if (signal?.aborted) throw abortError();
      if (error instanceof PermanentFailure) throw error.failure;
      if (stalled) lastFailure = 'stalled';
      else if (error instanceof RetryableFailure) lastFailure = error.kind;
      else lastFailure = 'network';
      // Only *kept* forward progress buys a fresh retry budget: a resumable
      // link that keeps trickling is never given up on, while a non-resumable
      // host that drops mid-stream stops after `DOWNLOAD_ATTEMPTS` restarts.
      if (resumable && !restarted && state.loaded > highWater) {
        highWater = state.loaded;
        misses = 0;
      }
      if (misses >= DOWNLOAD_ATTEMPTS) {
        throw lastFailure === 'stalled' ? downloadStalledError(url) : downloadNetworkError(url);
      }
      await waitForRetry(Math.max(1, misses));
    } finally {
      signal?.removeEventListener('abort', abort);
    }
  }
}

/** Download and concatenate every part; the result must fill the declared length. */
export async function fetchParts(options: FetchPartsOptions): Promise<Uint8Array> {
  const { parts, totalBytes, signal, onProgress } = options;
  const stallMs = options.stallMs ?? STALL_TIMEOUT_MS;
  const chunks: Uint8Array[] = [];
  let completed = 0;
  let lastReport = Number.NEGATIVE_INFINITY;
  const report = (loaded: number, force = false) => {
    if (!onProgress) return;
    const now = performance.now();
    if (!force && now - lastReport < PROGRESS_INTERVAL_MS) return;
    lastReport = now;
    onProgress(loaded, totalBytes);
  };

  for (const part of parts) {
    const partStart = completed;
    const bytes = await fetchPart(part, signal, (loaded) => report(partStart + loaded), stallMs);
    chunks.push(bytes);
    completed += bytes.byteLength;
    report(completed, true);
  }
  if (completed !== totalBytes) throw new Error(INTEGRITY_ERROR);
  return concat(chunks, completed);
}

/** Check the assembled graph against the manifest's byte count and digest. */
export async function verifyModelBytes(bytes: Uint8Array, expectedBytes: number, sha256?: string): Promise<void> {
  if (bytes.byteLength !== expectedBytes) throw new Error(INTEGRITY_ERROR);
  if (!sha256) return;
  const digest = await sha256Hex(bytes);
  if (digest !== sha256) throw new Error(INTEGRITY_ERROR);
}
