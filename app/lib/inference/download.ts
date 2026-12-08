/**
 * Model-part downloads shared by the worker and the LiteRT bootstrap.
 *
 * A split graph is fetched part by part and concatenated in manifest order. A
 * transient network or 5xx failure is retried twice before surfacing one of
 * the stable user-facing messages below; a 4xx is permanent. Progress is
 * throttled to fewer than 10 posts per second so a large graph does not
 * re-render the page for every 16 KB chunk.
 */

import { sha256Hex } from '@/lib/hash';

export const INTEGRITY_ERROR = 'The model download failed its integrity check.';

/** One initial attempt plus two retries for network errors and 5xx responses. */
const DOWNLOAD_ATTEMPTS = 3;
const RETRY_DELAY_MS = 200;
const PROGRESS_INTERVAL_MS = 100;

export interface FetchPartsOptions {
  parts: string[];
  totalBytes: number;
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number) => void;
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

function isAbort(error: unknown, signal?: AbortSignal): boolean {
  return signal?.aborted === true || (error instanceof Error && error.name === 'AbortError');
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

async function readBody(response: Response, onChunk: (loaded: number) => void): Promise<Uint8Array> {
  if (!response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    onChunk(bytes.byteLength);
    return bytes;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onChunk(loaded);
    }
  }
  return concat(chunks, loaded);
}

async function fetchPart(
  url: string,
  signal: AbortSignal | undefined,
  onChunk: (loaded: number) => void,
): Promise<Uint8Array> {
  for (let attempt = 1; ; attempt++) {
    // A retry restarts this part, so the reported progress must restart too.
    onChunk(0);
    let response: Response;
    try {
      response = await fetch(url, signal ? { signal } : undefined);
    } catch (error) {
      if (isAbort(error, signal)) throw error;
      if (attempt < DOWNLOAD_ATTEMPTS) {
        await waitForRetry(attempt);
        continue;
      }
      throw downloadNetworkError(url);
    }
    if (!response.ok) {
      if (response.status >= 500 && attempt < DOWNLOAD_ATTEMPTS) {
        await waitForRetry(attempt);
        continue;
      }
      throw downloadHttpError(url, response.status);
    }
    try {
      return await readBody(response, onChunk);
    } catch (error) {
      if (isAbort(error, signal)) throw error;
      if (attempt < DOWNLOAD_ATTEMPTS) {
        await waitForRetry(attempt);
        continue;
      }
      throw downloadNetworkError(url);
    }
  }
}

/** Download and concatenate every part; the result must fill the declared length. */
export async function fetchParts(options: FetchPartsOptions): Promise<Uint8Array> {
  const { parts, totalBytes, signal, onProgress } = options;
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
    const bytes = await fetchPart(part, signal, (partLoaded) => report(partStart + partLoaded));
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
