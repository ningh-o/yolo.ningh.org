import { ENGINE_BASE_PATH, getEngineModel } from './catalog';
import type { EngineGraph, EngineManifest } from './core/types';

const ENGINE_ROOT = ENGINE_BASE_PATH;

export interface EngineAssetProgress {
  phase: 'graph' | 'weights' | 'done';
  loaded: number;
  total: number;
}

export interface EngineAssetBundle {
  graph: EngineGraph;
  weights: ArrayBuffer;
  /** Directory used to resolve relative weight parts. */
  baseUrl: string;
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}: HTTP ${response.status}.`);
  return (await response.json()) as T;
}

async function sha256Hex(bytes: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

export async function loadEngineManifest(): Promise<EngineManifest> {
  return fetchJson<EngineManifest>(`${ENGINE_ROOT}manifest.json`);
}

/**
 * Fetch the graph and every weight part. Parts are deliberately concatenated
 * in manifest order so the runtime sees one stable offset space.
 */
export async function loadEngineAssets(
  modelId: string,
  onProgress?: (progress: EngineAssetProgress) => void,
): Promise<EngineAssetBundle> {
  const catalogEntry = getEngineModel(modelId);
  onProgress?.({ phase: 'graph', loaded: 0, total: catalogEntry?.graphBytes ?? 0 });
  const graph = await fetchJson<EngineGraph>(catalogEntry?.graphUrl ?? `${ENGINE_ROOT}${modelId}.json`);
  onProgress?.({ phase: 'weights', loaded: 0, total: graph.weightBytes });
  const baseUrl = catalogEntry?.graphUrl.replace(/[^/]*$/, '') ?? ENGINE_ROOT;
  const buffers: ArrayBuffer[] = [];
  const parts = catalogEntry?.weightUrls ?? graph.weightParts.map((part) => `${baseUrl}${part}`);
  let loaded = 0;
  for (const part of parts) {
    const url = part.startsWith('http') || part.startsWith('/') ? part : `${baseUrl}${part}`;
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not load weight part ${part}: HTTP ${response.status}.`);
    if (!response.body) {
      const buffer = await response.arrayBuffer();
      buffers.push(buffer);
      loaded += buffer.byteLength;
      onProgress?.({ phase: 'weights', loaded, total: graph.weightBytes });
      continue;
    }
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let partBytes = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (!value) continue;
      chunks.push(value);
      partBytes += value.byteLength;
      loaded += value.byteLength;
      onProgress?.({ phase: 'weights', loaded, total: graph.weightBytes });
    }
    const combined = new Uint8Array(partBytes);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    buffers.push(combined.buffer);
  }
  const bytes = buffers.reduce((total, buffer) => total + buffer.byteLength, 0);
  if (bytes !== graph.weightBytes) {
    throw new Error(`Weight blob size mismatch for ${modelId}: expected ${graph.weightBytes}, received ${bytes}.`);
  }
  const weights = new Uint8Array(bytes);
  let offset = 0;
  for (const buffer of buffers) {
    weights.set(new Uint8Array(buffer), offset);
    offset += buffer.byteLength;
  }
  if (catalogEntry?.weightsSha256 && globalThis.crypto?.subtle) {
    const actual = await sha256Hex(weights.buffer);
    if (actual !== catalogEntry.weightsSha256) {
      throw new Error(
        `Weight blob digest mismatch for ${modelId}: expected ${catalogEntry.weightsSha256}, received ${actual}.`,
      );
    }
  }
  onProgress?.({ phase: 'done', loaded: graph.weightBytes, total: graph.weightBytes });
  return { graph, weights: weights.buffer, baseUrl };
}
