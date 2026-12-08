/**
 * TensorFlow.js backend selection for the in-browser engine.
 *
 * `@tensorflow/tfjs` registers the CPU and WebGL backends. WebGPU and WASM are
 * dynamically imported, and only in a browser, so the prerender path never
 * evaluates them and a browser without either still boots.
 *
 * Preference is WebGPU > WASM > WebGL > CPU. A backend that cannot start never
 * throws: it is skipped and its failure is reported through `reason` so the UI
 * can state which backend is actually running.
 */
import * as tf from '@tensorflow/tfjs';
import plainWasmUrl from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url';
import simdWasmUrl from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url';
import threadedWasmUrl from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-threaded-simd.wasm?url';
import type { EngineBackendName } from './types';

export type TfjsNamespace = typeof tf;

/** Preference order on a device that supports every backend. */
export const ENGINE_BACKEND_PREFERENCE: readonly EngineBackendName[] = ['webgpu', 'wasm', 'webgl', 'cpu'];

/**
 * The three tfjs WASM binaries, emitted by Vite as hashed assets from the
 * installed package. `setWasmPaths` accepts a file map, so the runtime can pick
 * the baseline/SIMD/threaded variant itself instead of reading a hand-copied
 * directory under `public/`.
 */
export const TFJS_WASM_FILES = {
  'tfjs-backend-wasm.wasm': plainWasmUrl,
  'tfjs-backend-wasm-simd.wasm': simdWasmUrl,
  'tfjs-backend-wasm-threaded-simd.wasm': threadedWasmUrl,
} as const;

export interface EngineBackendSelection {
  /** Backend that initialized successfully and is now active. */
  name: EngineBackendName;
  /** TensorFlow.js namespace to run the engine with. */
  tf: TfjsNamespace;
  /**
   * Backends that registered and passed the capability screen, in preference
   * order. The selected backend is proven by `tf.ready()`; later entries were
   * screened but not initialized.
   */
  available: EngineBackendName[];
  /** Present when a higher-priority backend was skipped; lists why. */
  reason?: string;
}

const BACKEND_LABELS: Record<EngineBackendName, string> = {
  webgpu: 'WebGPU',
  wasm: 'WASM (XNNPACK)',
  webgl: 'WebGL',
  cpu: 'CPU (JS)',
};

export interface EngineBackendStatus {
  name: EngineBackendName;
  label: string;
  available: EngineBackendName[];
  /** False when the selection is a fallback instead of the best backend present. */
  preferred: boolean;
  /** One-line description for the UI. */
  summary: string;
  /** Why a fallback was selected. */
  reason?: string;
}

/** Human-readable view of a selection, for status chips and error states. */
export function describeEngineBackend(selection: EngineBackendSelection): EngineBackendStatus {
  const label = BACKEND_LABELS[selection.name];
  // `reason` is only set when a higher-priority backend was skipped, so its
  // absence means the selection is the best one this device offers.
  const preferred = selection.reason === undefined;
  const status: EngineBackendStatus = {
    name: selection.name,
    label,
    available: [...selection.available],
    preferred,
    summary: `${label} — ${preferred ? 'preferred backend' : 'fallback backend'}`,
  };
  if (selection.reason) status.reason = selection.reason;
  return status;
}

function isBrowserEnvironment(): boolean {
  return typeof window !== 'undefined' && typeof navigator !== 'undefined';
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** The optional modules are kept so WASM assets can be pointed at our origin. */
let wasmRuntime: typeof import('@tensorflow/tfjs-backend-wasm') | null = null;

/**
 * Loads the optional backend modules so they register with tfjs. Failures are
 * returned per backend; a broken WebGPU module must not stop the WASM module
 * from registering (or vice versa).
 */
async function registerOptionalBackends(): Promise<Map<EngineBackendName, string>> {
  const failures = new Map<EngineBackendName, string>();
  if (!isBrowserEnvironment()) return failures;

  const [webgpuFailure, wasmFailure] = await Promise.all([
    import('@tensorflow/tfjs-backend-webgpu').then(
      () => null,
      (error: unknown) => describeError(error),
    ),
    import('@tensorflow/tfjs-backend-wasm').then(
      (module) => {
        wasmRuntime = module;
        return null;
      },
      (error: unknown) => describeError(error),
    ),
  ]);

  if (webgpuFailure) failures.set('webgpu', `module failed to load: ${webgpuFailure}`);
  if (wasmFailure) failures.set('wasm', `module failed to load: ${wasmFailure}`);
  return failures;
}

interface WebGpuNavigator {
  gpu?: unknown;
}

function webGpuNavigator(): WebGpuNavigator | null {
  if (typeof navigator === 'undefined') return null;
  return navigator as unknown as WebGpuNavigator;
}

/**
 * `findBackendFactory` only reads the registry; `findBackend` would lazily
 * initialize a backend, which screening must not do.
 */
function isRegistered(name: EngineBackendName): boolean {
  return Boolean(tf.findBackendFactory(name));
}

/**
 * Cheap capability screen. It rules out backends that cannot possibly run and
 * deliberately does not claim that the survivors work — `activateBackend`
 * proves that against the real device.
 */
function screenBackend(name: EngineBackendName, registrationFailures: Map<EngineBackendName, string>): string | null {
  const registrationFailure = registrationFailures.get(name);
  if (registrationFailure) return registrationFailure;
  if (name === 'cpu') return null;
  if (!isBrowserEnvironment()) return 'browser only';
  if (!isRegistered(name)) return 'not registered with tfjs';
  if (name === 'webgpu' && !webGpuNavigator()?.gpu) return 'navigator.gpu is not exposed';
  if (name === 'wasm' && typeof WebAssembly !== 'object') return 'WebAssembly is not available';
  return null;
}

/** Initializes one backend. Returns null on success, or the failure reason. */
async function activateBackend(name: EngineBackendName): Promise<string | null> {
  try {
    if (name === 'wasm') {
      // `setWasmPaths` ships on the WASM backend module, not on `tf`; the file
      // map points it at the assets Vite emitted, never at a CDN copy.
      if (!wasmRuntime) return 'wasm module is not loaded';
      wasmRuntime.setWasmPaths(TFJS_WASM_FILES);
    }
    const accepted = await tf.setBackend(name);
    if (!accepted) return 'tfjs could not start the backend on this device';
    await tf.ready();
    const active = tf.getBackend();
    if (active !== name) return `tfjs switched to ${active} instead`;
    return null;
  } catch (error) {
    return describeError(error);
  }
}

function preferenceOrder(preferred?: EngineBackendName): EngineBackendName[] {
  if (!preferred) return [...ENGINE_BACKEND_PREFERENCE];
  return [preferred, ...ENGINE_BACKEND_PREFERENCE.filter((name) => name !== preferred)];
}

function describeUnavailable(names: readonly EngineBackendName[], reasons: Map<EngineBackendName, string>): string {
  return names.map((name) => `${name}: ${reasons.get(name) ?? 'unavailable'}`).join('; ');
}

/** Selects, initializes and activates the best backend for this device. */
export async function selectEngineBackend(preferred?: EngineBackendName): Promise<EngineBackendSelection> {
  const order = preferenceOrder(preferred);
  const unavailable = new Map<EngineBackendName, string>();
  const registrationFailures = await registerOptionalBackends();

  const candidates: EngineBackendName[] = [];
  for (const name of order) {
    const screenFailure = screenBackend(name, registrationFailures);
    if (screenFailure) unavailable.set(name, screenFailure);
    else candidates.push(name);
  }

  for (const [index, name] of candidates.entries()) {
    const failure = await activateBackend(name);
    if (failure) {
      unavailable.set(name, failure);
      continue;
    }
    const available = candidates.slice(index);
    const orderIndex = order.indexOf(name);
    const reason = orderIndex > 0 ? describeUnavailable(order.slice(0, orderIndex), unavailable) : undefined;
    return reason ? { name, tf, available, reason } : { name, tf, available };
  }

  // Even the CPU backend refused: report it rather than throwing, so the caller
  // can render a failure state instead of an unhandled rejection.
  return {
    name: 'cpu',
    tf,
    available: [],
    reason: describeUnavailable(order, unavailable) || 'no TensorFlow.js backend could be initialized',
  };
}
