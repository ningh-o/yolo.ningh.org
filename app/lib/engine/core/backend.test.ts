/**
 * Backend selection is tested against a mocked tfjs namespace and mocked
 * optional backend modules: no WebGPU adapter, WebGL context or WASM runtime is
 * involved, and no test claims a GPU op actually ran.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TFJS_WASM_FILES } from './backend';
import type { EngineBackendName } from './types';

const state = vi.hoisted(() => {
  const defaultRegistered = ['webgpu', 'wasm', 'webgl', 'cpu'];
  return {
    /** Backends present in the tfjs registry. */
    registered: new Set<string>(defaultRegistered),
    /** `false` makes setBackend resolve false, a string makes it throw. */
    refusals: new Map<string, string | false>(),
    active: 'cpu',
    setBackendCalls: [] as string[],
    wasmPaths: [] as (string | Record<string, string>)[],
    reset() {
      this.registered = new Set(defaultRegistered);
      this.refusals = new Map();
      this.active = 'cpu';
      this.setBackendCalls = [];
      this.wasmPaths = [];
    },
  };
});

vi.mock('@tensorflow/tfjs', () => ({
  findBackendFactory: (name: string) => (state.registered.has(name) ? () => ({}) : null),
  setBackend: async (name: string) => {
    state.setBackendCalls.push(name);
    if (!state.registered.has(name)) {
      throw new Error(`Backend name '${name}' not found in registry`);
    }
    const refusal = state.refusals.get(name);
    if (refusal === false) return false;
    if (typeof refusal === 'string') throw new Error(refusal);
    state.active = name;
    return true;
  },
  ready: async () => undefined,
  getBackend: () => state.active,
}));

/**
 * The optional backends are installed per test: they resolve to CommonJS entry
 * points, which `vi.mock` does not intercept, so the stand-ins are registered
 * with `vi.doMock` before each dynamic import.
 */
function mockOptionalBackends(): void {
  vi.doMock('@tensorflow/tfjs-backend-webgpu', () => ({}));
  vi.doMock('@tensorflow/tfjs-backend-wasm', () => ({
    setWasmPaths: (paths: string | Record<string, string>) => {
      state.wasmPaths.push(paths);
    },
  }));
}

function exposeWebGpu(present: boolean): void {
  Object.defineProperty(globalThis.navigator, 'gpu', {
    configurable: true,
    value: present ? { requestAdapter: async () => ({}) } : undefined,
  });
}

async function selectBackend(preferred?: EngineBackendName) {
  const { selectEngineBackend } = await import('./backend');
  return selectEngineBackend(preferred);
}

beforeEach(() => {
  state.reset();
  mockOptionalBackends();
  vi.resetModules();
  exposeWebGpu(true);
});

afterEach(() => {
  vi.unstubAllGlobals();
  exposeWebGpu(false);
});

describe('selectEngineBackend', () => {
  it('selects WebGPU when it is present and starts', async () => {
    const selection = await selectBackend();

    expect(selection.name).toBe('webgpu');
    expect(selection.available).toEqual(['webgpu', 'wasm', 'webgl', 'cpu']);
    expect(selection.reason).toBeUndefined();
    expect(state.setBackendCalls).toEqual(['webgpu']);
    // WASM was never activated, so its asset prefix was never configured.
    expect(state.wasmPaths).toEqual([]);
    expect(selection.tf.getBackend()).toBe('webgpu');
  });

  it('falls back to WASM and points it at the emitted asset files when WebGPU is not exposed', async () => {
    exposeWebGpu(false);

    const selection = await selectBackend();

    expect(selection.name).toBe('wasm');
    expect(selection.available).toEqual(['wasm', 'webgl', 'cpu']);
    expect(selection.reason).toContain('webgpu: navigator.gpu is not exposed');
    // Every variant tfjs may pick has to resolve to an emitted asset. An empty
    // map would let tfjs fall back to its jsDelivr CDN default, which breaks the
    // static, no-third-party-traffic contract.
    expect(state.wasmPaths).toEqual([TFJS_WASM_FILES]);
    expect(Object.keys(TFJS_WASM_FILES).sort()).toEqual([
      'tfjs-backend-wasm-simd.wasm',
      'tfjs-backend-wasm-threaded-simd.wasm',
      'tfjs-backend-wasm.wasm',
    ]);
    for (const url of Object.values(TFJS_WASM_FILES)) expect(url.endsWith('.wasm')).toBe(true);
  });

  it('falls back when a backend is registered but refuses to start', async () => {
    state.refusals.set('webgpu', 'no compatible adapter');

    const selection = await selectBackend();

    expect(selection.name).toBe('wasm');
    expect(selection.reason).toContain('webgpu: no compatible adapter');
  });

  it('falls back when setBackend resolves false', async () => {
    state.refusals.set('webgpu', 'boom');
    state.refusals.set('wasm', false);

    const selection = await selectBackend();

    expect(selection.name).toBe('webgl');
    expect(selection.available).toEqual(['webgl', 'cpu']);
    expect(selection.reason).toContain('webgpu: boom');
    expect(selection.reason).toContain('wasm: tfjs could not start the backend on this device');
  });

  it('skips a backend that never registered with tfjs', async () => {
    state.registered.delete('webgpu');

    const selection = await selectBackend();

    expect(selection.name).toBe('wasm');
    expect(selection.reason).toContain('webgpu: not registered with tfjs');
  });

  it('reports a module that fails to load and keeps the rest usable', async () => {
    vi.doMock('@tensorflow/tfjs-backend-webgpu', () => {
      throw new Error('chunk request failed');
    });

    const selection = await selectBackend();

    expect(selection.name).toBe('wasm');
    // The loader rejects with whatever the bundler reported; only the attribution
    // to WebGPU is stable across bundlers.
    expect(selection.reason).toContain('webgpu: module failed to load:');
    expect(state.setBackendCalls).toEqual(['wasm']);
  });

  it('honours an explicitly preferred backend', async () => {
    const selection = await selectBackend('wasm');

    expect(selection.name).toBe('wasm');
    expect(selection.available).toEqual(['wasm', 'webgpu', 'webgl', 'cpu']);
    expect(selection.reason).toBeUndefined();
    expect(state.setBackendCalls).toEqual(['wasm']);
  });

  it('honours a preferred WebGL request even when WebGPU exists', async () => {
    const selection = await selectBackend('webgl');

    expect(selection.name).toBe('webgl');
    expect(state.setBackendCalls).toEqual(['webgl']);
  });

  it('keeps the canonical order for the remaining backends when the preference is unavailable', async () => {
    state.refusals.set('wasm', 'wasm assets missing');

    const selection = await selectBackend('wasm');

    expect(selection.name).toBe('webgpu');
    expect(selection.available).toEqual(['webgpu', 'webgl', 'cpu']);
    expect(selection.reason).toContain('wasm: wasm assets missing');
  });

  it('selects CPU without importing the optional modules outside a browser', async () => {
    // Any dynamic import outside a browser would surface as a load failure in
    // `reason` instead of the browser-only screen below.
    vi.doMock('@tensorflow/tfjs-backend-webgpu', () => {
      throw new Error('imported outside a browser');
    });
    vi.doMock('@tensorflow/tfjs-backend-wasm', () => {
      throw new Error('imported outside a browser');
    });
    vi.stubGlobal('window', undefined);

    const selection = await selectBackend();

    expect(selection.name).toBe('cpu');
    expect(selection.available).toEqual(['cpu']);
    expect(selection.reason).toBe('webgpu: browser only; wasm: browser only; webgl: browser only');
    expect(state.wasmPaths).toEqual([]);
  });

  it('reports the failure instead of throwing when no backend initializes', async () => {
    state.refusals.set('webgpu', 'no adapter');
    state.refusals.set('wasm', 'wasm init failed');
    state.refusals.set('webgl', 'no webgl context');
    state.refusals.set('cpu', 'cpu init failed');

    const selection = await selectBackend();

    expect(selection.name).toBe('cpu');
    expect(selection.available).toEqual([]);
    expect(selection.reason).toContain('cpu: cpu init failed');
  });
});

describe('describeEngineBackend', () => {
  it('describes a preferred selection', async () => {
    const { describeEngineBackend } = await import('./backend');
    const selection = await selectBackend();

    const status = describeEngineBackend(selection);

    expect(status).toMatchObject({
      name: 'webgpu',
      label: 'WebGPU',
      preferred: true,
      summary: 'WebGPU — preferred backend',
    });
    expect(status.reason).toBeUndefined();
  });

  it('describes a fallback selection with the reason it fell back', async () => {
    exposeWebGpu(false);
    const { describeEngineBackend } = await import('./backend');
    const selection = await selectBackend();

    const status = describeEngineBackend(selection);

    expect(status.name).toBe('wasm');
    expect(status.label).toBe('WASM (XNNPACK)');
    expect(status.preferred).toBe(false);
    expect(status.summary).toBe('WASM (XNNPACK) — fallback backend');
    expect(status.reason).toContain('navigator.gpu is not exposed');
    // The status must not alias the selection's array.
    expect(status.available).not.toBe(selection.available);
  });
});
