import { describe, expect, it } from 'vitest';
import { hasWebgpuAdapter } from './webgpu';

describe('hasWebgpuAdapter', () => {
  it('reports false when the browser exposes no navigator.gpu', async () => {
    expect(await hasWebgpuAdapter(undefined)).toBe(false);
    expect(await hasWebgpuAdapter({})).toBe(false);
  });

  it('reports false when the API exists but yields no adapter', async () => {
    expect(await hasWebgpuAdapter({ requestAdapter: async () => null })).toBe(false);
  });

  it('reports true when an adapter is created', async () => {
    expect(await hasWebgpuAdapter({ requestAdapter: async () => ({}) })).toBe(true);
  });

  it('reports false when the adapter request fails', async () => {
    expect(
      await hasWebgpuAdapter({
        requestAdapter: async () => {
          throw new Error('GPU blocklisted');
        },
      }),
    ).toBe(false);
  });
});
