import { describe, expect, it } from 'vitest';
import { sha256Hex } from './hash';

describe('sha256Hex', () => {
  it('matches the canonical SHA-256 vector', async () => {
    await expect(sha256Hex(new TextEncoder().encode('abc'))).resolves.toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );
  });

  it('hashes the bytes covered by a view, not the whole backing buffer', async () => {
    const backing = new Uint8Array([0, 1, 2, 3, 4, 5]);
    const view = backing.subarray(1, 4);
    const copy = new Uint8Array([1, 2, 3]);
    await expect(sha256Hex(view)).resolves.toBe(await sha256Hex(copy));
  });
});
