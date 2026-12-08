/**
 * `navigator.gpu` presence is not proof of WebGPU: a blocklisted or missing
 * device still exposes the object while `requestAdapter()` resolves to null.
 * Asking for an adapter is the only reliable probe, and it is what the
 * capability chip reports.
 */

export interface GpuAdapterSource {
  requestAdapter?: () => Promise<unknown | null>;
}

export async function hasWebgpuAdapter(gpu: GpuAdapterSource | undefined): Promise<boolean> {
  if (typeof gpu?.requestAdapter !== 'function') return false;
  try {
    return (await gpu.requestAdapter()) !== null;
  } catch {
    return false;
  }
}
