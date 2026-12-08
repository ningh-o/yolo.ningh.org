/**
 * Generic origin-storage helpers. The origin's IndexedDB databases and caches
 * are all covered by one quota, so these are not tied to any single store.
 */

/** The playground's remembered model selection; part of the "reset all data" scope. */
export const PLAYGROUND_MODELS_KEY = 'yolo-lab-playground-models';

export async function estimateStorage(): Promise<{ usage: number; quota: number } | null> {
  if (!navigator.storage?.estimate) return null;
  const estimate = await navigator.storage.estimate();
  return { usage: estimate.usage ?? 0, quota: estimate.quota ?? 0 };
}

export async function requestPersistentStorage(): Promise<boolean> {
  if (!navigator.storage?.persist) return false;
  if (await navigator.storage.persisted()) return true;
  return navigator.storage.persist();
}
