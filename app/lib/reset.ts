/**
 * The "reset all data" action covers every local store the app owns: compiled
 * models in the engine database and the three localStorage keys (language,
 * lesson progress and the playground's remembered selection). Keeping this in
 * one module makes the destructive path testable without mounting the About
 * page.
 */

import { resetEngineData } from '@/lib/engine/store';
import { LANGUAGE_STORAGE_KEY } from '@/lib/i18n';
import { LEARN_PROGRESS_KEY } from '@/lib/learn';
import { PLAYGROUND_MODELS_KEY } from '@/lib/storage';

export const RESET_LOCAL_STORAGE_KEYS = [LANGUAGE_STORAGE_KEY, LEARN_PROGRESS_KEY, PLAYGROUND_MODELS_KEY] as const;

function clearLocalStorageKeys(): void {
  try {
    for (const key of RESET_LOCAL_STORAGE_KEYS) window.localStorage.removeItem(key);
  } catch {
    // Storage can be blocked (private mode / policy); IndexedDB is still cleared.
  }
}

export async function resetAllLocalData(): Promise<void> {
  await resetEngineData();
  clearLocalStorageKeys();
}
