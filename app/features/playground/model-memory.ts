import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { LITERT_TASKS, type LitertManifest, type LitertTask } from '@/lib/inference/litert-assets';
import { findPreset } from '@/lib/model-catalog';
import { PLAYGROUND_MODELS_KEY } from '@/lib/storage';
import type { ModelSelection } from './detector';

const STORAGE_KEY = PLAYGROUND_MODELS_KEY;

/**
 * The playground's remembered models: the last selection of every task, plus
 * the overall last one that a plain `/playground` visit restores. Storage is
 * best-effort — losing it only costs the defaults.
 */
export interface RememberedModels {
  last: ModelSelection | null;
  perTask: Partial<Record<LitertTask, ModelSelection>>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isSelection(value: unknown): value is ModelSelection {
  if (!isRecord(value)) return false;
  return (value.kind === 'preset' || value.kind === 'local') && typeof value.id === 'string' && value.id.length > 0;
}

function isTask(value: string): value is LitertTask {
  return (LITERT_TASKS as readonly string[]).includes(value);
}

export function emptyRemembered(): RememberedModels {
  return { last: null, perTask: {} };
}

/** A missing, corrupt or foreign-shaped store reads as "remember nothing". */
export function loadRememberedModels(): RememberedModels {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return emptyRemembered();
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) return emptyRemembered();
    const perTask: RememberedModels['perTask'] = {};
    const stored = isRecord(parsed.perTask) ? parsed.perTask : {};
    for (const [task, value] of Object.entries(stored)) {
      if (isTask(task) && isSelection(value)) perTask[task] = value;
    }
    return { last: isSelection(parsed.last) ? parsed.last : null, perTask };
  } catch {
    // Corrupt JSON or unavailable storage (private mode, quota) is not an
    // error worth surfacing: remembering models is a convenience.
    return emptyRemembered();
  }
}

export function rememberModel(task: LitertTask, selection: ModelSelection): void {
  try {
    const current = loadRememberedModels();
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ last: selection, perTask: { ...current.perTask, [task]: selection } }),
    );
  } catch {
    // Same best-effort contract as the read.
  }
}

/**
 * Can this selection still run? A preset needs a bundled n/s graph (or a task
 * head in the manifest); a local model must still exist in this browser.
 */
export function selectionRunnable(
  selection: ModelSelection,
  litert: LitertManifest | null,
  compiled: readonly CompiledModelMeta[],
): boolean {
  if (selection.kind === 'local') return compiled.some((model) => model.id === selection.id);
  const preset = findPreset(selection.id);
  if (preset) return preset.size === 'n' || preset.size === 's';
  return litert?.models.some((model) => model.id === selection.id) ?? false;
}
