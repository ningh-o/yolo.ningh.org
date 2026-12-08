/**
 * Shared state for compiling a browser-owned model into LiteRT.
 *
 * The playground picker and the model zoo offer the same action and need the
 * same phases, progress and error surface. Keeping it in one hook means a
 * change to the pipeline (or a new phase) cannot leave one room silently
 * stuck.
 */

import { useCallback, useState } from 'react';
import {
  type CompilePhase,
  type CompileProgress,
  type CompilePtResult,
  compilePtModel,
} from '@/lib/engine/export/compile';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';

export interface CompileState {
  status: 'idle' | 'compiling' | 'ready' | 'error';
  phase: CompilePhase;
  /** Fraction of the current download; 0 when the phase has no byte count. */
  progress: number;
  /** Message of the last failure; rendered through `localizeError`. */
  error: string | null;
  /** Metadata of the artifact that just finished compiling. */
  model: CompiledModelMeta | null;
  /** The source was already compiled; the stored artifact was reused. */
  reused: boolean;
}

const INITIAL: CompileState = {
  status: 'idle',
  phase: 'import',
  progress: 0,
  error: null,
  model: null,
  reused: false,
};

/**
 * Checkpoint byte budget. A checkpoint over this size is very likely to need
 * more heap than a browser tab has while the importer materializes its weights,
 * so the UI asks first instead of letting the tab die mid-convert. Medium (`m`)
 * checkpoints sit below it and stay one click away.
 */
export const LARGE_CHECKPOINT_BYTES = 60 * 1024 * 1024;

export function needsLargeCheckpointWarning(bytes: number): boolean {
  return bytes > LARGE_CHECKPOINT_BYTES;
}

export const LARGE_CHECKPOINT_TEXT = {
  en: 'This model may need more memory than this browser has. Compiling it can close the tab; save your work first.',
  zh: '这个模型可能需要超过此浏览器可用内存的空间，编译过程可能导致标签页关闭。请先保存其他工作。',
} as const;

export interface CompileModelHandle {
  state: CompileState;
  /** Compile an uploaded official-architecture `.pt`. */
  compilePt(file: File): Promise<CompilePtResult | null>;
  reset(): void;
}

export function useCompileModel(): CompileModelHandle {
  const [state, setState] = useState<CompileState>(INITIAL);

  const run = useCallback(async (task: (report: (progress: CompileProgress) => void) => Promise<CompilePtResult>) => {
    setState({ ...INITIAL, status: 'compiling' });
    try {
      const result = await task((progress) =>
        setState((current) => ({
          ...current,
          phase: progress.phase,
          progress: progress.total > 0 ? Math.min(1, progress.loaded / progress.total) : 0,
        })),
      );
      setState({
        status: 'ready',
        phase: 'store',
        progress: 1,
        error: null,
        model: result.meta,
        reused: result.reused,
      });
      return result;
    } catch (error) {
      setState({
        status: 'error',
        phase: 'export',
        progress: 0,
        error: error instanceof Error ? error.message : String(error),
        model: null,
        reused: false,
      });
      return null;
    }
  }, []);

  const compilePt = useCallback(
    (file: File) => run(async (onProgress) => compilePtModel(await file.arrayBuffer(), file.name, { onProgress })),
    [run],
  );

  const reset = useCallback(() => setState(INITIAL), []);

  return { state, compilePt, reset };
}
