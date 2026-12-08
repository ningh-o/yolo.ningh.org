import { IndeterminateBar, Progress, Spinner } from '@/components/ui';
import type { CompilePhase } from '@/lib/engine/export/compile';
import { formatBytes } from '@/lib/format';
import { localizeError, pick, useLanguage } from '@/lib/i18n';
import type { CompileState } from './use-compile-model';

const PHASE_LABEL: Record<CompilePhase, { en: string; zh: string }> = {
  import: { en: 'Converting the model', zh: '正在转换模型' },
  export: { en: 'Creating the LiteRT model', zh: '正在生成 LiteRT 模型' },
  store: { en: 'Saving in this browser', zh: '正在保存到此浏览器' },
};

/**
 * The one place the compile pipeline reports itself. Every room that can turn a
 * `.pt` into a runnable model renders this, so the phases, progress and error
 * copy cannot drift between rooms.
 */
export function CompileStatus({ state }: { state: CompileState }) {
  const { language } = useLanguage();
  if (state.status === 'idle') return null;
  if (state.status === 'error') {
    return (
      <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-rose)]" role="alert">
        {localizeError(new Error(state.error ?? ''), language)}
      </p>
    );
  }
  if (state.status === 'ready' && state.model) {
    const size = formatBytes(state.model.bytes);
    return (
      <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-signal)]" role="status">
        {state.reused
          ? pick(
              language,
              `${state.model.name} is already in this browser; reusing the compiled model (${size}).`,
              `${state.model.name} 已在此浏览器中，直接复用已编译模型（${size}）。`,
            )
          : pick(
              language,
              `${state.model.name} compiled to LiteRT (${size}).`,
              `${state.model.name} 已编译为 LiteRT（${size}）。`,
            )}
      </p>
    );
  }
  const label = pick(language, PHASE_LABEL[state.phase].en, PHASE_LABEL[state.phase].zh);
  return (
    <div className="mt-2 space-y-1.5" role="status">
      <div className="flex items-center justify-between gap-2">
        <Spinner label={label} />
        <span className="mono text-[9px] text-[var(--color-dim)]">
          {state.progress > 0 ? `${Math.round(state.progress * 100)}%` : '…'}
        </span>
      </div>
      {state.progress > 0 ? <Progress value={state.progress} /> : <IndeterminateBar />}
    </div>
  );
}
