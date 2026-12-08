import { ChevronRight } from 'lucide-react';
import { Fragment, useState } from 'react';
import type { ArchitectureBlock, ModelFamily } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';

const KIND_META: Record<ArchitectureBlock['kind'], { color: string; border: string; wash: string }> = {
  input: { color: 'var(--color-muted)', border: 'rgba(141,149,160,0.32)', wash: 'rgba(141,149,160,0.06)' },
  stem: { color: 'var(--color-cyan)', border: 'rgba(88,217,255,0.3)', wash: 'rgba(88,217,255,0.06)' },
  backbone: { color: 'var(--color-violet)', border: 'rgba(169,146,255,0.3)', wash: 'rgba(169,146,255,0.06)' },
  neck: { color: 'var(--color-amber)', border: 'rgba(255,180,84,0.3)', wash: 'rgba(255,180,84,0.06)' },
  head: { color: 'var(--color-signal)', border: 'rgba(200,255,77,0.3)', wash: 'rgba(200,255,77,0.06)' },
  output: { color: 'var(--color-rose)', border: 'rgba(255,111,142,0.3)', wash: 'rgba(255,111,142,0.06)' },
  aux: { color: 'var(--color-dim)', border: 'rgba(95,103,113,0.32)', wash: 'rgba(95,103,113,0.06)' },
};

const KIND_ORDER: ArchitectureBlock['kind'][] = ['input', 'stem', 'backbone', 'neck', 'head', 'output', 'aux'];

const KIND_LABELS_ZH: Record<ArchitectureBlock['kind'], string> = {
  input: '输入',
  stem: '主干起点',
  backbone: '骨干',
  neck: '颈部',
  head: '检测头',
  output: '输出',
  aux: '辅助',
};

/**
 * Block diagram built from `family.architecture.blocks`. Blocks flow left to
 * right inside a horizontal scroller; hover previews a block and click pins it,
 * so the detail line stays readable on narrow screens and with a keyboard.
 */
export function ArchitectureDiagram({ family, className }: { family: ModelFamily; className?: string }) {
  const { language } = useLanguage();
  const blocks = family.architecture?.blocks ?? [];
  const [pinned, setPinned] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);

  if (blocks.length === 0) {
    return (
      <p className={cn('text-[11.5px] text-[var(--color-dim)]', className)}>
        {pick(language, 'No block diagram is published for', '尚未发布')} {family.name}{' '}
        {pick(language, 'yet.', '的架构图。')}
      </p>
    );
  }

  const activeId = pinned ?? hovered ?? blocks[0]?.id ?? '';
  const active = blocks.find((block) => block.id === activeId) ?? blocks[0];
  const kinds = KIND_ORDER.filter((kind) => blocks.some((block) => block.kind === kind));

  return (
    <div className={className}>
      <div className="scroll-thin -mx-1 overflow-x-auto px-1 pb-1">
        <div
          className="flex min-w-max items-stretch gap-1.5"
          role="group"
          aria-label={`${family.name} ${pick(language, 'architecture blocks', '架构模块')}`}
        >
          {blocks.map((block, index) => {
            const meta = KIND_META[block.kind] ?? KIND_META.aux;
            const selected = block.id === active?.id;
            return (
              <Fragment key={block.id}>
                {index > 0 && (
                  <div
                    className="flex w-4 shrink-0 items-center justify-center text-[var(--color-dim)]"
                    aria-hidden="true"
                  >
                    <ChevronRight size={13} strokeWidth={1.5} />
                  </div>
                )}
                <button
                  type="button"
                  aria-pressed={pinned === block.id}
                  onMouseEnter={() => setHovered(block.id)}
                  onMouseLeave={() => setHovered(null)}
                  onFocus={() => setHovered(block.id)}
                  onBlur={() => setHovered(null)}
                  onClick={() => setPinned((current) => (current === block.id ? null : block.id))}
                  style={{
                    borderColor: selected ? meta.border : 'var(--color-line-soft)',
                    background: selected ? meta.wash : 'rgba(255,255,255,0.012)',
                  }}
                  className="flex w-[118px] shrink-0 flex-col gap-1 rounded-lg border px-2.5 py-2 text-left transition-colors hover:border-[var(--color-line)] sm:w-[132px]"
                >
                  <span className="mono text-[8.5px] tracking-[0.14em] uppercase" style={{ color: meta.color }}>
                    {pick(language, block.kind, KIND_LABELS_ZH[block.kind])}
                  </span>
                  <span className="text-[11.5px] leading-snug text-[var(--color-text)]">{block.label}</span>
                </button>
              </Fragment>
            );
          })}
        </div>
      </div>

      <div
        className="mt-2.5 min-h-[54px] rounded-lg border border-[var(--color-line-soft)] bg-white/[0.015] px-3 py-2.5"
        aria-live="polite"
      >
        {active && (
          <>
            <div
              className="mono mb-1 text-[9px] tracking-[0.14em] uppercase"
              style={{ color: (KIND_META[active.kind] ?? KIND_META.aux).color }}
            >
              {pick(language, active.kind, KIND_LABELS_ZH[active.kind])} · {active.label}
            </div>
            <p className="text-[12px] leading-relaxed text-[var(--color-muted)]">{active.detail}</p>
          </>
        )}
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        {kinds.map((kind) => (
          <span key={kind} className="inline-flex items-center gap-1.5 text-[9.5px] text-[var(--color-dim)]">
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ background: (KIND_META[kind] ?? KIND_META.aux).color }}
            />
            {pick(language, kind, KIND_LABELS_ZH[kind])}
          </span>
        ))}
        <span className="mono ml-auto text-[9px] text-[var(--color-dim)]">
          {blocks.length} {pick(language, 'blocks', '个模块')}
        </span>
      </div>
    </div>
  );
}
