import { useMemo, useState } from 'react';
import { cn, formatInt } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { clampInputSize, DEFAULT_STRIDES, shapeLevels, totalCells } from '@/lib/learn';

const PRESETS = [320, 416, 512, 640, 1024];

/**
 * Input size + strides -> feature-map table. The numbers come from
 * `shapeLevels`, which pads like a YOLO stride convolution (`ceil(input/stride)`),
 * and the preview grids are deliberately schematic above 32 cells per side.
 */
export function ShapeCalculator({
  strides = DEFAULT_STRIDES,
  caption,
  className,
}: {
  strides?: number[];
  caption?: string;
  className?: string;
}) {
  const { language } = useLanguage();
  const [input, setInput] = useState(640);
  const levels = useMemo(() => shapeLevels(input, strides), [input, strides]);
  const cells = totalCells(levels);

  return (
    <figure className={cn('panel overflow-hidden', className)}>
      <div className="border-b border-[var(--color-line-soft)] px-4 py-3">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="eyebrow mb-1.5">{pick(language, 'Input', '输入')}</div>
            <div className="mono text-[18px] leading-none text-[var(--color-text)]">
              {input}
              <span className="ml-1 text-[11px] text-[var(--color-dim)]">px</span>
            </div>
          </div>
          <div className="flex flex-wrap gap-1">
            {PRESETS.map((preset) => (
              <button
                key={preset}
                type="button"
                className={cn(
                  'btn btn-sm',
                  input === preset && 'border-[rgba(200,255,77,0.4)] text-[var(--color-signal)]',
                )}
                aria-pressed={input === preset}
                onClick={() => setInput(preset)}
              >
                {preset}
              </button>
            ))}
          </div>
        </div>
        <label className="mt-3 block">
          <span className="sr-only">{pick(language, 'Input size in pixels', '输入尺寸（像素）')}</span>
          <input
            className="range"
            type="range"
            min={256}
            max={1280}
            step={32}
            value={input}
            aria-label={pick(language, 'Input size in pixels', '输入尺寸（像素）')}
            onChange={(event) => setInput(clampInputSize(Number(event.target.value)))}
          />
        </label>
      </div>

      <div className="grid gap-3 p-4 sm:grid-cols-2 xl:grid-cols-3">
        {levels.map((level) => (
          <div key={level.stride} className="rounded-lg border border-[var(--color-line-soft)] p-3">
            <div className="mb-2 flex items-baseline justify-between gap-2">
              <span className="mono text-[9px] tracking-[0.14em] text-[var(--color-dim)] uppercase">
                {pick(language, 'stride', '步幅')} {level.stride}
              </span>
              <span className="mono text-[11px] text-[var(--color-cyan)]">
                {level.size}×{level.size}
              </span>
            </div>
            <GridPreview size={level.size} stride={level.stride} />
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-[10.5px] text-[var(--color-dim)]">
                {pick(language, '1 cell', '1 个格子')} = {level.stride} px
              </span>
              <span className="mono text-[10.5px] text-[var(--color-muted)]">
                {formatInt(level.cells)} {pick(language, 'cells', '个格子')}
              </span>
            </div>
          </div>
        ))}
        {levels.length === 0 && (
          <p className="text-[11.5px] text-[var(--color-dim)]">
            {pick(language, 'No strides are published for this family.', '此家族没有公布步幅。')}
          </p>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-line-soft)] px-4 py-2.5">
        <span className="text-[11px] text-[var(--color-muted)]">
          {levels.length} {pick(language, 'levels', '级')} · <span className="mono">{formatInt(cells)}</span>{' '}
          {pick(language, 'cells in total', '个格子')}
        </span>
        <span className="mono text-[9.5px] text-[var(--color-dim)]">
          {pick(language, 'one prediction set per cell', '每个格子一组预测')}
        </span>
      </div>
      {caption && (
        <figcaption className="border-t border-[var(--color-line-soft)] px-4 py-2 text-[11px] text-[var(--color-dim)]">
          {caption}
        </figcaption>
      )}
    </figure>
  );
}

function GridPreview({ size, stride }: { size: number; stride: number }) {
  const { language } = useLanguage();
  const step = Math.max(1, Math.ceil(size / 16));
  const lines: number[] = [];
  for (let cell = step; cell < size; cell += step) lines.push(cell);
  const unit = 72 / Math.max(size, 1);
  const schematic = step > 1;

  return (
    <svg
      viewBox="0 0 72 72"
      role="img"
      aria-label={`${size} × ${size} ${pick(language, 'grid at stride', '网格，步幅')} ${stride}`}
      className="h-[72px] w-[72px]"
    >
      <rect x={0.5} y={0.5} width={71} height={71} fill="rgba(88,217,255,0.04)" stroke="rgba(88,217,255,0.35)" />
      {lines.map((cell) => (
        <g key={cell}>
          <line x1={cell * unit} x2={cell * unit} y1={1} y2={71} stroke="rgba(88,217,255,0.16)" />
          <line x1={1} x2={71} y1={cell * unit} y2={cell * unit} stroke="rgba(88,217,255,0.16)" />
        </g>
      ))}
      {schematic && <circle cx={36} cy={36} r={2} fill="rgba(200,255,77,0.85)" />}
    </svg>
  );
}
