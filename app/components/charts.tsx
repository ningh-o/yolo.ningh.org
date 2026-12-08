import { type ReactNode, useMemo } from 'react';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';

export interface Point {
  x: number;
  y: number;
}

export interface Series {
  label: string;
  color: string;
  points: Point[];
  dashed?: boolean;
}

function niceTicks(min: number, max: number, count = 4): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) return [min];
  const span = max - min;
  const step = 10 ** Math.floor(Math.log10(span / count));
  const error = span / count / step;
  const multiplier = error >= 7.5 ? 10 : error >= 3.5 ? 5 : error >= 1.5 ? 2 : 1;
  const niceStep = multiplier * step;
  const start = Math.floor(min / niceStep) * niceStep;
  const ticks: number[] = [];
  for (let value = start; value <= max + niceStep * 0.5; value += niceStep) {
    ticks.push(Number(value.toFixed(8)));
  }
  return ticks;
}

export function LineChart({
  series,
  height = 200,
  yMin,
  yMax,
  yFormat = (value) => value.toFixed(2),
  xLabel,
  emptyLabel,
  className,
}: {
  series: Series[];
  height?: number;
  yMin?: number;
  yMax?: number;
  yFormat?: (value: number) => string;
  xLabel?: string;
  emptyLabel?: string;
  className?: string;
}) {
  const { language } = useLanguage();
  const empty = emptyLabel ?? pick(language, 'No data yet', '暂无数据');
  const width = 640;
  const pad = { left: 46, right: 12, top: 12, bottom: 22 };
  const allPoints = series.flatMap((item) => item.points);
  const minX = Math.min(...allPoints.map((point) => point.x), 0);
  const maxX = Math.max(...allPoints.map((point) => point.x), 1);
  const dataMinY = Math.min(...allPoints.map((point) => point.y), 0);
  const dataMaxY = Math.max(...allPoints.map((point) => point.y), 1);
  const domainMin = yMin ?? dataMinY;
  const domainMax = yMax ?? dataMaxY + (dataMaxY - domainMin) * 0.08;

  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const x = (value: number) => pad.left + ((value - minX) / Math.max(maxX - minX, 1e-9)) * innerW;
  const y = (value: number) =>
    pad.top + innerH - ((value - domainMin) / Math.max(domainMax - domainMin, 1e-9)) * innerH;

  const ticks = useMemo(() => niceTicks(domainMin, domainMax), [domainMin, domainMax]);
  const xTicks = useMemo(() => {
    if (maxX - minX <= 1) return [minX, maxX];
    const step = Math.max(1, Math.round((maxX - minX) / 6));
    const values: number[] = [];
    for (let value = minX; value <= maxX; value += step) values.push(value);
    if (values[values.length - 1] !== maxX) values.push(maxX);
    return values;
  }, [minX, maxX]);

  if (allPoints.length === 0) {
    return (
      <div
        className={cn(
          'dot-grid flex items-center justify-center rounded-lg border border-[var(--color-line-soft)] text-[11px] text-[var(--color-dim)]',
          className,
        )}
        style={{ height }}
      >
        {empty}
      </div>
    );
  }

  return (
    <div className={className}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full overflow-visible"
        role="img"
        aria-label={pick(
          language,
          `Line chart: ${series.map((item) => item.label).join(', ')}`,
          `折线图：${series.map((item) => item.label).join('、')}`,
        )}
      >
        {ticks.map((tick) => (
          <g key={tick}>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={y(tick)}
              y2={y(tick)}
              stroke="rgba(255,255,255,0.06)"
              strokeDasharray="2 4"
            />
            <text x={pad.left - 8} y={y(tick) + 3.5} textAnchor="end" className="mono" fontSize={8.5} fill="#5f6771">
              {yFormat(tick)}
            </text>
          </g>
        ))}
        {xTicks.map((tick) => (
          <text
            key={tick}
            x={x(tick)}
            y={height - 5}
            textAnchor="middle"
            className="mono"
            fontSize={8.5}
            fill="#5f6771"
          >
            {tick}
          </text>
        ))}
        {series.map((item) => {
          if (item.points.length === 0) return null;
          const path = item.points
            .map((point, index) => `${index === 0 ? 'M' : 'L'} ${x(point.x).toFixed(2)} ${y(point.y).toFixed(2)}`)
            .join(' ');
          const last = item.points[item.points.length - 1]!;
          return (
            <g key={item.label}>
              <path
                d={path}
                fill="none"
                stroke={item.color}
                strokeWidth={1.7}
                strokeDasharray={item.dashed ? '4 4' : undefined}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx={x(last.x)} cy={y(last.y)} r={2.4} fill={item.color} />
            </g>
          );
        })}
        {xLabel && (
          <text x={width - pad.right} y={height - 5} textAnchor="end" className="mono" fontSize={8} fill="#5f6771">
            {xLabel}
          </text>
        )}
      </svg>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1">
        {series.map((item) => (
          <span key={item.label} className="inline-flex items-center gap-1.5 text-[10px] text-[var(--color-dim)]">
            <span className="h-[2px] w-3" style={{ background: item.color }} />
            {item.label}
            {item.points.length > 0 && (
              <span className="mono text-[var(--color-muted)]">{yFormat(item.points[item.points.length - 1]!.y)}</span>
            )}
          </span>
        ))}
      </div>
    </div>
  );
}

export function Sparkline({
  values,
  color = '#c8ff4d',
  height = 34,
}: {
  values: number[];
  color?: string;
  height?: number;
}) {
  if (values.length === 0) return <div style={{ height }} className="rounded bg-white/[0.02]" />;
  const max = Math.max(...values);
  const min = Math.min(...values);
  const width = 120;
  const path = values
    .map((value, index) => {
      const px = (index / Math.max(values.length - 1, 1)) * width;
      const py = height - 2 - ((value - min) / Math.max(max - min, 1e-9)) * (height - 4);
      return `${index === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`;
    })
    .join(' ');
  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ height }} className="w-full" aria-hidden="true">
      <path d={path} fill="none" stroke={color} strokeWidth={1.4} strokeLinecap="round" />
    </svg>
  );
}

export function BarList({
  items,
  emptyLabel,
}: {
  items: { label: string; value: number; color?: string }[];
  emptyLabel?: string;
}) {
  const { language } = useLanguage();
  const empty = emptyLabel ?? pick(language, 'No labels yet', '暂无标注');
  const max = Math.max(...items.map((item) => item.value), 1);
  if (items.length === 0) return <div className="py-4 text-center text-[11px] text-[var(--color-dim)]">{empty}</div>;
  return (
    <div className="space-y-2">
      {items.map((item) => (
        <div key={item.label} className="grid grid-cols-[minmax(0,1fr)_36px] items-center gap-2">
          <div className="min-w-0">
            <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
              <span className="truncate text-[var(--color-muted)]">{item.label}</span>
            </div>
            <div className="h-1 overflow-hidden rounded-full bg-white/[0.05]">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${(item.value / max) * 100}%`,
                  background: item.color ?? 'var(--color-signal)',
                }}
              />
            </div>
          </div>
          <span className="mono text-right text-[10px] text-[var(--color-dim)]">{item.value}</span>
        </div>
      ))}
    </div>
  );
}

export function KeyValue({ rows }: { rows: { label: string; value: ReactNode }[] }) {
  return (
    <dl className="divide-y divide-[var(--color-line-soft)]">
      {rows.map((row) => (
        <div key={row.label} className="flex items-baseline justify-between gap-4 py-2">
          <dt className="text-[11px] text-[var(--color-dim)]">{row.label}</dt>
          <dd className="mono text-right text-[11px] text-[var(--color-muted)]">{row.value}</dd>
        </div>
      ))}
    </dl>
  );
}
