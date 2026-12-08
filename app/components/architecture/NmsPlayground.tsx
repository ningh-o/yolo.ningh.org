import { useMemo, useState } from 'react';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { type CandidateBox, greedySuppress, iouMatrix } from '@/lib/learn';

const CLASS_COLORS = ['#58d9ff', '#ffb454'];

/**
 * Six overlapping candidates, including two boxes whose overlap is
 * cross-class. Everything below is computed by `greedySuppress`, the same greedy
 * class-wise rule the inference decoder runs.
 */
const SCENARIO: CandidateBox[] = [
  { id: 'A', cls: 0, label: 'person', score: 0.94, rect: { x: 0.08, y: 0.1, w: 0.3, h: 0.46 } },
  { id: 'B', cls: 0, label: 'person', score: 0.88, rect: { x: 0.13, y: 0.14, w: 0.29, h: 0.42 } },
  { id: 'C', cls: 0, label: 'person', score: 0.63, rect: { x: 0.55, y: 0.18, w: 0.25, h: 0.38 } },
  { id: 'D', cls: 1, label: 'car', score: 0.79, rect: { x: 0.1, y: 0.12, w: 0.28, h: 0.44 } },
  { id: 'E', cls: 0, label: 'person', score: 0.41, rect: { x: 0.38, y: 0.56, w: 0.2, h: 0.28 } },
  { id: 'F', cls: 0, label: 'person', score: 0.35, rect: { x: 0.15, y: 0.16, w: 0.25, h: 0.36 } },
];

const CANVAS = 320;
const CLASS_LABELS_ZH: Record<number, string> = { 0: '人', 1: '车' };

export function NmsPlayground({ caption, className }: { caption?: string; className?: string }) {
  const { language } = useLanguage();
  const [threshold, setThreshold] = useState(0.45);
  const [classAware, setClassAware] = useState(true);

  const ordered = useMemo(() => [...SCENARIO].sort((a, b) => b.score - a.score), []);
  const matrix = useMemo(() => iouMatrix(ordered), [ordered]);
  const result = useMemo(() => greedySuppress(SCENARIO, threshold, classAware), [threshold, classAware]);
  const keptIds = useMemo(() => new Set(result.kept.map((box) => box.id)), [result]);
  const suppressedBy = useMemo(() => new Map(result.events.map((event) => [event.suppressedId, event])), [result]);

  return (
    <figure className={cn('panel overflow-hidden', className)}>
      <div className="border-b border-[var(--color-line-soft)] px-4 py-3">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="min-w-[150px] flex-1">
            <div className="eyebrow mb-1.5">
              {pick(language, 'IoU threshold', 'IoU 阈值')}{' '}
              <span className="mono ml-1 text-[var(--color-signal)]">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              className="range"
              min={0.05}
              max={0.95}
              step={0.01}
              value={threshold}
              aria-label={pick(language, 'IoU threshold', 'IoU 阈值')}
              onChange={(event) => setThreshold(Number(event.target.value))}
            />
          </div>
          <label className="flex items-center gap-2 text-[11px] text-[var(--color-muted)]">
            <input
              type="checkbox"
              className="checkbox"
              checked={classAware}
              onChange={(event) => setClassAware(event.target.checked)}
            />
            {pick(language, 'class-wise suppression', '按类别抑制')}
          </label>
        </div>
      </div>

      <div className="grid gap-4 p-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <svg
            viewBox={`0 0 ${CANVAS} ${CANVAS}`}
            role="img"
            aria-label={pick(
              language,
              `${result.kept.length} boxes kept at IoU threshold ${threshold.toFixed(2)}`,
              `IoU 阈值 ${threshold.toFixed(2)} 下保留 ${result.kept.length} 个框`,
            )}
            className="w-full rounded-lg border border-[var(--color-line-soft)] bg-[#050608]"
          >
            {Array.from({ length: 9 }, (_, index) => (
              <g key={index} stroke="rgba(255,255,255,0.04)" strokeWidth={1}>
                <line x1={(index * CANVAS) / 8} x2={(index * CANVAS) / 8} y1={0} y2={CANVAS} />
                <line x1={0} x2={CANVAS} y1={(index * CANVAS) / 8} y2={(index * CANVAS) / 8} />
              </g>
            ))}
            {[...SCENARIO]
              .sort((a, b) => a.score - b.score)
              .map((box) => {
                const kept = keptIds.has(box.id);
                const color = CLASS_COLORS[box.cls] ?? '#8d95a0';
                return (
                  <g key={box.id} opacity={kept ? 1 : 0.45}>
                    <rect
                      x={box.rect.x * CANVAS}
                      y={box.rect.y * CANVAS}
                      width={box.rect.w * CANVAS}
                      height={box.rect.h * CANVAS}
                      fill={kept ? `${color}14` : 'transparent'}
                      stroke={kept ? color : 'var(--color-rose)'}
                      strokeWidth={kept ? 1.8 : 1.1}
                      strokeDasharray={kept ? undefined : '4 3'}
                    />
                    <text
                      x={box.rect.x * CANVAS + 4}
                      y={box.rect.y * CANVAS + 13}
                      className="mono"
                      fontSize={9.5}
                      fill={kept ? color : 'rgba(255,111,142,0.8)'}
                    >
                      {box.id} {box.score.toFixed(2)}
                    </text>
                  </g>
                );
              })}
          </svg>
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[9.5px] text-[var(--color-dim)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-[2px] w-3 bg-[var(--color-cyan)]" /> {pick(language, 'person', '人')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-[2px] w-3 bg-[var(--color-amber)]" /> {pick(language, 'car', '车')}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-[2px] w-3 border-t border-dashed border-[var(--color-rose)]" />{' '}
              {pick(language, 'suppressed', '被抑制')}
            </span>
            <span className="mono ml-auto">
              {result.kept.length} {pick(language, 'kept', '保留')} / {result.suppressed.length}{' '}
              {pick(language, 'removed', '移除')}
            </span>
          </div>
        </div>

        <div className="min-w-0">
          <div className="eyebrow mb-2">{pick(language, 'IoU matrix', 'IoU 矩阵')}</div>
          <div className="scroll-thin overflow-x-auto">
            <table className="data-table w-full">
              <caption className="sr-only">
                {pick(language, 'Pairwise IoU between candidate boxes, ordered by score', '候选框两两 IoU，按分数排序')}
              </caption>
              <thead>
                <tr>
                  <th scope="col">{pick(language, 'box', '框')}</th>
                  {ordered.map((box) => (
                    <th key={box.id} scope="col" className="text-center">
                      {box.id}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {ordered.map((box, row) => (
                  <tr key={box.id}>
                    <th
                      scope="row"
                      style={{
                        textTransform: 'none',
                        letterSpacing: 'normal',
                        fontSize: 10,
                        color: 'var(--color-muted)',
                      }}
                    >
                      {box.id} · {box.score.toFixed(2)}
                    </th>
                    {ordered.map((other, column) => {
                      const value = matrix[row]?.[column] ?? 0;
                      const sameClass = box.cls === other.cls;
                      const triggers = row !== column && sameClass && value >= threshold;
                      const crossing = row !== column && !sameClass && value >= threshold;
                      return (
                        <td
                          key={other.id}
                          className={cn(
                            'text-center text-[10px]',
                            row === column && 'text-[var(--color-dim)]',
                            triggers && 'bg-[rgba(255,180,84,0.12)] text-[var(--color-amber)]',
                            crossing && !classAware && 'bg-[rgba(255,111,142,0.12)] text-[var(--color-rose)]',
                            crossing && classAware && 'text-[var(--color-dim)]',
                          )}
                        >
                          {row === column ? '—' : value.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-3">
            <div className="eyebrow mb-2">{pick(language, 'What happened', '发生了什么')}</div>
            <ol className="space-y-1.5">
              {ordered.map((box) => {
                const removal = suppressedBy.get(box.id);
                return (
                  <li key={box.id} className="flex items-start gap-2 text-[11px] leading-relaxed">
                    <span className="mono mt-px w-14 shrink-0 text-[var(--color-dim)]">
                      {box.id} {box.score.toFixed(2)}
                    </span>
                    {removal ? (
                      <span className="text-[var(--color-rose)]">
                        {pick(language, 'removed by', '被移除，原因')} {removal.keptId} · IoU {removal.iou.toFixed(2)} ≥{' '}
                        {threshold.toFixed(2)}
                      </span>
                    ) : (
                      <span className="text-[var(--color-signal)]">
                        {pick(language, 'kept', '保留')} ·{' '}
                        {pick(language, box.label, CLASS_LABELS_ZH[box.cls] ?? box.label)}
                      </span>
                    )}
                  </li>
                );
              })}
            </ol>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-line-soft)] px-4 py-2.5 text-[11px] leading-relaxed text-[var(--color-dim)]">
        {pick(
          language,
          `Greedy NMS sorts by score, keeps the best box, then removes every lower-scoring box above the threshold. ${
            classAware
              ? 'Boxes of a different class never suppress each other — that is why D (car) survives on top of A (person).'
              : 'With class-wise suppression off, D (car) and A (person) compete and the better score wins.'
          }`,
          `贪心 NMS 按分数排序，保留最高分框，然后移除所有高于阈值的低分框。${
            classAware
              ? '不同类别的框不会互相抑制——所以 D（车）能保留在 A（人）上面。'
              : '关闭按类别抑制后，D（车）与 A（人）会竞争，分数更高的胜出。'
          }`,
        )}
      </div>
      {caption && (
        <figcaption className="border-t border-[var(--color-line-soft)] px-4 py-2 text-[11px] text-[var(--color-dim)]">
          {caption}
        </figcaption>
      )}
    </figure>
  );
}
