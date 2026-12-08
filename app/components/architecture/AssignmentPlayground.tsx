import { useMemo, useState } from 'react';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { iou } from '@/lib/vision';

const GRID = 16;
const CANVAS = 320;
const CELL = CANVAS / GRID;
const DEFAULT_MATCH_IOU = 0.3;
/** YOLOv8 TAL keeps the ten best-aligned candidates per ground-truth box. */
const TAL_TOPK = 10;
const GT = { x: 0.34, y: 0.3, w: 0.2, h: 0.32 };
const PRIORS = [
  { w: 0.28, h: 0.2, color: 'var(--color-cyan)' },
  { w: 0.16, h: 0.28, color: 'var(--color-amber)' },
  { w: 0.4, h: 0.38, color: 'var(--color-violet)' },
];
const FREE_COLOR = 'var(--color-signal)';

type Mode = 'anchor' | 'post';

interface PositiveCell {
  col: number;
  row: number;
  /** Index into PRIORS, or -1 for the anchor-free assignment. */
  prior: number;
  bestIou: number;
}

function cellCenter(col: number, row: number): { cx: number; cy: number } {
  return { cx: (col + 0.5) / GRID, cy: (row + 0.5) / GRID };
}

/** Anchor mode: a cell is positive when its best prior overlaps the GT box. */
function anchorAssignments(threshold: number): PositiveCell[] {
  const cells: PositiveCell[] = [];
  for (let row = 0; row < GRID; row += 1) {
    for (let col = 0; col < GRID; col += 1) {
      const { cx, cy } = cellCenter(col, row);
      let best = { prior: 0, bestIou: 0 };
      PRIORS.forEach((prior, index) => {
        const overlap = iou({ x: cx - prior.w / 2, y: cy - prior.h / 2, w: prior.w, h: prior.h }, GT);
        if (overlap > best.bestIou) best = { prior: index, bestIou: overlap };
      });
      if (best.bestIou >= threshold) cells.push({ col, row, prior: best.prior, bestIou: best.bestIou });
    }
  }
  return cells;
}

/** Anchor-free mode: a cell is positive when its centre falls inside the GT box. */
function centreAssignments(): PositiveCell[] {
  const cells: PositiveCell[] = [];
  for (let row = 0; row < GRID; row += 1) {
    for (let col = 0; col < GRID; col += 1) {
      const { cx, cy } = cellCenter(col, row);
      const inside = cx >= GT.x && cx <= GT.x + GT.w && cy >= GT.y && cy <= GT.y + GT.h;
      if (inside) cells.push({ col, row, prior: -1, bestIou: 1 });
    }
  }
  return cells;
}

/**
 * Label-assignment comparison: anchor priors versus anchor-free points on the
 * same 16x16 grid and ground-truth box. Both panels compute their positives
 * for real, and the footnote states where the simplified rule stops matching a
 * production assigner.
 */
export function AssignmentPlayground({ caption, className }: { caption?: string; className?: string }) {
  const { language } = useLanguage();
  const [mode, setMode] = useState<Mode>('anchor');
  const [matchIou, setMatchIou] = useState(DEFAULT_MATCH_IOU);
  const anchorCells = useMemo(() => anchorAssignments(matchIou), [matchIou]);
  const freeCells = useMemo(centreAssignments, []);
  const positives = mode === 'anchor' ? anchorCells : freeCells;

  return (
    <figure className={cn('panel overflow-hidden', className)}>
      <div className="border-b border-[var(--color-line-soft)] px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex gap-1" role="group" aria-label={pick(language, 'Assignment strategy', '分配策略')}>
            {[
              { id: 'anchor' as const, label: pick(language, 'Anchor-based', '基于锚框') },
              { id: 'post' as const, label: pick(language, 'Anchor-free', '无锚框') },
            ].map((option) => (
              <button
                key={option.id}
                type="button"
                aria-pressed={mode === option.id}
                onClick={() => setMode(option.id)}
                className={cn(
                  'btn btn-sm',
                  mode === option.id && 'border-[rgba(200,255,77,0.4)] text-[var(--color-signal)]',
                )}
              >
                {option.label}
              </button>
            ))}
          </div>
          <span className="mono text-[10px] text-[var(--color-dim)]">
            {positives.length} / {GRID * GRID} {pick(language, 'cells positive', '个正样本格子')}
          </span>
        </div>
        {mode === 'anchor' && (
          <div className="mt-3">
            <div className="eyebrow mb-1.5">
              {pick(language, 'Match IoU', '匹配 IoU')}{' '}
              <span className="mono ml-1 text-[var(--color-signal)]">{matchIou.toFixed(2)}</span>
            </div>
            <input
              type="range"
              className="range"
              min={0.05}
              max={0.95}
              step={0.01}
              value={matchIou}
              aria-label={pick(language, 'Match IoU threshold', '匹配 IoU 阈值')}
              onChange={(event) => setMatchIou(Number(event.target.value))}
            />
          </div>
        )}
      </div>

      <div className="grid gap-4 p-4 sm:grid-cols-[minmax(0,1fr)_168px]">
        <svg
          viewBox={`0 0 ${CANVAS} ${CANVAS}`}
          role="img"
          aria-label={`${pick(language, mode === 'anchor' ? 'Anchor-based' : 'Anchor-free', mode === 'anchor' ? '基于锚框' : '无锚框')} ${pick(language, 'assignment on a grid', '分配，网格')} ${GRID} × ${GRID}`}
          className="w-full rounded-lg border border-[var(--color-line-soft)] bg-[#050608]"
        >
          {Array.from({ length: GRID + 1 }, (_, index) => (
            <g key={index} stroke="rgba(255,255,255,0.055)" strokeWidth={1}>
              <line x1={index * CELL} x2={index * CELL} y1={0} y2={CANVAS} />
              <line x1={0} x2={CANVAS} y1={index * CELL} y2={index * CELL} />
            </g>
          ))}

          {positives.map((cell) => {
            const color = cell.prior >= 0 ? (PRIORS[cell.prior]?.color ?? FREE_COLOR) : FREE_COLOR;
            return (
              <rect
                key={`${cell.col}-${cell.row}`}
                x={cell.col * CELL + 1}
                y={cell.row * CELL + 1}
                width={CELL - 2}
                height={CELL - 2}
                fill={color}
                fillOpacity={0.34}
                stroke={color}
                strokeOpacity={0.8}
                strokeWidth={1}
              />
            );
          })}

          <rect
            x={GT.x * CANVAS}
            y={GT.y * CANVAS}
            width={GT.w * CANVAS}
            height={GT.h * CANVAS}
            fill="none"
            stroke="var(--color-text)"
            strokeWidth={1.6}
            strokeDasharray="5 3"
          />
          <text x={GT.x * CANVAS + 4} y={GT.y * CANVAS - 4} className="mono" fontSize={9} fill="var(--color-muted)">
            {pick(language, 'GT', '真值')}
          </text>
        </svg>

        <div className="min-w-0">
          <div className="eyebrow mb-2">{pick(language, 'Priors per cell', '每个格子的先验框')}</div>
          {mode === 'anchor' ? (
            <>
              <svg
                viewBox="0 0 100 100"
                role="img"
                aria-label={pick(language, 'Three anchor priors', '三个锚框先验')}
                className="mb-2 h-[92px] w-[92px]"
              >
                <rect x={1} y={1} width={98} height={98} fill="none" stroke="var(--color-line)" strokeDasharray="3 3" />
                {PRIORS.map((prior, index) => (
                  <rect
                    key={index}
                    x={50 - ((prior.w / 0.5) * 100) / 2}
                    y={50 - ((prior.h / 0.5) * 100) / 2}
                    width={(prior.w / 0.5) * 100}
                    height={(prior.h / 0.5) * 100}
                    fill="none"
                    stroke={prior.color}
                    strokeWidth={1.4}
                  />
                ))}
              </svg>
              <ul className="space-y-1">
                {PRIORS.map((prior, index) => (
                  <li key={index} className="mono flex items-center gap-1.5 text-[9.5px] text-[var(--color-dim)]">
                    <span className="h-1.5 w-1.5 rounded-full" style={{ background: prior.color }} />
                    {prior.w.toFixed(2)} × {prior.h.toFixed(2)}
                    <span className="ml-auto">{anchorCells.filter((cell) => cell.prior === index).length}</span>
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <>
              <p className="text-[10.5px] leading-relaxed text-[var(--color-dim)]">
                {pick(
                  language,
                  'No priors. Each cell predicts four distances and a class score from its own point.',
                  '没有先验框。每个格子从自己的中心预测四个距离和一个类别分数。',
                )}
              </p>
              <div className="mt-3 border-t border-[var(--color-line-soft)] pt-2">
                <div className="mono text-[10px] text-[var(--color-muted)]">
                  {pick(language, 'TAL alignment', 'TAL 对齐度')}
                </div>
                <div className="mt-1 text-[10px] leading-relaxed text-[var(--color-dim)]">
                  {pick(language, 'score × IoU', '分数 × IoU')}
                </div>
                <div className="mono mt-2 text-[10px] text-[var(--color-muted)]">top-k</div>
                <div className="mt-1 text-[10px] leading-relaxed text-[var(--color-dim)]">
                  {pick(language, `${TAL_TOPK} candidates per ground-truth box`, `每个真值框 ${TAL_TOPK} 个候选`)}
                </div>
              </div>
            </>
          )}
          <div className="mt-3 border-t border-[var(--color-line-soft)] pt-2">
            <div className="mono text-[10px] text-[var(--color-muted)]">
              {mode === 'anchor' ? GRID * GRID * PRIORS.length : GRID * GRID} {pick(language, 'predictions', '个预测')}
            </div>
            <div className="mt-1 text-[10px] leading-relaxed text-[var(--color-dim)]">
              {mode === 'anchor'
                ? pick(language, 'cells × 3 priors', '格子 × 3 个先验')
                : pick(language, 'cells × 1 point', '格子 × 1 个点')}
            </div>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-line-soft)] px-4 py-2.5 text-[11px] leading-relaxed text-[var(--color-dim)]">
        {mode === 'anchor' ? (
          <>
            {pick(
              language,
              'Every cell carries the three priors. A cell becomes positive when its best prior overlaps the ground truth by',
              '每个格子都带有三个先验框。当某个格子的最佳先验与真值框的 IoU 达到',
            )}{' '}
            <span className="mono">≥ {matchIou.toFixed(2)}</span>{' '}
            {pick(
              language,
              'IoU, so the priors decide which cells can ever fire. YOLOv2–v7 paired this with cross-grid expansion and anchor clustering on the training set.',
              '以上时，该格子成为正样本；因此先验框决定了哪些格子能响应。YOLOv2–v7 还把这一规则与跨网格扩展、训练集锚框聚类配合使用。',
            )}
          </>
        ) : (
          pick(
            language,
            'A cell becomes positive when its centre lands inside the ground truth. No anchor shapes to cluster, but the assigner still has to choose which of these candidates win: YOLOv8’s TAL ranks them by classification score × IoU and keeps the top-k.',
            '当格子中心落在真值框内时，该格子成为正样本。没有锚框形状需要聚类，但分配器仍要决定哪些候选胜出：YOLOv8 的 TAL 按分类分数 × IoU 排序并保留 top-k。',
          )
        )}{' '}
        {pick(
          language,
          'This panel shows the matching core only — production assigners add score alignment, top-k selection and multi-level rules.',
          '这个面板只展示匹配核心——生产分配器还会加入分数对齐、top-k 选择与多层级规则。',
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
