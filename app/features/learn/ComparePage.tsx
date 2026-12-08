import { Scale, X } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router';
import { FamilyCompareTable } from '@/components/architecture/FamilyCompareTable';
import { EmptyState, PageHeader, Panel } from '@/components/ui';
import type { ModelFamily } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import {
  buildCompareRows,
  defaultVariantSize,
  licenseLabel,
  parseFamilySelectionReport,
  resolveFamilies,
  sharedVariantSize,
  summarizeCompareRows,
  variantAtSize,
  variantLadder,
  variantSizes,
} from '@/lib/learn';
import { familiesFor } from './content';

const MAX_SELECTION = 4;

export default function ComparePage() {
  const { language } = useLanguage();
  const available = familiesFor(language);
  const [params, setParams] = useSearchParams();
  const [selected, setSelected] = useState<string[]>([]);
  const [dropped, setDropped] = useState<string[]>([]);
  const [sizeChoice, setSizeChoice] = useState<string | null>(null);
  const [onlyDifferences, setOnlyDifferences] = useState(false);
  const families = resolveFamilies(available, selected);
  const sizes = variantSizes(families);
  const size = sizeChoice && sizes.includes(sizeChoice) ? sizeChoice : defaultVariantSize(families);
  const rows = buildCompareRows(families, { size: size ?? undefined, language });
  const summary = summarizeCompareRows(rows);
  const differingRows = rows.filter((row) => row.differs);
  // v1/v4 publish at 416/512/608 px while v8+ publish at 640 px. A table that
  // places those mAP cells in one row must say the baseline is not controlled.
  const mixedInputs = new Set(families.map((family) => family.architecture.input.trim())).size > 1;

  // Prerendered HTML has no query string; adopt ?families= and ?size= after hydration.
  useEffect(() => {
    const parsed = parseFamilySelectionReport(params.get('families'), familiesFor(language), MAX_SELECTION);
    setSelected(parsed.selection);
    setDropped(parsed.dropped);
    // A shared link may name a size this selection does not publish; drop it so
    // the page can fall back to a real size instead of rendering every metric empty.
    const adopted = params.get('size');
    const published = variantSizes(resolveFamilies(familiesFor(language), parsed.selection));
    if (adopted && published.includes(adopted)) {
      setSizeChoice(adopted);
      return;
    }
    setSizeChoice(null);
    if (adopted !== null) {
      const next = new URLSearchParams(params);
      next.delete('size');
      setParams(next, { replace: true });
    }
  }, [params, language, setParams]);

  const writeSelection = (ids: string[]) => {
    setSelected(ids);
    const next = new URLSearchParams(params);
    if (ids.length > 0) next.set('families', ids.join(','));
    else next.delete('families');
    // A size that the new selection does not publish must not linger in the link.
    if (sizeChoice && !variantSizes(resolveFamilies(available, ids)).includes(sizeChoice)) {
      next.delete('size');
      setSizeChoice(null);
    }
    setParams(next, { replace: true });
  };

  const writeSize = (nextSize: string) => {
    setSizeChoice(nextSize);
    const next = new URLSearchParams(params);
    next.set('size', nextSize);
    setParams(next, { replace: true });
  };

  const toggleFamily = (family: ModelFamily) => {
    if (selected.includes(family.id)) {
      writeSelection(selected.filter((id) => id !== family.id));
      return;
    }
    if (selected.length >= MAX_SELECTION) return;
    writeSelection([...selected, family.id]);
  };

  const newest = available[available.length - 1];
  const oldest = available[0];
  const quickPairs: ModelFamily[][] = [];
  if (oldest && newest && oldest.id !== newest.id) quickPairs.push([oldest, newest]);
  if (available.length >= 2) {
    const previous = available[available.length - 2];
    if (previous && newest && previous.id !== oldest?.id) quickPairs.push([previous, newest]);
  }

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'Architectures · side by side', '架构 · 并排比较')}
        title={pick(language, 'Compare', '对比')}
        description={pick(
          language,
          'Pick two to four families, choose a variant size, and read what actually changed: architecture fields, benchmark numbers, the full variant ladder and the changes each generation introduced. Field labels link to the glossary, and unpublished numbers stay marked instead of being estimated.',
          '选择两到四个家族和一个变体尺寸，阅读实际变化：架构字段、基准指标、完整变体阶梯，以及每一代引入的改动。字段名称可跳转到术语表，未公布的数字保持标注，而不是估算。',
        )}
        meta={
          <>
            <span className="chip">
              {available.length} {pick(language, 'families available', '个家族可用')}
            </span>
            <span className={cn('chip', selected.length >= 2 && 'chip-signal')}>
              {selected.length} {pick(language, 'selected', '已选')}
            </span>
            {families.length > 0 && size && (
              <span className="chip chip-cyan">
                {pick(language, 'size', '尺寸')} {size}
              </span>
            )}
            <span className="chip chip-cyan">
              {pick(language, 'selection and size stay in the link', '选择与尺寸会保留在链接中')}
            </span>
          </>
        }
      />

      <Panel
        title={pick(language, 'Selection', '选择')}
        subtitle={pick(
          language,
          `Choose 2–${MAX_SELECTION} families, then the variant size used by the metric rows. ${MAX_SELECTION - selected.length} more can be added.`,
          `选择 2–${MAX_SELECTION} 个家族，再选择指标行使用的变体尺寸；还可添加 ${MAX_SELECTION - selected.length} 个。`,
        )}
        actions={
          selected.length > 0 ? (
            <button type="button" className="btn btn-sm" onClick={() => writeSelection([])}>
              {pick(language, 'Clear', '清空')}
            </button>
          ) : undefined
        }
        className="mb-4"
      >
        <div className="flex flex-wrap gap-1.5">
          {available.map((family) => {
            const active = selected.includes(family.id);
            const full = !active && selected.length >= MAX_SELECTION;
            return (
              <button
                key={family.id}
                type="button"
                aria-pressed={active}
                disabled={full}
                onClick={() => toggleFamily(family)}
                className={cn(
                  'chip transition-colors',
                  active && 'border-[rgba(200,255,77,0.4)] bg-[rgba(200,255,77,0.07)] text-[var(--color-signal)]',
                  full && 'opacity-40',
                )}
              >
                {active && <X size={9} />}
                {family.name}
                <span className="text-[var(--color-dim)]">{family.year}</span>
              </button>
            );
          })}
          {available.length === 0 && (
            <span className="text-[11.5px] text-[var(--color-dim)]">
              {pick(language, 'No model families are available yet.', '模型家族资料正在整理中。')}
            </span>
          )}
        </div>

        <div
          role="group"
          aria-label={pick(language, 'Variant size', '变体尺寸')}
          className="mt-3 border-t border-[var(--color-line-soft)] pt-3"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="eyebrow">{pick(language, 'Variant size', '变体尺寸')}</span>
            {sizes.length > 0 ? (
              sizes.map((option) => (
                <button
                  key={option}
                  type="button"
                  aria-pressed={size === option}
                  onClick={() => writeSize(option)}
                  className={cn(
                    'chip mono min-w-7 justify-center',
                    size === option &&
                      'border-[rgba(200,255,77,0.4)] bg-[rgba(200,255,77,0.07)] text-[var(--color-signal)]',
                  )}
                >
                  {option}
                </button>
              ))
            ) : (
              <span className="text-[11px] text-[var(--color-dim)]">
                {pick(language, 'Select a family to list its published sizes.', '选择家族后会列出其已公布的尺寸。')}
              </span>
            )}
          </div>
          <p className="mt-1.5 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
            {pick(
              language,
              'Metric rows use this size. A family without it shows “not published for this size” instead of borrowing another variant.',
              '指标行使用该尺寸。没有该尺寸的家族会显示“该尺寸未公布”，而不会借用其他变体。',
            )}
          </p>
          {size && sharedVariantSize(families) === null && (
            <p className="mt-1 text-[10.5px] leading-relaxed text-[var(--color-amber)]">
              {pick(
                language,
                `No single size is published by every selected family. The metrics use ${size}, a size at least one family publishes.`,
                `没有哪个尺寸被所有所选家族公布。指标使用 ${size}，这是至少一个家族公布过的尺寸。`,
              )}
            </p>
          )}
        </div>
      </Panel>

      {dropped.length > 0 && (
        <p role="status" className="mb-4 text-[11px] text-[var(--color-amber)]">
          {pick(
            language,
            `Ignored unknown family ids: ${dropped.join(', ')}.`,
            `已忽略未知家族标识：${dropped.join('、')}。`,
          )}
        </p>
      )}

      {families.length < 2 ? (
        <Panel>
          <EmptyState
            icon={<Scale size={16} />}
            title={pick(language, 'Select at least two families', '至少选择两个家族')}
            action={
              quickPairs.length > 0 ? (
                <div className="flex flex-wrap justify-center gap-2">
                  {quickPairs.map((pair) => (
                    <button
                      key={pair.map((family) => family.id).join('-')}
                      type="button"
                      className="btn btn-sm"
                      onClick={() => writeSelection(pair.map((family) => family.id))}
                    >
                      {pair.map((family) => family.name).join(' vs ')}
                    </button>
                  ))}
                </div>
              ) : (
                <Link className="btn btn-sm" to="/timeline">
                  {pick(language, 'Browse the timeline', '浏览时间线')}
                </Link>
              )
            }
          >
            {pick(
              language,
              'Comparisons need two or more columns. Pick families above, or start from a suggested pair.',
              '比较至少需要两列。请在上方选择家族，或从一个建议组合开始。',
            )}
          </EmptyState>
        </Panel>
      ) : (
        <>
          <Panel
            title={pick(language, 'Difference summary', '差异摘要')}
            subtitle={
              size
                ? pick(
                    language,
                    `${summary.differing} of ${summary.total} compared fields differ at size ${size}.`,
                    `尺寸 ${size} 下共有 ${summary.total} 个比较字段，其中 ${summary.differing} 个不同。`,
                  )
                : pick(
                    language,
                    'No selected family publishes a variant size yet, so metric cells stay unpublished.',
                    '所选家族尚未公布可比较的变体尺寸，因此指标单元格保持未公布。',
                  )
            }
            actions={
              <label className="flex cursor-pointer items-center gap-1.5 text-[10.5px] text-[var(--color-muted)]">
                <input
                  type="checkbox"
                  className="checkbox"
                  checked={onlyDifferences}
                  onChange={(event) => setOnlyDifferences(event.target.checked)}
                />
                {pick(language, 'Only differences', '仅显示差异')}
              </label>
            }
            className="mb-4"
          >
            {differingRows.length === 0 ? (
              <p className="text-[11.5px] text-[var(--color-dim)]">
                {pick(
                  language,
                  'Every compared field matches across the selected families at this size.',
                  '所选家族在该尺寸下的比较字段全部相同。',
                )}
              </p>
            ) : (
              <>
                <div className="flex flex-wrap gap-1">
                  {summary.labels.map((label) => (
                    <span key={label} className="chip chip-signal">
                      {label}
                    </span>
                  ))}
                </div>
                <div className="mt-3 grid gap-2 sm:grid-cols-2">
                  {families.map((family, index) => (
                    <div
                      key={family.id}
                      className="min-w-0 rounded-md border border-[var(--color-line-soft)] bg-[var(--color-panel-2)] p-2.5"
                    >
                      <div className="mono text-[9px] tracking-[0.08em] text-[var(--color-dim)] uppercase">
                        {family.name}
                      </div>
                      <dl className="mt-1.5 grid gap-1">
                        {differingRows.map((row) => {
                          const missingAtSize =
                            row.group === 'metrics' && size !== null && variantAtSize(family.variants, size) === null;
                          const unpublished = missingAtSize
                            ? pick(language, 'not published for this size', '该尺寸未公布')
                            : pick(language, 'not published', '未公布');
                          return (
                            <div key={row.id} className="flex gap-2 text-[10.5px] leading-relaxed">
                              <dt className="w-20 shrink-0 text-[var(--color-dim)]">{row.label}</dt>
                              <dd
                                title={row.values[index] ?? unpublished}
                                className={cn(
                                  'line-clamp-2 min-w-0 break-words',
                                  row.values[index] === null
                                    ? 'italic text-[var(--color-dim)]'
                                    : 'text-[var(--color-muted)]',
                                )}
                              >
                                {row.values[index] ?? unpublished}
                              </dd>
                            </div>
                          );
                        })}
                      </dl>
                    </div>
                  ))}
                </div>
              </>
            )}
          </Panel>

          <Panel
            title={pick(language, 'Side-by-side comparison', '并排对比')}
            subtitle={pick(
              language,
              'Highlighted cells differ from at least one other selected family. Field labels link to the glossary.',
              '高亮单元格表示与至少一个其他所选家族不同。字段名称可跳转到术语表。',
            )}
            padded={false}
          >
            <FamilyCompareTable families={families} size={size ?? undefined} onlyDifferences={onlyDifferences} />
            <p
              role="note"
              className="border-t border-[var(--color-line-soft)] px-4 py-3 text-[10.5px] leading-relaxed text-[var(--color-dim)]"
            >
              {mixedInputs
                ? pick(
                    language,
                    'These families publish metrics at different input sizes; the mAP row is not a controlled comparison. Read the metrics note for each family in the variant ladder.',
                    '这些家族在不同输入尺寸下公布指标；mAP 行不是受控对比。请阅读变体阶梯中每个家族的指标说明。',
                  )
                : pick(
                    language,
                    'mAP cells follow each family’s published benchmark. Read the metrics note before quoting a cross-generation delta.',
                    'mAP 单元格遵循每个家族公布的基准。引用跨代差值前请阅读指标说明。',
                  )}
            </p>
          </Panel>

          <Panel
            title={pick(language, 'Variant ladder', '变体阶梯')}
            subtitle={pick(
              language,
              'Every published variant for each selected family. Unmeasured cells stay marked instead of being estimated.',
              '每个所选家族已公布的全部变体。未测量单元格保持标注，而不是估算。',
            )}
            padded={false}
            className="mt-4"
          >
            <div className="divide-y divide-[var(--color-line-soft)]">
              {families.map((family) => (
                <FamilyLadder key={family.id} family={family} language={language} />
              ))}
            </div>
          </Panel>

          <Panel
            title={pick(language, 'Why it changed', '为何变化')}
            subtitle={pick(
              language,
              'What each generation changed relative to its predecessor.',
              '每一代相对上一代的变化。',
            )}
            className="mt-4"
          >
            <div className="grid gap-4 md:grid-cols-2">
              {families.map((family) => (
                <section key={family.id} className="min-w-0">
                  <h3 className="text-[12.5px] font-medium">{family.name}</h3>
                  {family.changes.length > 0 ? (
                    <ul className="mt-1.5 grid gap-1">
                      {family.changes.map((change) => (
                        <li key={change} className="flex gap-1.5 text-[11px] leading-relaxed text-[var(--color-muted)]">
                          <span className="text-[var(--color-signal)]">·</span>
                          <span className="min-w-0">{change}</span>
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-1.5 text-[11px] text-[var(--color-dim)]">
                      {pick(language, 'No change list is published for this family.', '此家族没有公布变化清单。')}
                    </p>
                  )}
                </section>
              ))}
            </div>
          </Panel>
          <Panel
            title={pick(language, 'Strengths and limits', '优势与局限')}
            subtitle={pick(
              language,
              'What each family is good at, and where it gives something up.',
              '每个家族擅长什么，又在哪些方面有所取舍。',
            )}
            className="mt-4"
          >
            <div className="grid gap-4 md:grid-cols-2">
              {families.map((family) => (
                <section key={family.id} className="min-w-0">
                  <h3 className="text-[12.5px] font-medium">{family.name}</h3>
                  <p className="eyebrow mt-2">{pick(language, 'Strengths', '优势')}</p>
                  <ul className="mt-1 grid gap-1">
                    {family.strengths.map((item) => (
                      <li key={item} className="flex gap-1.5 text-[11px] leading-relaxed text-[var(--color-muted)]">
                        <span className="text-[var(--color-signal)]">+</span>
                        <span className="min-w-0">{item}</span>
                      </li>
                    ))}
                  </ul>
                  <p className="eyebrow mt-2">{pick(language, 'Limits', '局限')}</p>
                  <ul className="mt-1 grid gap-1">
                    {family.limits.map((item) => (
                      <li key={item} className="flex gap-1.5 text-[11px] leading-relaxed text-[var(--color-muted)]">
                        <span className="text-[var(--color-amber)]">−</span>
                        <span className="min-w-0">{item}</span>
                      </li>
                    ))}
                  </ul>
                </section>
              ))}
            </div>
          </Panel>
        </>
      )}
    </>
  );
}

function FamilyLadder({ family, language }: { family: ModelFamily; language: 'en' | 'zh' }) {
  const rows = variantLadder(family);
  const notes = rows.filter((row) => row.note !== null);
  const notPublished = pick(language, 'not published', '未公布');

  return (
    <section className="p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-[12.5px] font-medium">{family.name}</h3>
        <span className="mono text-[9.5px] text-[var(--color-dim)]">{licenseLabel(family.license, language)}</span>
      </div>

      {rows.length === 0 ? (
        <p className="mt-2 text-[11px] text-[var(--color-dim)]">
          {pick(language, 'No variants are published for this family.', '此家族尚未公布变体。')}
        </p>
      ) : (
        <div className="scroll-thin mt-2 overflow-x-auto">
          <table className="data-table w-full min-w-[400px]">
            <thead>
              <tr>
                <th scope="col">{pick(language, 'Size', '尺寸')}</th>
                <th scope="col">{pick(language, 'Params', '参数量')}</th>
                <th scope="col">GFLOPs</th>
                <th scope="col">{pick(language, 'COCO mAP@50-95', 'COCO mAP@50-95')}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.size}>
                  <th
                    scope="row"
                    style={{
                      textTransform: 'none',
                      letterSpacing: 'normal',
                      fontSize: 11,
                      color: 'var(--color-text)',
                    }}
                    className="sticky left-0 bg-[var(--color-panel)] align-top font-normal whitespace-nowrap"
                  >
                    <span className="mono">{row.size}</span>
                    <span className="mt-0.5 block text-[9.5px] text-[var(--color-dim)]">{row.label}</span>
                  </th>
                  <td className={cn(row.params === null && 'text-[var(--color-dim)] italic')}>
                    {row.params ?? notPublished}
                  </td>
                  <td className={cn(row.gflops === null && 'text-[var(--color-dim)] italic')}>
                    {row.gflops ?? notPublished}
                  </td>
                  <td className={cn(row.map === null && 'text-[var(--color-dim)] italic')}>
                    {row.map ?? notPublished}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {notes.length > 0 && (
        <ul className="mt-2 grid gap-1">
          {notes.map((row) => (
            <li key={row.size} className="text-[10.5px] leading-relaxed text-[var(--color-dim)]">
              <span className="mono text-[9.5px]">{row.label}</span> {row.note}
            </li>
          ))}
        </ul>
      )}

      <p className="mt-2 text-[10.5px] leading-relaxed text-[var(--color-dim)]">
        {family.metricsNote ??
          pick(
            language,
            'No metric note is published for this family; check the paper before quoting a number.',
            '此家族没有公布指标说明；引用数字前请核对论文。',
          )}
      </p>
    </section>
  );
}
