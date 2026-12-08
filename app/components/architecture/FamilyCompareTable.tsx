import { Link } from 'react-router';
import type { ModelFamily } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { buildCompareRows, type CompareGroup, type CompareRow, variantAtSize } from '@/lib/learn';

const GROUP_LABELS: Record<CompareGroup, { en: string; zh: string }> = {
  identity: { en: 'Identity', zh: '身份' },
  architecture: { en: 'Architecture', zh: '架构' },
  metrics: { en: 'COCO metrics', zh: 'COCO 指标' },
};

/**
 * Side-by-side family table shared by the Compare page and the lesson `compare`
 * block. Rows and highlight flags come from `buildCompareRows`, so cells that
 * differ from another selected family are tinted instead of guessed at.
 */
export function FamilyCompareTable({
  families,
  groups = ['identity', 'architecture', 'metrics'],
  size,
  onlyDifferences = false,
  className,
}: {
  families: ModelFamily[];
  groups?: CompareGroup[];
  size?: string;
  onlyDifferences?: boolean;
  className?: string;
}) {
  const { language } = useLanguage();
  if (families.length === 0) {
    return (
      <p className="text-[11.5px] text-[var(--color-dim)]">
        {pick(language, 'No families selected.', '尚未选择家族。')}
      </p>
    );
  }

  const rows = buildCompareRows(families, { groups, size, language });
  const visible = onlyDifferences ? rows.filter((row) => row.differs) : rows;
  const headed = visible.map((row, index) => ({
    row,
    showHeader: index === 0 || visible[index - 1]?.group !== row.group,
  }));
  // A null metric cell can mean "not measured" or "this family has no such
  // variant". The table knows the selected size, so it can say which.
  const missingVariant = families.map((family) => size !== undefined && variantAtSize(family.variants, size) === null);

  return (
    <div className={cn('scroll-thin overflow-x-auto', className)}>
      <p className="mono mb-1.5 text-[9px] text-[var(--color-dim)] md:hidden">
        {pick(language, 'Scroll sideways to compare every family.', '横向滑动以比较全部家族。')}
      </p>
      <table className="data-table w-full min-w-[520px]">
        <caption className="sr-only">
          {pick(
            language,
            `Side-by-side comparison of ${families.map((family) => family.name).join(', ')}`,
            `${families.map((family) => family.name).join('、')}的并排对比`,
          )}
        </caption>
        <thead>
          <tr>
            <th scope="col" className="sticky left-0 bg-[var(--color-panel)]">
              {pick(language, 'Field', '字段')}
            </th>
            {families.map((family) => (
              <th key={family.id} scope="col">
                {family.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {headed.length === 0 ? (
            <tr>
              <td colSpan={families.length + 1} className="text-[11.5px] text-[var(--color-dim)]">
                {pick(
                  language,
                  'Every compared field matches across the selected families.',
                  '所选家族的所有比较字段均相同。',
                )}
              </td>
            </tr>
          ) : (
            headed.map(({ row, showHeader }) => (
              <RowGroup
                key={row.id}
                row={row}
                showHeader={showHeader}
                columns={families.length}
                missingVariant={missingVariant}
                language={language}
              />
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}

function RowGroup({
  row,
  showHeader,
  columns,
  missingVariant,
  language,
}: {
  row: CompareRow;
  showHeader: boolean;
  columns: number;
  missingVariant: boolean[];
  language: 'en' | 'zh';
}) {
  return (
    <>
      {showHeader && (
        <tr>
          <th
            scope="colgroup"
            colSpan={columns + 1}
            style={{ borderBottomColor: 'var(--color-line)', paddingTop: 14, paddingBottom: 4 }}
          >
            <span className="eyebrow">{pick(language, GROUP_LABELS[row.group].en, GROUP_LABELS[row.group].zh)}</span>
          </th>
        </tr>
      )}
      <tr>
        <th
          scope="row"
          style={{ textTransform: 'none', letterSpacing: 'normal', fontSize: 11, color: 'var(--color-dim)' }}
          className="sticky left-0 bg-[var(--color-panel)] align-top font-normal whitespace-nowrap"
        >
          {row.glossaryId ? (
            <Link
              to={`/glossary?term=${encodeURIComponent(row.glossaryId)}`}
              className="underline decoration-[var(--color-line)] decoration-dotted underline-offset-2 transition-colors hover:text-[var(--color-signal)]"
            >
              {row.label}
            </Link>
          ) : (
            row.label
          )}
        </th>
        {row.values.map((value, index) => {
          const unpublished =
            row.group === 'metrics' && missingVariant[index]
              ? pick(language, 'not published for this size', '该尺寸未公布')
              : pick(language, 'not published', '未公布');
          return (
            <td
              key={`${row.id}-${index}`}
              data-differs={row.flags[index] && value !== null ? 'true' : undefined}
              className={cn(
                'align-top text-[11.5px] leading-relaxed',
                row.flags[index] && value !== null && 'bg-[rgba(200,255,77,0.05)] text-[var(--color-signal)]',
                value === null && 'text-[var(--color-dim)] italic',
              )}
            >
              {row.flags[index] && value !== null && (
                <span className="sr-only">{pick(language, 'differs: ', '不同：')}</span>
              )}
              {value ?? unpublished}
            </td>
          );
        })}
      </tr>
    </>
  );
}
