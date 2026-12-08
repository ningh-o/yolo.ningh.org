import { ArrowUpRight, GitBranch, Layers, Scale } from 'lucide-react';
import { Link } from 'react-router';
import { EmptyState, PageHeader, Panel } from '@/components/ui';
import type { ModelFamily } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { familyStatusLabel, monthLabel, resolveFamilies, sortFamilies } from '@/lib/learn';
import { erasFor, familiesFor } from './content';

const STATUS_TONE: Record<ModelFamily['status'], string> = {
  latest: 'chip-signal',
  supported: 'chip-cyan',
  legacy: 'chip-amber',
  historic: 'chip',
};

/** Reads the structured field so the chip can never contradict the prose. */
function anchorMode(family: ModelFamily, language: 'en' | 'zh'): string {
  return family.architecture.anchorMode === 'anchor-free'
    ? language === 'zh'
      ? '无锚框'
      : 'anchor-free'
    : language === 'zh'
      ? '基于锚框'
      : 'anchor-based';
}

function FamilyCard({ family, previous }: { family: ModelFamily; previous: ModelFamily | undefined }) {
  const { language } = useLanguage();
  const losses = (family.architecture?.losses ?? []).slice(0, 3);
  const strides = (family.architecture?.strides ?? []).join('/');
  const compareHref = `/compare?families=${[previous?.id, family.id].filter(Boolean).join(',')}`;

  return (
    <article id={`family-${family.id}`} className="panel min-w-0 scroll-mt-[calc(var(--topbar)+20px)] p-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="mono text-[9.5px] tracking-[0.08em] text-[var(--color-cyan)]">
            {monthLabel(family.month, language)} {family.year}
          </div>
          <h3 className="mt-1 text-[15px] leading-tight font-medium">{family.name}</h3>
          <div className="text-[10.5px] text-[var(--color-dim)]">{family.org}</div>
        </div>
        <span className={cn('chip', STATUS_TONE[family.status] ?? 'chip')}>
          {familyStatusLabel(family.status, language)}
        </span>
      </div>

      <p className="mt-2 text-[11.5px] leading-relaxed text-[var(--color-muted)]">{family.tagline}</p>

      <div className="mt-3 flex flex-wrap gap-1">
        <span className="chip">{anchorMode(family, language)}</span>
        {strides && (
          <span className="chip">
            {pick(language, 'stride', '步幅')} {strides}
          </span>
        )}
        {losses.map((loss) => (
          <span key={loss} className="chip chip-wrap">
            {loss}
          </span>
        ))}
        {(family.architecture?.losses ?? []).length > losses.length && (
          <span className="chip">+{family.architecture.losses.length - losses.length}</span>
        )}
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-[var(--color-line-soft)] pt-2.5 text-[11px]">
        {family.paper ? (
          <a
            className="inline-flex items-center gap-1 text-[var(--color-muted)] hover:text-[var(--color-signal)]"
            href={family.paper.url}
            target="_blank"
            rel="noreferrer"
          >
            {pick(language, 'paper', '论文')} <ArrowUpRight size={10} />
          </a>
        ) : (
          <span className="text-[var(--color-dim)]">{pick(language, 'no paper link', '无论文链接')}</span>
        )}
        {family.code && (
          <a
            className="inline-flex items-center gap-1 text-[var(--color-muted)] hover:text-[var(--color-signal)]"
            href={family.code}
            target="_blank"
            rel="noreferrer"
          >
            {pick(language, 'code', '代码')} <ArrowUpRight size={10} />
          </a>
        )}
        <Link
          className="ml-auto inline-flex items-center gap-1 text-[var(--color-muted)] hover:text-[var(--color-signal)]"
          to={compareHref}
        >
          {pick(language, 'compare', '比较')}
        </Link>
      </div>
    </article>
  );
}

export default function TimelinePage() {
  const { language } = useLanguage();
  const families = sortFamilies(familiesFor(language));
  const eras = erasFor(language);
  const yearSpan =
    families.length > 0
      ? `${families[0]?.year} → ${families[families.length - 1]?.year}`
      : pick(language, 'timeline unavailable', '时间线资料正在整理中');
  const placed = new Set(eras.flatMap((era) => era.familyIds));
  const unplaced = families.filter((family) => !placed.has(family.id));

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'History · detection lineage', '历史 · 检测谱系')}
        title={pick(language, 'Evolution', '演进')}
        description={pick(
          language,
          'Chronological view of the families this lab covers. Each card links to the paper, the code and a side-by-side comparison; the era grouping explains which problem each release was answering.',
          '按时间顺序查看本站覆盖的模型家族。每张卡片都链接到论文、代码和并排比较；阶段分组说明每次发布在回答什么问题。',
        )}
        actions={
          <>
            <Link className="btn" to="/compare">
              <Scale size={13} /> {pick(language, 'Compare', '对比')}
            </Link>
            <Link className="btn" to="/learn">
              <GitBranch size={13} /> {pick(language, 'Curriculum', '课程')}
            </Link>
          </>
        }
        meta={
          <>
            <span className="chip">
              {families.length} {pick(language, 'families', '个家族')}
            </span>
            <span className="chip chip-cyan">{yearSpan}</span>
            <span className="chip">
              {eras.length} {pick(language, 'stages', '个阶段')}
            </span>
          </>
        }
      />

      {families.length === 0 ? (
        <Panel>
          <EmptyState
            icon={<Layers size={16} />}
            title={pick(language, 'No model families are available yet', '模型家族资料正在整理中')}
          >
            {pick(language, 'Family details will appear here when they are published.', '家族资料发布后会显示在这里。')}
          </EmptyState>
        </Panel>
      ) : (
        <div className="space-y-8">
          {eras.map((era) => {
            const members = resolveFamilies(families, era.familyIds);
            return (
              <section key={era.id}>
                <div className="mb-3 border-l-2 border-[var(--color-signal-dim)] pl-3">
                  <div className="flex flex-wrap items-baseline gap-x-3">
                    <h2 className="text-[15px] font-medium">{era.label}</h2>
                    <span className="mono text-[10px] text-[var(--color-cyan)]">{era.span}</span>
                    <span className="mono text-[9.5px] text-[var(--color-dim)]">
                      {members.length} {pick(language, members.length === 1 ? 'family' : 'families', '个家族')}
                    </span>
                  </div>
                  <p className="mt-1 max-w-3xl text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                    {era.summary}
                  </p>
                </div>
                {members.length === 0 ? (
                  <p className="text-[11.5px] text-[var(--color-dim)]">
                    {pick(
                      language,
                      'Family details for this stage are being prepared.',
                      '这个阶段的家族资料正在整理中。',
                    )}
                  </p>
                ) : (
                  <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                    {members.map((family) => (
                      <FamilyCard
                        key={family.id}
                        family={family}
                        previous={families[families.findIndex((entry) => entry.id === family.id) - 1]}
                      />
                    ))}
                  </div>
                )}
              </section>
            );
          })}

          {unplaced.length > 0 && (
            <section>
              <div className="mb-3 border-l-2 border-[var(--color-amber)] pl-3">
                <h2 className="text-[15px] font-medium">
                  {pick(language, 'Not assigned to a stage', '尚未归入任何阶段')}
                </h2>
                <p className="mt-1 text-[11.5px] text-[var(--color-muted)]">
                  {pick(
                    language,
                    'These families are in the catalogue but have not been assigned to a stage yet.',
                    '这些模型家族已在目录中，但尚未归入任何阶段。',
                  )}
                </p>
              </div>
              <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                {unplaced.map((family) => (
                  <FamilyCard key={family.id} family={family} previous={undefined} />
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </>
  );
}
