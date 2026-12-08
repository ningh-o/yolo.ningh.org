import { Link } from 'react-router';
import type { EvolutionEra, ModelFamily } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { resolveFamilies } from '@/lib/learn';

/**
 * Chronological era strip: one column per era, one chip per family. Used on the
 * timeline page and inside lesson `timeline` blocks; families missing from the
 * current content build are skipped rather than rendered as broken links.
 */
export function EraTimeline({
  eras,
  families,
  compact = false,
  className,
}: {
  eras: EvolutionEra[];
  families: ModelFamily[];
  compact?: boolean;
  className?: string;
}) {
  const { language } = useLanguage();
  if (eras.length === 0) {
    return (
      <p className="text-[11.5px] text-[var(--color-dim)]">
        {pick(language, 'No eras are available yet.', '阶段资料正在整理中。')}
      </p>
    );
  }

  return (
    <div className={cn('scroll-thin overflow-x-auto pb-1', className)}>
      <div className="flex min-w-max items-stretch gap-2">
        {eras.map((era, index) => {
          const members = resolveFamilies(families, era.familyIds);
          return (
            <div
              key={era.id}
              className={cn(
                'flex w-[210px] shrink-0 flex-col rounded-lg border border-[var(--color-line-soft)] bg-white/[0.012]',
                compact ? 'p-2.5' : 'p-3',
              )}
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className="mono text-[9px] text-[var(--color-dim)]">0{index + 1}</span>
                <span className="mono text-[9px] text-[var(--color-cyan)]">{era.span}</span>
              </div>
              <div className="mt-1 text-[12px] text-[var(--color-text)]">{era.label}</div>
              {!compact && <p className="mt-1 text-[10.5px] leading-relaxed text-[var(--color-dim)]">{era.summary}</p>}
              <div className="mt-2 flex flex-wrap gap-1">
                {members.map((family) => (
                  <Link
                    key={family.id}
                    to={`/timeline#family-${family.id}`}
                    className="chip hover:border-[rgba(200,255,77,0.35)] hover:text-[var(--color-signal)]"
                  >
                    {family.name}
                  </Link>
                ))}
                {members.length === 0 && (
                  <span className="text-[10px] text-[var(--color-dim)]">
                    {pick(language, 'Family details are being prepared.', '家族资料正在整理中。')}
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
