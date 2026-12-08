import { CheckCircle2, CircleHelp, ExternalLink, XCircle } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { ArchitectureDiagram } from '@/components/architecture/ArchitectureDiagram';
import { AssignmentPlayground } from '@/components/architecture/AssignmentPlayground';
import { EraTimeline } from '@/components/architecture/EraTimeline';
import { FamilyCompareTable } from '@/components/architecture/FamilyCompareTable';
import { KatexFormula } from '@/components/architecture/KatexFormula';
import { NmsPlayground } from '@/components/architecture/NmsPlayground';
import { ShapeCalculator } from '@/components/architecture/ShapeCalculator';
import { Callout, CopyButton, Panel } from '@/components/ui';
import type { LessonBlock } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { type Language, pick, useLanguage } from '@/lib/i18n';
import { resolveFamilies } from '@/lib/learn';
import { erasFor, familiesFor, familyById } from './content';
import { MarkdownLite } from './MarkdownLite';

/** Render one lesson block. Unknown or unresolvable references degrade to a note. */
export function LessonBlocks({ blocks }: { blocks: LessonBlock[] }) {
  return (
    <>
      {blocks.map((block, index) => (
        <div key={index} id={`block-${index}`} className="scroll-mt-[calc(var(--topbar)+20px)]">
          <LessonBlockView block={block} />
        </div>
      ))}
    </>
  );
}

export function LessonBlockView({ block }: { block: LessonBlock }) {
  const { language } = useLanguage();
  switch (block.type) {
    case 'prose':
      return (
        <section className="mb-8">
          {block.title && (
            <h2 className="mb-3 text-[18px] font-medium tracking-[-0.02em] text-[var(--color-text)]">{block.title}</h2>
          )}
          <MarkdownLite source={block.body} />
        </section>
      );

    case 'callout':
      return (
        <div className="mb-8">
          <Callout tone={block.tone} title={block.title}>
            <MarkdownLite source={block.body} compact />
          </Callout>
        </div>
      );

    case 'formula':
      return (
        <div className="mb-8">
          <KatexFormula latex={block.latex} caption={block.caption} />
        </div>
      );

    case 'code':
      return (
        <figure className="panel mb-8 overflow-hidden">
          <div className="flex items-center justify-between border-b border-[var(--color-line-soft)] px-3 py-2">
            <span className="mono text-[9px] tracking-[0.14em] text-[var(--color-dim)] uppercase">
              {block.language}
            </span>
            <CopyButton text={block.code} label={pick(language, 'Copy', '复制')} />
          </div>
          <pre className="scroll-thin mono overflow-x-auto p-3 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
            <code>{block.code}</code>
          </pre>
          {block.caption && (
            <figcaption className="border-t border-[var(--color-line-soft)] px-3 py-2 text-[11px] text-[var(--color-dim)]">
              {block.caption}
            </figcaption>
          )}
        </figure>
      );

    case 'diagram': {
      const family = familyById(block.family, language);
      if (!family) {
        return (
          <div className="mb-8">
            <Callout tone="warn" title={pick(language, 'Diagram unavailable', '架构图不可用')}>
              {pick(
                language,
                `Architecture details for ${block.family} are not available yet.`,
                `家族 ${block.family} 的架构资料暂未提供。`,
              )}
            </Callout>
          </div>
        );
      }
      return (
        <Panel
          title={`${family.name} · ${pick(language, 'block diagram', '架构图')}`}
          subtitle={`${family.year} · ${family.org} · ${family.architecture.backbone}`}
          className="mb-8"
        >
          <ArchitectureDiagram family={family} />
          {block.caption && <p className="mt-3 text-[11px] text-[var(--color-dim)]">{block.caption}</p>}
        </Panel>
      );
    }

    case 'timeline':
      return (
        <div className="mb-8">
          <EraTimeline eras={erasFor(language)} families={familiesFor(language)} compact />
        </div>
      );

    case 'compare': {
      const families = resolveFamilies(familiesFor(language), block.families);
      if (families.length < 2) {
        return (
          <div className="mb-8">
            <Callout tone="warn" title={pick(language, 'Comparison unavailable', '比较不可用')}>
              {pick(
                language,
                'This comparison needs at least two families with available details.',
                '并排比较至少需要两个已有资料的家族。',
              )}
            </Callout>
          </div>
        );
      }
      return (
        <div className="mb-8">
          <Panel
            title={pick(language, 'Side by side', '并排比较')}
            subtitle={block.caption ?? pick(language, 'Architecture fields only.', '仅比较架构字段。')}
          >
            <FamilyCompareTable families={families} groups={['architecture']} />
          </Panel>
        </div>
      );
    }

    case 'shapes':
      return (
        <div className="mb-8">
          <ShapeCalculator caption={block.caption} />
        </div>
      );

    case 'nms':
      return (
        <div className="mb-8">
          <NmsPlayground caption={block.caption} />
        </div>
      );

    case 'assignment':
      return (
        <div className="mb-8">
          <AssignmentPlayground caption={block.caption} />
        </div>
      );

    case 'exercise':
      return (
        <div className="mb-8">
          <Panel
            title={pick(language, 'Practice', '练习')}
            subtitle={pick(
              language,
              'Complete this in the lab, then check the result against the criteria below.',
              '在实验室中完成练习，然后对照下面的标准检查结果。',
            )}
          >
            <p className="text-[13px] leading-relaxed text-[var(--color-text)]">{block.prompt}</p>
            <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-muted)]">
              <span className="mono mr-2 text-[9px] text-[var(--color-signal)]">
                {pick(language, 'SUCCESS', '成功标准')}
              </span>
              {block.success}
            </p>
            {block.link && <ExerciseLink link={block.link} />}
          </Panel>
        </div>
      );

    case 'quiz':
      return (
        <div className="mb-8">
          <QuizBlock block={block} />
        </div>
      );

    default:
      return null;
  }
}

/** Destination labels: the same button must not call every room the playground. */
const EXERCISE_LINK_LABELS: { prefix: string; en: string; zh: string }[] = [
  { prefix: '/timeline', en: 'Open the evolution timeline', zh: '打开演进时间线' },
  { prefix: '/zoo', en: 'Open the model zoo', zh: '打开模型库' },
  { prefix: '/compare', en: 'Open comparison', zh: '打开对比' },
  { prefix: '/learn', en: 'Open the lesson', zh: '打开课程' },
  { prefix: '/playground', en: 'Open the playground', zh: '打开推理台' },
  { prefix: '/glossary', en: 'Open the glossary', zh: '打开术语表' },
  { prefix: '/about', en: 'Open About', zh: '打开关于' },
];

function exerciseLinkLabel(link: string, language: Language): string {
  if (!link.startsWith('/')) return pick(language, 'Open the resource', '打开资源');
  if (link === '/') return pick(language, 'Back to home', '回到首页');
  const target = EXERCISE_LINK_LABELS.find((entry) => link === entry.prefix || link.startsWith(`${entry.prefix}/`));
  return target ? pick(language, target.en, target.zh) : pick(language, 'Open the lab', '打开实验室');
}

function ExerciseLink({ link }: { link: string }) {
  const { language } = useLanguage();
  const label = exerciseLinkLabel(link, language);
  if (link.startsWith('/')) {
    return (
      <Link className="btn btn-sm mt-3" to={link}>
        {label}
      </Link>
    );
  }
  return (
    <a className="btn btn-sm mt-3" href={link}>
      {label} <ExternalLink size={11} />
    </a>
  );
}

function QuizBlock({ block }: { block: Extract<LessonBlock, { type: 'quiz' }> }) {
  const { language } = useLanguage();
  const [picked, setPicked] = useState<number | null>(null);
  const answerValid = Number.isInteger(block.answer) && block.answer >= 0 && block.answer < block.options.length;
  const solved = picked !== null && picked === block.answer;

  return (
    <Panel
      title={pick(language, 'Check yourself', '自测')}
      subtitle={
        answerValid
          ? pick(language, 'One answer is correct.', '只有一个正确答案。')
          : pick(language, 'This question is unavailable right now.', '这道题暂时无法作答。')
      }
      actions={
        picked !== null ? (
          <button type="button" className="btn btn-sm" onClick={() => setPicked(null)}>
            {pick(language, 'Try again', '再试一次')}
          </button>
        ) : undefined
      }
    >
      <p className="text-[13.5px] leading-relaxed text-[var(--color-text)]">{block.question}</p>
      <div className="mt-3 grid gap-1.5" role="group" aria-label={pick(language, 'Answer options', '答案选项')}>
        {block.options.map((option, index) => {
          const selected = picked === index;
          const correct = answerValid && index === block.answer;
          const reveal = picked !== null;
          return (
            <button
              key={index}
              type="button"
              aria-pressed={selected}
              onClick={() => setPicked(index)}
              className={cn(
                'flex items-start gap-2.5 rounded-lg border px-3 py-2 text-left text-[12.5px] leading-relaxed transition-colors',
                reveal && correct
                  ? 'border-[rgba(200,255,77,0.4)] bg-[rgba(200,255,77,0.06)] text-[var(--color-text)]'
                  : reveal && selected
                    ? 'border-[rgba(255,111,142,0.4)] bg-[rgba(255,111,142,0.06)] text-[var(--color-text)]'
                    : 'border-[var(--color-line-soft)] text-[var(--color-muted)] hover:border-[var(--color-line)] hover:text-[var(--color-text)]',
              )}
            >
              <span className="mono mt-px text-[10px] text-[var(--color-dim)]">{String.fromCharCode(65 + index)}</span>
              <span className="min-w-0 flex-1">{option}</span>
              {reveal && correct && <CheckCircle2 size={14} className="mt-px shrink-0 text-[var(--color-signal)]" />}
              {reveal && selected && !correct && (
                <XCircle size={14} className="mt-px shrink-0 text-[var(--color-rose)]" />
              )}
            </button>
          );
        })}
      </div>
      <div aria-live="polite" className="mt-3 min-h-[20px]">
        {picked !== null && (
          <div
            className={cn(
              'rounded-lg border px-3 py-2 text-[12px] leading-relaxed',
              solved
                ? 'border-[rgba(200,255,77,0.25)] bg-[rgba(200,255,77,0.04)] text-[var(--color-muted)]'
                : 'border-[rgba(255,180,84,0.25)] bg-[rgba(255,180,84,0.04)] text-[var(--color-muted)]',
            )}
          >
            <span
              className={cn(
                'mono mr-2 text-[9px] tracking-[0.14em]',
                solved ? 'text-[var(--color-signal)]' : 'text-[var(--color-amber)]',
              )}
            >
              {solved ? pick(language, 'CORRECT', '正确') : pick(language, 'NOT QUITE', '再想想')}
            </span>
            {block.explain}
          </div>
        )}
        {picked === null && (
          <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--color-dim)]">
            <CircleHelp size={12} />{' '}
            {pick(language, 'Pick an option to see the explanation.', '选择一个选项查看解释。')}
          </span>
        )}
      </div>
    </Panel>
  );
}
