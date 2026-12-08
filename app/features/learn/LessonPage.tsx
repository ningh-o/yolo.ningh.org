import { ArrowLeft, ArrowRight, CheckCircle2, Circle, Clock, ListTree, SearchX } from 'lucide-react';
import { useEffect } from 'react';
import { Link, useParams } from 'react-router';
import { Breadcrumb, EmptyState, PageHeader, Panel, Progress } from '@/components/ui';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { isLessonCompleted, lessonNeighbours, lessonOutline, summarizeProgress, TRACKS } from '@/lib/learn';
import { SITE } from '@/lib/site';
import { courseForLesson, lessonFor, lessonsFor } from './content';
import { LessonBlocks } from './LessonBlocks';
import { ProgressSaveNotice } from './ProgressSaveNotice';
import { useLearnProgress } from './use-progress';

const TRACK_LABEL_ZH: Record<string, string> = {
  foundations: '基础',
  lineage: '谱系',
  practice: '实践',
};

export default function LessonPage() {
  const { slug = '' } = useParams();
  const { language } = useLanguage();
  const { progress, saveError, setCompleted } = useLearnProgress();
  const lessons = lessonsFor(language);
  const lesson = lessonFor(slug, language);
  const course = courseForLesson(slug);

  // The prerendered tab title is the English lesson name; localize it live.
  useEffect(() => {
    document.title = lesson
      ? `${lesson.title} · ${SITE.name}`
      : `${pick(language, 'Lesson not found', '课程未找到')} · ${SITE.name}`;
  }, [lesson, language]);

  if (!lesson) {
    return (
      <>
        <PageHeader
          eyebrow={`${pick(language, 'Lesson', '课程')} · ${pick(language, 'not found', '未找到')}`}
          title={pick(language, 'Reading room', '阅读室')}
        />
        <Panel>
          <EmptyState
            icon={<SearchX size={16} />}
            title={pick(language, 'This lesson is not in the curriculum', '课程目录中没有这一课')}
            action={
              <Link className="btn btn-primary" to="/learn">
                {pick(language, 'Back to the curriculum', '返回课程')}
              </Link>
            }
          >
            {pick(language, 'No lesson has the slug ', '没有任何课程的标识是 ')}
            <span className="mono text-[var(--color-muted)]">{slug || pick(language, '(empty)', '（空）')}</span>
            {pick(
              language,
              '. The curriculum index lists every lesson currently published in this build.',
              '。课程索引列出了当前构建中已发布的全部课程。',
            )}
          </EmptyState>
        </Panel>
      </>
    );
  }

  const { index, total, previous, next } = lessonNeighbours(lessons, lesson.slug);
  const outline = lessonOutline(lesson, language);
  const completed = isLessonCompleted(progress, lesson.slug);
  const trackLabel = pick(
    language,
    TRACKS.find((track) => track.id === lesson.track)?.label ?? lesson.track,
    TRACK_LABEL_ZH[lesson.track] ?? lesson.track,
  );
  const summary = summarizeProgress(progress, lessons);
  const blocks = lesson.blocks ?? [];
  const outcomes = lesson.outcomes ?? [];
  const prerequisites = lesson.prerequisites ?? [];

  const toggleLabel = completed ? pick(language, 'Completed', '已完成') : pick(language, 'Mark complete', '标记完成');

  return (
    <>
      <div className="mb-4">
        <Breadcrumb
          items={[
            { label: pick(language, 'Curriculum', '课程'), to: '/learn' },
            ...(course
              ? [{ label: pick(language, course.title, course.titleZh), to: `/learn/course/${course.id}` }]
              : []),
            { label: lesson.title },
          ]}
        />
      </div>
      <PageHeader
        eyebrow={`${trackLabel} · ${pick(language, 'lesson', '课程')} ${index + 1} / ${total}`}
        title={lesson.title}
        description={lesson.summary}
        actions={
          <button
            type="button"
            className={cn('btn', completed ? 'btn' : 'btn-primary')}
            aria-pressed={completed}
            onClick={() => setCompleted(lesson.slug, !completed)}
          >
            {completed ? <CheckCircle2 size={14} /> : <Circle size={14} />}
            {toggleLabel}
          </button>
        }
        meta={
          <>
            <span className="chip">
              <Clock size={11} /> {lesson.minutes} {pick(language, 'min', '分钟')}
            </span>
            <span className="chip">
              {lesson.level === 'intro'
                ? pick(language, 'intro', '入门')
                : lesson.level === 'core'
                  ? pick(language, 'core', '核心')
                  : pick(language, 'deep', '深入')}
            </span>
            {completed && <span className="chip chip-signal">{pick(language, 'completed', '已完成')}</span>}
          </>
        }
      />

      {saveError && <ProgressSaveNotice className="mb-4" />}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_230px]">
        <div className="min-w-0">
          {(prerequisites.length > 0 || outcomes.length > 0) && (
            <div className="mb-5 grid gap-3 sm:grid-cols-2">
              {prerequisites.length > 0 && (
                <section className="panel p-4">
                  <h2 className="mono text-[9.5px] tracking-[0.12em] text-[var(--color-dim)] uppercase">
                    {pick(language, 'Before this lesson', '本课前置')}
                  </h2>
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                    {prerequisites.map((slug) => {
                      const prerequisite = lessonFor(slug, language);
                      return (
                        <li key={slug}>
                          <Link className="hover:text-[var(--color-signal)]" to={`/learn/${slug}`}>
                            {prerequisite?.title ?? slug}
                          </Link>
                        </li>
                      );
                    })}
                  </ul>
                </section>
              )}
              {outcomes.length > 0 && (
                <section className="panel p-4">
                  <h2 className="mono text-[9.5px] tracking-[0.12em] text-[var(--color-dim)] uppercase">
                    {pick(language, 'After this lesson', '学完本课')}
                  </h2>
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                    {outcomes.map((outcome) => (
                      <li key={outcome}>{outcome}</li>
                    ))}
                  </ul>
                </section>
              )}
            </div>
          )}

          {outline.length > 1 && (
            <details className="panel mb-5 px-4 py-3 lg:hidden">
              <summary className="mono cursor-pointer text-[10px] tracking-[0.1em] text-[var(--color-muted)] uppercase">
                {pick(language, 'On this page', '本页目录')}
              </summary>
              <ol className="mt-2 space-y-1">
                {outline.map((item) => (
                  <li key={item.id}>
                    <a
                      className="text-[12px] text-[var(--color-muted)] hover:text-[var(--color-text)]"
                      href={`#${item.id}`}
                    >
                      {item.label}
                    </a>
                  </li>
                ))}
              </ol>
            </details>
          )}

          <article className="max-w-[72ch]">
            <LessonBlocks blocks={blocks} />
          </article>

          <div className="mt-6 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--color-line-soft)] bg-white/[0.012] px-4 py-3">
            <div className="text-[11.5px] text-[var(--color-muted)]">
              {completed
                ? pick(language, 'You marked this lesson complete.', '你已标记本课完成。')
                : pick(
                    language,
                    'Finished reading? Record it here, then continue.',
                    '读完了？可在这里记录进度，然后继续。',
                  )}
            </div>
            <button
              type="button"
              className={cn('btn btn-sm', completed ? 'btn' : 'btn-primary')}
              aria-pressed={completed}
              onClick={() => setCompleted(lesson.slug, !completed)}
            >
              {completed ? <CheckCircle2 size={13} /> : <Circle size={13} />}
              {toggleLabel}
            </button>
          </div>

          <nav className="mt-6 grid gap-3 sm:grid-cols-2" aria-label={pick(language, 'Lesson navigation', '课程导航')}>
            {previous ? (
              <Link
                to={`/learn/${previous.slug}`}
                className="panel group min-w-0 p-3 transition-colors hover:border-[var(--color-line)]"
              >
                <span className="mono inline-flex items-center gap-1 text-[9px] tracking-[0.14em] text-[var(--color-dim)] uppercase">
                  <ArrowLeft size={10} /> {pick(language, 'Previous', '上一课')}
                </span>
                <div className="mt-1 truncate text-[12.5px] text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                  {previous.title}
                </div>
              </Link>
            ) : (
              <Link to="/learn" className="panel group min-w-0 p-3 transition-colors hover:border-[var(--color-line)]">
                <span className="mono inline-flex items-center gap-1 text-[9px] tracking-[0.14em] text-[var(--color-dim)] uppercase">
                  <ArrowLeft size={10} /> {pick(language, 'Curriculum', '课程')}
                </span>
                <div className="mt-1 truncate text-[12.5px] text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                  {pick(language, 'All courses and lessons', '全部课程与课时')}
                </div>
              </Link>
            )}
            {next ? (
              <Link
                to={`/learn/${next.slug}`}
                className="panel group min-w-0 p-3 text-right transition-colors hover:border-[var(--color-line)]"
              >
                <span className="mono inline-flex items-center gap-1 text-[9px] tracking-[0.14em] text-[var(--color-dim)] uppercase">
                  {pick(language, 'Next', '下一课')} <ArrowRight size={10} />
                </span>
                <div className="mt-1 truncate text-[12.5px] text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                  {next.title}
                </div>
              </Link>
            ) : (
              <Link
                to="/learn"
                className="panel group min-w-0 p-3 text-right transition-colors hover:border-[var(--color-line)]"
              >
                <span className="mono inline-flex items-center gap-1 text-[9px] tracking-[0.14em] text-[var(--color-dim)] uppercase">
                  {pick(language, 'Finish', '完成')} <ArrowRight size={10} />
                </span>
                <div className="mt-1 truncate text-[12.5px] text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                  {pick(language, 'Back to the curriculum', '返回课程')}
                </div>
              </Link>
            )}
          </nav>
        </div>

        <aside className="hidden lg:block">
          <div className="sticky top-[calc(var(--topbar)+20px)] space-y-4">
            {outline.length > 0 && (
              <Panel
                title={
                  <span className="inline-flex items-center gap-1.5">
                    <ListTree size={12} /> {pick(language, 'On this page', '本页目录')}
                  </span>
                }
                padded={false}
              >
                <ol className="max-h-[46vh] overflow-y-auto p-3">
                  {outline.map((item) => (
                    <li key={item.id}>
                      <a
                        href={`#${item.id}`}
                        className="block truncate border-l border-[var(--color-line-soft)] py-1 pl-2.5 text-[11.5px] text-[var(--color-muted)] hover:border-[var(--color-signal)] hover:text-[var(--color-text)]"
                      >
                        {item.label}
                      </a>
                    </li>
                  ))}
                </ol>
              </Panel>
            )}
            <Panel
              title={pick(language, 'Progress', '进度')}
              subtitle={`${summary.completed} / ${summary.total} ${pick(language, 'lessons', '节')}`}
            >
              <Progress value={summary.percent} />
              <div className="mt-3 space-y-1.5">
                {TRACKS.map((track) => {
                  const value = summary.byTrack[track.id] ?? { completed: 0, total: 0 };
                  return (
                    <div key={track.id} className="flex items-baseline justify-between gap-2 text-[10.5px]">
                      <span className="text-[var(--color-muted)]">
                        {pick(language, track.label, TRACK_LABEL_ZH[track.id] ?? track.label)}
                      </span>
                      <span className="mono text-[var(--color-dim)]">
                        {value.completed}/{value.total}
                      </span>
                    </div>
                  );
                })}
              </div>
              <Link className="btn btn-sm mt-4 w-full" to="/learn">
                {pick(language, 'Curriculum index', '课程索引')}
              </Link>
            </Panel>
          </div>
        </aside>
      </div>
    </>
  );
}
