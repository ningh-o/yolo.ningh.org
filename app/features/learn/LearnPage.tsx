import { ArrowRight, BookA, CheckCircle2, Circle, Clock, GitBranch, RotateCcw } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router';
import { EraTimeline } from '@/components/architecture/EraTimeline';
import { EmptyState, Modal, PageHeader, Panel, Progress } from '@/components/ui';
import type { Lesson, LessonBlock } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { groupByTrack, isCoursePassed, isLessonCompleted, summarizeProgress, totalMinutes } from '@/lib/learn';
import { COURSES, erasFor, familiesFor, lessonsFor } from './content';
import { ProgressSaveNotice } from './ProgressSaveNotice';
import { useLearnProgress } from './use-progress';

const BLOCK_CHIPS: Partial<Record<LessonBlock['type'], string>> = {
  diagram: 'diagram',
  shapes: 'feature maps',
  nms: 'NMS',
  assignment: 'assignment',
  quiz: 'quiz',
  formula: 'formula',
  code: 'code',
  timeline: 'timeline',
  compare: 'compare',
};
const BLOCK_CHIPS_ZH: Partial<Record<LessonBlock['type'], string>> = {
  diagram: '架构图',
  shapes: '特征图',
  nms: 'NMS',
  assignment: '目标分配',
  quiz: '自测',
  formula: '公式',
  code: '代码',
  timeline: '时间线',
  compare: '对比',
};

const LEVEL_TONE: Record<Lesson['level'], string> = {
  intro: 'chip-signal',
  core: 'chip-cyan',
  deep: 'chip-amber',
};

function blockChips(lesson: Lesson, language: 'en' | 'zh'): string[] {
  const seen: string[] = [];
  for (const block of lesson.blocks ?? []) {
    const label = (language === 'zh' ? BLOCK_CHIPS_ZH : BLOCK_CHIPS)[block.type];
    if (label && !seen.includes(label)) seen.push(label);
  }
  return seen;
}

const TRACK_TEXT: Record<string, { label: string; blurb: string }> = {
  foundations: {
    label: '基础',
    blurb: '每一代 YOLO 都会复用的任务、指标与几何。',
  },
  lineage: {
    label: '谱系',
    blurb: '从 YOLOv1 到 YOLO26：每一代改变了什么，为什么重要。',
  },
  practice: {
    label: '实践',
    blurb: '运行、标注与训练，并明确浏览器的能力边界。',
  },
};

export default function LearnPage() {
  const { language } = useLanguage();
  const { progress, saveError, setCompleted, reset } = useLearnProgress();
  const [resetOpen, setResetOpen] = useState(false);
  const lessons = lessonsFor(language);
  const families = familiesFor(language);
  const eras = erasFor(language);
  const summary = summarizeProgress(progress, lessons);
  const groups = groupByTrack(lessons);
  const minutes = totalMinutes(lessons);
  const firstYear = families[0]?.year;
  const lastYear = families[families.length - 1]?.year;
  const span = firstYear && lastYear ? `${firstYear} → ${lastYear}` : 'v1 → v26';

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'Learn · guided curriculum', '学习 · 系统课程')}
        title={pick(language, 'Curriculum', '课程')}
        description={pick(
          language,
          'Five courses build on each other: foundations, model lineage, datasets, training and the browser runtime.',
          '五门课程循序渐进：基础、模型谱系、数据集、训练与浏览器运行时。',
        )}
        actions={
          <>
            <Link className="btn" to="/timeline">
              <GitBranch size={13} /> {pick(language, 'Evolution timeline', '演进时间线')}
            </Link>
            <Link className="btn" to="/glossary">
              <BookA size={13} /> {pick(language, 'Glossary', '术语表')}
            </Link>
          </>
        }
        meta={
          <>
            <span className="chip">
              {COURSES.length} {pick(language, 'courses', '门课程')}
            </span>
            <span className="chip">
              {lessons.length} {pick(language, 'lessons', '节')}
            </span>
            <span className="chip">
              {minutes} {pick(language, 'min total', '分钟')}
            </span>
            <span className={cn('chip', summary.completed > 0 && 'chip-signal')}>
              {summary.completed} / {summary.total} {pick(language, 'complete', '完成')}
            </span>
            <span className="chip chip-cyan">{span}</span>
          </>
        }
      />

      <div className="mb-4 grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {COURSES.map((course) => {
          const slugs = course.modules.flatMap((module) => module.lessonSlugs);
          const done = slugs.filter((slug) => isLessonCompleted(progress, slug)).length;
          return (
            <Link
              key={course.id}
              to={`/learn/course/${course.id}`}
              className="panel group p-4 transition-colors hover:border-[var(--color-line)]"
            >
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="flex flex-wrap items-center gap-1.5">
                  <span className="chip chip-cyan">
                    {course.level === 'beginner'
                      ? pick(language, 'beginner', '入门')
                      : course.level === 'intermediate'
                        ? pick(language, 'intermediate', '进阶')
                        : pick(language, 'advanced', '高级')}
                  </span>
                  {isCoursePassed(progress, course.id) && (
                    <span className="chip chip-signal">{pick(language, 'passed', '已通过')}</span>
                  )}
                </span>
                <span className="mono text-[9px] text-[var(--color-dim)]">
                  {course.hours} {pick(language, 'h', '小时')} · {slugs.length} {pick(language, 'lessons', '节')}
                </span>
              </div>
              <h2 className="text-[14px] font-medium text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                {pick(language, course.title, course.titleZh)}
              </h2>
              <p className="mt-1 line-clamp-2 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                {pick(language, course.summary, course.summaryZh)}
              </p>
              <div className="mt-3">
                <Progress value={slugs.length > 0 ? done / slugs.length : 0} tone="cyan" />
                <div className="mt-1 flex justify-between text-[9px] text-[var(--color-dim)]">
                  <span>{pick(language, 'course progress', '课程进度')}</span>
                  <span className="mono">
                    {done}/{slugs.length}
                  </span>
                </div>
              </div>
            </Link>
          );
        })}
      </div>

      {lessons.length === 0 ? (
        <Panel>
          <EmptyState
            icon={<BookA size={16} />}
            title={pick(language, 'No lessons available yet', '课程内容正在整理中')}
          >
            {pick(language, 'Lessons will appear here when they are published.', '课程发布后会显示在这里。')}
          </EmptyState>
        </Panel>
      ) : (
        <>
          <Panel
            title={pick(language, 'Your progress', '你的进度')}
            subtitle={
              saveError
                ? pick(language, 'Progress could not be saved in this browser.', '进度未能保存在此浏览器中。')
                : pick(
                    language,
                    'Saved in this browser. No account or upload is required.',
                    '保存在本机浏览器中，无需账号，不会上传。',
                  )
            }
            actions={
              summary.completed > 0 || Object.keys(progress.passed).length > 0 ? (
                <button type="button" className="btn btn-sm" onClick={() => setResetOpen(true)}>
                  <RotateCcw size={11} /> {pick(language, 'Reset', '重置')}
                </button>
              ) : undefined
            }
          >
            {saveError && <ProgressSaveNotice className="mb-4" />}
            <div className="grid gap-5 sm:grid-cols-[1.1fr_1fr]">
              <div>
                <div className="mono text-[26px] leading-none text-[var(--color-signal)]">
                  {Math.round(summary.percent * 100)}
                  <span className="ml-1 text-[12px] text-[var(--color-dim)]">%</span>
                </div>
                <p className="mt-2 text-[11.5px] text-[var(--color-muted)]">
                  {summary.completed} / {summary.total} {pick(language, 'lessons', '节')} ·{' '}
                  {summary.minutesLeft > 0
                    ? `${summary.minutesLeft} ${pick(language, 'min left', '分钟剩余')}`
                    : pick(language, 'track complete', '已完成')}
                </p>
                <Progress className="mt-3" value={summary.percent} />
              </div>
              <div className="grid gap-2.5">
                {groups.map((group) => {
                  const track = summary.byTrack[group.track] ?? { completed: 0, total: 0 };
                  return (
                    <div key={group.track}>
                      <div className="mb-1 flex items-baseline justify-between gap-2">
                        <span className="text-[11px] text-[var(--color-muted)]">
                          {pick(language, group.label, TRACK_TEXT[group.track]?.label ?? group.label)}
                        </span>
                        <span className="mono text-[10px] text-[var(--color-dim)]">
                          {track.completed}/{track.total}
                        </span>
                      </div>
                      <Progress
                        value={track.total > 0 ? track.completed / track.total : 0}
                        tone={track.completed === track.total && track.total > 0 ? 'signal' : 'cyan'}
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          </Panel>

          {groups.map((group) => {
            const done = group.lessons.filter((lesson) => isLessonCompleted(progress, lesson.slug)).length;
            return (
              <section key={group.track} className="mt-8">
                <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
                  <div>
                    <div className="eyebrow eyebrow-signal">
                      {pick(language, group.label, TRACK_TEXT[group.track]?.label ?? group.label)}
                    </div>
                    <p className="mt-1 max-w-xl text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                      {pick(language, group.blurb, TRACK_TEXT[group.track]?.blurb ?? group.blurb)}
                    </p>
                  </div>
                  <span className="mono text-[10px] text-[var(--color-dim)]">
                    {done}/{group.lessons.length} {pick(language, 'done', '完成')}
                  </span>
                </div>
                <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
                  {group.lessons.map((lesson) => {
                    const completed = isLessonCompleted(progress, lesson.slug);
                    const chips = blockChips(lesson, language);
                    return (
                      <div
                        key={lesson.slug}
                        className={cn(
                          'panel flex flex-col p-4 transition-colors hover:border-[var(--color-line)]',
                          completed && 'border-[rgba(200,255,77,0.22)]',
                        )}
                      >
                        <Link to={`/learn/${lesson.slug}`} className="group min-w-0 flex-1">
                          <div className="mb-2 flex items-center justify-between gap-2">
                            <span className={cn('chip', LEVEL_TONE[lesson.level] ?? 'chip')}>
                              {lesson.level === 'intro'
                                ? pick(language, 'intro', '入门')
                                : lesson.level === 'core'
                                  ? pick(language, 'core', '核心')
                                  : pick(language, 'deep', '深入')}
                            </span>
                            {completed ? (
                              <CheckCircle2
                                size={14}
                                className="shrink-0 text-[var(--color-signal)]"
                                aria-label={pick(language, 'Completed', '已完成')}
                              />
                            ) : (
                              <Circle size={14} className="shrink-0 text-[var(--color-line)]" aria-hidden="true" />
                            )}
                          </div>
                          <h3 className="text-[13.5px] font-medium text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                            {lesson.title}
                          </h3>
                          <p className="mt-1 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                            {lesson.summary}
                          </p>
                          {chips.length > 0 && (
                            <div className="mt-2.5 flex flex-wrap gap-1">
                              {chips.map((chip) => (
                                <span key={chip} className="chip">
                                  {chip}
                                </span>
                              ))}
                            </div>
                          )}
                        </Link>
                        <div className="mt-3 flex items-center justify-between gap-2 border-t border-[var(--color-line-soft)] pt-2.5">
                          <span className="mono inline-flex items-center gap-1 text-[9.5px] text-[var(--color-dim)]">
                            <Clock size={10} /> {lesson.minutes} {pick(language, 'min', '分钟')} ·{' '}
                            {chips.length > 0 ? chips.join(' · ') : pick(language, 'reading', '阅读')}
                          </span>
                          <button
                            type="button"
                            className="btn btn-sm"
                            aria-pressed={completed}
                            onClick={() => setCompleted(lesson.slug, !completed)}
                          >
                            {completed ? pick(language, 'Done', '已完成') : pick(language, 'Mark done', '标记完成')}
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            );
          })}

          <div className="mt-8 grid gap-4 lg:grid-cols-[1.4fr_1fr]">
            <Panel
              title={pick(language, 'Why the numbering jumps', '为什么版本号会跳跃')}
              subtitle={pick(
                language,
                'v1 → v26 is not a straight line of official releases.',
                'v1 → v26 不是一条连续官方发布线。',
              )}
            >
              <div className="space-y-3 text-[12px] leading-relaxed text-[var(--color-muted)]">
                <p>
                  {pick(
                    language,
                    "YOLOv1 to YOLOv3 came from Joseph Redmon's Darknet work. YOLOv4 was a different research group, then YOLOv5 and YOLOv8 arrived as Ultralytics engineering releases. YOLOv6, v7, v9, v10, v12 and v13 are independent research lines, and numbers were sometimes claimed to signal a jump over a competitor.",
                    'YOLOv1 到 YOLOv3 来自 Joseph Redmon 的 Darknet 工作；YOLOv4 出自另一个研究团队；YOLOv5 和 YOLOv8 则是 Ultralytics 的工程发布。YOLOv6、v7、v9、v10、v12 和 v13 是独立研究线，版本号有时被用来宣称超越了某个竞争者。',
                  )}
                </p>
                <p>
                  {pick(
                    language,
                    'The reading order here follows the ideas, not the marketing: each family page states which organisation published it, which license applies, and which metric it was measured on.',
                    '这里的阅读顺序依据思想脉络，而不是营销：每个家族页都会说明发布机构、适用许可证，以及指标是在什么设定下测得的。',
                  )}
                </p>
                <div className="flex flex-wrap gap-2 pt-1">
                  <Link className="btn btn-sm" to="/timeline">
                    {pick(language, 'Browse the eras', '浏览时代')} <ArrowRight size={12} />
                  </Link>
                  <Link className="btn btn-sm" to="/compare">
                    {pick(language, 'Compare architectures', '比较架构')}
                  </Link>
                </div>
              </div>
            </Panel>
            <Panel
              title={pick(language, 'Eras', '时代')}
              subtitle={pick(
                language,
                'Families grouped by the questions they answered.',
                '按回答的问题分组的模型家族。',
              )}
            >
              <EraTimeline eras={eras} families={families} compact />
            </Panel>
          </div>
        </>
      )}

      <Modal
        open={resetOpen}
        onClose={() => setResetOpen(false)}
        title={pick(language, 'Reset progress?', '重置进度？')}
        footer={
          <>
            <button type="button" className="btn btn-sm" onClick={() => setResetOpen(false)}>
              {pick(language, 'Cancel', '取消')}
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => {
                reset();
                setResetOpen(false);
              }}
            >
              {pick(language, 'Reset progress', '重置进度')}
            </button>
          </>
        }
      >
        <p className="text-[12px] leading-relaxed text-[var(--color-muted)]">
          {pick(
            language,
            'This clears every completed lesson and passed assessment in this browser. It cannot be undone.',
            '这会清除本浏览器中所有已完成的课时与已通过的测试，且无法撤销。',
          )}
        </p>
      </Modal>
    </>
  );
}
