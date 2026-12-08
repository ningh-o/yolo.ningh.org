import { ArrowLeft, ArrowRight, BookOpenCheck, CheckCircle2, Circle, Clock } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router';
import { Breadcrumb, EmptyState, PageHeader, Panel, Progress } from '@/components/ui';
import type { AssessmentQuestion, Course } from '@/lib/content-types';
import { cn } from '@/lib/format';
import { pick, useLanguage } from '@/lib/i18n';
import { isLessonCompleted } from '@/lib/learn';
import { SITE } from '@/lib/site';
import { COURSES, lessonFor } from './content';
import { ProgressSaveNotice } from './ProgressSaveNotice';
import { useLearnProgress } from './use-progress';

const LEVEL: Record<Course['level'], { en: string; zh: string }> = {
  beginner: { en: 'beginner', zh: '入门' },
  intermediate: { en: 'intermediate', zh: '进阶' },
  advanced: { en: 'advanced', zh: '高级' },
};

function Exam({
  questions,
  language,
  passed,
  onPassed,
}: {
  questions: AssessmentQuestion[];
  language: 'en' | 'zh';
  passed: boolean;
  onPassed: () => void;
}) {
  const [answers, setAnswers] = useState<Record<number, number>>({});
  const [submitted, setSubmitted] = useState(false);
  const correct = questions.filter((question, index) => answers[index] === question.answer).length;
  const score = questions.length === 0 ? 0 : correct / questions.length;

  return (
    <Panel
      title={pick(language, 'Final assessment', '结课测试')}
      subtitle={pick(
        language,
        'Local only; no account or verifiable certificate.',
        '仅本地记录，不需要账号，也不是可验证证书。',
      )}
      actions={
        submitted ? (
          <span role="status" aria-live="polite" className={cn('chip', score >= 0.7 ? 'chip-signal' : 'chip-amber')}>
            {correct}/{questions.length} · {Math.round(score * 100)}%
          </span>
        ) : passed ? (
          <span className="chip chip-signal">{pick(language, 'Passed', '已通过')}</span>
        ) : undefined
      }
    >
      <div className="space-y-5">
        {questions.map((question, index) => (
          <div key={index}>
            <p className="mb-2 text-[13px] leading-relaxed text-[var(--color-text)]">
              <span className="mono mr-2 text-[10px] text-[var(--color-dim)]">0{index + 1}</span>
              {pick(language, question.question, question.questionZh)}
            </p>
            <div className="grid gap-1.5">
              {question.options.map((option, optionIndex) => {
                const selected = answers[index] === optionIndex;
                const isCorrect = submitted && optionIndex === question.answer;
                const isWrong = submitted && selected && optionIndex !== question.answer;
                return (
                  <button
                    key={optionIndex}
                    type="button"
                    disabled={submitted}
                    onClick={() => setAnswers((current) => ({ ...current, [index]: optionIndex }))}
                    className={cn(
                      'flex items-start gap-2 rounded-md border px-3 py-2 text-left text-[12px] leading-relaxed transition-colors',
                      isCorrect
                        ? 'border-[rgba(200,255,77,0.4)] bg-[rgba(200,255,77,0.06)] text-[var(--color-text)]'
                        : isWrong
                          ? 'border-[rgba(255,111,142,0.4)] bg-[rgba(255,111,142,0.06)] text-[var(--color-text)]'
                          : selected
                            ? 'border-[var(--color-signal)] text-[var(--color-text)]'
                            : 'border-[var(--color-line-soft)] text-[var(--color-muted)] hover:text-[var(--color-text)]',
                    )}
                  >
                    <span className="mono mt-px text-[10px] text-[var(--color-dim)]">
                      {String.fromCharCode(65 + optionIndex)}
                    </span>
                    <span>{pick(language, option, question.optionsZh[optionIndex] ?? option)}</span>
                    {isCorrect && (
                      <span className="sr-only">{pick(language, ' (correct answer)', '（正确答案）')}</span>
                    )}
                    {isWrong && (
                      <span className="sr-only">
                        {pick(language, ' (your answer is incorrect)', '（你的答案错误）')}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
            {submitted && (
              <p className="mt-2 text-[11.5px] leading-relaxed text-[var(--color-muted)]">
                {pick(language, question.explain, question.explainZh)}
              </p>
            )}
          </div>
        ))}
      </div>
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--color-line-soft)] pt-4">
        <p role="status" aria-live="polite" className="text-[11.5px] text-[var(--color-muted)]">
          {submitted
            ? score >= 0.7
              ? pick(
                  language,
                  'Passed locally. You can revisit any lesson above.',
                  '本地通过。可以回到上面的任意课程复习。',
                )
              : pick(language, 'Below 70%. Revisit the weak lessons and retry.', '低于 70%。建议复习薄弱课程后重试。')
            : passed
              ? pick(
                  language,
                  'Passed on this device. Retake the assessment any time.',
                  '已在本机通过，可随时重做测试。',
                )
              : pick(language, 'Answer every question, then submit.', '完成所有题目后提交。')}
        </p>
        <button
          type="button"
          className="btn btn-primary"
          disabled={Object.keys(answers).length !== questions.length}
          onClick={() => {
            if (submitted) {
              setAnswers({});
              setSubmitted(false);
            } else {
              setSubmitted(true);
              if (score >= 0.7) onPassed();
            }
          }}
        >
          {submitted ? pick(language, 'Retake', '重做') : pick(language, 'Submit assessment', '提交测试')}
        </button>
      </div>
    </Panel>
  );
}

export default function CoursePage() {
  const { courseId = '' } = useParams();
  const { language } = useLanguage();
  const { progress, saveError, setPassed, isPassed } = useLearnProgress();
  const course = COURSES.find((entry) => entry.id === courseId);
  const completed = useMemo(() => {
    if (!course) return 0;
    const slugs = course.modules.flatMap((module) => module.lessonSlugs);
    return slugs.filter((slug) => isLessonCompleted(progress, slug)).length;
  }, [course, progress]);

  // The prerendered tab title is the English course name; localize it live.
  // Kept above the not-found early return so hook order stays stable.
  const localizedTitle = course ? pick(language, course.title, course.titleZh) : '';
  useEffect(() => {
    if (localizedTitle) {
      document.title = `${localizedTitle} · ${SITE.name}`;
    }
  }, [localizedTitle]);

  if (!course) {
    return (
      <>
        <PageHeader
          eyebrow={`${pick(language, 'Course', '课程')} · ${pick(language, 'not found', '未找到')}`}
          title={pick(language, 'Reading room', '阅读室')}
        />
        <EmptyState
          icon={<BookOpenCheck size={16} />}
          title={pick(language, 'This course is not in the curriculum', '课程不存在')}
          action={
            <Link className="btn btn-primary" to="/learn">
              {pick(language, 'Back to the curriculum', '返回课程')}
            </Link>
          }
        >
          {pick(
            language,
            'The course index lists every published course in this build.',
            '课程索引列出了当前构建中的全部课程。',
          )}
        </EmptyState>
      </>
    );
  }

  const title = pick(language, course.title, course.titleZh);
  const summary = pick(language, course.summary, course.summaryZh);
  const outcomes = language === 'zh' ? course.outcomesZh : course.outcomes;
  const lessonSlugs = course.modules.flatMap((module) => module.lessonSlugs);
  const total = lessonSlugs.length;
  const passed = isPassed(course.id);

  return (
    <>
      <div className="mb-4">
        <Breadcrumb items={[{ label: pick(language, 'Curriculum', '课程'), to: '/learn' }, { label: title }]} />
      </div>
      <PageHeader
        eyebrow={`${pick(language, 'Course', '课程')} · ${LEVEL[course.level][language]}`}
        title={title}
        description={summary}
        actions={
          <Link className="btn" to="/learn">
            <ArrowLeft size={13} /> {pick(language, 'All courses', '全部课程')}
          </Link>
        }
        meta={
          <>
            <span className="chip">
              <Clock size={11} /> {course.hours} {pick(language, 'hours', '小时')}
            </span>
            <span className="chip">
              {total} {pick(language, 'lessons', '节')}
            </span>
            <span className="chip chip-signal">
              {completed}/{total} {pick(language, 'complete', '完成')}
            </span>
            {passed && <span className="chip chip-signal">{pick(language, 'assessment passed', '测试已通过')}</span>}
          </>
        }
      />

      {saveError && <ProgressSaveNotice className="mb-4" />}

      <div className="grid gap-4 lg:grid-cols-[1.25fr_0.75fr]">
        <div className="space-y-4">
          {course.modules.map((module) => (
            <Panel
              key={module.id}
              title={pick(language, module.title, module.titleZh)}
              subtitle={`${module.lessonSlugs.length} ${pick(language, 'lessons', '节')}`}
            >
              <div className="grid gap-2">
                {module.lessonSlugs.map((slug) => {
                  const lesson = lessonFor(slug, language);
                  if (!lesson) return null;
                  const done = isLessonCompleted(progress, slug);
                  const number = lessonSlugs.indexOf(slug) + 1;
                  return (
                    <Link
                      key={slug}
                      to={`/learn/${slug}`}
                      className="group flex items-start gap-3 rounded-md border border-[var(--color-line-soft)] px-3 py-2.5 transition-colors hover:border-[var(--color-line)]"
                    >
                      <span className="mono mt-0.5 text-[10px] text-[var(--color-dim)]">
                        {String(number).padStart(2, '0')}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block text-[12.5px] text-[var(--color-text)] group-hover:text-[var(--color-signal)]">
                          {lesson.title}
                        </span>
                        <span className="mt-0.5 block text-[11px] leading-relaxed text-[var(--color-muted)]">
                          {lesson.summary}
                        </span>
                      </span>
                      {done ? (
                        <CheckCircle2 size={14} className="mt-1 shrink-0 text-[var(--color-signal)]" />
                      ) : (
                        <Circle size={14} className="mt-1 shrink-0 text-[var(--color-line)]" />
                      )}
                    </Link>
                  );
                })}
              </div>
            </Panel>
          ))}
          <Exam
            questions={course.finalAssessment}
            language={language}
            passed={passed}
            onPassed={() => setPassed(course.id, true)}
          />
        </div>

        <div className="space-y-4">
          <Panel title={pick(language, 'Outcomes', '学习目标')}>
            <ul className="space-y-2 text-[12px] leading-relaxed text-[var(--color-muted)]">
              {outcomes.map((outcome) => (
                <li key={outcome} className="flex gap-2">
                  <CheckCircle2 size={12} className="mt-0.5 shrink-0 text-[var(--color-signal)]" />
                  {outcome}
                </li>
              ))}
            </ul>
          </Panel>
          <Panel title={pick(language, 'Progress', '进度')} subtitle={`${completed} / ${total}`}>
            <Progress value={total > 0 ? completed / total : 0} />
            <p className="mt-3 text-[11px] leading-relaxed text-[var(--color-muted)]">
              {passed
                ? pick(language, 'Assessment passed on this device.', '结课测试已在本机通过。')
                : pick(language, 'Final assessment not passed yet.', '结课测试尚未通过。')}
            </p>
            <Link className="btn btn-sm mt-4 w-full" to="/learn">
              {pick(language, 'Back to all courses', '返回全部课程')} <ArrowRight size={11} />
            </Link>
          </Panel>
        </div>
      </div>
    </>
  );
}
