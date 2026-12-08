import type { MetaFunction } from 'react-router';
import { lessonFor } from '@/features/learn/content';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = ({ params }) => {
  const lesson = params.slug ? lessonFor(params.slug, 'en') : undefined;
  return lesson
    ? pageMeta(lesson.title, lesson.summary)
    : pageMeta('Lesson not found', 'The requested lesson is not part of the curriculum.');
};

export { default } from '@/features/learn/LessonPage';
