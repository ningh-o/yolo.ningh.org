import type { MetaFunction } from 'react-router';
import { courseForId } from '@/features/learn/content';
import { pageMeta } from '@/lib/meta';

export const meta: MetaFunction = ({ params }) => {
  const course = params.courseId ? courseForId(params.courseId) : undefined;
  return course
    ? pageMeta(course.title, course.summary)
    : pageMeta('Course not found', 'The requested course is not part of the curriculum.');
};

export { default } from '@/features/learn/CoursePage';
