import coursesJson from '@content/courses.json';
import curriculumJson from '@content/curriculum.json';
import curriculumZhJson from '@content/curriculum.zh.json';
import { describe, expect, it } from 'vitest';
import type { CoursesFile, Curriculum } from '@/lib/content-types';

const courses = (coursesJson as unknown as CoursesFile).courses;
const lessons = (curriculumJson as unknown as Curriculum).lessons;
const lessonsZh = (curriculumZhJson as unknown as Curriculum).lessons;

/** Course copy that promised rooms removed from this build. */
const REMOVED_ROOM_PHRASES = [
  'fine-tuning in the tab',
  'training forever',
  'fine-tune room',
  'annotation studio',
  'browser trainer',
  'fine-tuned export',
];

describe('courses', () => {
  it('keys every final-assessment answer and carries a Chinese twin', () => {
    for (const course of courses) {
      expect(course.title.trim().length, `${course.id} title`).toBeGreaterThan(0);
      expect(course.titleZh.trim().length, `${course.id} Chinese title`).toBeGreaterThan(0);
      expect(course.outcomesZh, `${course.id} outcomes`).toHaveLength(course.outcomes.length);
      expect(course.summaryZh.trim().length, `${course.id} Chinese summary`).toBeGreaterThan(0);
      expect(course.finalAssessment.length, `${course.id} final assessment`).toBeGreaterThan(0);
      for (const [index, item] of course.finalAssessment.entries()) {
        const where = `${course.id} assessment ${index}`;
        expect(item.question.trim().length, where).toBeGreaterThan(0);
        expect(item.questionZh.trim().length, where).toBeGreaterThan(0);
        expect(item.options.length, where).toBeGreaterThanOrEqual(2);
        expect(item.optionsZh, where).toHaveLength(item.options.length);
        expect(item.answer, where).toBeGreaterThanOrEqual(0);
        expect(item.answer, where).toBeLessThan(item.options.length);
        expect(item.explain.trim().length, where).toBeGreaterThan(0);
        expect(item.explainZh.trim().length, where).toBeGreaterThan(0);
        for (const option of item.options) expect(option.trim().length, where).toBeGreaterThan(0);
        for (const option of item.optionsZh) expect(option.trim().length, where).toBeGreaterThan(0);
      }
    }
  });

  it('references existing lessons in every module', () => {
    const slugs = new Set(lessons.map((lesson) => lesson.slug));
    const slugsZh = new Set(lessonsZh.map((lesson) => lesson.slug));
    for (const course of courses) {
      for (const module of course.modules) {
        expect(module.titleZh.trim().length, `${course.id}/${module.id} Chinese title`).toBeGreaterThan(0);
        for (const slug of module.lessonSlugs) {
          expect(slugs.has(slug), `${course.id}/${module.id} references ${slug}`).toBe(true);
          expect(slugsZh.has(slug), `${course.id}/${module.id} Chinese lesson ${slug}`).toBe(true);
        }
      }
    }
  });

  it('keeps hours within the documented range', () => {
    for (const course of courses) {
      expect(course.hours, course.id).toBeGreaterThanOrEqual(1.5);
      expect(course.hours, course.id).toBeLessThanOrEqual(4);
    }
  });

  it('contains no copy for removed rooms', () => {
    for (const course of courses) {
      const text = JSON.stringify(course).toLowerCase();
      for (const phrase of REMOVED_ROOM_PHRASES) {
        expect(text, `${course.id} contains "${phrase}"`).not.toContain(phrase);
      }
    }
  });
});
