import 'fake-indexeddb/auto';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { AssessmentQuestion, Course } from '@/lib/content-types';
import { LanguageProvider } from '@/lib/i18n';
import { LEARN_PROGRESS_KEY } from '@/lib/learn';
import CoursePage from './CoursePage';
import { COURSES, LESSONS } from './content';
import LearnPage from './LearnPage';

function renderCourse(id: string) {
  return render(
    <LanguageProvider>
      <MemoryRouter initialEntries={[`/learn/course/${id}`]}>
        <Routes>
          <Route path="/learn/course/:courseId" element={<CoursePage />} />
        </Routes>
      </MemoryRouter>
    </LanguageProvider>,
  );
}

/** Option buttons of one assessment item, scoped to the paragraph carrying its prompt. */
function optionButtons(question: AssessmentQuestion): HTMLElement[] {
  const prompt = screen.getByText(
    (_, element) => element?.tagName === 'P' && element.textContent?.includes(question.question) === true,
  );
  const wrapper = prompt.closest('div');
  if (!wrapper) throw new Error('assessment question has no wrapper');
  return within(wrapper).getAllByRole('button');
}

function answerAssessment(course: Course, correct: (index: number, question: AssessmentQuestion) => boolean) {
  course.finalAssessment.forEach((question, index) => {
    const buttons = optionButtons(question);
    const target = correct(index, question) ? question.answer : (question.answer + 1) % question.options.length;
    const button = buttons[target];
    if (!button) throw new Error(`question ${index} has no option ${target}`);
    fireEvent.click(button);
  });
}

beforeEach(() => localStorage.clear());

describe('course pages', () => {
  it('renders every course with its modules and a final assessment', () => {
    for (const course of COURSES) {
      const view = renderCourse(course.id);
      expect(screen.getByRole('heading', { name: course.title })).toBeInTheDocument();
      expect(screen.getByText('Final assessment')).toBeInTheDocument();
      expect(
        screen.getByText(`${course.modules.flatMap((module) => module.lessonSlugs).length} lessons`),
      ).toBeInTheDocument();
      view.unmount();
    }
  });

  it('lists all courses on the curriculum page', () => {
    render(
      <LanguageProvider>
        <MemoryRouter>
          <LearnPage />
        </MemoryRouter>
      </LanguageProvider>,
    );
    expect(screen.getAllByText(/Computer Vision Foundations|YOLO Model Lineage/).length).toBeGreaterThan(0);
    expect(LESSONS.length).toBeGreaterThanOrEqual(30);
  });

  it('grades the 70% threshold, persists a pass and supports a retake', async () => {
    const course = COURSES[0];
    if (!course) throw new Error('content/courses.json needs a course');
    expect(course.finalAssessment.length).toBeGreaterThanOrEqual(3);
    const view = renderCourse(course.id);

    // Two of three correct is 67%, below the pass mark.
    answerAssessment(course, (index) => index < 2);
    expect(screen.getByRole('button', { name: 'Submit assessment' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Submit assessment' }));
    expect(screen.getByRole('button', { name: 'Retake' })).toBeInTheDocument();
    expect(screen.getByText('2/3 · 67%')).toBeInTheDocument();
    expect(screen.getByText(/Below 70%/)).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem(LEARN_PROGRESS_KEY) ?? '{}').passed?.[course.id]).toBeUndefined();

    // Retake clears the answers and lets the learner pass.
    fireEvent.click(screen.getByRole('button', { name: 'Retake' }));
    expect(screen.getByRole('button', { name: 'Submit assessment' })).toBeDisabled();
    answerAssessment(course, () => true);
    fireEvent.click(screen.getByRole('button', { name: 'Submit assessment' }));
    expect(screen.getByText('3/3 · 100%')).toBeInTheDocument();
    expect(screen.getByText(/Passed locally/)).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem(LEARN_PROGRESS_KEY) ?? '{}').passed[course.id]).toBeDefined();

    // The pass survives a reload.
    view.unmount();
    renderCourse(course.id);
    expect(await screen.findByText('assessment passed')).toBeInTheDocument();
    expect(screen.getByText('Passed')).toBeInTheDocument();
  });

  it('warns when the browser refuses the course pass write', () => {
    const course = COURSES.find((entry) => entry.finalAssessment.length >= 2);
    if (!course) throw new Error('content/courses.json needs a course with an assessment');
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    try {
      renderCourse(course.id);
      answerAssessment(course, () => true);
      fireEvent.click(screen.getByRole('button', { name: 'Submit assessment' }));
      expect(screen.getByText(/last progress write/i)).toBeInTheDocument();
    } finally {
      setItem.mockRestore();
    }
  });

  it('does not record a pass below the threshold', () => {
    const course = COURSES.find((entry) => entry.finalAssessment.length >= 2);
    if (!course) throw new Error('content/courses.json needs a course with an assessment');
    renderCourse(course.id);
    answerAssessment(course, () => false);
    fireEvent.click(screen.getByRole('button', { name: 'Submit assessment' }));
    expect(screen.getByText(/Below 70%/)).toBeInTheDocument();
    const stored = JSON.parse(localStorage.getItem(LEARN_PROGRESS_KEY) ?? '{}');
    expect(stored.passed?.[course.id]).toBeUndefined();
  });

  it('offers a way back from an unknown course', () => {
    renderCourse('not-a-course');
    expect(screen.getByText('This course is not in the curriculum')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Back to the curriculum' })).toHaveAttribute('href', '/learn');
  });

  it('shows a passed course on the curriculum index', async () => {
    const course = COURSES[0];
    if (!course) throw new Error('content/courses.json needs a course');
    localStorage.setItem(LEARN_PROGRESS_KEY, JSON.stringify({ version: 1, completed: {}, passed: { [course.id]: 1 } }));
    render(
      <LanguageProvider>
        <MemoryRouter>
          <LearnPage />
        </MemoryRouter>
      </LanguageProvider>,
    );
    expect((await screen.findAllByText('passed')).length).toBeGreaterThan(0);
  });
});
