import 'fake-indexeddb/auto';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { LanguageProvider } from '@/lib/i18n';
import { glossaryLetterGroups, LEARN_PROGRESS_KEY } from '@/lib/learn';
import ComparePage from './ComparePage';
import {
  courseForLesson,
  FAMILIES,
  GLOSSARY,
  GLOSSARY_ZH,
  glossaryLabelFor,
  glossaryLessonsFor,
  LESSONS,
  lessonsFor,
} from './content';
import GlossaryPage from './GlossaryPage';
import LearnPage from './LearnPage';
import { LessonBlockView } from './LessonBlocks';
import LessonPage from './LessonPage';
import TimelinePage from './TimelinePage';

function renderAt(node: ReactNode, path = '/') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <LanguageProvider>
        <Routes>
          <Route path="*" element={node} />
          <Route path="/learn/:slug" element={node} />
        </Routes>
      </LanguageProvider>
    </MemoryRouter>,
  );
}

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{`${location.pathname}${location.search}`}</output>;
}

beforeEach(() => {
  localStorage.clear();
});

describe('LearnPage', () => {
  it('lists every published lesson in course order and records completion locally', () => {
    renderAt(<LearnPage />);
    expect(screen.getByRole('heading', { name: 'Curriculum' })).toBeInTheDocument();
    const lessons = lessonsFor('en').slice(0, 3);
    for (const lesson of lessons) {
      expect(screen.getAllByText(lesson.title).length).toBeGreaterThan(0);
    }

    const markButtons = screen.getAllByRole('button', { name: 'Mark done' });
    expect(markButtons.length).toBeGreaterThan(0);
    const first = lessons[0];
    const firstButton = markButtons[0];
    if (!first || !firstButton) throw new Error('no lesson or mark button to exercise');
    fireEvent.click(firstButton);
    expect(localStorage.getItem(LEARN_PROGRESS_KEY)).toContain(first.slug);
    expect(screen.getAllByRole('button', { name: 'Done' }).length).toBeGreaterThan(0);
  });

  it('warns instead of promising a save when the browser refuses the write', () => {
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    try {
      renderAt(<LearnPage />);
      fireEvent.click(screen.getAllByRole('button', { name: 'Mark done' })[0] as HTMLElement);
      expect(screen.getByRole('status')).toHaveTextContent(/last progress write/i);
      expect(screen.getByText('Progress could not be saved in this browser.')).toBeInTheDocument();
      expect(screen.queryByText('Saved in this browser. No account or upload is required.')).toBeNull();
    } finally {
      setItem.mockRestore();
    }
  });

  it('asks for confirmation before clearing progress', () => {
    renderAt(<LearnPage />);
    const lesson = lessonsFor('en')[0];
    if (!lesson) throw new Error('content/curriculum.json has no lessons');
    fireEvent.click(screen.getAllByRole('button', { name: 'Mark done' })[0] as HTMLElement);
    expect(localStorage.getItem(LEARN_PROGRESS_KEY)).toContain(lesson.slug);

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByRole('dialog')).toBeInTheDocument();

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(localStorage.getItem(LEARN_PROGRESS_KEY)).toContain(lesson.slug);

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
    fireEvent.click(screen.getByRole('button', { name: 'Reset progress' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Reset' })).toBeNull();
    const stored = JSON.parse(localStorage.getItem(LEARN_PROGRESS_KEY) ?? '{}');
    expect(stored.completed).toEqual({});
  });

  it('adopts progress another tab wrote', async () => {
    renderAt(<LearnPage />);
    const lesson = lessonsFor('en')[2];
    if (!lesson) throw new Error('content/curriculum.json needs three lessons');
    act(() => {
      window.dispatchEvent(
        new StorageEvent('storage', {
          key: LEARN_PROGRESS_KEY,
          newValue: JSON.stringify({ version: 1, completed: { [lesson.slug]: 5 }, passed: {} }),
        }),
      );
    });
    await waitFor(() => expect(screen.getAllByRole('button', { name: 'Done' })).toHaveLength(1));
  });

  it('re-reads storage before writing so a stale tab keeps another tab’s work', () => {
    renderAt(<LearnPage />);
    const [first, other] = lessonsFor('en');
    if (!first || !other) throw new Error('content/curriculum.json needs two lessons');
    localStorage.setItem(
      LEARN_PROGRESS_KEY,
      JSON.stringify({ version: 1, completed: { [other.slug]: 7 }, passed: {} }),
    );
    fireEvent.click(screen.getAllByRole('button', { name: 'Mark done' })[0] as HTMLElement);
    const stored = JSON.parse(localStorage.getItem(LEARN_PROGRESS_KEY) ?? '{}');
    expect(stored.completed[other.slug]).toBe(7);
    expect(stored.completed[first.slug]).toBeDefined();
  });
});

describe('LessonPage', () => {
  it('renders a published lesson inside the reading layout', () => {
    const lesson = LESSONS[0];
    if (!lesson) throw new Error('content/curriculum.json has no lessons');
    renderAt(<LessonPage />, `/learn/${lesson.slug}`);
    expect(screen.getByRole('heading', { name: lesson.title })).toBeInTheDocument();
    // One toggle at the top and one at the end of the lesson.
    expect(screen.getAllByRole('button', { name: 'Mark complete' })).toHaveLength(2);
  });

  it('links the curriculum and course breadcrumbs', () => {
    const lesson = lessonsFor('en').find((entry) => courseForLesson(entry.slug));
    if (!lesson) throw new Error('no lesson belongs to a course');
    const course = courseForLesson(lesson.slug);
    if (!course) throw new Error('course lookup disagreed with the test filter');
    renderAt(<LessonPage />, `/learn/${lesson.slug}`);
    expect(screen.getByRole('link', { name: 'Curriculum' })).toHaveAttribute('href', '/learn');
    expect(screen.getByRole('link', { name: course.title })).toHaveAttribute('href', `/learn/course/${course.id}`);
  });

  it('numbers lessons from the course sequence, not the curriculum array', () => {
    const first = lessonsFor('en')[0];
    if (!first) throw new Error('content/curriculum.json has no lessons');
    renderAt(<LessonPage />, `/learn/${first.slug}`);
    expect(screen.getByText(new RegExp(`lesson 1 / ${lessonsFor('en').length}`))).toBeInTheDocument();
  });

  it('lets the learner complete the lesson from the bottom bar', () => {
    const lesson = lessonsFor('en')[0];
    if (!lesson) throw new Error('content/curriculum.json has no lessons');
    renderAt(<LessonPage />, `/learn/${lesson.slug}`);
    const toggles = screen.getAllByRole('button', { name: 'Mark complete' });
    const bottom = toggles[toggles.length - 1];
    if (!bottom) throw new Error('no bottom completion toggle');
    fireEvent.click(bottom);
    expect(localStorage.getItem(LEARN_PROGRESS_KEY)).toContain(lesson.slug);
    expect(screen.getAllByRole('button', { name: 'Completed' }).length).toBeGreaterThan(0);
  });

  it('warns on the lesson page when the progress write is refused', () => {
    const lesson = lessonsFor('en')[0];
    if (!lesson) throw new Error('content/curriculum.json has no lessons');
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    try {
      renderAt(<LessonPage />, `/learn/${lesson.slug}`);
      fireEvent.click(screen.getAllByRole('button', { name: 'Mark complete' })[0] as HTMLElement);
      expect(screen.getByText(/last progress write/i)).toBeInTheDocument();
    } finally {
      setItem.mockRestore();
    }
  });

  it('renders exercise links through the router so internal routes do not reload', () => {
    render(
      <LanguageProvider>
        <MemoryRouter>
          <LessonBlockView block={{ type: 'exercise', prompt: 'p', success: 's', link: '/playground' }} />
        </MemoryRouter>
      </LanguageProvider>,
    );
    const link = screen.getByRole('link', { name: /Open the playground/ });
    expect(link).toHaveAttribute('href', '/playground');
  });

  it('labels an exercise button by its destination, not as a playground link', () => {
    render(
      <LanguageProvider>
        <MemoryRouter>
          <LessonBlockView block={{ type: 'exercise', prompt: 'p', success: 's', link: '/timeline' }} />
        </MemoryRouter>
      </LanguageProvider>,
    );
    const link = screen.getByRole('link', { name: 'Open the evolution timeline' });
    expect(link).toHaveAttribute('href', '/timeline');
    expect(screen.queryByRole('link', { name: /Open the playground/ })).toBeNull();
  });

  it('renders every published lesson, including its interactive blocks', () => {
    for (const lesson of LESSONS) {
      const view = renderAt(<LessonPage />, `/learn/${lesson.slug}`);
      expect(screen.getByRole('heading', { name: lesson.title })).toBeInTheDocument();
      expect(screen.queryByText('This lesson is not in the curriculum')).toBeNull();
      view.unmount();
    }
  });

  it('shows a proper not-found state for an unknown slug', () => {
    renderAt(<LessonPage />, '/learn/not-a-lesson');
    expect(screen.getByText('This lesson is not in the curriculum')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Back to the curriculum' })).toHaveAttribute('href', '/learn');
  });
});

describe('TimelinePage', () => {
  it('renders families grouped in eras', () => {
    renderAt(<TimelinePage />);
    expect(screen.getByRole('heading', { name: 'Evolution' })).toBeInTheDocument();
    for (const family of FAMILIES.slice(0, 2)) {
      expect(screen.getAllByText(family.name).length).toBeGreaterThan(0);
    }
  });
});

describe('ComparePage', () => {
  it('reads the selection from the URL and renders a table', () => {
    const pair = FAMILIES.slice(0, 2).map((family) => family.id);
    if (pair.length < 2) throw new Error('content/families.json needs two families');
    const [first, second] = FAMILIES;
    if (!first || !second) throw new Error('content/families.json needs two families');
    renderAt(<ComparePage />, `/compare?families=${pair.join(',')}`);
    expect(screen.getByRole('heading', { name: 'Side-by-side comparison' })).toBeInTheDocument();
    expect(screen.getByRole('table', { name: /Side-by-side comparison of/ })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: first.name })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: second.name })).toBeInTheDocument();
  });

  it('shows strengths and limits for each compared family', () => {
    const [first, second] = FAMILIES;
    if (!first || !second) throw new Error('content/families.json needs two families');
    const strength = first.strengths[0];
    if (!strength) throw new Error(`${first.id} has no strength to render`);
    renderAt(<ComparePage />, `/compare?families=${first.id},${second.id}`);
    expect(screen.getByRole('heading', { name: 'Strengths and limits' })).toBeInTheDocument();
    expect(screen.getByText(strength)).toBeInTheDocument();
  });

  it('asks for a second family when only one is selected', () => {
    const first = FAMILIES[0];
    if (!first) throw new Error('content/families.json needs a family');
    renderAt(<ComparePage />, `/compare?families=${first.id}`);
    expect(screen.getByText('Select at least two families')).toBeInTheDocument();
  });

  it('accepts family aliases and reports ids it had to drop', async () => {
    const v8 = FAMILIES.find((family) => family.id === 'v8');
    const v11 = FAMILIES.find((family) => family.id === 'v11');
    if (!v8 || !v11) throw new Error('content/families.json needs v8 and v11');
    renderAt(<ComparePage />, '/compare?families=yolo11,ghost,yolov8');
    expect(await screen.findByText(/Ignored unknown family ids: ghost/)).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: v11.name })).toBeInTheDocument();
    expect(screen.getByRole('columnheader', { name: v8.name })).toBeInTheDocument();
  });

  it('defaults to a published size when no size is shared', async () => {
    const v4 = FAMILIES.find((family) => family.id === 'v4');
    if (!v4) throw new Error('content/families.json needs v4');
    renderAt(
      <>
        <ComparePage />
        <LocationProbe />
      </>,
      '/compare?families=v1,v4',
    );
    const sizeGroup = await screen.findByRole('group', { name: 'Variant size' });
    const pressed = within(sizeGroup)
      .getAllByRole('button')
      .filter((button) => button.getAttribute('aria-pressed') === 'true');
    expect(pressed).toHaveLength(1);
    const size = pressed[0]?.textContent ?? '';
    expect(size).not.toBe('n');

    // The pressed size must be one v4 publishes, and its mAP must reach the table.
    const variant = v4.variants.find((candidate) => candidate.size === size);
    if (!variant || variant.map5095 === null) throw new Error(`v4 publishes no mAP at size ${size}`);
    const table = screen.getByRole('heading', { name: 'Side-by-side comparison' }).closest('section');
    if (!table) throw new Error('side-by-side panel is missing');
    expect(within(table).getByText(variant.map5095.toFixed(1))).toBeInTheDocument();
    expect(screen.queryByText(/compared fields differ at size n/)).toBeNull();
    expect(screen.getByTestId('location')).toHaveTextContent('?families=v1,v4');
    expect(screen.getByRole('note')).toHaveTextContent(/different input sizes/i);
  });

  it('drops a ?size= the selection does not publish', async () => {
    renderAt(
      <>
        <ComparePage />
        <LocationProbe />
      </>,
      '/compare?families=v1,v4&size=n',
    );
    await waitFor(() => expect(screen.getByTestId('location')).not.toHaveTextContent('size=n'));
    const table = screen.getByRole('heading', { name: 'Side-by-side comparison' }).closest('section');
    if (!table) throw new Error('side-by-side panel is missing');
    expect(within(table).getByText('41.2')).toBeInTheDocument();
  });

  it('defaults to the shared variant size and marks sizes a family lacks', async () => {
    renderAt(<ComparePage />, '/compare?families=v8,v9');
    const sizeGroup = await screen.findByRole('group', { name: 'Variant size' });
    // v8 publishes n/s/m/l/x and v9 publishes s/m/c/e, so s is the shared default.
    expect(within(sizeGroup).getByRole('button', { name: 's' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(sizeGroup).getByRole('button', { name: 'c' })).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(within(sizeGroup).getByRole('button', { name: 'c' }));
    expect(within(sizeGroup).getByRole('button', { name: 'c' })).toHaveAttribute('aria-pressed', 'true');
    // v8 has no c variant: its four metric cells must say so instead of recycling v8n.
    expect(screen.getAllByText('not published for this size').length).toBeGreaterThanOrEqual(4);
    expect(screen.getAllByText('25.3 M').length).toBeGreaterThan(0);
  });

  it('summarizes the differing fields and hides matching rows on request', async () => {
    renderAt(<ComparePage />, '/compare?families=v8,v11');
    expect(await screen.findByText(/\d+ of \d+ compared fields differ at size n/)).toBeInTheDocument();
    // v8 and v11 share activation, normalization, anchor mode and strides.
    expect(screen.getAllByText('Backbone').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('Normalization')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('checkbox', { name: 'Only differences' }));
    expect(screen.queryByText('Normalization')).toBeNull();
    expect(screen.queryByText('Activation')).toBeNull();
    expect(screen.getAllByText('Backbone').length).toBeGreaterThan(0);
  });

  it('links field labels to their glossary entries', async () => {
    renderAt(<ComparePage />, '/compare?families=v8,v11');
    expect(await screen.findByRole('link', { name: 'Backbone' })).toHaveAttribute('href', '/glossary?term=backbone');
    expect(screen.getByRole('link', { name: 'Anchor mode' })).toHaveAttribute('href', '/glossary?term=anchor-free');
    expect(screen.getByRole('link', { name: 'Params (n)' })).toHaveAttribute('href', '/glossary?term=parameters');
    // Identity rows have no glossary entry and must stay plain text.
    expect(screen.queryByRole('link', { name: 'Released' })).toBeNull();
  });

  it('ladders every variant and explains what changed', async () => {
    renderAt(<ComparePage />, '/compare?families=v1,v8');
    expect(await screen.findByRole('heading', { name: 'Variant ladder' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Why it changed' })).toBeInTheDocument();
    expect(screen.getAllByRole('columnheader', { name: 'COCO mAP@50-95' }).length).toBeGreaterThanOrEqual(2);
    // YOLOv1 publishes no params, GFLOPs or mAP for either of its two variants.
    expect(screen.getAllByText('not published').length).toBeGreaterThanOrEqual(6);
    expect(screen.getByText(/63.4 mAP@0.5 on VOC 2007/)).toBeInTheDocument();
    expect(
      screen.getByText('Replaced the region-proposal then classify pipeline with one regression network.'),
    ).toBeInTheDocument();
  });
});

describe('GlossaryPage', () => {
  it('filters entries and clears the search', () => {
    renderAt(<GlossaryPage />, '/glossary');
    const entry = GLOSSARY[0];
    if (!entry) throw new Error('content/glossary.json needs an entry');
    const input = screen.getByLabelText('Search the glossary');
    fireEvent.change(input, { target: { value: 'zzzz-not-a-term' } });
    expect(screen.getByText(/No entry matches/)).toBeInTheDocument();
    expect(screen.getByText(/Try a shorter term/)).toBeInTheDocument();
    const clear = screen.getAllByRole('button', { name: /clear search|清除搜索/i })[0];
    if (!clear) throw new Error('no clear-search button');
    fireEvent.click(clear);
    expect(screen.getAllByText(entry.term).length).toBeGreaterThan(0);
  });

  it('filters by category chips and adopts ?category= after hydration', async () => {
    renderAt(
      <>
        <GlossaryPage />
        <LocationProbe />
      </>,
      '/glossary?category=architecture',
    );
    const group = screen.getByRole('group', { name: 'Filter by category' });
    const architecture = within(group).getByRole('button', { name: /^Architecture/ });
    await waitFor(() => expect(architecture).toHaveAttribute('aria-pressed', 'true'));

    const shown = GLOSSARY.find((entry) => entry.category === 'architecture');
    const hidden = GLOSSARY.find((entry) => entry.category === 'detection');
    if (!shown || !hidden) throw new Error('content/glossary.json needs architecture and detection entries');
    expect(screen.getByRole('heading', { name: shown.term })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: hidden.term })).toBeNull();

    fireEvent.click(within(group).getByRole('button', { name: /^All/ }));
    expect(await screen.findByRole('heading', { name: hidden.term })).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('/glossary');
    expect(screen.getByTestId('location')).not.toHaveTextContent('category=');
  });

  it('matches aliases, reports the result count and clears on Escape', () => {
    renderAt(<GlossaryPage />, '/glossary');
    const input = screen.getByLabelText('Search the glossary');
    fireEvent.change(input, { target: { value: 'greedy suppression' } });
    expect(screen.getByRole('heading', { name: 'NMS' })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Anchor' })).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent('1 result');

    fireEvent.keyDown(input, { key: 'Escape' });
    expect(input).toHaveValue('');
    expect(screen.getByRole('status')).toHaveTextContent(`${GLOSSARY.length} results`);
  });

  it('filters by initial letters that actually occur', () => {
    renderAt(<GlossaryPage />, '/glossary');
    const group = screen.getByRole('group', { name: 'Filter by initial' });
    const letters = glossaryLetterGroups(GLOSSARY);
    const first = letters.find((entry) => entry.letter === 'A');
    const second = letters.find((entry) => entry.letter === 'B');
    const firstEntry = GLOSSARY.find((entry) => entry.term.startsWith('A'));
    const secondEntry = GLOSSARY.find((entry) => entry.term.startsWith('B'));
    if (!first || !second || !firstEntry || !secondEntry) throw new Error('glossary needs A and B entries');

    const button = within(group).getByRole('button', { name: 'A' });
    expect(within(button).getByText(String(first.count))).toBeInTheDocument();
    fireEvent.click(button);
    expect(button).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('heading', { name: firstEntry.term })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: secondEntry.term })).toBeNull();
  });

  it('opens a term deep link, highlights and scrolls to its card, then follows a related entry', async () => {
    const nms = GLOSSARY.find((entry) => entry.id === 'nms');
    const relatedId = nms?.related.find((id) => GLOSSARY.some((entry) => entry.id === id));
    const related = relatedId ? GLOSSARY.find((entry) => entry.id === relatedId) : undefined;
    if (!nms || !relatedId || !related) throw new Error('glossary needs NMS with a resolved related entry');

    const original = HTMLElement.prototype.scrollIntoView;
    const scroll = vi.fn();
    HTMLElement.prototype.scrollIntoView = scroll;
    try {
      renderAt(
        <>
          <GlossaryPage />
          <LocationProbe />
        </>,
        '/glossary?term=nms',
      );
      const heading = await screen.findByRole('heading', { name: 'NMS' });
      const card = heading.closest('article');
      if (!card) throw new Error('NMS card is missing');
      expect(card).toHaveAttribute('data-term-active', 'true');
      await waitFor(() => expect(scroll).toHaveBeenCalledWith({ block: 'center' }));

      fireEvent.click(within(card).getByRole('button', { name: glossaryLabelFor(relatedId, 'en') }));
      const relatedHeading = await screen.findByRole('heading', { name: related.term });
      const relatedCard = relatedHeading.closest('article');
      if (!relatedCard) throw new Error('related card is missing');
      expect(relatedCard).toHaveAttribute('data-term-active', 'true');
      expect(screen.getByLabelText('Search the glossary')).toHaveValue(related.term);
      expect(screen.getByTestId('location')).toHaveTextContent(`?term=${relatedId}`);
      expect(screen.getByTestId('location')).not.toHaveTextContent('q=');
    } finally {
      HTMLElement.prototype.scrollIntoView = original;
    }
  });

  it('copies a term deep link from the card control', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    const original = navigator.clipboard;
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    try {
      renderAt(<GlossaryPage />, '/glossary');
      fireEvent.click(screen.getByRole('button', { name: 'Copy link to Anchor' }));
      await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining('?term=anchor')));
      expect(await screen.findByText('Link copied')).toBeInTheDocument();
    } finally {
      Object.defineProperty(navigator, 'clipboard', { configurable: true, value: original });
    }
  });

  it('links each entry to up to three lessons that mention it', () => {
    const entry = GLOSSARY.find((candidate) => candidate.id === 'anchor');
    if (!entry) throw new Error('content/glossary.json needs the anchor entry');
    // A fixed, known-used entry: "at most three" must not hide an empty list.
    const used = glossaryLessonsFor(entry.id, 'en');
    expect(used).toHaveLength(3);

    renderAt(<GlossaryPage />, '/glossary');
    const heading = screen.getByRole('heading', { name: entry.term });
    const card = heading.closest('article');
    if (!card) throw new Error('glossary card is missing');
    expect(within(card).getByText('Used in lessons')).toBeInTheDocument();
    for (const lesson of used) {
      expect(within(card).getByRole('link', { name: lesson.title })).toHaveAttribute('href', `/learn/${lesson.slug}`);
    }
  });

  it('keeps long lesson links wrappable inside constrained cards', () => {
    renderAt(<GlossaryPage />, '/glossary');
    const longLessonLinks = screen
      .getAllByRole('link')
      .filter((link) => (link.textContent?.length ?? 0) > 40 && link.getAttribute('href')?.startsWith('/learn/'));
    expect(longLessonLinks.length).toBeGreaterThan(0);
    for (const link of longLessonLinks) {
      expect(link).toHaveClass('chip-wrap');
      expect(link.closest('article')).toHaveClass('min-w-0');
    }
  });

  it('adopts a ?term= link and lets the learner edit the search afterwards', async () => {
    renderAt(<GlossaryPage />, '/glossary?term=backbone');
    const input = screen.getByLabelText('Search the glossary');
    await waitFor(() => expect(input).toHaveValue('Backbone'));
    expect(screen.getAllByText('Backbone').length).toBeGreaterThan(0);

    fireEvent.change(input, { target: { value: 'anchor' } });
    expect(input).toHaveValue('anchor');
  });
});

describe('Learn room in Chinese', () => {
  beforeEach(() => {
    localStorage.setItem('yolo-lab-language', 'zh');
  });

  it('renders the curriculum and glossary without English-only copy', () => {
    renderAt(<LearnPage />);
    expect(screen.getByRole('heading', { name: '课程' })).toBeInTheDocument();
  });

  it('keeps the glossary empty state and its action in Chinese', async () => {
    renderAt(<GlossaryPage />, '/glossary');
    const input = screen.getByLabelText('搜索术语表');
    fireEvent.change(input, { target: { value: 'zzzz-not-a-term' } });
    expect(screen.getByText(/没有匹配/)).toBeInTheDocument();
    // The button used to be a bare English JSX text node, so a Chinese-mode
    // search miss showed an English action.
    expect(screen.getAllByRole('button', { name: '清除搜索' }).length).toBeGreaterThan(0);
    expect(screen.queryByText('Clear search')).toBeNull();
  });

  it('renders lesson objectives and prerequisites in Chinese', () => {
    const lesson = lessonsFor('zh').find((entry) => (entry.outcomes?.length ?? 0) > 0);
    if (!lesson) throw new Error('no lesson carries outcomes');
    renderAt(<LessonPage />, `/learn/${lesson.slug}`);
    expect(screen.getByRole('heading', { name: lesson.title })).toBeInTheDocument();
    expect(screen.getByText('学完本课')).toBeInTheDocument();
    expect(screen.queryByText('After this lesson')).toBeNull();
    expect(screen.queryByText('Mark complete')).toBeNull();
  });

  it('shows Chinese category chips, counts and lesson usage without a Latin index', async () => {
    renderAt(<GlossaryPage />, '/glossary');
    const group = screen.getByRole('group', { name: '按类别筛选' });
    expect(within(group).getByRole('button', { name: /^全部/ })).toBeInTheDocument();
    const detection = within(group).getByRole('button', { name: /^检测/ });
    expect(detection).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Filter by initial' })).toBeNull();
    expect(screen.queryByText('A–Z')).toBeNull();
    expect(screen.getByRole('status')).toHaveTextContent(`${GLOSSARY_ZH.length} 个结果`);
    expect(screen.getAllByText('相关课程').length).toBeGreaterThan(0);

    const shown = GLOSSARY_ZH.find((entry) => entry.category === 'detection');
    const hidden = GLOSSARY_ZH.find((entry) => entry.category === 'foundations');
    if (!shown || !hidden) throw new Error('Chinese glossary needs detection and foundations entries');
    fireEvent.click(detection);
    await waitFor(() => expect(detection).toHaveAttribute('aria-pressed', 'true'));
    expect(screen.getByRole('heading', { name: shown.term })).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: hidden.term })).toBeNull();
  });

  it('fills the glossary search with the localized related term', () => {
    const entry = GLOSSARY_ZH.find((candidate) => (candidate.related ?? []).length > 0);
    const term = entry?.related?.[0];
    if (!entry || !term) throw new Error('no Chinese glossary entry with a related term');
    renderAt(<GlossaryPage />, '/glossary');
    const label = glossaryLabelFor(term, 'zh');
    const chips = screen.getAllByRole('button', { name: label });
    const chip = chips[0];
    if (!chip) throw new Error(`no related chip labelled ${label}`);
    fireEvent.click(chip);
    expect(screen.getByLabelText('搜索术语表')).toHaveValue(label);
  });

  it('renders the compare size selector, difference summary and ladder in Chinese', async () => {
    renderAt(<ComparePage />, '/compare?families=v8,v9&size=c');
    expect(await screen.findByText(/其中 \d+ 个不同/)).toBeInTheDocument();
    expect(screen.getByRole('group', { name: '变体尺寸' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '变体阶梯' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '为何变化' })).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: '仅显示差异' })).toBeInTheDocument();
    expect(screen.getAllByText('该尺寸未公布').length).toBeGreaterThanOrEqual(4);
    expect(screen.queryByText('Only differences')).toBeNull();
  });
});
