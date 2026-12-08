import { describe, expect, it } from 'vitest';
import type { Course, GlossaryEntry, Lesson, ModelFamily } from '@/lib/content-types';
import {
  buildCompareRows,
  buildGlossaryLessonUsage,
  type CandidateBox,
  clampInputSize,
  defaultVariantSize,
  emptyProgress,
  familyIdAlias,
  featureMapSize,
  filterGlossary,
  filterGlossaryByLetter,
  glossaryCategoryGroups,
  glossaryCategoryLabel,
  glossaryLetterGroups,
  greedySuppress,
  groupByTrack,
  groupGlossaryByCategory,
  iouMatrix,
  isCoursePassed,
  isLessonCompleted,
  LEARN_PROGRESS_KEY,
  lessonNeighbours,
  lessonOutline,
  mergeLessons,
  monthIndex,
  orderLessonsByCourse,
  parseFamilySelection,
  parseFamilySelectionReport,
  parseInline,
  parseMarkdown,
  parseProgress,
  readProgress,
  sanitizeStrides,
  setCoursePassed,
  setLessonCompleted,
  shapeLevels,
  sharedVariantSize,
  sortFamilies,
  summarizeCompareRows,
  summarizeProgress,
  totalCells,
  variantAtSize,
  variantLadder,
  variantSizes,
  writeProgress,
} from '@/lib/learn';
import { COURSES, GLOSSARY, lessonsFor } from './content';

function makeFamily(id: string, overrides: Partial<ModelFamily> = {}): ModelFamily {
  return {
    id,
    name: id.toUpperCase(),
    year: 2020,
    month: 'May',
    authors: 'Test authors',
    org: 'Test org',
    status: 'legacy',
    tagline: 'tagline',
    summary: 'summary',
    license: 'AGPL-3.0',
    highlights: ['highlight'],
    architecture: {
      input: '640 x 640',
      backbone: 'CSP backbone',
      neck: 'PANet',
      head: 'anchor head',
      activation: 'SiLU',
      normalization: 'BatchNorm',
      anchors: 'nine learned anchors',
      anchorMode: 'anchor-based',
      assignment: 'anchor IoU',
      losses: ['BCE objectness', 'CIoU'],
      strides: [8, 16, 32],
      blocks: [],
    },
    changes: ['change'],
    strengths: ['strength'],
    limits: ['limit'],
    legacy: 'legacy note',
    variants: [{ size: 'n', label: `${id}n`, paramsM: 3.2, gflops: 8.7, map5095: 37.3 }],
    ...overrides,
  };
}

function makeLesson(slug: string, overrides: Partial<Lesson> = {}): Lesson {
  return {
    slug,
    track: 'foundations',
    title: slug,
    summary: 'summary',
    minutes: 10,
    level: 'intro',
    blocks: [],
    ...overrides,
  };
}

function makeCourse(id: string, modules: string[][]): Course {
  return {
    id,
    title: id,
    titleZh: id,
    summary: '',
    summaryZh: '',
    level: 'beginner',
    hours: 1,
    outcomes: [],
    outcomesZh: [],
    modules: modules.map((lessonSlugs, index) => ({ id: `${id}-${index}`, title: '', titleZh: '', lessonSlugs })),
    finalAssessment: [],
  };
}

function memoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.get(key) ?? null;
    },
    key(index: number) {
      return [...map.keys()][index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, value);
    },
  };
}

describe('markdown-lite parser', () => {
  it('splits inline bold and code', () => {
    expect(parseInline('Boxes use **cx, cy** and `w, h`.')).toEqual([
      { kind: 'text', text: 'Boxes use ' },
      { kind: 'strong', text: 'cx, cy' },
      { kind: 'text', text: ' and ' },
      { kind: 'code', text: 'w, h' },
      { kind: 'text', text: '.' },
    ]);
  });

  it('parses headings, paragraphs and bullet lists', () => {
    const blocks = parseMarkdown('## Losses\nA line\ncontinues.\n\n- first **item**\n- second\n\nDone.');
    expect(blocks.map((block) => block.kind)).toEqual(['heading', 'paragraph', 'list', 'paragraph']);
    const heading = blocks[0];
    expect(heading).toMatchObject({ kind: 'heading', level: 2 });
    const paragraph = blocks[1];
    expect(paragraph?.kind).toBe('paragraph');
    if (paragraph?.kind !== 'paragraph') throw new Error('expected a paragraph block');
    expect(paragraph.spans).toEqual([{ kind: 'text', text: 'A line continues.' }]);
    const list = blocks[2];
    expect(list?.kind).toBe('list');
    if (list?.kind !== 'list') throw new Error('expected a list block');
    expect(list.items).toHaveLength(2);
  });

  it('treats raw HTML as characters instead of markup', () => {
    const spans = parseInline('<img src=x onerror=alert(1)>');
    expect(spans).toEqual([{ kind: 'text', text: '<img src=x onerror=alert(1)>' }]);
    const blocks = parseMarkdown('<script>alert(1)</script>');
    expect(blocks[0]).toEqual({ kind: 'paragraph', spans: [{ kind: 'text', text: '<script>alert(1)</script>' }] });
  });

  it('leaves unterminated emphasis literal', () => {
    expect(parseInline('**oops')).toEqual([{ kind: 'text', text: '**oops' }]);
    expect(parseInline('`oops')).toEqual([{ kind: 'text', text: '`oops' }]);
    expect(parseInline('**')).toEqual([{ kind: 'text', text: '**' }]);
  });

  it('handles h3 headings and empty sources', () => {
    expect(parseMarkdown('### Detail')).toEqual([
      { kind: 'heading', level: 3, spans: [{ kind: 'text', text: 'Detail' }] },
    ]);
    expect(parseMarkdown('')).toEqual([]);
    expect(parseMarkdown('\n\n  \n')).toEqual([]);
  });
});

describe('feature-map maths', () => {
  it('rounds feature maps up like a padded stride convolution', () => {
    expect(shapeLevels(640, [8, 16, 32])).toEqual([
      { stride: 8, size: 80, cells: 6400 },
      { stride: 16, size: 40, cells: 1600 },
      { stride: 32, size: 20, cells: 400 },
    ]);
    expect(totalCells(shapeLevels(640, [8, 16, 32]))).toBe(8400);
  });

  it('ceils odd input sizes', () => {
    expect(shapeLevels(641, [8, 16, 32]).map((level) => level.size)).toEqual([81, 41, 21]);
    expect(featureMapSize(100, 32)).toBe(4);
  });

  it('sanitises stride lists and input sizes', () => {
    expect(sanitizeStrides(undefined)).toEqual([8, 16, 32]);
    expect(sanitizeStrides([])).toEqual([8, 16, 32]);
    expect(sanitizeStrides([0, -8, Number.NaN, 16, 16])).toEqual([16]);
    expect(sanitizeStrides([32, 8])).toEqual([8, 32]);
    expect(clampInputSize(0)).toBe(64);
    expect(clampInputSize(Number.NaN)).toBe(640);
    expect(clampInputSize(99999)).toBe(2048);
    expect(clampInputSize(639.6)).toBe(640);
  });
});

describe('greedy NMS', () => {
  const boxes: CandidateBox[] = [
    { id: 'A', cls: 0, label: 'person', score: 0.9, rect: { x: 0.1, y: 0.1, w: 0.4, h: 0.4 } },
    { id: 'B', cls: 0, label: 'person', score: 0.8, rect: { x: 0.12, y: 0.12, w: 0.4, h: 0.4 } },
    { id: 'C', cls: 1, label: 'car', score: 0.7, rect: { x: 0.1, y: 0.1, w: 0.4, h: 0.4 } },
    { id: 'D', cls: 0, label: 'person', score: 0.3, rect: { x: 0.7, y: 0.7, w: 0.2, h: 0.2 } },
  ];

  it('keeps the best box and reports which IoU removed the rest', () => {
    const result = greedySuppress(boxes, 0.5);
    expect(result.kept.map((box) => box.id)).toEqual(['A', 'C', 'D']);
    expect(result.suppressed.map((box) => box.id)).toEqual(['B']);
    expect(result.events).toHaveLength(1);
    expect(result.events[0]).toMatchObject({ keptId: 'A', suppressedId: 'B' });
    expect(result.events[0]?.iou).toBeGreaterThan(0.5);
  });

  it('suppresses across classes only when class-wise matching is off', () => {
    expect(greedySuppress(boxes, 0.5, true).kept.map((box) => box.id)).toContain('C');
    const agnostic = greedySuppress(boxes, 0.5, false);
    expect(agnostic.kept.map((box) => box.id)).toEqual(['A', 'D']);
    expect(agnostic.suppressed.map((box) => box.id).sort()).toEqual(['B', 'C']);
  });

  it('keeps everything when the threshold is above every overlap', () => {
    const result = greedySuppress(boxes, 0.99);
    expect(result.suppressed).toHaveLength(0);
    expect(result.kept).toHaveLength(4);
  });

  it('is order independent and clamps the threshold', () => {
    const shuffled = [boxes[3]!, boxes[1]!, boxes[0]!, boxes[2]!];
    expect(greedySuppress(shuffled, 0.5).kept.map((box) => box.id)).toEqual(['A', 'C', 'D']);
    expect(greedySuppress(boxes, -5).kept.length).toBeLessThanOrEqual(2);
    expect(greedySuppress(boxes, 42).kept).toHaveLength(4);
  });

  it('builds a symmetric IoU matrix with a unit diagonal', () => {
    const matrix = iouMatrix(boxes);
    expect(matrix[0]?.[0]).toBe(1);
    expect(matrix[0]?.[1]).toBeCloseTo(matrix[1]?.[0] ?? -1, 10);
    expect(matrix[0]?.[3]).toBe(0);
  });
});

describe('compare rows', () => {
  it('flags rows where the selection differs', () => {
    const a = makeFamily('v5');
    const b = makeFamily('v8', {
      architecture: { ...a.architecture, backbone: 'C2f backbone', anchors: 'no anchors' },
    });
    const rows = buildCompareRows([a, b], { groups: ['architecture'] });
    const backbone = rows.find((row) => row.id === 'backbone');
    expect(backbone).toMatchObject({ differs: true, flags: [true, true] });
    const neck = rows.find((row) => row.id === 'neck');
    expect(neck).toMatchObject({ differs: false, flags: [false, false] });
    expect(rows.every((row) => row.group === 'architecture')).toBe(true);
  });

  it('marks unpublished metrics as null instead of guessing', () => {
    const a = makeFamily('v1', {
      variants: [{ size: 'n', label: 'v1', paramsM: null, gflops: null, map5095: null }],
    });
    const b = makeFamily('v8');
    const rows = buildCompareRows([a, b], { groups: ['metrics'] });
    expect(rows.find((row) => row.id === 'params')?.values).toEqual([null, '3.2 M']);
    expect(rows.find((row) => row.id === 'map')?.flags).toEqual([true, true]);
  });

  it('uses a variant size every family shares', () => {
    const a = makeFamily('a', {
      variants: [
        { size: 's', label: 'as', paramsM: 5, gflops: 20, map5095: 40 },
        { size: 'n', label: 'an', paramsM: 2, gflops: 6, map5095: 30 },
      ],
    });
    const b = makeFamily('b');
    const rows = buildCompareRows([a, b], { groups: ['metrics'] });
    expect(rows.find((row) => row.id === 'params')?.values).toEqual(['2.0 M', '3.2 M']);
    expect(sharedVariantSize([a, b])).toBe('n');
    expect(sharedVariantSize([a])).toBe('s');
    expect(sharedVariantSize([])).toBeNull();
  });

  it('defaults to a published size when the selection shares none', () => {
    const v1 = makeFamily('v1', {
      variants: [
        { size: 'base', label: 'YOLO', paramsM: null, gflops: null, map5095: null },
        { size: 'fast', label: 'Fast YOLO', paramsM: null, gflops: null, map5095: null },
      ],
    });
    const v4 = makeFamily('v4', {
      variants: [
        { size: '416', label: 'YOLOv4 @ 416', paramsM: null, gflops: null, map5095: 41.2 },
        { size: '512', label: 'YOLOv4 @ 512', paramsM: null, gflops: null, map5095: 43.0 },
        { size: '608', label: 'YOLOv4 @ 608', paramsM: null, gflops: null, map5095: 43.5 },
      ],
    });
    expect(sharedVariantSize([v1, v4])).toBeNull();
    expect(defaultVariantSize([v1, v4])).toBe('416');
    expect(defaultVariantSize([v1])).toBe('base');
    expect(defaultVariantSize([])).toBeNull();

    const rows = buildCompareRows([v1, v4], { groups: ['metrics'] });
    expect(rows.find((row) => row.id === 'map')?.values).toEqual([null, '41.2']);
    expect(rows.find((row) => row.id === 'params')?.label).toBe('Params');
  });

  it('adds an anchor-mode row with localized values', () => {
    const a = makeFamily('a', {
      variants: [{ size: 'n', label: 'an', paramsM: 3.2, gflops: 8.7, map5095: 37.3 }],
    });
    const b = makeFamily('b', {
      architecture: { ...a.architecture, anchorMode: 'anchor-free' },
      variants: [{ size: 'n', label: 'bn', paramsM: 2.6, gflops: 6.5, map5095: 39.5 }],
    });

    const rows = buildCompareRows([a, b], { language: 'en', size: 'n' });
    expect(rows.find((row) => row.id === 'anchorMode')).toMatchObject({
      label: 'Anchor mode',
      group: 'architecture',
      values: ['anchor-based', 'anchor-free'],
      differs: true,
    });

    const zhRows = buildCompareRows([a, b], { language: 'zh', groups: ['architecture'] });
    expect(zhRows.find((row) => row.id === 'anchorMode')).toMatchObject({
      label: '锚框模式',
      values: ['基于锚框', '无锚框'],
    });
  });

  it('maps field rows onto real glossary ids and leaves the rest undefined', () => {
    const rows = buildCompareRows([makeFamily('v5'), makeFamily('v8')]);
    const glossaryIds = new Set(GLOSSARY.map((entry) => entry.id));
    for (const row of rows) {
      if (row.glossaryId === undefined) continue;
      expect(glossaryIds.has(row.glossaryId), `${row.id} -> ${row.glossaryId}`).toBe(true);
    }
    expect(rows.find((row) => row.id === 'backbone')?.glossaryId).toBe('backbone');
    expect(rows.find((row) => row.id === 'anchorMode')?.glossaryId).toBe('anchor-free');
    expect(rows.find((row) => row.id === 'map')?.glossaryId).toBe('map');
    expect(rows.find((row) => row.id === 'year')?.glossaryId).toBeUndefined();
    expect(rows.find((row) => row.id === 'status')?.glossaryId).toBeUndefined();
    expect(rows.filter((row) => row.group === 'metrics').map((row) => row.id)).toEqual(['params', 'gflops', 'map']);
  });

  it('keeps the selected size strict instead of borrowing another variant', () => {
    const a = makeFamily('a', {
      variants: [{ size: 'n', label: 'an', paramsM: 2, gflops: 6, map5095: 30 }],
    });
    const b = makeFamily('b', {
      variants: [{ size: 's', label: 'bs', paramsM: 5, gflops: 20, map5095: 40 }],
    });
    const rows = buildCompareRows([a, b], { groups: ['metrics'], size: 's' });
    expect(rows.find((row) => row.id === 'params')?.values).toEqual([null, '5.0 M']);
    // The suffix must not claim every family used s when one did not.
    expect(rows.find((row) => row.id === 'params')?.label).toBe('Params');
    expect(variantAtSize(a.variants, 's')).toBeNull();
    expect(variantAtSize(a.variants, 'n')?.label).toBe('an');
    expect(variantSizes([a, b])).toEqual(['n', 's']);
    expect(variantSizes([a, b, makeFamily('c')])).toEqual(['n', 's']);
    expect(variantSizes([])).toEqual([]);
  });

  it('summarizes how many fields and which labels differ', () => {
    const a = makeFamily('a');
    const b = makeFamily('b', { architecture: { ...a.architecture, backbone: 'C2f backbone' } });
    const rows = buildCompareRows([a, b], { groups: ['architecture'] });
    expect(summarizeCompareRows(rows)).toEqual({ total: 11, differing: 1, labels: ['Backbone'] });
    expect(summarizeCompareRows([])).toEqual({ total: 0, differing: 0, labels: [] });
  });

  it('builds a variant ladder with unpublished cells left null', () => {
    const family = makeFamily('v1', {
      variants: [
        { size: 'base', label: 'YOLO', paramsM: null, gflops: null, map5095: null, note: '45 FPS on a Titan X.' },
        { size: 'n', label: 'YOLOn', paramsM: 2.4, gflops: 5.4, map5095: 40.9 },
      ],
    });
    const ladder = variantLadder(family);
    expect(ladder[0]).toEqual({
      size: 'base',
      label: 'YOLO',
      params: null,
      gflops: null,
      map: null,
      note: '45 FPS on a Titan X.',
    });
    expect(ladder[1]).toEqual({
      size: 'n',
      label: 'YOLOn',
      params: '2.4 M',
      gflops: '5.4',
      map: '40.9',
      note: null,
    });
    expect(variantLadder(makeFamily('v5'))).toHaveLength(1);
  });

  it('parses a URL selection against the loaded families', () => {
    const families = [makeFamily('v5'), makeFamily('v8'), makeFamily('v11'), makeFamily('v26', { year: 2025 })];
    expect(parseFamilySelection('v5,v8,v5,ghost', families)).toEqual(['v5', 'v8']);
    expect(parseFamilySelection('v5,v8,v26', families, 2)).toEqual(['v5', 'v8']);
    expect(parseFamilySelection(null, families)).toEqual([]);
    expect(parseFamilySelection('ghost', families)).toEqual([]);
  });

  it('accepts hand-typed family aliases and reports unknown tokens', () => {
    const families = [makeFamily('v5'), makeFamily('v8'), makeFamily('v11'), makeFamily('v26', { year: 2025 })];
    expect(familyIdAlias('yolo11')).toBe('v11');
    expect(familyIdAlias('YOLOv26')).toBe('v26');
    expect(familyIdAlias('v8')).toBe('v8');
    expect(familyIdAlias('8')).toBe('v8');
    expect(familyIdAlias('yolo-nano')).toBe('yolo-nano');

    expect(parseFamilySelection('yolo11,yolov8,v5,11,ghost', families)).toEqual(['v11', 'v8', 'v5']);
    const report = parseFamilySelectionReport('yolo11,ghost,v8', families);
    expect(report.selection).toEqual(['v11', 'v8']);
    expect(report.dropped).toEqual(['ghost']);
    expect(parseFamilySelectionReport(null, families)).toEqual({ selection: [], dropped: [] });
  });

  it('sorts families chronologically with month awareness', () => {
    const sorted = sortFamilies([
      makeFamily('late', { year: 2020, month: 'September' }),
      makeFamily('early', { year: 2020, month: 'May' }),
      makeFamily('old', { year: 2016, month: 'December' }),
    ]);
    expect(sorted.map((family) => family.id)).toEqual(['old', 'early', 'late']);
    expect(monthIndex('May')).toBe(4);
    expect(monthIndex('Nope')).toBe(12);
  });
});

describe('lesson helpers', () => {
  it('builds an outline from block order and skips untitled prose', () => {
    const lesson = makeLesson('sample', {
      blocks: [
        { type: 'prose', body: 'plain intro' },
        { type: 'prose', title: 'Head', body: 'text' },
        { type: 'quiz', question: 'q', options: ['a', 'b'], answer: 0, explain: 'e' },
        { type: 'code', language: 'ts', code: 'x', caption: 'A snippet' },
      ],
    });
    expect(lessonOutline(lesson)).toEqual([
      { id: 'block-1', label: 'Head' },
      { id: 'block-2', label: 'Check yourself' },
      { id: 'block-3', label: 'Code' },
    ]);
  });

  it('resolves neighbours and track groups', () => {
    const lessons = [
      makeLesson('a', { track: 'foundations' }),
      makeLesson('b', { track: 'lineage' }),
      makeLesson('c', { track: 'practice' }),
    ];
    const middle = lessonNeighbours(lessons, 'b');
    expect(middle.previous?.slug).toBe('a');
    expect(middle.next?.slug).toBe('c');
    expect(lessonNeighbours(lessons, 'a').previous).toBeNull();
    expect(lessonNeighbours(lessons, 'c').next).toBeNull();
    expect(lessonNeighbours(lessons, 'missing').index).toBe(-1);
    expect(groupByTrack(lessons).map((group) => group.track)).toEqual(['foundations', 'lineage', 'practice']);
  });

  it('filters glossary entries by term, expansion, body, aliases and category', () => {
    const entries: GlossaryEntry[] = [
      {
        id: 'nms',
        category: 'detection',
        term: 'NMS',
        expansion: 'Non-Maximum Suppression',
        aliases: ['greedy suppression'],
        body: 'removes duplicates',
        related: ['iou'],
      },
      {
        id: 'dfl',
        category: 'training',
        term: 'DFL',
        aliases: ['distribution focal loss'],
        body: 'distribution focal loss',
        related: ['ciou'],
      },
    ];
    expect(filterGlossary(entries, '')).toHaveLength(2);
    expect(filterGlossary(entries, 'maximum').map((entry) => entry.term)).toEqual(['NMS']);
    expect(filterGlossary(entries, 'greedy').map((entry) => entry.term)).toEqual(['NMS']);
    expect(filterGlossary(entries, 'ciou').map((entry) => entry.term)).toEqual(['DFL']);
    expect(filterGlossary(entries, 'detection').map((entry) => entry.term)).toEqual(['NMS']);
    expect(filterGlossary(entries, '', { category: 'training' }).map((entry) => entry.term)).toEqual(['DFL']);
    expect(filterGlossary(entries, 'nothing')).toEqual([]);
  });

  it('matches the localized labels of related ids', () => {
    const entries: GlossaryEntry[] = [
      {
        id: 'nms',
        category: 'detection',
        term: 'NMS',
        aliases: ['greedy suppression'],
        body: 'removes duplicate boxes',
        related: ['iou'],
      },
      {
        id: 'iou',
        category: 'foundations',
        term: 'IoU',
        expansion: 'Intersection over Union',
        aliases: ['Jaccard overlap'],
        body: 'overlap divided by union',
        related: [],
      },
    ];
    expect(filterGlossary(entries, 'iou').map((entry) => entry.id)).toEqual(['nms', 'iou']);
    expect(filterGlossary(entries, 'iou', { category: 'detection' }).map((entry) => entry.id)).toEqual(['nms']);
    expect(filterGlossary(entries, 'nms', { language: 'zh' }).map((entry) => entry.id)).toEqual(['nms']);
  });

  it('searches raw related ids as well as their labels', () => {
    const entries: GlossaryEntry[] = [
      {
        id: 'nms',
        category: 'detection',
        term: 'NMS',
        aliases: ['greedy suppression'],
        body: 'removes duplicate boxes',
        related: ['label-assignment'],
      },
      {
        id: 'label-assignment',
        category: 'training',
        term: 'Assignment',
        aliases: ['matching rule'],
        body: 'decides positives',
        related: ['nms'],
      },
    ];
    expect(filterGlossary(entries, 'label-assignment').map((entry) => entry.id)).toEqual(['nms', 'label-assignment']);
  });

  it('labels and groups glossary categories in the plan order', () => {
    expect(glossaryCategoryLabel('evaluation', 'en')).toBe('Evaluation');
    expect(glossaryCategoryLabel('evaluation', 'zh')).toBe('评估');
    const entries: GlossaryEntry[] = [
      {
        id: 'nms',
        category: 'detection',
        term: 'NMS',
        aliases: ['greedy suppression'],
        body: 'removes duplicates',
        related: ['iou'],
      },
      {
        id: 'dfl',
        category: 'training',
        term: 'DFL',
        aliases: ['distribution focal loss'],
        body: 'distribution focal loss',
        related: ['ciou'],
      },
      {
        id: 'adamw',
        category: 'training',
        term: 'AdamW',
        aliases: ['adam with decoupled weight decay'],
        body: 'decoupled weight decay',
        related: ['optimizer'],
      },
    ];
    expect(glossaryCategoryGroups(entries, 'en').map((group) => [group.category, group.label, group.count])).toEqual([
      ['detection', 'Detection', 1],
      ['training', 'Training', 2],
    ]);
    expect(glossaryCategoryGroups(entries, 'zh').map((group) => group.label)).toEqual(['检测', '训练']);
  });

  it('groups in the stable category order and lists only initials that occur', () => {
    const entries: GlossaryEntry[] = [
      {
        id: 'nms',
        category: 'detection',
        term: 'NMS',
        aliases: [],
        body: 'duplicates',
        related: [],
      },
      {
        id: 'adamw',
        category: 'training',
        term: 'AdamW',
        aliases: [],
        body: 'optimizer',
        related: [],
      },
      {
        id: 'anchor',
        category: 'detection',
        term: 'Anchor',
        aliases: [],
        body: 'prior',
        related: [],
      },
      {
        id: 'numeric',
        category: 'foundations',
        term: '1x1 convolution',
        aliases: [],
        body: 'pointwise',
        related: [],
      },
    ];
    expect(glossaryLetterGroups(entries)).toEqual([
      { letter: 'A', count: 2 },
      { letter: 'N', count: 1 },
    ]);
    expect(filterGlossaryByLetter(entries, 'a').map((entry) => entry.id)).toEqual(['adamw', 'anchor']);
    expect(filterGlossaryByLetter(entries, 'z')).toEqual([]);
    expect(filterGlossaryByLetter(entries, '')).toEqual(entries);
    expect(groupGlossaryByCategory(entries, 'en').map((group) => [group.category, group.entries.length])).toEqual([
      ['foundations', 1],
      ['detection', 2],
      ['training', 1],
    ]);
  });

  it('indexes lesson usage with whole-word matching for acronyms', () => {
    const lessons = [
      makeLesson('shape-and-map', {
        title: 'Shape and map',
        summary: 'A shape map lesson',
        blocks: [{ type: 'prose', body: 'shape map only' }],
      }),
      makeLesson('average-precision', {
        title: 'Precision and recall',
        summary: 'Average precision in practice',
        blocks: [{ type: 'prose', body: 'AP50 and AP@50 metrics; AP is average precision.' }],
      }),
      makeLesson('anchor-boxes', { title: 'Anchors', summary: 'Anchor boxes in the head' }),
      makeLesson('prior-boxes', { title: 'Prior boxes', summary: 'prior box training' }),
    ];
    const averagePrecision: GlossaryEntry = {
      id: 'average-precision',
      category: 'evaluation',
      term: 'Average precision',
      aliases: ['AP'],
      body: 'area under the curve',
      related: [],
    };
    const anchor: GlossaryEntry = {
      id: 'anchor',
      category: 'detection',
      term: 'Anchor',
      aliases: ['prior box'],
      body: 'reference box',
      related: [],
    };
    const entries = [averagePrecision, anchor];
    const usage = buildGlossaryLessonUsage(lessons, entries, 2);
    // AP must not match the shape/map lesson, and the limit must hold.
    expect(usage.get('average-precision')?.map((lesson) => lesson.slug)).toEqual(['average-precision']);
    expect(usage.get('anchor')?.map((lesson) => lesson.slug)).toEqual(['anchor-boxes', 'prior-boxes']);

    const limited = buildGlossaryLessonUsage(
      [
        makeLesson('one', { title: 'Anchor one' }),
        makeLesson('two', { title: 'Anchor two' }),
        makeLesson('three', { title: 'Anchor three' }),
        makeLesson('four', { title: 'Anchor four' }),
      ],
      [anchor],
      3,
    );
    expect(limited.get('anchor')).toHaveLength(3);
    expect(buildGlossaryLessonUsage(lessons, [anchor], 0).get('anchor')).toEqual([]);
  });

  it('keeps a mixed-case acronym such as mAP out of the ordinary word map', () => {
    const lessons = [
      makeLesson('feature-map', { title: 'Feature map sizes', summary: 'Every map has a stride' }),
      makeLesson('map-metric', { title: 'mAP@50 metrics', summary: 'mAP averages AP over thresholds' }),
    ];
    const map: GlossaryEntry = {
      id: 'map',
      category: 'evaluation',
      term: 'mAP',
      expansion: 'mean Average Precision',
      aliases: ['COCO mAP'],
      body: 'area under the curve',
      related: [],
    };
    expect(
      buildGlossaryLessonUsage(lessons, [map], 3)
        .get('map')
        ?.map((lesson) => lesson.slug),
    ).toEqual(['map-metric']);
  });
});

describe('progress storage', () => {
  it('round-trips completion through a Storage implementation', () => {
    const storage = memoryStorage();
    const empty = readProgress(storage);
    expect(empty).toEqual(emptyProgress());

    const next = setLessonCompleted(empty, 'yolov1-to-v3', true, 1700000000000);
    writeProgress(next, storage);
    expect(storage.getItem(LEARN_PROGRESS_KEY)).toContain('yolov1-to-v3');
    expect(readProgress(storage).completed['yolov1-to-v3']).toBe(1700000000000);
    expect(isLessonCompleted(readProgress(storage), 'yolov1-to-v3')).toBe(true);

    const cleared = setLessonCompleted(next, 'yolov1-to-v3', false);
    writeProgress(cleared, storage);
    expect(isLessonCompleted(readProgress(storage), 'yolov1-to-v3')).toBe(false);
  });

  it('tolerates junk, missing storage and invalid timestamps', () => {
    expect(parseProgress('not json')).toEqual(emptyProgress());
    expect(parseProgress('null')).toEqual(emptyProgress());
    expect(parseProgress('{"completed":[]}')).toEqual(emptyProgress());
    expect(parseProgress('{"completed":{"a":1,"b":"x","c":null,"":"2"}}')).toEqual({
      version: 1,
      completed: { a: 1 },
      passed: {},
    });
    // Records written before course passes existed still load.
    expect(parseProgress('{"completed":{"a":1}}')).toEqual({ version: 1, completed: { a: 1 }, passed: {} });
    expect(parseProgress('{"completed":{"a":1},"passed":{"foundations":2,"bad":"x"}}')).toEqual({
      version: 1,
      completed: { a: 1 },
      passed: { foundations: 2 },
    });
    expect(readProgress(null)).toEqual(emptyProgress());
    expect(() => writeProgress(emptyProgress(), null)).not.toThrow();
  });

  it('records and clears a course pass without touching lesson completion', () => {
    const storage = memoryStorage();
    const completed = setLessonCompleted(emptyProgress(), 'a', true, 111);
    const passed = setCoursePassed(completed, 'foundations', true, 222);
    writeProgress(passed, storage);
    const loaded = readProgress(storage);
    expect(isCoursePassed(loaded, 'foundations')).toBe(true);
    expect(isLessonCompleted(loaded, 'a')).toBe(true);
    expect(loaded.passed.foundations).toBe(222);

    const cleared = setCoursePassed(loaded, 'foundations', false);
    expect(isCoursePassed(cleared, 'foundations')).toBe(false);
    expect(isLessonCompleted(cleared, 'a')).toBe(true);
  });

  it('summarises completion and remaining minutes per track', () => {
    const lessons = [
      makeLesson('a', { track: 'foundations', minutes: 8 }),
      makeLesson('b', { track: 'lineage', minutes: 12 }),
      makeLesson('c', { track: 'practice', minutes: 10 }),
    ];
    const progress = setLessonCompleted(setLessonCompleted(emptyProgress(), 'a', true), 'b', true);
    const summary = summarizeProgress(progress, lessons);
    expect(summary).toMatchObject({ completed: 2, total: 3, minutesDone: 20, minutesLeft: 10 });
    expect(summary.percent).toBeCloseTo(2 / 3, 10);
    expect(summary.byTrack.foundations).toEqual({ completed: 1, total: 1 });
    expect(summary.byTrack.practice).toEqual({ completed: 0, total: 1 });
    expect(summarizeProgress(emptyProgress(), []).percent).toBe(0);
  });
});

describe('mergeLessons', () => {
  it('keeps the localized order and appends a lesson missing from that locale', () => {
    const primary = [makeLesson('a', { title: 'A zh' }), makeLesson('c', { title: 'C zh' })];
    const fallback = [
      makeLesson('a', { title: 'A en' }),
      makeLesson('b', { title: 'B en' }),
      makeLesson('c', { title: 'C en' }),
    ];
    expect(mergeLessons(primary, fallback).map((lesson) => `${lesson.slug}:${lesson.title}`)).toEqual([
      'a:A zh',
      'c:C zh',
      'b:B en',
    ]);
  });

  it('does not duplicate a slug present in both lists', () => {
    const merged = mergeLessons([makeLesson('a')], [makeLesson('a')]);
    expect(merged).toHaveLength(1);
  });
});

describe('course order', () => {
  it('walks the course modules before any lesson outside a course', () => {
    const lessons = [makeLesson('b'), makeLesson('a'), makeLesson('x'), makeLesson('y')];
    const courses = [makeCourse('one', [['x']]), makeCourse('two', [['a', 'b']])];
    expect(orderLessonsByCourse(lessons, courses).map((lesson) => lesson.slug)).toEqual(['x', 'a', 'b', 'y']);
  });

  const sequence = lessonsFor('en');
  const courseOrder = COURSES.flatMap((course) => course.modules.flatMap((module) => module.lessonSlugs));

  it('uses the course order, not the curriculum array order', () => {
    expect(new Set(sequence.map((lesson) => lesson.slug)).size).toBe(sequence.length);
    expect(sequence.map((lesson) => lesson.slug).slice(0, courseOrder.length)).toEqual(courseOrder);
  });

  it('sends Next from a course’s last lesson to the next course’s first lesson', () => {
    COURSES.forEach((course, index) => {
      const slugs = course.modules.flatMap((module) => module.lessonSlugs);
      const last = slugs[slugs.length - 1];
      if (!last) throw new Error(`course ${course.id} has no lessons`);
      const nextCourse = COURSES[index + 1];
      const expected = nextCourse ? (nextCourse.modules[0]?.lessonSlugs[0] ?? null) : null;
      expect(lessonNeighbours(sequence, last).next?.slug ?? null).toBe(expected);
    });
  });
});

describe('prerequisite integrity', () => {
  const sequence = lessonsFor('en');
  const position = new Map(sequence.map((lesson, index) => [lesson.slug, index]));
  const graph = new Map(sequence.map((lesson) => [lesson.slug, lesson.prerequisites ?? []]));

  it('resolves every prerequisite to an existing, earlier lesson', () => {
    for (const lesson of sequence) {
      const current = position.get(lesson.slug);
      for (const slug of lesson.prerequisites ?? []) {
        expect(position.has(slug), `${lesson.slug} lists a missing prerequisite ${slug}`).toBe(true);
        const prerequisite = position.get(slug);
        if (current === undefined || prerequisite === undefined) continue;
        expect(prerequisite, `${lesson.slug} must come after its prerequisite ${slug}`).toBeLessThan(current);
      }
    }
  });

  it('has no prerequisite cycle', () => {
    const visiting = new Set<string>();
    const done = new Set<string>();
    const visit = (slug: string): void => {
      if (done.has(slug)) return;
      expect(visiting.has(slug), `prerequisite cycle at ${slug}`).toBe(false);
      visiting.add(slug);
      for (const prerequisite of graph.get(slug) ?? []) {
        if (graph.has(prerequisite)) visit(prerequisite);
      }
      visiting.delete(slug);
      done.add(slug);
    };
    for (const lesson of sequence) visit(lesson.slug);
  });
});
