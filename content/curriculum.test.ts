import coursesJson from '@content/courses.json';
import curriculumJson from '@content/curriculum.json';
import curriculumZhJson from '@content/curriculum.zh.json';
import familiesJson from '@content/families.json';
import familiesZhJson from '@content/families.zh.json';
import glossaryJson from '@content/glossary.json';
import glossaryZhJson from '@content/glossary.zh.json';
import { describe, expect, it } from 'vitest';
import type { CoursesFile, Curriculum, GlossaryFile, Lesson, LessonBlock } from '@/lib/content-types';

/**
 * The canonical family vocabulary from docs/content.md. Lessons are validated
 * against this list rather than against families.json so the curriculum can be
 * checked while the family pages are still being filled in by another lane.
 */
const FAMILY_IDS = ['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9', 'v10', 'v11', 'v12', 'v13', 'v26'];

const TRACKS: Lesson['track'][] = ['foundations', 'lineage', 'practice'];
const LEVELS: Lesson['level'][] = ['intro', 'core', 'deep'];
const CALLOUT_TONES = ['note', 'warn', 'tip'];

// JSON imports widen every string to `string`, so the assertion is the only way
// to hand the file to the Lesson/Glossary types without duplicating the schema.
const curriculum = curriculumJson as unknown as Curriculum;
const glossary = glossaryJson as unknown as GlossaryFile;
const glossaryZh = glossaryZhJson as unknown as GlossaryFile;
const curriculumZh = curriculumZhJson as unknown as Curriculum;
const courses = (coursesJson as unknown as CoursesFile).courses;

const lessons = curriculum.lessons;
const entries = glossary.entries;
const entriesZh = glossaryZh.entries;
const families = (familiesJson as unknown as { families: { id: string; tagline: string; summary: string }[] }).families;
const familiesZh = (familiesZhJson as unknown as { families: { id: string; tagline: string; summary: string }[] })
  .families;

function familyRefs(block: LessonBlock): string[] {
  if (block.type === 'diagram') return [block.family];
  if (block.type === 'compare') return block.families;
  return [];
}

/** Routes the Learn feature can render, plus the top-level site routes. */
const SITE_ROUTES = new Set(['/', '/learn', '/playground', '/zoo', '/compare', '/timeline', '/glossary', '/about']);

function resolvesLink(link: string, slugs: Set<string>): boolean {
  const path = link.split('#')[0] ?? '';
  if (SITE_ROUTES.has(path)) return true;
  return path.startsWith('/learn/') && slugs.has(path.slice('/learn/'.length));
}

/** A prose body is a sequence of paragraphs separated by blank lines. */
function paragraphCount(body: string): number {
  return body.split('\n\n').filter((part) => part.trim().length > 0).length;
}

/**
 * Blocks that genuinely need a different paragraph count in Chinese. Empty:
 * both locales are expected to carry the same argument paragraph by paragraph.
 * Add an entry here only with a one-line reason.
 */
const PARAGRAPH_PARITY_ALLOWLIST = new Set<string>();

const CJK = /[一-鿿]/;

/**
 * Prose fields of a lesson block. Identifiers that must stay identical across
 * locales (LaTeX, code, links, diagram ids) are compared separately.
 */
function proseFields(block: LessonBlock): Array<{ path: string; value: string | undefined }> {
  switch (block.type) {
    case 'prose':
      return [
        { path: 'title', value: block.title },
        { path: 'body', value: block.body },
      ];
    case 'callout':
      return [
        { path: 'title', value: block.title },
        { path: 'body', value: block.body },
      ];
    case 'quiz':
      return [
        { path: 'question', value: block.question },
        { path: 'explain', value: block.explain },
        ...block.options.map((option, index) => ({ path: `options[${index}]`, value: option })),
      ];
    case 'exercise':
      return [
        { path: 'prompt', value: block.prompt },
        { path: 'success', value: block.success },
      ];
    case 'code':
    case 'formula':
    case 'diagram':
    case 'compare':
    case 'shapes':
    case 'nms':
    case 'assignment':
      return [{ path: 'caption', value: block.caption }];
    case 'timeline':
      return [];
  }
}

/**
 * Prose that must be Chinese in the Chinese build.
 *
 * A value that carries a few letters but no Chinese text is an English string
 * pasted into the Chinese file. Numbers ("400"), unit strings and shared
 * technical identifiers are exempt because they are the same in both locales.
 */
function expectChineseProse(value: string | undefined, where: string): void {
  expect(typeof value, `${where} is missing`).toBe('string');
  const text = value ?? '';
  expect(text.trim().length, `${where} is empty`).toBeGreaterThan(0);
  if ((text.match(/[A-Za-z]/g) ?? []).length >= 4) {
    expect(text, `${where} is not Chinese: "${text.slice(0, 60)}"`).toMatch(/[\u4e00-\u9fff]/);
  }
}

describe('curriculum', () => {
  it('ships a complete course-sized curriculum with unique slugs', () => {
    expect(lessons.length).toBeGreaterThanOrEqual(30);
    expect(lessons.length).toBeLessThanOrEqual(40);
    const slugs = lessons.map((lesson) => lesson.slug);
    expect(new Set(slugs).size).toBe(slugs.length);
    for (const slug of slugs) {
      expect(slug).toMatch(/^[a-z0-9]+(?:-[a-z0-9]+)*$/);
    }
  });

  it('describes every lesson with a title, summary, track, level and duration', () => {
    for (const lesson of lessons) {
      expect(lesson.title.trim().length).toBeGreaterThan(0);
      expect(lesson.summary.trim().length).toBeGreaterThan(20);
      expect(TRACKS).toContain(lesson.track);
      expect(LEVELS).toContain(lesson.level);
      expect(Number.isInteger(lesson.minutes)).toBe(true);
      expect(lesson.minutes).toBeGreaterThanOrEqual(7);
      expect(lesson.minutes).toBeLessThanOrEqual(16);
      expect(lesson.blocks.length).toBeGreaterThanOrEqual(4);
    }
  });

  it('keeps every English lesson at textbook depth, not stub depth', () => {
    for (const lesson of lessons) {
      const prose = lesson.blocks
        .filter((block) => block.type === 'prose')
        .map((block) => block.body)
        .join('');
      expect(prose.length, `${lesson.slug} English prose is a stub`).toBeGreaterThan(1800);
      const proseBlocks = lesson.blocks.filter((block) => block.type === 'prose' || block.type === 'callout').length;
      expect(proseBlocks, `${lesson.slug} has fewer than three prose-style blocks`).toBeGreaterThanOrEqual(3);
    }
  });

  it('covers all three tracks and every family in the lineage', () => {
    for (const track of TRACKS) {
      expect(lessons.some((lesson) => lesson.track === track)).toBe(true);
    }
    const covered = new Set(lessons.flatMap((lesson) => lesson.blocks.flatMap(familyRefs)));
    for (const family of FAMILY_IDS) {
      expect(covered, `no diagram or compare block references ${family}`).toContain(family);
    }
  });

  it('references only known families and compares at least two of them', () => {
    for (const lesson of lessons) {
      for (const block of lesson.blocks) {
        for (const family of familyRefs(block)) {
          expect(FAMILY_IDS, `${lesson.slug} references unknown family ${family}`).toContain(family);
        }
        if (block.type === 'compare') {
          expect(block.families.length).toBeGreaterThanOrEqual(2);
          expect(new Set(block.families).size).toBe(block.families.length);
        }
      }
    }
  });

  it('keeps every quiz answer index valid and every option distinct', () => {
    for (const lesson of lessons) {
      for (const block of lesson.blocks) {
        if (block.type !== 'quiz') continue;
        expect(block.question.trim().length).toBeGreaterThan(0);
        expect(block.options.length).toBeGreaterThanOrEqual(2);
        expect(new Set(block.options).size).toBe(block.options.length);
        expect(Number.isInteger(block.answer)).toBe(true);
        expect(block.answer).toBeGreaterThanOrEqual(0);
        expect(block.answer).toBeLessThan(block.options.length);
        expect(block.explain.trim().length).toBeGreaterThan(0);
      }
    }
  });

  it('gives every block the payload its renderer needs', () => {
    for (const lesson of lessons) {
      for (const block of lesson.blocks) {
        switch (block.type) {
          case 'prose':
            expect(block.body.trim().length).toBeGreaterThan(80);
            break;
          case 'callout':
            expect(CALLOUT_TONES).toContain(block.tone);
            expect(block.body.trim().length).toBeGreaterThan(20);
            break;
          case 'code':
            expect(block.language.trim().length).toBeGreaterThan(0);
            expect(block.code.trim().length).toBeGreaterThan(0);
            expect(block.code).not.toMatch(/\bTODO\b/);
            break;
          case 'formula':
            expect(block.latex.trim().length).toBeGreaterThan(0);
            break;
          case 'exercise':
            expect(block.prompt.trim().length).toBeGreaterThan(20);
            expect(block.success.trim().length).toBeGreaterThan(10);
            break;
          case 'diagram':
          case 'compare':
          case 'quiz':
          case 'timeline':
          case 'shapes':
          case 'nms':
          case 'assignment':
            break;
          default: {
            const unreachable: never = block;
            throw new Error(`${lesson.slug} has an unknown block type: ${JSON.stringify(unreachable)}`);
          }
        }
      }
    }
  });

  it('mentions the runnable presets in the practice track', () => {
    const practice = lessons.filter((lesson) => lesson.track === 'practice');
    const text = practice.flatMap((lesson) => lesson.blocks.map((block) => JSON.stringify(block))).join('\n');
    for (const preset of ['yolov5nu', 'yolov8n', 'yolo11n', 'yolo26n']) {
      expect(text, `practice lessons never mention the ${preset} preset`).toContain(preset);
    }
  });

  it('keeps every prerequisite real, ordered and acyclic', () => {
    const known = new Set(lessons.map((lesson) => lesson.slug));
    const bySlug = new Map(lessons.map((lesson) => [lesson.slug, lesson]));
    const courseOrder = courses.flatMap((course) => course.modules.flatMap((module) => module.lessonSlugs));
    expect(new Set(courseOrder).size, 'a course references the same lesson twice').toBe(courseOrder.length);
    const position = new Map(courseOrder.map((slug, index) => [slug, index]));

    for (const lesson of lessons) {
      const lessonPosition = position.get(lesson.slug);
      expect(lessonPosition, `${lesson.slug} is not referenced by any course`).toBeTypeOf('number');
      for (const prerequisite of lesson.prerequisites ?? []) {
        expect(known, `${lesson.slug} lists unknown prerequisite ${prerequisite}`).toContain(prerequisite);
        const prerequisitePosition = position.get(prerequisite);
        if (lessonPosition === undefined || prerequisitePosition === undefined) {
          throw new Error(`${lesson.slug} or its prerequisite ${prerequisite} is missing from the course order`);
        }
        expect(
          prerequisitePosition,
          `${lesson.slug} requires ${prerequisite}, which comes later in the course sequence`,
        ).toBeLessThan(lessonPosition);
      }
    }

    // The ordering check above implies acyclicity, but make the invariant
    // explicit so a future course reshuffle cannot hide a cycle.
    const visiting = new Set<string>();
    const done = new Set<string>();
    const visit = (slug: string): void => {
      if (done.has(slug)) return;
      expect(visiting.has(slug), `prerequisite cycle through ${slug}`).toBe(false);
      visiting.add(slug);
      for (const prerequisite of bySlug.get(slug)?.prerequisites ?? []) visit(prerequisite);
      visiting.delete(slug);
      done.add(slug);
    };
    for (const lesson of lessons) visit(lesson.slug);
  });

  it('keeps English learner copy free of Chinese', () => {
    for (const lesson of lessons) {
      expect(lesson.title, `${lesson.slug} title is not English`).not.toMatch(CJK);
      expect(lesson.summary, `${lesson.slug} summary is not English`).not.toMatch(CJK);
      for (const outcome of lesson.outcomes ?? []) {
        expect(outcome, `${lesson.slug} outcome is not English`).not.toMatch(CJK);
      }
      lesson.blocks.forEach((block, index) => {
        for (const field of proseFields(block)) {
          if (field.value === undefined) continue;
          expect(field.value, `${lesson.slug} block ${index} ${field.path} is not English`).not.toMatch(CJK);
        }
      });
    }
  });

  it('points every exercise at a route or lesson that exists', () => {
    const slugs = new Set(lessons.map((lesson) => lesson.slug));
    for (const lesson of lessons) {
      for (const block of lesson.blocks) {
        if (block.type !== 'exercise' || block.link === undefined) continue;
        expect(resolvesLink(block.link, slugs), `${lesson.slug} links to missing ${block.link}`).toBe(true);
      }
    }
  });

  it('keeps prose and callouts at the same paragraph count in both locales', () => {
    const zhBySlug = new Map(curriculumZh.lessons.map((lesson) => [lesson.slug, lesson]));
    for (const lesson of lessons) {
      const translated = zhBySlug.get(lesson.slug);
      expect(translated, `${lesson.slug} has no Chinese source`).toBeTruthy();
      lesson.blocks.forEach((block, index) => {
        if (block.type !== 'prose' && block.type !== 'callout') return;
        if (PARAGRAPH_PARITY_ALLOWLIST.has(`${lesson.slug}:${index}`)) return;
        const zhBlock = translated?.blocks[index];
        if (zhBlock?.type !== block.type) return;
        expect(
          paragraphCount(zhBlock.body),
          `${lesson.slug} block ${index} has a different paragraph count in Chinese`,
        ).toBe(paragraphCount(block.body));
      });
    }
  });
});

describe('glossary', () => {
  it('holds 131 entries with unique terms', () => {
    expect(entries.length).toBe(131);
    expect(entriesZh).toHaveLength(131);
    const terms = entries.map((entry) => entry.term.trim().toLowerCase());
    expect(new Set(terms).size).toBe(terms.length);
  });

  it('writes a body for every entry and keeps expansions optional but non-empty', () => {
    for (const entry of entries) {
      expect(entry.term.trim().length).toBeGreaterThan(0);
      expect(entry.body.trim().length).toBeGreaterThan(40);
      expect(entry.body).not.toMatch(/\bTODO\b/);
      if (entry.expansion !== undefined) {
        expect(entry.expansion.trim().length).toBeGreaterThan(0);
      }
    }
  });

  it('links every related id back to an existing entry', () => {
    const ids = new Set(entries.map((entry) => entry.id));
    for (const entry of entries) {
      const related = entry.related;
      expect(new Set(related).size, `${entry.term} repeats a related id`).toBe(related.length);
      for (const id of related) {
        expect(ids.has(id), `${entry.term} links unknown id ${id}`).toBe(true);
        expect(id).not.toBe(entry.id);
      }
    }
  });
  it('has a Chinese counterpart for every lesson with the same full structure', () => {
    const englishSlugs = new Set(lessons.map((lesson) => lesson.slug));
    const chineseSlugs = new Set(curriculumZh.lessons.map((lesson) => lesson.slug));
    expect([...englishSlugs].sort()).toEqual([...chineseSlugs].sort());
    const englishBySlug = new Map(lessons.map((lesson) => [lesson.slug, lesson]));
    for (const lesson of curriculumZh.lessons) {
      const source = englishBySlug.get(lesson.slug);
      expect(source, `${lesson.slug} has no English source`).toBeTruthy();
      expect(lesson.title.trim().length).toBeGreaterThan(0);
      expect(lesson.summary.trim().length).toBeGreaterThan(10);
      expect(lesson.title, `${lesson.slug} Chinese title`).toMatch(/[一-鿿]/);
      expect(lesson.summary, `${lesson.slug} Chinese summary`).toMatch(/[一-鿿]/);
      expect(lesson.blocks.length).toBe(source!.blocks.length);
      expect(lesson.blocks.map((block) => block.type)).toEqual(source!.blocks.map((block) => block.type));
      const prose = lesson.blocks
        .filter((block) => block.type === 'prose')
        .map((block) => block.body)
        .join('');
      expect(prose.length, `${lesson.slug} Chinese prose is too thin`).toBeGreaterThan(800);
      expect(prose).toMatch(/[\u4e00-\u9fff]/);
      const sourceProse = source!.blocks
        .filter((block) => block.type === 'prose')
        .map((block) => block.body)
        .join('');
      // Chinese is denser per character than English, so a faithful mirror of
      // the same paragraphs is naturally shorter. Paragraph parity catches a
      // dropped or added paragraph; this floor, with the 800-character minimum
      // above, catches a grossly thinned translation. Neither proves numeric or
      // caveat fidelity — a reviewer still has to compare the claims. A cheap
      // number-token parity check was considered and skipped: prose writes
      // numbers as words and formats them differently (1,000 versus 1000), so
      // it would false-positive on correct translations.
      expect(prose.length, `${lesson.slug} Chinese prose is far shorter than the English`).toBeGreaterThan(
        sourceProse.length * 0.28,
      );
      const quiz = lesson.blocks.find((block) => block.type === 'quiz');
      expect(quiz, `${lesson.slug} has no Chinese quiz`).toBeTruthy();
      expect(lesson.outcomes?.length ?? 0).toBe(source!.outcomes?.length ?? 0);
      for (const [index, outcome] of (lesson.outcomes ?? []).entries()) {
        expectChineseProse(outcome, `${lesson.slug} outcome ${index}`);
      }

      // Every block, field by field: prose has to be Chinese, and the fields
      // that are locale-independent have to match the English source exactly.
      // Without this, an English sentence dropped into a callout, a quiz option
      // or a caption still passes the block-shape check.
      lesson.blocks.forEach((zhBlock, index) => {
        const enBlock = source!.blocks[index]!;
        const where = `${lesson.slug} block ${index} (${enBlock.type})`;
        const enProse = proseFields(enBlock);
        const zhProse = proseFields(zhBlock);
        expect(
          zhProse.map((field) => field.path),
          `${where} field list`,
        ).toEqual(enProse.map((field) => field.path));
        enProse.forEach((field, fieldIndex) => {
          if (field.value === undefined) return;
          expectChineseProse(zhProse[fieldIndex]?.value, `${where} ${field.path}`);
        });
        switch (enBlock.type) {
          case 'quiz': {
            const zhQuiz = zhBlock as typeof enBlock;
            expect(zhQuiz.answer, `${where} answer index`).toBe(enBlock.answer);
            expect(zhQuiz.options.length, `${where} option count`).toBe(enBlock.options.length);
            break;
          }
          case 'code': {
            const zhCode = zhBlock as typeof enBlock;
            expect(zhCode.code, `${where} code`).toBe(enBlock.code);
            expect(zhCode.language, `${where} language`).toBe(enBlock.language);
            break;
          }
          case 'formula': {
            const zhFormula = zhBlock as typeof enBlock;
            expect(zhFormula.latex, `${where} latex`).toBe(enBlock.latex);
            break;
          }
          case 'exercise': {
            const zhExercise = zhBlock as typeof enBlock;
            expect(zhExercise.link, `${where} link`).toBe(enBlock.link);
            break;
          }
          case 'diagram': {
            const zhDiagram = zhBlock as typeof enBlock;
            expect(zhDiagram.family, `${where} diagram family`).toBe(enBlock.family);
            break;
          }
          case 'compare': {
            const zhCompare = zhBlock as typeof enBlock;
            expect(zhCompare.families, `${where} compare families`).toEqual(enBlock.families);
            break;
          }
          default:
            break;
        }
      });
      expect(lesson.track, `${lesson.slug} track`).toBe(source!.track);
      expect(lesson.level, `${lesson.slug} level`).toBe(source!.level);
      expect(lesson.minutes, `${lesson.slug} minutes`).toBe(source!.minutes);
      expect(lesson.prerequisites ?? [], `${lesson.slug} prerequisites`).toEqual(source!.prerequisites ?? []);
    }
  });

  it('keeps the Chinese family and glossary data structurally aligned', () => {
    expect(familiesZh.map((family) => family.id)).toEqual(families.map((family) => family.id));
    for (const family of familiesZh) expect(family.summary).toMatch(/[\u4e00-\u9fff]/);
    expect(entriesZh.map((entry) => entry.related ?? [])).toEqual(entries.map((entry) => entry.related ?? []));
    const hasCjk = (value: string) => /[\u4e00-\u9fff]/.test(value);
    // Proper nouns such as "LiteRT / WebGPU" stay in Latin script; a pasted
    // English phrase like "Intersection over Union" is caught by the word rule.
    const looksLocalized = (value: string) =>
      hasCjk(value) ||
      value
        .split(/[^A-Za-z0-9]+/)
        .filter(Boolean)
        .every((word) => word.length <= 4 || /[A-Z]/.test(word.slice(1)));
    for (const entry of entriesZh) {
      expect(entry.term.trim().length, `Chinese glossary term for ${entry.related?.[0] ?? 'entry'}`).toBeGreaterThan(0);
      expect(looksLocalized(entry.term), `Chinese glossary term ${entry.term}`).toBe(true);
      expect(entry.body).toMatch(/[\u4e00-\u9fff]/);
      if (entry.expansion !== undefined) {
        expect(entry.expansion.trim().length).toBeGreaterThan(0);
        expect(looksLocalized(entry.expansion), `Chinese glossary expansion for ${entry.term}`).toBe(true);
      }
    }
    const erasZh = (familiesZhJson as unknown as { eras: { label: string }[] }).eras;
    expect(erasZh.length).toBeGreaterThan(0);
    for (const era of erasZh) expect(era.label).toMatch(/[\u4e00-\u9fff]/);
  });

  it('writes Chinese prose for every family field that the pages render', () => {
    type FamilyProse = {
      id: string;
      tagline: string;
      summary: string;
      highlights: string[];
      changes: string[];
      strengths: string[];
      limits: string[];
      legacy: string;
      metricsNote?: string;
      architecture: {
        input: string;
        backbone: string;
        neck: string;
        head: string;
        anchors: string;
        losses: string[];
        blocks: { detail: string }[];
      };
      variants: { note?: string }[];
    };
    const source = (familiesJson as unknown as { families: FamilyProse[] }).families;
    const chinese = (familiesZhJson as unknown as { families: FamilyProse[] }).families;
    expect(chinese.map((family) => family.id)).toEqual(source.map((family) => family.id));
    source.forEach((family, index) => {
      const translated = chinese[index]!;
      const where = `family ${family.id}`;
      const list = (en: string[], zh: string[], field: string): void => {
        expect(zh.length, `${where} ${field} length`).toBe(en.length);
        en.forEach((_entry, item) => {
          expectChineseProse(zh[item], `${where} ${field}[${item}]`);
        });
      };
      expectChineseProse(translated.tagline, `${where} tagline`);
      expectChineseProse(translated.summary, `${where} summary`);
      expectChineseProse(translated.legacy, `${where} legacy`);
      if (family.metricsNote !== undefined) expectChineseProse(translated.metricsNote, `${where} metricsNote`);
      list(family.highlights, translated.highlights, 'highlights');
      list(family.changes, translated.changes, 'changes');
      list(family.strengths, translated.strengths, 'strengths');
      list(family.limits, translated.limits, 'limits');
      list(family.architecture.losses, translated.architecture.losses, 'losses');
      // Activation, normalization and assignment stay technical identifiers in
      // both locales, so they are compared for presence rather than translated.
      for (const field of ['input', 'backbone', 'neck', 'head', 'anchors'] as const) {
        expectChineseProse(translated.architecture[field], `${where} architecture.${field}`);
      }
      expect(translated.architecture.blocks.map((entry) => entry.detail.length)).not.toContain(0);
      family.architecture.blocks.forEach((_entry, item) => {
        expectChineseProse(translated.architecture.blocks[item]?.detail, `${where} block[${item}] detail`);
      });
      expect(translated.variants.length, `${where} variant count`).toBe(family.variants.length);
      family.variants.forEach((variant, item) => {
        if (variant.note === undefined) return;
        expectChineseProse(translated.variants[item]?.note, `${where} variant[${item}] note`);
      });
    });
  });

  it('translates every course page and assessment, not just the titles', () => {
    for (const course of courses) {
      expectChineseProse(course.titleZh, `course ${course.id} titleZh`);
      expectChineseProse(course.summaryZh, `course ${course.id} summaryZh`);
      expect(course.outcomesZh.length, `course ${course.id} outcomesZh`).toBe(course.outcomes.length);
      course.outcomesZh.forEach((outcome, index) => {
        expectChineseProse(outcome, `course ${course.id} outcomesZh[${index}]`);
      });
      for (const module of course.modules) {
        expectChineseProse(module.titleZh, `course ${module.id} module ${module.id} titleZh`);
      }
      for (const [index, question] of course.finalAssessment.entries()) {
        expectChineseProse(question.questionZh, `course ${course.id} question ${index} questionZh`);
        expectChineseProse(question.explainZh, `course ${course.id} question ${index} explainZh`);
        expect(question.optionsZh.length, `course ${course.id} question ${index} optionsZh`).toBe(
          question.options.length,
        );
        question.optionsZh.forEach((option, optionIndex) => {
          expectChineseProse(option, `course ${course.id} question ${index} optionsZh[${optionIndex}]`);
        });
      }
    }
  });

  it('defines five courses whose lesson references resolve exactly once', () => {
    expect(courses).toHaveLength(5);
    const referenced: string[] = [];
    for (const course of courses) {
      expect(course.modules.length).toBeGreaterThanOrEqual(2);
      expect(course.finalAssessment.length).toBeGreaterThanOrEqual(2);
      for (const module of course.modules) {
        expect(module.lessonSlugs.length).toBeGreaterThanOrEqual(1);
        referenced.push(...module.lessonSlugs);
      }
      for (const question of course.finalAssessment) {
        expect(question.options).toHaveLength(question.optionsZh.length);
        expect(question.answer).toBeGreaterThanOrEqual(0);
        expect(question.answer).toBeLessThan(question.options.length);
      }
    }
    expect(new Set(referenced).size).toBe(referenced.length);
    const known = new Set(lessons.map((lesson) => lesson.slug));
    for (const slug of referenced) expect(known).toContain(slug);
    expect(referenced.length).toBe(lessons.length);
  });
});
