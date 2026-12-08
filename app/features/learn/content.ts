/**
 * Typed access to `/content/*.json`. The JSON files are the single source of
 * truth for the Learn room; this module is the only place that reads them, so
 * the pages can rely on sorted, resolved lists and guard optional fields once.
 */

import coursesFile from '@content/courses.json';
import curriculumFile from '@content/curriculum.json';
import curriculumZhFile from '@content/curriculum.zh.json';
import familiesFile from '@content/families.json';
import familiesZhFile from '@content/families.zh.json';
import glossaryFile from '@content/glossary.json';
import glossaryZhFile from '@content/glossary.zh.json';
import type {
  Course,
  CoursesFile,
  EvolutionEra,
  FamiliesFile,
  GlossaryEntry,
  Lesson,
  ModelFamily,
} from '@/lib/content-types';
import type { Language } from '@/lib/i18n';
import { buildGlossaryLessonUsage, indexFamilies, mergeLessons, orderLessonsByCourse, sortFamilies } from '@/lib/learn';

const families = familiesFile as unknown as FamiliesFile;
const familiesZh = familiesZhFile as unknown as FamiliesFile;
const curriculum = curriculumFile as unknown as { lessons?: Lesson[] };
const curriculumZh = curriculumZhFile as unknown as { lessons?: Lesson[] };
const courses = coursesFile as unknown as CoursesFile;
const glossary = glossaryFile as unknown as { entries?: GlossaryEntry[] };
const glossaryZh = glossaryZhFile as unknown as { entries?: GlossaryEntry[] };

/** Oldest first; eras stay in the authored (chronological) order. */
export const FAMILIES: ModelFamily[] = sortFamilies(families.families ?? []);
export const FAMILIES_ZH: ModelFamily[] = sortFamilies(familiesZh.families ?? []);

export const ERAS: EvolutionEra[] = (families.eras ?? []).filter((era) => (era.familyIds ?? []).length > 0);
export const ERAS_ZH: EvolutionEra[] = (familiesZh.eras ?? []).filter((era) => (era.familyIds ?? []).length > 0);

export const LESSONS: Lesson[] = (curriculum.lessons ?? []).filter(
  (lesson) => typeof lesson.slug === 'string' && lesson.slug.trim().length > 0,
);

const LESSONS_ZH: Lesson[] = (curriculumZh.lessons ?? []).filter(
  (lesson) => typeof lesson.slug === 'string' && lesson.slug.trim().length > 0,
);

const EN_BY_SLUG = new Map(LESSONS.map((lesson) => [lesson.slug, lesson]));
const ZH_BY_SLUG = new Map(LESSONS_ZH.map((lesson) => [lesson.slug, lesson]));

export const COURSES: Course[] = courses.courses ?? [];

/**
 * The localized lessons in canonical course order. `curriculum.json` is not
 * stored in reading order, so navigation and numbering must not trust its
 * array order.
 */
export function lessonsFor(language: Language): Lesson[] {
  return orderLessonsByCourse(
    language === 'zh' ? mergeLessons(LESSONS_ZH, LESSONS) : mergeLessons(LESSONS, LESSONS_ZH),
    COURSES,
  );
}

export function lessonFor(slug: string, language: Language): Lesson | undefined {
  return (
    (language === 'zh' ? ZH_BY_SLUG.get(slug) : EN_BY_SLUG.get(slug)) ?? EN_BY_SLUG.get(slug) ?? ZH_BY_SLUG.get(slug)
  );
}

export function courseForLesson(slug: string): Course | undefined {
  return COURSES.find((course) => course.modules.some((module) => module.lessonSlugs.includes(slug)));
}

export function courseForId(id: string): Course | undefined {
  return COURSES.find((course) => course.id === id);
}

export const GLOSSARY: GlossaryEntry[] = (glossary.entries ?? []).filter(
  (entry) => typeof entry.term === 'string' && entry.term.trim().length > 0,
);
export const GLOSSARY_ZH: GlossaryEntry[] = (glossaryZh.entries ?? []).filter(
  (entry) => typeof entry.term === 'string' && entry.term.trim().length > 0,
);

const FAMILY_INDEX = indexFamilies(FAMILIES);
const FAMILY_INDEX_ZH = indexFamilies(FAMILIES_ZH);

export function familiesFor(language: Language): ModelFamily[] {
  return language === 'zh' ? FAMILIES_ZH : FAMILIES;
}

export function erasFor(language: Language): EvolutionEra[] {
  return language === 'zh' ? ERAS_ZH : ERAS;
}

export function glossaryFor(language: Language): GlossaryEntry[] {
  return language === 'zh' ? GLOSSARY_ZH : GLOSSARY;
}

const GLOSSARY_BY_ID = new Map(GLOSSARY.map((entry) => [entry.id, entry]));
const GLOSSARY_BY_ID_ZH = new Map(GLOSSARY_ZH.map((entry) => [entry.id, entry]));

/** Resolve a glossary id to the localized entry title; unknown ids pass through. */
export function glossaryLabelFor(id: string, language: Language): string {
  const entry =
    (language === 'zh' ? GLOSSARY_BY_ID_ZH.get(id) : GLOSSARY_BY_ID.get(id)) ??
    GLOSSARY_BY_ID.get(id) ??
    GLOSSARY_BY_ID_ZH.get(id);
  return entry?.term ?? id;
}

export function glossaryEntryFor(id: string, language: Language): GlossaryEntry | undefined {
  return (language === 'zh' ? GLOSSARY_BY_ID_ZH.get(id) : GLOSSARY_BY_ID.get(id)) ?? GLOSSARY_BY_ID.get(id);
}

const GLOSSARY_LESSON_USAGE = new Map<Language, Map<string, Lesson[]>>();

/**
 * The glossary-to-lesson index is built lazily once per locale and then cached,
 * so a card render never rescans the curriculum. Lessons are the localized
 * ones, which keeps their titles bilingual on the page.
 */
function glossaryUsageFor(language: Language): Map<string, Lesson[]> {
  const cached = GLOSSARY_LESSON_USAGE.get(language);
  if (cached) return cached;
  const built = buildGlossaryLessonUsage(lessonsFor(language), glossaryFor(language), 3);
  GLOSSARY_LESSON_USAGE.set(language, built);
  return built;
}

/** Up to `limit` localized lessons whose text mentions the entry or an alias. */
export function glossaryLessonsFor(entryId: string, language: Language, limit = 3): Lesson[] {
  return (glossaryUsageFor(language).get(entryId) ?? []).slice(0, Math.max(0, limit));
}

export function familyById(id: string, language: Language = 'en'): ModelFamily | undefined {
  return (language === 'zh' ? FAMILY_INDEX_ZH : FAMILY_INDEX).get(id) ?? FAMILY_INDEX.get(id);
}

export function familyName(id: string, language: Language = 'en'): string {
  return familyById(id, language)?.name ?? id;
}
