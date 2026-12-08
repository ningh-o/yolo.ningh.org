/**
 * Content model for the learning track. The JSON files under /content are the
 * single source of truth for both the timeline and the per-family pages.
 */

export type FamilyStatus = 'historic' | 'legacy' | 'supported' | 'latest';

/** Stable category order for navigation and for new entries. */
export const GLOSSARY_CATEGORY_ORDER = [
  'foundations',
  'architecture',
  'detection',
  'training',
  'evaluation',
  'data',
  'runtime',
  'tasks',
] as const;

export type GlossaryCategory = (typeof GLOSSARY_CATEGORY_ORDER)[number];

export interface ModelVariant {
  /** Short suffix used in tables, e.g. "n", "s", "m". */
  size: string;
  label: string;
  paramsM: number | null;
  gflops: number | null;
  /** COCO val2017 mAP@50-95, if published. */
  map5095: number | null;
  note?: string;
}

export interface ArchitectureBlock {
  id: string;
  label: string;
  kind: 'input' | 'stem' | 'backbone' | 'neck' | 'head' | 'output' | 'aux';
  detail: string;
}

export interface ModelFamily {
  id: string;
  name: string;
  year: number;
  month: string;
  authors: string;
  org: string;
  status: FamilyStatus;
  tagline: string;
  summary: string;
  paper?: { title: string; url: string };
  code?: string;
  license: string;
  /** Bullet-sized ideas that made this release matter. */
  highlights: string[];
  architecture: {
    input: string;
    backbone: string;
    neck: string;
    head: string;
    activation: string;
    normalization: string;
    anchors: string;
    /** How boxes are parameterised, kept structured so the chip cannot guess from prose. */
    anchorMode: 'anchor-based' | 'anchor-free';
    assignment: string;
    losses: string[];
    strides: number[];
    blocks: ArchitectureBlock[];
  };
  /** How this generation differs from its predecessor. */
  changes: string[];
  strengths: string[];
  limits: string[];
  legacy: string;
  variants: ModelVariant[];
  /** Reference links, rendered under the prose. */
  sources?: { label: string; url: string }[];
  /** Free-form caveat shown under the table. */
  metricsNote?: string;
}

export interface EvolutionEra {
  id: string;
  label: string;
  span: string;
  summary: string;
  familyIds: string[];
}

export interface GlossaryEntry {
  /** Stable anchor id, e.g. "normalised-coordinates". */
  id: string;
  term: string;
  expansion?: string;
  category: GlossaryCategory;
  /** Alternative spellings and abbreviations; searchable, never displayed as the title. */
  aliases: string[];
  body: string;
  /** Ids of other entries, not display terms. */
  related: string[];
}

export type LessonBlock =
  | { type: 'prose'; title?: string; body: string }
  | { type: 'callout'; tone: 'note' | 'warn' | 'tip'; title?: string; body: string }
  | { type: 'diagram'; family: string; caption?: string }
  | { type: 'timeline' }
  | { type: 'compare'; families: string[]; caption?: string }
  | { type: 'shapes'; caption?: string }
  | { type: 'nms'; caption?: string }
  | { type: 'assignment'; caption?: string }
  | { type: 'quiz'; question: string; options: string[]; answer: number; explain: string }
  | { type: 'code'; language: string; code: string; caption?: string }
  | { type: 'formula'; latex: string; caption?: string }
  | { type: 'exercise'; prompt: string; success: string; link?: string };

export interface Lesson {
  slug: string;
  track: 'foundations' | 'lineage' | 'practice';
  title: string;
  summary: string;
  minutes: number;
  level: 'intro' | 'core' | 'deep';
  /** What the learner can do after the lesson. */
  outcomes?: string[];
  /** Prerequisite lesson slugs, shown on the lesson page. */
  prerequisites?: string[];
  blocks: LessonBlock[];
}

export interface CourseModule {
  id: string;
  title: string;
  titleZh: string;
  lessonSlugs: string[];
}

export interface AssessmentQuestion {
  question: string;
  questionZh: string;
  options: string[];
  optionsZh: string[];
  answer: number;
  explain: string;
  explainZh: string;
}

export interface Course {
  id: string;
  title: string;
  titleZh: string;
  summary: string;
  summaryZh: string;
  level: 'beginner' | 'intermediate' | 'advanced';
  hours: number;
  outcomes: string[];
  outcomesZh: string[];
  modules: CourseModule[];
  finalAssessment: AssessmentQuestion[];
}

export interface Curriculum {
  lessons: Lesson[];
}

export interface CoursesFile {
  courses: Course[];
}

export interface GlossaryFile {
  entries: GlossaryEntry[];
}

export interface FamiliesFile {
  families: ModelFamily[];
  eras: EvolutionEra[];
}
