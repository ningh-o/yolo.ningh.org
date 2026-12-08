/**
 * Pure helpers behind the Learn room: a Markdown-lite parser, feature-map
 * arithmetic, greedy NMS, side-by-side family diffs and localStorage progress.
 *
 * Nothing here touches React, the DOM or IndexedDB, so every rule that shapes
 * what a lesson shows can be unit tested directly.
 */

import {
  type Course,
  GLOSSARY_CATEGORY_ORDER,
  type GlossaryCategory,
  type GlossaryEntry,
  type Lesson,
  type LessonBlock,
  type ModelFamily,
  type ModelVariant,
} from '@/lib/content-types';
import { formatNumber } from '@/lib/format';
import type { Language } from '@/lib/i18n';
import { iou, type Rect } from '@/lib/vision';

/* ------------------------------------------------------------------ */
/* Markdown-lite                                                       */
/* ------------------------------------------------------------------ */

export type InlineSpan =
  | { kind: 'text'; text: string }
  | { kind: 'strong'; text: string }
  | { kind: 'code'; text: string };

export type MarkdownBlock =
  | { kind: 'heading'; level: 2 | 3; spans: InlineSpan[] }
  | { kind: 'paragraph'; spans: InlineSpan[] }
  | { kind: 'list'; items: InlineSpan[][] };

/** Split a source line into bold / code / plain runs. HTML is never interpreted. */
export function parseInline(source: string): InlineSpan[] {
  const spans: InlineSpan[] = [];
  let plain = '';
  let index = 0;

  const flush = () => {
    if (plain) {
      spans.push({ kind: 'text', text: plain });
      plain = '';
    }
  };

  while (index < source.length) {
    if (source.startsWith('**', index)) {
      const end = source.indexOf('**', index + 2);
      if (end > index + 2) {
        flush();
        spans.push({ kind: 'strong', text: source.slice(index + 2, end) });
        index = end + 2;
        continue;
      }
    }
    if (source[index] === '`') {
      const end = source.indexOf('`', index + 1);
      if (end > index + 1) {
        flush();
        spans.push({ kind: 'code', text: source.slice(index + 1, end) });
        index = end + 1;
        continue;
      }
    }
    plain += source[index];
    index += 1;
  }

  flush();
  return spans;
}

const BULLET = /^\s{0,3}[-*]\s+(.*)$/;

/**
 * Parse the lesson prose dialect: `##`/`###` headings, `-` lists, blank-line
 * paragraphs and inline `**bold**` / `` `code` ``. Everything else is literal
 * text, so a stray `<b>` renders as characters instead of markup.
 */
export function parseMarkdown(source: string): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = [];
  const lines = source.replace(/\r\n/g, '\n').split('\n');
  let paragraph: string[] = [];
  let bullets: string[] = [];

  const flushParagraph = () => {
    if (paragraph.length > 0) {
      blocks.push({ kind: 'paragraph', spans: parseInline(paragraph.join(' ')) });
      paragraph = [];
    }
  };
  const flushBullets = () => {
    if (bullets.length > 0) {
      blocks.push({ kind: 'list', items: bullets.map((item) => parseInline(item)) });
      bullets = [];
    }
  };
  const flushAll = () => {
    flushParagraph();
    flushBullets();
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushAll();
      continue;
    }
    if (trimmed.startsWith('### ')) {
      flushAll();
      blocks.push({ kind: 'heading', level: 3, spans: parseInline(trimmed.slice(4)) });
      continue;
    }
    if (trimmed.startsWith('## ')) {
      flushAll();
      blocks.push({ kind: 'heading', level: 2, spans: parseInline(trimmed.slice(3)) });
      continue;
    }
    const bullet = BULLET.exec(trimmed);
    if (bullet?.[1]) {
      flushParagraph();
      bullets.push(bullet[1]);
      continue;
    }
    flushBullets();
    paragraph.push(trimmed);
  }

  flushAll();
  return blocks;
}

/* ------------------------------------------------------------------ */
/* Feature-map arithmetic                                              */
/* ------------------------------------------------------------------ */

export const DEFAULT_STRIDES = [8, 16, 32];

export interface FeatureLevel {
  stride: number;
  /** Cells per side, i.e. input / stride rounded up. */
  size: number;
  /** Total grid cells at this level. */
  cells: number;
}

/** Drop duplicate / non-positive strides and fall back to the familiar 8/16/32. */
export function sanitizeStrides(strides: number[] | undefined): number[] {
  const cleaned = (strides ?? []).filter((stride) => Number.isInteger(stride) && stride > 0);
  const unique = Array.from(new Set(cleaned)).sort((a, b) => a - b);
  return unique.length > 0 ? unique : [...DEFAULT_STRIDES];
}

/** Round an input size into the range a browser model can actually accept. */
export function clampInputSize(value: number, min = 64, max = 2048): number {
  if (!Number.isFinite(value)) return 640;
  return Math.min(max, Math.max(min, Math.round(value)));
}

/**
 * Feature-map side length. YOLO convolutions pad by `stride / 2`, so the map is
 * `ceil(input / stride)` rather than a floor division.
 */
export function featureMapSize(input: number, stride: number): number {
  if (!Number.isFinite(input) || !Number.isFinite(stride) || stride <= 0 || input <= 0) return 0;
  return Math.max(1, Math.ceil(input / stride));
}

export function shapeLevels(input: number, strides: number[] | undefined): FeatureLevel[] {
  const size = clampInputSize(input);
  return sanitizeStrides(strides).map((stride) => {
    const cells = featureMapSize(size, stride);
    return { stride, size: cells, cells: cells * cells };
  });
}

export function totalCells(levels: FeatureLevel[]): number {
  return levels.reduce((sum, level) => sum + level.cells, 0);
}

/* ------------------------------------------------------------------ */
/* NMS                                                                 */
/* ------------------------------------------------------------------ */

export interface CandidateBox {
  id: string;
  /** Class index; suppression is class-wise unless configured otherwise. */
  cls: number;
  label: string;
  score: number;
  /** Normalised rectangle in 0..1 image space. */
  rect: Rect;
}

export interface SuppressionEvent {
  keptId: string;
  suppressedId: string;
  iou: number;
}

export interface NmsResult {
  kept: CandidateBox[];
  suppressed: CandidateBox[];
  events: SuppressionEvent[];
}

export function iouMatrix(boxes: CandidateBox[]): number[][] {
  return boxes.map((a) => boxes.map((b) => (a.id === b.id ? 1 : iou(a.rect, b.rect))));
}

/**
 * Greedy non-maximum suppression: walk candidates by descending score and drop
 * anything overlapping an already kept box of the same class. Matches the
 * class-wise rule used by the inference decoder in `lib/vision.ts`.
 */
export function greedySuppress(boxes: CandidateBox[], threshold: number, classAware = true): NmsResult {
  const limit = Math.min(1, Math.max(0, Number.isFinite(threshold) ? threshold : 0.45));
  const ordered = [...boxes].sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
  const keptIds: string[] = [];
  const suppressedIds = new Set<string>();
  const events: SuppressionEvent[] = [];

  for (const candidate of ordered) {
    if (suppressedIds.has(candidate.id)) continue;
    for (const other of ordered) {
      if (other.id === candidate.id || suppressedIds.has(other.id) || keptIds.includes(other.id)) continue;
      if (other.score > candidate.score) continue;
      if (classAware && other.cls !== candidate.cls) continue;
      const overlap = iou(candidate.rect, other.rect);
      if (overlap >= limit) {
        suppressedIds.add(other.id);
        events.push({ keptId: candidate.id, suppressedId: other.id, iou: overlap });
      }
    }
    keptIds.push(candidate.id);
  }

  const byId = new Map(ordered.map((box) => [box.id, box]));
  const kept = keptIds
    .map((id) => byId.get(id))
    .filter((box): box is CandidateBox => box !== undefined)
    .sort((a, b) => b.score - a.score);
  const suppressed = ordered.filter((box) => suppressedIds.has(box.id));

  return { kept, suppressed, events };
}

/* ------------------------------------------------------------------ */
/* Families, eras and side-by-side diffs                               */
/* ------------------------------------------------------------------ */

const MONTHS = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
];

export function monthIndex(month: string | undefined): number {
  if (!month) return 12;
  const match = MONTHS.findIndex((name) => name.toLowerCase() === month.trim().toLowerCase());
  return match >= 0 ? match : 12;
}

/** Oldest first; ties fall back to month then id so the timeline is stable. */
export function sortFamilies(families: ModelFamily[]): ModelFamily[] {
  return [...families].sort(
    (a, b) => a.year - b.year || monthIndex(a.month) - monthIndex(b.month) || a.id.localeCompare(b.id),
  );
}

export function indexFamilies(families: ModelFamily[]): Map<string, ModelFamily> {
  return new Map(families.map((family) => [family.id, family]));
}

/** Resolve content ids, skipping references the current content build does not contain. */
export function resolveFamilies(families: ModelFamily[], ids: string[]): ModelFamily[] {
  const byId = indexFamilies(families);
  return ids.map((id) => byId.get(id)).filter((family): family is ModelFamily => family !== undefined);
}

/**
 * Map a hand-typed family token onto a catalogue id: `yolo11`, `yolov11`,
 * `v11` and `11` all resolve to `v11`. Unknown shapes are returned trimmed so
 * the caller can report them as dropped.
 */
export function familyIdAlias(token: string): string {
  const cleaned = token
    .trim()
    .toLowerCase()
    .replace(/^yolo[-_ ]?/, '');
  const numeric = /^v?(\d+)$/.exec(cleaned);
  return numeric?.[1] ? `v${Number(numeric[1])}` : token.trim();
}

export interface FamilySelection {
  selection: string[];
  /** Raw tokens that named no available family, for a one-line notice. */
  dropped: string[];
}

/** Keep a `?families=v5,yolo11` selection valid, reporting tokens it had to drop. */
export function parseFamilySelectionReport(
  raw: string | null | undefined,
  families: ModelFamily[],
  max = 4,
): FamilySelection {
  if (!raw) return { selection: [], dropped: [] };
  const available = new Set(families.map((family) => family.id));
  const seen = new Set<string>();
  const selection: string[] = [];
  const dropped: string[] = [];
  for (const token of raw.split(',')) {
    const trimmed = token.trim();
    if (!trimmed) continue;
    const id = familyIdAlias(trimmed);
    if (!available.has(id)) {
      dropped.push(trimmed);
      continue;
    }
    if (seen.has(id) || selection.length >= max) continue;
    seen.add(id);
    selection.push(id);
  }
  return { selection, dropped };
}

/** Keep a `?families=v5,v8` selection valid for the loaded content. */
export function parseFamilySelection(raw: string | null | undefined, families: ModelFamily[], max = 4): string[] {
  return parseFamilySelectionReport(raw, families, max).selection;
}

export type CompareGroup = 'identity' | 'architecture' | 'metrics';

export interface CompareRow {
  id: string;
  label: string;
  group: CompareGroup;
  /** One entry per compared family; `null` means "not published". */
  values: (string | null)[];
  /** True when at least one family differs from another. */
  differs: boolean;
  /** Per-cell highlight flags; all false when the row is identical. */
  flags: boolean[];
  /** Glossary anchor for this field; omitted when the glossary has no entry. */
  glossaryId?: string;
}

const ARCHITECTURE_ROWS: {
  id: keyof ModelFamily['architecture'];
  label: string;
  zh: string;
  glossaryId?: string;
}[] = [
  { id: 'input', label: 'Input', zh: '输入', glossaryId: 'input-resolution' },
  { id: 'backbone', label: 'Backbone', zh: '骨干', glossaryId: 'backbone' },
  { id: 'neck', label: 'Neck', zh: '颈部', glossaryId: 'neck' },
  { id: 'head', label: 'Head', zh: '检测头', glossaryId: 'detection-head' },
  { id: 'activation', label: 'Activation', zh: '激活函数', glossaryId: 'activation-function' },
  { id: 'normalization', label: 'Normalization', zh: '归一化', glossaryId: 'batch-normalisation' },
  { id: 'anchors', label: 'Anchors', zh: '锚框', glossaryId: 'anchor' },
  { id: 'anchorMode', label: 'Anchor mode', zh: '锚框模式', glossaryId: 'anchor-free' },
  { id: 'assignment', label: 'Assignment', zh: '标签分配', glossaryId: 'label-assignment' },
  { id: 'strides', label: 'Strides', zh: '步幅', glossaryId: 'stride' },
  { id: 'losses', label: 'Losses', zh: '损失函数', glossaryId: 'loss' },
];

/** Strict size lookup: no fallback, so a missing size reads as unpublished. */
export function variantAtSize(variants: ModelVariant[] | undefined, size: string): ModelVariant | null {
  return (variants ?? []).find((variant) => variant.size === size) ?? null;
}

/** Every variant size published by the selection, in first-seen order. */
export function variantSizes(families: ModelFamily[]): string[] {
  const seen = new Set<string>();
  const sizes: string[] = [];
  for (const family of families) {
    for (const variant of family.variants ?? []) {
      if (!variant.size || seen.has(variant.size)) continue;
      seen.add(variant.size);
      sizes.push(variant.size);
    }
  }
  return sizes;
}

/** A size every selected family publishes, or null when the selection shares none. */
export function sharedVariantSize(families: ModelFamily[]): string | null {
  const first = families[0]?.variants ?? [];
  if (families.length === 0 || first.length === 0) return null;
  const others = families.slice(1).map((family) => new Set((family.variants ?? []).map((variant) => variant.size)));
  return [...first].map((variant) => variant.size).find((size) => others.every((set) => set.has(size))) ?? null;
}

/**
 * The metric size to use when the learner has not chosen one. A shared size is
 * ideal; otherwise pick a size some family publishes, preferring the one with
 * the widest family coverage and then the deepest variant ladder. The result is
 * never a synthetic label such as `n` that no family publishes.
 */
export function defaultVariantSize(families: ModelFamily[]): string | null {
  const sizes = variantSizes(families);
  if (sizes.length === 0) return null;
  const shared = sharedVariantSize(families);
  if (shared) return shared;
  let best: string | null = null;
  let bestFamilies = 0;
  let bestDepth = 0;
  for (const size of sizes) {
    const publishers = families.filter((family) => variantAtSize(family.variants, size) !== null);
    const depth = Math.max(0, ...publishers.map((family) => family.variants?.length ?? 0));
    if (publishers.length > bestFamilies || (publishers.length === bestFamilies && depth > bestDepth)) {
      best = size;
      bestFamilies = publishers.length;
      bestDepth = depth;
    }
  }
  return best;
}

export function licenseLabel(license: string, language: Language): string {
  if (language !== 'zh') return license;
  return license === 'Public research code' ? '公开研究代码' : license;
}

export function familyStatusLabel(status: string, language: Language): string {
  if (language !== 'zh') return status;
  return (
    ({ historic: '历史', legacy: '旧版', supported: '支持', latest: '最新' } as Record<string, string>)[status] ??
    status
  );
}

const MONTHS_ZH: Record<string, string> = {
  January: '1月',
  February: '2月',
  March: '3月',
  April: '4月',
  May: '5月',
  June: '6月',
  July: '7月',
  August: '8月',
  September: '9月',
  October: '10月',
  November: '11月',
  December: '12月',
};

/** Localized month name for a family release date; unknown names pass through. */
export function monthLabel(month: string | undefined, language: Language): string {
  if (!month) return '';
  return language === 'zh' ? (MONTHS_ZH[month] ?? month) : month;
}

function metricText(value: number | null | undefined, suffix: string, digits = 1): string | null {
  if (value === null || value === undefined || !Number.isFinite(value)) return null;
  return `${formatNumber(value, digits)}${suffix}`;
}

function architectureValue(family: ModelFamily, key: keyof ModelFamily['architecture']): string | null {
  const architecture = family.architecture;
  if (!architecture) return null;
  if (key === 'strides') {
    const strides = architecture.strides ?? [];
    return strides.length > 0 ? strides.join(' / ') : null;
  }
  if (key === 'losses') {
    const losses = architecture.losses ?? [];
    return losses.length > 0 ? losses.join(' · ') : null;
  }
  const value = architecture[key];
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function anchorModeText(mode: ModelFamily['architecture']['anchorMode'] | undefined, zh: boolean): string | null {
  if (mode === 'anchor-based') return zh ? '基于锚框' : 'anchor-based';
  if (mode === 'anchor-free') return zh ? '无锚框' : 'anchor-free';
  return null;
}

function valuesDiffer(values: (string | null)[]): boolean[] {
  const normalized = values.map((value) => (value === null ? null : value.trim().toLowerCase()));
  return normalized.map((value, index) =>
    normalized.some((other, otherIndex) => otherIndex !== index && other !== value),
  );
}

export interface CompareOptions {
  groups?: CompareGroup[];
  /** Variant size used for the metrics rows. */
  size?: string;
  language?: Language;
}

export function buildCompareRows(families: ModelFamily[], options: CompareOptions = {}): CompareRow[] {
  const groups = options.groups ?? ['identity', 'architecture', 'metrics'];
  const size = options.size ?? defaultVariantSize(families);
  const zh = options.language === 'zh';
  const rows: CompareRow[] = [];

  const push = (id: string, label: string, group: CompareGroup, values: (string | null)[], glossaryId?: string) => {
    if (!groups.includes(group)) return;
    const flags = valuesDiffer(values);
    rows.push({ id, label, group, values, differs: flags.some(Boolean), flags, glossaryId });
  };

  push(
    'year',
    zh ? '发布' : 'Released',
    'identity',
    families.map((family) =>
      family.year ? `${monthLabel(family.month, options.language ?? 'en')} ${family.year}`.trim() : null,
    ),
  );
  push(
    'org',
    zh ? '机构' : 'Organization',
    'identity',
    families.map((family) => family.org || null),
  );
  push(
    'status',
    zh ? '状态' : 'Status',
    'identity',
    families.map((family) => (family.status ? familyStatusLabel(family.status, options.language ?? 'en') : null)),
  );
  push(
    'license',
    zh ? '许可证' : 'License',
    'identity',
    families.map((family) => (family.license ? licenseLabel(family.license, options.language ?? 'en') : null)),
  );

  for (const row of ARCHITECTURE_ROWS) {
    push(
      row.id,
      zh ? row.zh : row.label,
      'architecture',
      row.id === 'anchorMode'
        ? families.map((family) => anchorModeText(family.architecture?.anchorMode, zh))
        : families.map((family) => architectureValue(family, row.id)),
      row.glossaryId,
    );
  }

  // Strict lookup: a family without this size must read as unpublished, not
  // silently fall back to whichever variant happens to be listed first.
  const variants = families.map((family) => (size === null ? null : variantAtSize(family.variants, size)));
  // Only name the size on the row label when every family actually has it.
  const everyFamilyHasVariant = variants.every((variant) => variant !== null);
  const sizes = new Set(variants.map((variant) => variant?.size));
  const sizeSuffix = everyFamilyHasVariant && sizes.size === 1 ? ` (${[...sizes][0]})` : '';
  push(
    'params',
    `${zh ? '参数量' : 'Params'}${sizeSuffix}`,
    'metrics',
    variants.map((variant) => metricText(variant?.paramsM, ' M')),
    'parameters',
  );
  push(
    'gflops',
    `GFLOPs${sizeSuffix}`,
    'metrics',
    variants.map((variant) => metricText(variant?.gflops, '')),
    'gflops',
  );
  push(
    'map',
    zh ? 'COCO mAP@50-95' : 'COCO mAP@50-95',
    'metrics',
    variants.map((variant) => metricText(variant?.map5095, '', 1)),
    'map',
  );

  return rows;
}

export interface CompareSummary {
  total: number;
  differing: number;
  /** Labels of the rows that differ, in row order. */
  labels: string[];
}

/** Headline counts for the compare summary panel. */
export function summarizeCompareRows(rows: CompareRow[]): CompareSummary {
  const differing = rows.filter((row) => row.differs);
  return { total: rows.length, differing: differing.length, labels: differing.map((row) => row.label) };
}

export interface VariantLadderRow {
  size: string;
  label: string;
  params: string | null;
  gflops: string | null;
  map: string | null;
  note: string | null;
}

/** The per-family spec ladder: every variant, with unpublished metrics left null. */
export function variantLadder(family: ModelFamily): VariantLadderRow[] {
  return (family.variants ?? []).map((variant) => ({
    size: variant.size,
    label: variant.label,
    params: metricText(variant.paramsM, ' M'),
    gflops: metricText(variant.gflops, ''),
    map: metricText(variant.map5095, '', 1),
    note: variant.note?.trim() ? variant.note : null,
  }));
}

/* ------------------------------------------------------------------ */
/* Lessons and glossary                                                */
/* ------------------------------------------------------------------ */

export const TRACKS: { id: Lesson['track']; label: string; blurb: string }[] = [
  {
    id: 'foundations',
    label: 'Foundations',
    blurb: 'The problem, the metrics and the arithmetic every YOLO generation reuses.',
  },
  {
    id: 'lineage',
    label: 'Lineage',
    blurb: 'YOLOv1 to YOLO26: what each release changed and why it mattered.',
  },
  {
    id: 'practice',
    label: 'Practice',
    blurb: 'Run, label and train — and know exactly where the browser boundary sits.',
  },
];

export interface TrackGroup {
  track: Lesson['track'];
  label: string;
  blurb: string;
  lessons: Lesson[];
}

export function groupByTrack(lessons: Lesson[]): TrackGroup[] {
  return TRACKS.map((entry) => ({
    track: entry.id,
    label: entry.label,
    blurb: entry.blurb,
    lessons: lessons.filter((lesson) => lesson.track === entry.id),
  })).filter((group) => group.lessons.length > 0);
}

export function totalMinutes(lessons: Lesson[]): number {
  return lessons.reduce((sum, lesson) => sum + (Number.isFinite(lesson.minutes) ? lesson.minutes : 0), 0);
}

export interface OutlineItem {
  id: string;
  label: string;
}

const BLOCK_LABELS: Record<LessonBlock['type'], string> = {
  prose: 'Reading',
  callout: 'Note',
  diagram: 'Architecture diagram',
  timeline: 'Timeline',
  compare: 'Side by side',
  shapes: 'Feature maps',
  nms: 'NMS playground',
  assignment: 'Assignment playground',
  quiz: 'Check yourself',
  code: 'Code',
  formula: 'Formula',
  exercise: 'Practice',
};

const BLOCK_LABELS_ZH: Record<LessonBlock['type'], string> = {
  prose: '阅读',
  callout: '提示',
  diagram: '架构图',
  timeline: '时间线',
  compare: '并排比较',
  shapes: '特征图',
  nms: 'NMS 实验',
  assignment: '目标分配实验',
  quiz: '自测',
  code: '代码',
  formula: '公式',
  exercise: '练习',
};

export function blockLabel(type: LessonBlock['type'], language: 'en' | 'zh'): string {
  return language === 'zh' ? BLOCK_LABELS_ZH[type] : BLOCK_LABELS[type];
}

/** Table of contents derived from block order, matching the rendered anchors. */
export function lessonOutline(lesson: Lesson, language: 'en' | 'zh' = 'en'): OutlineItem[] {
  const items: OutlineItem[] = [];
  (lesson.blocks ?? []).forEach((block, index) => {
    if (block.type === 'prose') {
      if (!block.title) return;
      items.push({ id: `block-${index}`, label: block.title });
      return;
    }
    items.push({ id: `block-${index}`, label: blockLabel(block.type, language) });
  });
  return items;
}

export interface LessonNeighbours {
  index: number;
  total: number;
  previous: Lesson | null;
  next: Lesson | null;
}

/**
 * Localized lessons first, in their authored order. A lesson that is missing in
 * that locale is appended from the fallback so the index and `lessonFor` agree
 * on the published set.
 */
export function mergeLessons(primary: Lesson[], fallback: Lesson[]): Lesson[] {
  const seen = new Set<string>();
  const merged: Lesson[] = [];
  for (const lesson of [...primary, ...fallback]) {
    if (seen.has(lesson.slug)) continue;
    seen.add(lesson.slug);
    merged.push(lesson);
  }
  return merged;
}

export function lessonNeighbours(lessons: Lesson[], slug: string): LessonNeighbours {
  const index = lessons.findIndex((lesson) => lesson.slug === slug);
  return {
    index,
    total: lessons.length,
    previous: index > 0 ? (lessons[index - 1] ?? null) : null,
    next: index >= 0 ? (lessons[index + 1] ?? null) : null,
  };
}

/**
 * Canonical reading order: each course's modules in authored order, then any
 * lesson the courses do not reference (in the order the curriculum gave them).
 * The array order of `curriculum.json` is not this order, so navigation and
 * numbering must be built from the courses.
 */
export function orderLessonsByCourse(lessons: Lesson[], courses: Course[]): Lesson[] {
  const bySlug = new Map(lessons.map((lesson) => [lesson.slug, lesson]));
  const seen = new Set<string>();
  const ordered: Lesson[] = [];
  for (const course of courses) {
    for (const module of course.modules) {
      for (const slug of module.lessonSlugs) {
        const lesson = bySlug.get(slug);
        if (!lesson || seen.has(slug)) continue;
        seen.add(slug);
        ordered.push(lesson);
      }
    }
  }
  for (const lesson of lessons) {
    if (seen.has(lesson.slug)) continue;
    seen.add(lesson.slug);
    ordered.push(lesson);
  }
  return ordered;
}

export { GLOSSARY_CATEGORY_ORDER };

export const GLOSSARY_CATEGORY_LABELS: Record<GlossaryCategory, { en: string; zh: string }> = {
  foundations: { en: 'Foundations', zh: '基础' },
  architecture: { en: 'Architecture', zh: '架构' },
  detection: { en: 'Detection', zh: '检测' },
  training: { en: 'Training', zh: '训练' },
  evaluation: { en: 'Evaluation', zh: '评估' },
  data: { en: 'Data', zh: '数据' },
  runtime: { en: 'Runtime', zh: '运行时' },
  tasks: { en: 'Tasks', zh: '任务' },
};

export function glossaryCategoryLabel(category: GlossaryCategory, language: Language = 'en'): string {
  return GLOSSARY_CATEGORY_LABELS[category][language === 'zh' ? 'zh' : 'en'];
}

export interface GlossaryCategoryGroup {
  category: GlossaryCategory;
  label: string;
  count: number;
}

/** Category navigation in the plan's stable order, skipping empty groups. */
export function glossaryCategoryGroups(entries: GlossaryEntry[], language: Language = 'en'): GlossaryCategoryGroup[] {
  const counts = new Map<GlossaryCategory, number>();
  for (const entry of entries) counts.set(entry.category, (counts.get(entry.category) ?? 0) + 1);
  return GLOSSARY_CATEGORY_ORDER.filter((category) => (counts.get(category) ?? 0) > 0).map((category) => ({
    category,
    label: glossaryCategoryLabel(category, language),
    count: counts.get(category) ?? 0,
  }));
}

export interface GlossaryEntryGroup extends GlossaryCategoryGroup {
  entries: GlossaryEntry[];
}

/** Group entries under the stable category order, skipping empty categories. */
export function groupGlossaryByCategory(entries: GlossaryEntry[], language: Language = 'en'): GlossaryEntryGroup[] {
  return glossaryCategoryGroups(entries, language).map((group) => ({
    ...group,
    entries: entries.filter((entry) => entry.category === group.category),
  }));
}

export interface GlossaryLetterGroup {
  letter: string;
  count: number;
}

/** Initial letters that actually occur, A–Z, with the number of entries under each. */
export function glossaryLetterGroups(entries: GlossaryEntry[]): GlossaryLetterGroup[] {
  const counts = new Map<string, number>();
  for (const entry of entries) {
    const first = entry.term.trim().charAt(0).toUpperCase();
    if (!/^[A-Z]$/.test(first)) continue;
    counts.set(first, (counts.get(first) ?? 0) + 1);
  }
  return [...counts.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([letter, count]) => ({ letter, count }));
}

/** Restrict the visible list to one initial letter; an invalid or empty letter is a no-op. */
export function filterGlossaryByLetter(entries: GlossaryEntry[], letter: string | null | undefined): GlossaryEntry[] {
  const normalized = letter?.trim().toUpperCase() ?? '';
  if (normalized.length !== 1 || !/^[A-Z]$/.test(normalized)) return entries;
  return entries.filter((entry) => entry.term.trim().toUpperCase().startsWith(normalized));
}

export interface GlossarySearchOptions {
  /** Restrict results to one category before matching the query. */
  category?: GlossaryCategory;
  /** Language of the category label included in the search text. */
  language?: Language;
}

/**
 * Search the localized entries by stable id, display term, expansion, body,
 * aliases, category label, related ids and their localized labels. Query state
 * drives the page, so an empty query returns every entry in the selected category.
 */
export function filterGlossary(
  entries: GlossaryEntry[],
  query: string,
  options: GlossarySearchOptions = {},
): GlossaryEntry[] {
  const scoped = options.category ? entries.filter((entry) => entry.category === options.category) : entries;
  const needle = query.trim().toLowerCase();
  if (!needle) return scoped;
  const language = options.language ?? 'en';
  const labels = new Map(entries.map((entry) => [entry.id, entry.term]));
  return scoped.filter((entry) =>
    [
      entry.id,
      entry.term,
      entry.expansion ?? '',
      entry.body,
      ...(entry.aliases ?? []),
      ...(entry.related ?? []),
      ...(entry.related ?? []).map((id) => labels.get(id) ?? id),
      entry.category,
      glossaryCategoryLabel(entry.category, language),
    ]
      .join(' ')
      .toLowerCase()
      .includes(needle),
  );
}

/* ------------------------------------------------------------------ */
/* Glossary → lesson usage                                            */
/* ------------------------------------------------------------------ */

const WHOLE_WORD_MAX_LENGTH = 4;
const ACRONYM = /^[A-Z0-9][A-Z0-9 .&/+_-]*$/;

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Use word boundaries for short tokens and acronyms so AP cannot match shape or
 * map. A token with uppercase letters stays case-sensitive, so `mAP` does not
 * match the ordinary word "map"; lower-case words keep the insensitive match.
 */
function usagePattern(token: string): RegExp | null {
  if (token.length > WHOLE_WORD_MAX_LENGTH && !ACRONYM.test(token)) return null;
  const flags = /[A-Z]/.test(token) ? '' : 'i';
  return new RegExp(`(^|[^A-Za-z0-9])${escapeRegExp(token)}($|[^A-Za-z0-9])`, flags);
}

function blockUsageText(block: LessonBlock): string {
  switch (block.type) {
    case 'prose':
    case 'callout':
      return [block.title ?? '', block.body].join(' ');
    case 'quiz':
      return [block.question, ...block.options, block.explain].join(' ');
    case 'diagram':
    case 'compare':
      return block.caption ?? '';
    case 'formula':
      return [block.caption ?? '', block.latex].join(' ');
    case 'code':
      return [block.caption ?? '', block.language].join(' ');
    case 'exercise':
      return [block.prompt, block.success].join(' ');
    case 'timeline':
    case 'shapes':
    case 'nms':
    case 'assignment':
      return '';
  }
}

function lessonUsageText(lesson: Lesson): string {
  const parts = [lesson.title, lesson.summary, ...(lesson.outcomes ?? [])];
  for (const block of lesson.blocks ?? []) parts.push(blockUsageText(block));
  return parts.filter(Boolean).join('\n');
}

interface UsageToken {
  needle: string;
  /** Set only for short terms and acronyms; longer tokens match as substrings. */
  pattern: RegExp | null;
}

function usageTokens(entry: GlossaryEntry): UsageToken[] {
  const seen = new Set<string>();
  const tokens: UsageToken[] = [];
  for (const raw of [entry.term, entry.expansion ?? '', ...(entry.aliases ?? [])]) {
    const value = raw.trim();
    if (!value) continue;
    const needle = value.toLowerCase();
    if (seen.has(needle)) continue;
    seen.add(needle);
    tokens.push({ needle, pattern: usagePattern(value) });
  }
  return tokens;
}

/**
 * Map each glossary entry to at most `limit` lessons whose visible text mentions
 * its term, expansion or an alias. Callers cache the result per locale; doing
 * this inside a render would scan the whole curriculum again.
 */
export function buildGlossaryLessonUsage(
  lessons: Lesson[],
  entries: GlossaryEntry[],
  limit = 3,
): Map<string, Lesson[]> {
  const max = Number.isFinite(limit) ? Math.max(0, Math.floor(limit)) : 3;
  const searchable = lessons.map((lesson) => {
    const text = lessonUsageText(lesson);
    return { lesson, text, lower: text.toLowerCase() };
  });
  const usage = new Map<string, Lesson[]>();

  for (const entry of entries) {
    const tokens = usageTokens(entry);
    const used: Lesson[] = [];
    if (tokens.length > 0 && max > 0) {
      for (const item of searchable) {
        const hit = tokens.some((token) =>
          token.pattern ? token.pattern.test(item.text) : item.lower.includes(token.needle),
        );
        if (!hit) continue;
        used.push(item.lesson);
        if (used.length >= max) break;
      }
    }
    usage.set(entry.id, used);
  }

  return usage;
}

/* ------------------------------------------------------------------ */
/* Progress (localStorage)                                             */
/* ------------------------------------------------------------------ */

export const LEARN_PROGRESS_KEY = 'yolo-lab:learn-progress:v1';

export interface LearnProgress {
  version: 1;
  /** slug -> completion timestamp. */
  completed: Record<string, number>;
  /** course id -> timestamp of the last passing assessment. */
  passed: Record<string, number>;
}

export function emptyProgress(): LearnProgress {
  return { version: 1, completed: {}, passed: {} };
}

function defaultStorage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    // Access can throw when storage is blocked; progress is then session-only.
    return null;
  }
}

/** Keep only string keys with positive finite timestamps; junk is ignored. */
function parseTimestamps(value: unknown): Record<string, number> {
  const result: Record<string, number> = {};
  if (typeof value !== 'object' || value === null) return result;
  for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
    if (!key.trim()) continue;
    if (typeof entry === 'number' && Number.isFinite(entry) && entry > 0) result[key] = entry;
  }
  return result;
}

export function parseProgress(raw: string | null | undefined): LearnProgress {
  if (!raw) return emptyProgress();
  try {
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== 'object' || parsed === null) return emptyProgress();
    // `passed` was added after the first release; older records simply lack it.
    return {
      version: 1,
      completed: parseTimestamps((parsed as { completed?: unknown }).completed),
      passed: parseTimestamps((parsed as { passed?: unknown }).passed),
    };
  } catch {
    return emptyProgress();
  }
}

export function readProgress(storage: Storage | null = defaultStorage()): LearnProgress {
  if (!storage) return emptyProgress();
  try {
    return parseProgress(storage.getItem(LEARN_PROGRESS_KEY));
  } catch {
    return emptyProgress();
  }
}

/**
 * Persist progress and report whether the browser accepted it. The write is
 * read back before success is claimed: a quota or private-mode failure must
 * reach the UI instead of leaving a learner with session-only state.
 */
export function writeProgress(progress: LearnProgress, storage: Storage | null = defaultStorage()): boolean {
  if (!storage) return false;
  try {
    const raw = JSON.stringify(progress);
    storage.setItem(LEARN_PROGRESS_KEY, raw);
    return storage.getItem(LEARN_PROGRESS_KEY) === raw;
  } catch {
    return false;
  }
}

export function setLessonCompleted(
  progress: LearnProgress,
  slug: string,
  completed: boolean,
  at = Date.now(),
): LearnProgress {
  const next: Record<string, number> = { ...progress.completed };
  if (completed) next[slug] = at;
  else delete next[slug];
  return { ...progress, completed: next };
}

export function isLessonCompleted(progress: LearnProgress, slug: string): boolean {
  return progress.completed[slug] !== undefined;
}

/** Record that the learner passed a course's final assessment on this device. */
export function setCoursePassed(
  progress: LearnProgress,
  courseId: string,
  passed: boolean,
  at = Date.now(),
): LearnProgress {
  const next: Record<string, number> = { ...progress.passed };
  if (passed) next[courseId] = at;
  else delete next[courseId];
  return { ...progress, passed: next };
}

export function isCoursePassed(progress: LearnProgress, courseId: string): boolean {
  return progress.passed[courseId] !== undefined;
}

export interface ProgressSummary {
  completed: number;
  total: number;
  percent: number;
  minutesDone: number;
  minutesLeft: number;
  byTrack: Record<Lesson['track'], { completed: number; total: number }>;
}

export function summarizeProgress(progress: LearnProgress, lessons: Lesson[]): ProgressSummary {
  const byTrack: ProgressSummary['byTrack'] = {
    foundations: { completed: 0, total: 0 },
    lineage: { completed: 0, total: 0 },
    practice: { completed: 0, total: 0 },
  };
  let completed = 0;
  let minutesDone = 0;

  for (const lesson of lessons) {
    const track = byTrack[lesson.track] ?? byTrack.foundations;
    track.total += 1;
    if (isLessonCompleted(progress, lesson.slug)) {
      completed += 1;
      track.completed += 1;
      minutesDone += Number.isFinite(lesson.minutes) ? lesson.minutes : 0;
    }
  }

  const minutes = totalMinutes(lessons);
  return {
    completed,
    total: lessons.length,
    percent: lessons.length > 0 ? completed / lessons.length : 0,
    minutesDone,
    minutesLeft: Math.max(0, minutes - minutesDone),
    byTrack,
  };
}
