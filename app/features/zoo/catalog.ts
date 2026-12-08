import { type Language, pick } from '@/lib/i18n';
import { MODEL_SIZES, PRESET_FAMILIES, PRESET_MODELS } from '@/lib/model-catalog';
import type { RuntimePresetModel } from '@/lib/types';

export type FamilyFilter = 'all' | RuntimePresetModel['family'];
export type SizeFilter = 'all' | RuntimePresetModel['size'];
export type ZooSort = 'catalog' | 'params-asc' | 'params-desc' | 'gflops-asc' | 'map-desc';

/** `unknown` means the LiteRT inventory could not be read; never claim availability. */
export type PresetAvailability = 'bundled' | 'optional' | 'unknown';

export interface PresetRow {
  model: RuntimePresetModel;
  availability: PresetAvailability;
}

export interface ZooFilters {
  family: FamilyFilter;
  size: SizeFilter;
  query: string;
  bundledOnly: boolean;
}

export const EMPTY_ZOO_FILTERS: ZooFilters = {
  family: 'all',
  size: 'all',
  query: '',
  bundledOnly: false,
};

export const ZOO_SORTS: { value: ZooSort; label: { en: string; zh: string } }[] = [
  { value: 'catalog', label: { en: 'Catalogue order', zh: '目录顺序' } },
  { value: 'params-asc', label: { en: 'Parameters ↑', zh: '参数量 ↑' } },
  { value: 'params-desc', label: { en: 'Parameters ↓', zh: '参数量 ↓' } },
  { value: 'gflops-asc', label: { en: 'GFLOPs ↑', zh: 'GFLOPs ↑' } },
  { value: 'map-desc', label: { en: 'COCO mAP ↓', zh: 'COCO mAP ↓' } },
];

/** `bundledIds` is the id set of the build's `litert/manifest.json`, or null. */
export function availabilityOf(model: RuntimePresetModel, bundledIds: ReadonlySet<string> | null): PresetAvailability {
  if (!bundledIds) return 'unknown';
  return bundledIds.has(model.id) ? 'bundled' : 'optional';
}

export function presetRows(
  bundledIds: ReadonlySet<string> | null,
  models: readonly RuntimePresetModel[] = PRESET_MODELS,
): PresetRow[] {
  return models.map((model) => ({ model, availability: availabilityOf(model, bundledIds) }));
}

export function filterPresets(rows: readonly PresetRow[], filters: ZooFilters): PresetRow[] {
  const query = filters.query.trim().toLowerCase();
  return rows.filter((row) => {
    const { model } = row;
    if (filters.family !== 'all' && model.family !== filters.family) return false;
    if (filters.size !== 'all' && model.size !== filters.size) return false;
    if (filters.bundledOnly && row.availability !== 'bundled') return false;
    if (query) {
      const haystack = [model.id, model.label, model.file, model.family, model.note ?? ''].join(' ').toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });
}

export function sortPresets(rows: readonly PresetRow[], sort: ZooSort): PresetRow[] {
  const copy = [...rows];
  switch (sort) {
    case 'params-asc':
      return copy.sort((a, b) => a.model.paramsM - b.model.paramsM);
    case 'params-desc':
      return copy.sort((a, b) => b.model.paramsM - a.model.paramsM);
    case 'gflops-asc':
      return copy.sort((a, b) => a.model.gflops - b.model.gflops);
    case 'map-desc':
      return copy.sort((a, b) => b.model.map5095 - a.model.map5095 || a.model.paramsM - b.model.paramsM);
    default:
      return copy;
  }
}

export interface PresetGroup {
  family: (typeof PRESET_FAMILIES)[number];
  rows: PresetRow[];
}

/** Family sections keep the catalogue's generation order; sorting applies inside a group. */
export function groupPresets(rows: readonly PresetRow[]): PresetGroup[] {
  return PRESET_FAMILIES.map((family) => ({
    family,
    rows: rows.filter((row) => row.model.family === family.id),
  })).filter((group) => group.rows.length > 0);
}

export function familyCounts(rows: readonly PresetRow[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const row of rows) counts.set(row.model.family, (counts.get(row.model.family) ?? 0) + 1);
  return counts;
}

export function sizeCounts(rows: readonly PresetRow[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const row of rows) counts.set(row.model.size, (counts.get(row.model.size) ?? 0) + 1);
  return counts;
}

/** Sizes that are represented in the catalogue but absent from this build. */
export function missingBundledSizes(rows: readonly PresetRow[]): string[] {
  const present = new Set(rows.filter((row) => row.availability === 'bundled').map((row) => row.model.size));
  return MODEL_SIZES.filter((size) => !present.has(size));
}

export function filtersActive(filters: ZooFilters): boolean {
  return filters.family !== 'all' || filters.size !== 'all' || filters.bundledOnly || filters.query.trim().length > 0;
}

export function familyLabel(family: RuntimePresetModel['family']): string {
  return PRESET_FAMILIES.find((entry) => entry.id === family)?.label ?? family;
}

/** How a preset's output is decoded, in the reader's language. */
export function decoderLabel(value: RuntimePresetModel['decoder'], language: Language): string {
  switch (value) {
    case 'yolov5':
      return pick(language, 'yolov5 anchors', 'yolov5 锚框');
    case 'yolov8':
      return pick(language, 'yolov8 anchor-free', 'yolov8 无锚框');
    case 'end2end':
      return pick(language, 'end2end, NMS-free', '端到端，无需 NMS');
  }
}

/**
 * Chinese copy for the family notes owned by `@/lib/model-catalog`; the English
 * strings there stay authoritative, these keys only mirror them for zh renders.
 */
const FAMILY_NOTE_ZH: Record<RuntimePresetModel['family'], string> = {
  yolov5: '无锚框 v5u 检查点',
  yolov8: '无锚框 + DFL',
  yolo11: 'C3k2 + C2PSA',
  yolo26: '官方默认端到端；本站内置原始检测头，NMS 在浏览器执行',
};

/** Chinese copy for the per-preset caveats owned by `@/lib/model-catalog`, keyed by the English text. */
const MODEL_NOTE_ZH: Record<string, string> = {
  'Anchor-free YOLOv5u head. The original anchor-based v5n cannot be loaded by modern Ultralytics runtimes.':
    '无锚框 YOLOv5u 检测头。最初的基于锚框的 v5n 无法被现代 Ultralytics 运行时加载。',
  'This build exports the raw [1, 84, 8400] one-to-many head decoded like YOLOv8, so NMS runs in your browser. mAP is the with-NMS validation; the official end-to-end (no-NMS) mode scores 0.6–0.8 lower.':
    '本站导出原始 [1, 84, 8400] 一对多检测头，解码方式与 YOLOv8 相同，NMS 在浏览器中执行。表中 mAP 为该检测头带 NMS 的验证结果；官方端到端（无 NMS）模式低 0.6–0.8。',
};

export function familyNote(family: RuntimePresetModel['family'], language: Language): string {
  const entry = PRESET_FAMILIES.find((item) => item.id === family);
  if (!entry) return '';
  return pick(language, entry.note, FAMILY_NOTE_ZH[family]);
}

/** The family-specific caveat of a preset, or null when the catalogue has none. */
export function presetNote(model: RuntimePresetModel, language: Language): string | null {
  if (!model.note) return null;
  return pick(language, model.note, MODEL_NOTE_ZH[model.note] ?? model.note);
}
