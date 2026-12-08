import { describe, expect, it } from 'vitest';
import { PRESET_FAMILIES, PRESET_MODELS } from '@/lib/model-catalog';
import {
  EMPTY_ZOO_FILTERS,
  familyNote,
  filterPresets,
  filtersActive,
  groupPresets,
  missingBundledSizes,
  presetNote,
  presetRows,
  sortPresets,
  ZOO_SORTS,
  type ZooFilters,
} from './catalog';

const bundledIds = new Set(['yolov5nu', 'yolo11s']);
const rows = presetRows(bundledIds);

function withFilters(patch: Partial<ZooFilters>) {
  return filterPresets(rows, { ...EMPTY_ZOO_FILTERS, ...patch });
}

describe('presetRows', () => {
  it('covers the full 20-preset catalogue', () => {
    expect(rows).toHaveLength(20);
    expect(PRESET_MODELS).toHaveLength(20);
  });

  it('reads availability from the LiteRT inventory only', () => {
    expect(rows.find((row) => row.model.id === 'yolov5nu')?.availability).toBe('bundled');
    expect(rows.find((row) => row.model.id === 'yolo11s')?.availability).toBe('bundled');
    expect(rows.find((row) => row.model.id === 'yolo11m')?.availability).toBe('optional');
  });

  it('never claims availability when the manifest is missing', () => {
    const unknown = presetRows(null);
    expect(unknown.every((row) => row.availability === 'unknown')).toBe(true);
    expect(filterPresets(unknown, { ...EMPTY_ZOO_FILTERS, bundledOnly: true })).toHaveLength(0);
  });
});

describe('filterPresets', () => {
  it('filters by family and size together', () => {
    expect(withFilters({ family: 'yolo26' })).toHaveLength(5);
    expect(withFilters({ size: 'n' })).toHaveLength(4);
    const match = withFilters({ family: 'yolo26', size: 'n' });
    expect(match.map((row) => row.model.id)).toEqual(['yolo26n']);
  });

  it('matches a case-insensitive search across id, label, file and family', () => {
    expect(withFilters({ query: 'YOLOV8M' }).map((row) => row.model.id)).toEqual(['yolov8m']);
    expect(withFilters({ query: 'yolo26x' })).toHaveLength(1);
    expect(withFilters({ query: 'yolo11' })).toHaveLength(5);
    expect(withFilters({ query: 'not-a-model' })).toHaveLength(0);
  });

  it('keeps only present graphs when bundled-only is on', () => {
    expect(withFilters({ bundledOnly: true }).map((row) => row.model.id)).toEqual(['yolov5nu', 'yolo11s']);
  });

  it('returns every row for empty filters', () => {
    expect(withFilters({})).toHaveLength(20);
  });
});

describe('sortPresets', () => {
  it('preserves catalogue order by default', () => {
    expect(sortPresets(rows, 'catalog').map((row) => row.model.id)).toEqual(rows.map((row) => row.model.id));
  });

  it('sorts by parameters in both directions', () => {
    const ascending = sortPresets(rows, 'params-asc').map((row) => row.model.paramsM);
    expect(ascending[0]).toBeLessThanOrEqual(ascending[ascending.length - 1]!);
    expect(ascending).toEqual([...ascending].sort((a, b) => a - b));

    const descending = sortPresets(rows, 'params-desc').map((row) => row.model.paramsM);
    expect(descending).toEqual([...descending].sort((a, b) => b - a));
    expect(sortPresets(rows, 'params-asc')[0]?.model.id).toBe('yolo26n');
    expect(sortPresets(rows, 'params-desc')[0]?.model.id).toBe('yolov5xu');
  });

  it('sorts by GFLOPs and by COCO mAP', () => {
    const gflops = sortPresets(rows, 'gflops-asc').map((row) => row.model.gflops);
    expect(gflops).toEqual([...gflops].sort((a, b) => a - b));
    expect(sortPresets(rows, 'gflops-asc')[0]?.model.id).toBe('yolo26n');

    const map = sortPresets(rows, 'map-desc').map((row) => row.model.map5095);
    expect(map).toEqual([...map].sort((a, b) => b - a));
    expect(sortPresets(rows, 'map-desc')[0]?.model.id).toBe('yolo26x');
  });

  it('does not mutate the input', () => {
    const ids = rows.map((row) => row.model.id);
    sortPresets(rows, 'params-desc');
    expect(rows.map((row) => row.model.id)).toEqual(ids);
  });
});

describe('groupPresets', () => {
  it('keeps generation order and drops empty families', () => {
    const groups = groupPresets(rows);
    expect(groups.map((group) => group.family.id)).toEqual(['yolov5', 'yolov8', 'yolo11', 'yolo26']);
    expect(groups.map((group) => group.rows.length)).toEqual([5, 5, 5, 5]);

    const filtered = groupPresets(withFilters({ family: 'yolov8' }));
    expect(filtered).toHaveLength(1);
    expect(filtered[0]?.family.id).toBe('yolov8');
  });

  it('applies the active sort inside a family', () => {
    const sorted = groupPresets(sortPresets(withFilters({ family: 'yolov8' }), 'params-desc'))[0]!;
    expect(sorted.rows[0]?.model.size).toBe('x');
  });
});

describe('missingBundledSizes', () => {
  it('reports which size classes are absent from the build', () => {
    expect(missingBundledSizes(rows)).toEqual(['m', 'l', 'x']);
  });

  it('reports nothing when every size is present', () => {
    const complete = presetRows(new Set(PRESET_MODELS.map((model) => model.id)));
    expect(missingBundledSizes(complete)).toEqual([]);
  });
});

describe('filtersActive', () => {
  it('ignores whitespace-only queries', () => {
    expect(filtersActive(EMPTY_ZOO_FILTERS)).toBe(false);
    expect(filtersActive({ ...EMPTY_ZOO_FILTERS, query: '   ' })).toBe(false);
    expect(filtersActive({ ...EMPTY_ZOO_FILTERS, query: 'n' })).toBe(true);
    expect(filtersActive({ ...EMPTY_ZOO_FILTERS, bundledOnly: true })).toBe(true);
  });
});

describe('localized copy', () => {
  it('keeps an English and a Chinese label for every sort option', () => {
    expect(ZOO_SORTS).toHaveLength(5);
    for (const option of ZOO_SORTS) {
      expect(option.label.en.length).toBeGreaterThan(0);
      expect(option.label.zh.length).toBeGreaterThan(0);
    }
    expect(ZOO_SORTS[0]?.label).toEqual({ en: 'Catalogue order', zh: '目录顺序' });
  });

  it('translates the family notes', () => {
    for (const family of PRESET_FAMILIES) {
      expect(familyNote(family.id, 'en')).toBe(family.note);
      expect(familyNote(family.id, 'zh').length).toBeGreaterThan(0);
    }
    expect(familyNote('yolov8', 'zh')).toBe('无锚框 + DFL');
    expect(familyNote('yolo26', 'zh')).toBe('官方默认端到端；本站内置原始检测头，NMS 在浏览器执行');
  });

  it('reports the with-NMS mAP for the raw YOLO26 head this build ships', () => {
    // families.json keeps the same convention: map column = one-to-many + NMS,
    // the end-to-end figure lives in the per-variant note.
    const yolo26n = PRESET_MODELS.find((model) => model.id === 'yolo26n')!;
    expect(yolo26n.map5095).toBe(40.9);
    expect(presetNote(yolo26n, 'en')).toContain('with-NMS');
    expect(presetNote(yolo26n, 'zh')).toContain('带 NMS');
  });

  it('translates every preset caveat and leaves note-less presets empty', () => {
    const annotated = PRESET_MODELS.filter((model) => model.note);
    expect(annotated.length).toBeGreaterThan(0);
    for (const model of annotated) {
      expect(presetNote(model, 'en')).toBe(model.note);
      expect(presetNote(model, 'zh')).not.toBe(model.note);
    }
    expect(presetNote(PRESET_MODELS.find((model) => !model.note)!, 'zh')).toBeNull();
  });
});
