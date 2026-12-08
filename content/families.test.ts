/**
 * Structural guard for `content/families.json`. The JSON is hand-authored, so the
 * tests enforce completeness and internal consistency (lineage coverage, era
 * partition, chronological order, required prose, honest `null` metrics, absolute
 * links) rather than the accuracy of the numbers themselves - that is a
 * reviewer's job.
 */

import familiesFile from '@content/families.json';
import familiesZhFile from '@content/families.zh.json';
import { describe, expect, it } from 'vitest';
import type { ArchitectureBlock, FamiliesFile, ModelFamily, ModelVariant } from '@/lib/content-types';

const content = familiesFile as unknown as FamiliesFile;
const families: ModelFamily[] = content.families ?? [];
const eras = content.eras ?? [];
const familiesZh = ((familiesZhFile as unknown as FamiliesFile).families ?? []) as ModelFamily[];

const EXPECTED_ANCHOR_MODE: Record<string, ModelFamily['architecture']['anchorMode']> = {
  v1: 'anchor-free',
  v2: 'anchor-based',
  v3: 'anchor-based',
  v4: 'anchor-based',
  v5: 'anchor-based',
  v6: 'anchor-free',
  v7: 'anchor-based',
  v8: 'anchor-free',
  v9: 'anchor-free',
  v10: 'anchor-free',
  v11: 'anchor-free',
  v12: 'anchor-free',
  v13: 'anchor-free',
  v26: 'anchor-free',
};

const EXPECTED_FAMILY_IDS = ['v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9', 'v10', 'v11', 'v12', 'v13', 'v26'];

const MONTHS = [
  'january',
  'february',
  'march',
  'april',
  'may',
  'june',
  'july',
  'august',
  'september',
  'october',
  'november',
  'december',
];

const BLOCK_KINDS: ArchitectureBlock['kind'][] = ['input', 'stem', 'backbone', 'neck', 'head', 'output', 'aux'];

const VARIANT_METRICS: (keyof ModelVariant)[] = ['paramsM', 'gflops', 'map5095'];

/** URLs removed from the content because they no longer resolve. */
const DEAD_REFERENCE_URLS = new Set(['https://github.com/sunshangquan/YOLOv12']);

function at(index: number): ModelFamily {
  const family = families[index];
  if (!family) throw new Error(`content/families.json is missing family #${index}`);
  return family;
}

function zhFamily(id: string): ModelFamily {
  const family = familiesZh.find((entry) => entry.id === id);
  if (!family) throw new Error(`content/families.zh.json is missing family ${id}`);
  return family;
}

function monthIndex(month: string | undefined): number {
  return MONTHS.indexOf((month ?? '').trim().toLowerCase());
}

/** Fails with the JSON path so a broken field is easy to locate. */
function expectFilled(path: string, value: unknown): void {
  expect(typeof value === 'string' && value.trim().length > 0, `${path} must be a non-empty string`).toBe(true);
}

function expectAbsoluteHttps(path: string, url: unknown): void {
  const absolute = typeof url === 'string' && url.startsWith('https://') && url.length > 'https://'.length;
  expect(absolute, `${path} must be an absolute https URL`).toBe(true);
}

function expectLiveHttps(path: string, url: unknown): void {
  expectAbsoluteHttps(path, url);
  expect(DEAD_REFERENCE_URLS.has(url as string), `${path} points at a known-dead URL`).toBe(false);
}

describe('families content', () => {
  it('ships the whole lineage exactly once', () => {
    expect(families.length).toBe(EXPECTED_FAMILY_IDS.length);
    const ids = families.map((family) => family.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect([...ids].sort()).toEqual([...EXPECTED_FAMILY_IDS].sort());
  });

  it('lists families in ascending release order', () => {
    for (let index = 1; index < families.length; index += 1) {
      const previous = at(index - 1);
      const current = at(index);
      expect(current.year).toBeGreaterThanOrEqual(previous.year);
      expect(monthIndex(current.month), `${current.id} has an unknown month`).toBeGreaterThanOrEqual(0);
      if (current.year === previous.year) {
        expect(monthIndex(current.month), `${previous.id} should precede ${current.id}`).toBeGreaterThanOrEqual(
          monthIndex(previous.month),
        );
      }
    }
  });

  it('partitions every family into exactly one era', () => {
    expect(eras.length).toBeGreaterThan(0);
    const eraIds = eras.map((era) => era.id);
    expect(new Set(eraIds).size).toBe(eraIds.length);

    const familyIds = new Set(families.map((family) => family.id));
    const eraOf = new Map<string, string>();

    for (const era of eras) {
      expectFilled(`era ${era.id}.label`, era.label);
      expectFilled(`era ${era.id}.summary`, era.summary);
      expectFilled(`era ${era.id}.span`, era.span);
      expect(era.familyIds.length).toBeGreaterThan(0);

      for (const familyId of era.familyIds) {
        expect(familyIds.has(familyId), `era ${era.id} references unknown family ${familyId}`).toBe(true);
        expect(eraOf.get(familyId), `${familyId} belongs to more than one era`).toBeUndefined();
        eraOf.set(familyId, era.id);
      }
    }

    for (const family of families) {
      expect(eraOf.get(family.id), `${family.id} is not in any era`).toBeDefined();
    }
    expect(eraOf.size).toBe(families.length);
  });

  it('keeps eras and their members chronological', () => {
    let previousFirstYear = 0;
    for (const era of eras) {
      const members = era.familyIds
        .map((familyId) => families.find((family) => family.id === familyId))
        .filter((family): family is ModelFamily => family !== undefined);
      expect(members.length).toBe(era.familyIds.length);

      const years = members.map((family) => family.year);
      const firstYear = years[0] ?? 0;
      expect(firstYear, `era ${era.id} starts before the previous era`).toBeGreaterThanOrEqual(previousFirstYear);
      previousFirstYear = firstYear;
      expect(years, `era ${era.id} lists families out of order`).toEqual(
        [...years].sort((left, right) => left - right),
      );
    }
  });

  it('fills every required field of every family', () => {
    for (const family of families) {
      for (const field of [
        'id',
        'name',
        'month',
        'authors',
        'org',
        'status',
        'tagline',
        'summary',
        'license',
        'legacy',
        'metricsNote',
      ] as const) {
        expectFilled(`${family.id}.${field}`, family[field]);
      }

      expect(Number.isInteger(family.year)).toBe(true);
      expect(family.year).toBeGreaterThan(1900);
      expect(['historic', 'legacy', 'supported', 'latest']).toContain(family.status);
      expect(family.highlights.length).toBeGreaterThanOrEqual(4);
      expect(family.highlights.length).toBeLessThanOrEqual(6);
      expect(family.changes.length).toBeGreaterThanOrEqual(3);
      expect(family.changes.length).toBeLessThanOrEqual(6);
      expect(family.strengths.length).toBeGreaterThan(0);
      expect(family.limits.length).toBeGreaterThan(0);

      for (const [group, bullets] of [
        ['highlights', family.highlights],
        ['changes', family.changes],
        ['strengths', family.strengths],
        ['limits', family.limits],
      ] as const) {
        bullets.forEach((bullet, index) => {
          expectFilled(`${family.id}.${group}[${index}]`, bullet);
        });
      }
    }
  });

  it('describes the architecture with five to seven detailed blocks', () => {
    for (const family of families) {
      const architecture = family.architecture;
      for (const field of [
        'input',
        'backbone',
        'neck',
        'head',
        'activation',
        'normalization',
        'anchors',
        'assignment',
      ] as const) {
        expectFilled(`${family.id}.architecture.${field}`, architecture[field]);
      }

      expect(architecture.losses.length).toBeGreaterThan(0);
      architecture.losses.forEach((loss, index) => {
        expectFilled(`${family.id}.losses[${index}]`, loss);
      });

      expect(architecture.strides.length).toBeGreaterThan(0);
      for (const stride of architecture.strides) {
        expect(Number.isInteger(stride)).toBe(true);
        expect(stride).toBeGreaterThan(0);
      }

      const blocks = architecture.blocks;
      expect(blocks.length).toBeGreaterThanOrEqual(5);
      expect(blocks.length).toBeLessThanOrEqual(7);
      expect(new Set(blocks.map((block) => block.id)).size).toBe(blocks.length);
      for (const block of blocks) {
        expectFilled(`${family.id}.blocks.${block.id}.label`, block.label);
        expectFilled(`${family.id}.blocks.${block.id}.detail`, block.detail);
        expect(BLOCK_KINDS).toContain(block.kind);
      }
    }
  });

  it('records the anchor regime as structured data in both locales', () => {
    expect(familiesZh.map((family) => family.id)).toEqual(families.map((family) => family.id));
    for (const family of families) {
      const expected = EXPECTED_ANCHOR_MODE[family.id];
      expect(expected, `${family.id} has no expected anchor mode`).toBeDefined();
      expect(family.architecture.anchorMode, `${family.id}.architecture.anchorMode`).toBe(expected);
      const translated = familiesZh.find((entry) => entry.id === family.id);
      expect(translated?.architecture.anchorMode, `${family.id} Chinese anchor mode`).toBe(
        family.architecture.anchorMode,
      );
    }
  });

  it('has variants with finite metrics or an explicit null', () => {
    for (const family of families) {
      expect(family.variants.length).toBeGreaterThan(0);
      expect(new Set(family.variants.map((variant) => variant.size)).size).toBe(family.variants.length);

      for (const variant of family.variants) {
        const path = `${family.id}.variants.${variant.size}`;
        expectFilled(`${path}.label`, variant.label);

        for (const metric of VARIANT_METRICS) {
          const value = variant[metric];
          if (value === null) continue;
          expect(Number.isFinite(value), `${path}.${metric} must be finite or null`).toBe(true);
          expect(Number.isNaN(value), `${path}.${metric} must not be NaN`).toBe(false);
        }

        if (variant.paramsM !== null) expect(variant.paramsM).toBeGreaterThan(0);
        if (variant.gflops !== null) expect(variant.gflops).toBeGreaterThan(0);
        if (variant.map5095 !== null) {
          expect(variant.map5095).toBeGreaterThan(0);
          expect(variant.map5095).toBeLessThanOrEqual(100);
        }
        if (variant.note !== undefined) expectFilled(`${path}.note`, variant.note);
      }
    }
  });

  it('links every reference with an absolute https URL', () => {
    for (const family of families) {
      if (family.paper) {
        expectFilled(`${family.id}.paper.title`, family.paper.title);
        expectAbsoluteHttps(`${family.id}.paper.url`, family.paper.url);
      }
      if (family.code !== undefined) {
        expectAbsoluteHttps(`${family.id}.code`, family.code);
      }

      const sources = family.sources ?? [];
      expect(family.paper !== undefined || sources.length > 0, `${family.id} needs at least one reference`).toBe(true);
      sources.forEach((source, index) => {
        expectFilled(`${family.id}.sources[${index}].label`, source.label);
        expectAbsoluteHttps(`${family.id}.sources[${index}].url`, source.url);
      });
    }
  });

  it('fills every localization-critical string in both locales', () => {
    for (const [locale, list] of [
      ['en', families],
      ['zh', familiesZh],
    ] as const) {
      for (const family of list) {
        const path = (field: string) => `${locale}.${family.id}.${field}`;

        for (const field of ['name', 'tagline', 'summary', 'legacy', 'metricsNote', 'month'] as const) {
          expectFilled(path(field), family[field]);
        }
        if (family.paper) expectFilled(path('paper.title'), family.paper.title);

        for (const [group, bullets] of [
          ['highlights', family.highlights],
          ['changes', family.changes],
          ['strengths', family.strengths],
          ['limits', family.limits],
        ] as const) {
          bullets.forEach((bullet, index) => {
            expectFilled(path(`${group}[${index}]`), bullet);
          });
        }

        const architecture = family.architecture;
        for (const field of [
          'input',
          'backbone',
          'neck',
          'head',
          'activation',
          'normalization',
          'anchors',
          'assignment',
        ] as const) {
          expectFilled(path(`architecture.${field}`), architecture[field]);
        }
        architecture.losses.forEach((loss, index) => {
          expectFilled(path(`architecture.losses[${index}]`), loss);
        });
        architecture.blocks.forEach((block) => {
          expectFilled(path(`architecture.blocks.${block.id}.label`), block.label);
          expectFilled(path(`architecture.blocks.${block.id}.detail`), block.detail);
        });

        family.variants.forEach((variant) => {
          expectFilled(path(`variants.${variant.size}.label`), variant.label);
          if (variant.note !== undefined) expectFilled(path(`variants.${variant.size}.note`), variant.note);
        });

        (family.sources ?? []).forEach((source, index) => {
          expectFilled(path(`sources[${index}].label`), source.label);
        });
      }
    }
  });

  it('keeps every localized array, block and metric aligned with English', () => {
    for (const family of families) {
      const translated = zhFamily(family.id);

      for (const field of ['highlights', 'changes', 'strengths', 'limits'] as const) {
        expect(translated[field].length, `${family.id}.${field} length`).toBe(family[field].length);
      }
      expect(translated.architecture.losses.length, `${family.id}.losses length`).toBe(
        family.architecture.losses.length,
      );
      expect(translated.architecture.strides, `${family.id}.strides`).toEqual(family.architecture.strides);
      expect(
        translated.architecture.blocks.map((block) => block.id),
        `${family.id}.blocks ids`,
      ).toEqual(family.architecture.blocks.map((block) => block.id));
      expect(
        translated.architecture.blocks.map((block) => block.kind),
        `${family.id}.blocks kinds`,
      ).toEqual(family.architecture.blocks.map((block) => block.kind));

      expect(
        translated.variants.map((variant) => variant.size),
        `${family.id}.variants sizes`,
      ).toEqual(family.variants.map((variant) => variant.size));
      translated.variants.forEach((variant, index) => {
        const original = family.variants[index];
        if (!original) throw new Error(`${family.id} is missing English variant #${index}`);
        for (const metric of VARIANT_METRICS) {
          expect(variant[metric], `${family.id}.variants.${variant.size}.${metric}`).toBe(original[metric]);
        }
      });

      expect(translated.year, `${family.id}.year`).toBe(family.year);
      expect(translated.month, `${family.id}.month`).toBe(family.month);
      expect(translated.paper?.url, `${family.id}.paper.url`).toBe(family.paper?.url);
      expect(translated.code, `${family.id}.code`).toBe(family.code);
      expect(
        (translated.sources ?? []).map((source) => source.url),
        `${family.id}.sources urls`,
      ).toEqual((family.sources ?? []).map((source) => source.url));
    }
  });

  it('uses live https reference URLs in both locales', () => {
    for (const [locale, list] of [
      ['en', families],
      ['zh', familiesZh],
    ] as const) {
      for (const family of list) {
        if (family.paper) expectLiveHttps(`${locale}.${family.id}.paper.url`, family.paper.url);
        if (family.code !== undefined) expectLiveHttps(`${locale}.${family.id}.code`, family.code);
        (family.sources ?? []).forEach((source, index) => {
          expectLiveHttps(`${locale}.${family.id}.sources[${index}].url`, source.url);
        });
      }
    }
  });
});
