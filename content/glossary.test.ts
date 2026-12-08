import glossaryJson from '@content/glossary.json';
import glossaryZhJson from '@content/glossary.zh.json';
import { describe, expect, it } from 'vitest';
import type { GlossaryEntry, GlossaryFile } from '@/lib/content-types';
import { GLOSSARY_CATEGORY_ORDER } from '@/lib/learn';

const glossary = glossaryJson as unknown as GlossaryFile;
const glossaryZh = glossaryZhJson as unknown as GlossaryFile;
const entries = glossary.entries;
const entriesZh = glossaryZh.entries;

/**
 * Ids this reference must keep, regardless of how the categories are ordered.
 * Built from the glossary plan's mustCover list.
 */
const MUST_COVER = [
  'anchor',
  'anchor-free',
  'label-assignment',
  'tal',
  'dfl',
  'iou',
  'nms',
  'end-to-end-detection',
  'letterbox',
  'stride',
  'panet-fpn',
  'sppf',
  'csp',
  'c2f-c3k2-c2psa',
  'map',
  'mosaic',
  'pgi-gelan',
  'hyperace',
  'musgd',
  'litert-webgpu',
  'normalised-coordinates',
  'tensor-layout',
  'box-encoding',
  'backbone',
  'neck',
  'detection-head',
  'decoupled-head',
  'objectness',
  'confidence-threshold',
  'confidence-score',
  'one-to-one-head',
  'one-to-many-head',
  'decoder',
  'precision',
  'recall',
  'average-precision',
  'true-positive',
  'false-positive',
  'false-negative',
  'precision-recall-curve',
  'coco-val2017',
  'parameters',
  'gflops',
  'latency',
  'fps',
  'ap50',
  'atss',
  'box-regression',
  'ciou',
  'loss',
  'binary-cross-entropy',
  'learning-rate-schedule',
  'checkpoint',
  'epoch',
  'dataset-split',
  'data-leakage',
  'label-noise',
  'web-worker',
  'delegate',
  'instance-segmentation',
  'obb',
  'pose-estimation',
  'task-head',
];

/**
 * Copy that described the removed trainer or fine-tune room. The glossary is a
 * reference, so a claim about a feature that does not exist is a regression.
 */
const REMOVED_FEATURE_PHRASES = ['the browser engine', 'fine-tuning path', 'fine-tuned checkpoint', 'the lab trains'];
const REMOVED_FEATURE_PHRASES_ZH = ['浏览器引擎', '微调路径', '微调得到的检查点'];

/** A locale cannot repeat a title or alias, and an alias cannot shadow a title. */
function expectUniqueNames(list: GlossaryEntry[], locale: string): void {
  const seen = new Map<string, string>();
  for (const entry of list) {
    for (const name of [entry.term, ...entry.aliases]) {
      const key = name.trim().toLowerCase();
      expect(key.length, `${locale} ${entry.id} has an empty title or alias`).toBeGreaterThan(0);
      expect(seen.has(key), `${locale} ${entry.id} repeats "${name}" already used by ${seen.get(key)}`).toBe(false);
      seen.set(key, entry.id);
    }
  }
}

describe('glossary', () => {
  it('holds 131 entries in both locales', () => {
    expect(entries).toHaveLength(131);
    expect(entriesZh).toHaveLength(131);
  });

  it('keeps exact ids, categories, related links and alias counts in both locales', () => {
    expect(entriesZh).toHaveLength(entries.length);
    for (const [index, entry] of entries.entries()) {
      const chinese = entriesZh[index];
      expect(chinese, `missing Chinese entry for ${entry.id}`).toBeTruthy();
      expect(chinese!.id, `Chinese id ${index}`).toBe(entry.id);
      expect(chinese!.category, `Chinese category for ${entry.id}`).toBe(entry.category);
      expect(chinese!.related, `Chinese related ids for ${entry.id}`).toEqual(entry.related);
      expect(chinese!.aliases, `Chinese aliases for ${entry.id}`).toHaveLength(entry.aliases.length);
      expect(chinese!.term, `Chinese term for ${entry.id} must name the English term`).toContain(entry.term);
      expect(Boolean(chinese!.expansion), `Chinese expansion presence for ${entry.id}`).toBe(Boolean(entry.expansion));
      expect(entry.term.trim().length, `English term ${index}`).toBeGreaterThan(0);
      expect(chinese!.term.trim().length, `Chinese term ${index}`).toBeGreaterThan(0);
    }
  });

  it('uses unique ids and a known category', () => {
    const ids = new Set<string>();
    for (const entry of entries) {
      expect(entry.id, 'entry id').toMatch(/^[a-z0-9-]+$/);
      expect(ids.has(entry.id), `${entry.id} is duplicated`).toBe(false);
      ids.add(entry.id);
      expect(GLOSSARY_CATEGORY_ORDER, `${entry.id} has unknown category ${entry.category}`).toContain(entry.category);
    }
  });

  it('keeps the original first 25 ids and the stable category order after them', () => {
    const original = [
      'anchor',
      'anchor-free',
      'label-assignment',
      'tal',
      'dfl',
      'ciou',
      'iou',
      'nms',
      'end-to-end-detection',
      'letterbox',
      'stride',
      'panet-fpn',
      'sppf',
      'csp',
      'c2f-c3k2-c2psa',
      'map',
      'ema',
      'mosaic',
      're-parameterisation',
      'pgi-gelan',
      'area-attention',
      'hyperace',
      'musgd',
      'progloss-stal',
      'litert-webgpu',
    ];
    expect(entries.slice(0, original.length).map((entry) => entry.id)).toEqual(original);

    const rank = new Map(GLOSSARY_CATEGORY_ORDER.map((category, index) => [category, index]));
    const rest = entries.slice(original.length);
    for (let index = 1; index < rest.length; index += 1) {
      const previous = rest[index - 1];
      const current = rest[index];
      if (!previous || !current) throw new Error('glossary order index out of range');
      const previousRank = rank.get(previous.category) ?? -1;
      const currentRank = rank.get(current.category) ?? -1;
      expect(previousRank, `${previous.id} sorts after ${current.id}`).toBeLessThanOrEqual(currentRank);
      if (previousRank === currentRank) {
        expect(
          previous.term.toLowerCase() <= current.term.toLowerCase(),
          `${previous.id} (${previous.term}) should sort before ${current.id} (${current.term})`,
        ).toBe(true);
      }
    }
  });

  it('keeps titles and aliases unique within each locale', () => {
    expectUniqueNames(entries, 'English');
    expectUniqueNames(entriesZh, 'Chinese');
  });

  it('keeps the documented alias and related ranges', () => {
    for (const entry of entries) {
      expect(entry.aliases.length, `${entry.id} needs 3–5 aliases`).toBeGreaterThanOrEqual(3);
      expect(entry.aliases.length, `${entry.id} has too many aliases`).toBeLessThanOrEqual(5);
      expect(entry.related.length, `${entry.id} needs 2–5 related ids`).toBeGreaterThanOrEqual(2);
      expect(entry.related.length, `${entry.id} has too many related ids`).toBeLessThanOrEqual(5);
    }
    for (const [index, entry] of entries.entries()) {
      const chinese = entriesZh[index];
      expect(chinese?.aliases, `Chinese aliases for ${entry.id}`).toHaveLength(entry.aliases.length);
    }
  });

  it('links every related id back to an existing entry', () => {
    const ids = new Set(entries.map((entry) => entry.id));
    const chineseIds = new Set(entriesZh.map((entry) => entry.id));
    for (const entry of entries) {
      const related = entry.related;
      expect(Array.isArray(related), `${entry.id} needs a related array`).toBe(true);
      expect(new Set(related).size, `${entry.id} repeats a related id`).toBe(related.length);
      for (const id of related) {
        expect(ids.has(id), `${entry.id} links unknown id ${id}`).toBe(true);
        expect(chineseIds.has(id), `${entry.id} related id ${id} is missing in Chinese`).toBe(true);
        expect(id, `${entry.id} links itself`).not.toBe(entry.id);
      }
    }
  });

  it('keeps substantive bilingual bodies', () => {
    for (const [index, entry] of entries.entries()) {
      const chinese = entriesZh[index]!;
      const enLength = entry.body.trim().length;
      const zhLength = chinese.body.trim().length;
      expect(enLength, `English body for ${entry.id}`).toBeGreaterThan(40);
      expect(zhLength, `Chinese body for ${entry.id}`).toBeGreaterThan(40);
      expect(enLength, `English body for ${entry.id} is too short for the reference`).toBeGreaterThanOrEqual(240);
      expect(enLength, `English body for ${entry.id} is too long`).toBeLessThanOrEqual(560);
      expect(zhLength, `Chinese body for ${entry.id} is too short for the reference`).toBeGreaterThanOrEqual(160);
      expect(zhLength, `Chinese body for ${entry.id} is too long`).toBeLessThanOrEqual(420);
    }
  });

  it('covers the vocabulary the lessons depend on', () => {
    const ids = new Set(entries.map((entry) => entry.id));
    for (const id of MUST_COVER) {
      expect(ids.has(id), `missing must-cover entry ${id}`).toBe(true);
    }
  });

  it('does not describe the removed fine-tuning path', () => {
    for (const entry of entries) {
      const text = [entry.term, entry.expansion ?? '', entry.body].join(' ').toLowerCase();
      for (const phrase of REMOVED_FEATURE_PHRASES) {
        expect(text, `${entry.term} still mentions "${phrase}"`).not.toContain(phrase);
      }
    }
    for (const entry of entriesZh) {
      const text = [entry.term, entry.expansion ?? '', entry.body].join(' ');
      for (const phrase of REMOVED_FEATURE_PHRASES_ZH) {
        expect(text, `${entry.term} still mentions "${phrase}"`).not.toContain(phrase);
      }
    }
  });
});
