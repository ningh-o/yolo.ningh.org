import { describe, expect, it } from 'vitest';
import { findPreset, PRESET_FAMILIES, PRESET_MODELS, presetsForFamily } from '@/lib/model-catalog';

describe('runtime catalog', () => {
  it('contains four families x five sizes', () => {
    expect(PRESET_FAMILIES).toHaveLength(4);
    expect(PRESET_MODELS).toHaveLength(20);
    for (const family of ['yolov5', 'yolov8', 'yolo11', 'yolo26'] as const) {
      expect(presetsForFamily(family)).toHaveLength(5);
    }
  });

  it('has unique ids and files', () => {
    expect(new Set(PRESET_MODELS.map((model) => model.id)).size).toBe(20);
    expect(new Set(PRESET_MODELS.map((model) => model.file)).size).toBe(20);
  });

  it('points every preset at a 640 LiteRT file and a secure checkpoint URL', () => {
    for (const model of PRESET_MODELS) {
      expect(model.inputSize).toBe(640);
      expect(model.file).toMatch(/\.tflite$/);
      expect(model.ptUrl).toMatch(/^https:\/\//);
      // Every checkpoint link comes from the same published release.
      expect(model.ptUrl).toContain('/download/v8.4.0/');
      expect(model.ptUrl.endsWith(`${model.id}.pt`)).toBe(true);
      expect(model.paramsM).toBeGreaterThan(0);
      expect(model.gflops).toBeGreaterThan(0);
      expect(model.map5095).toBeGreaterThan(30);
      expect(model.license).toBe('AGPL-3.0');
      expect(model.note === undefined || typeof model.note === 'string').toBe(true);
    }
  });

  it('dates every family with the year its checkpoints were published', () => {
    const years = Object.fromEntries(PRESET_FAMILIES.map((family) => [family.id, family.year]));
    expect(years).toEqual({ yolov5: '2020', yolov8: '2023', yolo11: '2024', yolo26: '2026' });
  });

  it('resolves ids', () => {
    // The shipped v26 LiteRT graphs keep the raw head even though the family is
    // trained end-to-end; the decoder column must describe the published graph.
    expect(findPreset('yolo26n')?.decoder).toBe('yolov8');
    expect(findPreset('yolov8n')?.decoder).toBe('yolov8');
    expect(findPreset('missing')).toBeUndefined();
  });
});
