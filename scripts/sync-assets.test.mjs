import { describe, expect, it } from 'vitest';
import {
  entryInScope,
  isLitertFile,
  litertFileOf,
  litertNamesToPrune,
  lockedLitertParts,
  parseModelOverride,
  presentModelIds,
  profileModelIds,
} from './asset-rules.mjs';

const LOCK = {
  files: [
    { path: 'public/litert/yolo11n.tflite' },
    { path: 'public/litert/yolo11n-cls.tflite' },
    { path: 'public/litert/yolo11s.tflite.part-00' },
    { path: 'public/litert/yolo11s.tflite.part-01' },
    { path: '.assets-pt/yolo11n.pt' },
  ],
};

describe('LiteRT file names', () => {
  it('accepts whole graphs and parts only', () => {
    expect(isLitertFile('yolo11n.tflite')).toBe(true);
    expect(isLitertFile('yolo11s.tflite.part-00')).toBe(true);
    expect(isLitertFile('manifest.json')).toBe(false);
    expect(isLitertFile('yolo11s.bin.part-00')).toBe(false);
    expect(isLitertFile('wasm')).toBe(false);
  });

  it('parses the model id and part index', () => {
    expect(litertFileOf('yolo11n.tflite')).toEqual({ id: 'yolo11n', part: null });
    expect(litertFileOf('yolo11s.tflite.part-01')).toEqual({ id: 'yolo11s', part: 1 });
    expect(litertFileOf('yolo11n-cls.tflite')).toEqual({ id: 'yolo11n-cls', part: null });
    expect(litertFileOf('manifest.json')).toBeNull();
  });
});

describe('lock name sets', () => {
  it('groups the published names by model id', () => {
    const parts = lockedLitertParts(LOCK);
    expect([...parts.keys()].sort()).toEqual(['yolo11n', 'yolo11n-cls', 'yolo11s']);
    expect([...parts.get('yolo11s')]).toEqual(['yolo11s.tflite.part-00', 'yolo11s.tflite.part-01']);
    expect([...parts.get('yolo11n')]).toEqual(['yolo11n.tflite']);
  });

  it('tolerates a missing or malformed lock', () => {
    expect(lockedLitertParts(null).size).toBe(0);
    expect(lockedLitertParts({ files: [{ path: 42 }, { path: 'public/litert/manifest.json' }] }).size).toBe(0);
  });

  it('prunes exactly the LiteRT names the lock does not pin', () => {
    const staged = [
      'yolo11n.tflite',
      'yolo11n-cls.tflite',
      'yolo11s.tflite.part-00',
      'yolo11s.tflite.part-01',
      'yolo11s.tflite.part-02',
      'yolo11n-old.tflite',
      'manifest.json',
      'wasm',
    ];
    expect(litertNamesToPrune(staged, LOCK).sort()).toEqual(['yolo11n-old.tflite', 'yolo11s.tflite.part-02']);
  });
});

describe('model selection', () => {
  it('parses a YOLO_MODELS override and ignores blanks', () => {
    expect(parseModelOverride(undefined)).toEqual([]);
    expect(parseModelOverride('')).toEqual([]);
    expect(parseModelOverride(' yolo11n, yolo26n-depth ,')).toEqual(['yolo11n', 'yolo26n-depth']);
  });

  it('selects present ids from checkpoint file names', () => {
    expect([...presentModelIds(['yolo11n.pt', 'yolo11n-pose.pt', 'notes.txt'])]).toEqual(['yolo11n', 'yolo11n-pose']);
    expect(presentModelIds([]).size).toBe(0);
  });

  it('reads a named profile and rejects an unknown one', () => {
    const inventory = { profiles: { dev: ['yolo11n', 'yolo11n-pose'], release: ['yolo11n'] } };
    expect([...profileModelIds(inventory, 'dev')]).toEqual(['yolo11n', 'yolo11n-pose']);
    expect(() => profileModelIds(inventory, 'nope')).toThrow(/unknown profile/);
    expect(() => profileModelIds({}, 'dev')).toThrow(/unknown profile/);
  });

  it('scopes lock paths to the selected ids', () => {
    const selected = new Set(['yolo11n']);
    expect(entryInScope('public/litert/yolo11n.tflite', selected)).toBe(true);
    expect(entryInScope('.assets-pt/yolo11n.pt', selected)).toBe(true);
    expect(entryInScope('public/litert/yolo11s.tflite.part-00', selected)).toBe(false);
    expect(entryInScope('.assets-pt/yolo11s.pt', selected)).toBe(false);
    expect(entryInScope('public/litert/manifest.json', selected)).toBe(true);
    expect(entryInScope('public/litert/yolo11s.tflite', null)).toBe(true);
  });
});
