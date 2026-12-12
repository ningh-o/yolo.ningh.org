import { describe, expect, it } from 'vitest';
import { COCO_CLASSES, COCO_CLASSES_ZH, cocoLabel, isCocoLabelSet } from '@/lib/inference/coco';
import type { Detection } from '@/lib/types';
import { canReuseCachedEngine } from './detector';
import {
  activeClassFilter,
  boxLabel,
  containRect,
  DEFAULT_MAX_DETECTIONS,
  DEFAULT_PRESET_ID,
  defaultMaxDetections,
  detectionsFilename,
  detectionsJson,
  FpsMeter,
  filterDetections,
  formatMs,
  isDeadEngineError,
  isLiveSource,
  keyboardCommand,
  LOCAL_SELECTION_PREFIX,
  loadErrorAdvice,
  maxDetectionsForTaskChange,
  mirroredFacing,
  OBB_DEFAULT_MAX_DETECTIONS,
  parsePlaygroundQuery,
  projectBox,
  resolvePresetModel,
  resolveSelectionId,
  shouldMirror,
  snapshotFilename,
  sortByConfidence,
  sourceKindForMime,
} from './lib';

function det(partial: Partial<Detection> = {}): Detection {
  return { cls: 0, label: 'person', conf: 0.87, x1: 0, y1: 0, x2: 10, y2: 10, ...partial };
}

describe('contain mapping', () => {
  it('fits a landscape source with vertical padding', () => {
    const rect = containRect(1280, 720, 1000, 1000);
    expect(rect.scale).toBeCloseTo(1000 / 1280);
    expect(rect.w).toBeCloseTo(1000);
    expect(rect.h).toBeCloseTo(562.5);
    expect(rect.x).toBeCloseTo(0);
    expect(rect.y).toBeCloseTo(218.75);
  });

  it('fits a portrait source with horizontal padding', () => {
    const rect = containRect(810, 1080, 1000, 1000);
    expect(rect.scale).toBeCloseTo(1000 / 1080);
    expect(rect.w).toBeCloseTo(750);
    expect(rect.x).toBeCloseTo(125);
    expect(rect.y).toBeCloseTo(0);
  });

  it('returns an empty rect for degenerate dimensions', () => {
    expect(containRect(0, 100, 500, 500)).toEqual({ x: 0, y: 0, w: 0, h: 0, scale: 0 });
    expect(containRect(100, 100, 0, 500)).toEqual({ x: 0, y: 0, w: 0, h: 0, scale: 0 });
  });

  it('projects source pixels onto the rect', () => {
    const rect = containRect(100, 50, 200, 200); // scale 2, y offset 50
    expect(projectBox(det({ x1: 10, y1: 5, x2: 30, y2: 20 }), rect, false)).toEqual({
      x1: 20,
      y1: 60,
      x2: 60,
      y2: 90,
    });
  });

  it('mirrors boxes with the frame for a front camera', () => {
    const rect = containRect(100, 100, 100, 100);
    const box = projectBox(det({ x1: 10, y1: 10, x2: 30, y2: 40 }), rect, true);
    expect(box.x1).toBe(70);
    expect(box.x2).toBe(90);
    expect(box.y1).toBe(10);
    expect(box.y2).toBe(40);
  });
});

describe('source mime types', () => {
  it('accepts images and videos only, so a rejected drop clears the live source', () => {
    expect(sourceKindForMime('image/png')).toBe('image');
    expect(sourceKindForMime('image/jpeg')).toBe('image');
    expect(sourceKindForMime('video/mp4')).toBe('video');
    expect(sourceKindForMime('application/pdf')).toBeNull();
    expect(sourceKindForMime('text/plain')).toBeNull();
    expect(sourceKindForMime('')).toBeNull();
  });
});

describe('labels and mirroring', () => {
  it('rounds confidence and appends track ids', () => {
    expect(boxLabel(det({ conf: 0.874 }), false)).toBe('person 87%');
    expect(boxLabel(det({ conf: 0.874, trackId: 4 }), true)).toBe('#4 person 87%');
    expect(boxLabel(det({ conf: 0.874 }), true)).toBe('person 87%');
    // A display name (Chinese COCO in zh mode) replaces the checkpoint name.
    expect(boxLabel(det({ conf: 0.874, trackId: 4 }), true, '人')).toBe('#4 人 87%');
  });

  it('mirrors only the front camera', () => {
    expect(shouldMirror('webcam', 'user')).toBe(true);
    expect(shouldMirror('webcam', 'environment')).toBe(false);
    expect(shouldMirror('video', 'user')).toBe(false);
    expect(shouldMirror('image', 'user')).toBe(false);
    expect(shouldMirror(null, 'user')).toBe(false);
    expect(mirroredFacing('user')).toBe('environment');
    expect(mirroredFacing('environment')).toBe('user');
  });

  it('treats video and webcam as continuous sources', () => {
    expect(isLiveSource('video')).toBe(true);
    expect(isLiveSource('webcam')).toBe(true);
    expect(isLiveSource('image')).toBe(false);
  });
});

describe('class filtering', () => {
  it('sends no filter when nothing is hidden', () => {
    expect(activeClassFilter(80, new Set())).toBeNull();
  });

  it('omits hidden classes', () => {
    expect(activeClassFilter(4, new Set([1, 3]))).toEqual([0, 2]);
  });

  it('reports an empty filter when every class is hidden', () => {
    expect(activeClassFilter(3, new Set([0, 1, 2]))).toEqual([]);
  });

  it('drops hidden detections and keeps the rest in order', () => {
    const list = [det({ cls: 0 }), det({ cls: 2 }), det({ cls: 2, conf: 0.5 })];
    expect(filterDetections(list, new Set([2]))).toHaveLength(1);
    expect(filterDetections(list, new Set([2]))[0]!.cls).toBe(0);
    expect(filterDetections(list, new Set())).toEqual(list);
  });

  it('sorts by confidence without mutating the input', () => {
    const list = [det({ conf: 0.2 }), det({ conf: 0.9 }), det({ conf: 0.5 })];
    expect(sortByConfidence(list).map((item) => item.conf)).toEqual([0.9, 0.5, 0.2]);
    expect(list[0]!.conf).toBe(0.2);
  });
});

describe('task-specific detection defaults', () => {
  it('uses a lower default cap only for OBB', () => {
    expect(defaultMaxDetections('obb')).toBe(OBB_DEFAULT_MAX_DETECTIONS);
    expect(OBB_DEFAULT_MAX_DETECTIONS).toBeLessThan(DEFAULT_MAX_DETECTIONS);
    for (const task of ['detect', 'pose', 'seg', 'cls', 'sem', 'depth'] as const) {
      expect(defaultMaxDetections(task)).toBe(DEFAULT_MAX_DETECTIONS);
    }
  });

  it('carries untouched defaults in both directions', () => {
    expect(maxDetectionsForTaskChange(DEFAULT_MAX_DETECTIONS, 'detect', 'obb')).toBe(OBB_DEFAULT_MAX_DETECTIONS);
    expect(maxDetectionsForTaskChange(OBB_DEFAULT_MAX_DETECTIONS, 'obb', 'detect')).toBe(DEFAULT_MAX_DETECTIONS);
  });

  it('preserves custom values and same-task settings', () => {
    expect(maxDetectionsForTaskChange(75, 'detect', 'obb')).toBe(75);
    expect(maxDetectionsForTaskChange(75, 'obb', 'detect')).toBe(75);
    expect(maxDetectionsForTaskChange(100, 'obb', 'detect')).toBe(100);
    expect(maxDetectionsForTaskChange(40, 'detect', 'obb')).toBe(40);
    expect(maxDetectionsForTaskChange(100, 'obb', 'obb')).toBe(100);
  });
});

describe('rolling FPS', () => {
  it('needs two samples before reporting a rate', () => {
    const meter = new FpsMeter(1000);
    expect(meter.fps(0)).toBe(0);
    meter.record(100);
    expect(meter.fps(100)).toBe(0);
  });

  it('measures completed frames per second', () => {
    const meter = new FpsMeter(1000);
    for (let index = 0; index < 11; index++) meter.record(index * 50); // 20 fps
    expect(meter.fps(500)).toBeCloseTo(20, 5);
  });

  it('forgets samples outside the window', () => {
    const meter = new FpsMeter(200);
    meter.record(0);
    for (let index = 0; index < 5; index++) meter.record(1000 + index * 100);
    expect(meter.fps(1400)).toBeCloseTo(10, 5);
  });

  it('resets cleanly', () => {
    const meter = new FpsMeter();
    meter.record(0);
    meter.record(16);
    meter.reset();
    expect(meter.fps(32)).toBe(0);
  });
});

describe('formatting', () => {
  it('formats milliseconds and rejects nonsense', () => {
    expect(formatMs(12.345)).toBe('12.3 ms');
    expect(formatMs(Number.NaN)).toBe('—');
    expect(formatMs(-1)).toBe('—');
  });

  it('builds a filesystem-safe snapshot name', () => {
    const stamp = Date.UTC(2026, 0, 2, 3, 4, 5);
    expect(snapshotFilename(stamp)).toBe('yolo-playground-2026-01-02T03-04-05.png');
  });
});

describe('keyboard shortcuts', () => {
  it('maps space, r and s on the document body', () => {
    expect(keyboardCommand({ key: ' ', target: null })).toBe('toggle-pause');
    expect(keyboardCommand({ key: 'r', target: null })).toBe('reset');
    expect(keyboardCommand({ key: 'R', target: null })).toBe('reset');
    expect(keyboardCommand({ key: 's', target: null })).toBe('snapshot');
    expect(keyboardCommand({ key: 'x', target: null })).toBeNull();
  });

  it('ignores modifiers so browser shortcuts keep working', () => {
    expect(keyboardCommand({ key: 's', target: null, metaKey: true })).toBeNull();
    expect(keyboardCommand({ key: 'r', target: null, ctrlKey: true })).toBeNull();
  });

  it('stays out of text entry and focused buttons', () => {
    const input = document.createElement('input');
    const textarea = document.createElement('textarea');
    const button = document.createElement('button');
    expect(keyboardCommand({ key: ' ', target: input })).toBeNull();
    expect(keyboardCommand({ key: 's', target: textarea })).toBeNull();
    expect(keyboardCommand({ key: ' ', target: button })).toBeNull();
    // Letters still reach the shortcuts when a button merely has focus.
    expect(keyboardCommand({ key: 'r', target: button })).toBe('reset');
  });
});

describe('query parsing', () => {
  it('reads a model parameter', () => {
    expect(parsePlaygroundQuery('?model=yolo11s')).toEqual({ model: 'yolo11s', backend: 'auto' });
    expect(parsePlaygroundQuery('?model=yolo11s&backend=wasm')).toEqual({ model: 'yolo11s', backend: 'wasm' });
  });

  it('tolerates missing, blank and unrelated parameters', () => {
    expect(parsePlaygroundQuery('')).toEqual({ model: null, backend: 'auto' });
    expect(parsePlaygroundQuery('?model=%20')).toEqual({ model: null, backend: 'auto' });
    expect(parsePlaygroundQuery('?foo=bar')).toEqual({ model: null, backend: 'auto' });
    // Only the documented value pins the CPU runtime; anything else stays auto.
    expect(parsePlaygroundQuery('?backend=gpu')).toEqual({ model: null, backend: 'auto' });
    expect(parsePlaygroundQuery('?backend=WASM')).toEqual({ model: null, backend: 'wasm' });
  });

  it('resolves preset ids, file names and unknown values', () => {
    expect(resolvePresetModel('yolo11n').id).toBe('yolo11n');
    // Old links named the exported file; the id still resolves.
    expect(resolvePresetModel('yolo26s.onnx').id).toBe('yolo26s');
    expect(resolvePresetModel('yolo26s.tflite').id).toBe('yolo26s');
    expect(resolvePresetModel(null).id).toBe(DEFAULT_PRESET_ID);
    expect(DEFAULT_PRESET_ID).toBe('yolo11n');
    expect(resolvePresetModel('not-a-model').id).toBe(DEFAULT_PRESET_ID);
  });
});

describe('deep links and error classification', () => {
  it('parses local:, preset, task-head and file-shaped model ids', () => {
    expect(resolveSelectionId(`${LOCAL_SELECTION_PREFIX}abc-123`)).toEqual({ kind: 'local', id: 'abc-123' });
    expect(resolveSelectionId('local:')).toBeNull();
    expect(resolveSelectionId('yolo11s')).toEqual({ kind: 'preset', id: 'yolo11s' });
    expect(resolveSelectionId('yolo11n-pose')).toEqual({ kind: 'preset', id: 'yolo11n-pose' });
    expect(resolveSelectionId('yolo26s.onnx')).toEqual({ kind: 'preset', id: 'yolo26s' });
    // An unknown id is reported as unresolved so the page can fall back with a notice.
    expect(resolveSelectionId('not-a-model')).toBeNull();
    expect(resolveSelectionId(null)).toBeNull();
    expect(resolveSelectionId('  ')).toBeNull();
  });

  it('treats a crashed or silent worker and a missing resident model as dead', () => {
    expect(isDeadEngineError('The inference worker crashed.')).toBe(true);
    expect(isDeadEngineError('The inference worker crashed. Reload the model to continue.')).toBe(true);
    expect(isDeadEngineError('The model stopped responding; reload it to continue.')).toBe(true);
    expect(isDeadEngineError('Load a model before running inference.')).toBe(true);
    expect(isDeadEngineError('Could not download yolo11n.tflite (network).')).toBe(false);
  });

  it('matches advice to the failure instead of always suggesting a .pt import', () => {
    expect(loadErrorAdvice('Could not download yolo11n.tflite (network).')).toBe('retry');
    expect(loadErrorAdvice('Could not load the LiteRT model inventory. Check your connection and try again.')).toBe(
      'retry',
    );
    expect(loadErrorAdvice('Loading the model stalled. Check the connection and retry.')).toBe('retry');
    expect(loadErrorAdvice('The compiled LiteRT bytes for this model are missing. Compile it again.')).toBe('zoo');
    expect(loadErrorAdvice('That compiled model is no longer stored in this browser.')).toBe('zoo');
    expect(loadErrorAdvice('Not enough storage in this browser for this compiled model.')).toBe('zoo');
    expect(loadErrorAdvice('yolo11n.tflite is not part of this build.')).toBe('zoo');
    expect(loadErrorAdvice('Unknown preset "nope".')).toBe('zoo');
    expect(loadErrorAdvice('Something unexpected happened.')).toBeNull();
  });
});

describe('detections export', () => {
  it('maps labels, scores and source-pixel boxes, with keypoints and OBB when present', () => {
    const plain = det({ cls: 0, label: 'person', conf: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 });
    const posed = det({
      cls: 0,
      label: 'person',
      conf: 0.8,
      x1: 0,
      y1: 0,
      x2: 10,
      y2: 10,
      keypoints: [
        { x: 3, y: 4, score: 0.7 },
        { x: 5, y: 6, score: 0.2 },
      ],
    });
    const obb = det({
      cls: 8,
      label: 'ship',
      conf: 0.6,
      x1: 0,
      y1: 0,
      x2: 4,
      y2: 4,
      obb: { cx: 2, cy: 2, w: 4, h: 4, angle: 0.5, corners: [{ x: 0, y: 0 }] },
    });
    const exported = detectionsJson([plain, posed, obb], 640, 480);
    expect(exported.width).toBe(640);
    expect(exported.height).toBe(480);
    expect(exported.detections[0]).toEqual({
      label: 'person',
      score: 0.9,
      box: { x1: 1, y1: 2, x2: 30, y2: 40 },
    });
    expect(exported.detections[1]!.keypoints).toEqual([
      { x: 3, y: 4, score: 0.7 },
      { x: 5, y: 6, score: 0.2 },
    ]);
    expect(exported.detections[2]!.obb).toMatchObject({ cx: 2, cy: 2, w: 4, h: 4, angle: 0.5 });
    expect(exported.detections[0]!.obb).toBeUndefined();
  });

  it('names the JSON file like the PNG snapshot', () => {
    const stamp = Date.UTC(2026, 0, 2, 3, 4, 5);
    expect(detectionsFilename(stamp)).toBe('yolo-detections-2026-01-02T03-04-05.json');
    expect(snapshotFilename(stamp)).toBe('yolo-playground-2026-01-02T03-04-05.png');
  });
});

describe('Chinese COCO labels', () => {
  it('keeps both maps at 80 non-empty entries', () => {
    expect(COCO_CLASSES).toHaveLength(80);
    expect(COCO_CLASSES_ZH).toHaveLength(80);
    for (const name of COCO_CLASSES_ZH) expect(name.trim().length).toBeGreaterThan(0);
  });

  it('translates a class index and leaves English alone', () => {
    expect(cocoLabel(0, 'en')).toBe('person');
    expect(cocoLabel(0, 'zh')).toBe('人');
    expect(cocoLabel(79, 'zh')).toBe(COCO_CLASSES_ZH[79]);
    expect(cocoLabel(80, 'zh')).toBe('80');
  });

  it('recognises the COCO vocabulary in graph order only', () => {
    expect(isCocoLabelSet(COCO_CLASSES)).toBe(true);
    // A pose head carries only the single `person` class.
    expect(isCocoLabelSet(['person'])).toBe(true);
    expect(isCocoLabelSet(['plane', 'ship'])).toBe(false);
    expect(isCocoLabelSet(['tench', 'goldfish'])).toBe(false);
    expect(isCocoLabelSet(['depth'])).toBe(false);
    expect(isCocoLabelSet([])).toBe(false);
  });
});

describe('playground engine cache', () => {
  const requestKey = 'preset:yolo11n:auto';
  const modelKey = 'preset:yolo11n';

  it('reuses a cached load only for the same request and the same resident model', () => {
    expect(canReuseCachedEngine(requestKey, requestKey, modelKey, modelKey)).toBe(true);
    expect(canReuseCachedEngine(requestKey, requestKey, null, modelKey)).toBe(false);
    expect(canReuseCachedEngine(requestKey, requestKey, 'preset:yolo26n', modelKey)).toBe(false);
    expect(canReuseCachedEngine(null, requestKey, modelKey, modelKey)).toBe(false);
  });

  it('does not compare the backend-bearing request key with the resident key', () => {
    // The regression this guards: `residentKey === key` can never hold because
    // the request key ends in `:auto` and the resident key does not.
    expect(canReuseCachedEngine(requestKey, requestKey, requestKey, modelKey)).toBe(false);
    expect(canReuseCachedEngine(requestKey, requestKey, modelKey, requestKey)).toBe(false);
  });
});
