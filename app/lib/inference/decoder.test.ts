import { describe, expect, it } from 'vitest';
import { COCO_CLASSES } from '@/lib/inference/coco';
import { classifyLayout, decodeDetections, mergeOutputs } from '@/lib/inference/decoder';
import { letterboxParams } from '@/lib/vision';

const lb = letterboxParams(640, 640, 640);
const base = {
  labels: COCO_CLASSES.slice(),
  inputSize: 640,
  decoder: 'auto' as const,
  letterbox: lb,
  conf: 0.25,
  iou: 0.45,
  maxDet: 100,
};

function anchorFreeTensor(predictions: { cls: number; cx: number; cy: number; w: number; h: number; score: number }[]) {
  const anchors = 3;
  const channels = 4 + COCO_CLASSES.length;
  const data = new Float32Array(anchors * channels);
  predictions.forEach((prediction, index) => {
    data[0 * anchors + index] = prediction.cx;
    data[1 * anchors + index] = prediction.cy;
    data[2 * anchors + index] = prediction.w;
    data[3 * anchors + index] = prediction.h;
    data[(4 + prediction.cls) * anchors + index] = prediction.score;
  });
  return { data, dims: [1, channels, anchors] };
}

describe('decoder layouts', () => {
  it('recognises an anchor-free channels-first head', () => {
    const tensor = anchorFreeTensor([]);
    const layout = classifyLayout(tensor, 80);
    expect(layout?.layout).toBe('channelsFirst');
    expect(layout?.anchors).toBe(3);
  });

  it('recognises an end-to-end [1,300,6] head', () => {
    const layout = classifyLayout({ data: new Float32Array(1800), dims: [1, 300, 6] }, 80);
    expect(layout?.layout).toBe('end2end');
  });

  it('rejects an unknown output shape', () => {
    expect(classifyLayout({ data: new Float32Array(12), dims: [1, 3, 4] }, 80)).toBeNull();
  });

  it('honours the declared decoder instead of guessing from the shape', () => {
    // A 2-class raw head is six channels, which the shape heuristic alone would
    // mistake for a [1, 6, N] end-to-end head. The declared decoder wins.
    const raw = { data: new Float32Array(6 * 300), dims: [1, 6, 300] };
    expect(classifyLayout(raw, 2, 'yolov8')?.layout).toBe('channelsFirst');
    expect(classifyLayout(raw, 2, 'auto')?.layout).toBe('end2end');
    expect(classifyLayout({ data: new Float32Array(18), dims: [1, 300, 6] }, 80, 'end2end')?.layout).toBe('end2end');
    // The raw head cannot satisfy an end2end declaration, and a label list one
    // shorter than the head is rejected instead of shifting the class scores.
    expect(classifyLayout({ data: new Float32Array(84 * 3), dims: [1, 84, 3] }, 80, 'end2end')).toBeNull();
    expect(classifyLayout({ data: new Float32Array(84 * 3), dims: [1, 84, 3] }, 79, 'yolov8')).toBeNull();
    expect(classifyLayout({ data: new Float32Array(85 * 3), dims: [1, 85, 3] }, 80, 'yolov5')?.layout).toBe(
      'channelsFirst',
    );
  });

  it('merges split box + score outputs', () => {
    const anchors = 2;
    const boxes = { data: new Float32Array([10, 20, 30, 40, 50, 60, 70, 80]), dims: [1, 4, anchors] as const };
    const scores = { data: new Float32Array([0.9, 0.1]), dims: [1, 1, anchors] as const };
    const merged = mergeOutputs([
      { ...boxes, dims: [...boxes.dims] },
      { ...scores, dims: [...scores.dims] },
    ]);
    expect(merged.dims).toEqual([1, 5, anchors]);
    expect(merged.data[4 * anchors]).toBeCloseTo(0.9);
  });
});

describe('decodeDetections', () => {
  it('decodes an anchor-free detection and applies class filtering', () => {
    const tensor = anchorFreeTensor([{ cls: 2, cx: 320, cy: 240, w: 100, h: 80, score: 0.9 }]);
    const detections = decodeDetections([tensor], { ...base, classes: [2] });
    expect(detections).toHaveLength(1);
    expect(detections[0]!.label).toBe('car');
    expect(detections[0]!.x1).toBeCloseTo(270);
    expect(detections[0]!.y2).toBeCloseTo(280);
  });

  it('decodes a normalised channels-last head', () => {
    const anchors = 2;
    const channels = 4 + COCO_CLASSES.length;
    const data = new Float32Array(anchors * channels);
    data[0] = 0.5;
    data[1] = 0.5;
    data[2] = 0.25;
    data[3] = 0.25;
    data[4] = 0.8;
    const detections = decodeDetections([{ data, dims: [1, anchors, channels] }], base);
    expect(detections).toHaveLength(1);
    expect(detections[0]!.x1).toBeCloseTo(240);
  });

  it('decodes the YOLO26 end-to-end head', () => {
    const data = new Float32Array(300 * 6);
    data.set([100, 120, 200, 220, 0.91, 0], 0);
    data.set([300, 300, 400, 420, 0.8, 2], 6);
    const detections = decodeDetections([{ data, dims: [1, 300, 6] }], { ...base, decoder: 'end2end' });
    expect(detections).toHaveLength(2);
    expect(detections[0]!.label).toBe('person');
    expect(detections[1]!.label).toBe('car');
  });

  it('refuses a raw head when the model declares an end2end decoder', () => {
    const tensor = anchorFreeTensor([{ cls: 0, cx: 320, cy: 240, w: 100, h: 80, score: 0.9 }]);
    expect(() => decodeDetections([tensor], { ...base, decoder: 'end2end' })).toThrowError(/end2end decoder/);
  });

  it('refuses a label list that does not match the declared raw head', () => {
    const tensor = anchorFreeTensor([{ cls: 0, cx: 320, cy: 240, w: 100, h: 80, score: 0.9 }]);
    expect(() =>
      decodeDetections([tensor], { ...base, decoder: 'yolov8', labels: COCO_CLASSES.slice(1) }),
    ).toThrowError(/yolov8 decoder/);
  });

  it('maps boxes back to the source pixels through a padded letterbox', () => {
    // A 1280x720 frame letterboxed into 640px: scale 0.5, 140px of top/bottom
    // padding. Undoing that is the whole point of the decoder, and it used to be
    // untested because every fixture used a square source with no padding.
    const letterbox = letterboxParams(1280, 720, 640);
    expect(letterbox.scale).toBeCloseTo(0.5, 5);
    expect(letterbox.padY).toBeCloseTo(140, 5);

    const tensor = anchorFreeTensor([{ cls: 0, cx: 320, cy: 320, w: 100, h: 100, score: 0.9 }]);
    const detections = decodeDetections([tensor], { ...base, letterbox });
    expect(detections).toHaveLength(1);
    // (320 - 0) / 0.5 = 640 and (320 - 140) / 0.5 = 360.
    expect(detections[0]!.x1).toBeCloseTo((270 - 0) / 0.5, 3);
    expect(detections[0]!.y1).toBeCloseTo((270 - 140) / 0.5, 3);
    expect(detections[0]!.x2).toBeCloseTo((370 - 0) / 0.5, 3);
    expect(detections[0]!.y2).toBeCloseTo((370 - 140) / 0.5, 3);
  });

  it('drops a box that lies entirely inside the letterbox padding', () => {
    const letterbox = letterboxParams(1280, 720, 640);
    const tensor = anchorFreeTensor([{ cls: 0, cx: 320, cy: 60, w: 100, h: 20, score: 0.9 }]);
    // cy=60 is inside the 140px top pad; clamping collapses the box to zero height.
    expect(decodeDetections([tensor], { ...base, letterbox })).toHaveLength(0);
  });

  it('suppresses overlapping anchors of the same class', () => {
    const tensor = anchorFreeTensor([
      { cls: 0, cx: 320, cy: 320, w: 100, h: 100, score: 0.9 },
      { cls: 0, cx: 322, cy: 318, w: 100, h: 100, score: 0.8 },
      { cls: 1, cx: 320, cy: 320, w: 100, h: 100, score: 0.7 },
    ]);
    const detections = decodeDetections([tensor], base);
    // Two classes may overlap; two anchors of one class may not.
    expect(detections).toHaveLength(2);
    expect(detections[0]!.conf).toBeGreaterThan(detections[1]!.conf);
    expect(new Set(detections.map((detection) => detection.cls)).size).toBe(2);
  });

  it('multiplies objectness into the score of a v5-style head', () => {
    const labels = COCO_CLASSES.slice();
    const anchors = 2;
    const channels = labels.length + 5;
    const data = new Float32Array(anchors * channels);
    const write = (anchor: number, cls: number, objectness: number, score: number): void => {
      data[0 * anchors + anchor] = 320;
      data[1 * anchors + anchor] = 320;
      data[2 * anchors + anchor] = 100;
      data[3 * anchors + anchor] = 100;
      data[4 * anchors + anchor] = objectness;
      data[(5 + cls) * anchors + anchor] = score;
    };
    write(0, 3, 0.5, 0.8);
    write(1, 0, 0, 0.9);

    const detections = decodeDetections([{ data, dims: [1, channels, anchors] }], base);
    expect(detections).toHaveLength(1);
    expect(detections[0]!.label).toBe('motorcycle');
    expect(detections[0]!.conf).toBeCloseTo(0.4, 5);
  });

  it('filters low-confidence and degenerate boxes', () => {
    const data = new Float32Array(300 * 6);
    data.set([100, 120, 200, 220, 0.1, 0], 0);
    data.set([50, 50, 50.2, 50.2, 0.9, 1], 6);
    expect(decodeDetections([{ data, dims: [1, 300, 6] }], base)).toHaveLength(0);
  });
});
