import { describe, expect, it } from 'vitest';
import type { Letterbox } from '@/lib/vision';
import type { OutputTensor } from './decoder';
import { headAnchors, OBB_CHANNELS, POSE_CHANNELS, SEG_MASK_CHANNELS } from './litert-assets';
import { decodeTaskHead, POSE_KEYPOINT_COUNT, probIou, smoothDepthRange, taskDecodeTransferables } from './task-decode';

const SIZE = 640;
const ANCHORS = headAnchors(SIZE);

/** A 640→640 letterbox for a 1280×640 source: padding sits above and below. */
const WIDE_LETTERBOX: Letterbox = {
  scale: 0.5,
  padX: 0,
  padY: 160,
  size: SIZE,
  srcWidth: 1280,
  srcHeight: 640,
};

const BASE_OPTS = {
  labels: ['person'],
  inputSize: SIZE,
  letterbox: { scale: 1, padX: 0, padY: 0, size: SIZE, srcWidth: SIZE, srcHeight: SIZE },
  conf: 0.25,
  iou: 0.45,
  maxDet: 100,
};

/** A channel-first head tensor with the given anchors zero-filled. */
function headTensor(
  channels: number,
  anchors: number,
): { tensor: OutputTensor; set: (c: number, a: number, v: number) => void } {
  const data = new Float32Array(channels * anchors);
  return {
    tensor: { data, dims: [1, channels, anchors] },
    set: (channel, anchor, value) => {
      data[channel * anchors + anchor] = value;
    },
  };
}

describe('decodeTaskHead · pose', () => {
  it('decodes one person with 17 unletterboxed keypoints', () => {
    const { tensor, set } = headTensor(POSE_CHANNELS, ANCHORS);
    // Box centred at (320, 320) in letterbox px; conf 0.9; keypoints on a line.
    set(0, 0, 320);
    set(1, 0, 320);
    set(2, 0, 100);
    set(3, 0, 100);
    set(4, 0, 0.9);
    for (let k = 0; k < POSE_KEYPOINT_COUNT; k++) {
      set(5 + k * 3, 0, 100 + k);
      set(5 + k * 3 + 1, 0, 200 + k);
      set(5 + k * 3 + 2, 0, 0.95);
    }
    const outcome = decodeTaskHead('pose', [tensor], { ...BASE_OPTS, letterbox: WIDE_LETTERBOX });
    expect(outcome.extras).toBeUndefined();
    expect(outcome.detections).toHaveLength(1);
    const det = outcome.detections[0]!;
    // Letterbox (x, y) → source ((x - 0) / 0.5, (y - 160) / 0.5).
    expect(det.x1).toBeCloseTo(540);
    expect(det.y1).toBeCloseTo(220);
    expect(det.x2).toBeCloseTo(740);
    expect(det.y2).toBeCloseTo(420);
    expect(det.keypoints).toHaveLength(POSE_KEYPOINT_COUNT);
    expect(det.keypoints![0]!.x).toBeCloseTo(200);
    expect(det.keypoints![0]!.y).toBeCloseTo(80);
    expect(det.keypoints![0]!.score).toBeCloseTo(0.95, 5);
  });

  it('scales normalized 0-1 exports up to letterbox pixels', () => {
    // The bundled LiteRT graphs emit normalized coordinates even for the
    // detector heads; decoder.ts uses the same max<=2 heuristic.
    const { tensor, set } = headTensor(POSE_CHANNELS, ANCHORS);
    set(0, 0, 0.5);
    set(1, 0, 0.5);
    set(2, 0, 0.25);
    set(3, 0, 0.25);
    set(4, 0, 0.9);
    for (let k = 0; k < POSE_KEYPOINT_COUNT; k++) {
      set(5 + k * 3, 0, 0.4);
      set(5 + k * 3 + 1, 0, 0.6);
      set(5 + k * 3 + 2, 0, 0.9);
    }
    const outcome = decodeTaskHead('pose', [tensor], BASE_OPTS); // identity letterbox, 640px source
    const det = outcome.detections[0]!;
    expect(det.x1).toBeCloseTo(240); // (0.5 - 0.125) * 640
    expect(det.x2).toBeCloseTo(400);
    expect(det.keypoints![0]!.x).toBeCloseTo(256);
    expect(det.keypoints![0]!.y).toBeCloseTo(384);
  });

  it('drops anchors below the confidence threshold and runs NMS', () => {
    const { tensor, set } = headTensor(POSE_CHANNELS, ANCHORS);
    // Two near-identical anchors above conf, one below.
    for (const [anchor, conf, x] of [
      [0, 0.9, 100],
      [1, 0.8, 102],
      [2, 0.1, 500],
    ] as const) {
      set(0, anchor, x);
      set(1, anchor, 100);
      set(2, anchor, 20);
      set(3, anchor, 20);
      set(4, anchor, conf);
      for (let k = 0; k < POSE_KEYPOINT_COUNT; k++) set(5 + k * 3, anchor, 10);
    }
    const outcome = decodeTaskHead('pose', [tensor], BASE_OPTS);
    expect(outcome.detections).toHaveLength(1);
    expect(outcome.detections[0]!.conf).toBeCloseTo(0.9);
  });

  it('rejects a wrong channel count instead of guessing', () => {
    const { tensor } = headTensor(POSE_CHANNELS + 1, ANCHORS);
    expect(() => decodeTaskHead('pose', [tensor], BASE_OPTS)).toThrow(/pose head/);
  });
});

describe('decodeTaskHead · obb', () => {
  const labels = Array.from({ length: 15 }, (_, i) => `dota-${i}`);

  it('decodes a rotated box into corners in source pixels', () => {
    const { tensor, set } = headTensor(OBB_CHANNELS, ANCHORS);
    set(0, 0, 320);
    set(1, 0, 320);
    set(2, 0, 100);
    set(3, 0, 50);
    set(4 + 7, 0, 0.8); // class 7 wins
    set(OBB_CHANNELS - 1, 0, Math.PI / 2); // 90°: width and height swap
    const outcome = decodeTaskHead('obb', [tensor], { ...BASE_OPTS, labels });
    expect(outcome.detections).toHaveLength(1);
    const det = outcome.detections[0]!;
    expect(det.cls).toBe(7);
    expect(det.label).toBe('dota-7');
    expect(det.obb).toBeDefined();
    expect(det.obb!.corners).toHaveLength(4);
    // Rotated 90°: the envelope is 50 wide, 100 high.
    expect(det.x2 - det.x1).toBeCloseTo(50);
    expect(det.y2 - det.y1).toBeCloseTo(100);
  });

  it('honours the class filter', () => {
    const { tensor, set } = headTensor(OBB_CHANNELS, ANCHORS);
    set(0, 0, 320);
    set(1, 0, 320);
    set(2, 0, 40);
    set(3, 0, 40);
    set(4 + 3, 0, 0.9);
    set(OBB_CHANNELS - 1, 0, 0);
    const outcome = decodeTaskHead('obb', [tensor], { ...BASE_OPTS, labels, classes: [5] });
    expect(outcome.detections).toHaveLength(0);
  });

  it('suppresses on rotated boxes, not axis-aligned envelopes', () => {
    // Two parallel 100×10 boxes at 45°, offset 15 px across their short axis:
    // their envelopes overlap (IoU ≈ 0.59) but the rotated boxes do not.
    const { tensor, set } = headTensor(OBB_CHANNELS, ANCHORS);
    const angle = Math.PI / 4;
    const offset = 15 / Math.SQRT2;
    const boxes = [
      { anchor: 0, cx: 320, cy: 320, conf: 0.9 },
      { anchor: 1, cx: 320 - offset, cy: 320 + offset, conf: 0.8 },
    ];
    for (const box of boxes) {
      set(0, box.anchor, box.cx);
      set(1, box.anchor, box.cy);
      set(2, box.anchor, 100);
      set(3, box.anchor, 10);
      set(4, box.anchor, box.conf);
      set(OBB_CHANNELS - 1, box.anchor, angle);
    }
    const outcome = decodeTaskHead('obb', [tensor], { ...BASE_OPTS, labels });
    expect(outcome.detections).toHaveLength(2);
  });

  it('scores a box against itself near 1 and separated rotated boxes near 0', () => {
    const box = { cx: 320, cy: 320, w: 100, h: 10, angle: Math.PI / 4 };
    const offset = 15 / Math.SQRT2;
    expect(probIou(box, box)).toBeGreaterThan(0.99);
    expect(probIou(box, { ...box, cx: 320 - offset, cy: 320 + offset })).toBeLessThan(0.1);
  });
});

describe('decodeTaskHead · seg', () => {
  const labels = Array.from({ length: 80 }, (_, i) => `coco-${i}`);
  const PROTO = 4; // tiny proto grid standing in for 160×160

  function segOutputs(opts: { box: [number, number, number, number]; cls: number; conf: number; coeff?: number }) {
    const channels = 4 + 80 + SEG_MASK_CHANNELS;
    const { tensor, set } = headTensor(channels, ANCHORS);
    set(0, 0, opts.box[0]);
    set(1, 0, opts.box[1]);
    set(2, 0, opts.box[2]);
    set(3, 0, opts.box[3]);
    set(4 + opts.cls, 0, opts.conf);
    const coeffIndex = 4 + 80;
    set(coeffIndex, 0, opts.coeff ?? 4); // one strong coefficient is enough
    const protoSize = PROTO;
    const protoData = new Float32Array(SEG_MASK_CHANNELS * protoSize * protoSize);
    // Channel 0 carries a constant positive plane; others are zero.
    for (let p = 0; p < protoSize * protoSize; p++) protoData[p] = 1;
    const proto: OutputTensor = { data: protoData, dims: [1, SEG_MASK_CHANNELS, protoSize, protoSize] };
    // Fake the proto scale by shrinking inputSize to match the toy grid.
    return { head: tensor, proto, inputSize: 16 };
  }

  it('returns a mask aligned with the instance box', () => {
    const { head, proto, inputSize } = segOutputs({ box: [8, 8, 8, 8], cls: 0, conf: 0.9 });
    const lb: Letterbox = { scale: 1, padX: 0, padY: 0, size: inputSize, srcWidth: inputSize, srcHeight: inputSize };
    const outcome = decodeTaskHead('seg', [head, proto], { ...BASE_OPTS, labels, inputSize, letterbox: lb });
    expect(outcome.detections).toHaveLength(1);
    const det = outcome.detections[0]!;
    expect(det.mask).toBeDefined();
    // sigmoid(4) ≈ 0.982 > 0.5, so every cropped cell is foreground.
    expect(Array.from(det.mask!.data)).toEqual(Array(det.mask!.width * det.mask!.height).fill(1));
    expect(det.mask!.srcRect).toEqual({ x: 4, y: 4, w: 8, h: 8 });
    expect(taskDecodeTransferables(outcome)).toHaveLength(1);
  });

  it('produces an empty mask when the coefficients argue against it', () => {
    const { head, proto, inputSize } = segOutputs({ box: [8, 8, 8, 8], cls: 0, conf: 0.9, coeff: -4 });
    const lb: Letterbox = { scale: 1, padX: 0, padY: 0, size: inputSize, srcWidth: inputSize, srcHeight: inputSize };
    const outcome = decodeTaskHead('seg', [head, proto], { ...BASE_OPTS, labels, inputSize, letterbox: lb });
    expect(outcome.detections[0]!.mask!.data.every((cell) => cell === 0)).toBe(true);
  });
});

describe('decodeTaskHead · cls', () => {
  it('returns the top-5 with labels, applying softmax to raw logits', () => {
    const data = new Float32Array(1000);
    data[3] = 10;
    data[7] = 8;
    const labels = Array.from({ length: 1000 }, (_, i) => `imagenet-${i}`);
    const outcome = decodeTaskHead('cls', [{ data, dims: [1, 1000] }], { ...BASE_OPTS, labels });
    expect(outcome.detections).toHaveLength(0);
    expect(outcome.extras?.kind).toBe('cls');
    if (outcome.extras?.kind !== 'cls') return;
    expect(outcome.extras.top).toHaveLength(5);
    expect(outcome.extras.top[0]!.cls).toBe(3);
    expect(outcome.extras.top[0]!.label).toBe('imagenet-3');
    expect(outcome.extras.top[0]!.score).toBeGreaterThan(outcome.extras.top[1]!.score);
    const total = outcome.extras.top.reduce((sum, entry) => sum + entry.score, 0);
    expect(total).toBeLessThanOrEqual(1.0001);
  });

  it('passes through scores that are already probabilities', () => {
    const data = new Float32Array(10).fill(0.05);
    data[2] = 0.55; // the ten values sum to exactly 1
    const labels = Array.from({ length: 10 }, (_, i) => `c${i}`);
    const outcome = decodeTaskHead('cls', [{ data, dims: [1, 10] }], { ...BASE_OPTS, labels });
    if (outcome.extras?.kind !== 'cls') throw new Error('expected cls extras');
    expect(outcome.extras.top[0]!.score).toBeCloseTo(0.55);
  });
});

describe('decodeTaskHead · sem', () => {
  it('argmaxes per pixel and crops the letterbox pad away', () => {
    const classes = 3;
    const data = new Float32Array(classes * SIZE * SIZE);
    // Class 1 wins in the top half of the letterbox, class 2 elsewhere.
    for (let p = 0; p < SIZE * SIZE; p++) {
      data[1 * SIZE * SIZE + p] = p < SIZE * (SIZE / 2) ? 5 : 1;
      data[2 * SIZE * SIZE + p] = p < SIZE * (SIZE / 2) ? 1 : 5;
    }
    const outcome = decodeTaskHead('sem', [{ data, dims: [1, classes, SIZE, SIZE] }], {
      ...BASE_OPTS,
      letterbox: WIDE_LETTERBOX,
    });
    if (outcome.extras?.kind !== 'sem') throw new Error('expected sem extras');
    const { width, height, data: map } = outcome.extras.map;
    // Content region is 640×320 (pad 160 above and below) → source 1280×640.
    expect(width).toBe(640);
    expect(height).toBe(320);
    // The top half of the letterbox (pad + some content) is class 1: the crop
    // starts inside it, and the bottom quarter of the crop is class 2.
    expect(map[0]).toBe(1);
    expect(map[width * height - 1]).toBe(2);
    expect(taskDecodeTransferables(outcome)).toHaveLength(1);
  });
});

describe('decodeTaskHead · depth', () => {
  it('normalises the content region to 0-255', () => {
    const data = new Float32Array(SIZE * SIZE);
    for (let p = 0; p < SIZE * SIZE; p++) data[p] = p % 100; // 0..99 repeating
    // Padding rows hold extreme values that must not skew the range.
    for (let y = 0; y < WIDE_LETTERBOX.padY; y++) {
      for (let x = 0; x < SIZE; x++) data[y * SIZE + x] = 1000;
    }
    const outcome = decodeTaskHead('depth', [{ data, dims: [1, 1, SIZE, SIZE] }], {
      ...BASE_OPTS,
      letterbox: WIDE_LETTERBOX,
    });
    if (outcome.extras?.kind !== 'depth') throw new Error('expected depth extras');
    const { width, height, data: map } = outcome.extras.map;
    expect(width).toBe(640);
    expect(height).toBe(320);
    // Content values span 0..99 → quantised to the full 0..255 range.
    let min = 255;
    let max = 0;
    for (const value of map) {
      if (value < min) min = value;
      if (value > max) max = value;
    }
    expect(min).toBe(0);
    expect(max).toBe(255);
    // The raw range is carried back so the worker can smooth the next frame.
    expect(outcome.depthRange).toEqual({ min: 0, max: 99 });
  });

  it('smooths the range across frames and starts from the first frame', () => {
    expect(smoothDepthRange(null, { min: 1, max: 5 })).toEqual({ min: 1, max: 5 });
    const smoothed = smoothDepthRange({ min: 0, max: 100 }, { min: 10, max: 200 }, 0.25);
    expect(smoothed.min).toBeCloseTo(2.5);
    expect(smoothed.max).toBeCloseTo(125);
    // A still image repeats the same range, so the scale stops moving.
    expect(smoothDepthRange(smoothed, smoothed)).toEqual(smoothed);
  });
});
