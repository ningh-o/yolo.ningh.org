/**
 * Decode the raw outputs of the task heads (pose, OBB, instance segmentation,
 * classification, semantic segmentation, depth) into structured, renderable
 * results.
 *
 * Like `decoder.ts`, everything here assumes the exported Ultralytics graphs
 * that this build ships: coordinates are absolute letterbox pixels and the
 * sigmoid/softmax activations are already applied by the export. Spatial
 * results are un-letterboxed into source-frame pixels, the same space
 * `Detection` uses; dense maps are cropped to the letterbox content region so
 * they align with the source frame directly.
 *
 * Everything is pure and canvas-free so the decoders run in the inference
 * worker and are unit-tested without a browser.
 */

import type { ClassScore, DenseClassMap, DenseDepthMap, Detection, TaskExtras } from '@/lib/types';
import { hasVisibleArea, type Letterbox, nms, unletterboxDetection } from '@/lib/vision';
import type { OutputTensor } from './decoder';
import type { LitertTask } from './litert-assets';
import { OBB_CHANNELS, POSE_CHANNELS, SEG_MASK_CHANNELS } from './litert-assets';

export interface TaskDecodeOptions {
  labels: string[];
  inputSize: number;
  letterbox: Letterbox;
  conf: number;
  iou: number;
  maxDet: number;
  classes?: number[];
  /** Smoothed world range from the previous depth frame, when there was one. */
  depthRange?: { min: number; max: number } | null;
}

export interface TaskDecodeOutcome {
  detections: Detection[];
  extras?: TaskExtras;
  /** The depth range this frame used, kept so the worker can carry it forward. */
  depthRange?: { min: number; max: number };
}

/** COCO pose: 17 keypoints per person, three channels (x, y, score) each. */
export const POSE_KEYPOINT_COUNT = 17;

function requireTensor(outputs: OutputTensor[], dims: readonly number[], task: string): OutputTensor {
  const tensor = outputs.find(
    (output) => output.dims.length === dims.length && dims.every((dim, index) => output.dims[index] === dim),
  );
  if (!tensor) {
    const shapes = outputs.map((output) => `[${output.dims.join(', ')}]`).join(' · ');
    throw new Error(`The ${task} head was expected to return [${dims.join(', ')}]; it returned ${shapes}.`);
  }
  return tensor;
}

/** The letterbox region that holds real image content (without the grey pad). */
function contentRect(lb: Letterbox): { x: number; y: number; w: number; h: number } {
  const w = Math.max(1, Math.round(lb.srcWidth * lb.scale));
  const h = Math.max(1, Math.round(lb.srcHeight * lb.scale));
  return { x: lb.padX, y: lb.padY, w, h };
}

function unletterboxPoint(x: number, y: number, lb: Letterbox): { x: number; y: number } {
  return {
    x: Math.min(Math.max((x - lb.padX) / lb.scale, 0), lb.srcWidth),
    y: Math.min(Math.max((y - lb.padY) / lb.scale, 0), lb.srcHeight),
  };
}

/** A class filter test shared by the boxed task heads. */
function classAllowed(classes: number[] | undefined, cls: number): boolean {
  return !classes || classes.length === 0 || classes.includes(cls);
}

/**
 * The bundled LiteRT exports emit normalized 0-1 coordinates even for the
 * detector heads (decoder.ts applies the same rule). A hand-exported graph may
 * emit letterbox pixels instead, so the scale is measured per tensor: a box
 * channel that never exceeds 2 cannot be pixels on a 640 canvas.
 */
function coordScale(tensor: OutputTensor, channels: number, anchors: number, inputSize: number): number {
  let maxBoxValue = 0;
  for (let c = 0; c < 4 && c < channels; c++) {
    for (let i = 0; i < anchors; i += 37) {
      maxBoxValue = Math.max(maxBoxValue, Math.abs(tensor.data[c * anchors + i]!));
    }
  }
  return maxBoxValue <= 2 ? inputSize : 1;
}

// ---------------------------------------------------------------------------
// Pose
// ---------------------------------------------------------------------------

function decodePose(outputs: OutputTensor[], opts: TaskDecodeOptions): Detection[] {
  const anchors = outputs[0]?.dims[2] ?? 0;
  const tensor = requireTensor(outputs, [1, POSE_CHANNELS, anchors], 'pose');
  const { data } = tensor;
  const at = (channel: number, anchor: number) => data[channel * anchors + anchor]!;
  const label = opts.labels[0] ?? 'person';
  const scale = coordScale(tensor, POSE_CHANNELS, anchors, opts.inputSize);

  interface RawPose {
    det: Detection;
    keypoints: { x: number; y: number; score: number }[];
  }
  const raw: RawPose[] = [];
  for (let i = 0; i < anchors; i++) {
    const score = at(4, i);
    if (!Number.isFinite(score) || score < opts.conf) continue;
    const cx = at(0, i) * scale;
    const cy = at(1, i) * scale;
    const w = at(2, i) * scale;
    const h = at(3, i) * scale;
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || w <= 0 || h <= 0) continue;
    const keypoints: RawPose['keypoints'] = [];
    let valid = true;
    for (let k = 0; k < POSE_KEYPOINT_COUNT; k++) {
      const x = at(5 + k * 3, i) * scale;
      const y = at(5 + k * 3 + 1, i) * scale;
      const kpScore = at(5 + k * 3 + 2, i);
      if (!Number.isFinite(x) || !Number.isFinite(y)) {
        valid = false;
        break;
      }
      keypoints.push({ x, y, score: Math.min(Math.max(kpScore, 0), 1) });
    }
    if (!valid) continue;
    raw.push({
      det: {
        cls: 0,
        label,
        conf: score,
        x1: cx - w / 2,
        y1: cy - h / 2,
        x2: cx + w / 2,
        y2: cy + h / 2,
      },
      keypoints,
    });
  }
  const byDet = new Map<Detection, RawPose>(raw.map((entry) => [entry.det, entry]));
  return nms(
    raw.map((entry) => entry.det),
    opts.iou,
    opts.maxDet,
  ).flatMap((det) => {
    const entry = byDet.get(det);
    const unboxed = unletterboxDetection(det, opts.letterbox);
    if (!hasVisibleArea(unboxed)) return [];
    return [
      {
        ...unboxed,
        keypoints: (entry?.keypoints ?? []).map((kp) => {
          const point = unletterboxPoint(kp.x, kp.y, opts.letterbox);
          return { x: point.x, y: point.y, score: kp.score };
        }),
      },
    ];
  });
}

// ---------------------------------------------------------------------------
// Oriented boxes
// ---------------------------------------------------------------------------

export interface ObbGeometry {
  cx: number;
  cy: number;
  w: number;
  h: number;
  /** Radians, as exported by the Ultralytics OBB head. */
  angle: number;
}

interface OrientedDetection extends ObbGeometry {
  det: Detection;
}

const PROB_IOU_EPS = 1e-7;

function covariance({ w, h, angle }: ObbGeometry): { a: number; b: number; c: number } {
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const varW = (w * w) / 12;
  const varH = (h * h) / 12;
  return {
    a: varW * cos * cos + varH * sin * sin,
    b: varW * sin * sin + varH * cos * cos,
    c: (varW - varH) * cos * sin,
  };
}

/**
 * Probabilistic IoU (Gaussian overlap, ProbIoU) between two rotated boxes,
 * matching the rotated NMS Ultralytics runs on OBB output. Comparing the
 * axis-aligned envelopes instead drops neighbouring rotated boxes that do not
 * actually overlap.
 */
export function probIou(first: ObbGeometry, second: ObbGeometry): number {
  const a1 = covariance(first);
  const a2 = covariance(second);
  const dx = second.cx - first.cx;
  const dy = second.cy - first.cy;
  const sumA = a1.a + a2.a;
  const sumB = a1.b + a2.b;
  const sumC = a1.c + a2.c;
  const determinant = sumA * sumB - sumC * sumC;
  const denominator = determinant + PROB_IOU_EPS;
  const t1 = ((sumA * dy * dy + sumB * dx * dx) / denominator) * 0.25;
  // (x2 - x1) * (y1 - y2), already carrying the sign of the cross term.
  const t2 = ((sumC * dx * -dy) / denominator) * 0.5;
  const spread = Math.sqrt(Math.max(0, a1.a * a1.b - a1.c * a1.c) * Math.max(0, a2.a * a2.b - a2.c * a2.c));
  const t3 = Math.log(determinant / (4 * spread + PROB_IOU_EPS) + PROB_IOU_EPS) * 0.5;
  const distance = Math.min(Math.max(t1 + t2 + t3, PROB_IOU_EPS), 100);
  return 1 - Math.sqrt(1 - Math.exp(-distance) + PROB_IOU_EPS);
}

/** Greedy class-wise suppression on rotated boxes, in descending confidence. */
function nmsOriented(entries: OrientedDetection[], threshold: number, maxDet: number): OrientedDetection[] {
  if (entries.length === 0) return [];
  const byClass = new Map<number, OrientedDetection[]>();
  for (const entry of entries) {
    const list = byClass.get(entry.det.cls);
    if (list) list.push(entry);
    else byClass.set(entry.det.cls, [entry]);
  }

  const kept: OrientedDetection[] = [];
  for (const list of byClass.values()) {
    list.sort((a, b) => b.det.conf - a.det.conf);
    const local: OrientedDetection[] = [];
    for (const candidate of list) {
      if (local.some((accepted) => probIou(candidate, accepted) >= threshold)) continue;
      local.push(candidate);
      if (local.length >= maxDet) break;
    }
    kept.push(...local);
  }
  return kept.sort((a, b) => b.det.conf - a.det.conf).slice(0, maxDet);
}

function decodeObb(outputs: OutputTensor[], opts: TaskDecodeOptions): Detection[] {
  const anchors = outputs[0]?.dims[2] ?? 0;
  const tensor = requireTensor(outputs, [1, OBB_CHANNELS, anchors], 'obb');
  const classCount = OBB_CHANNELS - 5;
  const { data } = tensor;
  const at = (channel: number, anchor: number) => data[channel * anchors + anchor]!;
  const scale = coordScale(tensor, OBB_CHANNELS, anchors, opts.inputSize);

  const raw: OrientedDetection[] = [];
  for (let i = 0; i < anchors; i++) {
    let bestClass = -1;
    let bestScore = 0;
    for (let c = 0; c < classCount; c++) {
      const score = at(4 + c, i);
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestClass < 0 || !Number.isFinite(bestScore) || bestScore < opts.conf) continue;
    if (!classAllowed(opts.classes, bestClass)) continue;
    const cx = at(0, i) * scale;
    const cy = at(1, i) * scale;
    const w = at(2, i) * scale;
    const h = at(3, i) * scale;
    const angle = at(OBB_CHANNELS - 1, i);
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || w <= 0 || h <= 0 || !Number.isFinite(angle)) continue;
    raw.push({
      cx,
      cy,
      w,
      h,
      angle,
      det: {
        cls: bestClass,
        label: opts.labels[bestClass] ?? String(bestClass),
        conf: bestScore,
        x1: cx - w / 2,
        y1: cy - h / 2,
        x2: cx + w / 2,
        y2: cy + h / 2,
      },
    });
  }

  // This head carries an angle for every candidate, so suppress on the rotated
  // boxes rather than their axis-aligned envelopes.
  return nmsOriented(raw, opts.iou, opts.maxDet).flatMap((entry) => {
    const { det } = entry;
    const center = unletterboxPoint(entry.cx, entry.cy, opts.letterbox);
    const w = entry.w / opts.letterbox.scale;
    const h = entry.h / opts.letterbox.scale;
    const cos = Math.cos(entry.angle);
    const sin = Math.sin(entry.angle);
    const corners = [
      [-w / 2, -h / 2],
      [w / 2, -h / 2],
      [w / 2, h / 2],
      [-w / 2, h / 2],
    ].map(([dx, dy]) => ({
      x: center.x + dx! * cos - dy! * sin,
      y: center.y + dx! * sin + dy! * cos,
    }));
    const xs = corners.map((corner) => corner.x);
    const ys = corners.map((corner) => corner.y);
    const box = {
      ...det,
      x1: Math.min(...xs),
      y1: Math.min(...ys),
      x2: Math.max(...xs),
      y2: Math.max(...ys),
      obb: { cx: center.x, cy: center.y, w, h, angle: entry.angle, corners },
    };
    return hasVisibleArea(box) ? [box] : [];
  });
}

// ---------------------------------------------------------------------------
// Instance segmentation
// ---------------------------------------------------------------------------

function decodeSeg(outputs: OutputTensor[], opts: TaskDecodeOptions): Detection[] {
  const proto = outputs.find((output) => output.dims.length === 4 && output.dims[1] === SEG_MASK_CHANNELS);
  const head = outputs.find((output) => output.dims.length === 3);
  if (!proto || !head) {
    const shapes = outputs.map((output) => `[${output.dims.join(', ')}]`).join(' · ');
    throw new Error(
      `The seg head was expected to return [1, C, N] plus [1, ${SEG_MASK_CHANNELS}, S, S]; got ${shapes}.`,
    );
  }
  const classCount = head.dims[1]! - 4 - SEG_MASK_CHANNELS;
  if (classCount <= 0) {
    throw new Error(`The seg head has ${head.dims[1]} channels; expected 4 + classes + ${SEG_MASK_CHANNELS}.`);
  }
  const anchors = head.dims[2]!;
  const protoSize = proto.dims[2]!;
  if (proto.dims[3] !== protoSize) throw new Error('The seg prototype mask is not square.');
  const protoScale = protoSize / opts.inputSize;
  const at = (channel: number, anchor: number) => head.data[channel * anchors + anchor]!;
  const scale = coordScale(head, head.dims[1]!, anchors, opts.inputSize);

  interface RawSeg {
    det: Detection;
    coeffs: number[];
  }
  const raw: RawSeg[] = [];
  for (let i = 0; i < anchors; i++) {
    let bestClass = -1;
    let bestScore = 0;
    for (let c = 0; c < classCount; c++) {
      const score = at(4 + c, i);
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestClass < 0 || !Number.isFinite(bestScore) || bestScore < opts.conf) continue;
    if (!classAllowed(opts.classes, bestClass)) continue;
    const cx = at(0, i) * scale;
    const cy = at(1, i) * scale;
    const w = at(2, i) * scale;
    const h = at(3, i) * scale;
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || w <= 0 || h <= 0) continue;
    const coeffs: number[] = [];
    for (let c = 0; c < SEG_MASK_CHANNELS; c++) coeffs.push(at(4 + classCount + c, i));
    raw.push({
      coeffs,
      det: {
        cls: bestClass,
        label: opts.labels[bestClass] ?? String(bestClass),
        conf: bestScore,
        x1: cx - w / 2,
        y1: cy - h / 2,
        x2: cx + w / 2,
        y2: cy + h / 2,
      },
    });
  }

  const kept = nms(
    raw.map((entry) => entry.det),
    opts.iou,
    opts.maxDet,
  );
  const pixels = protoSize * protoSize;
  const byDet = new Map<Detection, RawSeg>(raw.map((entry) => [entry.det, entry]));
  return kept.flatMap((det) => {
    const entry = byDet.get(det);
    if (!entry) return [];

    // Combine the prototypes at proto resolution, then crop to the instance
    // box clamped into the letterboxed image so mask and box stay aligned.
    const px1 = Math.max(0, Math.min(protoSize - 1, Math.floor(det.x1 * protoScale)));
    const py1 = Math.max(0, Math.min(protoSize - 1, Math.floor(det.y1 * protoScale)));
    const px2 = Math.max(px1 + 1, Math.min(protoSize, Math.ceil(det.x2 * protoScale)));
    const py2 = Math.max(py1 + 1, Math.min(protoSize, Math.ceil(det.y2 * protoScale)));
    const maskW = px2 - px1;
    const maskH = py2 - py1;
    const mask = new Uint8Array(maskW * maskH);
    for (let y = 0; y < maskH; y++) {
      for (let x = 0; x < maskW; x++) {
        const p = (py1 + y) * protoSize + (px1 + x);
        let sum = 0;
        for (let c = 0; c < SEG_MASK_CHANNELS; c++) {
          sum += entry.coeffs[c]! * proto.data[c * pixels + p]!;
        }
        mask[y * maskW + x] = 1 / (1 + Math.exp(-sum)) >= 0.5 ? 1 : 0;
      }
    }

    // The proto crop region mapped back to source pixels is the rectangle the
    // renderer stretches the mask over; it differs from the detection box by
    // the clamping above.
    const lb = opts.letterbox;
    const srcX = Math.min(Math.max((px1 / protoScale - lb.padX) / lb.scale, 0), lb.srcWidth);
    const srcY = Math.min(Math.max((py1 / protoScale - lb.padY) / lb.scale, 0), lb.srcHeight);
    const srcX2 = Math.min(Math.max((px2 / protoScale - lb.padX) / lb.scale, 0), lb.srcWidth);
    const srcY2 = Math.min(Math.max((py2 / protoScale - lb.padY) / lb.scale, 0), lb.srcHeight);

    const unboxed = unletterboxDetection(det, lb);
    if (!hasVisibleArea(unboxed)) return [];
    return [
      {
        ...unboxed,
        mask: {
          data: mask,
          width: maskW,
          height: maskH,
          threshold: 0.5,
          srcRect: { x: srcX, y: srcY, w: Math.max(0, srcX2 - srcX), h: Math.max(0, srcY2 - srcY) },
        },
      },
    ];
  });
}

// ---------------------------------------------------------------------------
// Classification / dense heads
// ---------------------------------------------------------------------------

function softmax(values: Float32Array): Float32Array {
  let max = Number.NEGATIVE_INFINITY;
  for (const value of values) max = Math.max(max, value);
  const exps = new Float32Array(values.length);
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    exps[i] = Math.exp(values[i]! - max);
    total += exps[i]!;
  }
  for (let i = 0; i < exps.length; i++) exps[i] = exps[i]! / total;
  return exps;
}

/** The export may already end in a softmax; raw logits need one applied here. */
function looksLikeProbabilities(values: Float32Array): boolean {
  let sum = 0;
  for (const value of values) {
    if (value < 0 || value > 1) return false;
    sum += value;
  }
  return Math.abs(sum - 1) < 1e-2;
}

function decodeCls(outputs: OutputTensor[], opts: TaskDecodeOptions, topK = 5): ClassScore[] {
  const tensor = outputs[0];
  if (tensor?.dims.length !== 2 || tensor.dims[0] !== 1) {
    const shapes = outputs.map((output) => `[${output.dims.join(', ')}]`).join(' · ');
    throw new Error(`The cls head was expected to return [1, classes]; it returned ${shapes}.`);
  }
  const scores = looksLikeProbabilities(tensor.data) ? tensor.data : softmax(tensor.data);
  const order = Array.from({ length: scores.length }, (_, index) => index).sort((a, b) => scores[b]! - scores[a]!);
  return order.slice(0, topK).map((cls) => ({
    cls,
    label: opts.labels[cls] ?? String(cls),
    score: scores[cls]!,
  }));
}

/** Crop a dense square map to the letterbox content region (drops the pad). */
function cropToContent(
  data: Uint8Array,
  size: number,
  lb: Letterbox,
): { width: number; height: number; data: Uint8Array } {
  const rect = contentRect(lb);
  const out = new Uint8Array(rect.w * rect.h);
  for (let y = 0; y < rect.h; y++) {
    out.set(data.subarray((rect.y + y) * size + rect.x, (rect.y + y) * size + rect.x + rect.w), y * rect.w);
  }
  return { width: rect.w, height: rect.h, data: out };
}

function decodeSem(outputs: OutputTensor[], opts: TaskDecodeOptions): DenseClassMap {
  const tensor = outputs[0];
  if (tensor?.dims.length !== 4 || tensor.dims[0] !== 1) {
    throw new Error('The semantic head was expected to return [1, classes, H, W].');
  }
  const classes = tensor.dims[1]!;
  const size = tensor.dims[2]!;
  if (tensor.dims[3] !== size) throw new Error('The semantic map is not square.');
  const pixels = size * size;
  const argmax = new Uint8Array(pixels);
  for (let p = 0; p < pixels; p++) {
    let best = 0;
    let bestValue = Number.NEGATIVE_INFINITY;
    for (let c = 0; c < classes; c++) {
      const value = tensor.data[c * pixels + p]!;
      if (value > bestValue) {
        bestValue = value;
        best = c;
      }
    }
    argmax[p] = best;
  }
  return cropToContent(argmax, size, opts.letterbox);
}

export const DEPTH_RANGE_ALPHA = 0.25;

/**
 * Exponential moving average of the depth range. Live frames stay on a stable
 * colour scale instead of rescaling whenever an object enters or leaves; an
 * identical still image yields an identical range after the first frame.
 */
export function smoothDepthRange(
  previous: { min: number; max: number } | null | undefined,
  next: { min: number; max: number },
  alpha = DEPTH_RANGE_ALPHA,
): { min: number; max: number } {
  if (!previous) return { ...next };
  return {
    min: previous.min + alpha * (next.min - previous.min),
    max: previous.max + alpha * (next.max - previous.max),
  };
}

function decodeDepth(
  outputs: OutputTensor[],
  opts: TaskDecodeOptions,
): { map: DenseDepthMap; range: { min: number; max: number } } {
  const tensor = outputs[0];
  if (tensor?.dims.length !== 4 || tensor.dims[0] !== 1 || tensor.dims[1] !== 1) {
    throw new Error('The depth head was expected to return [1, 1, H, W].');
  }
  const size = tensor.dims[2]!;
  if (tensor.dims[3] !== size) throw new Error('The depth map is not square.');
  const rect = contentRect(opts.letterbox);
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let y = 0; y < rect.h; y++) {
    for (let x = 0; x < rect.w; x++) {
      const value = tensor.data[(rect.y + y) * size + rect.x + x]!;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  const range = smoothDepthRange(opts.depthRange, { min, max });
  const span = range.max - range.min;
  const quantized = new Uint8Array(rect.w * rect.h);
  for (let y = 0; y < rect.h; y++) {
    for (let x = 0; x < rect.w; x++) {
      const value = tensor.data[(rect.y + y) * size + rect.x + x]!;
      quantized[y * rect.w + x] = span > 0 ? Math.round(((value - range.min) / span) * 255) : 0;
    }
  }
  return { map: { width: rect.w, height: rect.h, data: quantized }, range };
}

/**
 * Decode one frame of a task head. Boxed heads (pose, obb, seg) come back as
 * detections with task attachments so the existing panels and filters work;
 * the dense heads come back as `extras`.
 */
export function decodeTaskHead(task: LitertTask, outputs: OutputTensor[], opts: TaskDecodeOptions): TaskDecodeOutcome {
  switch (task) {
    case 'pose':
      return { detections: decodePose(outputs, opts) };
    case 'obb':
      return { detections: decodeObb(outputs, opts) };
    case 'seg':
      return { detections: decodeSeg(outputs, opts) };
    case 'cls':
      return { detections: [], extras: { kind: 'cls', top: decodeCls(outputs, opts) } };
    case 'sem':
      return { detections: [], extras: { kind: 'sem', map: decodeSem(outputs, opts) } };
    case 'depth': {
      const { map, range } = decodeDepth(outputs, opts);
      return { detections: [], extras: { kind: 'depth', map }, depthRange: range };
    }
    default:
      throw new Error(`decodeTaskHead does not handle the ${task} head.`);
  }
}

/** Buffers to transfer zero-copy from the worker to the page. */
export function taskDecodeTransferables(outcome: TaskDecodeOutcome): ArrayBuffer[] {
  const buffers: ArrayBuffer[] = [];
  for (const det of outcome.detections) {
    if (det.mask) buffers.push(det.mask.data.buffer as ArrayBuffer);
  }
  if (outcome.extras && outcome.extras.kind !== 'cls') {
    buffers.push(outcome.extras.map.data.buffer as ArrayBuffer);
  }
  return buffers;
}
