/**
 * Decode the raw head layout the exported graphs emit into pixel-space detections.
 *
 * Supported layouts:
 *  - anchor-free heads `[1, 4 + C, N]` or `[1, N, 4 + C]` (YOLOv5u, v8, v11)
 *  - optional objectness `[1, 4 + 1 + C, N]`
 *  - end-to-end heads `[1, N, 6]` with `x1, y1, x2, y2, score, class` (YOLO26)
 *
 * The exported Ultralytics graphs already apply sigmoid and DFL decoding, so
 * box rows are absolute input pixels (not grid offsets). We still guard
 * against normalised outputs for hand-exported models.
 */

import type { DecoderKind, Detection } from '@/lib/types';
import type { Letterbox } from '@/lib/vision';
import { hasVisibleArea, nms, unletterboxDetection } from '@/lib/vision';

export interface OutputTensor {
  data: Float32Array;
  dims: readonly number[];
}

export interface DecodeOptions {
  labels: string[];
  inputSize: number;
  decoder: DecoderKind;
  letterbox: Letterbox;
  conf: number;
  iou: number;
  maxDet: number;
  classes?: number[];
}

function isMatrix(dims: readonly number[]): boolean {
  return dims.length === 3 && dims[0] === 1 && dims[1]! > 1 && dims[2]! > 1;
}

/** Merge a split boxes/scores export into one channel-major tensor. */
export function mergeOutputs(outputs: OutputTensor[]): OutputTensor {
  if (outputs.length <= 1) return outputs[0]!;
  const first = outputs[0]!;
  const second = outputs[1]!;
  if (first.dims.length !== 3 || second.dims.length !== 3) return first;
  const boxes = first.dims[1] === 4 ? first : second.dims[1] === 4 ? second : null;
  const scores = boxes === first ? second : first;
  if (!boxes || !scores || scores.dims[2] !== boxes.dims[2]) return first;
  const n = boxes.dims[2]!;
  const channels = boxes.dims[1]! + scores.dims[1]!;
  const data = new Float32Array(channels * n);
  for (let c = 0; c < boxes.dims[1]!; c++) {
    data.set(boxes.data.subarray(c * n, (c + 1) * n), c * n);
  }
  for (let c = 0; c < scores.dims[1]!; c++) {
    data.set(scores.data.subarray(c * n, (c + 1) * n), (boxes.dims[1]! + c) * n);
  }
  return { data, dims: [1, channels, n] };
}

export type LayoutInfo =
  | { layout: 'end2end'; channels: 6; anchors: number }
  | { layout: 'channelsFirst' | 'channelsLast'; channels: number; anchors: number };

export function classifyLayout(
  tensor: OutputTensor,
  labelCount: number,
  decoder: DecoderKind = 'auto',
): LayoutInfo | null {
  const dims = tensor.dims;
  if (!isMatrix(dims)) return null;
  const [, d1, d2] = dims as [number, number, number];
  if (decoder === 'end2end') {
    if (d1 === 6) return { layout: 'end2end', channels: 6, anchors: d2 };
    if (d2 === 6) return { layout: 'end2end', channels: 6, anchors: d1 };
    return null;
  }
  if (decoder === 'yolov5' || decoder === 'yolov8') {
    const expected = labelCount + (decoder === 'yolov5' ? 5 : 4);
    if (d1 === expected) return { layout: 'channelsFirst', channels: d1, anchors: d2 };
    if (d2 === expected) return { layout: 'channelsLast', channels: d2, anchors: d1 };
    return null;
  }
  if (d1 <= 400 && d2 === 6) return { layout: 'end2end', channels: 6, anchors: d1 };
  if (d2 <= 400 && d1 === 6) return { layout: 'end2end', channels: 6, anchors: d2 };
  const expected = labelCount + 4;
  if (d1 === expected || d1 === expected + 1) {
    return { layout: 'channelsFirst', channels: d1, anchors: d2 };
  }
  if (d2 === expected || d2 === expected + 1) {
    return { layout: 'channelsLast', channels: d2, anchors: d1 };
  }
  return null;
}

export function decodeDetections(outputs: OutputTensor[], opts: DecodeOptions): Detection[] {
  if (outputs.length === 0) return [];
  const tensor = mergeOutputs(outputs);
  const layout = classifyLayout(tensor, opts.labels.length, opts.decoder);
  if (!layout) {
    throw new Error(
      `Unsupported model output [${tensor.dims.join(', ')}] for the ${opts.decoder} decoder. Expected [1, ${
        4 + opts.labels.length
      }, N], [1, N, 6], or a shape the decoder declares.`,
    );
  }

  if (layout.layout === 'end2end') {
    // YOLO26's export is already NMS-free and sorted; a second class-wise NMS
    // would erase legitimate overlapping instances.
    return decodeEndToEnd(tensor, layout.anchors, layout.channels, opts)
      .sort((a, b) => b.conf - a.conf)
      .slice(0, opts.maxDet);
  }
  return nms(decodeAnchorFree(tensor, layout, opts), opts.iou, opts.maxDet);
}

function valueAt(
  tensor: OutputTensor,
  anchors: number,
  channels: number,
  layout: 'channelsFirst' | 'channelsLast',
  channel: number,
  anchor: number,
): number {
  return layout === 'channelsFirst'
    ? tensor.data[channel * anchors + anchor]!
    : tensor.data[anchor * channels + channel]!;
}

function decodeAnchorFree(
  tensor: OutputTensor,
  layout: { layout: 'channelsFirst' | 'channelsLast'; channels: number; anchors: number },
  opts: DecodeOptions,
): Detection[] {
  const classCount = opts.labels.length;
  const hasObjectness = layout.channels === classCount + 5;
  const detections: Detection[] = [];
  const { anchors, channels } = layout;

  // Exported Ultralytics graphs emit pixel coordinates. A hand-exported graph
  // may emit normalised boxes; detect that once from the whole box tensor so
  // small pixel-space coordinates are not mistaken for normalised values.
  let maxBoxValue = 0;
  for (let c = 0; c < 4; c++) {
    for (let i = 0; i < anchors; i += 37) {
      maxBoxValue = Math.max(maxBoxValue, Math.abs(valueAt(tensor, anchors, channels, layout.layout, c, i)));
    }
  }
  const coordScale = maxBoxValue <= 2 ? opts.inputSize : 1;

  for (let i = 0; i < anchors; i++) {
    const rawX = valueAt(tensor, anchors, channels, layout.layout, 0, i);
    const rawY = valueAt(tensor, anchors, channels, layout.layout, 1, i);
    const rawW = valueAt(tensor, anchors, channels, layout.layout, 2, i);
    const rawH = valueAt(tensor, anchors, channels, layout.layout, 3, i);
    const cx = rawX * coordScale;
    const cy = rawY * coordScale;
    const w = rawW * coordScale;
    const h = rawH * coordScale;
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || w <= 0 || h <= 0) continue;

    const obj = hasObjectness ? valueAt(tensor, anchors, channels, layout.layout, 4, i) : 1;
    if (obj < 0.0005) continue;

    let bestClass = -1;
    let bestScore = 0;
    const offset = hasObjectness ? 5 : 4;
    for (let c = 0; c < classCount; c++) {
      const score = valueAt(tensor, anchors, channels, layout.layout, offset + c, i);
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestClass < 0) continue;
    const conf = bestScore * obj;
    if (conf < opts.conf) continue;
    if (opts.classes && opts.classes.length > 0 && !opts.classes.includes(bestClass)) continue;

    const det: Detection = {
      cls: bestClass,
      label: opts.labels[bestClass] ?? String(bestClass),
      conf,
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
    };
    const mapped = unletterboxDetection(det, opts.letterbox);
    if (hasVisibleArea(mapped)) detections.push(mapped);
  }
  return detections;
}

function decodeEndToEnd(tensor: OutputTensor, anchors: number, channels: number, opts: DecodeOptions): Detection[] {
  const channelsFirst = tensor.dims[1] === channels;
  const detections: Detection[] = [];
  for (let i = 0; i < anchors; i++) {
    const at = (c: number) => (channelsFirst ? tensor.data[c * anchors + i]! : tensor.data[i * channels + c]!);
    const score = at(4);
    if (!Number.isFinite(score) || score < opts.conf) continue;
    const cls = Math.round(at(5));
    if (!Number.isInteger(cls) || cls < 0 || cls >= opts.labels.length) continue;
    if (opts.classes && opts.classes.length > 0 && !opts.classes.includes(cls)) continue;
    const x1 = Math.min(at(0), at(2));
    const y1 = Math.min(at(1), at(3));
    const x2 = Math.max(at(0), at(2));
    const y2 = Math.max(at(1), at(3));
    if (x2 - x1 < 0.5 || y2 - y1 < 0.5) continue;
    const mapped = unletterboxDetection(
      {
        cls,
        label: opts.labels[cls] ?? String(cls),
        conf: score,
        x1,
        y1,
        x2,
        y2,
      },
      opts.letterbox,
    );
    if (hasVisibleArea(mapped)) detections.push(mapped);
  }
  return detections;
}

export function labelFor(labels: string[], cls: number): string {
  return labels[cls] ?? String(cls);
}
