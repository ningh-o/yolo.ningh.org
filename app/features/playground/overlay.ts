/**
 * Canvas painting for the playground: the frame fitted into the host canvas
 * and the detection overlay on top of it. Coordinates stay in device pixels so
 * a 2× display never shows blurry hairlines or soft labels.
 */

import { canvasToBlob } from '@/lib/image';
import { CITYSCAPES_COLORS, classColor, POSE_SKELETON } from '@/lib/inference/coco';
import type { Detection, TaskExtras } from '@/lib/types';
import { clamp } from '@/lib/vision';
import { boxLabel, type ContainRect, containRect, projectBox, projectPoint } from './lib';

export interface OverlayOptions {
  mirrored: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  showTrackIds: boolean;
  /**
   * Display names by class index (Chinese COCO names in Chinese mode). Omitted
   * means the detection's own label, which is what non-COCO heads want.
   */
  classLabels?: readonly string[];
}

const BACKGROUND = '#050608';
const LABEL_TEXT = '#08090b';
const MONO_FONT = '"JetBrains Mono Variable", ui-monospace, SFMono-Regular, Menlo, monospace';

/** Clear the stage to its background, e.g. after the source failed to open. */
export function clearScene(canvas: HTMLCanvasElement): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = BACKGROUND;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function paintSource(
  ctx: CanvasRenderingContext2D,
  source: CanvasImageSource,
  width: number,
  height: number,
  mirrored: boolean,
): ContainRect {
  const rect = containRect(width, height, ctx.canvas.width, ctx.canvas.height);
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.fillStyle = BACKGROUND;
  ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  if (rect.w <= 0 || rect.h <= 0) return rect;
  ctx.save();
  if (mirrored) {
    ctx.translate(rect.x + rect.w, rect.y);
    ctx.scale(-1, 1);
    ctx.drawImage(source, 0, 0, rect.w, rect.h);
  } else {
    ctx.drawImage(source, rect.x, rect.y, rect.w, rect.h);
  }
  ctx.restore();
  return rect;
}

/** Clear the canvas, fit the frame and return the rectangle the frame fills. */
export function paintScene(
  canvas: HTMLCanvasElement,
  source: CanvasImageSource,
  width: number,
  height: number,
  detections: readonly Detection[],
  options: OverlayOptions,
  scale: number,
  extras?: TaskExtras,
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const rect = paintSource(ctx, source, width, height, options.mirrored);
  if (extras && extras.kind !== 'cls') paintDenseMap(ctx, rect, extras, options);
  paintSegMasks(ctx, rect, detections, options);
  paintDetections(ctx, rect, detections, options, scale);
}

export function paintDetections(
  ctx: CanvasRenderingContext2D,
  rect: ContainRect,
  detections: readonly Detection[],
  options: OverlayOptions,
  scale: number,
): void {
  if (rect.w <= 0 || detections.length === 0) return;
  const canvasWidth = ctx.canvas.width;
  const canvasHeight = ctx.canvas.height;
  const lineWidth = Math.max(1.5, 1.5 * scale);
  const fontSize = Math.round(10.5 * scale);
  const padding = Math.round(4 * scale);
  const radius = Math.round(2 * scale);
  ctx.save();
  ctx.font = `600 ${fontSize}px ${MONO_FONT}`;
  ctx.textBaseline = 'alphabetic';
  ctx.lineJoin = 'round';

  for (const det of detections) {
    const box = projectBox(det, rect, options.mirrored);
    const color = classColor(det.cls);
    if (options.showBoxes) {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      if (det.obb && det.obb.corners.length === 4) {
        const corners = det.obb.corners.map((corner) => projectPoint(corner.x, corner.y, rect, options.mirrored));
        ctx.beginPath();
        ctx.moveTo(corners[0]!.x, corners[0]!.y);
        for (const corner of corners.slice(1)) ctx.lineTo(corner.x, corner.y);
        ctx.closePath();
        ctx.stroke();
      } else {
        ctx.strokeRect(box.x1, box.y1, Math.max(1, box.x2 - box.x1), Math.max(1, box.y2 - box.y1));
      }
    }
    if (det.keypoints && det.keypoints.length > 0) {
      paintSkeleton(ctx, rect, det, options, scale);
    }
    if (!options.showLabels) continue;

    const text = boxLabel(det, options.showTrackIds, options.classLabels?.[det.cls]);
    const textWidth = ctx.measureText(text).width;
    const chipWidth = textWidth + padding * 2;
    const chipHeight = fontSize + padding * 1.6;
    const x = clamp(box.x1, 0, Math.max(0, canvasWidth - chipWidth));
    const above = box.y1 - chipHeight - 2 * scale;
    const y = above >= 0 ? above : clamp(box.y1 + 2 * scale, 0, Math.max(0, canvasHeight - chipHeight));
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, chipWidth, chipHeight, radius);
    ctx.fill();
    ctx.fillStyle = LABEL_TEXT;
    ctx.fillText(text, x + padding, y + chipHeight - padding * 1.1);
  }
  ctx.restore();
}

/** Keypoint dots and skeleton edges for a pose detection. */
function paintSkeleton(
  ctx: CanvasRenderingContext2D,
  rect: ContainRect,
  det: Detection,
  options: OverlayOptions,
  scale: number,
): void {
  const keypoints = det.keypoints ?? [];
  const minScore = 0.3;
  const color = classColor(det.cls);
  ctx.save();
  ctx.lineWidth = Math.max(1.2, 1.2 * scale);
  ctx.strokeStyle = color;
  for (const [a, b] of POSE_SKELETON) {
    const first = keypoints[a];
    const second = keypoints[b];
    if (!first || !second || first.score < minScore || second.score < minScore) continue;
    const pa = projectPoint(first.x, first.y, rect, options.mirrored);
    const pb = projectPoint(second.x, second.y, rect, options.mirrored);
    ctx.beginPath();
    ctx.moveTo(pa.x, pa.y);
    ctx.lineTo(pb.x, pb.y);
    ctx.stroke();
  }
  const radius = Math.max(2, 2 * scale);
  for (const kp of keypoints) {
    if (kp.score < minScore) continue;
    const point = projectPoint(kp.x, kp.y, rect, options.mirrored);
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.strokeStyle = 'rgba(5, 6, 8, 0.8)';
    ctx.lineWidth = Math.max(1, 0.8 * scale);
    ctx.stroke();
  }
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Dense and instance masks
// ---------------------------------------------------------------------------

/** Lazily created scratch canvas; overlay painting never touches the DOM. */
let scratch: HTMLCanvasElement | null = null;

function scratchCanvas(width: number, height: number): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  if (!scratch) scratch = document.createElement('canvas');
  if (scratch.width !== width || scratch.height !== height) {
    scratch.width = width;
    scratch.height = height;
  }
  return scratch;
}

function hexToRgb(hex: string): [number, number, number] {
  const value = Number.parseInt(hex.slice(1), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/** Depth colour: near is warm, far is cool (a compact turbo-like ramp). */
function depthRgb(t: number): [number, number, number] {
  const x = clamp(t, 0, 1);
  return [
    Math.round(255 * clamp(1.5 * x - 0.2, 0, 1)),
    Math.round(255 * clamp(1.5 - Math.abs(2.4 * x - 1.2), 0, 1)),
    Math.round(255 * clamp(1.1 - 1.4 * x, 0, 1)),
  ];
}

/** A colourised per-pixel map (sem classes or depth) stretched over the frame. */
function paintDenseMap(
  ctx: CanvasRenderingContext2D,
  rect: ContainRect,
  extras: Extract<TaskExtras, { kind: 'sem' | 'depth' }>,
  options: OverlayOptions,
): void {
  const { width, height, data } = extras.map;
  if (rect.w <= 0 || width === 0 || height === 0) return;
  const canvas = scratchCanvas(width, height);
  const scratchCtx = canvas?.getContext('2d');
  if (!canvas || !scratchCtx) return;
  const image = scratchCtx.createImageData(width, height);
  const pixels = image.data;
  for (let i = 0; i < data.length; i++) {
    const [r, g, b] =
      extras.kind === 'sem'
        ? hexToRgb(CITYSCAPES_COLORS[data[i]! % CITYSCAPES_COLORS.length]!)
        : depthRgb(data[i]! / 255);
    pixels[i * 4] = r;
    pixels[i * 4 + 1] = g;
    pixels[i * 4 + 2] = b;
    pixels[i * 4 + 3] = 255;
  }
  scratchCtx.putImageData(image, 0, 0);
  ctx.save();
  ctx.globalAlpha = extras.kind === 'sem' ? 0.55 : 0.6;
  ctx.imageSmoothingEnabled = extras.kind === 'depth';
  if (options.mirrored) {
    ctx.translate(rect.x + rect.w, rect.y);
    ctx.scale(-1, 1);
    ctx.drawImage(canvas, 0, 0, rect.w, rect.h);
  } else {
    ctx.drawImage(canvas, rect.x, rect.y, rect.w, rect.h);
  }
  ctx.restore();
}

/**
 * Where a source-space mask rectangle lands on the canvas. A mirrored frame is
 * flipped as a whole, so the destination left edge is measured from the right
 * of the contained image; flipping the mask around its own centre in place
 * would leave it on the un-mirrored side.
 */
export function maskDestination(
  region: { x: number; y: number; w: number; h: number },
  rect: ContainRect,
  mirrored: boolean,
): { x: number; y: number; w: number; h: number } {
  return {
    x: mirrored ? rect.x + rect.w - (region.x + region.w) * rect.scale : rect.x + region.x * rect.scale,
    y: rect.y + region.y * rect.scale,
    w: Math.max(1, region.w * rect.scale),
    h: Math.max(1, region.h * rect.scale),
  };
}

/** Per-instance binary masks, tinted with the class colour under the boxes. */
function paintSegMasks(
  ctx: CanvasRenderingContext2D,
  rect: ContainRect,
  detections: readonly Detection[],
  options: OverlayOptions,
): void {
  if (rect.w <= 0) return;
  for (const det of detections) {
    const mask = det.mask;
    if (!mask || mask.width === 0 || mask.height === 0) continue;
    const canvas = scratchCanvas(mask.width, mask.height);
    const scratchCtx = canvas?.getContext('2d');
    if (!canvas || !scratchCtx) continue;
    const [r, g, b] = hexToRgb(classColor(det.cls));
    const image = scratchCtx.createImageData(mask.width, mask.height);
    for (let i = 0; i < mask.data.length; i++) {
      if (mask.data[i] === 0) continue;
      image.data[i * 4] = r;
      image.data[i * 4 + 1] = g;
      image.data[i * 4 + 2] = b;
      image.data[i * 4 + 3] = 255;
    }
    scratchCtx.putImageData(image, 0, 0);
    const region = mask.srcRect ?? { x: det.x1, y: det.y1, w: det.x2 - det.x1, h: det.y2 - det.y1 };
    const dest = maskDestination(region, rect, options.mirrored);
    ctx.save();
    ctx.globalAlpha = 0.45;
    if (options.mirrored) {
      // The destination is already on the mirrored side; flip the mask content
      // around that destination's centre so its pixels match the frame.
      ctx.translate(dest.x + dest.w / 2, 0);
      ctx.scale(-1, 1);
      ctx.translate(-(dest.x + dest.w / 2), 0);
    }
    ctx.drawImage(canvas, dest.x, dest.y, dest.w, dest.h);
    ctx.restore();
  }
}

/**
 * Render a native-resolution PNG of the current frame plus its overlay. The
 * snapshot keeps the source pixels rather than the letterboxed display size.
 */
export async function snapshotPng(
  source: CanvasImageSource,
  width: number,
  height: number,
  detections: readonly Detection[],
  options: OverlayOptions,
  extras?: TaskExtras,
): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width));
  canvas.height = Math.max(1, Math.round(height));
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D is unavailable in this browser.');
  const rect = paintSource(ctx, source, width, height, options.mirrored);
  if (extras && extras.kind !== 'cls') paintDenseMap(ctx, rect, extras, options);
  paintSegMasks(ctx, rect, detections, options);
  paintDetections(ctx, rect, detections, options, clamp(Math.max(width, height) / 900, 1, 3));
  return canvasToBlob(canvas, 'image/png');
}
