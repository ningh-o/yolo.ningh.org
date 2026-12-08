/**
 * Geometry, NMS and letterbox helpers shared by the playground and the
 * inference worker. Boxes flowing through this module are pixel `Detection`
 * records; nothing here persists normalised labels anymore.
 */

import type { Detection } from '@/lib/types';

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function uid(prefix = 'id'): string {
  const uuid =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  return `${prefix}_${uuid}`;
}

export function iou(a: Rect, b: Rect): number {
  const ax2 = a.x + a.w;
  const ay2 = a.y + a.h;
  const bx2 = b.x + b.w;
  const by2 = b.y + b.h;
  const ix = Math.max(0, Math.min(ax2, bx2) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(ay2, by2) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const union = a.w * a.h + b.w * b.h - inter;
  return union <= 0 ? 0 : inter / union;
}

/**
 * Greedy class-wise NMS. Input detections use pixel coordinates. Returns a
 * filtered array in descending confidence order.
 */
export function nms(detections: Detection[], iouThreshold: number, maxDet = 300): Detection[] {
  if (detections.length === 0) return [];
  const byClass = new Map<number, Detection[]>();
  for (const det of detections) {
    const list = byClass.get(det.cls);
    if (list) list.push(det);
    else byClass.set(det.cls, [det]);
  }

  const kept: Detection[] = [];
  for (const list of byClass.values()) {
    list.sort((a, b) => b.conf - a.conf);
    const local: Detection[] = [];
    for (const candidate of list) {
      let keep = true;
      for (const accepted of local) {
        if (
          iou(
            { x: candidate.x1, y: candidate.y1, w: candidate.x2 - candidate.x1, h: candidate.y2 - candidate.y1 },
            { x: accepted.x1, y: accepted.y1, w: accepted.x2 - accepted.x1, h: accepted.y2 - accepted.y1 },
          ) >= iouThreshold
        ) {
          keep = false;
          break;
        }
      }
      if (keep) local.push(candidate);
      if (local.length >= maxDet) break;
    }
    kept.push(...local);
  }

  return kept.sort((a, b) => b.conf - a.conf).slice(0, maxDet);
}

export interface Letterbox {
  scale: number;
  padX: number;
  padY: number;
  /** Final square canvas size. */
  size: number;
  /** Original source dimensions. */
  srcWidth: number;
  srcHeight: number;
}

export function letterboxParams(srcWidth: number, srcHeight: number, size: number): Letterbox {
  const scale = Math.min(size / srcWidth, size / srcHeight);
  const newW = Math.round(srcWidth * scale);
  const newH = Math.round(srcHeight * scale);
  return {
    scale,
    padX: Math.floor((size - newW) / 2),
    padY: Math.floor((size - newH) / 2),
    size,
    srcWidth,
    srcHeight,
  };
}

/** Map a Detection from letterboxed pixels back onto the source frame. */
export function unletterboxDetection(det: Detection, lb: Letterbox): Detection {
  const x1 = clamp((det.x1 - lb.padX) / lb.scale, 0, lb.srcWidth);
  const y1 = clamp((det.y1 - lb.padY) / lb.scale, 0, lb.srcHeight);
  const x2 = clamp((det.x2 - lb.padX) / lb.scale, 0, lb.srcWidth);
  const y2 = clamp((det.y2 - lb.padY) / lb.scale, 0, lb.srcHeight);
  return { ...det, x1, y1, x2, y2 };
}

/**
 * A box clipped entirely into the letterbox padding collapses to the frame
 * edge; it is not a real detection and must not reach the UI or NMS.
 */
export function hasVisibleArea(det: Detection, minSide = 0.5): boolean {
  return det.x2 - det.x1 >= minSide && det.y2 - det.y1 >= minSide;
}

/** A tiny greedy IoU tracker for the live playground. */
export class IouTracker {
  private nextId = 1;
  private tracks: { id: number; det: Detection; lastSeen: number }[] = [];

  constructor(
    private readonly iouThreshold = 0.3,
    private readonly maxAge = 15,
  ) {}

  update(detections: Detection[], frame: number): Detection[] {
    const assigned = new Set<number>();
    const output: Detection[] = [];

    for (const det of detections) {
      let best: { track: { id: number; det: Detection; lastSeen: number }; score: number } | null = null;
      for (const track of this.tracks) {
        if (assigned.has(track.id)) continue;
        // A track keeps one class: matching on IoU alone would relabel a box
        // (truck → car) while keeping its id, corrupting the track history.
        if (track.det.cls !== det.cls) continue;
        const score = iou(
          { x: det.x1, y: det.y1, w: det.x2 - det.x1, h: det.y2 - det.y1 },
          { x: track.det.x1, y: track.det.y1, w: track.det.x2 - track.det.x1, h: track.det.y2 - track.det.y1 },
        );
        if (score >= this.iouThreshold && (!best || score > best.score)) {
          best = { track, score };
        }
      }
      if (best) {
        assigned.add(best.track.id);
        best.track.det = det;
        best.track.lastSeen = frame;
        output.push({ ...det, trackId: best.track.id });
      } else {
        const id = this.nextId++;
        this.tracks.push({ id, det, lastSeen: frame });
        output.push({ ...det, trackId: id });
      }
    }

    this.tracks = this.tracks.filter((track) => frame - track.lastSeen <= this.maxAge);
    return output;
  }

  reset(): void {
    this.tracks = [];
    this.nextId = 1;
  }
}
