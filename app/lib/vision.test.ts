import { describe, expect, it } from 'vitest';
import type { Detection } from '@/lib/types';
import { hasVisibleArea, IouTracker, iou, letterboxParams, nms, unletterboxDetection } from '@/lib/vision';

function det(x1: number, y1: number, x2: number, y2: number, conf = 0.9, cls = 0): Detection {
  return { x1, y1, x2, y2, conf, cls, label: `class-${cls}` };
}

describe('geometry', () => {
  it('computes IoU', () => {
    expect(iou({ x: 0, y: 0, w: 2, h: 2 }, { x: 1, y: 0, w: 2, h: 2 })).toBeCloseTo(1 / 3);
    expect(iou({ x: 0, y: 0, w: 1, h: 1 }, { x: 2, y: 2, w: 1, h: 1 })).toBe(0);
  });
});

describe('NMS', () => {
  it('keeps the best box and drops same-class overlaps', () => {
    const kept = nms([det(0, 0, 10, 10, 0.9), det(1, 1, 10, 10, 0.8), det(20, 20, 30, 30, 0.7)], 0.4);
    expect(kept).toHaveLength(2);
    expect(kept[0]!.conf).toBe(0.9);
  });

  it('does not suppress across classes', () => {
    const kept = nms([det(0, 0, 10, 10, 0.9, 0), det(1, 1, 10, 10, 0.8, 1)], 0.4);
    expect(kept).toHaveLength(2);
  });

  it('honours maxDet', () => {
    const many = Array.from({ length: 10 }, (_, index) => det(index * 50, 0, index * 50 + 10, 10, 0.9 - index * 0.01));
    expect(nms(many, 0.5, 3)).toHaveLength(3);
  });

  it('suppresses at exactly the IoU threshold', () => {
    // Intersection 50, union 100: IoU is exactly 0.5.
    const kept = nms([det(0, 0, 10, 10, 0.9), det(0, 0, 10, 5, 0.8)], 0.5);
    expect(kept).toHaveLength(1);
  });

  it('returns nothing when maxDet is zero', () => {
    expect(nms([det(0, 0, 10, 10)], 0.5, 0)).toEqual([]);
  });
});

describe('letterbox', () => {
  it('maps a detection back to the source frame', () => {
    const lb = letterboxParams(1280, 720, 640);
    expect(lb.scale).toBeCloseTo(0.5);
    expect(lb.padY).toBe(140);
    const mapped = unletterboxDetection(det(320, 300, 640, 460), lb);
    expect(mapped.x1).toBeCloseTo(640);
    expect(mapped.y1).toBeCloseTo(320);
    expect(mapped.x2).toBeCloseTo(1280);
    expect(mapped.y2).toBeCloseTo(640);
  });

  it('marks a box collapsed into the letterbox padding as invisible', () => {
    const lb = letterboxParams(1280, 720, 640);
    const mapped = unletterboxDetection(det(100, 10, 200, 30), lb);
    expect(mapped.y1).toBe(0);
    expect(mapped.y2).toBe(0);
    expect(hasVisibleArea(mapped)).toBe(false);
    expect(hasVisibleArea(det(0, 0, 1, 1))).toBe(true);
  });
});

describe('IoU tracker', () => {
  it('keeps an id across small movements and expires stale tracks', () => {
    const tracker = new IouTracker(0.3, 2);
    const first = tracker.update([det(0, 0, 20, 20)], 0);
    const second = tracker.update([det(2, 0, 22, 20)], 1);
    expect(first[0]!.trackId).toBe(second[0]!.trackId);
    tracker.update([], 4);
    const reappeared = tracker.update([det(2, 0, 22, 20)], 5);
    expect(reappeared[0]!.trackId).not.toBe(second[0]!.trackId);
  });

  it('starts a new track when the class changes', () => {
    const tracker = new IouTracker(0.3, 2);
    const first = tracker.update([det(0, 0, 20, 20, 0.9, 2)], 0);
    const second = tracker.update([det(1, 0, 21, 20, 0.9, 7)], 1);
    // The same box must not keep its id while changing label (truck → car).
    expect(second[0]!.cls).toBe(7);
    expect(second[0]!.trackId).not.toBe(first[0]!.trackId);
  });
});
