import { describe, expect, it } from 'vitest';
import { maskDestination } from './overlay';

const rect = { x: 5, y: 7, w: 200, h: 100, scale: 2 };
const region = { x: 10, y: 20, w: 20, h: 30 };

describe('mask destination', () => {
  it('places an un-mirrored mask at its source rectangle', () => {
    expect(maskDestination(region, rect, false)).toEqual({ x: 25, y: 47, w: 40, h: 60 });
  });

  it('mirrors the mask position with the frame, not just its pixels', () => {
    expect(maskDestination(region, rect, true)).toEqual({ x: 145, y: 47, w: 40, h: 60 });
  });

  it('leaves a full-frame mask in place when mirroring', () => {
    const full = { x: 0, y: 0, w: 100, h: 100 };
    expect(maskDestination(full, rect, true).x).toBe(maskDestination(full, rect, false).x);
  });

  it('never collapses the drawn rectangle below one pixel', () => {
    expect(maskDestination({ x: 0, y: 0, w: 0.1, h: 0.1 }, rect, false)).toMatchObject({ w: 1, h: 1 });
  });
});
