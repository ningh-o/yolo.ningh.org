import '@testing-library/jest-dom/vitest';
import { configure } from '@testing-library/react';

// The real-graph suites run 640 px forward passes in parallel with the jsdom
// suites, so an async query can wait for CPU rather than for the app. Without a
// larger budget `findByText` flakes at its 1 s default on a loaded machine.
configure({ asyncUtilTimeout: 5000 });

// jsdom does not implement canvas. Components that draw should guard, and
// tests should target pure geometry/decoder logic instead of pixels.
if (!globalThis.OffscreenCanvas) {
  // @ts-expect-error minimal stub for imports that probe for it
  globalThis.OffscreenCanvas = class {
    constructor() {
      throw new Error('OffscreenCanvas is not implemented in jsdom');
    }
  };
}
