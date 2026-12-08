import { describe, expect, it } from 'vitest';
import { LARGE_CHECKPOINT_BYTES, LARGE_CHECKPOINT_TEXT, needsLargeCheckpointWarning } from './use-compile-model';

describe('large checkpoint guard', () => {
  it('allows a medium checkpoint through without a warning', () => {
    // yolo11m.pt is roughly 39 MB; it stays a one-click compile.
    expect(needsLargeCheckpointWarning(39 * 1024 * 1024)).toBe(false);
    expect(needsLargeCheckpointWarning(LARGE_CHECKPOINT_BYTES)).toBe(false);
  });

  it('asks before compiling a checkpoint over the budget', () => {
    expect(needsLargeCheckpointWarning(LARGE_CHECKPOINT_BYTES + 1)).toBe(true);
    expect(needsLargeCheckpointWarning(109 * 1024 * 1024)).toBe(true);
  });

  it('has bilingual warning copy for both rooms', () => {
    expect(LARGE_CHECKPOINT_TEXT.en).toContain('more memory');
    expect(LARGE_CHECKPOINT_TEXT.zh).toContain('内存');
  });
});
