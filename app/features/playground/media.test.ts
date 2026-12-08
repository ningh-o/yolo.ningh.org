import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { LITERT_TASKS } from '@/lib/inference/litert-assets';
import { demoSampleForTask, describeMediaError, SAMPLE_SOURCES, samplesForTask, TASK_SAMPLES } from './media';

const publicDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../public');
const sampleIds = new Set(SAMPLE_SOURCES.map((sample) => sample.id));

describe('sample sources', () => {
  it('orders at least one sample for every task', () => {
    for (const task of LITERT_TASKS) {
      expect(samplesForTask(task).length, task).toBeGreaterThan(0);
    }
  });

  it('only names samples that exist', () => {
    for (const task of LITERT_TASKS) {
      for (const id of TASK_SAMPLES[task]) {
        expect(sampleIds.has(id), `${task}: ${id}`).toBe(true);
      }
    }
  });

  it('lists every shipped sample under some task', () => {
    const listed = new Set(LITERT_TASKS.flatMap((task) => TASK_SAMPLES[task]));
    for (const id of sampleIds) {
      expect(listed.has(id), id).toBe(true);
    }
  });

  it('uses the first sample of a task as its demo', () => {
    for (const task of LITERT_TASKS) {
      expect(demoSampleForTask(task)?.id).toBe(TASK_SAMPLES[task][0]);
    }
  });

  it('keeps aerial scenes out of detect and leads seg with the wildlife frame', () => {
    const detect = samplesForTask('detect').map((sample) => sample.id);
    expect(detect).not.toContain('boats');
    expect(detect).not.toContain('vehicles');
    expect(demoSampleForTask('seg')?.id).toBe('african-wildlife');
    expect(demoSampleForTask('obb')?.id).toBe('boats');
  });

  it('points every sample at a file that ships', () => {
    for (const sample of SAMPLE_SOURCES) {
      expect(existsSync(path.join(publicDir, sample.path)), sample.path).toBe(true);
    }
  });

  it('keeps ids unique and labels file-shaped', () => {
    expect(sampleIds.size).toBe(SAMPLE_SOURCES.length);
    for (const sample of SAMPLE_SOURCES) {
      expect(sample.label).toMatch(/\.(jpe?g|png|webp)$/);
    }
  });
});

describe('media errors', () => {
  it('maps decode and unsupported-source codes to the codec message', () => {
    expect(describeMediaError(3)).toBe(
      "This video's codec is not supported by this browser. Try an H.264 MP4 or WebM.",
    );
    expect(describeMediaError(4)).toBe(
      "This video's codec is not supported by this browser. Try an H.264 MP4 or WebM.",
    );
  });

  it('maps every other failure to the generic playback message', () => {
    expect(describeMediaError(1)).toBe('The browser could not play this media.');
    expect(describeMediaError(2)).toBe('The browser could not play this media.');
    expect(describeMediaError(undefined)).toBe('The browser could not play this media.');
  });
});
