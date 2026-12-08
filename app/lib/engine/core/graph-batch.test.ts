import { readFile } from 'node:fs/promises';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { loadEngineModel } from './graph';
import type { EngineGraph } from './types';

describe('engine batch dimension', () => {
  it('runs a graph whose Reshape nodes baked batch 1', async () => {
    const graph = JSON.parse(
      await readFile(path.join(process.cwd(), 'public/engine/yolov8n.json'), 'utf8'),
    ) as EngineGraph;
    const bytes = await readFile(path.join(process.cwd(), 'public/engine/yolov8n.bin'));
    const model = loadEngineModel({
      graph,
      weights: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    });
    const input = tf.zeros([2, 3, 640, 640]) as tf.Tensor4D;
    const output = model.run(input)[0];
    expect(output?.shape).toEqual([2, 84, 8400]);
    input.dispose();
    output?.dispose();
    model.dispose();
  }, 120_000);
});
