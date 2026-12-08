import { readFile } from 'node:fs/promises';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { loadEngineModel } from './graph';
import type { EngineGraph } from './types';

describe('real engine graph smoke', () => {
  it('runs a raw YOLOv8n graph with finite detections output', async () => {
    const graph = JSON.parse(
      await readFile(path.join(process.cwd(), 'public/engine/yolov8n.json'), 'utf8'),
    ) as EngineGraph;
    const weights = await readFile(path.join(process.cwd(), 'public/engine/yolov8n.bin'));
    const model = loadEngineModel({
      graph,
      weights: weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
    });
    expect(graph.initializers.length).toBeGreaterThan(100);
    const input = tf.zeros([1, 3, 640, 640]) as tf.Tensor4D;
    let output: tf.Tensor | undefined;
    try {
      output = model.run(input)[0];
      if (!output) throw new Error('No graph output.');
      expect(output.shape).toEqual([1, 84, 8400]);
      const values = output.dataSync();
      let finite = 0;
      for (const value of values) if (Number.isFinite(value)) finite++;
      expect(finite).toBe(values.length);
    } finally {
      input.dispose();
      output?.dispose();
      model.dispose();
    }
  }, 120_000);
});
