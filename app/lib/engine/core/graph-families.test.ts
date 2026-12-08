import { readFile } from 'node:fs/promises';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { loadEngineModel } from './graph';
import type { EngineGraph } from './types';

const MODELS = ['yolov5nu', 'yolo11n', 'yolo26n'] as const;

describe('raw graph families', () => {
  for (const modelId of MODELS) {
    it(`runs ${modelId} and returns the raw [1,84,8400] tensor`, async () => {
      const graph = JSON.parse(
        await readFile(path.join(process.cwd(), `public/engine/${modelId}.json`), 'utf8'),
      ) as EngineGraph;
      const weights = await readFile(path.join(process.cwd(), `public/engine/${modelId}.bin`));
      const model = loadEngineModel({
        graph,
        weights: weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
      });
      const input = tf.zeros([1, 3, 640, 640]) as tf.Tensor4D;
      let output: tf.Tensor | undefined;
      try {
        output = model.run(input)[0];
        expect(output?.shape).toEqual([1, 84, 8400]);
        const values = output!.dataSync();
        expect(values.every((value) => Number.isFinite(value))).toBe(true);
      } finally {
        input.dispose();
        output?.dispose();
        model.dispose();
      }
    }, 120_000);
  }
});
