import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { loadEngineModel } from './graph';
import type { EngineGraph, EngineManifest } from './types';

/**
 * The bundled `n` task graphs and the output layout each task adapter expects.
 *
 * A 640 px forward pass is 6–18 s on CPU, so only the cheapest head (224 px
 * classification) is executed here; that keeps the jsdom suites from being
 * starved by nine parallel graph runs. `scripts/smoke-browser.mjs` runs every
 * task graph on WebGPU in the browser, and `scripts/check-engine-assets.mjs`
 * validates the structure of all of them.
 */
const TASKS = [
  { modelId: 'yolo11n-pose', task: 'pose' },
  { modelId: 'yolo11n-obb', task: 'obb' },
  { modelId: 'yolo11n-seg', task: 'segment' },
  { modelId: 'yolo11n-cls', task: 'classify' },
  { modelId: 'yolo26n-pose', task: 'pose' },
  { modelId: 'yolo26n-obb', task: 'obb' },
  { modelId: 'yolo26n-cls', task: 'classify' },
  { modelId: 'yolo26n-sem', task: 'semantic' },
  { modelId: 'yolo26n-depth', task: 'depth' },
] as const;

const engineDir = path.join(process.cwd(), 'public/engine');

async function readGraph(modelId: string): Promise<EngineGraph> {
  return JSON.parse(await readFile(path.join(engineDir, `${modelId}.json`), 'utf8')) as EngineGraph;
}

describe('bundled task graphs', () => {
  it('declares the task, classes and a single weight file for every head', async () => {
    const manifest = JSON.parse(await readFile(path.join(engineDir, 'manifest.json'), 'utf8')) as EngineManifest;
    for (const { modelId, task } of TASKS) {
      const graph = await readGraph(modelId);
      const entry = manifest.models.find((model) => model.modelId === modelId);
      expect(entry, `${modelId} is missing from the manifest`).toBeTruthy();
      expect(graph.task).toBe(task);
      expect(graph.size).toBe('n');
      expect(graph.weightParts).toEqual([`${modelId}.bin`]);
      expect(entry?.task).toBe(task);
      expect(entry?.labels).toHaveLength(graph.numClasses);
      const { size } = await stat(path.join(engineDir, `${modelId}.bin`));
      expect(size).toBe(entry?.weightBytes);
      // Single file: no `s`-style chunking for any task head.
      expect(entry?.weightParts).toBe(1);
      expect(size).toBeLessThan(25 * 1024 * 1024);
    }
  });

  for (const modelId of ['yolo11n-cls', 'yolo26n-cls']) {
    it(`runs ${modelId} and emits the classification vector`, async () => {
      const graph = await readGraph(modelId);
      const weights = await readFile(path.join(engineDir, `${modelId}.bin`));
      const model = loadEngineModel({
        graph,
        weights: weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength),
      });
      const input = tf.zeros([1, 3, graph.inputSize, graph.inputSize]) as tf.Tensor4D;
      const result = model.run(input);
      try {
        expect(result.map((tensor) => tensor.shape.join('x'))).toEqual(['1x1000']);
        expect(Number.isFinite(result[0]!.dataSync()[0])).toBe(true);
      } finally {
        for (const tensor of result) tensor.dispose();
        input.dispose();
        model.dispose();
      }
    }, 120_000);
  }
});
