import { execFileSync } from 'node:child_process';
import { readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ENGINE_BASE_PATH, ENGINE_MODELS, engineModelLabel, engineWeightPartNames, getEngineModel } from './catalog';
import type { EngineGraph, EngineManifest } from './core/types';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const engineDir = path.join(repoRoot, 'public/engine');

const DETECTION_MODEL_IDS = ['yolov5nu', 'yolov5su', 'yolov8n', 'yolov8s', 'yolo11n', 'yolo11s', 'yolo26n', 'yolo26s'];
/** Manifest order: family, then task (detection first), then size. */
const REQUIRED_MODEL_IDS = [
  'yolov5nu',
  'yolov5su',
  'yolov8n',
  'yolov8s',
  'yolo11n',
  'yolo11s',
  'yolo11n-pose',
  'yolo11n-obb',
  'yolo11n-seg',
  'yolo11n-cls',
  'yolo26n',
  'yolo26s',
  'yolo26n-pose',
  'yolo26n-obb',
  'yolo26n-cls',
  'yolo26n-sem',
  'yolo26n-depth',
];

function readJson(file: string): unknown {
  return JSON.parse(readFileSync(file, 'utf8'));
}

function readGraph(modelId: string): EngineGraph {
  return readJson(path.join(engineDir, `${modelId}.json`)) as EngineGraph;
}

describe('engine catalog', () => {
  it('ships a graph and weight parts for every manifest entry', () => {
    const onDisk = readJson(path.join(engineDir, 'manifest.json')) as EngineManifest;
    expect(onDisk.models).not.toHaveLength(0);
    for (const entry of onDisk.models) {
      expect(statSync(path.join(engineDir, `${entry.modelId}.json`)).size).toBe(entry.graphBytes);
      let total = 0;
      for (const part of engineWeightPartNames(entry.modelId, entry.weightParts)) {
        total += statSync(path.join(engineDir, part)).size;
      }
      expect(`${entry.modelId}: ${total}`).toBe(`${entry.modelId}: ${entry.weightBytes}`);
    }
  });

  it('lists every engine checkpoint', () => {
    const ids = ENGINE_MODELS.map((model) => model.modelId);
    expect(ids).toEqual(REQUIRED_MODEL_IDS);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it('exposes labels derived from family and size', () => {
    expect(engineModelLabel('v5u', 'n')).toBe('YOLOv5nu');
    expect(engineModelLabel('v5u', 's')).toBe('YOLOv5su');
    expect(engineModelLabel('v8', 'n')).toBe('YOLOv8n');
    expect(engineModelLabel('v11', 's')).toBe('YOLO11s');
    expect(engineModelLabel('v26', 'n')).toBe('YOLO26n');
    expect(ENGINE_MODELS.map((model) => [model.modelId, model.family, model.size, model.label])).toEqual([
      ['yolov5nu', 'v5u', 'n', 'YOLOv5nu'],
      ['yolov5su', 'v5u', 's', 'YOLOv5su'],
      ['yolov8n', 'v8', 'n', 'YOLOv8n'],
      ['yolov8s', 'v8', 's', 'YOLOv8s'],
      ['yolo11n', 'v11', 'n', 'YOLO11n'],
      ['yolo11s', 'v11', 's', 'YOLO11s'],
      ['yolo11n-pose', 'v11', 'n', 'YOLO11n-pose'],
      ['yolo11n-obb', 'v11', 'n', 'YOLO11n-obb'],
      ['yolo11n-seg', 'v11', 'n', 'YOLO11n-seg'],
      ['yolo11n-cls', 'v11', 'n', 'YOLO11n-cls'],
      ['yolo26n', 'v26', 'n', 'YOLO26n'],
      ['yolo26s', 'v26', 's', 'YOLO26s'],
      ['yolo26n-pose', 'v26', 'n', 'YOLO26n-pose'],
      ['yolo26n-obb', 'v26', 'n', 'YOLO26n-obb'],
      ['yolo26n-cls', 'v26', 'n', 'YOLO26n-cls'],
      ['yolo26n-sem', 'v26', 'n', 'YOLO26n-sem'],
      ['yolo26n-depth', 'v26', 'n', 'YOLO26n-depth'],
    ]);
    expect(getEngineModel('yolov8m')).toBeUndefined();
  });

  it('describes a 640 px COCO detector for every detection graph', () => {
    for (const model of ENGINE_MODELS.filter((entry) => entry.task === 'detect')) {
      expect(DETECTION_MODEL_IDS).toContain(model.modelId);
      expect(model.inputSize).toBe(640);
      expect(model.numClasses).toBe(80);
      expect(model.graphUrl).toBe(`${ENGINE_BASE_PATH}${model.modelId}.json`);
      expect(model.weightUrls).toHaveLength(model.weightParts);
      expect(model.weightsSha256).toMatch(/^[0-9a-f]{64}$/);
    }
  });

  it('ships one runnable n-sized graph per task with a matching label list', () => {
    const byTask = new Map(
      ENGINE_MODELS.filter((entry) => entry.task !== 'detect').map((entry) => [entry.task, entry]),
    );
    expect([...byTask.keys()].sort()).toEqual(['classify', 'depth', 'obb', 'pose', 'segment', 'semantic']);
    for (const model of byTask.values()) {
      expect(model.size).toBe('n');
      // The inference adapter rejects a label list that does not match the
      // output classes, and a task head is not COCO: ImageNet for `-cls`,
      // DOTA for `-obb`, the semantic taxonomy for `-sem`.
      expect(model.labels).toHaveLength(model.numClasses);
      const graph = readGraph(model.modelId);
      expect(graph.task).toBe(model.task);
      expect(graph.numClasses).toBe(model.numClasses);
      expect(graph.inputSize).toBe(model.inputSize);
    }
    expect(byTask.get('classify')?.labels?.[0]).toBe('tench');
    expect(byTask.get('obb')?.labels?.[0]).toBe('plane');
    expect(byTask.get('pose')?.labels).toEqual(['person']);
    expect(byTask.get('semantic')?.labels?.[0]).toBe('road');
    expect(byTask.get('depth')?.labels).toEqual(['depth']);
  });

  it('points at weight parts that the graph JSON agrees with', () => {
    for (const model of ENGINE_MODELS) {
      const graph = readGraph(model.modelId);
      expect(graph.format).toBe('yolo-engine/1');
      expect(graph.modelId).toBe(model.modelId);
      expect(graph.weightParts).toEqual(engineWeightPartNames(model.modelId, model.weightParts));
      expect(model.weightUrls).toEqual(graph.weightParts.map((name) => `${ENGINE_BASE_PATH}${name}`));
      expect(graph.weightBytes).toBe(model.weightBytes);
      expect(statSync(path.join(engineDir, `${model.modelId}.json`)).size).toBe(model.graphBytes);
    }
  });

  it('ships weight parts that add up to the manifest bytes', () => {
    for (const model of ENGINE_MODELS) {
      const parts = engineWeightPartNames(model.modelId, model.weightParts);
      let total = 0;
      for (const part of parts) {
        const bytes = statSync(path.join(engineDir, part)).size;
        expect(bytes).toBeGreaterThan(0);
        expect(bytes).toBeLessThanOrEqual(20 * 1024 * 1024);
        total += bytes;
      }
      expect(total).toBe(model.weightBytes);
    }
  });

  it('passes the asset checker', () => {
    const script = path.join(repoRoot, 'scripts/check-engine-assets.mjs');
    const output = execFileSync(process.execPath, [script], { encoding: 'utf8', timeout: 15000 });
    expect(output).toContain(`manifest=${REQUIRED_MODEL_IDS.length}`);
  });
});
