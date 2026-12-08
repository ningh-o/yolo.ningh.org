/**
 * The browser compile pipeline: engine graph + weights → LiteRT, and the
 * metadata that travels with the cached artifact.
 *
 * The first block exercises the exported flatbuffer and its metadata from a
 * hand-built detection graph, so a failure names the exact step. The second
 * block runs a real bundled graph through the same path and decodes the shape
 * LiteRT would hand back: that is the integration gate between the exporter
 * and the inference decoder. LiteRT itself needs WebGPU or the wasm runtime,
 * so the parity run for the shipped graphs lives in `pnpm smoke:litert`.
 */

import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { decodeDetections } from '@/lib/inference/decoder';
import { letterboxParams } from '@/lib/vision';
import type { EngineAttrValue, EngineGraph, EngineNode, EngineTensorInfo } from '../core/types';
import { compiledModelMeta, compileGraphToTflite, decoderForGraph, litertTaskForGraph } from './local-model';

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/** Weight blob plus the initializer table an engine graph carries. */
class Weights {
  private readonly parts: Uint8Array[] = [];
  private readonly infos: EngineTensorInfo[] = [];
  private bytes = 0;

  add(name: string, dims: number[], values: Float32Array): this {
    this.infos.push({
      name,
      dims,
      dtype: 'float32',
      offset: this.bytes,
      length: dims.reduce((total, value) => total * value, 1),
      trainable: true,
    });
    const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength).slice();
    this.parts.push(bytes);
    this.bytes += bytes.byteLength;
    return this;
  }

  blob(): ArrayBuffer {
    const joined = new Uint8Array(this.bytes);
    let offset = 0;
    for (const part of this.parts) {
      joined.set(part, offset);
      offset += part.byteLength;
    }
    return joined.buffer;
  }

  initializers(): EngineTensorInfo[] {
    return this.infos;
  }
}

function node(
  opType: string,
  inputs: string[],
  outputs: string[],
  attrs: Record<string, EngineAttrValue> = {},
): EngineNode {
  return { opType, name: `/${opType}_${outputs[0]}`, inputs, outputs, attrs };
}

function detectionGraph(inputSize = 8): { graph: EngineGraph; weights: ArrayBuffer } {
  const weights = new Weights()
    .add('w', [1, 3, 1, 1], new Float32Array([0.5, 0.25, 0.125]))
    .add('b', [1], new Float32Array([0.75]));
  const graph: EngineGraph = {
    format: 'yolo-engine/1',
    modelId: 'test-detector',
    family: 'v11',
    size: 'n',
    numClasses: 2,
    inputSize,
    inputName: 'images',
    outputNames: ['output0'],
    nodes: [
      node('Conv', ['images', 'w', 'b'], ['c1'], {
        pads: [0, 0, 0, 0],
        strides: [1, 1],
        kernel_shape: [1, 1],
        group: 1,
      }),
      node('Sigmoid', ['c1'], ['output0']),
    ],
    initializers: weights.initializers(),
    weightParts: [],
    weightBytes: weights.blob().byteLength,
  };
  return { graph, weights: weights.blob() };
}

// ---------------------------------------------------------------------------
// Artifact and metadata
// ---------------------------------------------------------------------------

describe('compiled artifact metadata', () => {
  it('maps the graph task and decoder onto the worker vocabulary', () => {
    const { graph } = detectionGraph();
    expect(litertTaskForGraph(graph)).toBe('detect');
    expect(litertTaskForGraph({ ...graph, task: 'segment' })).toBe('seg');
    expect(litertTaskForGraph({ ...graph, task: 'classify' })).toBe('cls');
    expect(litertTaskForGraph({ ...graph, task: 'semantic' })).toBe('sem');
    expect(litertTaskForGraph({ ...graph, task: 'depth' })).toBe('depth');
    expect(decoderForGraph(graph)).toBe('yolov8');
    expect(decoderForGraph({ ...graph, outputLayout: 'end2end' })).toBe('end2end');
  });

  it('keeps labels, task and input size for the IndexedDB record', () => {
    const { graph, weights } = detectionGraph();
    const artifact = compileGraphToTflite(graph, weights);
    const meta = compiledModelMeta(graph, artifact, {
      name: 'Uploaded',
      sourceName: 'yolov8n.pt',
      source: 'pt',
      labels: ['cat', 'dog'],
      id: 'local_test',
      createdAt: 7,
      sourceSha256: 'a'.repeat(64),
    });
    expect(meta).toMatchObject({
      id: 'local_test',
      name: 'Uploaded',
      source: 'pt',
      modelId: 'test-detector',
      labels: ['cat', 'dog'],
      task: 'detect',
      inputSize: 8,
      decoder: 'yolov8',
      bytes: artifact.byteLength,
      createdAt: 7,
      sourceSha256: 'a'.repeat(64),
    });
  });

  it('refuses a label list that does not match the graph output', () => {
    const { graph, weights } = detectionGraph();
    const artifact = compileGraphToTflite(graph, weights);
    expect(() =>
      compiledModelMeta(graph, artifact, {
        name: 'Mismatch',
        sourceName: 'x.pt',
        source: 'pt',
        labels: ['only-one'],
      }),
    ).toThrow(/emits 2 classes but 1 labels/);
  });
});

// ---------------------------------------------------------------------------
// Integration: a bundled graph, the exported artifact and decode
// ---------------------------------------------------------------------------

describe('graph → tflite → decode', () => {
  it('exports the bundled graph and keeps the detection layout', async () => {
    const graphJson = await readFile(path.join(process.cwd(), 'public/engine/yolo11n.json'), 'utf8');
    const graph = JSON.parse(graphJson) as EngineGraph;
    const bin = await readFile(path.join(process.cwd(), 'public/engine/yolo11n.bin'));
    const base = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);

    const artifact = compileGraphToTflite(graph, base);

    // TFL3 identifier, and the artifact is not a partial export.
    expect(new TextDecoder().decode(artifact.subarray(4, 8))).toBe('TFL3');
    expect(artifact.byteLength).toBeGreaterThan(base.byteLength / 2);

    // The exported output keeps the graph's [1, 4+C, N] head, which is what the
    // worker's decoder receives from LiteRT.
    expect(graph.outputNames).toEqual(['output0']);
    const labels = Array.from({ length: graph.numClasses }, (_, index) => `class_${index}`);
    const meta = compiledModelMeta(graph, artifact, {
      name: 'yolo11n upload',
      sourceName: 'yolo11n.pt',
      source: 'pt',
      labels,
    });
    expect(meta.task).toBe('detect');
    expect(meta.inputSize).toBe(640);
    expect(meta.labels).toHaveLength(graph.numClasses);

    // The decode half: a head with the artifact's declared layout produces a
    // box in source pixels, which is the contract the worker relies on.
    const anchors = 3;
    const channels = 4 + graph.numClasses;
    const head = new Float32Array(anchors * channels);
    head[0 * anchors] = 320;
    head[1 * anchors] = 240;
    head[2 * anchors] = 64;
    head[3 * anchors] = 32;
    head[(4 + 3) * anchors] = 0.9;
    const detections = decodeDetections([{ data: head, dims: [1, channels, anchors] }], {
      labels,
      inputSize: 640,
      decoder: 'yolov8',
      letterbox: letterboxParams(640, 640, 640),
      conf: 0.25,
      iou: 0.45,
      maxDet: 10,
    });
    expect(detections).toHaveLength(1);
    expect(detections[0]?.label).toBe('class_3');
    expect(detections[0]?.x1).toBeCloseTo(288);
    expect(detections[0]?.y1).toBeCloseTo(224);
  }, 120_000);
});
