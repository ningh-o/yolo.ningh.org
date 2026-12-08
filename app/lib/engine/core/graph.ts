/**
 * Graph executor for the portable engine format.
 *
 * Initializers become immutable tensors once, and every forward pass runs the
 * ONNX node list in order. The executor does not dispose intermediate tensors:
 * callers wrap the forward pass in tf.tidy and keep only the outputs they
 * clone, so the weight tensors created here survive the tidy scope.
 */

import * as tf from '@tensorflow/tfjs';
import type { EngineGraphModel } from './model-contract';
import { executeNode } from './ops';
import type { EngineGraph, EngineModelOptions, EngineTensorInfo } from './types';

const DTYPE_BYTES: Record<EngineTensorInfo['dtype'], number> = {
  float32: 4,
  int32: 4,
  int64: 8,
  bool: 1,
};

function decodeValues(buffer: ArrayBuffer, info: EngineTensorInfo): Float32Array | Int32Array | Uint8Array {
  const bytes = DTYPE_BYTES[info.dtype];
  if (!Number.isInteger(info.offset) || !Number.isInteger(info.length) || bytes === undefined) {
    throw new Error(`Initializer "${info.name}" has a malformed offset or length.`);
  }
  if (info.offset < 0 || info.length < 0 || info.offset + info.length * bytes > buffer.byteLength) {
    throw new Error(`Initializer "${info.name}" points outside the weight blob.`);
  }
  const view = new DataView(buffer, info.offset, info.length * bytes);
  if (info.dtype === 'float32') {
    const out = new Float32Array(info.length);
    for (let index = 0; index < info.length; index++) out[index] = view.getFloat32(index * 4, true);
    return out;
  }
  if (info.dtype === 'int32') {
    const out = new Int32Array(info.length);
    for (let index = 0; index < info.length; index++) out[index] = view.getInt32(index * 4, true);
    return out;
  }
  if (info.dtype === 'int64') {
    // ONNX uses int64 for shapes, axes and split sizes. Their values are tiny;
    // TensorFlow.js only has int32, so decode without losing practical values.
    const out = new Int32Array(info.length);
    for (let index = 0; index < info.length; index++) {
      const value = view.getBigInt64(index * 8, true);
      out[index] = Number(value);
    }
    return out;
  }
  const out = new Uint8Array(info.length);
  for (let index = 0; index < info.length; index++) out[index] = view.getUint8(index);
  return out;
}

function tensorFromInitializer(buffer: ArrayBuffer, info: EngineTensorInfo): tf.Tensor {
  const values = decodeValues(buffer, info);
  const dtype = info.dtype === 'float32' ? 'float32' : info.dtype === 'bool' ? 'bool' : 'int32';
  return tf.tensor(values, info.dims, dtype);
}

export class EngineGraphModelImpl implements EngineGraphModel {
  readonly graph: EngineGraph;

  private readonly constants = new Map<string, tf.Tensor>();
  private disposed = false;

  constructor(options: EngineModelOptions) {
    this.graph = options.graph;
    if (options.weights.byteLength !== options.graph.weightBytes) {
      throw new Error(
        `Weight blob for ${options.graph.modelId} has ${options.weights.byteLength} bytes; ` +
          `the graph declares ${options.graph.weightBytes}.`,
      );
    }
    const seen = new Set<string>();
    for (const info of options.graph.initializers) {
      if (seen.has(info.name)) throw new Error(`Duplicate initializer "${info.name}" in ${graphLabel(options.graph)}.`);
      seen.add(info.name);
      if (info.length === 0) {
        throw new Error(`Initializer "${info.name}" is empty.`);
      }
      this.constants.set(info.name, tensorFromInitializer(options.weights, info));
    }
  }

  run(input: tf.Tensor4D): tf.Tensor[] {
    if (this.disposed) throw new Error(`Model ${this.graph.modelId} has been disposed.`);
    if (input.rank !== 4) throw new Error(`Engine input must be rank 4, got ${input.rank}.`);
    const values = new Map<string, tf.Tensor>();
    values.set(this.graph.inputName, input);

    for (const node of this.graph.nodes) {
      const inputs = node.inputs.map((name) => {
        if (name === '') return null;
        const value = values.get(name) ?? this.constants.get(name);
        if (!value) throw new Error(`${node.opType} "${node.name}" cannot resolve input "${name}".`);
        return value;
      });
      const outputs = executeNode(node, inputs);
      if (outputs.length !== node.outputs.length) {
        throw new Error(
          `${node.opType} "${node.name}" produced ${outputs.length} tensors but the graph declares ${node.outputs.length}.`,
        );
      }
      for (const [index, output] of outputs.entries()) {
        values.set(node.outputs[index]!, output);
      }
    }

    return this.graph.outputNames.map((name) => {
      const output = values.get(name) ?? this.constants.get(name);
      if (!output) throw new Error(`Graph output "${name}" was not produced.`);
      return output;
    });
  }

  dispose(): void {
    if (this.disposed) return;
    for (const constant of this.constants.values()) constant.dispose();
    this.constants.clear();
    this.disposed = true;
  }
}

function graphLabel(graph: EngineGraph): string {
  return `${graph.modelId} (${graph.format})`;
}

export function loadEngineModel(options: EngineModelOptions): EngineGraphModel {
  return new EngineGraphModelImpl(options);
}
