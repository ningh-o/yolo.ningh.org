/**
 * `.tflite` exporter tests: file structure, tensor shapes, operator mapping,
 * weight repacking, layout handling, and the explicit failures.
 *
 * The graphs here are hand-built so each test states exactly which operator and
 * which layout decision it exercises. The bundled models go through the browser
 * parity harness instead, because loading them needs WebGPU or the LiteRT wasm
 * runtime, neither of which belongs in the vitest suite.
 */

import { describe, expect, it } from 'vitest';
import type { EngineAttrValue, EngineGraph, EngineNode, EngineTensorInfo } from '../core/types';
import { exportTfliteModel, repackConvFilter, repackDepthwiseFilter, repackTransposeConvFilter } from './tflite';
import { OPTIONS_FIELD, TENSOR_FIELD, TFLITE_OP, TFLITE_OPTIONS } from './tflite-schema';

/** Build a weight blob plus the initializer table that describes it. */
class Weights {
  private readonly parts: Uint8Array[] = [];
  private readonly infos: EngineTensorInfo[] = [];
  private bytes = 0;

  add(name: string, dims: number[], values: Float32Array): this {
    return this.push(name, dims, 'float32', new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  }

  addInt32(name: string, dims: number[], values: number[]): this {
    return this.push(name, dims, 'int32', new Uint8Array(Int32Array.from(values).buffer));
  }

  private push(name: string, dims: number[], dtype: EngineTensorInfo['dtype'], bytes: Uint8Array): this {
    this.infos.push({
      name,
      dims,
      dtype,
      offset: this.bytes,
      length: dims.reduce((total, value) => total * value, 1),
      trainable: true,
    });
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

const filled = (length: number, value = 0.5): Float32Array => new Float32Array(length).fill(value);

function convValues(out: number, input: number, kernel: number): Float32Array {
  return filled(out * input * kernel * kernel, 0.25);
}

interface GraphSpec {
  inputSize: number;
  nodes: EngineNode[];
  outputNames: string[];
  weights: Weights;
}

function node(
  opType: string,
  inputs: string[],
  outputs: string[],
  attrs: Record<string, EngineAttrValue> = {},
): EngineNode {
  const name = `/test/${opType}_${outputs[0] ?? 'out'}`.replace(/[^A-Za-z0-9/._-]/g, '_');
  return { opType, name, inputs, outputs, attrs };
}

const conv = (inputs: string[], outputs: string[], attrs: Record<string, EngineAttrValue> = {}): EngineNode =>
  node('Conv', inputs, outputs, { pads: [0, 0, 0, 0], strides: [1, 1], kernel_shape: [1, 1], group: 1, ...attrs });

function engineGraph(spec: GraphSpec): EngineGraph {
  return {
    format: 'yolo-engine/1',
    modelId: 'test',
    family: 'v11',
    size: 'n',
    numClasses: 1,
    inputSize: spec.inputSize,
    inputName: 'images',
    outputNames: spec.outputNames,
    nodes: spec.nodes,
    initializers: spec.weights.initializers(),
    weightParts: [],
    weightBytes: spec.weights.blob().byteLength,
  };
}

interface TensorRecord {
  name: string;
  dims: number[];
  type: number;
  buffer: number;
  hasRank: number;
}

interface OperatorRecord {
  builtin: number;
  inputs: number[];
  outputs: number[];
  optionsType: number;
  /** Option fields read as int32, u8 and float32 (each schema field has one width). */
  options: Record<number, number>;
  optionBytes: Record<number, number>;
  optionFloats: Record<number, number>;
}

/** Minimal reader for the exported file: tensors, buffers and operators. */
class ModelReader {
  private readonly data: DataView;

  constructor(private readonly bytes: Uint8Array) {
    this.data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (new TextDecoder().decode(bytes.subarray(4, 8)) !== 'TFL3') throw new Error('missing TFL3 identifier');
  }

  private u8(position: number): number {
    return this.data.getUint8(position);
  }

  private u16(position: number): number {
    return this.data.getUint16(position, true);
  }

  private i32(position: number): number {
    return this.data.getInt32(position, true);
  }

  private u32(position: number): number {
    return this.data.getUint32(position, true);
  }

  private table(position: number) {
    const vtable = position - this.i32(position);
    return { pos: position, vtable, vtableSize: this.u16(vtable) };
  }

  private field(entry: { pos: number; vtable: number; vtableSize: number }, id: number): number | null {
    const slot = 4 + id * 2;
    if (slot >= entry.vtableSize) return null;
    const offset = this.u16(entry.vtable + slot);
    return offset === 0 ? null : entry.pos + offset;
  }

  private child(entry: { pos: number; vtable: number; vtableSize: number }, id: number) {
    const offset = this.field(entry, id);
    return offset === null ? null : this.table(offset + this.u32(offset));
  }

  private vectorStart(entry: { pos: number; vtable: number; vtableSize: number }, id: number): number {
    const offset = this.field(entry, id);
    return offset === null ? 0 : offset + this.u32(offset);
  }

  private ints(entry: { pos: number; vtable: number; vtableSize: number }, id: number): number[] {
    const start = this.vectorStart(entry, id);
    const count = start === 0 ? 0 : this.u32(start);
    return Array.from({ length: count }, (_, index) => this.i32(start + 4 + index * 4));
  }

  private tables(entry: { pos: number; vtable: number; vtableSize: number }, id: number) {
    const start = this.vectorStart(entry, id);
    const count = start === 0 ? 0 : this.u32(start);
    return Array.from({ length: count }, (_, index) => {
      const item = start + 4 + index * 4;
      return this.table(item + this.u32(item));
    });
  }

  private text(entry: { pos: number; vtable: number; vtableSize: number }, id: number): string {
    const start = this.vectorStart(entry, id);
    if (start === 0) return '';
    return new TextDecoder().decode(
      new Uint8Array(this.data.buffer, this.data.byteOffset + start + 4, this.u32(start)),
    );
  }

  private byteVector(entry: { pos: number; vtable: number; vtableSize: number }, id: number): Uint8Array {
    const start = this.vectorStart(entry, id);
    const count = start === 0 ? 0 : this.u32(start);
    return this.bytes.slice(start + 4, start + 4 + count);
  }

  read(): {
    version: number;
    subgraphs: number;
    inputs: number[];
    outputs: number[];
    tensors: TensorRecord[];
    operators: OperatorRecord[];
    buffers: Uint8Array[];
  } {
    const model = this.table(this.u32(0));
    const subgraphs = this.tables(model, 2);
    const subgraph = subgraphs[0];
    if (!subgraph) throw new Error('no subgraph');
    const codes = this.tables(model, 1).map((code) => {
      const field = this.field(code, 3);
      return field === null ? 0 : this.i32(field);
    });
    const tensors = this.tables(subgraph, 0).map((tensor): TensorRecord => {
      const type = this.field(tensor, 1);
      const buffer = this.field(tensor, 2);
      const hasRank = this.field(tensor, TENSOR_FIELD.hasRank);
      return {
        name: this.text(tensor, 3),
        dims: this.ints(tensor, 0),
        type: type === null ? 0 : this.u8(type),
        buffer: buffer === null ? 0 : this.u32(buffer),
        hasRank: hasRank === null ? 0 : this.u8(hasRank),
      };
    });
    const operators = this.tables(subgraph, 3).map((operator): OperatorRecord => {
      const options = this.child(operator, 4);
      const fields: Record<number, number> = {};
      const bytes: Record<number, number> = {};
      const floats: Record<number, number> = {};
      if (options) {
        for (let id = 0; id < 16; id++) {
          const offset = this.field(options, id);
          if (offset === null) continue;
          fields[id] = this.i32(offset);
          bytes[id] = this.u8(offset);
          floats[id] = this.data.getFloat32(offset, true);
        }
      }
      const opcode = this.field(operator, 0);
      const type = this.field(operator, 3);
      return {
        builtin: codes[opcode === null ? 0 : this.u32(opcode)] ?? -1,
        inputs: this.ints(operator, 1),
        outputs: this.ints(operator, 2),
        optionsType: type === null ? 0 : this.u8(type),
        options: fields,
        optionBytes: bytes,
        optionFloats: floats,
      };
    });
    return {
      version: (() => {
        const version = this.field(model, 0);
        return version === null ? 3 : this.u32(version);
      })(),
      subgraphs: subgraphs.length,
      inputs: this.ints(subgraph, 1),
      outputs: this.ints(subgraph, 2),
      tensors,
      operators,
      buffers: this.tables(model, 4).map((buffer) => this.byteVector(buffer, 0)),
    };
  }
}

function run(spec: GraphSpec) {
  const graph = engineGraph(spec);
  const result = exportTfliteModel({ graph, weights: spec.weights.blob() });
  const model = new ModelReader(result.bytes).read();
  const tensor = (index: number | undefined): TensorRecord | undefined =>
    index === undefined ? undefined : model.tensors[index];
  const floats = (index: number | undefined): number[] => {
    const entry = tensor(index);
    const buffer = entry ? model.buffers[entry.buffer] : undefined;
    if (!buffer) return [];
    return Array.from(new Float32Array(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)));
  };
  const ints = (index: number | undefined): number[] => {
    const entry = tensor(index);
    const buffer = entry ? model.buffers[entry.buffer] : undefined;
    if (!buffer) return [];
    return Array.from(new Int32Array(buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength)));
  };
  const builtins = model.operators.map((operator) => operator.builtin);
  return { graph, result, model, tensor, floats, ints, builtins };
}

describe('exportTfliteModel structure', () => {
  it('writes a version-3 model with one subgraph, the graph input and its outputs', () => {
    const weights = new Weights().add('w', [2, 3, 1, 1], convValues(2, 3, 1)).add('b', [2], filled(2));
    const { model, builtins } = run({
      inputSize: 8,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['c1']), node('Sigmoid', ['c1'], ['out'])],
      outputNames: ['out'],
    });
    expect(model.version).toBe(3);
    expect(model.subgraphs).toBe(1);
    expect(model.inputs).toEqual([0]);
    expect(model.tensors[0]?.dims).toEqual([1, 3, 8, 8]);
    // The graph contract is channels-first, so a rank-4 output is transposed back.
    expect(model.tensors[model.outputs[0] ?? 0]?.dims).toEqual([1, 2, 8, 8]);
    expect(model.buffers[0]?.byteLength).toBe(0);
    expect(model.buffers.length).toBeGreaterThan(2);
    expect(builtins).toEqual([TFLITE_OP.TRANSPOSE, TFLITE_OP.CONV_2D, TFLITE_OP.LOGISTIC, TFLITE_OP.TRANSPOSE]);
  });

  it('gives every tensor a rank so none of them looks dynamic', () => {
    const weights = new Weights().add('w', [1, 3, 1, 1], convValues(1, 3, 1)).add('b', [1], filled(1));
    const { model } = run({
      inputSize: 4,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['out'])],
      outputNames: ['out'],
    });
    expect(model.tensors.every((entry) => entry.hasRank === 1)).toBe(true);
  });

  it('stores filter and bias bytes as buffers', () => {
    const filter = Float32Array.from([1, 2, 3, 4, 5, 6]);
    const weights = new Weights().add('w', [2, 3, 1, 1], filter).add('b', [2], Float32Array.from([0.25, 0.75]));
    const { model, tensor, floats } = run({
      inputSize: 4,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['out'])],
      outputNames: ['out'],
    });
    const filterTensor = model.tensors.find((entry) => entry.name === 'w.tflite');
    expect(tensor(filterTensor?.buffer ? model.tensors.indexOf(filterTensor) : undefined)?.dims).toEqual([2, 1, 1, 3]);
    // A 1x1 kernel is already OHWI, so the values survive repacking unchanged.
    const values = floats(model.tensors.indexOf(filterTensor ?? model.tensors[0]!));
    expect(values.map((value) => Math.round(value))).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('encodes float and int payloads little-endian', () => {
    // A 1x1 conv keeps the filter values untouched, so the bytes below are the
    // encoder's output rather than a repacking artifact.
    const weights = new Weights()
      .add('w', [1, 2, 1, 1], Float32Array.from([1.5, -2.5]))
      .add('b', [1], Float32Array.from([1]));
    const { model } = run({
      inputSize: 4,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['c1']), node('Pad', ['c1'], ['out'], { pads: [0, 0, 1, 1, 0, 0, 1, 1] })],
      outputNames: ['out'],
    });
    const bytesOf = (name: string): number[] => {
      const entry = model.tensors.find((tensor) => tensor.name === name);
      if (!entry) throw new Error(`no tensor named ${name}`);
      return Array.from(model.buffers[entry.buffer] ?? []);
    };
    // 1.0f = 0x3f800000, 1.5f = 0x3fc00000, -2.5f = 0xc0200000.
    expect(bytesOf('b.tflite')).toEqual([0x00, 0x00, 0x80, 0x3f]);
    expect(bytesOf('w.tflite')).toEqual([0x00, 0x00, 0xc0, 0x3f, 0x00, 0x00, 0x20, 0xc0]);
    // The Pad node's `[4, 2]` paddings vector: eight int32 values, four of them
    // zero (the batch and channel rows) and four set to 1.
    expect(bytesOf('/test/Pad_out.pads')).toEqual([
      0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    ]);
  });
});

describe('operator mapping', () => {
  it('pads explicitly when TFLite SAME would slide the window (k3 s2 pad1)', () => {
    const weights = new Weights().add('w', [4, 3, 3, 3], convValues(4, 3, 3)).add('b', [4], filled(4));
    const { model, builtins, tensor, ints } = run({
      inputSize: 8,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['out'], { pads: [1, 1, 1, 1], strides: [2, 2], kernel_shape: [3, 3] })],
      outputNames: ['out'],
    });
    expect(builtins).toEqual([TFLITE_OP.TRANSPOSE, TFLITE_OP.PAD, TFLITE_OP.CONV_2D, TFLITE_OP.TRANSPOSE]);
    const convOperator = model.operators[2];
    expect(convOperator?.optionsType).toBe(TFLITE_OPTIONS.CONV_2D);
    expect(convOperator?.optionBytes[OPTIONS_FIELD.conv2d.padding]).toBe(1);
    expect(convOperator?.options[OPTIONS_FIELD.conv2d.strideHeight]).toBe(2);
    expect(convOperator?.options[OPTIONS_FIELD.conv2d.strideWidth]).toBe(2);
    expect(tensor(convOperator?.inputs[0])?.name).toContain('.padded');
    const padOperator = model.operators[1];
    expect(tensor(padOperator?.inputs[1])?.dims).toEqual([4, 2]);
    // [1, 1, 1, 1] source pads become NHWC [[0,0],[1,1],[1,1],[0,0]].
    expect(ints(padOperator?.inputs[1])).toEqual([0, 0, 1, 1, 1, 1, 0, 0]);
  });

  it('uses SAME without a pad when the source pads match it (k3 s1 pad1)', () => {
    const weights = new Weights().add('w', [4, 3, 3, 3], convValues(4, 3, 3)).add('b', [4], filled(4));
    const { model, builtins } = run({
      inputSize: 8,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['out'], { pads: [1, 1, 1, 1], kernel_shape: [3, 3] })],
      outputNames: ['out'],
    });
    expect(builtins).toEqual([TFLITE_OP.TRANSPOSE, TFLITE_OP.CONV_2D, TFLITE_OP.TRANSPOSE]);
    // PADDING.SAME is the schema default, so the byte is omitted.
    expect(model.operators[1]?.optionBytes[OPTIONS_FIELD.conv2d.padding]).toBeUndefined();
  });

  it('maps a depthwise group to DEPTHWISE_CONV_2D with a [1, kh, kw, out] filter', () => {
    const weights = new Weights()
      .add('stem', [4, 3, 1, 1], convValues(4, 3, 1))
      .add('stemBias', [4], filled(4))
      .add('w', [4, 1, 3, 3], convValues(4, 1, 3))
      .add('b', [4], filled(4));
    const { model, tensor } = run({
      inputSize: 4,
      weights,
      nodes: [
        conv(['images', 'stem', 'stemBias'], ['s1']),
        conv(['s1', 'w', 'b'], ['out'], { pads: [1, 1, 1, 1], kernel_shape: [3, 3], group: 4 }),
      ],
      outputNames: ['out'],
    });
    const depthwise = model.operators.find((operator) => operator.builtin === TFLITE_OP.DEPTHWISE_CONV_2D);
    expect(depthwise?.options[OPTIONS_FIELD.depthwiseConv2d.depthMultiplier]).toBe(1);
    expect(depthwise?.optionBytes[OPTIONS_FIELD.depthwiseConv2d.padding]).toBeUndefined();
    expect(depthwise?.inputs).toHaveLength(3);
    expect(tensor(depthwise?.inputs[1])?.dims).toEqual([1, 3, 3, 4]);
  });

  it('adds a zero bias for a Conv without one, which TFLite requires', () => {
    const weights = new Weights().add('w', [1, 2, 1, 1], convValues(1, 2, 1));
    const { model, tensor, floats } = run({
      inputSize: 4,
      weights,
      nodes: [conv(['images', 'w'], ['out'])],
      outputNames: ['out'],
    });
    const convOperator = model.operators.find((operator) => operator.builtin === TFLITE_OP.CONV_2D);
    expect(convOperator?.inputs).toHaveLength(3);
    expect(tensor(convOperator?.inputs[2])?.dims).toEqual([1]);
    expect(floats(convOperator?.inputs[2])).toEqual([0]);
  });

  it('maps pooling, resize, activations and reductions', () => {
    const weights = new Weights()
      .add('w', [4, 3, 1, 1], convValues(4, 3, 1))
      .add('b', [4], filled(4))
      .addInt32('size', [4], [1, 4, 16, 16]);
    const { model, builtins } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1']),
        node('MaxPool', ['c1'], ['p1'], { kernel_shape: [5, 5], strides: [1, 1], pads: [2, 2, 2, 2] }),
        node('Resize', ['p1', '', '', 'size'], ['r1'], {
          mode: 'nearest',
          coordinate_transformation_mode: 'asymmetric',
          nearest_mode: 'floor',
        }),
        node('Sigmoid', ['r1'], ['s1']),
        node('Mul', ['r1', 's1'], ['m1']),
        node('Add', ['m1', 'r1'], ['a1']),
        node('Sub', ['a1', 'r1'], ['sub1']),
        node('Div', ['sub1', 'r1'], ['d1']),
        node('GlobalAveragePool', ['d1'], ['out']),
      ],
      outputNames: ['out'],
    });
    expect(builtins).toEqual([
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.CONV_2D,
      TFLITE_OP.MAX_POOL_2D,
      TFLITE_OP.RESIZE_NEAREST_NEIGHBOR,
      TFLITE_OP.LOGISTIC,
      TFLITE_OP.MUL,
      TFLITE_OP.ADD,
      TFLITE_OP.SUB,
      TFLITE_OP.DIV,
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.MEAN,
    ]);
    const pool = model.operators[2];
    expect(pool?.optionBytes[OPTIONS_FIELD.pool2d.padding]).toBeUndefined();
    expect(pool?.options[OPTIONS_FIELD.pool2d.filterHeight]).toBe(5);
    const resize = model.operators[3];
    expect(resize?.optionsType).toBe(TFLITE_OPTIONS.RESIZE_NEAREST_NEIGHBOR);
    expect(resize?.optionBytes[OPTIONS_FIELD.resizeNearestNeighbor.alignCorners]).toBeUndefined();
    expect(model.tensors[model.outputs[0] ?? 0]?.dims).toEqual([1, 4, 1, 1]);
  });

  it('maps a bilinear align-corners resize to RESIZE_BILINEAR', () => {
    const weights = new Weights()
      .add('w', [1, 3, 1, 1], convValues(1, 3, 1))
      .add('b', [1], filled(1))
      .addInt32('size', [4], [1, 1, 16, 16]);
    const { model } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1']),
        node('Resize', ['c1', '', '', 'size'], ['out'], {
          mode: 'linear',
          coordinate_transformation_mode: 'align_corners',
        }),
      ],
      outputNames: ['out'],
    });
    const resize = model.operators.find((operator) => operator.builtin === TFLITE_OP.RESIZE_BILINEAR);
    expect(resize?.optionBytes[OPTIONS_FIELD.resize.alignCorners]).toBe(1);
    expect(resize?.optionBytes[OPTIONS_FIELD.resize.halfPixelCenters]).toBeUndefined();
  });

  it('maps the classifier tail to FULLY_CONNECTED', () => {
    const weights = new Weights()
      .add('w', [4, 3, 1, 1], convValues(4, 3, 1))
      .add('b', [4], filled(4))
      .add('fc', [2, 4], filled(8, 0.1))
      .add('fcb', [2], filled(2, 0.2));
    const { model, builtins } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1']),
        node('GlobalAveragePool', ['c1'], ['g1']),
        node('Flatten', ['g1'], ['f1'], { axis: 1 }),
        node('Gemm', ['f1', 'fc', 'fcb'], ['out'], { alpha: 1, beta: 1, transB: 1 }),
      ],
      outputNames: ['out'],
    });
    expect(builtins).toEqual([
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.CONV_2D,
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.MEAN,
      TFLITE_OP.RESHAPE,
      TFLITE_OP.FULLY_CONNECTED,
    ]);
    expect(model.operators[4]?.options[OPTIONS_FIELD.fullyConnected.keepNumDims]).toBeUndefined();
    expect(model.tensors[model.outputs[0] ?? 0]?.dims).toEqual([1, 2]);
  });

  it('maps the box decode chain onto SUB, EXP, COS, SIN, SLICE and MAXIMUM/MINIMUM', () => {
    const weights = new Weights()
      .add('w', [4, 3, 1, 1], convValues(4, 3, 1))
      .add('b', [4], filled(4))
      .addInt32('begin', [3], [0, 0, 0])
      .addInt32('size', [3], [1, 2, 8])
      .addInt32('clipMin', [1], [0])
      .addInt32('clipMax', [1], [0]);
    const { builtins } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1']),
        node('Exp', ['c1'], ['e1']),
        node('Cos', ['e1'], ['cos1']),
        node('Sin', ['cos1'], ['sin1']),
        node('Slice', ['sin1', 'begin', 'size'], ['s1']),
        node('Clip', ['s1', 'clipMin', 'clipMax'], ['out']),
      ],
      outputNames: ['out'],
    });
    expect(builtins).toEqual([
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.CONV_2D,
      TFLITE_OP.EXP,
      TFLITE_OP.COS,
      TFLITE_OP.SIN,
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.SLICE,
      TFLITE_OP.MAXIMUM,
      TFLITE_OP.MINIMUM,
    ]);
  });

  it('maps a stride-2 transposed conv to TRANSPOSE_CONV plus a bias add', () => {
    const weights = new Weights()
      .add('w', [4, 3, 1, 1], convValues(4, 3, 1))
      .add('b', [4], filled(4))
      .add('up', [4, 2, 2, 2], filled(32, 0.3))
      .add('upb', [2], filled(2, 0.1));
    const { model, builtins, tensor } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1']),
        node('ConvTranspose', ['c1', 'up', 'upb'], ['out'], {
          pads: [0, 0, 0, 0],
          strides: [2, 2],
          kernel_shape: [2, 2],
          group: 1,
          dilations: [1, 1],
        }),
      ],
      outputNames: ['out'],
    });
    expect(builtins).toEqual([
      TFLITE_OP.TRANSPOSE,
      TFLITE_OP.CONV_2D,
      TFLITE_OP.TRANSPOSE_CONV,
      TFLITE_OP.ADD,
      TFLITE_OP.TRANSPOSE,
    ]);
    const transposeConv = model.operators[2];
    expect(tensor(transposeConv?.inputs[1])?.dims).toEqual([2, 2, 2, 4]);
    expect(model.tensors[model.outputs[0] ?? 0]?.dims).toEqual([1, 2, 16, 16]);
  });
});

describe('layout', () => {
  it('transposes the channels-first input once and keeps the trunk in NHWC', () => {
    const weights = new Weights()
      .add('w', [4, 3, 3, 3], convValues(4, 3, 3))
      .add('b', [4], filled(4))
      .add('w2', [4, 4, 1, 1], convValues(4, 4, 1))
      .add('b2', [4], filled(4));
    const { model, builtins, tensor } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1'], { pads: [1, 1, 1, 1], kernel_shape: [3, 3] }),
        node('Sigmoid', ['c1'], ['s1']),
        node('Mul', ['c1', 's1'], ['m1']),
        conv(['m1', 'w2', 'b2'], ['c2']),
      ],
      outputNames: ['c2'],
    });
    // Two: one for the channels-first input, one back for the channels-first output.
    expect(builtins.filter((builtin) => builtin === TFLITE_OP.TRANSPOSE)).toHaveLength(2);
    expect(tensor(model.outputs[0])?.dims).toEqual([1, 4, 8, 8]);
    expect(model.tensors.find((entry) => entry.name.endsWith('c1') && entry.dims.length === 4)?.dims).toEqual([
      1, 8, 8, 4,
    ]);
  });

  it('remaps the concat axis on NHWC operands and transposes back before a reshape', () => {
    const weights = new Weights()
      .add('w', [4, 3, 1, 1], convValues(4, 3, 1))
      .add('b', [4], filled(4))
      .add('w2', [4, 4, 1, 1], convValues(4, 4, 1))
      .add('b2', [4], filled(4))
      .addInt32('shape', [3], [1, 8, 64]);
    const { model, builtins, tensor } = run({
      inputSize: 8,
      weights,
      nodes: [
        conv(['images', 'w', 'b'], ['c1']),
        conv(['c1', 'w2', 'b2'], ['c2']),
        node('Concat', ['c1', 'c2'], ['cat'], { axis: 1 }),
        node('Reshape', ['cat', 'shape'], ['out'], { allowzero: 0 }),
      ],
      outputNames: ['out'],
    });
    const concatOperator = model.operators.find((operator) => operator.builtin === TFLITE_OP.CONCATENATION);
    expect(concatOperator?.options[OPTIONS_FIELD.concatenation.axis]).toBe(3);
    const reshapeIndex = builtins.indexOf(TFLITE_OP.RESHAPE);
    expect(builtins[reshapeIndex - 1]).toBe(TFLITE_OP.TRANSPOSE);
    expect(tensor(model.outputs[0])?.dims).toEqual([1, 8, 64]);
  });

  it('splits an NHWC tensor with slices whose begin and size follow NHWC order', () => {
    const weights = new Weights().add('w', [4, 3, 1, 1], convValues(4, 3, 1)).add('b', [4], filled(4));
    const { model, ints } = run({
      inputSize: 8,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['c1']), node('Split', ['c1'], ['sa', 'sb'], { axis: 1 })],
      outputNames: ['sa'],
    });
    const slices = model.operators.filter((operator) => operator.builtin === TFLITE_OP.SLICE);
    expect(slices).toHaveLength(2);
    expect(model.tensors[model.outputs[0] ?? 0]?.dims).toEqual([1, 2, 8, 8]);
    expect(ints(slices[0]?.inputs[1])).toEqual([0, 0, 0, 0]);
    expect(ints(slices[0]?.inputs[2])).toEqual([1, 8, 8, 2]);
    expect(ints(slices[1]?.inputs[1])).toEqual([0, 0, 0, 2]);
  });

  it('moves the reduced axis of a non-last softmax into place and back', () => {
    const weights = new Weights().add('w', [2, 3, 1, 1], convValues(2, 3, 1)).add('b', [2], filled(2));
    const { model, builtins, tensor } = run({
      inputSize: 4,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['c1']), node('Softmax', ['c1'], ['out'], { axis: 1 })],
      outputNames: ['out'],
    });
    const softmaxIndex = builtins.indexOf(TFLITE_OP.SOFTMAX);
    expect(builtins[softmaxIndex - 1]).toBe(TFLITE_OP.TRANSPOSE);
    expect(builtins[softmaxIndex + 1]).toBe(TFLITE_OP.TRANSPOSE);
    expect(tensor(model.outputs[0])?.dims).toEqual([1, 2, 4, 4]);
    expect(model.operators[softmaxIndex]?.optionFloats[OPTIONS_FIELD.softmax.beta]).toBe(1);
  });

  it('keeps a rank-3 matmul channels-first', () => {
    const weights = new Weights().add('w', [2, 3, 1, 1], convValues(2, 3, 1)).add('b', [2], filled(2));
    const { model, builtins } = run({
      inputSize: 4,
      weights,
      nodes: [conv(['images', 'w', 'b'], ['c1']), node('MatMul', ['c1', 'c1'], ['out'])],
      outputNames: ['out'],
    });
    expect(builtins).toContain(TFLITE_OP.BATCH_MATMUL);
    expect(model.operators.find((operator) => operator.builtin === TFLITE_OP.BATCH_MATMUL)?.optionsType).toBe(
      TFLITE_OPTIONS.BATCH_MATMUL,
    );
  });
});

describe('weight repacking', () => {
  it('turns an OIHW filter into OHWI', () => {
    const values = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(Array.from(repackConvFilter(values, [1, 2, 2, 2]))).toEqual([1, 5, 2, 6, 3, 7, 4, 8]);
  });

  it('turns a depthwise filter into [1, kh, kw, out]', () => {
    const values = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(Array.from(repackDepthwiseFilter(values, [2, 1, 2, 2]))).toEqual([1, 5, 2, 6, 3, 7, 4, 8]);
  });

  it('turns a transposed-conv filter into [out, kh, kw, in]', () => {
    const values = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(Array.from(repackTransposeConvFilter(values, [2, 2, 1, 2]))).toEqual([1, 5, 2, 6, 3, 7, 4, 8]);
  });

  it('rejects a rank-3 conv filter', () => {
    expect(() => repackConvFilter(filled(8), [2, 2, 2])).toThrow(/rank 4/);
  });

  it('rejects a depthwise filter with more than one input channel per group', () => {
    expect(() => repackDepthwiseFilter(filled(8), [2, 2, 1, 2])).toThrow(/depthwise/);
  });
});

describe('explicit failures', () => {
  const baseWeights = () => new Weights().add('w', [2, 3, 1, 1], convValues(2, 3, 1)).add('b', [2], filled(2));
  const first = conv(['images', 'w', 'b'], ['c1']);

  it('rejects an operator without a mapping', () => {
    expect(() =>
      run({
        inputSize: 4,
        weights: baseWeights(),
        nodes: [first, node('GridSample', ['c1'], ['out'])],
        outputNames: ['out'],
      }),
    ).toThrow(/Unsupported engine op "GridSample"/);
  });

  it('rejects a reshape target that is computed at runtime', () => {
    expect(() =>
      run({
        inputSize: 4,
        weights: baseWeights(),
        nodes: [first, node('Reshape', ['c1', 'c1'], ['out'], { allowzero: 0 })],
        outputNames: ['out'],
      }),
    ).toThrow(/compile-time constant/);
  });

  it('rejects a grouped convolution that is not depthwise', () => {
    const weights = new Weights().add('w', [4, 2, 1, 1], filled(8, 0.5)).add('b', [4], filled(4));
    expect(() =>
      run({
        inputSize: 4,
        weights,
        nodes: [conv(['images', 'w', 'b'], ['out'], { group: 2 })],
        outputNames: ['out'],
      }),
    ).toThrow(/only depthwise/);
  });

  it('rejects max pooling whose pads are not a TFLite SAME window', () => {
    expect(() =>
      run({
        inputSize: 8,
        weights: baseWeights(),
        nodes: [first, node('MaxPool', ['c1'], ['out'], { kernel_shape: [3, 3], strides: [2, 2], pads: [1, 1, 1, 1] })],
        outputNames: ['out'],
      }),
    ).toThrow(/cannot be expressed as a TFLite SAME/);
  });

  it('rejects a nearest resize whose coordinate rule TFLite cannot express', () => {
    const weights = baseWeights().addInt32('size', [4], [1, 2, 16, 16]);
    expect(() =>
      run({
        inputSize: 8,
        weights,
        nodes: [
          first,
          node('Resize', ['c1', '', '', 'size'], ['out'], {
            mode: 'nearest',
            coordinate_transformation_mode: 'half_pixel',
          }),
        ],
        outputNames: ['out'],
      }),
    ).toThrow(/Unsupported Resize nearest coordinate mode/);
  });

  it('rejects a transposed conv the runtime cannot express', () => {
    const weights = baseWeights().add('up', [2, 2, 2, 2], filled(16, 0.2));
    expect(() =>
      run({
        inputSize: 8,
        weights,
        nodes: [
          first,
          node('ConvTranspose', ['c1', 'up'], ['out'], {
            pads: [1, 1, 1, 1],
            strides: [2, 2],
            kernel_shape: [2, 2],
            group: 1,
            dilations: [1, 1],
          }),
        ],
        outputNames: ['out'],
      }),
    ).toThrow(/TRANSPOSE_CONV cannot express/);
  });

  it('rejects a weight blob that does not match the graph', () => {
    const graph = engineGraph({ inputSize: 4, weights: baseWeights(), nodes: [first], outputNames: ['c1'] });
    expect(() => exportTfliteModel({ graph, weights: new ArrayBuffer(4) })).toThrow(/bytes/);
  });
});
