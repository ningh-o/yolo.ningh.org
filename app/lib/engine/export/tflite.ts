/**
 * Browser-side exporter: engine graph + weights → `.tflite`.
 *
 * The input is what an uploaded official-architecture model resolves to: the
 * official v5u/v8/v11/v26 graph with every checkpoint-backed initializer in
 * place. Custom architectures are out of scope: an operator without a mapping
 * in `op-map.ts` is an error, never a silent skip.
 *
 * Two conversions shape the output:
 *
 *  - **Layout.** The engine graph is NCHW/OIHW like ONNX; TFLite spatial kernels
 *    are NHWC. Conv, depthwise, pooling, resize and transpose-conv run on NHWC
 *    operands, element-wise ops inherit their input's layout, and everything
 *    whose meaning depends on an axis (reshape, transpose, slice, softmax) is
 *    brought back to channels-first first while concat/split remap the axis. A
 *    `TRANSPOSE` is emitted only where the two worlds meet.
 *  - **Padding.** TFLite `SAME` is not ONNX `pads` once the stride exceeds the
 *    kernel slack: `k=3, s=2, pad=1` pads 0/1 in TFLite and 1/1 in ONNX, and the
 *    two windows read different pixels. Each conv therefore checks for an exact
 *    `SAME` match and otherwise emits an explicit `PAD`, like the official
 *    converter does.
 *
 * The exported model keeps the graph's own input and output contract:
 * `[1, 3, S, S]` channels-first fp32, batch 1 in, and the graph's tensors out —
 * a rank-4 output is transposed back to channels-first so the decode path does
 * not change between the engine and LiteRT. Rank-3 head outputs (`[1, 84, 8400]`)
 * have no spatial layout to translate and pass through untouched.
 */

import type { EngineGraph, EngineNode } from '../core/types';
import { FlatBufferBuilder } from './flatbuffer';
import { ENGINE_OP_MAP } from './op-map';
import {
  inferShapes,
  intAttr,
  intsAttr,
  reshapeTarget,
  resizeFlags,
  resizeTarget,
  sliceRange,
  spatialGeometry,
  stringAttr,
  transposePermutation,
  WeightReader,
} from './shapes';
import {
  ACTIVATION_NONE,
  BUFFER_FIELD,
  MODEL_FIELD,
  OPERATOR_CODE_FIELD,
  OPERATOR_FIELD,
  OPTIONS_FIELD,
  PADDING,
  SUBGRAPH_FIELD,
  TENSOR_FIELD,
  TENSOR_TYPE,
  TFLITE_FILE_IDENTIFIER,
  TFLITE_OP,
  TFLITE_OPTIONS,
} from './tflite-schema';

/** `BuiltinOptions.NONE`: the operator belongs to a type without an options table. */
const NO_OPTIONS = 0;

type Layout = 'nchw' | 'nhwc';

interface TensorRef {
  index: number;
  /** Logical ONNX dims; the emitted dims are derived from the layout. */
  dims: number[];
}

interface Binding {
  nchw?: TensorRef;
  nhwc?: TensorRef;
}

interface OptionField {
  id: number;
  kind: 'uint8' | 'int32' | 'float32';
  value: number;
}

interface OperatorRecord {
  builtin: number;
  inputs: number[];
  outputs: number[];
  optionsType: number;
  fields: OptionField[];
}

interface TensorRecord {
  name: string;
  dims: number[];
  type: number;
  buffer: number;
}

export interface TfliteExportResult {
  bytes: Uint8Array;
  /** Number of emitted TFLite operators. */
  operators: number;
  /** Number of emitted TFLite tensors. */
  tensors: number;
}

/** Reorder an ONNX `[out, in, kh, kw]` filter to TFLite `[out, kh, kw, in]`. */
export function repackConvFilter(values: Float32Array, dims: readonly number[]): Float32Array {
  const [out, input, height, width] = dims;
  if (out === undefined || input === undefined || height === undefined || width === undefined) {
    throw new Error(`A conv filter must be rank 4, got [${dims.join(',')}].`);
  }
  const result = new Float32Array(values.length);
  for (let o = 0; o < out; o++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        for (let i = 0; i < input; i++) {
          result[((o * height + y) * width + x) * input + i] = values[((o * input + i) * height + y) * width + x] ?? 0;
        }
      }
    }
  }
  return result;
}

/** Reorder an ONNX depthwise `[out, 1, kh, kw]` filter to TFLite `[1, kh, kw, out]`. */
export function repackDepthwiseFilter(values: Float32Array, dims: readonly number[]): Float32Array {
  const [out, input, height, width] = dims;
  if (out === undefined || input !== 1 || height === undefined || width === undefined) {
    throw new Error(`A depthwise filter must be [out, 1, kh, kw], got [${dims.join(',')}].`);
  }
  const result = new Float32Array(values.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      for (let o = 0; o < out; o++) {
        result[(y * width + x) * out + o] = values[(o * height + y) * width + x] ?? 0;
      }
    }
  }
  return result;
}

/** Reorder an ONNX transposed-conv `[in, out, kh, kw]` filter to TFLite `[out, kh, kw, in]`. */
export function repackTransposeConvFilter(values: Float32Array, dims: readonly number[]): Float32Array {
  const [input, out, height, width] = dims;
  if (input === undefined || out === undefined || height === undefined || width === undefined) {
    throw new Error(`A transposed-conv filter must be rank 4, got [${dims.join(',')}].`);
  }
  const result = new Float32Array(values.length);
  for (let o = 0; o < out; o++) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        for (let i = 0; i < input; i++) {
          result[((o * height + y) * width + x) * input + i] = values[((i * out + o) * height + y) * width + x] ?? 0;
        }
      }
    }
  }
  return result;
}

/**
 * Encode a tensor payload little-endian, which is what a TFLite buffer
 * declares. Aliasing the typed array's own memory would inherit the host byte
 * order, so both encoders write value by value.
 */
function floatBytes(values: Float32Array): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < values.length; index++) view.setFloat32(index * 4, values[index] ?? 0, true);
  return bytes;
}

function intBytes(values: readonly number[]): Uint8Array {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < values.length; index++) view.setInt32(index * 4, values[index] ?? 0, true);
  return bytes;
}

function isSameShape(left: readonly number[], right: readonly number[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function axisForLayout(axis: number, rank: number, layout: Layout): number {
  const normalized = axis < 0 ? rank + axis : axis;
  if (layout === 'nchw' || rank !== 4) return normalized;
  if (normalized === 1) return 3;
  if (normalized === 2) return 1;
  if (normalized === 3) return 2;
  return normalized;
}

function dimsForLayout(dims: readonly number[], layout: Layout): number[] {
  if (layout === 'nchw' || dims.length !== 4) return [...dims];
  const [batch, channels, height, width] = dims;
  return [batch ?? 1, height ?? 1, width ?? 1, channels ?? 1];
}

class TfliteModelWriter {
  private readonly graph: EngineGraph;
  private readonly reader: WeightReader;
  private readonly shapes: Map<string, number[]>;
  private readonly tensors: TensorRecord[] = [];
  private readonly buffers: Uint8Array[] = [new Uint8Array(0)];
  private readonly operators: OperatorRecord[] = [];
  private readonly bindings = new Map<string, Binding>();
  private readonly permutationTensors = new Map<string, number>();
  private readonly constantTensors = new Map<string, number>();

  constructor(graph: EngineGraph, weights: ArrayBuffer) {
    this.graph = graph;
    this.reader = new WeightReader(graph, weights);
    this.shapes = inferShapes(graph, this.reader, [1, 3, graph.inputSize, graph.inputSize]);
  }

  build(): TfliteExportResult {
    const inputDims = [1, 3, this.graph.inputSize, this.graph.inputSize];
    const inputIndex = this.addTensor(this.graph.inputName, inputDims, TENSOR_TYPE.FLOAT32, null);
    this.bindings.set(this.graph.inputName, { nchw: { index: inputIndex, dims: inputDims } });
    for (const node of this.graph.nodes) this.emitNode(node);
    const outputs = this.graph.outputNames.map((name) => this.materialise(this.bindingOf(name), 'nchw').index);
    return {
      bytes: this.serialize(inputIndex, outputs),
      operators: this.operators.length,
      tensors: this.tensors.length,
    };
  }

  private dimsOf(name: string): number[] {
    const dims = this.shapes.get(name);
    if (!dims) throw new Error(`Tensor "${name}" has no inferred shape.`);
    return dims;
  }

  /** Binding of a computed tensor or of a data initializer, created on demand. */
  private bindingOf(name: string): Binding {
    const existing = this.bindings.get(name);
    if (existing) return existing;
    const info = this.reader.info(name);
    if (!info) throw new Error(`Tensor "${name}" has no producer.`);
    const values = this.reader.read(name);
    if (!values) throw new Error(`Initializer "${name}" could not be read.`);
    const dims = this.dimsOf(name);
    const type = info.dtype === 'float32' ? TENSOR_TYPE.FLOAT32 : TENSOR_TYPE.INT32;
    const payload =
      type === TENSOR_TYPE.FLOAT32 ? floatBytes(Float32Array.from(values)) : intBytes(Array.from(values, Number));
    const binding: Binding = {
      nchw: {
        index: this.addTensor(name, dims, type, this.addBuffer(payload)),
        dims,
      },
    };
    this.bindings.set(name, binding);
    return binding;
  }

  /** The value in the requested layout, inserting at most one transpose. */
  private materialise(binding: Binding, layout: Layout): TensorRef {
    const existing = layout === 'nchw' ? binding.nchw : binding.nhwc;
    if (existing) return existing;
    const source = layout === 'nchw' ? binding.nhwc : binding.nchw;
    if (!source) throw new Error('A tensor binding has no representation.');
    if (source.dims.length !== 4) {
      if (layout === 'nchw') binding.nchw = source;
      else binding.nhwc = source;
      return source;
    }
    const perm = layout === 'nhwc' ? [0, 2, 3, 1] : [0, 3, 1, 2];
    const index = this.addTensor(
      `${this.tensorName(source.index)}.${layout}`,
      dimsForLayout(source.dims, layout),
      TENSOR_TYPE.FLOAT32,
      null,
    );
    const output: TensorRef = { index, dims: source.dims };
    this.addOperator(TFLITE_OP.TRANSPOSE, [source.index, this.permutationTensor(perm)], [index], NO_OPTIONS);
    if (layout === 'nchw') binding.nchw = output;
    else binding.nhwc = output;
    return output;
  }

  /** Layout an element-wise op can keep without a transpose. */
  private neutralLayout(binding: Binding): Layout {
    return binding.nhwc ? 'nhwc' : 'nchw';
  }

  private tensorName(index: number): string {
    return this.tensors[index]?.name ?? `tensor_${index}`;
  }

  private permutationTensor(perm: readonly number[]): number {
    const key = perm.join(',');
    const cached = this.permutationTensors.get(key);
    if (cached !== undefined) return cached;
    const index = this.addTensor(`perm_${key}`, [perm.length], TENSOR_TYPE.INT32, this.addBuffer(intBytes(perm)));
    this.permutationTensors.set(key, index);
    return index;
  }

  private int32Constant(name: string, dims: readonly number[], values: readonly number[]): number {
    const cached = this.constantTensors.get(`i32:${name}`);
    if (cached !== undefined) return cached;
    const index = this.addTensor(name, [...dims], TENSOR_TYPE.INT32, this.addBuffer(intBytes(values)));
    this.constantTensors.set(`i32:${name}`, index);
    return index;
  }

  private float32Constant(name: string, dims: readonly number[], values: Float32Array): number {
    const cached = this.constantTensors.get(`f32:${name}`);
    if (cached !== undefined) return cached;
    const index = this.addTensor(name, [...dims], TENSOR_TYPE.FLOAT32, this.addBuffer(floatBytes(values)));
    this.constantTensors.set(`f32:${name}`, index);
    return index;
  }

  private addTensor(name: string, dims: number[], type: number, buffer: number | null): number {
    this.tensors.push({ name, dims, type, buffer: buffer ?? 0 });
    return this.tensors.length - 1;
  }

  private addBuffer(bytes: Uint8Array): number {
    this.buffers.push(bytes);
    return this.buffers.length - 1;
  }

  private addOperator(
    builtin: number,
    inputs: number[],
    outputs: number[],
    optionsType: number,
    fields: OptionField[] = [],
  ): void {
    this.operators.push({ builtin, inputs, outputs, optionsType, fields });
  }

  private allocateOutputs(node: EngineNode, layout: Layout): number[] {
    return node.outputs.map((name) =>
      this.addTensor(name, dimsForLayout(this.dimsOf(name), layout), TENSOR_TYPE.FLOAT32, null),
    );
  }

  private bindOutputs(node: EngineNode, layout: Layout, indices: readonly number[]): void {
    node.outputs.forEach((name, index) => {
      const index0 = indices[index];
      if (index0 === undefined) throw new Error(`${node.opType} "${node.name}" is missing output ${index}.`);
      const ref: TensorRef = { index: index0, dims: this.dimsOf(name) };
      this.bindings.set(name, layout === 'nchw' ? { nchw: ref } : { nhwc: ref });
    });
  }

  private emitNode(node: EngineNode): void {
    if (!ENGINE_OP_MAP[node.opType]) {
      throw new Error(`Unsupported engine op "${node.opType}" on node "${node.name}": no TFLite mapping.`);
    }
    switch (node.opType) {
      case 'Conv':
        this.emitConv(node);
        return;
      case 'MaxPool':
        this.emitMaxPool(node);
        return;
      case 'GlobalAveragePool':
        this.emitGlobalAveragePool(node);
        return;
      case 'Resize':
        this.emitResize(node);
        return;
      case 'ConvTranspose':
        this.emitTransposeConv(node);
        return;
      case 'Reshape':
        this.emitReshape(node);
        return;
      case 'Flatten':
        this.emitFlatten(node);
        return;
      case 'Transpose':
        this.emitTranspose(node);
        return;
      case 'Concat':
        this.emitConcat(node);
        return;
      case 'Split':
        this.emitSplit(node);
        return;
      case 'Slice':
        this.emitSlice(node);
        return;
      case 'MatMul':
        this.emitMatMul(node);
        return;
      case 'Gemm':
        this.emitGemm(node);
        return;
      case 'Softmax':
        this.emitSoftmax(node);
        return;
      case 'Pad':
        this.emitPad(node);
        return;
      case 'Clip':
        this.emitClip(node);
        return;
      case 'Sigmoid':
        this.emitElementwise(node, TFLITE_OP.LOGISTIC, NO_OPTIONS);
        return;
      case 'Exp':
        this.emitElementwise(node, TFLITE_OP.EXP, TFLITE_OPTIONS.EXP);
        return;
      case 'Cos':
        this.emitElementwise(node, TFLITE_OP.COS, TFLITE_OPTIONS.COS);
        return;
      case 'Sin':
        this.emitElementwise(node, TFLITE_OP.SIN, NO_OPTIONS);
        return;
      case 'Mul':
      case 'Add':
      case 'Sub':
      case 'Div':
        this.emitBinary(node);
        return;
      default:
        throw new Error(`Unsupported engine op "${node.opType}" on node "${node.name}": no TFLite mapping.`);
    }
  }

  private emitElementwise(node: EngineNode, builtin: number, optionsType: number): void {
    const input = this.bindingOf(node.inputs[0] ?? '');
    const layout = this.neutralLayout(input);
    const source = this.materialise(input, layout);
    const outputs = this.allocateOutputs(node, layout);
    this.addOperator(builtin, [source.index], outputs, optionsType);
    this.bindOutputs(node, layout, outputs);
  }

  private emitBinary(node: EngineNode): void {
    const leftName = node.inputs[0] ?? '';
    const rightName = node.inputs[1] ?? '';
    const left = this.bindingOf(leftName);
    const right = this.bindingOf(rightName);
    const leftDims = this.dimsOf(leftName);
    const rightDims = this.dimsOf(rightName);
    // Equal rank-4 shapes broadcast the same way in either layout, so keep the
    // trunk in NHWC. Anything else is materialised channels-first and
    // broadcast by ONNX dims.
    const spatial = leftDims.length === 4 && rightDims.length === 4 && isSameShape(leftDims, rightDims);
    const layout: Layout = spatial && (left.nhwc || right.nhwc) ? 'nhwc' : 'nchw';
    const builtin =
      node.opType === 'Mul'
        ? TFLITE_OP.MUL
        : node.opType === 'Add'
          ? TFLITE_OP.ADD
          : node.opType === 'Sub'
            ? TFLITE_OP.SUB
            : TFLITE_OP.DIV;
    const optionsType =
      node.opType === 'Mul'
        ? TFLITE_OPTIONS.MUL
        : node.opType === 'Add'
          ? TFLITE_OPTIONS.ADD
          : node.opType === 'Sub'
            ? TFLITE_OPTIONS.SUB
            : TFLITE_OPTIONS.DIV;
    const leftRef = this.materialise(left, layout);
    const rightRef = this.materialise(right, layout);
    const outputs = this.allocateOutputs(node, layout);
    this.addOperator(builtin, [leftRef.index, rightRef.index], outputs, optionsType);
    this.bindOutputs(node, layout, outputs);
  }

  /**
   * TFLite padding mode for a conv/pool, plus the explicit pads when `SAME`
   * would slide the window.
   */
  private paddingFor(
    node: EngineNode,
    geometry: ReturnType<typeof spatialGeometry>,
    forPool: boolean,
  ): { padding: number; pads: [number, number, number, number] | null } {
    const [top, left, bottom, right] = geometry.pads;
    if (top === 0 && left === 0 && bottom === 0 && right === 0) return { padding: PADDING.VALID, pads: null };
    const effectiveHeight = (geometry.kernel[0] - 1) * geometry.dilations[0] + 1;
    const effectiveWidth = (geometry.kernel[1] - 1) * geometry.dilations[1] + 1;
    const spanHeight = Math.max(
      (geometry.outHeight - 1) * geometry.strides[0] + effectiveHeight - this.spatialSize(node, 2),
      0,
    );
    const spanWidth = Math.max(
      (geometry.outWidth - 1) * geometry.strides[1] + effectiveWidth - this.spatialSize(node, 3),
      0,
    );
    const same =
      top === Math.floor(spanHeight / 2) &&
      bottom === spanHeight - Math.floor(spanHeight / 2) &&
      left === Math.floor(spanWidth / 2) &&
      right === spanWidth - Math.floor(spanWidth / 2);
    if (same) return { padding: PADDING.SAME, pads: null };
    if (forPool) {
      throw new Error(
        `MaxPool "${node.name}" pads [${geometry.pads.join(',')}] cannot be expressed as a TFLite SAME window ` +
          '(max pooling pads with -inf, which an explicit zero Pad cannot supply).',
      );
    }
    if (top < 0 || left < 0 || bottom < 0 || right < 0) {
      throw new Error(
        `Conv "${node.name}" needs negative padding [${geometry.pads.join(',')}], which is not supported.`,
      );
    }
    return { padding: PADDING.VALID, pads: geometry.pads };
  }

  private spatialSize(node: EngineNode, dimension: 2 | 3): number {
    return this.dimsOf(node.inputs[0] ?? '')[dimension] ?? 0;
  }

  private emitConv(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const filterName = node.inputs[1] ?? '';
    const biasName = node.inputs[2] ?? '';
    const filterInfo = this.reader.info(filterName);
    const filterValues = this.reader.read(filterName);
    if (filterInfo?.dims.length !== 4 || !(filterValues instanceof Float32Array)) {
      throw new Error(`Conv "${node.name}" needs a rank-4 float32 constant filter.`);
    }
    const strides = intsAttr(node, 'strides', [1, 1]);
    const dilations = intsAttr(node, 'dilations', [1, 1]);
    const group = intAttr(node, 'group', 1);
    const inputDims = this.dimsOf(inputName);
    const kernel: [number, number] = [filterInfo.dims[2] ?? 1, filterInfo.dims[3] ?? 1];
    const stridePair: [number, number] = [strides[0] ?? 1, strides[1] ?? 1];
    const dilationPair: [number, number] = [dilations[0] ?? 1, dilations[1] ?? 1];
    const geometry = spatialGeometry(node, inputDims[2] ?? 0, inputDims[3] ?? 0, kernel, stridePair, dilationPair);
    const source = this.materialise(this.bindingOf(inputName), 'nhwc');
    const { padding, pads } = this.paddingFor(node, geometry, false);
    const convInput = pads ? this.emitExplicitPad(node, source, pads) : source.index;
    // TFLite CONV_2D and DEPTHWISE_CONV_2D require the bias input, even though
    // ONNX lets a Conv omit it (the DFL box conv is bias-free).
    const outChannels = filterInfo.dims[0] ?? 0;
    const bias = biasName === '' ? [this.zeroBiasTensor(node, outChannels)] : [this.biasTensor(biasName, node)];
    const outputs = this.allocateOutputs(node, 'nhwc');
    if (group > 1) {
      if (group !== (inputDims[1] ?? 0) || (filterInfo.dims[1] ?? 0) !== 1) {
        throw new Error(
          `Conv "${node.name}" uses group ${group} with filter [${filterInfo.dims.join(',')}]; ` +
            'only depthwise (one input channel per group) is supported.',
        );
      }
      if (outChannels % group !== 0)
        throw new Error(`Conv "${node.name}" output channels are not a multiple of the group.`);
      const filter = this.addTensor(
        `${filterName}.tflite`,
        [1, kernel[0], kernel[1], outChannels],
        TENSOR_TYPE.FLOAT32,
        this.addBuffer(floatBytes(repackDepthwiseFilter(filterValues, filterInfo.dims))),
      );
      this.addOperator(
        TFLITE_OP.DEPTHWISE_CONV_2D,
        [convInput, filter, ...bias],
        outputs,
        TFLITE_OPTIONS.DEPTHWISE_CONV_2D,
        [
          { id: OPTIONS_FIELD.depthwiseConv2d.padding, kind: 'uint8', value: padding },
          { id: OPTIONS_FIELD.depthwiseConv2d.strideWidth, kind: 'int32', value: stridePair[1] },
          { id: OPTIONS_FIELD.depthwiseConv2d.strideHeight, kind: 'int32', value: stridePair[0] },
          { id: OPTIONS_FIELD.depthwiseConv2d.depthMultiplier, kind: 'int32', value: outChannels / group },
          { id: 4, kind: 'uint8', value: ACTIVATION_NONE },
          { id: OPTIONS_FIELD.depthwiseConv2d.dilationWidth, kind: 'int32', value: dilationPair[1] },
          { id: OPTIONS_FIELD.depthwiseConv2d.dilationHeight, kind: 'int32', value: dilationPair[0] },
        ],
      );
      this.bindOutputs(node, 'nhwc', outputs);
      return;
    }
    const filter = this.addTensor(
      `${filterName}.tflite`,
      [filterInfo.dims[0] ?? 1, kernel[0], kernel[1], filterInfo.dims[1] ?? 1],
      TENSOR_TYPE.FLOAT32,
      this.addBuffer(floatBytes(repackConvFilter(filterValues, filterInfo.dims))),
    );
    this.addOperator(TFLITE_OP.CONV_2D, [convInput, filter, ...bias], outputs, TFLITE_OPTIONS.CONV_2D, [
      { id: OPTIONS_FIELD.conv2d.padding, kind: 'uint8', value: padding },
      { id: OPTIONS_FIELD.conv2d.strideWidth, kind: 'int32', value: stridePair[1] },
      { id: OPTIONS_FIELD.conv2d.strideHeight, kind: 'int32', value: stridePair[0] },
      { id: 3, kind: 'uint8', value: ACTIVATION_NONE },
      { id: OPTIONS_FIELD.conv2d.dilationWidth, kind: 'int32', value: dilationPair[1] },
      { id: OPTIONS_FIELD.conv2d.dilationHeight, kind: 'int32', value: dilationPair[0] },
    ]);
    this.bindOutputs(node, 'nhwc', outputs);
  }

  private zeroBiasTensor(node: EngineNode, channels: number): number {
    return this.float32Constant(`${node.name}.zeroBias`, [channels], new Float32Array(channels));
  }

  private biasTensor(name: string, node: EngineNode): number {
    const info = this.reader.info(name);
    const values = this.reader.read(name);
    if (info?.dims.length !== 1 || !(values instanceof Float32Array)) {
      throw new Error(`${node.opType} "${node.name}" bias "${name}" must be a rank-1 float32 tensor.`);
    }
    return this.float32Constant(`${name}.tflite`, info.dims, values);
  }

  /** NHWC zero padding through an explicit TFLite PAD. */
  private emitExplicitPad(node: EngineNode, source: TensorRef, pads: [number, number, number, number]): number {
    const [top, left, bottom, right] = pads;
    const paddings = this.int32Constant(`${node.name}.pads`, [4, 2], [0, 0, top, bottom, left, right, 0, 0]);
    const dims = dimsForLayout(source.dims, 'nhwc');
    const index = this.addTensor(
      `${node.name}.padded`,
      [dims[0] ?? 1, (dims[1] ?? 1) + top + bottom, (dims[2] ?? 1) + left + right, dims[3] ?? 1],
      TENSOR_TYPE.FLOAT32,
      null,
    );
    this.addOperator(TFLITE_OP.PAD, [source.index, paddings], [index], TFLITE_OPTIONS.PAD);
    return index;
  }

  private emitMaxPool(node: EngineNode): void {
    const kernel = intsAttr(node, 'kernel_shape', [1, 1]);
    const strides = intsAttr(node, 'strides', [1, 1]);
    const dilations = intsAttr(node, 'dilations', [1, 1]);
    if ((dilations[0] ?? 1) !== 1 || (dilations[1] ?? 1) !== 1) {
      throw new Error(`MaxPool "${node.name}" with dilation is not supported by TFLite MAX_POOL_2D.`);
    }
    const inputDims = this.dimsOf(node.inputs[0] ?? '');
    const geometry = spatialGeometry(
      node,
      inputDims[2] ?? 0,
      inputDims[3] ?? 0,
      [kernel[0] ?? 1, kernel[1] ?? 1],
      [strides[0] ?? 1, strides[1] ?? 1],
      [1, 1],
    );
    const { padding } = this.paddingFor(node, geometry, true);
    const source = this.materialise(this.bindingOf(node.inputs[0] ?? ''), 'nhwc');
    const outputs = this.allocateOutputs(node, 'nhwc');
    this.addOperator(TFLITE_OP.MAX_POOL_2D, [source.index], outputs, TFLITE_OPTIONS.POOL_2D, [
      { id: OPTIONS_FIELD.pool2d.padding, kind: 'uint8', value: padding },
      { id: OPTIONS_FIELD.pool2d.strideWidth, kind: 'int32', value: strides[1] ?? 1 },
      { id: OPTIONS_FIELD.pool2d.strideHeight, kind: 'int32', value: strides[0] ?? 1 },
      { id: OPTIONS_FIELD.pool2d.filterWidth, kind: 'int32', value: kernel[1] ?? 1 },
      { id: OPTIONS_FIELD.pool2d.filterHeight, kind: 'int32', value: kernel[0] ?? 1 },
      { id: 5, kind: 'uint8', value: ACTIVATION_NONE },
    ]);
    this.bindOutputs(node, 'nhwc', outputs);
  }

  private emitGlobalAveragePool(node: EngineNode): void {
    const source = this.materialise(this.bindingOf(node.inputs[0] ?? ''), 'nchw');
    const axes = this.int32Constant(`${node.name}.axes`, [2], [2, 3]);
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.MEAN, [source.index, axes], outputs, TFLITE_OPTIONS.REDUCER, [
      { id: OPTIONS_FIELD.reducer.keepDims, kind: 'uint8', value: 1 },
    ]);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitResize(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const target = resizeTarget(node, this.dimsOf(inputName), this.reader);
    const flags = resizeFlags(target.coordinate, target.mode);
    const source = this.materialise(this.bindingOf(inputName), 'nhwc');
    const sizes = this.int32Constant(`${node.name}.size`, [2], [target.height, target.width]);
    const outputs = this.allocateOutputs(node, 'nhwc');
    if (target.mode === 'nearest') {
      this.addOperator(
        TFLITE_OP.RESIZE_NEAREST_NEIGHBOR,
        [source.index, sizes],
        outputs,
        TFLITE_OPTIONS.RESIZE_NEAREST_NEIGHBOR,
        [
          { id: OPTIONS_FIELD.resizeNearestNeighbor.alignCorners, kind: 'uint8', value: flags.alignCorners ? 1 : 0 },
          {
            id: OPTIONS_FIELD.resizeNearestNeighbor.halfPixelCenters,
            kind: 'uint8',
            value: flags.halfPixelCenters ? 1 : 0,
          },
        ],
      );
    } else {
      this.addOperator(TFLITE_OP.RESIZE_BILINEAR, [source.index, sizes], outputs, TFLITE_OPTIONS.RESIZE_BILINEAR, [
        { id: OPTIONS_FIELD.resize.alignCorners, kind: 'uint8', value: flags.alignCorners ? 1 : 0 },
        { id: OPTIONS_FIELD.resize.halfPixelCenters, kind: 'uint8', value: flags.halfPixelCenters ? 1 : 0 },
      ]);
    }
    this.bindOutputs(node, 'nhwc', outputs);
  }

  private emitTransposeConv(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const filterName = node.inputs[1] ?? '';
    const biasName = node.inputs[2] ?? '';
    const filterInfo = this.reader.info(filterName);
    const filterValues = this.reader.read(filterName);
    if (filterInfo?.dims.length !== 4 || !(filterValues instanceof Float32Array)) {
      throw new Error(`ConvTranspose "${node.name}" needs a rank-4 float32 constant filter.`);
    }
    const strides = intsAttr(node, 'strides', [1, 1]);
    const dilations = intsAttr(node, 'dilations', [1, 1]);
    const pads = intsAttr(node, 'pads', [0, 0, 0, 0]);
    const outputPadding = intsAttr(node, 'output_padding', [0, 0]);
    if ((dilations[0] ?? 1) !== 1 || (dilations[1] ?? 1) !== 1) {
      throw new Error(`ConvTranspose "${node.name}" with dilation is not supported by TFLite TRANSPOSE_CONV.`);
    }
    if (pads.some((value) => value !== 0) || outputPadding.some((value) => value !== 0)) {
      throw new Error(`ConvTranspose "${node.name}" needs padding that TFLite TRANSPOSE_CONV cannot express here.`);
    }
    if (intAttr(node, 'group', 1) !== 1) throw new Error(`ConvTranspose "${node.name}" must not use groups.`);
    const outputName = node.outputs[0] ?? '';
    const outputDims = this.dimsOf(outputName);
    const source = this.materialise(this.bindingOf(inputName), 'nhwc');
    const filter = this.addTensor(
      `${filterName}.tflite`,
      [filterInfo.dims[1] ?? 1, filterInfo.dims[2] ?? 1, filterInfo.dims[3] ?? 1, filterInfo.dims[0] ?? 1],
      TENSOR_TYPE.FLOAT32,
      this.addBuffer(floatBytes(repackTransposeConvFilter(filterValues, filterInfo.dims))),
    );
    const shape = this.int32Constant(
      `${node.name}.outShape`,
      [4],
      [1, outputDims[2] ?? 1, outputDims[3] ?? 1, outputDims[1] ?? 1],
    );
    const outputs = this.allocateOutputs(node, 'nhwc');
    this.addOperator(TFLITE_OP.TRANSPOSE_CONV, [shape, filter, source.index], outputs, TFLITE_OPTIONS.TRANSPOSE_CONV, [
      { id: OPTIONS_FIELD.transposeConv.padding, kind: 'uint8', value: PADDING.VALID },
      { id: OPTIONS_FIELD.transposeConv.strideWidth, kind: 'int32', value: strides[1] ?? 1 },
      { id: OPTIONS_FIELD.transposeConv.strideHeight, kind: 'int32', value: strides[0] ?? 1 },
      { id: 3, kind: 'uint8', value: ACTIVATION_NONE },
    ]);
    this.bindOutputs(node, 'nhwc', outputs);
    if (biasName === '') return;
    const biasInfo = this.reader.info(biasName);
    const biasValues = this.reader.read(biasName);
    if (!biasInfo || !(biasValues instanceof Float32Array)) {
      throw new Error(`ConvTranspose "${node.name}" bias "${biasName}" must be a rank-1 float32 tensor.`);
    }
    // TRANSPOSE_CONV has no bias input, so the bias is a broadcast add.
    const bias = this.float32Constant(`${biasName}.nhwc`, [1, 1, 1, outputDims[1] ?? 1], biasValues);
    const biased = this.addTensor(`${outputName}.biased`, dimsForLayout(outputDims, 'nhwc'), TENSOR_TYPE.FLOAT32, null);
    this.addOperator(TFLITE_OP.ADD, [outputs[0] ?? 0, bias], [biased], TFLITE_OPTIONS.ADD);
    this.bindings.set(outputName, { nhwc: { index: biased, dims: outputDims } });
  }

  private emitReshape(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const target = reshapeTarget(node, this.dimsOf(inputName), this.reader);
    this.emitFixedReshape(node, inputName, target);
  }

  private emitFlatten(node: EngineNode): void {
    this.emitFixedReshape(node, node.inputs[0] ?? '', this.dimsOf(node.outputs[0] ?? ''));
  }

  private emitFixedReshape(node: EngineNode, inputName: string, target: readonly number[]): void {
    const source = this.materialise(this.bindingOf(inputName), 'nchw');
    const shape = this.int32Constant(`${node.name}.shape`, [target.length], target);
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.RESHAPE, [source.index, shape], outputs, TFLITE_OPTIONS.RESHAPE);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitTranspose(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const perm = transposePermutation(node, this.dimsOf(inputName).length);
    const source = this.materialise(this.bindingOf(inputName), 'nchw');
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.TRANSPOSE, [source.index, this.permutationTensor(perm)], outputs, NO_OPTIONS);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitConcat(node: EngineNode): void {
    const rank = this.dimsOf(node.inputs[0] ?? '').length;
    const axis = intAttr(node, 'axis', 0);
    const bindings = node.inputs.map((name) => this.bindingOf(name));
    const layout: Layout = rank === 4 && bindings.some((binding) => binding.nhwc !== undefined) ? 'nhwc' : 'nchw';
    const inputs = bindings.map((binding) => this.materialise(binding, layout).index);
    const outputs = this.allocateOutputs(node, layout);
    this.addOperator(TFLITE_OP.CONCATENATION, inputs, outputs, TFLITE_OPTIONS.CONCATENATION, [
      { id: OPTIONS_FIELD.concatenation.axis, kind: 'int32', value: axisForLayout(axis, rank, layout) },
      { id: 1, kind: 'uint8', value: ACTIVATION_NONE },
    ]);
    this.bindOutputs(node, layout, outputs);
  }

  /**
   * ONNX `Split` as one `SLICE` per output.
   *
   * TFLite `SPLIT` only handles equal-sized parts, and its outputs are resized
   * by the kernel at prepare time, which makes the WebGPU delegate decline the
   * whole graph ("dynamic-sized tensor"). Slicing is static, uniform, and what
   * the official converter emits for the same graphs.
   */
  private emitSplit(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const dims = this.dimsOf(inputName);
    const rank = dims.length;
    const axis = intAttr(node, 'axis', 0);
    const normalized = axis < 0 ? rank + axis : axis;
    const binding = this.bindingOf(inputName);
    const layout: Layout = rank === 4 && binding.nhwc !== undefined ? 'nhwc' : 'nchw';
    const source = this.materialise(binding, layout);
    const outputs = this.allocateOutputs(node, layout);
    let offset = 0;
    for (const [index, name] of node.outputs.entries()) {
      const size = this.dimsOf(name)[normalized] ?? 0;
      const begin = new Array<number>(rank).fill(0);
      const extent = [...dims];
      begin[normalized] = offset;
      extent[normalized] = size;
      offset += size;
      // The begin/size vectors follow the operand's own axis order.
      const beginTensor = this.int32Constant(`${node.name}.${index}.begin`, [rank], dimsForLayout(begin, layout));
      const sizeTensor = this.int32Constant(`${node.name}.${index}.size`, [rank], dimsForLayout(extent, layout));
      this.addOperator(
        TFLITE_OP.SLICE,
        [source.index, beginTensor, sizeTensor],
        [outputs[index] ?? 0],
        TFLITE_OPTIONS.SLICE,
      );
    }
    this.bindOutputs(node, layout, outputs);
  }

  private emitSlice(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const dims = this.dimsOf(inputName);
    const range = sliceRange(node, dims, this.reader);
    const source = this.materialise(this.bindingOf(inputName), 'nchw');
    const begin = this.int32Constant(`${node.name}.begin`, [dims.length], range.begin);
    const size = this.int32Constant(`${node.name}.size`, [dims.length], range.size);
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.SLICE, [source.index, begin, size], outputs, TFLITE_OPTIONS.SLICE);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitMatMul(node: EngineNode): void {
    const left = this.materialise(this.bindingOf(node.inputs[0] ?? ''), 'nchw');
    const right = this.materialise(this.bindingOf(node.inputs[1] ?? ''), 'nchw');
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.BATCH_MATMUL, [left.index, right.index], outputs, TFLITE_OPTIONS.BATCH_MATMUL, [
      { id: OPTIONS_FIELD.batchMatMul.adjX, kind: 'uint8', value: 0 },
      { id: OPTIONS_FIELD.batchMatMul.adjY, kind: 'uint8', value: 0 },
    ]);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitGemm(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const weightName = node.inputs[1] ?? '';
    const biasName = node.inputs[2] ?? '';
    if (intAttr(node, 'transA', 0) !== 0) throw new Error(`Gemm "${node.name}" with transA is not supported.`);
    const alpha = typeof node.attrs.alpha === 'number' ? node.attrs.alpha : 1;
    const beta = typeof node.attrs.beta === 'number' ? node.attrs.beta : 1;
    if (alpha !== 1 || beta !== 1) throw new Error(`Gemm "${node.name}" with alpha/beta scaling is not supported.`);
    const info = this.reader.info(weightName);
    const values = this.reader.read(weightName);
    if (info?.dims.length !== 2 || !(values instanceof Float32Array)) {
      throw new Error(`Gemm "${node.name}" needs a rank-2 float32 constant weight.`);
    }
    const [rows, cols] = [info.dims[0] ?? 1, info.dims[1] ?? 1];
    let weightValues = values;
    let weightDims = [rows, cols];
    if (intAttr(node, 'transB', 0) === 0) {
      // TFLite FULLY_CONNECTED wants [out, in]; Gemm without transB is [in, out].
      const transposed = new Float32Array(values.length);
      for (let out = 0; out < cols; out++) {
        for (let input = 0; input < rows; input++) transposed[out * rows + input] = values[input * cols + out] ?? 0;
      }
      weightValues = transposed;
      weightDims = [cols, rows];
    }
    const weight = this.addTensor(
      `${weightName}.tflite`,
      weightDims,
      TENSOR_TYPE.FLOAT32,
      this.addBuffer(floatBytes(weightValues)),
    );
    const inputs = [this.materialise(this.bindingOf(inputName), 'nchw').index, weight];
    if (biasName !== '') inputs.push(this.biasTensor(biasName, node));
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.FULLY_CONNECTED, inputs, outputs, TFLITE_OPTIONS.FULLY_CONNECTED, [
      { id: 0, kind: 'uint8', value: ACTIVATION_NONE },
      { id: OPTIONS_FIELD.fullyConnected.keepNumDims, kind: 'uint8', value: 0 },
    ]);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitSoftmax(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const dims = this.dimsOf(inputName);
    const rank = dims.length;
    const axis = intAttr(node, 'axis', -1);
    const normalized = axis < 0 ? rank + axis : axis;
    const source = this.materialise(this.bindingOf(inputName), 'nchw');
    const outputs = this.allocateOutputs(node, 'nchw');
    const beta: OptionField = { id: OPTIONS_FIELD.softmax.beta, kind: 'float32', value: 1 };
    if (normalized === rank - 1) {
      this.addOperator(TFLITE_OP.SOFTMAX, [source.index], outputs, TFLITE_OPTIONS.SOFTMAX, [beta]);
      this.bindOutputs(node, 'nchw', outputs);
      return;
    }
    // TFLite SOFTMAX reduces the last axis only: move the reduced axis there and
    // move it back afterwards. The DFL softmax reduces the 16-bin axis.
    const perm = Array.from({ length: rank }, (_, index) => index).filter((index) => index !== normalized);
    perm.push(normalized);
    const inverse = new Array<number>(rank);
    perm.forEach((from, to) => {
      inverse[from] = to;
    });
    const movedDims = perm.map((index) => dims[index] ?? 1);
    const moved = this.addTensor(`${node.name}.moved`, movedDims, TENSOR_TYPE.FLOAT32, null);
    this.addOperator(TFLITE_OP.TRANSPOSE, [source.index, this.permutationTensor(perm)], [moved], NO_OPTIONS);
    const probabilities = this.addTensor(`${node.name}.softmax`, movedDims, TENSOR_TYPE.FLOAT32, null);
    this.addOperator(TFLITE_OP.SOFTMAX, [moved], [probabilities], TFLITE_OPTIONS.SOFTMAX, [beta]);
    this.addOperator(TFLITE_OP.TRANSPOSE, [probabilities, this.permutationTensor(inverse)], outputs, NO_OPTIONS);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitPad(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const dims = this.dimsOf(inputName);
    const pads = intsAttr(node, 'pads', []);
    if (pads.length !== dims.length * 2) throw new Error(`Pad "${node.name}" has the wrong pad count.`);
    if (stringAttr(node, 'mode', 'constant') !== 'constant' || intAttr(node, 'value', 0) !== 0) {
      throw new Error(`Pad "${node.name}" only supports zero constant padding.`);
    }
    const pairs: number[] = [];
    for (let index = 0; index < dims.length; index++) pairs.push(pads[index] ?? 0, pads[index + dims.length] ?? 0);
    const paddings = this.int32Constant(`${node.name}.pads`, [dims.length, 2], pairs);
    const source = this.materialise(this.bindingOf(inputName), 'nchw');
    const outputs = this.allocateOutputs(node, 'nchw');
    this.addOperator(TFLITE_OP.PAD, [source.index, paddings], outputs, TFLITE_OPTIONS.PAD);
    this.bindOutputs(node, 'nchw', outputs);
  }

  private emitClip(node: EngineNode): void {
    const inputName = node.inputs[0] ?? '';
    const lower = this.reader.read(node.inputs[1] ?? '');
    const upper = this.reader.read(node.inputs[2] ?? '');
    if (!lower || !upper) throw new Error(`Clip "${node.name}" needs constant min and max inputs.`);
    const dims = this.dimsOf(inputName);
    const binding = this.bindingOf(inputName);
    const layout = this.neutralLayout(binding);
    const source = this.materialise(binding, layout);
    const min = this.float32Constant(`${node.name}.min`, [1], Float32Array.from([Number(lower[0] ?? 0)]));
    const max = this.float32Constant(`${node.name}.max`, [1], Float32Array.from([Number(upper[0] ?? 0)]));
    const lowered = this.addTensor(`${node.name}.lower`, dimsForLayout(dims, layout), TENSOR_TYPE.FLOAT32, null);
    this.addOperator(TFLITE_OP.MAXIMUM, [source.index, min], [lowered], TFLITE_OPTIONS.MAXIMUM_MINIMUM);
    const outputs = this.allocateOutputs(node, layout);
    this.addOperator(TFLITE_OP.MINIMUM, [lowered, max], outputs, TFLITE_OPTIONS.MAXIMUM_MINIMUM);
    this.bindOutputs(node, layout, outputs);
  }

  private serialize(inputIndex: number, outputIndices: number[]): Uint8Array {
    const builder = new FlatBufferBuilder(1 << 24);
    const builtins: number[] = [];
    for (const operator of this.operators) {
      if (!builtins.includes(operator.builtin)) builtins.push(operator.builtin);
    }
    const opcodeOffsets = builtins.map((builtin) => {
      builder.startObject(4);
      builder.addUint8Field(OPERATOR_CODE_FIELD.deprecatedBuiltinCode, builtin);
      builder.addInt32Field(OPERATOR_CODE_FIELD.version, 1);
      builder.addInt32Field(OPERATOR_CODE_FIELD.builtinCode, builtin);
      return builder.endObject();
    });
    // Buffer 0 is the mandatory empty buffer; every tensor without data uses it.
    const bufferOffsets = this.buffers.map((bytes) => this.bufferTable(builder, bytes));
    const nameOffsets = this.tensors.map((tensor) => builder.createString(tensor.name.slice(0, 200)));
    const tensorOffsets = this.tensors.map((tensor, index) => {
      const shape = builder.createInt32Vector(tensor.dims);
      builder.startObject(9);
      builder.addOffsetField(TENSOR_FIELD.shape, shape);
      builder.addUint8Field(TENSOR_FIELD.type, tensor.type);
      builder.addUint32Field(TENSOR_FIELD.buffer, tensor.buffer);
      builder.addOffsetField(TENSOR_FIELD.name, nameOffsets[index] ?? 0);
      builder.addUint8Field(TENSOR_FIELD.hasRank, 1);
      return builder.endObject();
    });
    const operatorOffsets = this.operators.map((operator) =>
      this.operatorTable(builder, operator, builtins.indexOf(operator.builtin)),
    );
    const subgraph = (() => {
      builder.startObject(5);
      builder.addOffsetField(SUBGRAPH_FIELD.tensors, builder.createOffsetVector(tensorOffsets));
      builder.addOffsetField(SUBGRAPH_FIELD.inputs, builder.createInt32Vector([inputIndex]));
      builder.addOffsetField(SUBGRAPH_FIELD.outputs, builder.createInt32Vector(outputIndices));
      builder.addOffsetField(SUBGRAPH_FIELD.operators, builder.createOffsetVector(operatorOffsets));
      builder.addOffsetField(SUBGRAPH_FIELD.name, builder.createString('main'));
      return builder.endObject();
    })();
    builder.startObject(5);
    builder.addUint32Field(MODEL_FIELD.version, 3);
    builder.addOffsetField(MODEL_FIELD.operatorCodes, builder.createOffsetVector(opcodeOffsets));
    builder.addOffsetField(MODEL_FIELD.subgraphs, builder.createOffsetVector([subgraph]));
    builder.addOffsetField(
      MODEL_FIELD.description,
      builder.createString(`yolo-lab ${this.graph.modelId} fp32 batch-1 channels-first export`),
    );
    builder.addOffsetField(MODEL_FIELD.buffers, builder.createOffsetVector(bufferOffsets));
    const model = builder.endObject();
    return builder.finish(model, TFLITE_FILE_IDENTIFIER);
  }

  private bufferTable(builder: FlatBufferBuilder, bytes: Uint8Array): number {
    builder.startObject(3);
    builder.addOffsetField(BUFFER_FIELD.data, builder.createByteVector(bytes));
    return builder.endObject();
  }

  private operatorTable(builder: FlatBufferBuilder, operator: OperatorRecord, opcodeIndex: number): number {
    const options = (() => {
      if (operator.optionsType === NO_OPTIONS) return 0;
      builder.startObject(16);
      for (const field of operator.fields) {
        if (field.kind === 'uint8') builder.addUint8Field(field.id, field.value);
        else if (field.kind === 'int32') builder.addInt32Field(field.id, field.value);
        else builder.addFloat32Field(field.id, field.value);
      }
      return builder.endObject();
    })();
    const inputs = builder.createInt32Vector(operator.inputs);
    const outputs = builder.createInt32Vector(operator.outputs);
    builder.startObject(5);
    builder.addUint32Field(OPERATOR_FIELD.opcodeIndex, opcodeIndex);
    builder.addOffsetField(OPERATOR_FIELD.inputs, inputs);
    builder.addOffsetField(OPERATOR_FIELD.outputs, outputs);
    if (options !== 0) {
      builder.addUint8Field(OPERATOR_FIELD.builtinOptionsType, operator.optionsType);
      builder.addOffsetField(OPERATOR_FIELD.builtinOptions, options);
    }
    return builder.endObject();
  }
}

/**
 * Export `graph` and `weights` as a `.tflite` model.
 *
 * Throws on an unmappable operator, a non-constant shape parameter, or a
 * weight blob that does not match the graph.
 */
export function exportTfliteModel(options: { graph: EngineGraph; weights: ArrayBuffer }): TfliteExportResult {
  return new TfliteModelWriter(options.graph, options.weights).build();
}
