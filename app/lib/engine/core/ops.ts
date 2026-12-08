/**
 * ONNX-style operators used by the raw YOLO graphs.
 *
 * The graph keeps ONNX's NCHW layout. TensorFlow.js spatial kernels use NHWC,
 * so Conv/MaxPool/Resize transpose only at the operator boundary. This is
 * intentionally a small, explicit op set: the exporter rejects a graph that
 * contains anything else, so a missing op fails loudly instead of producing a
 * silently wrong detection.
 */

import * as tf from '@tensorflow/tfjs';
import { executeExtraNode } from './ops-extra';
import type { EngineNode } from './types';

export type EngineTensor = tf.Tensor;

export interface ExecuteNodeResult {
  /** One tensor per ONNX output, in node output order. */
  outputs: tf.Tensor[];
}

function intAttr(node: EngineNode, name: string, fallback: number): number {
  const value = node.attrs[name];
  return typeof value === 'number' ? Math.trunc(value) : fallback;
}

function floatAttr(node: EngineNode, name: string, fallback: number): number {
  const value = node.attrs[name];
  return typeof value === 'number' ? value : fallback;
}

function intsAttr(node: EngineNode, name: string, fallback: readonly number[]): number[] {
  const value = node.attrs[name];
  return Array.isArray(value) && value.every((item) => typeof item === 'number')
    ? value.map((item) => Math.trunc(item as number))
    : [...fallback];
}

/**
 * Reduction axes. Opset 18 moved them from an attribute to an optional second
 * input, so both forms exist in the wild and a reduction must read either.
 */
function reductionAxes(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): number[] {
  if (inputs[1]) return Array.from(inputs[1].dataSync(), Number).map((value) => Math.trunc(value));
  return intsAttr(node, 'axes', []);
}

function stringAttr(node: EngineNode, name: string, fallback: string): string {
  const value = node.attrs[name];
  return typeof value === 'string' ? value : fallback;
}

function requireTensor(inputs: readonly (tf.Tensor | null)[], index: number, node: EngineNode): tf.Tensor {
  const tensor = inputs[index];
  if (!tensor) throw new Error(`${node.opType} "${node.name}" is missing input ${index}.`);
  return tensor;
}

function nchwToNhwc(x: tf.Tensor): tf.Tensor4D {
  if (x.rank !== 4) throw new Error(`Expected a rank-4 NCHW tensor, got rank ${x.rank}.`);
  return tf.transpose(x, [0, 2, 3, 1]) as tf.Tensor4D;
}

function nhwcToNchw(x: tf.Tensor): tf.Tensor4D {
  if (x.rank !== 4) throw new Error(`Expected a rank-4 NHWC tensor, got rank ${x.rank}.`);
  return tf.transpose(x, [0, 3, 1, 2]) as tf.Tensor4D;
}

/** ONNX pads are [top, left, bottom, right] for a 2-D spatial tensor. */
function spatialPads(
  node: EngineNode,
  input: tf.Tensor,
  filter: readonly [number, number],
  strides: readonly [number, number],
  dilations: readonly [number, number],
): [number, number, number, number] {
  const autoPad = stringAttr(node, 'auto_pad', 'NOTSET');
  const pads = intsAttr(node, 'pads', [0, 0, 0, 0]);
  const [top, left, bottom, right] = pads;
  if (autoPad === 'NOTSET' || autoPad === 'VALID') {
    if (autoPad === 'VALID') return [0, 0, 0, 0];
    return [top ?? 0, left ?? 0, bottom ?? 0, right ?? 0];
  }
  if (autoPad !== 'SAME_UPPER' && autoPad !== 'SAME_LOWER') {
    throw new Error(`Unsupported auto_pad "${autoPad}" on ${node.name}.`);
  }
  const [, , height, width] = input.shape;
  if (height === undefined || width === undefined) throw new Error(`Rank-4 input expected on ${node.name}.`);
  const outHeight = Math.ceil(height / (strides[0] ?? 1));
  const outWidth = Math.ceil(width / (strides[1] ?? 1));
  const effectiveHeight = (filter[0] - 1) * (dilations[0] ?? 1) + 1;
  const effectiveWidth = (filter[1] - 1) * (dilations[1] ?? 1) + 1;
  const totalHeight = Math.max(0, (outHeight - 1) * (strides[0] ?? 1) + effectiveHeight - height);
  const totalWidth = Math.max(0, (outWidth - 1) * (strides[1] ?? 1) + effectiveWidth - width);
  const upper = autoPad === 'SAME_UPPER';
  return [
    upper ? Math.floor(totalHeight / 2) : Math.ceil(totalHeight / 2),
    upper ? Math.floor(totalWidth / 2) : Math.ceil(totalWidth / 2),
    upper ? Math.ceil(totalHeight / 2) : Math.floor(totalHeight / 2),
    upper ? Math.ceil(totalWidth / 2) : Math.floor(totalWidth / 2),
  ];
}

function padNchw(x: tf.Tensor4D, pads: readonly [number, number, number, number], value = 0): tf.Tensor4D {
  const [top, left, bottom, right] = pads;
  if (top === 0 && left === 0 && bottom === 0 && right === 0) return x;
  return tf.pad(
    x,
    [
      [0, 0],
      [0, 0],
      [top, bottom],
      [left, right],
    ],
    value,
  ) as tf.Tensor4D;
}

function conv2dGrouped(
  x: tf.Tensor4D,
  filter: tf.Tensor4D,
  strides: readonly [number, number],
  dilations: readonly [number, number],
  group: number,
): tf.Tensor4D {
  const inChannels = x.shape[3];
  const [, filterIn, filterHeight, filterWidth] = filter.shape;
  if (filterIn === undefined || filterHeight === undefined || filterWidth === undefined) {
    throw new Error('Conv filter must be rank 4.');
  }
  if (inChannels === undefined) throw new Error('Conv input must have a channel dimension.');
  if (group <= 1) {
    return tf.conv2d(x, filter, [strides[0], strides[1]], 'valid', 'NHWC', [dilations[0], dilations[1]]) as tf.Tensor4D;
  }
  if (inChannels % group !== 0) throw new Error('Conv channels are not divisible by group.');
  const inputParts = tf.split(x, group, 3);
  const filterParts = tf.split(filter, group, 3);
  const outputs = inputParts.map((part, index) => {
    const partFilter = filterParts[index];
    if (!partFilter) throw new Error('Conv group filter split failed.');
    return tf.conv2d(part as tf.Tensor4D, partFilter as tf.Tensor4D, [strides[0], strides[1]], 'valid', 'NHWC', [
      dilations[0],
      dilations[1],
    ]) as tf.Tensor4D;
  });
  return tf.concat(outputs, 3) as tf.Tensor4D;
}

function conv(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const weights = requireTensor(inputs, 1, node);
  const bias = inputs[2] ?? null;
  if (x.rank !== 4 || weights.rank !== 4) throw new Error(`Conv "${node.name}" expects rank-4 input and filter.`);
  const strideValues = intsAttr(node, 'strides', [1, 1]);
  const strides: [number, number] = [strideValues[0] ?? 1, strideValues[1] ?? 1];
  const dilationValues = intsAttr(node, 'dilations', [1, 1]);
  const dilations: [number, number] = [dilationValues[0] ?? 1, dilationValues[1] ?? 1];
  const filterHeight = weights.shape[2] ?? 1;
  const filterWidth = weights.shape[3] ?? 1;
  const pads = spatialPads(node, x, [filterHeight, filterWidth], strides, dilations);
  const padded = padNchw(x as tf.Tensor4D, pads);
  const nhwc = nchwToNhwc(padded);
  // ONNX filter is [out, in, kh, kw]; tfjs wants [kh, kw, in, out].
  const filter = tf.transpose(weights, [2, 3, 1, 0]) as tf.Tensor4D;
  const group = intAttr(node, 'group', 1);
  if (group > 1 && (nhwc.shape[3] ?? 0) % group !== 0) {
    throw new Error(`Conv "${node.name}" input channels ${nhwc.shape[3]} are not divisible by group ${group}.`);
  }
  if (group > 1 && (filter.shape[3] ?? 0) % group !== 0) {
    throw new Error(`Conv "${node.name}" output channels ${filter.shape[3]} are not divisible by group ${group}.`);
  }
  if (nhwc.shape[3] !== (filter.shape[2] ?? 0) * group) {
    throw new Error(
      `Conv "${node.name}" NHWC input ${nhwc.shape.join('x')} does not match filter ${filter.shape.join('x')} with group ${group}.`,
    );
  }
  let output = conv2dGrouped(nhwc, filter, strides, dilations, group);
  if (bias) {
    const channels = output.shape[3] ?? 0;
    const biasNhwc = bias.reshape([1, 1, 1, channels]);
    output = tf.add(output, biasNhwc) as tf.Tensor4D;
  }
  return [nhwcToNchw(output)];
}

function maxPool(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  if (x.rank !== 4) throw new Error(`MaxPool "${node.name}" expects a rank-4 tensor.`);
  const kernel = intsAttr(node, 'kernel_shape', [1, 1]);
  const strides = intsAttr(node, 'strides', [1, 1]);
  const dilations = intsAttr(node, 'dilations', [1, 1]);
  if ((dilations[0] ?? 1) !== 1 || (dilations[1] ?? 1) !== 1) {
    throw new Error(`MaxPool "${node.name}" with dilation is not supported.`);
  }
  const pads = spatialPads(node, x, [kernel[0] ?? 1, kernel[1] ?? 1], [strides[0] ?? 1, strides[1] ?? 1], [1, 1]);
  const height = x.shape[2] ?? 0;
  const width = x.shape[3] ?? 0;
  const kernelHeight = kernel[0] ?? 1;
  const kernelWidth = kernel[1] ?? 1;
  const strideHeight = strides[0] ?? 1;
  const strideWidth = strides[1] ?? 1;
  // `ceil_mode=1` keeps a window that starts inside the padded input even when
  // it would run past the end. Padding the tail so valid pooling can fit that
  // window reproduces the same output size without a hand-written loop.
  if (intAttr(node, 'ceil_mode', 0) !== 0) {
    const spanHeight = height + pads[0] + pads[2];
    const spanWidth = width + pads[1] + pads[3];
    const outHeight = Math.max(0, Math.ceil((spanHeight - kernelHeight) / strideHeight) + 1);
    const outWidth = Math.max(0, Math.ceil((spanWidth - kernelWidth) / strideWidth) + 1);
    pads[2] = Math.max(0, (outHeight - 1) * strideHeight + kernelHeight - spanHeight);
    pads[3] = Math.max(0, (outWidth - 1) * strideWidth + kernelWidth - spanWidth);
  }
  const padded = tf.pad(
    x,
    [
      [0, 0],
      [0, 0],
      [pads[0], pads[2]],
      [pads[1], pads[3]],
    ],
    -1e9,
  ) as tf.Tensor4D;
  const nhwc = nchwToNhwc(padded);
  const pooled = tf.maxPool(nhwc, [kernelHeight, kernelWidth], [strideHeight, strideWidth], 'valid');
  return [nhwcToNchw(pooled)];
}

/** Nearest resize with an integer repeat, expressed as reshape/tile. */
function repeatSpatial(x: tf.Tensor4D, repeats: number, axis: 1 | 2): tf.Tensor4D {
  const [batch, height, width, channels] = x.shape;
  if (batch === undefined || height === undefined || width === undefined || channels === undefined) {
    throw new Error('Resize expects a rank-4 tensor.');
  }
  if (repeats === 1) return x;
  if (axis === 1) {
    const expanded = x.reshape([batch, height, 1, width, channels]);
    const repeated = tf.concat(new Array(repeats).fill(expanded), 2);
    return repeated.reshape([batch, height * repeats, width, channels]) as tf.Tensor4D;
  }
  const expanded = x.reshape([batch, height, width, 1, channels]);
  const repeated = tf.concat(new Array(repeats).fill(expanded), 3);
  return repeated.reshape([batch, height, width * repeats, channels]) as tf.Tensor4D;
}

function resize(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  if (x.rank !== 4) throw new Error(`Resize "${node.name}" expects a rank-4 tensor.`);
  const [, , sourceHeight, sourceWidth] = x.shape;
  if (sourceHeight === undefined || sourceWidth === undefined) throw new Error('Resize input shape is incomplete.');

  const sizesTensor = inputs[3] ?? null;
  const scalesTensor = inputs[2] ?? null;
  let targetHeight: number;
  let targetWidth: number;
  if (sizesTensor) {
    const sizes = Array.from(sizesTensor.dataSync());
    targetHeight = Math.trunc(sizes[2] ?? 0);
    targetWidth = Math.trunc(sizes[3] ?? 0);
  } else if (scalesTensor) {
    const scales = Array.from(scalesTensor.dataSync());
    targetHeight = Math.floor(sourceHeight * (scales[2] ?? 1));
    targetWidth = Math.floor(sourceWidth * (scales[3] ?? 1));
  } else {
    throw new Error(`Resize "${node.name}" has neither sizes nor scales.`);
  }
  if (targetHeight <= 0 || targetWidth <= 0) throw new Error(`Resize "${node.name}" produced an empty target.`);

  const mode = stringAttr(node, 'mode', 'nearest');
  const coordinate = stringAttr(node, 'coordinate_transformation_mode', 'half_pixel');
  const nearestMode = stringAttr(node, 'nearest_mode', 'round_prefer_floor');
  const nhwc = nchwToNhwc(x as tf.Tensor4D);

  let resized: tf.Tensor4D;
  const scaleY = targetHeight / sourceHeight;
  const scaleX = targetWidth / sourceWidth;
  const integerScale = Number.isInteger(scaleY) && Number.isInteger(scaleX) && scaleY === scaleX;
  if (mode === 'nearest' && integerScale && coordinate === 'asymmetric' && nearestMode !== 'round_prefer_ceil') {
    // YOLO's nearest 2x upsampling uses asymmetric/floor; the repeat form
    // reproduces those semantics exactly.
    resized = repeatSpatial(nhwc, scaleY, 1);
    resized = repeatSpatial(resized, scaleX, 2);
  } else if (mode === 'nearest') {
    resized = tf.image.resizeNearestNeighbor(nhwc, [targetHeight, targetWidth], false, false) as tf.Tensor4D;
  } else if (mode === 'linear') {
    const alignCorners = coordinate === 'align_corners';
    const halfPixel = coordinate === 'half_pixel' || coordinate === 'pytorch_half_pixel';
    resized = tf.image.resizeBilinear(nhwc, [targetHeight, targetWidth], alignCorners, halfPixel) as tf.Tensor4D;
  } else {
    throw new Error(`Unsupported Resize mode "${mode}" on ${node.name}.`);
  }
  return [nhwcToNchw(resized)];
}

function slice(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const startsTensor = requireTensor(inputs, 1, node);
  const endsTensor = requireTensor(inputs, 2, node);
  const axesTensor = inputs[3] ?? null;
  const stepsTensor = inputs[4] ?? null;
  const starts = Array.from(startsTensor.dataSync(), Number);
  const ends = Array.from(endsTensor.dataSync(), Number);
  const axes = axesTensor ? Array.from(axesTensor.dataSync(), Number) : starts.map((_, index) => index);
  const steps = stepsTensor ? Array.from(stepsTensor.dataSync(), Number) : starts.map(() => 1);

  const totalRank = x.rank;
  const begin = new Array<number>(totalRank).fill(0);
  const size = [...x.shape];
  for (let index = 0; index < starts.length; index++) {
    const rawAxis = axes[index] ?? index;
    const step = steps[index] ?? 1;
    if (step !== 1) throw new Error(`Slice "${node.name}" only supports step 1.`);
    const axis = rawAxis < 0 ? rawAxis + totalRank : rawAxis;
    if (axis < 0 || axis >= totalRank) throw new Error(`Slice "${node.name}" has an invalid axis ${rawAxis}.`);
    const dim = x.shape[axis] ?? 0;
    let start = Math.trunc(starts[index] ?? 0);
    let end = Math.trunc(ends[index] ?? 0);
    if (start < 0) start += dim;
    if (end < 0) end += dim;
    start = Math.max(0, Math.min(dim, start));
    end = Math.max(start, Math.min(dim, end));
    begin[axis] = start;
    size[axis] = end - start;
  }
  return [tf.slice(x, begin, size)];
}

function reshape(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const shapeTensor = requireTensor(inputs, 1, node);
  const shape = Array.from(shapeTensor.dataSync(), Number).map((value) => Math.trunc(value));
  const allowZero = intAttr(node, 'allowzero', 0) !== 0;
  for (let index = 0; index < shape.length; index++) {
    if (shape[index] === 0 && !allowZero) shape[index] = x.shape[index] ?? 0;
  }
  // Exported YOLO graphs bake a batch dimension of 1 into several Reshape
  // constants. Keep the graph usable with a larger batch by letting that
  // leading dimension follow the actual input.
  if ((x.shape[0] ?? 1) > 1 && shape[0] === 1) shape[0] = x.shape[0]!;
  return [tf.reshape(x, shape)];
}

function split(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const axis = intAttr(node, 'axis', 0);
  const attrSplit = intsAttr(node, 'split', []);
  const splitTensor = inputs[1] ?? null;
  const sizes =
    attrSplit.length > 0 ? attrSplit : splitTensor ? Array.from(splitTensor.dataSync(), Number) : node.outputs.length;
  try {
    return tf.split(x, sizes, axis);
  } catch (error) {
    throw new Error(
      `Split "${node.name}" failed on shape ${x.shape.join('x')} axis ${axis}: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
}

function squeezeUnsqueeze(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const axes = inputs[1]
    ? Array.from(inputs[1].dataSync(), Number).map((value) => Math.trunc(value))
    : intsAttr(node, 'axes', []);
  // ONNX axes refer to the output rank for Unsqueeze. Resolve every negative
  // axis against that rank before inserting, otherwise the second negative axis
  // is resolved against the already-grown rank.
  const outputRank = x.rank + axes.length;
  const normalized = axes.map((axis) => (axis < 0 ? outputRank + axis : axis));
  let output = x;
  for (const axis of [...normalized].sort((a, b) => a - b)) {
    output = tf.expandDims(output, axis);
  }
  return [output];
}

function pad(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  // Opset 11 moved pads to an input tensor; older graphs keep the attribute.
  const pads = inputs[1]
    ? Array.from(inputs[1].dataSync(), Number).map((value) => Math.trunc(value))
    : intsAttr(node, 'pads', []);
  if (pads.length !== x.rank * 2) throw new Error(`Pad "${node.name}" has the wrong number of pads.`);
  if (pads.some((value) => value < 0)) throw new Error(`Pad "${node.name}" does not support negative pads (cropping).`);
  const paddings = Array.from(
    { length: x.rank },
    (_, index) => [pads[index] ?? 0, pads[index + x.rank] ?? 0] as [number, number],
  );
  const mode = stringAttr(node, 'mode', 'constant');
  if (mode !== 'constant') throw new Error(`Pad "${node.name}" only supports constant mode.`);
  const value = inputs[2] ? Number(inputs[2].dataSync()[0] ?? 0) : floatAttr(node, 'value', 0);
  return [tf.pad(x, paddings, value)];
}

function gatherElements(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const data = requireTensor(inputs, 0, node);
  const indices = requireTensor(inputs, 1, node);
  if (indices.rank !== data.rank) throw new Error(`GatherElements "${node.name}" needs equal ranks.`);
  const axis = intAttr(node, 'axis', 0);
  const shape = indices.shape;
  const indexData = Array.from(indices.dataSync(), Number);
  const dataData = data.dataSync();
  const dataShape = data.shape;
  const strides: number[] = [];
  let stride = 1;
  for (let index = dataShape.length - 1; index >= 0; index--) {
    strides[index] = stride;
    stride *= dataShape[index] ?? 1;
  }
  const result = new Float32Array(indexData.length);
  for (let flat = 0; flat < indexData.length; flat++) {
    let remainder = flat;
    const coordinates: number[] = [];
    for (let dimension = shape.length - 1; dimension >= 0; dimension--) {
      const dimensionSize = shape[dimension] ?? 1;
      coordinates[dimension] = remainder % dimensionSize;
      remainder = Math.floor(remainder / dimensionSize);
    }
    const selected = Math.trunc(indexData[flat] ?? 0);
    coordinates[axis] = selected < 0 ? (dataShape[axis] ?? 0) + selected : selected;
    let source = 0;
    for (let dimension = 0; dimension < coordinates.length; dimension++) {
      source += (coordinates[dimension] ?? 0) * (strides[dimension] ?? 0);
    }
    result[flat] = Number(dataData[source] ?? 0);
  }
  return [tf.tensor(result, shape, data.dtype)];
}

function cast(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const to = intAttr(node, 'to', 1);
  // ONNX TensorProto: 1=float32, 6=int32, 7=int64, 9=bool.
  if (to === 1) return [tf.cast(x, 'float32')];
  if (to === 6 || to === 7) return [tf.cast(x, 'int32')];
  if (to === 9) return [tf.cast(x, 'bool')];
  throw new Error(`Cast "${node.name}" has unsupported target type ${to}.`);
}

function batchNorm(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const scale = requireTensor(inputs, 1, node);
  const bias = requireTensor(inputs, 2, node);
  const mean = requireTensor(inputs, 3, node);
  const variance = requireTensor(inputs, 4, node);
  const epsilon = typeof node.attrs.epsilon === 'number' ? node.attrs.epsilon : 1e-5;
  const nhwc = nchwToNhwc(x);
  const gamma = scale.reshape([1, 1, 1, -1]);
  const beta = bias.reshape([1, 1, 1, -1]);
  const mu = mean.reshape([1, 1, 1, -1]);
  const varianceReshaped = variance.reshape([1, 1, 1, -1]);
  const normalized = tf.div(tf.sub(nhwc, mu), tf.sqrt(tf.add(varianceReshaped, epsilon)));
  return [nhwcToNchw(tf.add(tf.mul(normalized, gamma), beta) as tf.Tensor4D)];
}

function matMul(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  return [tf.matMul(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
}

function unsupported(node: EngineNode): never {
  throw new Error(`Unsupported engine op "${node.opType}" on node "${node.name}".`);
}

/**
 * Execute one graph node. Inputs are ordered exactly like ONNX inputs; an empty
 * optional input is represented by null. Only high-level tf ops are used so
 * every backend (WebGPU, WASM, WebGL, CPU) can execute the graph.
 */
export function executeNode(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  switch (node.opType) {
    case 'Conv':
      return conv(node, inputs);
    case 'Sigmoid': {
      const x = requireTensor(inputs, 0, node);
      return [tf.sigmoid(x)];
    }
    case 'Mul':
      return [tf.mul(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
    case 'Add':
      return [tf.add(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
    case 'Sub':
      return [tf.sub(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
    case 'Div':
      return [tf.div(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
    case 'Mod':
      return [tf.mod(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
    case 'MaxPool':
      return maxPool(node, inputs);
    case 'Resize':
      return resize(node, inputs);
    case 'Slice':
      return slice(node, inputs);
    case 'Reshape':
      return reshape(node, inputs);
    case 'Flatten': {
      const x = requireTensor(inputs, 0, node);
      const axis = intAttr(node, 'axis', 1);
      const outer = x.shape.slice(0, axis).reduce((total, value) => total * value, 1);
      return [tf.reshape(x, [outer, -1])];
    }
    case 'Transpose': {
      const x = requireTensor(inputs, 0, node);
      const perm = intsAttr(
        node,
        'perm',
        Array.from({ length: x.rank }, (_, index) => x.rank - 1 - index),
      );
      return [tf.transpose(x, perm)];
    }
    case 'Concat': {
      const tensors = inputs.filter((input): input is tf.Tensor => input !== null);
      const axis = intAttr(node, 'axis', 0);
      const shapes = tensors.map((tensor) => tensor.shape.join('x'));
      const reference = tensors[0]?.shape;
      for (const tensor of tensors) {
        if (!reference) break;
        for (let dimension = 0; dimension < reference.length; dimension++) {
          if (
            dimension !== (axis < 0 ? reference.length + axis : axis) &&
            tensor.shape[dimension] !== reference[dimension]
          ) {
            throw new Error(`Concat "${node.name}" shapes ${shapes.join(' | ')} do not match on axis ${axis}.`);
          }
        }
      }
      return [tf.concat(tensors, axis)];
    }
    case 'Split':
      return split(node, inputs);
    case 'MatMul':
      return matMul(node, inputs);
    case 'Softmax': {
      const x = requireTensor(inputs, 0, node);
      const axis = intAttr(node, 'axis', -1);
      const normalized = axis < 0 ? x.rank + axis : axis;
      if (normalized === x.rank - 1) return [tf.softmax(x, normalized)];
      const permutation = Array.from({ length: x.rank }, (_, index) => index).filter((index) => index !== normalized);
      permutation.push(normalized);
      const moved = tf.transpose(x, permutation);
      const probabilities = tf.softmax(moved, moved.rank - 1);
      const inverse = new Array<number>(x.rank);
      permutation.forEach((source, target) => {
        inverse[source] = target;
      });
      return [tf.transpose(probabilities, inverse)];
    }
    case 'ReduceMax': {
      const x = requireTensor(inputs, 0, node);
      const axes = reductionAxes(node, inputs);
      const keepDims = intAttr(node, 'keepdims', 1) !== 0;
      return [tf.max(x, axes.length > 0 ? axes : undefined, keepDims)];
    }
    case 'ReduceMean': {
      const x = requireTensor(inputs, 0, node);
      const axes = reductionAxes(node, inputs);
      const keepDims = intAttr(node, 'keepdims', 1) !== 0;
      return [tf.mean(x, axes.length > 0 ? axes : undefined, keepDims)];
    }
    case 'ReduceSum': {
      const x = requireTensor(inputs, 0, node);
      const axes = reductionAxes(node, inputs);
      const keepDims = intAttr(node, 'keepdims', 1) !== 0;
      return [tf.sum(x, axes.length > 0 ? axes : undefined, keepDims)];
    }
    case 'TopK': {
      const x = requireTensor(inputs, 0, node);
      const k = inputs[1] ? Number(inputs[1].dataSync()[0] ?? 1) : intAttr(node, 'k', 1);
      const result = tf.topk(x, k, true);
      return [result.values, tf.cast(result.indices, 'int32')];
    }
    case 'Unsqueeze':
      return squeezeUnsqueeze(node, inputs);
    case 'Squeeze': {
      const x = requireTensor(inputs, 0, node);
      let output = x;
      const axes = inputs[1]
        ? Array.from(inputs[1].dataSync(), Number).map((value) => Math.trunc(value))
        : intsAttr(node, 'axes', []);
      if (axes.length === 0) {
        // ONNX Squeeze without axes removes every dimension of size one.
        const shape = output.shape.filter((dimension) => dimension !== 1);
        output = tf.reshape(output, shape);
      } else {
        // ONNX Squeeze axes refer to the input rank. Normalize against that
        // rank before removing, then remove from the largest index down so the
        // remaining indices stay valid.
        const rank = output.rank;
        const normalized = axes.map((axis) => (axis < 0 ? rank + axis : axis));
        for (const axis of normalized.sort((a, b) => b - a)) output = tf.squeeze(output, [axis]);
      }
      return [output];
    }
    case 'Expand': {
      const x = requireTensor(inputs, 0, node);
      const shape = Array.from(requireTensor(inputs, 1, node).dataSync(), Number).map((value) => Math.trunc(value));
      const inputShape = [...x.shape];
      while (inputShape.length < shape.length) inputShape.unshift(1);
      const effective = shape.map((dimension, index) => {
        const inputDimension = inputShape[index] ?? 1;
        if (dimension === 1) return inputDimension;
        if (inputDimension === 1 || inputDimension === dimension) return dimension;
        throw new Error(`Expand "${node.name}" cannot broadcast ${x.shape.join('x')} to ${shape.join('x')}.`);
      });
      const aligned = x.rank === effective.length ? x : tf.reshape(x, inputShape);
      return [tf.broadcastTo(aligned, effective)];
    }
    case 'GatherElements':
      return gatherElements(node, inputs);
    case 'Cast':
      return cast(node, inputs);
    case 'BatchNormalization':
      return batchNorm(node, inputs);
    case 'Pad':
      return pad(node, inputs);
    case 'Identity': {
      const input = requireTensor(inputs, 0, node);
      return [tf.clone(input)];
    }
    case 'Constant': {
      const value = node.attrs.value;
      if (typeof value === 'number') return [tf.scalar(value)];
      throw new Error(`Constant "${node.name}" has no supported value.`);
    }
    default: {
      const extra = executeExtraNode(node, inputs);
      if (extra) return extra;
      unsupported(node);
    }
  }
}
