/**
 * Additional ONNX operators kept separate from the YOLO hot path.
 *
 * The core executor covers the operators used by exported YOLO graphs; this
 * module implements the remaining operators from the ESP-DL/ONNX opset 18
 * support matrix so imported models are not rejected just because they use a
 * standard activation, reduction, layout transform, or recurrent layer.
 *
 * Recurrent operators and ScatterND are rare outside research graphs, so they
 * are evaluated on the CPU: the tensor leaves TensorFlow.js through
 * `dataSync`, which keeps the implementation deterministic and easy to audit.
 */

import * as tf from '@tensorflow/tfjs';
import type { EngineNode } from './types';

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

function axesFrom(node: EngineNode, inputs: readonly (tf.Tensor | null)[], fallback: number[] = []): number[] {
  const axes = inputs[1]
    ? Array.from(inputs[1].dataSync(), Number).map((value) => Math.trunc(value))
    : intsAttr(node, 'axes', fallback);
  return axes;
}

function unary(node: EngineNode, inputs: readonly (tf.Tensor | null)[], op: (x: tf.Tensor) => tf.Tensor): tf.Tensor[] {
  return [op(requireTensor(inputs, 0, node))];
}

function binary(
  node: EngineNode,
  inputs: readonly (tf.Tensor | null)[],
  op: (a: tf.Tensor, b: tf.Tensor) => tf.Tensor,
): tf.Tensor[] {
  return [op(requireTensor(inputs, 0, node), requireTensor(inputs, 1, node))];
}

function reduce(
  node: EngineNode,
  inputs: readonly (tf.Tensor | null)[],
  op: 'l1' | 'l2' | 'logsum' | 'logsumexp' | 'min' | 'prod' | 'sumsquare',
): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const axes = axesFrom(node, inputs);
  const keepDims = intAttr(node, 'keepdims', 1) !== 0;
  const reduceAxes = axes.length > 0 ? axes : undefined;
  if (op === 'l1') return [tf.sum(tf.abs(x), reduceAxes, keepDims)];
  if (op === 'l2') return [tf.sqrt(tf.sum(tf.square(x), reduceAxes, keepDims))];
  if (op === 'logsum') return [tf.log(tf.sum(x, reduceAxes, keepDims))];
  if (op === 'logsumexp') {
    // Max-shifted log-sum-exp: `exp(x)` overflows float32 long before the log
    // does, so subtracting the per-axis maximum keeps large finite inputs
    // finite while returning the same value.
    const allAxes = reduceAxes ?? Array.from({ length: x.rank }, (_, index) => index);
    const shifted = tf.max(x, allAxes, true);
    const stable = tf.where(tf.isFinite(shifted), shifted, tf.zerosLike(shifted));
    const total = tf.log(tf.sum(tf.exp(tf.sub(x, stable)), allAxes, true));
    const combined = tf.add(total, stable);
    return [keepDims ? combined : tf.squeeze(combined, allAxes)];
  }
  if (op === 'min') return [tf.min(x, reduceAxes, keepDims)];
  if (op === 'prod') return [tf.prod(x, reduceAxes, keepDims)];
  return [tf.sum(tf.square(x), reduceAxes, keepDims)];
}

function poolPads(
  node: EngineNode,
  input: tf.Tensor,
  kernel: readonly number[],
  strides: readonly number[],
): { pads: [number, number, number, number]; output: [number, number] } {
  const autoPad = stringAttr(node, 'auto_pad', 'NOTSET');
  const height = input.shape[2] ?? 0;
  const width = input.shape[3] ?? 0;
  const kernelHeight = kernel[0] ?? 1;
  const kernelWidth = kernel[1] ?? 1;
  const strideHeight = strides[0] ?? 1;
  const strideWidth = strides[1] ?? 1;
  const ceil = intAttr(node, 'ceil_mode', 0) !== 0;
  let pads: [number, number, number, number];
  if (autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER') {
    const outHeight = Math.ceil(height / strideHeight);
    const outWidth = Math.ceil(width / strideWidth);
    const totalHeight = Math.max(0, (outHeight - 1) * strideHeight + kernelHeight - height);
    const totalWidth = Math.max(0, (outWidth - 1) * strideWidth + kernelWidth - width);
    const upper = autoPad === 'SAME_UPPER';
    pads = [
      upper ? Math.floor(totalHeight / 2) : Math.ceil(totalHeight / 2),
      upper ? Math.floor(totalWidth / 2) : Math.ceil(totalWidth / 2),
      upper ? Math.ceil(totalHeight / 2) : Math.floor(totalHeight / 2),
      upper ? Math.ceil(totalWidth / 2) : Math.floor(totalWidth / 2),
    ];
  } else {
    const raw = intsAttr(node, 'pads', [0, 0, 0, 0]);
    pads = [raw[0] ?? 0, raw[1] ?? 0, raw[2] ?? 0, raw[3] ?? 0];
  }
  const effectiveHeight = height + pads[0] + pads[2] - kernelHeight;
  const effectiveWidth = width + pads[1] + pads[3] - kernelWidth;
  // ONNX ceil_mode rounds the quotient up, then drops a trailing window whose
  // start lies outside the padded input. The old `floor + 1 + 1` formula added
  // one window even when the quotient was exact.
  let outHeight = (ceil ? Math.ceil(effectiveHeight / strideHeight) : Math.floor(effectiveHeight / strideHeight)) + 1;
  let outWidth = (ceil ? Math.ceil(effectiveWidth / strideWidth) : Math.floor(effectiveWidth / strideWidth)) + 1;
  if (ceil && (outHeight - 1) * strideHeight >= height + pads[0] + pads[2]) outHeight -= 1;
  if (ceil && (outWidth - 1) * strideWidth >= width + pads[1] + pads[3]) outWidth -= 1;
  return { pads, output: [Math.max(0, outHeight), Math.max(0, outWidth)] };
}

function averagePool(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  if (x.rank !== 4) throw new Error(`AveragePool "${node.name}" expects a rank-4 tensor.`);
  const kernel = intsAttr(node, 'kernel_shape', [1, 1]);
  const strides = intsAttr(node, 'strides', [1, 1]);
  const { pads, output } = poolPads(node, x, kernel, strides);
  const [top, left, bottom, right] = pads;
  const padded = tf.pad(
    x,
    [
      [0, 0],
      [0, 0],
      [top, bottom],
      [left, right],
    ],
    0,
  ) as tf.Tensor4D;
  const nhwc = nchwToNhwc(padded);
  const sums = tf.avgPool(nhwc, [kernel[0] ?? 1, kernel[1] ?? 1], [strides[0] ?? 1, strides[1] ?? 1], 'valid');
  let result = sums;
  if (intAttr(node, 'count_include_pad', 0) === 0 && (top || left || bottom || right)) {
    // Count only cells that exist in the input: build the mask from the
    // unpadded tensor, then pad it exactly like the data. Building it from the
    // already padded tensor would count padding as data and pad it twice.
    const ones = tf.onesLike(x);
    const paddedOnes = tf.pad(
      ones,
      [
        [0, 0],
        [0, 0],
        [top, bottom],
        [left, right],
      ],
      0,
    ) as tf.Tensor4D;
    const counts = tf.avgPool(
      nchwToNhwc(paddedOnes),
      [kernel[0] ?? 1, kernel[1] ?? 1],
      [strides[0] ?? 1, strides[1] ?? 1],
      'valid',
    );
    // avgPool divides by the full kernel area; recover the true sum and
    // divide by the number of elements that were actually inside the input.
    const kernelArea = (kernel[0] ?? 1) * (kernel[1] ?? 1);
    result = tf.div(tf.mul(sums, kernelArea), tf.maximum(tf.mul(counts, kernelArea), 1));
  }
  // `avgPool` emits only windows that fit, so clamp the ONNX-declared size to
  // what the tensor actually produced and keep the original batch size.
  const batch = result.shape[0] ?? 1;
  const channels = result.shape[3] ?? 1;
  const cropHeight = Math.min(output[0], result.shape[1] ?? 0);
  const cropWidth = Math.min(output[1], result.shape[2] ?? 0);
  const cropped = tf.slice(result, [0, 0, 0, 0], [batch, cropHeight, cropWidth, channels]);
  return [nhwcToNchw(cropped)];
}

function globalAveragePool(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  if (x.rank !== 4) throw new Error(`GlobalAveragePool "${node.name}" expects a rank-4 tensor.`);
  return [tf.mean(x, [2, 3], true)];
}

function depthToSpace(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  if (x.rank !== 4) throw new Error(`DepthToSpace "${node.name}" expects a rank-4 tensor.`);
  const block = intAttr(node, 'blocksize', 1);
  const [batch, channels, height, width] = x.shape;
  if (batch === undefined || channels === undefined || height === undefined || width === undefined) {
    throw new Error('DepthToSpace input shape is incomplete.');
  }
  const outChannels = channels / (block * block);
  if (!Number.isInteger(outChannels))
    throw new Error(`DepthToSpace "${node.name}" channels are not divisible by blocksize².`);
  const mode = stringAttr(node, 'mode', 'DCR');
  let reshaped: tf.Tensor4D;
  let perm: number[];
  if (mode === 'CRD') {
    reshaped = x.reshape([batch, outChannels, block, block, height, width]) as tf.Tensor4D;
    perm = [0, 1, 4, 2, 5, 3];
  } else {
    reshaped = x.reshape([batch, block, block, outChannels, height, width]) as tf.Tensor4D;
    perm = [0, 3, 4, 1, 5, 2];
  }
  return [reshaped.transpose(perm).reshape([batch, outChannels, height * block, width * block])];
}

function spaceToDepth(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  if (x.rank !== 4) throw new Error(`SpaceToDepth "${node.name}" expects a rank-4 tensor.`);
  const block = intAttr(node, 'blocksize', 1);
  const [batch, channels, height, width] = x.shape;
  if (batch === undefined || channels === undefined || height === undefined || width === undefined) {
    throw new Error('SpaceToDepth input shape is incomplete.');
  }
  if (height % block !== 0 || width % block !== 0) {
    throw new Error(`SpaceToDepth "${node.name}" spatial dimensions are not divisible by blocksize.`);
  }
  const reshaped = x.reshape([batch, channels, height / block, block, width / block, block]) as tf.Tensor4D;
  return [
    reshaped.transpose([0, 3, 5, 1, 2, 4]).reshape([batch, channels * block * block, height / block, width / block]),
  ];
}

function gemm(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const a = requireTensor(inputs, 0, node);
  const b = requireTensor(inputs, 1, node);
  const c = inputs[2] ?? null;
  const alpha = floatAttr(node, 'alpha', 1);
  const beta = floatAttr(node, 'beta', 1);
  if (a.rank !== 2 || b.rank !== 2) throw new Error(`Gemm "${node.name}" expects rank-2 A and B.`);
  const left = intAttr(node, 'transA', 0) !== 0 ? tf.transpose(a) : a;
  const right = intAttr(node, 'transB', 0) !== 0 ? tf.transpose(b) : b;
  let output = tf.mul(tf.matMul(left, right), alpha);
  if (c) output = tf.add(output, tf.mul(c, beta));
  return [output];
}

function clip(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const min = inputs[1] ? Number(inputs[1].dataSync()[0] ?? -Infinity) : floatAttr(node, 'min', -Infinity);
  const max = inputs[2] ? Number(inputs[2].dataSync()[0] ?? Infinity) : floatAttr(node, 'max', Infinity);
  return [tf.clipByValue(x, min, max)];
}

function prelu(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const slope = requireTensor(inputs, 1, node);
  const channelFirst = x.rank >= 2;
  let aligned = slope;
  if (channelFirst && slope.rank === 1) {
    aligned = slope.reshape([1, slope.shape[0] ?? 1, ...new Array(Math.max(0, x.rank - 2)).fill(1)]);
  }
  return [tf.where(tf.greaterEqual(x, 0), x, tf.mul(x, aligned))];
}

function gather(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const data = requireTensor(inputs, 0, node);
  const indices = requireTensor(inputs, 1, node);
  const axis = intAttr(node, 'axis', 0);
  return [tf.gather(data, tf.cast(indices, 'int32'), axis)];
}

function scatterNd(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const data = requireTensor(inputs, 0, node);
  const indices = requireTensor(inputs, 1, node);
  const updates = requireTensor(inputs, 2, node);
  const reduction = stringAttr(node, 'reduction', 'none');
  const dataShape = data.shape;
  const dataValues = data.dataSync();
  // ScatterND keeps the data tensor's dtype; returning float32 for an int32 or
  // bool input would silently change the graph's contract downstream.
  const result = dataValues.slice() as typeof dataValues;
  const indexShape = indices.shape;
  const rank = indexShape[indexShape.length - 1] ?? 0;
  if (rank <= 0 || rank > dataShape.length) throw new Error(`ScatterND "${node.name}" has invalid index depth.`);
  const indexValues = indices.dataSync();
  const updateValues = updates.dataSync();
  const suffix = dataShape.slice(rank);
  const stride: number[] = [];
  let running = 1;
  for (let index = dataShape.length - 1; index >= 0; index--) {
    stride[index] = running;
    running *= dataShape[index] ?? 1;
  }
  const updateSuffix = suffix.reduce((total, value) => total * value, 1);
  const count = indexValues.length / rank;
  for (let entry = 0; entry < count; entry++) {
    let base = 0;
    for (let dimension = 0; dimension < rank; dimension++) {
      const coordinate = Math.trunc(indexValues[entry * rank + dimension] ?? 0);
      base += coordinate * (stride[dimension] ?? 0);
    }
    for (let offset = 0; offset < updateSuffix; offset++) {
      const target = base + offset;
      const value = Number(updateValues[entry * updateSuffix + offset] ?? 0);
      if (reduction === 'add') result[target] = (result[target] ?? 0) + value;
      else if (reduction === 'mul') result[target] = (result[target] ?? 0) * value;
      else if (reduction === 'max') result[target] = Math.max(result[target] ?? 0, value);
      else if (reduction === 'min') result[target] = Math.min(result[target] ?? 0, value);
      else if (reduction === 'none') result[target] = value;
      else throw new Error(`ScatterND "${node.name}" has unsupported reduction "${reduction}".`);
    }
  }
  return [tf.tensor(result, dataShape, data.dtype)];
}

function reverseSequence(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const data = requireTensor(inputs, 0, node);
  const lengths = requireTensor(inputs, 1, node);
  const batchAxis = intAttr(node, 'batch_axis', 0);
  const timeAxis = intAttr(node, 'time_axis', 1);
  const rank = data.rank;
  if (rank < 2) throw new Error(`ReverseSequence "${node.name}" expects rank >= 2.`);
  if (batchAxis === timeAxis) throw new Error(`ReverseSequence "${node.name}" needs distinct batch/time axes.`);
  if (batchAxis < 0 || batchAxis >= rank || timeAxis < 0 || timeAxis >= rank) {
    throw new Error(`ReverseSequence "${node.name}" has an axis outside rank ${rank}.`);
  }
  const shape = [...data.shape];
  const values = data.dataSync();
  const output = new Float32Array(values.length);
  const lengthValues = lengths.dataSync();
  const strides: number[] = new Array(rank);
  let stride = 1;
  for (let index = rank - 1; index >= 0; index--) {
    strides[index] = stride;
    stride *= shape[index] ?? 1;
  }
  const timeSize = shape[timeAxis] ?? 0;
  for (let flat = 0; flat < values.length; flat++) {
    // Decode the flat index so any (batch_axis, time_axis) order works; the old
    // stride arithmetic only handled (0, 1) and the last axis as time.
    let rest = flat;
    const coordinates = new Array<number>(rank).fill(0);
    for (let dimension = rank - 1; dimension >= 0; dimension--) {
      const size = shape[dimension] ?? 1;
      coordinates[dimension] = rest % size;
      rest = Math.floor(rest / size);
    }
    const batchIndex = coordinates[batchAxis] ?? 0;
    const timeIndex = coordinates[timeAxis] ?? 0;
    const length = Math.max(0, Math.min(timeSize, Math.trunc(lengthValues[batchIndex] ?? 0)));
    if (timeIndex < length) coordinates[timeAxis] = length - 1 - timeIndex;
    let source = 0;
    for (let dimension = 0; dimension < rank; dimension++) {
      source += (coordinates[dimension] ?? 0) * (strides[dimension] ?? 0);
    }
    output[flat] = values[source] ?? 0;
  }
  return [tf.tensor(output, shape, data.dtype)];
}

type RecurrentDirection = 'forward' | 'reverse';

function recurrentDirections(node: EngineNode): RecurrentDirection[] {
  const direction = stringAttr(node, 'direction', 'forward');
  if (direction === 'bidirectional') return ['forward', 'reverse'];
  if (direction === 'reverse') return ['reverse'];
  return ['forward'];
}

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value));
}

function dot(
  row: ArrayLike<number>,
  rowOffset: number,
  vector: ArrayLike<number>,
  vectorOffset: number,
  count: number,
): number {
  let total = 0;
  for (let index = 0; index < count; index++)
    total += (row[rowOffset + index] ?? 0) * (vector[vectorOffset + index] ?? 0);
  return total;
}

function gru(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const w = requireTensor(inputs, 1, node);
  const r = requireTensor(inputs, 2, node);
  const b = inputs[3] ?? null;
  const sequenceLengths = inputs[4] ?? null;
  const initialH = inputs[5] ?? null;
  if (x.rank !== 3 || w.rank !== 3 || r.rank !== 3) throw new Error(`GRU "${node.name}" expects rank-3 X/W/R.`);
  const [seq, batch, inputSize] = x.shape;
  const hidden = intAttr(node, 'hidden_size', 0) || (r.shape[2] ?? 0);
  if (seq === undefined || batch === undefined || inputSize === undefined || hidden <= 0) {
    throw new Error(`GRU "${node.name}" has an incomplete shape.`);
  }
  const dirs = recurrentDirections(node);
  const xValues = x.dataSync();
  const wValues = w.dataSync();
  const rValues = r.dataSync();
  const bValues = b?.dataSync() ?? null;
  const h0Values = initialH?.dataSync() ?? null;
  const lengthValues = sequenceLengths?.dataSync() ?? null;
  const y = new Float32Array(seq * dirs.length * batch * hidden);
  const yh = new Float32Array(dirs.length * batch * hidden);
  const linearBeforeReset = intAttr(node, 'linear_before_reset', 0) !== 0;
  for (let directionIndex = 0; directionIndex < dirs.length; directionIndex++) {
    const direction = dirs[directionIndex]!;
    const wBase = directionIndex * 3 * hidden * inputSize;
    const rBase = directionIndex * 3 * hidden * hidden;
    const bBase = directionIndex * 6 * hidden;
    for (let batchIndex = 0; batchIndex < batch; batchIndex++) {
      const limit = Math.min(seq, lengthValues ? Math.trunc(lengthValues[batchIndex] ?? seq) : seq);
      let h = new Float32Array(hidden);
      for (let index = 0; index < hidden; index++) {
        h[index] = h0Values ? (h0Values[directionIndex * batch * hidden + batchIndex * hidden + index] ?? 0) : 0;
      }
      const timeOrder =
        direction === 'reverse'
          ? Array.from({ length: limit }, (_, index) => limit - 1 - index)
          : Array.from({ length: limit }, (_, index) => index);
      for (const time of timeOrder) {
        const xBase = time * batch * inputSize + batchIndex * inputSize;
        const next = new Float32Array(hidden);
        for (let unit = 0; unit < hidden; unit++) {
          const z = sigmoid(
            dot(wValues, wBase + unit * inputSize, xValues, xBase, inputSize) +
              dot(rValues, rBase + unit * hidden, h, 0, hidden) +
              (bValues ? (bValues[bBase + unit] ?? 0) : 0) +
              (bValues ? (bValues[bBase + 3 * hidden + unit] ?? 0) : 0),
          );
          const reset = sigmoid(
            dot(wValues, wBase + (hidden + unit) * inputSize, xValues, xBase, inputSize) +
              dot(rValues, rBase + (hidden + unit) * hidden, h, 0, hidden) +
              (bValues ? (bValues[bBase + hidden + unit] ?? 0) : 0) +
              (bValues ? (bValues[bBase + 4 * hidden + unit] ?? 0) : 0),
          );
          const hInput =
            dot(wValues, wBase + (2 * hidden + unit) * inputSize, xValues, xBase, inputSize) +
            (bValues ? (bValues[bBase + 2 * hidden + unit] ?? 0) : 0);
          let hRecurrent = 0;
          if (linearBeforeReset) {
            hRecurrent =
              reset *
              (dot(rValues, rBase + (2 * hidden + unit) * hidden, h, 0, hidden) +
                (bValues ? (bValues[bBase + 5 * hidden + unit] ?? 0) : 0));
          } else {
            const resetH = new Float32Array(hidden);
            for (let index = 0; index < hidden; index++) resetH[index] = reset * (h[index] ?? 0);
            hRecurrent =
              dot(rValues, rBase + (2 * hidden + unit) * hidden, resetH, 0, hidden) +
              (bValues ? (bValues[bBase + 5 * hidden + unit] ?? 0) : 0);
          }
          const candidate = Math.tanh(hInput + hRecurrent);
          next[unit] = (1 - z) * candidate + z * (h[unit] ?? 0);
        }
        h = next;
        const outputBase = time * dirs.length * batch * hidden + directionIndex * batch * hidden + batchIndex * hidden;
        y.set(h, outputBase);
      }
      yh.set(h, directionIndex * batch * hidden + batchIndex * hidden);
    }
  }
  return [tf.tensor(y, [seq, dirs.length, batch, hidden]), tf.tensor(yh, [dirs.length, batch, hidden])];
}

function lstm(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const w = requireTensor(inputs, 1, node);
  const r = requireTensor(inputs, 2, node);
  const b = inputs[3] ?? null;
  const sequenceLengths = inputs[4] ?? null;
  const initialH = inputs[5] ?? null;
  const initialC = inputs[6] ?? null;
  const p = inputs[7] ?? null;
  if (x.rank !== 3 || w.rank !== 3 || r.rank !== 3) throw new Error(`LSTM "${node.name}" expects rank-3 X/W/R.`);
  const [seq, batch, inputSize] = x.shape;
  const hidden = intAttr(node, 'hidden_size', 0) || (r.shape[2] ?? 0);
  if (seq === undefined || batch === undefined || inputSize === undefined || hidden <= 0) {
    throw new Error(`LSTM "${node.name}" has an incomplete shape.`);
  }
  const dirs = recurrentDirections(node);
  const xValues = x.dataSync();
  const wValues = w.dataSync();
  const rValues = r.dataSync();
  const bValues = b?.dataSync() ?? null;
  const h0Values = initialH?.dataSync() ?? null;
  const c0Values = initialC?.dataSync() ?? null;
  const pValues = p?.dataSync() ?? null;
  const lengthValues = sequenceLengths?.dataSync() ?? null;
  const y = new Float32Array(seq * dirs.length * batch * hidden);
  const yh = new Float32Array(dirs.length * batch * hidden);
  const yc = new Float32Array(dirs.length * batch * hidden);
  for (let directionIndex = 0; directionIndex < dirs.length; directionIndex++) {
    const direction = dirs[directionIndex]!;
    const wBase = directionIndex * 4 * hidden * inputSize;
    const rBase = directionIndex * 4 * hidden * hidden;
    const bBase = directionIndex * 8 * hidden;
    for (let batchIndex = 0; batchIndex < batch; batchIndex++) {
      const limit = Math.min(seq, lengthValues ? Math.trunc(lengthValues[batchIndex] ?? seq) : seq);
      let h = new Float32Array(hidden);
      let c = new Float32Array(hidden);
      for (let index = 0; index < hidden; index++) {
        h[index] = h0Values ? (h0Values[directionIndex * batch * hidden + batchIndex * hidden + index] ?? 0) : 0;
        c[index] = c0Values ? (c0Values[directionIndex * batch * hidden + batchIndex * hidden + index] ?? 0) : 0;
      }
      const timeOrder =
        direction === 'reverse'
          ? Array.from({ length: limit }, (_, index) => limit - 1 - index)
          : Array.from({ length: limit }, (_, index) => index);
      for (const time of timeOrder) {
        const xBase = time * batch * inputSize + batchIndex * inputSize;
        const nextH = new Float32Array(hidden);
        const nextC = new Float32Array(hidden);
        for (let unit = 0; unit < hidden; unit++) {
          const inputGate = sigmoid(
            dot(wValues, wBase + unit * inputSize, xValues, xBase, inputSize) +
              dot(rValues, rBase + unit * hidden, h, 0, hidden) +
              (bValues ? (bValues[bBase + unit] ?? 0) : 0) +
              (bValues ? (bValues[bBase + 4 * hidden + unit] ?? 0) : 0) +
              (pValues ? (pValues[unit] ?? 0) * (c[unit] ?? 0) : 0),
          );
          const forgetGate = sigmoid(
            dot(wValues, wBase + (2 * hidden + unit) * inputSize, xValues, xBase, inputSize) +
              dot(rValues, rBase + (2 * hidden + unit) * hidden, h, 0, hidden) +
              (bValues ? (bValues[bBase + 2 * hidden + unit] ?? 0) : 0) +
              (bValues ? (bValues[bBase + 6 * hidden + unit] ?? 0) : 0) +
              (pValues ? (pValues[hidden + unit] ?? 0) * (c[unit] ?? 0) : 0),
          );
          const candidate = Math.tanh(
            dot(wValues, wBase + (3 * hidden + unit) * inputSize, xValues, xBase, inputSize) +
              dot(rValues, rBase + (3 * hidden + unit) * hidden, h, 0, hidden) +
              (bValues ? (bValues[bBase + 3 * hidden + unit] ?? 0) : 0) +
              (bValues ? (bValues[bBase + 7 * hidden + unit] ?? 0) : 0),
          );
          const nextCell = forgetGate * (c[unit] ?? 0) + inputGate * candidate;
          // The output gate's peephole term uses the freshly computed C_t, not
          // the previous cell state used by the input and forget gates.
          const outputGate = sigmoid(
            dot(wValues, wBase + (hidden + unit) * inputSize, xValues, xBase, inputSize) +
              dot(rValues, rBase + (hidden + unit) * hidden, h, 0, hidden) +
              (bValues ? (bValues[bBase + hidden + unit] ?? 0) : 0) +
              (bValues ? (bValues[bBase + 5 * hidden + unit] ?? 0) : 0) +
              (pValues ? (pValues[2 * hidden + unit] ?? 0) * nextCell : 0),
          );
          nextC[unit] = nextCell;
          nextH[unit] = outputGate * Math.tanh(nextCell);
        }
        h = nextH;
        c = nextC;
        const outputBase = time * dirs.length * batch * hidden + directionIndex * batch * hidden + batchIndex * hidden;
        y.set(h, outputBase);
      }
      yh.set(h, directionIndex * batch * hidden + batchIndex * hidden);
      yc.set(c, directionIndex * batch * hidden + batchIndex * hidden);
    }
  }
  return [
    tf.tensor(y, [seq, dirs.length, batch, hidden]),
    tf.tensor(yh, [dirs.length, batch, hidden]),
    tf.tensor(yc, [dirs.length, batch, hidden]),
  ];
}

function convTranspose(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] {
  const x = requireTensor(inputs, 0, node);
  const weights = requireTensor(inputs, 1, node);
  const bias = inputs[2] ?? null;
  if (x.rank !== 4 || weights.rank !== 4) throw new Error(`ConvTranspose "${node.name}" expects rank-4 tensors.`);
  const [batch, inChannels, inHeight, inWidth] = x.shape;
  const [filterIn, filterOut, filterHeight, filterWidth] = weights.shape;
  if (
    batch === undefined ||
    inChannels === undefined ||
    inHeight === undefined ||
    inWidth === undefined ||
    filterIn === undefined ||
    filterOut === undefined ||
    filterHeight === undefined ||
    filterWidth === undefined
  ) {
    throw new Error(`ConvTranspose "${node.name}" has an incomplete shape.`);
  }
  const strides = intsAttr(node, 'strides', [1, 1]);
  const dilations = intsAttr(node, 'dilations', [1, 1]);
  const outputPadding = intsAttr(node, 'output_padding', [0, 0]);
  const pads = intsAttr(node, 'pads', [0, 0, 0, 0]);
  const group = intAttr(node, 'group', 1);
  // ONNX ConvTranspose W is [C_in, C_out/group, kH, kW]: the first dimension is
  // the full input channel count, split into `group` contiguous slices.
  if (inChannels !== filterIn) throw new Error(`ConvTranspose "${node.name}" input channels do not match the filter.`);
  if (group <= 0 || inChannels % group !== 0)
    throw new Error(`ConvTranspose "${node.name}" cannot split ${inChannels} channels into ${group} groups.`);
  const outChannels = filterOut * group;
  const strideHeight = strides[0] ?? 1;
  const strideWidth = strides[1] ?? 1;
  const dilationHeight = dilations[0] ?? 1;
  const dilationWidth = dilations[1] ?? 1;
  if (dilationHeight !== 1 || dilationWidth !== 1)
    throw new Error(`ConvTranspose "${node.name}" does not support dilation yet.`);
  const rawHeight = (inHeight - 1) * strideHeight + (filterHeight - 1) * dilationHeight + 1;
  const rawWidth = (inWidth - 1) * strideWidth + (filterWidth - 1) * dilationWidth + 1;
  const croppedHeight = rawHeight - (pads[0] ?? 0) - (pads[2] ?? 0);
  const croppedWidth = rawWidth - (pads[1] ?? 0) - (pads[3] ?? 0);
  const outHeight = croppedHeight + (outputPadding[0] ?? 0);
  const outWidth = croppedWidth + (outputPadding[1] ?? 0);
  if (croppedHeight <= 0 || croppedWidth <= 0 || outHeight <= 0 || outWidth <= 0)
    throw new Error(`ConvTranspose "${node.name}" produced an empty output.`);
  const nhwc = tf.transpose(x, [0, 2, 3, 1]) as tf.Tensor4D;
  const filters = tf.transpose(weights, [2, 3, 1, 0]) as tf.Tensor4D;
  let output: tf.Tensor4D;
  if (group <= 1) {
    output = tf.conv2dTranspose(
      nhwc,
      filters,
      [batch, rawHeight, rawWidth, outChannels],
      [strideHeight, strideWidth],
      'valid',
    ) as tf.Tensor4D;
  } else {
    const inputParts = tf.split(nhwc, group, 3);
    const filterParts = tf.split(filters, group, 3);
    const parts = inputParts.map(
      (part, index) =>
        tf.conv2dTranspose(
          part as tf.Tensor4D,
          filterParts[index] as tf.Tensor4D,
          [batch, rawHeight, rawWidth, filterOut],
          [strideHeight, strideWidth],
          'valid',
        ) as tf.Tensor4D,
    );
    output = tf.concat(parts, 3) as tf.Tensor4D;
  }
  let cropped = output;
  if ((pads[0] ?? 0) !== 0 || (pads[1] ?? 0) !== 0 || (pads[2] ?? 0) !== 0 || (pads[3] ?? 0) !== 0) {
    // The convolution above produced the un-padded geometry, so crop once.
    cropped = tf.slice(
      output,
      [0, pads[0] ?? 0, pads[1] ?? 0, 0],
      [batch, croppedHeight, croppedWidth, outChannels],
    ) as tf.Tensor4D;
  }
  if ((outputPadding[0] ?? 0) !== 0 || (outputPadding[1] ?? 0) !== 0) {
    cropped = tf.pad(cropped, [
      [0, 0],
      [0, outputPadding[0] ?? 0],
      [0, outputPadding[1] ?? 0],
      [0, 0],
    ]) as tf.Tensor4D;
  }
  output = cropped;
  if (bias) {
    output = tf.add(output, bias.reshape([1, 1, 1, outChannels])) as tf.Tensor4D;
  }
  return [tf.transpose(output, [0, 3, 1, 2])];
}

/**
 * Execute an operator outside the YOLO hot path. Returning null means this
 * module does not own the operator, so the caller raises the usual error.
 */
export function executeExtraNode(node: EngineNode, inputs: readonly (tf.Tensor | null)[]): tf.Tensor[] | null {
  switch (node.opType) {
    case 'ConvTranspose':
      return convTranspose(node, inputs);
    case 'Relu':
      return unary(node, inputs, (x) => tf.relu(x));
    case 'LeakyRelu':
      return unary(node, inputs, (x) => tf.leakyRelu(x, floatAttr(node, 'alpha', 0.01)));
    case 'Elu': {
      const alpha = floatAttr(node, 'alpha', 1);
      return unary(node, inputs, (x) => tf.where(tf.greater(x, 0), x, tf.mul(tf.sub(tf.exp(x), 1), alpha)));
    }
    case 'HardSigmoid': {
      const alpha = floatAttr(node, 'alpha', 0.2);
      const beta = floatAttr(node, 'beta', 0.5);
      return unary(node, inputs, (x) => tf.clipByValue(tf.add(tf.mul(x, alpha), beta), 0, 1));
    }
    case 'HardSwish':
      return unary(node, inputs, (x) => tf.mul(x, tf.clipByValue(tf.add(tf.mul(x, 1 / 6), 0.5), 0, 1)));
    case 'Swish':
      return unary(node, inputs, (x) => tf.mul(x, tf.sigmoid(tf.mul(x, floatAttr(node, 'alpha', 1)))));
    case 'Tanh':
      return unary(node, inputs, (x) => tf.tanh(x));
    case 'Exp':
      return unary(node, inputs, (x) => tf.exp(x));
    case 'Log':
      return unary(node, inputs, (x) => tf.log(x));
    case 'Sqrt':
      return unary(node, inputs, (x) => tf.sqrt(x));
    case 'Neg':
      return unary(node, inputs, (x) => tf.neg(x));
    case 'Clip':
      return clip(node, inputs);
    case 'PRelu':
      return prelu(node, inputs);
    case 'Equal':
      return binary(node, inputs, (a, b) => tf.equal(a, b));
    case 'Greater':
      return binary(node, inputs, (a, b) => tf.greater(a, b));
    case 'GreaterOrEqual':
      return binary(node, inputs, (a, b) => tf.greaterEqual(a, b));
    case 'Less':
      return binary(node, inputs, (a, b) => tf.less(a, b));
    case 'LessOrEqual':
      return binary(node, inputs, (a, b) => tf.lessEqual(a, b));
    case 'Pow':
      return binary(node, inputs, (a, b) => tf.pow(a, b));
    case 'Gemm':
      return gemm(node, inputs);
    case 'AveragePool':
      return averagePool(node, inputs);
    case 'GlobalAveragePool':
      return globalAveragePool(node, inputs);
    case 'DepthToSpace':
      return depthToSpace(node, inputs);
    case 'SpaceToDepth':
      return spaceToDepth(node, inputs);
    case 'Gather':
      return gather(node, inputs);
    case 'ScatterND':
      return scatterNd(node, inputs);
    case 'ReverseSequence':
      return reverseSequence(node, inputs);
    case 'ReduceL1':
      return reduce(node, inputs, 'l1');
    case 'ReduceL2':
      return reduce(node, inputs, 'l2');
    case 'ReduceLogSum':
      return reduce(node, inputs, 'logsum');
    case 'ReduceLogSumExp':
      return reduce(node, inputs, 'logsumexp');
    case 'ReduceMin':
      return reduce(node, inputs, 'min');
    case 'ReduceProd':
      return reduce(node, inputs, 'prod');
    case 'ReduceSumSquare':
      return reduce(node, inputs, 'sumsquare');
    case 'GRU':
      return gru(node, inputs);
    case 'LSTM':
      return lstm(node, inputs);
    case 'Abs':
      return unary(node, inputs, (x) => tf.abs(x));
    case 'Ceil':
      return unary(node, inputs, (x) => tf.ceil(x));
    case 'Floor':
      return unary(node, inputs, (x) => tf.floor(x));
    case 'Round':
      return unary(node, inputs, (x) => tf.round(x));
    case 'Sign':
      return unary(node, inputs, (x) => tf.sign(x));
    case 'Reciprocal':
      return unary(node, inputs, (x) => tf.div(1, x));
    case 'Erf':
      return unary(node, inputs, (x) => tf.erf(x));
    case 'Sin':
      return unary(node, inputs, (x) => tf.sin(x));
    case 'Cos':
      return unary(node, inputs, (x) => tf.cos(x));
    case 'Tan':
      return unary(node, inputs, (x) => tf.tan(x));
    case 'Asin':
      return unary(node, inputs, (x) => tf.asin(x));
    case 'Acos':
      return unary(node, inputs, (x) => tf.acos(x));
    case 'Atan':
      return unary(node, inputs, (x) => tf.atan(x));
    case 'Sinh':
      return unary(node, inputs, (x) => tf.sinh(x));
    case 'Cosh':
      return unary(node, inputs, (x) => tf.cosh(x));
    case 'Asinh':
      return unary(node, inputs, (x) => tf.asinh(x));
    case 'Acosh':
      return unary(node, inputs, (x) => tf.acosh(x));
    case 'Atanh':
      return unary(node, inputs, (x) => tf.atanh(x));
    case 'Softplus':
      return unary(node, inputs, (x) => tf.softplus(x));
    case 'Softsign':
      return unary(node, inputs, (x) => tf.div(x, tf.add(1, tf.abs(x))));
    case 'Mish':
      return unary(node, inputs, (x) => tf.mul(x, tf.tanh(tf.softplus(x))));
    case 'Selu':
      return unary(node, inputs, (x) => {
        const alpha = floatAttr(node, 'alpha', 1.6732632423543772);
        const gamma = floatAttr(node, 'gamma', 1.0507009873554805);
        return tf.mul(gamma, tf.where(tf.greater(x, 0), x, tf.mul(alpha, tf.sub(tf.exp(x), 1))));
      });
    case 'Celu':
      return unary(node, inputs, (x) => {
        const alpha = floatAttr(node, 'alpha', 1);
        return tf.add(tf.maximum(x, 0), tf.minimum(0, tf.mul(alpha, tf.sub(tf.exp(tf.div(x, alpha)), 1))));
      });
    case 'ThresholdedRelu':
      return unary(node, inputs, (x) => tf.where(tf.greater(x, floatAttr(node, 'alpha', 1)), x, tf.zerosLike(x)));
    case 'LogSoftmax': {
      return [tf.logSoftmax(requireTensor(inputs, 0, node), intAttr(node, 'axis', -1))];
    }
    case 'Max':
    case 'Min':
    case 'Sum':
    case 'Mean': {
      const tensors = inputs.filter((input): input is tf.Tensor => input !== null);
      if (tensors.length === 0) throw new Error(`${node.opType} "${node.name}" has no inputs.`);
      const combine = node.opType === 'Max' ? tf.maximum : node.opType === 'Min' ? tf.minimum : tf.add;
      const result = tensors.slice(1).reduce((left, right) => combine(left, right), tensors[0]!);
      return [node.opType === 'Mean' ? tf.div(result, tensors.length) : result];
    }
    case 'And':
      return binary(node, inputs, (a, b) => tf.logicalAnd(tf.cast(a, 'bool'), tf.cast(b, 'bool')));
    case 'Or':
      return binary(node, inputs, (a, b) => tf.logicalOr(tf.cast(a, 'bool'), tf.cast(b, 'bool')));
    case 'Xor':
      return binary(node, inputs, (a, b) => tf.logicalXor(tf.cast(a, 'bool'), tf.cast(b, 'bool')));
    case 'Not':
      return unary(node, inputs, (x) => tf.logicalNot(tf.cast(x, 'bool')));
    case 'IsNaN':
      return unary(node, inputs, (x) => tf.isNaN(x));
    case 'IsInf':
      return unary(node, inputs, (x) => tf.isInf(x));
    case 'Where': {
      const condition = tf.cast(requireTensor(inputs, 0, node), 'bool');
      return [tf.where(condition, requireTensor(inputs, 1, node), requireTensor(inputs, 2, node))];
    }
    case 'Tile': {
      const x = requireTensor(inputs, 0, node);
      const repeats = Array.from(requireTensor(inputs, 1, node).dataSync(), Number).map((value) => Math.trunc(value));
      return [tf.tile(x, repeats)];
    }
    case 'Shape':
      return [tf.tensor(requireTensor(inputs, 0, node).shape, [requireTensor(inputs, 0, node).rank], 'int32')];
    case 'Size':
      return [tf.scalar(requireTensor(inputs, 0, node).size, 'int32')];
    case 'Range': {
      const start = Number(requireTensor(inputs, 0, node).dataSync()[0] ?? 0);
      const limit = Number(requireTensor(inputs, 1, node).dataSync()[0] ?? 0);
      const delta = Number(requireTensor(inputs, 2, node).dataSync()[0] ?? 1);
      return [tf.range(start, limit, delta)];
    }
    case 'ConstantOfShape': {
      const shape = Array.from(requireTensor(inputs, 0, node).dataSync(), Number).map((value) => Math.trunc(value));
      const value = node.attrs.value;
      const fill = typeof value === 'number' ? value : 0;
      return [tf.fill(shape.length > 0 ? shape : [0], fill)];
    }
    case 'GatherND': {
      const data = requireTensor(inputs, 0, node);
      const indices = tf.cast(requireTensor(inputs, 1, node), 'int32');
      return [tf.gatherND(data, indices)];
    }
    case 'OneHot': {
      const indices = tf.cast(requireTensor(inputs, 0, node), 'int32');
      const depth = Number(requireTensor(inputs, 1, node).dataSync()[0] ?? 0);
      const values = requireTensor(inputs, 2, node);
      return [tf.oneHot(indices, depth, values.dataSync()[0] ?? 1, values.dataSync()[1] ?? 0)];
    }
    case 'NonZero': {
      const x = requireTensor(inputs, 0, node);
      const flat = Array.from(x.dataSync(), Number);
      const shape = x.shape;
      const coords: number[][] = Array.from({ length: shape.length }, () => []);
      for (let flatIndex = 0; flatIndex < flat.length; flatIndex++) {
        if (!flat[flatIndex]) continue;
        let rest = flatIndex;
        const coord = new Array<number>(shape.length).fill(0);
        for (let d = shape.length - 1; d >= 0; d--) {
          const size = shape[d] ?? 1;
          coord[d] = rest % size;
          rest = Math.floor(rest / size);
        }
        for (let d = 0; d < shape.length; d++) coords[d]!.push(coord[d]!);
      }
      return [tf.tensor2d(coords, [shape.length, coords[0]?.length ?? 0], 'int32')];
    }
    default:
      return null;
  }
}
