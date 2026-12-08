import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { executeNode } from './ops';
import type { EngineNode } from './types';

function node(opType: string, attrs: EngineNode['attrs'] = {}, outputs = 1): EngineNode {
  return {
    opType,
    name: `test-${opType}`,
    inputs: [],
    outputs: Array.from({ length: outputs }, (_, index) => `out${index}`),
    attrs,
  };
}

function values(tensor: tf.Tensor): number[] {
  return Array.from(tensor.dataSync());
}

describe('engine ops', () => {
  it('runs a padded stride-2 convolution in NCHW', () => {
    const input = tf.tensor4d(
      Array.from({ length: 25 }, (_, index) => index),
      [1, 1, 5, 5],
    );
    const filter = tf.ones([1, 1, 3, 3]);
    const bias = tf.zeros([1]);
    const output = executeNode(
      {
        ...node('Conv'),
        inputs: ['x', 'w', 'b'],
        attrs: { pads: [1, 1, 1, 1], strides: [2, 2], dilations: [1, 1], group: 1 },
      },
      [input, filter, bias],
    )[0]!;
    expect(output.shape).toEqual([1, 1, 3, 3]);
    expect(values(output)).toEqual([12, 27, 24, 63, 108, 81, 72, 117, 84]);
  });

  it('runs maxpool with explicit NCHW pads', () => {
    const input = tf.tensor4d([1, 2, 3, 4], [1, 1, 2, 2]);
    const output = executeNode(
      {
        ...node('MaxPool'),
        inputs: ['x'],
        attrs: { kernel_shape: [2, 2], pads: [1, 1, 1, 1], strides: [1, 1], dilations: [1, 1] },
      },
      [input],
    )[0]!;
    expect(output.shape).toEqual([1, 1, 3, 3]);
    expect(values(output)).toEqual([1, 2, 2, 3, 4, 4, 3, 4, 4]);
  });

  it('repeats nearest upsampling 2x', () => {
    const input = tf.tensor4d([1, 2, 3, 4], [1, 1, 2, 2]);
    const output = executeNode(
      {
        ...node('Resize'),
        inputs: ['x', '', 'scales'],
        attrs: { mode: 'nearest', coordinate_transformation_mode: 'asymmetric', nearest_mode: 'floor' },
      },
      [input, null, tf.tensor1d([1, 1, 2, 2])],
    )[0]!;
    expect(output.shape).toEqual([1, 1, 4, 4]);
    expect(values(output)).toEqual([1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]);
  });

  it('slices with negative starts and clamps ends', () => {
    const input = tf.tensor2d([1, 2, 3, 4, 5, 6], [2, 3]);
    const output = executeNode({ ...node('Slice'), inputs: ['x', 'starts', 'ends', 'axes', 'steps'] }, [
      input,
      tf.tensor1d([-1], 'int32'),
      tf.tensor1d([99], 'int32'),
      tf.tensor1d([0], 'int32'),
      tf.tensor1d([1], 'int32'),
    ])[0]!;
    expect(output.shape).toEqual([1, 3]);
    expect(values(output)).toEqual([4, 5, 6]);
  });

  it('concatenates and splits on an arbitrary axis', () => {
    const left = tf.ones([1, 1, 2, 2]);
    const right = tf.zeros([1, 1, 2, 2]);
    const joined = executeNode({ ...node('Concat'), inputs: ['l', 'r'], attrs: { axis: 1 } }, [left, right])[0]!;
    expect(joined.shape).toEqual([1, 2, 2, 2]);
    const splitNode = { ...node('Split', { axis: 1 }, 2), inputs: ['joined', 'sizes'] };
    const pieces = executeNode(splitNode, [joined, tf.tensor1d([1, 1], 'int32')]);
    expect(pieces).toHaveLength(2);
    expect(values(pieces[0]!)).toEqual(values(left));
    expect(values(pieces[1]!)).toEqual(values(right));
  });

  it('softmaxes a non-last axis', () => {
    const input = tf.tensor2d([1, 2, 3, 4], [2, 2]);
    const output = executeNode({ ...node('Softmax'), inputs: ['x'], attrs: { axis: 0 } }, [input])[0]!;
    const data = values(output);
    expect(data[0]! + data[2]!).toBeCloseTo(1, 6);
    expect(data[1]! + data[3]!).toBeCloseTo(1, 6);
    // Reference values: column 0 and column 1 are independent softmaxes.
    const e = Math.exp(1);
    const e3 = Math.exp(3);
    expect(data[0]!).toBeCloseTo(e / (e + e3), 6);
    expect(data[2]!).toBeCloseTo(e3 / (e + e3), 6);
  });

  it('resolves multiple negative Unsqueeze axes against the output rank', () => {
    const input = tf.tensor2d([1, 2, 3, 4, 5, 6], [2, 3]);
    const output = executeNode({ ...node('Unsqueeze'), inputs: ['x', 'axes'] }, [
      input,
      tf.tensor1d([-1, -2], 'int32'),
    ])[0]!;
    expect(output.shape).toEqual([2, 3, 1, 1]);
  });

  it('resolves multiple negative Squeeze axes against the input rank', () => {
    const input = tf.zeros([2, 3, 1, 1]);
    const output = executeNode({ ...node('Squeeze'), inputs: ['x', 'axes'] }, [
      input,
      tf.tensor1d([-1, -2], 'int32'),
    ])[0]!;
    expect(output.shape).toEqual([2, 3]);
  });

  it('reads Pad pads from the opset-11 input and keeps a float fill', () => {
    const output = executeNode({ ...node('Pad'), inputs: ['x', 'pads', 'value'] }, [
      tf.tensor2d([[1]], [1, 1]),
      tf.tensor1d([0, 0, 1, 1], 'int32'),
      tf.scalar(0.5),
    ])[0]!;
    expect(output.shape).toEqual([2, 2]);
    expect(values(output)).toEqual([1, 0.5, 0.5, 0.5]);
  });

  it('normalizes a negative Slice axis', () => {
    const output = executeNode({ ...node('Slice'), inputs: ['x', 'starts', 'ends', 'axes', 'steps'] }, [
      tf.tensor2d([1, 2, 3, 4, 5, 6], [2, 3]),
      tf.tensor1d([-1], 'int32'),
      tf.tensor1d([3], 'int32'),
      tf.tensor1d([-1], 'int32'),
      tf.tensor1d([1], 'int32'),
    ])[0]!;
    expect(output.shape).toEqual([2, 1]);
    expect(values(output)).toEqual([3, 6]);
  });
});
