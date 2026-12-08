import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { executeNode } from './ops';
import type { EngineAttrValue, EngineNode } from './types';

function node(opType: string, attrs: Record<string, EngineAttrValue> = {}, outputs = 1): EngineNode {
  return {
    opType,
    name: `${opType}_test`,
    inputs: Array.from({ length: 8 }, (_, index) => `in${index}`),
    outputs: Array.from({ length: outputs }, (_, index) => `out${index}`),
    attrs,
  };
}

function run(opType: string, tensors: tf.Tensor[], attrs: Record<string, EngineAttrValue> = {}): tf.Tensor[] {
  return tf.tidy(() => executeNode(node(opType, attrs), tensors));
}

function values(tensor: tf.Tensor): number[] {
  return Array.from(tensor.dataSync(), Number);
}

describe('ESP-DL opset-18 extra operator coverage', () => {
  it('covers activations and unary operators', () => {
    const input = tf.tensor([-1, 0, 1]);
    expect(values(run('Relu', [input])[0]!)).toEqual([0, 0, 1]);
    expect(values(run('LeakyRelu', [input], { alpha: 0.1 })[0]!).map((value) => Number(value.toFixed(5)))).toEqual([
      -0.1, 0, 1,
    ]);
    expect(values(run('Elu', [input])[0]!).map((value) => Number(value.toFixed(5)))).toEqual([-0.63212, 0, 1]);
    expect(values(run('HardSigmoid', [input])[0]!).map((value) => Number(value.toFixed(5)))).toEqual([0.3, 0.5, 0.7]);
    expect(values(run('HardSwish', [input])[0]!).map((value) => Number(value.toFixed(5)))).toEqual([
      -0.33333, 0, 0.66667,
    ]);
    expect(values(run('Swish', [input])[0]!)).toHaveLength(3);
    expect(values(run('Tanh', [input])[0]!)).toHaveLength(3);
    expect(values(run('Exp', [input])[0]!)).toHaveLength(3);
    expect(values(run('Log', [tf.tensor([1, Math.E])])[0]!).map((value) => Number(value.toFixed(5)))).toEqual([0, 1]);
    expect(values(run('Sqrt', [tf.tensor([1, 4])])[0]!)).toEqual([1, 2]);
    expect(values(run('Neg', [input])[0]!).map((value) => Number(value.toFixed(5)))).toEqual([1, 0, -1]);
    expect(values(run('Clip', [input], { min: -0.5, max: 0.5 })[0]!)).toEqual([-0.5, 0, 0.5]);
    expect(values(run('PRelu', [input, tf.tensor([0.25])], {})[0]!)).toEqual([-0.25, 0, 1]);
    const channelPrelu = run('PRelu', [tf.tensor4d([-1, 2], [1, 2, 1, 1]), tf.tensor([0.5, 0.25])])[0]!;
    expect(values(channelPrelu)).toEqual([-0.5, 2]);
  });

  it('covers comparisons, Pow and Gemm', () => {
    const a = tf.tensor([1, 2, 3]);
    const b = tf.tensor([2, 2, 2]);
    expect(values(run('Equal', [a, b])[0]!)).toEqual([0, 1, 0]);
    expect(values(run('Greater', [a, b])[0]!)).toEqual([0, 0, 1]);
    expect(values(run('GreaterOrEqual', [a, b])[0]!)).toEqual([0, 1, 1]);
    expect(values(run('Less', [a, b])[0]!)).toEqual([1, 0, 0]);
    expect(values(run('LessOrEqual', [a, b])[0]!)).toEqual([1, 1, 0]);
    expect(values(run('Pow', [tf.tensor([2, 3]), tf.tensor([3, 2])])[0]!)).toEqual([8, 9]);
    const gemm = run('Gemm', [tf.tensor2d([[1, 2]]), tf.tensor2d([[3], [4]]), tf.tensor2d([[1]])], {
      alpha: 2,
      beta: 3,
    })[0]!;
    expect(values(gemm)).toEqual([25]);
    const transposed = run('Gemm', [tf.tensor2d([[1], [2]]), tf.tensor2d([[3, 4]]), tf.tensor2d([[0]])], {
      transA: 1,
      transB: 1,
    })[0]!;
    expect(values(transposed)).toEqual([11]);
  });

  it('covers pooling, layout transforms and Gather', () => {
    const pooled = run('AveragePool', [tf.tensor4d([1, 2, 3, 4], [1, 1, 2, 2])], {
      kernel_shape: [2, 2],
      strides: [2, 2],
    })[0]!;
    expect(values(pooled)).toEqual([2.5]);
    expect(values(run('GlobalAveragePool', [tf.tensor4d([1, 2, 3, 4], [1, 1, 2, 2])])[0]!)).toEqual([2.5]);

    const source = tf.tensor4d([1, 2, 3, 4], [1, 4, 1, 1]);
    const depth = run('DepthToSpace', [source], { blocksize: 2, mode: 'DCR' })[0]!;
    expect(depth.shape).toEqual([1, 1, 2, 2]);
    const space = run('SpaceToDepth', [depth], { blocksize: 2 })[0]!;
    expect(values(space)).toEqual([1, 2, 3, 4]);

    expect(values(run('Gather', [tf.tensor([10, 20, 30]), tf.tensor([2, 0])], { axis: 0 })[0]!)).toEqual([30, 10]);
  });

  it('covers ScatterND and ReverseSequence', () => {
    const scattered = run('ScatterND', [tf.zeros([3]), tf.tensor2d([[0], [2]], [2, 1]), tf.tensor([1, 3])], {
      reduction: 'add',
    })[0]!;
    expect(values(scattered)).toEqual([1, 0, 3]);
    const reversed = run('ReverseSequence', [
      tf.tensor2d([
        [1, 2, 3],
        [4, 5, 6],
      ]),
      tf.tensor([2, 3]),
    ])[0]!;
    expect(values(reversed)).toEqual([2, 1, 3, 6, 5, 4]);
    const maxScatter = run('ScatterND', [tf.zeros([2]), tf.tensor2d([[0], [0]], [2, 1]), tf.tensor([2, 5])], {
      reduction: 'max',
    })[0]!;
    expect(values(maxScatter)).toEqual([5, 0]);
    const mulScatter = run('ScatterND', [tf.ones([2]), tf.tensor2d([[1]], [1, 1]), tf.tensor([3])], {
      reduction: 'mul',
    })[0]!;
    expect(values(mulScatter)).toEqual([1, 3]);
  });

  it('covers every reduction', () => {
    const input = tf.tensor([1, -2, 3]);
    expect(values(run('ReduceL1', [input])[0]!)).toEqual([6]);
    expect(values(run('ReduceL2', [input])[0]!)[0]).toBeCloseTo(Math.sqrt(14), 5);
    expect(values(run('ReduceMin', [input])[0]!)).toEqual([-2]);
    expect(values(run('ReduceProd', [input])[0]!)).toEqual([-6]);
    expect(values(run('ReduceSumSquare', [input])[0]!)).toEqual([14]);
    expect(values(run('ReduceLogSumExp', [tf.tensor([0, 0])])[0]!)[0]).toBeCloseTo(Math.log(2), 5);
    expect(values(run('ReduceLogSum', [tf.tensor([1, 3])])[0]!)[0]).toBeCloseTo(Math.log(4), 5);
  });

  it('reads reduction axes from the input tensor as well as the attribute', () => {
    const input = tf.tensor2d(
      [
        [1, 2],
        [3, 4],
      ],
      [2, 2],
    );
    // Opset 18 moved `axes` to an optional second input.
    expect(values(run('ReduceMean', [input, tf.tensor([0])], { keepdims: 0 })[0]!)).toEqual([2, 3]);
    expect(values(run('ReduceSum', [input, tf.tensor([1])], { keepdims: 0 })[0]!)).toEqual([3, 7]);
    expect(values(run('ReduceMax', [input, tf.tensor([1])], { keepdims: 0 })[0]!)).toEqual([2, 4]);
    // A negative axis still addresses the same dimension.
    expect(values(run('ReduceSum', [input, tf.tensor([-1])], { keepdims: 0 })[0]!)).toEqual([3, 7]);
  });

  it('does not overflow a max-shifted log-sum-exp', () => {
    const result = values(run('ReduceLogSumExp', [tf.tensor([1000, 1000])])[0]!)[0]!;
    expect(Number.isFinite(result)).toBe(true);
    expect(result).toBeCloseTo(1000 + Math.log(2), 3);
  });

  it('honours MaxPool ceil_mode by keeping the trailing window', () => {
    const input = tf.ones([1, 1, 3, 3]) as tf.Tensor4D;
    const valid = run('MaxPool', [input], { kernel_shape: [2, 2], strides: [2, 2] })[0]!;
    expect(valid.shape).toEqual([1, 1, 1, 1]);
    const ceiled = run('MaxPool', [input], { kernel_shape: [2, 2], strides: [2, 2], ceil_mode: 1 })[0]!;
    expect(ceiled.shape).toEqual([1, 1, 2, 2]);
    expect(values(ceiled)).toEqual([1, 1, 1, 1]);
  });

  it('excludes padded cells from AveragePool when count_include_pad is 0', () => {
    const input = tf.tensor4d([1, 2, 3, 4], [1, 1, 2, 2]);
    const excluded = run('AveragePool', [input], {
      kernel_shape: [2, 2],
      strides: [1, 1],
      pads: [1, 1, 1, 1],
      count_include_pad: 0,
    })[0]!;
    expect(excluded.shape).toEqual([1, 1, 3, 3]);
    // The corner window holds exactly one input cell, so its mean is that cell;
    // the centre window covers all four. A mask built from the padded tensor
    // would count the zero border as data and return smaller means.
    expect(values(excluded)).toEqual([1, 1.5, 2, 2, 2.5, 3, 3, 3.5, 4]);

    const included = run('AveragePool', [input], {
      kernel_shape: [2, 2],
      strides: [1, 1],
      pads: [1, 1, 1, 1],
      count_include_pad: 1,
    })[0]!;
    expect(values(included)[0]).toBeCloseTo(0.25, 5);
  });

  it('keeps the data dtype through ScatterND and fills ConstantOfShape with its value', () => {
    const ints = tf.tensor([1, 2, 3], [3], 'int32');
    const scattered = run('ScatterND', [ints, tf.tensor2d([[1]], [1, 1]), tf.tensor([7], [1], 'int32')])[0]!;
    expect(scattered.dtype).toBe('int32');
    expect(values(scattered)).toEqual([1, 7, 3]);

    const filled = run('ConstantOfShape', [tf.tensor([2, 2], [2], 'int32')], { value: 0.5 })[0]!;
    expect(filled.shape).toEqual([2, 2]);
    expect(values(filled)).toEqual([0.5, 0.5, 0.5, 0.5]);
  });

  it('covers GRU and LSTM forward passes', () => {
    const x = tf.tensor3d([[[0.5]]], [1, 1, 1]);
    const gruW = tf.tensor3d([0, 0, 1], [1, 3, 1]);
    const gruR = tf.zeros([1, 3, 1]);
    const gruB = tf.tensor([-10, 0, 0, 0, 0, 0]);
    const [gruY, gruH] = run('GRU', [x, gruW, gruR, gruB], { hidden_size: 1 });
    expect(values(gruY!)[0]).toBeCloseTo(Math.tanh(0.5), 4);
    expect(values(gruH!)[0]).toBeCloseTo(Math.tanh(0.5), 4);

    const lstmW = tf.tensor3d([1, 1, 0, 1], [1, 4, 1]);
    const lstmR = tf.zeros([1, 4, 1]);
    const lstmB = tf.tensor([10, 10, 0, 0, 0, 0, 0, 0]);
    const [lstmY, lstmH] = run('LSTM', [x, lstmW, lstmR, lstmB], { hidden_size: 1 });
    const expected = Math.tanh(Math.tanh(0.5));
    expect(values(lstmY!)[0]).toBeCloseTo(expected, 4);
    expect(values(lstmH!)[0]).toBeCloseTo(expected, 4);
  });

  it('covers the remaining unary operators with reference values', () => {
    const round5 = (input: number[]) => input.map((value) => Number(value.toFixed(5)));
    const ln2 = Number(Math.LN2.toFixed(5));
    expect(values(run('Abs', [tf.tensor([-2, 3])])[0]!)).toEqual([2, 3]);
    expect(values(run('Ceil', [tf.tensor([1.2, -1.2])])[0]!)).toEqual([2, -1]);
    expect(values(run('Floor', [tf.tensor([1.2, -1.2])])[0]!)).toEqual([1, -2]);
    expect(values(run('Round', [tf.tensor([1.4, 1.6])])[0]!)).toEqual([1, 2]);
    expect(values(run('Sign', [tf.tensor([-3, 0, 3])])[0]!)).toEqual([-1, 0, 1]);
    expect(values(run('Reciprocal', [tf.tensor([1, 4])])[0]!)).toEqual([1, 0.25]);
    expect(round5(values(run('Erf', [tf.tensor([0, 1])])[0]!))).toEqual([0, 0.8427]);
    expect(round5(values(run('Sin', [tf.tensor([0, Math.PI / 2])])[0]!))).toEqual([0, 1]);
    expect(round5(values(run('Cos', [tf.tensor([0, Math.PI])])[0]!))).toEqual([1, -1]);
    expect(round5(values(run('Tan', [tf.tensor([0, Math.PI / 4])])[0]!))).toEqual([0, 1]);
    expect(round5(values(run('Asin', [tf.tensor([0, 1])])[0]!))).toEqual([0, 1.5708]);
    expect(round5(values(run('Acos', [tf.tensor([1, 0])])[0]!))).toEqual([0, 1.5708]);
    expect(round5(values(run('Atan', [tf.tensor([0, 1])])[0]!))).toEqual([0, 0.7854]);
    expect(round5(values(run('Sinh', [tf.tensor([0, 1])])[0]!))).toEqual([0, 1.1752]);
    expect(round5(values(run('Cosh', [tf.tensor([0, 1])])[0]!))).toEqual([1, 1.54308]);
    expect(round5(values(run('Asinh', [tf.tensor([0, 1])])[0]!))).toEqual([0, 0.88137]);
    expect(round5(values(run('Acosh', [tf.tensor([1, Math.E])])[0]!))).toEqual([0, 1.65745]);
    expect(round5(values(run('Atanh', [tf.tensor([0, 0.5])])[0]!))).toEqual([0, 0.54931]);
    expect(round5(values(run('Softplus', [tf.tensor([0, 1])])[0]!))).toEqual([ln2, 1.31326]);
    expect(round5(values(run('Softsign', [tf.tensor([-1, 0, 3])])[0]!))).toEqual([-0.5, 0, 0.75]);
    expect(round5(values(run('Mish', [tf.tensor([0, 1])])[0]!))).toEqual([0, 0.8651]);
    expect(round5(values(run('Selu', [tf.tensor([0, 1])])[0]!))).toEqual([0, 1.0507]);
    expect(round5(values(run('Celu', [tf.tensor([0, 1])])[0]!))).toEqual([0, 1]);
    expect(values(run('ThresholdedRelu', [tf.tensor([0.5, 2])], { alpha: 1 })[0]!)).toEqual([0, 2]);
    expect(round5(values(run('LogSoftmax', [tf.tensor2d([[0, 0]])])[0]!))).toEqual([-ln2, -ln2]);
  });

  it('covers variadic reductions, logical operators and Where', () => {
    const a = tf.tensor([1, 5]);
    const b = tf.tensor([3, 2]);
    expect(values(run('Max', [a, b])[0]!)).toEqual([3, 5]);
    expect(values(run('Min', [a, b])[0]!)).toEqual([1, 2]);
    expect(values(run('Sum', [a, b])[0]!)).toEqual([4, 7]);
    expect(values(run('Mean', [a, b])[0]!)).toEqual([2, 3.5]);

    const ones = tf.tensor([1, 0]);
    const same = tf.tensor([1, 0]);
    expect(values(run('And', [ones, same])[0]!)).toEqual([1, 0]);
    expect(values(run('Or', [ones, same])[0]!)).toEqual([1, 0]);
    expect(values(run('Xor', [ones, same])[0]!)).toEqual([0, 0]);
    expect(values(run('Not', [ones])[0]!)).toEqual([0, 1]);
    expect(values(run('IsNaN', [tf.tensor([Number.NaN, 1])])[0]!)).toEqual([1, 0]);
    expect(values(run('IsInf', [tf.tensor([Number.POSITIVE_INFINITY, 1])])[0]!)).toEqual([1, 0]);

    const chosen = run('Where', [tf.tensor([1, 0]), tf.tensor([10, 20]), tf.tensor([30, 40])])[0]!;
    expect(values(chosen)).toEqual([10, 40]);
  });

  it('covers the remaining shape, indexing and transposed-convolution operators', () => {
    const tiled = run('Tile', [tf.tensor2d([[1, 2]]), tf.tensor([2, 1], [2], 'int32')])[0]!;
    expect(values(tiled)).toEqual([1, 2, 1, 2]);

    expect(values(run('Shape', [tf.zeros([2, 3])])[0]!)).toEqual([2, 3]);
    expect(values(run('Size', [tf.zeros([2, 3])])[0]!)).toEqual([6]);
    expect(values(run('Range', [tf.scalar(1), tf.scalar(5), tf.scalar(2)])[0]!)).toEqual([1, 3]);

    const gathered = run('GatherND', [
      tf.tensor2d([
        [1, 2],
        [3, 4],
      ]),
      tf.tensor2d([[0], [1]], [2, 1], 'int32'),
    ])[0]!;
    expect(values(gathered)).toEqual([1, 2, 3, 4]);

    const oneHot = run('OneHot', [tf.tensor([0, 2], [2], 'int32'), tf.scalar(3, 'int32'), tf.tensor([1, 0])])[0]!;
    expect(values(oneHot)).toEqual([1, 0, 0, 0, 0, 1]);

    expect(values(run('NonZero', [tf.tensor([0, 3, 0, 2])])[0]!)).toEqual([1, 3]);

    // A 2x2 input with a 2x2 all-ones kernel and stride 2 places each value in
    // a disjoint 2x2 block, so the expected output is the input upscaled 2x.
    const transposed = run('ConvTranspose', [tf.tensor4d([1, 2, 3, 4], [1, 1, 2, 2]), tf.ones([1, 1, 2, 2])], {
      strides: [2, 2],
    })[0]!;
    expect(transposed.shape).toEqual([1, 1, 4, 4]);
    expect(values(transposed)).toEqual([1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]);
  });

  it('keeps every batch element through AveragePool', () => {
    const input = tf.tensor4d([1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 2, 2]);
    const output = run('AveragePool', [input], { kernel_shape: [2, 2], strides: [1, 1] })[0]!;
    expect(output.shape).toEqual([2, 1, 1, 1]);
    expect(values(output)).toEqual([2.5, 6.5]);
  });

  it('does not add a trailing AveragePool window when ceil_mode divides exactly', () => {
    const input = tf.ones([1, 1, 4, 4]);
    const output = run('AveragePool', [input], { kernel_shape: [2, 2], strides: [2, 2], ceil_mode: 1 })[0]!;
    expect(output.shape).toEqual([1, 1, 2, 2]);
    expect(values(output)).toEqual([1, 1, 1, 1]);
  });

  it('uses C_t for the LSTM output-gate peephole', () => {
    // i = f = sigmoid(0) = 0.5, g = tanh(0) = 0, c0 = 1, P_o = 1.
    // With the correct C_t the output gate is sigmoid(0.5), not sigmoid(1).
    const output = run(
      'LSTM',
      [
        tf.zeros([1, 1, 1]),
        tf.zeros([1, 4, 1]),
        tf.zeros([1, 4, 1]),
        tf.zeros([8]),
        null as unknown as tf.Tensor,
        null as unknown as tf.Tensor,
        tf.ones([1, 1, 1]),
        tf.tensor1d([0, 0, 1]),
      ],
      { hidden_size: 1 },
    );
    const h = values(output[1]!)[0]!;
    expect(h).toBeCloseTo(0.2876, 3);
  });

  it('reverses a sequence with the time axis first', () => {
    const data = tf.tensor2d([1, 10, 2, 20, 3, 30], [3, 2]);
    const output = run('ReverseSequence', [data, tf.tensor1d([2, 3], 'int32')], {
      batch_axis: 1,
      time_axis: 0,
    })[0]!;
    expect(output.shape).toEqual([3, 2]);
    expect(values(output)).toEqual([2, 30, 1, 20, 3, 10]);
  });

  it('supports grouped ConvTranspose with ONNX filter layout', () => {
    const input = tf.tensor4d([1, 2], [1, 2, 1, 1]);
    const weights = tf.tensor4d([3, 4], [2, 1, 1, 1]);
    const output = run('ConvTranspose', [input, weights], { group: 2, strides: [1, 1] })[0]!;
    expect(output.shape).toEqual([1, 2, 1, 1]);
    expect(values(output)).toEqual([3, 8]);
  });

  it('crops ConvTranspose padding exactly once', () => {
    const output = run('ConvTranspose', [tf.ones([1, 1, 2, 2]), tf.ones([1, 1, 2, 2])], {
      strides: [2, 2],
      pads: [1, 1, 1, 1],
    })[0]!;
    expect(output.shape).toEqual([1, 1, 2, 2]);
    expect(values(output)).toEqual([1, 1, 1, 1]);
  });
});
