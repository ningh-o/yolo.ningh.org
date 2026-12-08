/**
 * Shape inference tests for the geometry the exporter and the executor share.
 *
 * `shapes.ts` mirrors `core/ops.ts`; a divergence here produces a `.tflite` whose
 * tensor shapes disagree with the engine's own tensors, which is exactly what
 * the parity gate would then report. The `ceil_mode` cases are compared against
 * the real executor, not against a hand-written expectation, because "the same
 * padding arithmetic" is the property that has to hold.
 */

import * as tf from '@tensorflow/tfjs';
import { describe, expect, it } from 'vitest';
import { executeNode } from '../core/ops';
import type { EngineAttrValue, EngineNode } from '../core/types';
import { assertResizeAttributes, spatialGeometry } from './shapes';

function poolNode(attrs: Record<string, EngineAttrValue>): EngineNode {
  return { opType: 'MaxPool', name: `/pool/${attrs.ceil_mode ?? 0}`, inputs: ['x'], outputs: ['y'], attrs };
}

/** Geometry predicted for a `7 x 7` NCHW input. */
function geometryOf(node: EngineNode): ReturnType<typeof spatialGeometry> {
  // The cases carry their own kernel/stride attributes; dilation stays 1, which
  // is the only form MaxPool accepts.
  const kernel = (node.attrs.kernel_shape as number[] | undefined) ?? [1, 1];
  const strides = (node.attrs.strides as number[] | undefined) ?? [1, 1];
  return spatialGeometry(node, 7, 7, [kernel[0] ?? 1, kernel[1] ?? 1], [strides[0] ?? 1, strides[1] ?? 1], [1, 1]);
}

function executorOutput(node: EngineNode): number[] {
  const input = tf.zeros([1, 1, 7, 7]);
  try {
    const [output] = executeNode(node, [input]);
    return output ? [output.shape[2] ?? 0, output.shape[3] ?? 0] : [];
  } finally {
    input.dispose();
  }
}

describe('spatialGeometry ceil_mode', () => {
  const cases: { label: string; attrs: Record<string, EngineAttrValue>; expected: [number, number] }[] = [
    { label: 'no explicit pad', attrs: { kernel_shape: [2, 2], strides: [2, 2], ceil_mode: 1 }, expected: [4, 4] },
    {
      label: 'one row/column of bottom padding',
      attrs: { kernel_shape: [2, 2], strides: [2, 2], pads: [0, 0, 1, 1], ceil_mode: 1 },
      expected: [3, 3],
    },
    {
      label: 'two rows/columns of bottom padding',
      attrs: { kernel_shape: [3, 2], strides: [2, 2], pads: [0, 0, 2, 2], ceil_mode: 1 },
      // The axes are independent: the 3-tall kernel reaches 3 rows on a 9-row
      // padded span, the 2-wide one keeps a fourth column.
      expected: [3, 4],
    },
    {
      label: 'padding on both sides',
      attrs: { kernel_shape: [2, 2], strides: [2, 2], pads: [1, 1, 1, 1], ceil_mode: 1 },
      expected: [4, 4],
    },
  ];

  for (const { label, attrs, expected } of cases) {
    it(`matches the executor with ${label}`, () => {
      const node = poolNode(attrs);
      const geometry = geometryOf(node);
      expect([geometry.outHeight, geometry.outWidth]).toEqual(expected);
      // The tensor the runtime emits has to be the shape the exporter declares.
      expect(executorOutput(node)).toEqual(expected);
    });
  }

  it('extends the padded span instead of recomputing it from the top pad', () => {
    // An unpadded 7 x 7 needs one row and one column to fit the fourth window.
    const unpadded = geometryOf(poolNode({ kernel_shape: [2, 2], strides: [2, 2], ceil_mode: 1 }));
    expect(unpadded.pads).toEqual([0, 0, 1, 1]);
    // With one row/column already padded, that window fits in the 8-row span, so
    // the tail is zero on both axes and the runtime pools the original 7 x 7:
    // the executor emits 3 x 3, not the 4 x 4 a top-pad-only formula would claim.
    const padded = geometryOf(poolNode({ kernel_shape: [2, 2], strides: [2, 2], pads: [0, 0, 1, 1], ceil_mode: 1 }));
    expect(padded.pads).toEqual([0, 0, 0, 0]);
    expect([padded.outHeight, padded.outWidth]).toEqual([3, 3]);
  });
});

describe('Resize export guards', () => {
  const resizeNode = (attrs: Record<string, EngineAttrValue>): EngineNode => ({
    opType: 'Resize',
    name: '/resize/test',
    inputs: [],
    outputs: ['y'],
    attrs,
  });

  it('rejects a nearest mode TFLite cannot reproduce', () => {
    expect(() => assertResizeAttributes(resizeNode({ mode: 'nearest', nearest_mode: 'round_prefer_floor' }))).toThrow(
      /unsupported nearest_mode/,
    );
  });

  it('rejects roi cropping', () => {
    expect(() =>
      assertResizeAttributes(resizeNode({ mode: 'linear', coordinate_transformation_mode: 'tf_crop_and_resize' })),
    ).toThrow(/tf_crop_and_resize/);
  });

  it('accepts the asymmetric floor mode official graphs use', () => {
    expect(() =>
      assertResizeAttributes(
        resizeNode({ mode: 'nearest', nearest_mode: 'floor', coordinate_transformation_mode: 'asymmetric' }),
      ),
    ).not.toThrow();
  });
});
