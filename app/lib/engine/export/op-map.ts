/**
 * Engine (ONNX-style) operator → TFLite operator map.
 *
 * Every entry lists what the exporter emits, which layout the operands have to
 * be in, and the parts of the two specs that do not line up one-to-one. An
 * engine op that is missing here is rejected by `exportTfliteModel`, so this
 * table is also the coverage contract for the bundled graphs.
 *
 * Layout vocabulary:
 *  - `spatial-nhwc`: operands are NHWC (`TRANSPOSE` is emitted only if the value
 *    currently exists in NCHW).
 *  - `channels-first`: operands stay NCHW/ONNX order.
 *  - `layout-neutral`: element-wise, so the layout is inherited from the input
 *    and no transpose is inserted.
 *  - `axis-aware`: the axis index or the operand layout is remapped when the
 *    value is NHWC.
 */

export type EngineOpLayout = 'spatial-nhwc' | 'channels-first' | 'layout-neutral' | 'axis-aware';

export interface EngineOpMapping {
  tflite: readonly string[];
  layout: EngineOpLayout;
  notes: string;
}

export const ENGINE_OP_MAP: Record<string, EngineOpMapping> = {
  Conv: {
    tflite: ['CONV_2D', 'DEPTHWISE_CONV_2D', 'PAD'],
    layout: 'spatial-nhwc',
    notes:
      'OIHW is repacked to OHWI ([1, kh, kw, out] for a depthwise group); bias stays 1-D. ' +
      'PADDING.SAME is used only when it pads exactly like the ONNX pads, otherwise PAD + VALID.',
  },
  MaxPool: {
    tflite: ['MAX_POOL_2D'],
    layout: 'spatial-nhwc',
    notes: 'SAME/VALID only: max pooling has to pad with -inf, so an explicit zero PAD would be wrong.',
  },
  GlobalAveragePool: {
    tflite: ['MEAN'],
    layout: 'channels-first',
    notes: 'MEAN over axes [2, 3] with keep_dims, which is the [N, C, 1, 1] GAP result.',
  },
  Resize: {
    tflite: ['RESIZE_NEAREST_NEIGHBOR', 'RESIZE_BILINEAR'],
    layout: 'spatial-nhwc',
    notes:
      'asymmetric/floor → align_corners=false, half_pixel_centers=false; ' +
      'align_corners → align_corners=true; half_pixel → half_pixel_centers=true.',
  },
  ConvTranspose: {
    tflite: ['TRANSPOSE_CONV', 'ADD'],
    layout: 'spatial-nhwc',
    notes: 'IOWH is repacked to OHWI; TRANSPOSE_CONV has no bias input, so the bias becomes a broadcast ADD.',
  },
  Reshape: {
    tflite: ['RESHAPE'],
    layout: 'channels-first',
    notes: 'A reshape reinterprets the flat order, so an NHWC value is transposed back first.',
  },
  Flatten: {
    tflite: ['RESHAPE'],
    layout: 'channels-first',
    notes: 'Flatten is a reshape to [outer, inner].',
  },
  Transpose: {
    tflite: ['TRANSPOSE'],
    layout: 'channels-first',
    notes: 'The ONNX permutation applies to ONNX axes, so the input is channels-first.',
  },
  Concat: {
    tflite: ['CONCATENATION'],
    layout: 'axis-aware',
    notes: 'NCHW axis 1/2/3 becomes NHWC axis 3/1/2 when the operands are NHWC.',
  },
  Split: {
    tflite: ['SLICE'],
    layout: 'axis-aware',
    notes:
      'One SLICE per output: TFLite SPLIT needs equal parts and its resized outputs make the ' +
      'WebGPU delegate decline the graph.',
  },
  Slice: {
    tflite: ['SLICE'],
    layout: 'channels-first',
    notes: 'ONNX starts/ends/axes/steps are resolved to full-rank begin/size at export time.',
  },
  MatMul: {
    tflite: ['BATCH_MATMUL'],
    layout: 'channels-first',
    notes: 'Rank-4 batch matmul, no transposition of either operand.',
  },
  Gemm: {
    tflite: ['FULLY_CONNECTED'],
    layout: 'channels-first',
    notes: 'transB=1 weights are already [out, in]; transB=0 is transposed at export time. alpha/beta must be 1.',
  },
  Softmax: {
    tflite: ['SOFTMAX', 'TRANSPOSE'],
    layout: 'channels-first',
    notes: 'TFLite SOFTMAX reduces the last axis only, so another axis is moved there and back.',
  },
  Pad: {
    tflite: ['PAD'],
    layout: 'channels-first',
    notes: 'Zero constant padding only.',
  },
  Clip: {
    tflite: ['MAXIMUM', 'MINIMUM'],
    layout: 'layout-neutral',
    notes: 'TFLite has no CLIP; min and max are constant tensors.',
  },
  Sigmoid: { tflite: ['LOGISTIC'], layout: 'layout-neutral', notes: 'Element-wise.' },
  Exp: { tflite: ['EXP'], layout: 'layout-neutral', notes: 'Element-wise.' },
  Cos: { tflite: ['COS'], layout: 'layout-neutral', notes: 'Element-wise; used by the OBB angle decode.' },
  Sin: { tflite: ['SIN'], layout: 'layout-neutral', notes: 'Element-wise; used by the OBB angle decode.' },
  Mul: { tflite: ['MUL'], layout: 'layout-neutral', notes: 'Broadcasting follows the common layout.' },
  Add: { tflite: ['ADD'], layout: 'layout-neutral', notes: 'Broadcasting follows the common layout.' },
  Sub: { tflite: ['SUB'], layout: 'layout-neutral', notes: 'Broadcasting follows the common layout.' },
  Div: { tflite: ['DIV'], layout: 'layout-neutral', notes: 'Broadcasting follows the common layout.' },
};
