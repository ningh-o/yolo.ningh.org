/**
 * The slice of the TFLite FlatBuffer schema this exporter writes.
 *
 * Field ids are the official `schema.fbs` ids; `table_field_id` and
 * `builtin_option_id` are transcribed from that file. No unit test can prove
 * them, because that needs a real TFLite runtime and the reference graph is a
 * fetched, git-ignored artifact. The proof is the parity gate instead: a wrong
 * id still loads, so `pnpm smoke:parity` exports every bundled graph, runs the
 * result on LiteRT and compares it against the engine's own output.
 *
 * Note the union encoding of `Operator`: FlatBuffers auto-generates the type
 * field of a union *immediately before* the value field, so the options type
 * lives in slot 3 and the options table offset in slot 4 — not in the trailing
 * `builtin_options_type` slot the schema declares for compatibility.
 */

/** `TensorType` subset: only the types an fp32 YOLO graph needs. */
export const TENSOR_TYPE = { FLOAT32: 0, INT32: 2 } as const;

/** `Padding`. */
export const PADDING = { SAME: 0, VALID: 1 } as const;

/** `ActivationFunctionType.NONE`; no activation is ever fused. */
export const ACTIVATION_NONE = 0;

/** `BuiltinOperator` ids. */
export const TFLITE_OP = {
  ADD: 0,
  CONCATENATION: 2,
  CONV_2D: 3,
  DEPTHWISE_CONV_2D: 4,
  FULLY_CONNECTED: 9,
  LOGISTIC: 14,
  MAX_POOL_2D: 17,
  MUL: 18,
  RESHAPE: 22,
  RESIZE_BILINEAR: 23,
  SOFTMAX: 25,
  PAD: 34,
  TRANSPOSE: 39,
  MEAN: 40,
  SUB: 41,
  DIV: 42,
  EXP: 47,
  MAXIMUM: 55,
  MINIMUM: 57,
  SLICE: 65,
  SIN: 66,
  RESIZE_NEAREST_NEIGHBOR: 97,
  TRANSPOSE_CONV: 67,
  COS: 108,
  BATCH_MATMUL: 126,
} as const;

/** `BuiltinOptions` union type ids. */
export const TFLITE_OPTIONS = {
  CONV_2D: 1,
  DEPTHWISE_CONV_2D: 2,
  POOL_2D: 5,
  FULLY_CONNECTED: 8,
  SOFTMAX: 9,
  CONCATENATION: 10,
  ADD: 11,
  RESIZE_BILINEAR: 15,
  RESHAPE: 17,
  MUL: 21,
  PAD: 22,
  REDUCER: 27,
  SUB: 28,
  DIV: 29,
  EXP: 33,
  MAXIMUM_MINIMUM: 39,
  SLICE: 48,
  TRANSPOSE_CONV: 49,
  RESIZE_NEAREST_NEIGHBOR: 74,
  COS: 84,
  BATCH_MATMUL: 101,
} as const;

/** Field ids, for the reader in the tests and the writer in `tflite.ts`. */
export const MODEL_FIELD = {
  version: 0,
  operatorCodes: 1,
  subgraphs: 2,
  description: 3,
  buffers: 4,
} as const;

export const OPERATOR_CODE_FIELD = {
  deprecatedBuiltinCode: 0,
  customCode: 1,
  version: 2,
  builtinCode: 3,
} as const;

export const SUBGRAPH_FIELD = {
  tensors: 0,
  inputs: 1,
  outputs: 2,
  operators: 3,
  name: 4,
} as const;

export const TENSOR_FIELD = {
  shape: 0,
  type: 1,
  buffer: 2,
  name: 3,
  /**
   * Marks `shape` as a full rank. Without it an empty shape vector means "rank
   * unknown / dynamic", which the WebGPU delegate refuses to delegate.
   */
  hasRank: 8,
} as const;

export const OPERATOR_FIELD = {
  opcodeIndex: 0,
  inputs: 1,
  outputs: 2,
  builtinOptionsType: 3,
  builtinOptions: 4,
} as const;

export const BUFFER_FIELD = { data: 0 } as const;

/** Field ids of each options table used above. */
export const OPTIONS_FIELD = {
  conv2d: { padding: 0, strideWidth: 1, strideHeight: 2, dilationWidth: 4, dilationHeight: 5 },
  depthwiseConv2d: {
    padding: 0,
    strideWidth: 1,
    strideHeight: 2,
    depthMultiplier: 3,
    dilationWidth: 5,
    dilationHeight: 6,
  },
  pool2d: { padding: 0, strideWidth: 1, strideHeight: 2, filterWidth: 3, filterHeight: 4 },
  fullyConnected: { keepNumDims: 2 },
  softmax: { beta: 0 },
  concatenation: { axis: 0 },
  resize: { alignCorners: 2, halfPixelCenters: 3 },
  resizeNearestNeighbor: { alignCorners: 0, halfPixelCenters: 1 },
  reducer: { keepDims: 0 },
  split: { numSplits: 0 },
  transposeConv: { padding: 0, strideWidth: 1, strideHeight: 2 },
  batchMatMul: { adjX: 0, adjY: 1 },
} as const;

/** The FlatBuffer file identifier TFLite models carry. */
export const TFLITE_FILE_IDENTIFIER = 'TFL3';
