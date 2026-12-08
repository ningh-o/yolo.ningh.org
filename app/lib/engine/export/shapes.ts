/**
 * Static shape inference for the engine graph.
 *
 * The TFLite format needs a shape for every tensor up front, so the exporter
 * has to know the shape of each intermediate before it writes anything. This
 * mirrors `core/ops.ts` exactly for the operator set the exporter supports:
 * same padding arithmetic, same `ceil_mode` handling, same Slice clamping, same
 * Reshape zero rule. Everything is batch-1 and fp32, like the official
 * checkpoints these templates are built from.
 *
 * Parameter tensors (Reshape targets, Slice ranges, Resize sizes) are read from
 * the weight blob. A parameter that is not an initializer is an explicit error
 * rather than a guess.
 */

import type { EngineGraph, EngineNode, EngineTensorInfo } from '../core/types';

/** Element sizes of the engine dtypes, in bytes. */
const DTYPE_BYTES: Record<EngineTensorInfo['dtype'], number> = {
  float32: 4,
  int32: 4,
  int64: 8,
  bool: 1,
};

export type EngineTensorValues = Float32Array | Int32Array | Uint8Array;

/** Reads initializer contents out of the concatenated weight blob. */
export class WeightReader {
  private readonly buffer: ArrayBuffer;
  private readonly infos: Map<string, EngineTensorInfo>;

  constructor(graph: EngineGraph, weights: ArrayBuffer) {
    if (weights.byteLength !== graph.weightBytes) {
      throw new Error(
        `Weight blob for ${graph.modelId} has ${weights.byteLength} bytes; the graph declares ${graph.weightBytes}.`,
      );
    }
    this.buffer = weights;
    this.infos = new Map(graph.initializers.map((info) => [info.name, info]));
  }

  info(name: string): EngineTensorInfo | undefined {
    return this.infos.get(name);
  }

  /** Decoded initializer, or undefined when `name` is a computed tensor. */
  read(name: string): EngineTensorValues | undefined {
    const info = this.infos.get(name);
    if (!info) return undefined;
    const bytes = DTYPE_BYTES[info.dtype];
    if (info.offset < 0 || info.length < 0 || info.offset + info.length * bytes > this.buffer.byteLength) {
      throw new Error(`Initializer "${name}" points outside the weight blob.`);
    }
    const view = new DataView(this.buffer, info.offset, info.length * bytes);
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
      const out = new Int32Array(info.length);
      for (let index = 0; index < info.length; index++) out[index] = Number(view.getBigInt64(index * 8, true));
      return out;
    }
    const out = new Uint8Array(info.length);
    for (let index = 0; index < info.length; index++) out[index] = view.getUint8(index);
    return out;
  }

  /** Integer parameter tensor; throws when the tensor is computed at runtime. */
  ints(name: string, node: EngineNode): number[] {
    const values = this.read(name);
    if (!values) {
      throw new Error(
        `${node.opType} "${node.name}" needs "${name}" as a compile-time constant, ` +
          'but the graph computes it at runtime.',
      );
    }
    return Array.from(values, Number).map((value) => Math.trunc(value));
  }
}

export function intAttr(node: EngineNode, name: string, fallback: number): number {
  const value = node.attrs[name];
  return typeof value === 'number' ? Math.trunc(value) : fallback;
}

export function intsAttr(node: EngineNode, name: string, fallback: readonly number[]): number[] {
  const value = node.attrs[name];
  return Array.isArray(value) && value.every((item) => typeof item === 'number')
    ? value.map((item) => Math.trunc(item as number))
    : [...fallback];
}

export function stringAttr(node: EngineNode, name: string, fallback: string): string {
  const value = node.attrs[name];
  return typeof value === 'string' ? value : fallback;
}

/** ONNX multidirectional broadcast of two dims-only shapes. */
export function broadcastDims(left: readonly number[], right: readonly number[]): number[] {
  const rank = Math.max(left.length, right.length);
  const out = new Array<number>(rank);
  for (let index = 0; index < rank; index++) {
    const a = left[left.length - rank + index] ?? 1;
    const b = right[right.length - rank + index] ?? 1;
    if (a === b || b === 1) out[index] = a;
    else if (a === 1) out[index] = b;
    else throw new Error(`Cannot broadcast [${left.join(',')}] with [${right.join(',')}].`);
  }
  return out;
}

export interface SpatialGeometry {
  outHeight: number;
  outWidth: number;
  /** ONNX pads, `[top, left, bottom, right]`. */
  pads: [number, number, number, number];
  kernel: [number, number];
  strides: [number, number];
  dilations: [number, number];
}

/**
 * Output geometry of a Conv or MaxPool node, including the `SAME_UPPER`
 * `auto_pad` form and MaxPool's `ceil_mode` tail padding.
 */
export function spatialGeometry(
  node: EngineNode,
  height: number,
  width: number,
  kernel: [number, number],
  strides: [number, number],
  dilations: [number, number],
): SpatialGeometry {
  const autoPad = stringAttr(node, 'auto_pad', 'NOTSET');
  const raw = intsAttr(node, 'pads', [0, 0, 0, 0]);
  const pads: [number, number, number, number] = [raw[0] ?? 0, raw[1] ?? 0, raw[2] ?? 0, raw[3] ?? 0];
  if (autoPad === 'SAME_UPPER' || autoPad === 'SAME_LOWER') {
    const outHeight = Math.ceil(height / strides[0]);
    const outWidth = Math.ceil(width / strides[1]);
    const effectiveHeight = (kernel[0] - 1) * dilations[0] + 1;
    const effectiveWidth = (kernel[1] - 1) * dilations[1] + 1;
    const totalHeight = Math.max(0, (outHeight - 1) * strides[0] + effectiveHeight - height);
    const totalWidth = Math.max(0, (outWidth - 1) * strides[1] + effectiveWidth - width);
    const upper = autoPad === 'SAME_UPPER';
    pads[0] = upper ? Math.floor(totalHeight / 2) : Math.ceil(totalHeight / 2);
    pads[1] = upper ? Math.floor(totalWidth / 2) : Math.ceil(totalWidth / 2);
    pads[2] = upper ? Math.ceil(totalHeight / 2) : Math.floor(totalHeight / 2);
    pads[3] = upper ? Math.ceil(totalWidth / 2) : Math.floor(totalWidth / 2);
  } else if (autoPad === 'VALID') {
    pads[0] = 0;
    pads[1] = 0;
    pads[2] = 0;
    pads[3] = 0;
  } else if (autoPad !== 'NOTSET') {
    throw new Error(`Unsupported auto_pad "${autoPad}" on ${node.name}.`);
  }
  const spanHeight = height + pads[0] + pads[2] - ((kernel[0] - 1) * dilations[0] + 1);
  const spanWidth = width + pads[1] + pads[3] - ((kernel[1] - 1) * dilations[1] + 1);
  let outHeight = Math.floor(spanHeight / strides[0]) + 1;
  let outWidth = Math.floor(spanWidth / strides[1]) + 1;
  if (intAttr(node, 'ceil_mode', 0) !== 0) {
    // Mirror `maxPool` in ops.ts exactly: the tail pad is what the last valid
    // window still needs *after* the node's own pads, so the original
    // bottom/right pads stay part of the padded span the runtime pools over.
    const spanBeforeTailHeight = height + pads[0] + pads[2];
    const spanBeforeTailWidth = width + pads[1] + pads[3];
    const ceilingHeight = Math.max(0, Math.ceil((spanBeforeTailHeight - kernel[0]) / strides[0]) + 1);
    const ceilingWidth = Math.max(0, Math.ceil((spanBeforeTailWidth - kernel[1]) / strides[1]) + 1);
    pads[2] = Math.max(0, (ceilingHeight - 1) * strides[0] + kernel[0] - spanBeforeTailHeight);
    pads[3] = Math.max(0, (ceilingWidth - 1) * strides[1] + kernel[1] - spanBeforeTailWidth);
    // The runtime pools the padded tensor with VALID windows, so the tensor it
    // actually emits is one row/column smaller whenever the tail pad did not
    // fully cover the last window.
    outHeight = Math.max(0, Math.floor((height + pads[0] + pads[2] - kernel[0]) / strides[0]) + 1);
    outWidth = Math.max(0, Math.floor((width + pads[1] + pads[3] - kernel[1]) / strides[1]) + 1);
  }
  if (outHeight <= 0 || outWidth <= 0) throw new Error(`Node "${node.name}" produced an empty spatial output.`);
  return { outHeight, outWidth, pads, kernel, strides, dilations };
}

/** Reject Resize modes the TFLite mapping cannot reproduce exactly. */
export function assertResizeAttributes(node: EngineNode): void {
  const mode = stringAttr(node, 'mode', 'nearest');
  const coordinate = stringAttr(node, 'coordinate_transformation_mode', 'half_pixel');
  // TFLite's nearest kernel samples at floor coordinates. A graph that asks for
  // another mode would resample different pixels, so reject it instead of
  // exporting a silently different graph.
  const nearestMode = stringAttr(node, 'nearest_mode', '');
  if (mode === 'nearest' && nearestMode !== '' && nearestMode !== 'floor') {
    throw new Error(`Resize "${node.name}" uses unsupported nearest_mode "${nearestMode}".`);
  }
  if (coordinate === 'tf_crop_and_resize') {
    throw new Error(`Resize "${node.name}" cannot export coordinate mode "tf_crop_and_resize" (roi cropping).`);
  }
}

/** Resolved geometry of an ONNX `Resize` node. */
export function resizeTarget(
  node: EngineNode,
  inputDims: readonly number[],
  reader: WeightReader,
): { height: number; width: number; mode: string; coordinate: string } {
  const [, , sourceHeight = 0, sourceWidth = 0] = inputDims;
  const sizesName = node.inputs[3];
  const scalesName = node.inputs[2];
  let height: number;
  let width: number;
  if (sizesName) {
    const sizes = reader.ints(sizesName, node);
    height = sizes[2] ?? 0;
    width = sizes[3] ?? 0;
  } else if (scalesName) {
    const scales = reader.read(scalesName);
    if (!scales) throw new Error(`Resize "${node.name}" needs a constant scale tensor.`);
    height = Math.floor(sourceHeight * Number(scales[2] ?? 1));
    width = Math.floor(sourceWidth * Number(scales[3] ?? 1));
  } else {
    throw new Error(`Resize "${node.name}" has neither sizes nor scales.`);
  }
  if (height <= 0 || width <= 0) throw new Error(`Resize "${node.name}" produced an empty target.`);
  assertResizeAttributes(node);
  const mode = stringAttr(node, 'mode', 'nearest');
  const coordinate = stringAttr(node, 'coordinate_transformation_mode', 'half_pixel');
  return { height, width, mode, coordinate };
}

/** ONNX `Resize` coordinate mode → TFLite resize flags. */
export function resizeFlags(coordinate: string, mode: string): { alignCorners: boolean; halfPixelCenters: boolean } {
  if (mode === 'nearest') {
    if (coordinate === 'asymmetric') return { alignCorners: false, halfPixelCenters: false };
    throw new Error(`Unsupported Resize nearest coordinate mode "${coordinate}".`);
  }
  if (mode === 'linear' || mode === 'bilinear') {
    if (coordinate === 'align_corners') return { alignCorners: true, halfPixelCenters: false };
    if (coordinate === 'half_pixel' || coordinate === 'pytorch_half_pixel') {
      return { alignCorners: false, halfPixelCenters: true };
    }
    throw new Error(`Unsupported Resize linear coordinate mode "${coordinate}".`);
  }
  throw new Error(`Unsupported Resize mode "${mode}".`);
}

/** ONNX `Slice` as full-rank begin/size pairs, clamped exactly like the runtime. */
export function sliceRange(
  node: EngineNode,
  inputDims: readonly number[],
  reader: WeightReader,
): { begin: number[]; size: number[] } {
  const starts = reader.ints(node.inputs[1] ?? '', node);
  const ends = reader.ints(node.inputs[2] ?? '', node);
  const axes = node.inputs[3] ? reader.ints(node.inputs[3], node) : starts.map((_, index) => index);
  const steps = node.inputs[4] ? reader.ints(node.inputs[4], node) : starts.map(() => 1);
  const begin = new Array<number>(inputDims.length).fill(0);
  const size = [...inputDims];
  for (let index = 0; index < starts.length; index++) {
    const axis = axes[index] ?? index;
    const step = steps[index] ?? 1;
    if (step !== 1) throw new Error(`Slice "${node.name}" only supports step 1.`);
    if (axis < 0 || axis >= inputDims.length) throw new Error(`Slice "${node.name}" has an invalid axis ${axis}.`);
    const dim = inputDims[axis] ?? 0;
    let start = starts[index] ?? 0;
    let end = ends[index] ?? 0;
    if (start < 0) start += dim;
    if (end < 0) end += dim;
    start = Math.max(0, Math.min(dim, start));
    end = Math.max(start, Math.min(dim, end));
    begin[axis] = start;
    size[axis] = end - start;
  }
  return { begin, size };
}

/** ONNX `Reshape` target dims, with the `allowzero` and batch-follow rules. */
export function reshapeTarget(node: EngineNode, inputDims: readonly number[], reader: WeightReader): number[] {
  const shape = reader.ints(node.inputs[1] ?? '', node);
  const allowZero = intAttr(node, 'allowzero', 0) !== 0;
  if (!allowZero) {
    for (let index = 0; index < shape.length; index++) {
      if (shape[index] === 0) shape[index] = inputDims[index] ?? 0;
    }
  }
  const inferred = shape.indexOf(-1);
  if (inferred >= 0) {
    const known = shape.reduce((total, value) => (value === -1 ? total : total * value), 1);
    const inputElements = inputDims.reduce((total, value) => total * value, 1);
    if (known === 0 || inputElements % known !== 0) {
      throw new Error(`Reshape "${node.name}" cannot infer the -1 dimension of [${shape.join(',')}].`);
    }
    shape[inferred] = inputElements / known;
  }
  return shape;
}

export function transposePermutation(node: EngineNode, rank: number): number[] {
  return intsAttr(
    node,
    'perm',
    Array.from({ length: rank }, (_, index) => rank - 1 - index),
  );
}

export type ShapeMap = Map<string, number[]>;

/**
 * Infer the shape of every tensor the graph produces. The graph is in
 * topological order, which `prepare-engine-assets` guarantees; a missing input
 * therefore means a malformed graph and throws.
 */
export function inferShapes(graph: EngineGraph, reader: WeightReader, inputDims: number[]): ShapeMap {
  const shapes: ShapeMap = new Map();
  for (const info of graph.initializers) shapes.set(info.name, [...info.dims]);
  shapes.set(graph.inputName, [...inputDims]);
  const shapeOf = (name: string, node: EngineNode): number[] => {
    const dims = shapes.get(name);
    if (!dims) throw new Error(`${node.opType} "${node.name}" reads "${name}" before it is produced.`);
    return dims;
  };
  for (const node of graph.nodes) {
    const inputs = node.inputs.map((name) => (name === '' ? null : name));
    const first = inputs[0];
    if (!first) throw new Error(`${node.opType} "${node.name}" has no input.`);
    const inputDimsOf = shapeOf(first, node);
    let outputDims: number[][];
    switch (node.opType) {
      case 'Conv': {
        const weight = reader.info(node.inputs[1] ?? '');
        if (weight?.dims.length !== 4) throw new Error(`Conv "${node.name}" needs a rank-4 constant filter.`);
        const [, , height, width] = inputDimsOf;
        const strides = intsAttr(node, 'strides', [1, 1]);
        const dilations = intsAttr(node, 'dilations', [1, 1]);
        const geometry = spatialGeometry(
          node,
          height ?? 0,
          width ?? 0,
          [weight.dims[2] ?? 1, weight.dims[3] ?? 1],
          [strides[0] ?? 1, strides[1] ?? 1],
          [dilations[0] ?? 1, dilations[1] ?? 1],
        );
        outputDims = [[inputDimsOf[0] ?? 1, weight.dims[0] ?? 1, geometry.outHeight, geometry.outWidth]];
        break;
      }
      case 'MaxPool': {
        const [, , height, width] = inputDimsOf;
        const kernel = intsAttr(node, 'kernel_shape', [1, 1]);
        const strides = intsAttr(node, 'strides', [1, 1]);
        const geometry = spatialGeometry(
          node,
          height ?? 0,
          width ?? 0,
          [kernel[0] ?? 1, kernel[1] ?? 1],
          [strides[0] ?? 1, strides[1] ?? 1],
          [1, 1],
        );
        outputDims = [[inputDimsOf[0] ?? 1, inputDimsOf[1] ?? 1, geometry.outHeight, geometry.outWidth]];
        break;
      }
      case 'GlobalAveragePool':
        outputDims = [[inputDimsOf[0] ?? 1, inputDimsOf[1] ?? 1, 1, 1]];
        break;
      case 'Resize': {
        const target = resizeTarget(node, inputDimsOf, reader);
        outputDims = [[inputDimsOf[0] ?? 1, inputDimsOf[1] ?? 1, target.height, target.width]];
        break;
      }
      case 'ConvTranspose': {
        const weight = reader.info(node.inputs[1] ?? '');
        if (weight?.dims.length !== 4) {
          throw new Error(`ConvTranspose "${node.name}" needs a rank-4 constant filter.`);
        }
        const [, , height, width] = inputDimsOf;
        const strides = intsAttr(node, 'strides', [1, 1]);
        const dilations = intsAttr(node, 'dilations', [1, 1]);
        const pads = intsAttr(node, 'pads', [0, 0, 0, 0]);
        const outputPadding = intsAttr(node, 'output_padding', [0, 0]);
        const group = intAttr(node, 'group', 1);
        const outChannels = (weight.dims[1] ?? 1) * group;
        const outHeight =
          ((height ?? 0) - 1) * (strides[0] ?? 1) -
          (pads[0] ?? 0) -
          (pads[2] ?? 0) +
          ((weight.dims[2] ?? 1) - 1) * (dilations[0] ?? 1) +
          1 +
          (outputPadding[0] ?? 0);
        const outWidth =
          ((width ?? 0) - 1) * (strides[1] ?? 1) -
          (pads[1] ?? 0) -
          (pads[3] ?? 0) +
          ((weight.dims[3] ?? 1) - 1) * (dilations[1] ?? 1) +
          1 +
          (outputPadding[1] ?? 0);
        outputDims = [[inputDimsOf[0] ?? 1, outChannels, outHeight, outWidth]];
        break;
      }
      case 'Reshape':
        outputDims = [reshapeTarget(node, inputDimsOf, reader)];
        break;
      case 'Flatten': {
        const axis = intAttr(node, 'axis', 1);
        const outer = inputDimsOf.slice(0, axis).reduce((total, value) => total * value, 1);
        const inner = inputDimsOf.slice(axis).reduce((total, value) => total * value, 1);
        outputDims = [[outer, inner]];
        break;
      }
      case 'Transpose':
        outputDims = [transposePermutation(node, inputDimsOf.length).map((axis) => inputDimsOf[axis] ?? 1)];
        break;
      case 'Concat': {
        const dims = node.inputs.map((name) => shapeOf(name, node));
        const axis = intAttr(node, 'axis', 0);
        const normalized = axis < 0 ? (dims[0]?.length ?? 0) + axis : axis;
        const out = [...(dims[0] ?? [])];
        out[normalized] = dims.reduce((total, value) => total + (value[normalized] ?? 0), 0);
        outputDims = [out];
        break;
      }
      case 'Split': {
        const axis = intAttr(node, 'axis', 0);
        const normalized = axis < 0 ? inputDimsOf.length + axis : axis;
        const attrSplit = intsAttr(node, 'split', []);
        const sizes =
          attrSplit.length > 0
            ? attrSplit
            : node.inputs[1]
              ? reader.ints(node.inputs[1], node)
              : new Array<number>(node.outputs.length).fill((inputDimsOf[normalized] ?? 0) / node.outputs.length);
        outputDims = sizes.map((size) => {
          const out = [...inputDimsOf];
          out[normalized] = size;
          return out;
        });
        break;
      }
      case 'Slice': {
        const range = sliceRange(node, inputDimsOf, reader);
        outputDims = [range.size];
        break;
      }
      case 'MatMul': {
        const right = shapeOf(node.inputs[1] ?? '', node);
        if (inputDimsOf.length === 2 && right.length === 2) {
          outputDims = [[inputDimsOf[0] ?? 1, right[1] ?? 1]];
        } else {
          const batch = broadcastDims(inputDimsOf.slice(0, -2), right.slice(0, -2));
          outputDims = [[...batch, inputDimsOf[inputDimsOf.length - 2] ?? 1, right[right.length - 1] ?? 1]];
        }
        break;
      }
      case 'Gemm': {
        const right = shapeOf(node.inputs[1] ?? '', node);
        const transA = intAttr(node, 'transA', 0) !== 0;
        const transB = intAttr(node, 'transB', 0) !== 0;
        outputDims = [[(transA ? inputDimsOf[1] : inputDimsOf[0]) ?? 1, (transB ? right[0] : right[1]) ?? 1]];
        break;
      }
      case 'Pad': {
        const pads = intsAttr(node, 'pads', []);
        if (pads.length !== inputDimsOf.length * 2) throw new Error(`Pad "${node.name}" has the wrong pad count.`);
        outputDims = [
          inputDimsOf.map((dim, index) => dim + (pads[index] ?? 0) + (pads[index + inputDimsOf.length] ?? 0)),
        ];
        break;
      }
      case 'Sigmoid':
      case 'Exp':
      case 'Cos':
      case 'Sin':
      case 'Clip':
        outputDims = [[...inputDimsOf]];
        break;
      case 'Mul':
      case 'Add':
      case 'Sub':
      case 'Div': {
        const right = shapeOf(node.inputs[1] ?? '', node);
        outputDims = [broadcastDims(inputDimsOf, right)];
        break;
      }
      case 'Softmax':
        outputDims = [[...inputDimsOf]];
        break;
      default:
        throw new Error(`Unsupported engine op "${node.opType}" on node "${node.name}".`);
    }
    if (outputDims.length !== node.outputs.length) {
      throw new Error(
        `${node.opType} "${node.name}" produces ${outputDims.length} tensors but declares ${node.outputs.length}.`,
      );
    }
    node.outputs.forEach((name, index) => {
      shapes.set(name, outputDims[index] ?? []);
    });
  }
  return shapes;
}
