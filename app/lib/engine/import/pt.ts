/**
 * Safe reader for official Ultralytics PyTorch checkpoints.
 *
 * A `.pt` file is a ZIP archive containing `data.pkl` (a Python pickle) and
 * raw tensor storages. This module never executes pickle globals: it parses the
 * protocol-2/4/5 opcodes into inert values, turns `_rebuild_tensor_v2` calls
 * into tensor descriptors, and lets the caller map those tensors by name.
 *
 * The public compiler is intentionally limited to the official YOLO detection
 * checkpoints whose graph topology is shipped as a small template. It does not
 * execute Python code, load arbitrary modules, or trust pickle `GLOBAL`s.
 */

import { unzipSync } from 'fflate';
import { COCO_CLASSES } from '@/lib/inference/coco';
import type { EngineDType, EngineGraph, EngineTask, EngineTensorInfo } from '../core/types';

const MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024;
/** Materialized fp32 tensors: twice the largest checkpoint the reader accepts. */
const MAX_MATERIALIZED_BYTES = 1024 * 1024 * 1024;
/** Declared zip entry and archive totals, before anything is inflated. */
const MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024;
/** Deflate cannot expand beyond roughly 1032:1; a larger claim is corrupt. */
const MAX_DEFLATE_RATIO = 1032;
/** Ultralytics initializes BatchNorm with 1e-3; PyTorch's default is 1e-5. */
const DEFAULT_BN_EPSILON = 0.001;
const CORRUPT_MESSAGE = 'This .pt file is corrupt or truncated.';
const TOO_LARGE_MESSAGE = 'This .pt checkpoint is too large to compile in this browser.';

/**
 * Bump when the importer's graph or weight output changes, so a cached engine
 * graph is rebuilt even when only the importer (not the `.pt`) changed.
 */
export const PT_IMPORTER_VERSION = 1;

class CorruptCheckpointError extends Error {
  constructor() {
    super(CORRUPT_MESSAGE);
    this.name = 'CorruptCheckpointError';
  }
}

function corrupt(): never {
  throw new CorruptCheckpointError();
}

type Py =
  | null
  | boolean
  | number
  | string
  | Uint8Array
  | PyMark
  | PyGlobal
  | PyStorage
  | PyTensor
  | PyObject
  | Py[]
  | Map<Py, Py>
  | Set<Py>;

interface PyMark {
  readonly mark: true;
}

interface PyGlobal {
  readonly __global: string;
}

interface PyStorage {
  readonly __storage: true;
  readonly dtype: string;
  readonly key: string;
  readonly numel: number;
}

interface PyTensor {
  readonly __tensor: true;
  readonly storage: PyStorage;
  readonly offset: number;
  readonly shape: number[];
  readonly stride: number[];
}

interface PyObject {
  readonly __object: true;
  readonly cls: PyGlobal;
  readonly args: Py[];
  readonly fields: Map<string, Py>;
}

const MARK: PyMark = { mark: true };

class Reader {
  readonly bytes: Uint8Array;
  position = 0;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
  }

  /** Throw the corrupt-checkpoint error instead of reading past the archive. */
  private need(count: number): void {
    if (!Number.isSafeInteger(count) || count < 0 || this.position + count > this.bytes.length) corrupt();
  }

  u8(): number {
    this.need(1);
    const value = this.bytes[this.position];
    if (value === undefined) corrupt();
    this.position += 1;
    return value;
  }

  u16(): number {
    this.need(2);
    const low = this.bytes[this.position];
    const high = this.bytes[this.position + 1];
    if (low === undefined || high === undefined) corrupt();
    this.position += 2;
    return low | (high << 8);
  }

  i32(): number {
    this.need(4);
    const value = new DataView(this.bytes.buffer, this.bytes.byteOffset + this.position, 4).getInt32(0, true);
    this.position += 4;
    return value;
  }

  u32(): number {
    this.need(4);
    const value = new DataView(this.bytes.buffer, this.bytes.byteOffset + this.position, 4).getUint32(0, true);
    this.position += 4;
    return value;
  }

  f64(): number {
    this.need(8);
    const value = new DataView(this.bytes.buffer, this.bytes.byteOffset + this.position, 8).getFloat64(0, false);
    this.position += 8;
    return value;
  }

  bytesAt(count: number): Uint8Array {
    this.need(count);
    const value = this.bytes.subarray(this.position, this.position + count);
    this.position += count;
    return value;
  }

  text(count: number): string {
    return new TextDecoder().decode(this.bytesAt(count));
  }

  line(): string {
    const start = this.position;
    while (this.position < this.bytes.length && this.bytes[this.position] !== 10) this.position++;
    const value = new TextDecoder().decode(this.bytes.subarray(start, this.position));
    if (this.bytes[this.position] === 10) this.position++;
    return value;
  }
}

function bigIntValue(bytes: Uint8Array): number {
  let value = 0n;
  for (let index = bytes.length - 1; index >= 0; index--) value = (value << 8n) | BigInt(bytes[index] ?? 0);
  const bits = BigInt(bytes.length * 8);
  if (value >= 1n << (bits - 1n)) value -= 1n << bits;
  return Number(value);
}

function isMark(value: Py | undefined): value is PyMark {
  return typeof value === 'object' && value !== null && 'mark' in value;
}

function isObject(value: Py | undefined): value is PyObject {
  return typeof value === 'object' && value !== null && '__object' in value;
}

function isTensor(value: Py | undefined): value is PyTensor {
  return typeof value === 'object' && value !== null && '__tensor' in value;
}

function isStorage(value: Py | undefined): value is PyStorage {
  return typeof value === 'object' && value !== null && '__storage' in value;
}

function isGlobal(value: Py | undefined): value is PyGlobal {
  return typeof value === 'object' && value !== null && '__global' in value;
}

function isMap(value: Py | undefined): value is Map<Py, Py> {
  return value instanceof Map;
}

function isSet(value: Py | undefined): value is Set<Py> {
  return value instanceof Set;
}

function pop(stack: Py[]): Py {
  const value = stack.pop();
  if (value === undefined) throw new Error('The checkpoint pickle stack is malformed.');
  return value;
}

function markIndex(stack: Py[]): number {
  for (let index = stack.length - 1; index >= 0; index--) {
    if (isMark(stack[index]!)) return index;
  }
  throw new Error('The checkpoint pickle has an unmatched MARK.');
}

function popMark(stack: Py[]): Py[] {
  const index = markIndex(stack);
  const values = stack.slice(index + 1);
  stack.length = index;
  return values;
}

function pushObject(cls: PyGlobal, args: Py[]): PyObject {
  return { __object: true, cls, args, fields: new Map() };
}

function callGlobal(callable: PyGlobal, args: Py[]): Py {
  const name = callable.__global;
  if (name === 'collections.OrderedDict') {
    const output = new Map<Py, Py>();
    const source = args[0];
    if (Array.isArray(source)) {
      for (const pair of source) {
        if (Array.isArray(pair) && pair.length === 2) output.set(pair[0]!, pair[1]!);
      }
    }
    return output;
  }
  if (name === '__builtin__.set' || name === 'builtins.set') {
    return new Set((args[0] as Py[] | undefined) ?? []);
  }
  if (name === 'torch.Size') return (args[0] as Py[] | undefined) ?? [];
  if (name === 'torch._utils._rebuild_tensor' || name === 'torch._utils._rebuild_tensor_v2') {
    const storage = args[0];
    const offset = Number(args[1] ?? 0);
    const shape = (args[2] as Py[] | undefined)?.map((value) => Number(value)) ?? [];
    const stride = (args[3] as Py[] | undefined)?.map((value) => Number(value)) ?? [];
    if (!isStorage(storage)) throw new Error('A checkpoint tensor has no readable storage.');
    return { __tensor: true, storage, offset, shape, stride };
  }
  if (name === 'torch._utils._rebuild_parameter' || name === 'torch._utils._rebuild_parameter_with_state') {
    return args[0] ?? null;
  }
  if (/^torch\..*Storage$/.test(name)) {
    return {
      __storage: true,
      dtype: name.split('.').pop() ?? 'Storage',
      key: String(args[0] ?? ''),
      numel: Number(args[2] ?? 0),
    };
  }
  // Inert stand-in: never invoke an arbitrary pickle global.
  return { __global: name };
}

function persistentStorage(id: Py): PyStorage {
  if (!Array.isArray(id)) throw new Error('The checkpoint has a malformed persistent storage id.');
  const type = id[1];
  const key = id[2];
  const numel = Number(id[4] ?? 0);
  if (!isGlobal(type) || typeof key !== 'string') throw new Error('The checkpoint storage id is incomplete.');
  return { __storage: true, dtype: type.__global.split('.').pop() ?? 'Storage', key, numel };
}

function unpickle(bytes: Uint8Array): Py {
  const reader = new Reader(bytes);
  const stack: Py[] = [];
  const memo = new Map<number, Py>();
  let result: Py = null;
  let stopped = false;

  const add = (value: Py): void => {
    stack.push(value);
  };
  const top = (): Py => stack[stack.length - 1] ?? null;

  while (reader.position < bytes.length && !stopped) {
    const opcode = reader.u8();
    switch (opcode) {
      case 0x80: // PROTO
        reader.u8();
        break;
      case 0x95: // FRAME
        reader.bytesAt(8);
        break;
      case 0x2e: // STOP
        result = top();
        stopped = true;
        break;
      case 0x28: // MARK
        add(MARK);
        break;
      case 0x29: // EMPTY_TUPLE
        add([]);
        break;
      case 0x5d: // EMPTY_LIST
        add([]);
        break;
      case 0x7d: // EMPTY_DICT
        add(new Map());
        break;
      case 0x30: // POP
        pop(stack);
        break;
      case 0x4e: // NONE
        add(null);
        break;
      case 0x88: // NEWTRUE
        add(true);
        break;
      case 0x89: // NEWFALSE
        add(false);
        break;
      case 0x71: // BINPUT
        memo.set(reader.u8(), top());
        break;
      case 0x72: // LONG_BINPUT
        memo.set(reader.u32(), top());
        break;
      case 0x68: // BINGET
        add(memo.get(reader.u8()) ?? null);
        break;
      case 0x6a: // LONG_BINGET
        add(memo.get(reader.u32()) ?? null);
        break;
      case 0x94: // MEMOIZE
        memo.set(memo.size, top());
        break;
      case 0x58: // BINUNICODE
        add(reader.text(reader.u32()));
        break;
      case 0x8c: // SHORT_BINUNICODE
        add(reader.text(reader.u8()));
        break;
      case 0x8d: {
        // BINUNICODE8
        const length = Number(new DataView(bytes.buffer, bytes.byteOffset + reader.position, 8).getBigUint64(0, true));
        reader.position += 8;
        add(reader.text(length));
        break;
      }
      case 0x42: // BINBYTES
        add(Uint8Array.from(reader.bytesAt(reader.u32())));
        break;
      case 0x43: // SHORT_BINBYTES
        add(Uint8Array.from(reader.bytesAt(reader.u8())));
        break;
      case 0x54: // BINSTRING
        add(reader.text(reader.u32()));
        break;
      case 0x55: // SHORT_BINSTRING
        add(reader.text(reader.u8()));
        break;
      case 0x4a: // BININT
        add(reader.i32());
        break;
      case 0x4b: // BININT1
        add(reader.u8());
        break;
      case 0x4d: // BININT2
        add(reader.u16());
        break;
      case 0x47: // BINFLOAT
        add(reader.f64());
        break;
      case 0x8a: {
        // LONG1
        const length = reader.u8();
        add(bigIntValue(reader.bytesAt(length)));
        break;
      }
      case 0x8b: {
        // LONG4
        const length = reader.u32();
        add(bigIntValue(reader.bytesAt(length)));
        break;
      }
      case 0x63: {
        // GLOBAL
        const module = reader.line();
        const name = reader.line();
        add({ __global: `${module}.${name}` });
        break;
      }
      case 0x93: {
        // STACK_GLOBAL
        const name = pop(stack);
        const module = pop(stack);
        add({ __global: `${String(module)}.${String(name)}` });
        break;
      }
      case 0x81: {
        // NEWOBJ
        const args = pop(stack);
        const cls = pop(stack);
        if (!isGlobal(cls) || !Array.isArray(args)) throw new Error('The checkpoint has a malformed NEWOBJ.');
        add(pushObject(cls, args));
        break;
      }
      case 0x92: {
        // NEWOBJ_EX
        pop(stack); // kwargs
        const args = pop(stack);
        const cls = pop(stack);
        if (!isGlobal(cls) || !Array.isArray(args)) throw new Error('The checkpoint has a malformed NEWOBJ_EX.');
        add(pushObject(cls, args));
        break;
      }
      case 0x62: {
        // BUILD
        const state = pop(stack);
        const object = pop(stack);
        if (isObject(object)) {
          if (isMap(state)) {
            for (const [key, value] of state) object.fields.set(String(key), value);
          }
        }
        add(object);
        break;
      }
      case 0x52: {
        // REDUCE
        const args = pop(stack);
        const callable = pop(stack);
        if (!Array.isArray(args) || !isGlobal(callable)) {
          add(null);
          break;
        }
        add(callGlobal(callable, args));
        break;
      }
      case 0x51: {
        // BINPERSID
        add(persistentStorage(pop(stack)));
        break;
      }
      case 0x74: // TUPLE
        add(popMark(stack));
        break;
      case 0x85: // TUPLE1
        add([pop(stack)]);
        break;
      case 0x86: {
        // TUPLE2
        const second = pop(stack);
        add([pop(stack), second]);
        break;
      }
      case 0x87: {
        // TUPLE3
        const third = pop(stack);
        const second = pop(stack);
        add([pop(stack), second, third]);
        break;
      }
      case 0x6c: // LIST
        add(popMark(stack));
        break;
      case 0x64: {
        // DICT
        const values = popMark(stack);
        const map = new Map<Py, Py>();
        for (let index = 0; index + 1 < values.length; index += 2) map.set(values[index]!, values[index + 1]!);
        add(map);
        break;
      }
      case 0x61: {
        // APPEND
        const value = pop(stack);
        const list = top();
        if (Array.isArray(list)) list.push(value);
        break;
      }
      case 0x65: {
        // APPENDS
        const values = popMark(stack);
        const list = top();
        if (Array.isArray(list)) list.push(...values);
        break;
      }
      case 0x73: {
        // SETITEM
        const value = pop(stack);
        const key = pop(stack);
        const map = top();
        if (isMap(map)) map.set(key, value);
        break;
      }
      case 0x75: {
        // SETITEMS
        const values = popMark(stack);
        const map = top();
        if (isMap(map)) {
          for (let index = 0; index + 1 < values.length; index += 2) map.set(values[index]!, values[index + 1]!);
        }
        break;
      }
      case 0x8f: // EMPTY_SET
        add(new Set());
        break;
      case 0x90: {
        // ADDITEMS: the items above MARK are added to the set below it.
        const items = popMark(stack);
        const set = stack[stack.length - 1];
        if (isSet(set)) for (const item of items) set.add(item);
        break;
      }
      case 0x91: // FROZENSET
        add(new Set(popMark(stack)));
        break;
      default:
        throw new Error(`Unsupported pickle opcode 0x${opcode.toString(16)} at byte ${reader.position - 1}.`);
    }
  }
  if (!stopped) throw new Error('The checkpoint pickle has no STOP opcode.');
  return result;
}

function storageDtype(storage: PyStorage): EngineDType | 'float16' | 'float64' | 'int64' | 'uint8' {
  switch (storage.dtype) {
    case 'HalfStorage':
      return 'float16';
    case 'FloatStorage':
      return 'float32';
    case 'DoubleStorage':
      return 'float64';
    case 'LongStorage':
      return 'int64';
    case 'IntStorage':
      return 'int32';
    case 'ByteStorage':
    case 'BoolStorage':
      return 'uint8';
    default:
      return 'float32';
  }
}

function storageElementSize(type: ReturnType<typeof storageDtype>): number {
  switch (type) {
    case 'float16':
      return 2;
    case 'float64':
    case 'int64':
      return 8;
    case 'uint8':
      return 1;
    default:
      return 4;
  }
}

function readFloat16(bytes: Uint8Array, offset: number): number {
  const low = bytes[offset];
  const high = bytes[offset + 1];
  if (low === undefined || high === undefined) corrupt();
  const value = low | (high << 8);
  const sign = (value & 0x8000) === 0 ? 1 : -1;
  const exponent = (value >> 10) & 0x1f;
  const fraction = value & 0x03ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

/**
 * Read one tensor view from its storage. The pickle is untrusted: every shape,
 * stride and offset is checked against the storage bytes before a typed array
 * is allocated, so a hostile or truncated file cannot request gigabytes.
 */
function materializeTensor(zip: Record<string, Uint8Array>, tensor: PyTensor): Float32Array {
  const type = storageDtype(tensor.storage);
  const path = Object.keys(zip).find(
    (name) => name.endsWith(`/data/${tensor.storage.key}`) || name === `data/${tensor.storage.key}`,
  );
  const data = path ? zip[path] : undefined;
  if (!data) corrupt();
  const elementSize = storageElementSize(type);
  if (!Number.isSafeInteger(tensor.offset) || tensor.offset < 0) corrupt();
  if (tensor.shape.length !== tensor.stride.length) corrupt();
  const width = tensor.shape.length;
  let count = 1;
  let lastIndex = tensor.offset;
  for (let dimension = 0; dimension < width; dimension++) {
    const size = tensor.shape[dimension];
    const stride = tensor.stride[dimension];
    if (
      size === undefined ||
      stride === undefined ||
      !Number.isSafeInteger(size) ||
      !Number.isSafeInteger(stride) ||
      size < 0 ||
      stride < 0
    ) {
      corrupt();
    }
    count *= size;
    if (!Number.isSafeInteger(count)) corrupt();
    lastIndex += (size - 1) * stride;
    if (!Number.isSafeInteger(lastIndex)) corrupt();
  }
  if (data.byteLength % elementSize !== 0) corrupt();
  const capacity = data.byteLength / elementSize;
  if (count > 0) {
    if (lastIndex >= capacity) corrupt();
  } else if (tensor.offset > capacity) {
    corrupt();
  }
  const numel = tensor.storage.numel;
  if (!Number.isSafeInteger(numel) || numel < 0 || numel > capacity) corrupt();
  if (count > 0 && numel < lastIndex + 1) corrupt();
  if (count * Float32Array.BYTES_PER_ELEMENT > MAX_MATERIALIZED_BYTES) throw new Error(TOO_LARGE_MESSAGE);

  const output = new Float32Array(count);
  const coordinates = new Array<number>(width).fill(0);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  for (let index = 0; index < count; index++) {
    let source = tensor.offset;
    for (let dimension = 0; dimension < width; dimension++)
      source += coordinates[dimension]! * tensor.stride[dimension]!;
    if (type === 'float16') output[index] = readFloat16(data, source * 2);
    else if (type === 'float32') output[index] = view.getFloat32(source * 4, true);
    else if (type === 'float64') output[index] = view.getFloat64(source * 8, true);
    else if (type === 'int64') output[index] = Number(view.getBigInt64(source * 8, true));
    else if (type === 'int32') output[index] = view.getInt32(source * 4, true);
    else {
      const byte = data[source];
      if (byte === undefined) corrupt();
      output[index] = byte;
    }
    for (let dimension = width - 1; dimension >= 0; dimension--) {
      coordinates[dimension]! += 1;
      if (coordinates[dimension]! < tensor.shape[dimension]!) break;
      coordinates[dimension] = 0;
    }
  }
  return output;
}

function collectStateDict(root: Py): Map<string, PyTensor> {
  const output = new Map<string, PyTensor>();
  const seen = new Set<PyObject>();
  const visit = (value: Py, prefix: string): void => {
    if (isTensor(value)) {
      if (prefix) output.set(prefix, value);
      return;
    }
    if (!isObject(value) || seen.has(value)) return;
    seen.add(value);
    const modules = value.fields.get('_modules');
    if (isMap(modules)) {
      for (const [name, child] of modules) {
        const next = prefix ? `${prefix}.${String(name)}` : String(name);
        visit(child, next);
      }
    }
    for (const key of ['_parameters', '_buffers']) {
      const entries = value.fields.get(key);
      if (!isMap(entries)) continue;
      for (const [name, entry] of entries) {
        if (!isTensor(entry)) continue;
        output.set(prefix ? `${prefix}.${String(name)}` : String(name), entry);
      }
    }
  };
  visit(root, '');
  return output;
}

/**
 * Each `BatchNorm2d` module carries its own `eps`; Ultralytics uses 1e-3 but
 * PyTorch's default (and the classification checkpoints) use 1e-5. Folding with
 * the wrong value would not reproduce the checkpoint's fused weights.
 */
function collectBatchNormEps(root: Py): Map<string, number> {
  const output = new Map<string, number>();
  const seen = new Set<PyObject>();
  const visit = (value: Py, prefix: string): void => {
    if (!isObject(value) || seen.has(value)) return;
    seen.add(value);
    if (value.cls.__global.endsWith('BatchNorm2d')) {
      const eps = value.fields.get('eps');
      if (typeof eps === 'number' && Number.isFinite(eps) && eps >= 0) output.set(prefix, eps);
    }
    const modules = value.fields.get('_modules');
    if (isMap(modules)) {
      for (const [name, child] of modules) {
        const next = prefix ? `${prefix}.${String(name)}` : String(name);
        visit(child, next);
      }
    }
  };
  visit(root, '');
  return output;
}

function mapEntry(map: Py | undefined, key: string): Py | undefined {
  if (!isMap(map)) return undefined;
  for (const [entryKey, value] of map) {
    if (String(entryKey) === key) return value;
  }
  return undefined;
}

function numberEntry(map: Py | undefined, key: string): number | undefined {
  const value = mapEntry(map, key);
  return typeof value === 'number' ? value : undefined;
}

function stringEntry(map: Py | undefined, key: string): string | undefined {
  const value = mapEntry(map, key);
  return typeof value === 'string' ? value : undefined;
}

function arrayEntry(map: Py | undefined, key: string): Py[] | undefined {
  const value = mapEntry(map, key);
  return Array.isArray(value) ? value : undefined;
}

function mapLength(value: Py | undefined): number | undefined {
  return value instanceof Map ? value.size : undefined;
}

function labelsEntry(value: Py | undefined): string[] | undefined {
  if (!(value instanceof Map)) return undefined;
  const labels: string[] = [];
  for (const [key, label] of value) {
    const index = Number(key);
    if (!Number.isInteger(index) || typeof label !== 'string') continue;
    labels[index] = label;
  }
  return labels.filter((label) => typeof label === 'string' && label.length > 0);
}

/** Read the size letter (`n`/`s`/`m`/`l`/`x`) from an official template id. */
export function sizeFromTemplateId(templateId: string): EngineGraph['size'] {
  const match = /^yolo(?:v)?\d+([nsmlx])/.exec(templateId);
  if (!match) throw new Error(`Cannot read the model size from template "${templateId}".`);
  return match[1] as EngineGraph['size'];
}

export interface PtCheckpointInfo {
  templateId: string;
  /** The file-name hint, kept only when it differs from the YAML-derived id. */
  fallbackTemplateId?: string;
  family: EngineGraph['family'];
  size: EngineGraph['size'];
  task: EngineTask;
  numClasses: number;
  inputSize: number;
  keypoints?: { count: number; dims: 2 | 3 };
  labels?: string[];
  maskProtos?: { channels: number; height: number; width: number };
  semantic?: { classes: number; height: number; width: number };
  depth?: { height: number; width: number };
  stateDict: Map<string, Float32Array>;
  shapes: Map<string, number[]>;
  /** BatchNorm epsilon by module path (e.g. `model.0.bn`). */
  bnEps: Map<string, number>;
}

function templateIdFromName(name: string): string | null {
  const lower = name.toLowerCase();
  const match = lower.match(
    /(yolov5[nsmlx]u|yolov8[nsmlx]|yolo11[nsmlx]|yolo26[nsmlx])(?:-(pose|seg|obb|cls|sem|depth))?/,
  );
  if (!match?.[1]) return null;
  let id = match[1];
  if (id.startsWith('yolov5') && !id.endsWith('u')) id = `${id}u`;
  if (match[2]) id = `${id}-${match[2]}`;
  return id;
}

function templateIdFromYaml(value: string): string | null {
  return templateIdFromName(value.replace(/\\/g, '/').split('/').pop() ?? value);
}

function yamlModuleNames(value: Py | undefined): string[] {
  const names: string[] = [];
  const visit = (entry: Py | undefined): void => {
    if (Array.isArray(entry)) {
      for (const item of entry) if (typeof item === 'string') names.push(item);
      for (const item of entry) if (Array.isArray(item)) visit(item);
      return;
    }
    if (isMap(entry)) for (const item of entry.values()) visit(item);
  };
  visit(value);
  return names;
}

function inferTemplateFromYaml(yaml: Py | undefined): string | null {
  const modules = yamlModuleNames(yaml);
  const has = (name: string): boolean => modules.some((entry) => entry.toLowerCase() === name.toLowerCase());
  const family =
    has('C3k2') || has('C2PSA')
      ? numberEntry(yaml, 'end2end') === 1 || mapEntry(yaml, 'end2end') === true
        ? 'yolo26'
        : 'yolo11'
      : has('C2f')
        ? 'yolov8'
        : has('C3') && has('SPPF')
          ? 'yolov5'
          : null;
  if (!family) return null;
  const explicitScale = stringEntry(yaml, 'scale');
  const depth = numberEntry(yaml, 'depth_multiple');
  const width = numberEntry(yaml, 'width_multiple');
  const scale =
    explicitScale ??
    (depth === 0.33 && width === 0.25
      ? 'n'
      : depth === 0.33 && width === 0.5
        ? 's'
        : depth === 0.67 && width === 0.75
          ? 'm'
          : depth === 1 && width === 1
            ? 'l'
            : depth === 1 && width === 1.25
              ? 'x'
              : null);
  if (!scale) return null;
  return family === 'yolov5' ? `yolov5${scale}u` : `${family}${scale}`;
}

const TASK_TEMPLATE_SUFFIX: Record<EngineTask, string> = {
  detect: '',
  pose: '-pose',
  obb: '-obb',
  segment: '-seg',
  classify: '-cls',
  semantic: '-sem',
  depth: '-depth',
};

function templateIdForTask(templateId: string | null, task: EngineTask): string | null {
  if (!templateId) return null;
  const suffix = TASK_TEMPLATE_SUFFIX[task];
  return suffix && !templateId.endsWith(suffix) ? `${templateId}${suffix}` : templateId;
}

/**
 * Inflate the archive while refusing entries that declare impossible sizes.
 * fflate allocates `originalSize` before inflating, so the check has to happen
 * in the filter rather than after `unzipSync` returns.
 */
function unzipCheckpoint(bytes: Uint8Array): Record<string, Uint8Array> {
  let rejected = false;
  let declaredBytes = 0;
  try {
    const zip = unzipSync(bytes, {
      filter: (file) => {
        const impossible =
          !Number.isFinite(file.originalSize) ||
          file.originalSize < 0 ||
          file.originalSize > MAX_CHECKPOINT_BYTES ||
          (file.compression === 0 && file.originalSize !== file.size) ||
          (file.compression !== 0 && file.originalSize > Math.max(file.size, 1) * MAX_DEFLATE_RATIO);
        declaredBytes += file.originalSize;
        if (impossible || declaredBytes > MAX_ARCHIVE_BYTES) {
          rejected = true;
          return false;
        }
        return true;
      },
    });
    if (rejected) corrupt();
    return zip;
  } catch (error) {
    if (error instanceof CorruptCheckpointError) throw error;
    corrupt();
  }
}

export function inspectPtCheckpoint(buffer: ArrayBuffer, sourceName: string): PtCheckpointInfo {
  if (buffer.byteLength > MAX_CHECKPOINT_BYTES) {
    throw new Error('This .pt file is too large for the browser checkpoint reader (max 512 MB).');
  }
  const bytes = new Uint8Array(buffer);
  if (bytes[0] !== 0x50 || bytes[1] !== 0x4b) {
    throw new Error('This is not a ZIP-based PyTorch .pt checkpoint.');
  }
  const zip = unzipCheckpoint(bytes);
  const pickleName = Object.keys(zip).find((name) => name.endsWith('/data.pkl') || name === 'data.pkl');
  if (!pickleName) throw new Error('The .pt archive has no data.pkl.');
  const pickleBytes = zip[pickleName];
  if (!pickleBytes) throw new Error('The .pt archive has no data.pkl.');
  let root: Py;
  try {
    root = unpickle(pickleBytes);
  } catch (error) {
    if (error instanceof CorruptCheckpointError) throw error;
    corrupt();
  }
  if (!isMap(root)) throw new Error('The .pt top-level object is not a checkpoint dictionary.');
  // Ultralytics loads `ckpt.get("ema") or ckpt["model"]`; a user's `best.pt`
  // therefore runs the EMA weights, not the raw last-epoch copy.
  const ema = mapEntry(root, 'ema');
  const model = isObject(ema) ? ema : mapEntry(root, 'model');
  if (!isObject(model)) throw new Error('The .pt archive has no serialized model object.');
  const className = model.cls.__global;
  const task: EngineTask = className.endsWith('PoseModel')
    ? 'pose'
    : className.endsWith('OBBModel')
      ? 'obb'
      : className.endsWith('SemanticSegmentationModel')
        ? 'semantic'
        : className.endsWith('SegmentationModel')
          ? 'segment'
          : className.endsWith('ClassificationModel')
            ? 'classify'
            : className.endsWith('DepthModel')
              ? 'depth'
              : 'detect';
  if (!className.endsWith('DetectionModel') && task === 'detect') {
    throw new Error(
      `Direct .pt loading currently supports official detection/pose/OBB/segmentation/classification/semantic/depth models; found ${className}.`,
    );
  }
  const yaml = model.fields.get('yaml');
  const yamlFile = stringEntry(yaml, 'yaml_file') ?? stringEntry(model.fields, 'yaml_file') ?? '';
  // The checkpoint's own YAML names the architecture it was built from; the
  // file name is user-controlled and only a fallback (and a retry hint).
  const yamlTemplateId = templateIdForTask(templateIdFromYaml(yamlFile) ?? inferTemplateFromYaml(yaml), task);
  const nameTemplateId = templateIdForTask(templateIdFromName(sourceName), task);
  const templateId = yamlTemplateId ?? nameTemplateId;
  if (!templateId) {
    throw new Error(
      'Could not identify the YOLO family and size from this .pt file. Only official Ultralytics checkpoints are supported; rename the file to its official name (for example yolo11n.pt).',
    );
  }
  const fallbackTemplateId = nameTemplateId && nameTemplateId !== templateId ? nameTemplateId : undefined;
  const nameCount = mapLength(model.fields.get('names'));
  const declaredNc = numberEntry(model.fields, 'nc') ?? numberEntry(yaml, 'nc');
  let modelNc: number;
  let keypoints: { count: number; dims: 2 | 3 } | undefined;
  if (task === 'pose') {
    modelNc = 1;
    const shape = arrayEntry(model.fields, 'kpt_shape') ?? arrayEntry(yaml, 'kpt_shape');
    const count = Number(shape?.[0] ?? 17);
    const dims = Number(shape?.[1] ?? 3) === 2 ? 2 : 3;
    const foundNc = declaredNc ?? nameCount ?? 1;
    if (foundNc !== 1 || count !== 17) {
      throw new Error(
        `Direct .pt loading currently supports the official pose checkpoints (1 class, 17 keypoints); found ${foundNc} classes and ${count} keypoints.`,
      );
    }
    keypoints = { count: 17, dims };
  } else if (task === 'depth') {
    modelNc = 1;
    const foundNc = declaredNc ?? nameCount ?? 1;
    if (foundNc !== 1) {
      throw new Error(
        `Direct .pt loading currently supports the official 1-class depth checkpoints; found ${foundNc} classes.`,
      );
    }
  } else if (task === 'obb') {
    modelNc = nameCount ?? declaredNc ?? 15;
  } else if (task === 'segment' || task === 'classify' || task === 'semantic') {
    modelNc = nameCount ?? declaredNc ?? (task === 'semantic' ? 19 : 80);
  } else {
    modelNc = declaredNc ?? 80;
  }
  const args = model.fields.get('args');
  const inputSize = task === 'classify' ? (numberEntry(args, 'imgsz') ?? numberEntry(yaml, 'imgsz') ?? 224) : 640;
  if (task === 'detect' && modelNc !== 80) {
    throw new Error(
      `Direct .pt loading currently supports the official 80-class detection checkpoints; found ${modelNc} classes.`,
    );
  }
  const checkpointLabels = labelsEntry(model.fields.get('names'));
  const labels =
    task === 'pose'
      ? ['person']
      : task === 'depth'
        ? ['depth']
        : task === 'detect'
          ? checkpointLabels && checkpointLabels.length === modelNc
            ? checkpointLabels
            : modelNc === COCO_CLASSES.length
              ? COCO_CLASSES.slice()
              : []
          : (checkpointLabels ?? []);
  const stateDict = new Map<string, Float32Array>();
  const shapes = new Map<string, number[]>();
  let materializedBytes = 0;
  for (const [name, tensor] of collectStateDict(model)) {
    const values = materializeTensor(zip, tensor);
    materializedBytes += values.byteLength;
    if (materializedBytes > MAX_MATERIALIZED_BYTES) throw new Error(TOO_LARGE_MESSAGE);
    stateDict.set(name, values);
    shapes.set(name, tensor.shape);
  }
  const family: EngineGraph['family'] = templateId.startsWith('yolov5')
    ? 'v5u'
    : templateId.startsWith('yolov8')
      ? 'v8'
      : templateId.startsWith('yolo11')
        ? 'v11'
        : 'v26';
  const size = sizeFromTemplateId(templateId);
  return {
    templateId,
    ...(fallbackTemplateId ? { fallbackTemplateId } : {}),
    family,
    size,
    task,
    numClasses: modelNc,
    inputSize,
    keypoints,
    labels,
    maskProtos: undefined,
    stateDict,
    shapes,
    bnEps: collectBatchNormEps(model),
  };
}

interface PtTemplate {
  format: 'yolo-engine-template/1';
  modelId: string;
  family: EngineGraph['family'];
  size: EngineGraph['size'];
  numClasses: number;
  inputSize: number;
  outputLayout: 'raw' | 'end2end';
  task?: EngineTask;
  keypoints?: { count: number; dims: 2 | 3 };
  maskProtos?: { channels: number; height: number; width: number };
  semantic?: { classes: number; height: number; width: number };
  depth?: { height: number; width: number };
  labels?: string[];
  inputName: string;
  outputNames: string[];
  nodes: EngineGraph['nodes'];
  initializers: EngineTensorInfo[];
  constants: Record<string, string>;
}

function base64Bytes(value: string): Uint8Array {
  const binary = atob(value);
  const output = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index++) output[index] = binary.charCodeAt(index);
  return output;
}

function elementBytes(dtype: EngineDType): number {
  return dtype === 'bool' ? 1 : dtype === 'int64' ? 8 : 4;
}

function writeTensor(
  view: DataView,
  offset: number,
  dtype: EngineDType,
  values: Float32Array,
  expected: number,
  name: string,
): void {
  if (values.length !== expected) {
    throw new Error(
      `Checkpoint tensor "${name}" has ${values.length} values but the template expects ${expected}. ` +
        'This .pt does not match the bundled architecture.',
    );
  }
  for (let index = 0; index < values.length; index++) {
    if (dtype === 'float32') view.setFloat32(offset + index * 4, values[index]!, true);
    else if (dtype === 'int32') view.setInt32(offset + index * 4, Math.trunc(values[index]!), true);
    else if (dtype === 'int64') view.setBigInt64(offset + index * 8, BigInt(Math.trunc(values[index]!)), true);
    else view.setUint8(offset + index, values[index] ? 1 : 0);
  }
}

function tensorFor(name: string, state: PtCheckpointInfo): Float32Array {
  const exact = state.stateDict.get(name);
  if (exact) return exact;
  throw new Error(`The .pt checkpoint is missing weight tensor "${name}".`);
}

export function fuseBatchNorm(
  weightName: string,
  biasName: string | null,
  state: PtCheckpointInfo,
): { weight: Float32Array; bias: Float32Array } {
  const weight = tensorFor(weightName, state);
  const prefix = weightName.slice(0, -'.conv.weight'.length);
  const bnPrefix = `${prefix}.bn`;
  const gamma = state.stateDict.get(`${bnPrefix}.weight`);
  const beta = state.stateDict.get(`${bnPrefix}.bias`);
  const mean = state.stateDict.get(`${bnPrefix}.running_mean`);
  const variance = state.stateDict.get(`${bnPrefix}.running_var`);
  if (!gamma || !beta || !mean || !variance) {
    return { weight, bias: biasName ? (state.stateDict.get(biasName) ?? new Float32Array()) : new Float32Array() };
  }
  const epsilon = state.bnEps.get(bnPrefix) ?? DEFAULT_BN_EPSILON;
  const channels = gamma.length;
  const scale = new Float32Array(channels);
  for (let index = 0; index < channels; index++) {
    scale[index] = gamma[index]! / Math.sqrt((variance[index] ?? 0) + epsilon);
  }
  const fusedWeight = new Float32Array(weight.length);
  const perChannel = weight.length / channels;
  for (let index = 0; index < weight.length; index++) {
    const channel = Math.floor(index / perChannel);
    fusedWeight[index] = (weight[index] ?? 0) * (scale[channel] ?? 1);
  }
  const convBias = biasName ? state.stateDict.get(biasName) : undefined;
  const fusedBias = new Float32Array(channels);
  for (let index = 0; index < channels; index++) {
    fusedBias[index] = ((convBias?.[index] ?? 0) - (mean[index] ?? 0)) * (scale[index] ?? 1) + (beta[index] ?? 0);
  }
  return { weight: fusedWeight, bias: fusedBias };
}

export interface ImportedPtGraph {
  graph: EngineGraph;
  weights: ArrayBuffer;
  info: PtCheckpointInfo;
}

async function loadTemplate(templateBase: string, templateId: string): Promise<PtTemplate> {
  const response = await fetch(`${templateBase}/${templateId}.json`);
  if (!response.ok) {
    throw new Error(`No graph template is bundled for ${templateId} (HTTP ${response.status}).`);
  }
  const template = (await response.json()) as PtTemplate;
  if (template.format !== 'yolo-engine-template/1') throw new Error('Unsupported engine template format.');
  return template;
}

/** A template whose class count, size or tensor lengths disagree with the file. */
function isTemplateMismatch(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  return (
    error.message.startsWith('Checkpoint tensor "') ||
    error.message.startsWith('The checkpoint (') ||
    error.message.startsWith('Template ')
  );
}

function buildImportedGraph(info: PtCheckpointInfo, template: PtTemplate, templateId: string): ImportedPtGraph {
  if (template.numClasses !== info.numClasses || template.inputSize !== info.inputSize) {
    throw new Error(
      `The checkpoint (${info.numClasses} classes, ${info.inputSize}px) does not match template ${template.modelId}.`,
    );
  }
  if ((template.task ?? 'detect') !== info.task) {
    throw new Error(`Template ${template.modelId} is for ${template.task ?? 'detect'}, not ${info.task}.`);
  }
  const initializers: EngineTensorInfo[] = [];
  let totalBytes = 0;
  for (const source of template.initializers) {
    const alignment = source.dtype === 'int64' ? 8 : 4;
    totalBytes = Math.ceil(totalBytes / alignment) * alignment;
    initializers.push({ ...source, offset: totalBytes });
    totalBytes += source.length * (source.dtype === 'bool' ? 1 : source.dtype === 'int64' ? 8 : 4);
  }
  const weights = new Uint8Array(Math.ceil(totalBytes / 8) * 8);
  const view = new DataView(weights.buffer);
  for (const source of template.initializers) {
    const target = initializers.find((entry) => entry.name === source.name);
    if (!target) throw new Error(`Template initializer "${source.name}" was lost.`);
    if (source.trainable && source.name.endsWith('.conv.weight')) {
      const biasName = source.name.replace(/\.conv\.weight$/, '.conv.bias');
      const fused = fuseBatchNorm(source.name, biasName, info);
      writeTensor(view, target.offset, source.dtype, fused.weight, target.length, source.name);
      const biasTarget = initializers.find((entry) => entry.name === biasName);
      if (biasTarget) writeTensor(view, biasTarget.offset, biasTarget.dtype, fused.bias, biasTarget.length, biasName);
      continue;
    }
    if (source.trainable && source.name.endsWith('.conv.bias')) {
      // Already written by the matching weight branch; a standalone bias may
      // still need the exact state value.
      const value = info.stateDict.get(source.name);
      if (value) writeTensor(view, target.offset, source.dtype, value, target.length, source.name);
      continue;
    }
    if (source.trainable) {
      const value = tensorFor(source.name, info);
      writeTensor(view, target.offset, source.dtype, value, target.length, source.name);
      continue;
    }
    const constant = template.constants[source.name];
    if (!constant) throw new Error(`Template constant "${source.name}" is missing.`);
    const constantBytes = base64Bytes(constant);
    const expectedBytes = target.length * elementBytes(target.dtype);
    if (constantBytes.byteLength !== expectedBytes) {
      throw new Error(
        `Template constant "${source.name}" is ${constantBytes.byteLength} bytes but expects ${expectedBytes}.`,
      );
    }
    weights.set(constantBytes, target.offset);
  }
  if (template.labels && template.labels.length === info.numClasses) info.labels = template.labels;
  const modelId = `pt-${templateId}-${Date.now().toString(36)}`;
  const graph: EngineGraph = {
    format: 'yolo-engine/1',
    modelId,
    family: template.family,
    size: template.size,
    numClasses: template.numClasses,
    inputSize: template.inputSize,
    outputLayout: template.outputLayout,
    task: template.task ?? info.task,
    keypoints: template.keypoints ?? info.keypoints,
    maskProtos: template.maskProtos ?? info.maskProtos,
    semantic: template.semantic ?? info.semantic,
    depth: template.depth ?? info.depth,
    inputName: template.inputName,
    outputNames: template.outputNames,
    nodes: template.nodes,
    initializers,
    weightParts: ['weights.bin'],
    weightBytes: weights.byteLength,
  };
  return { graph, weights: weights.buffer, info };
}

export async function importPtCheckpoint(
  buffer: ArrayBuffer,
  sourceName: string,
  // Base-aware: a subpath deployment (PUBLIC_BASE) serves assets under its
  // prefix, and a root-absolute path would 404 every template.
  templateBase = `${import.meta.env.BASE_URL}engine/templates`,
): Promise<ImportedPtGraph> {
  const info = inspectPtCheckpoint(buffer, sourceName);
  const template = await loadTemplate(templateBase, info.templateId);
  try {
    return buildImportedGraph(info, template, info.templateId);
  } catch (error) {
    // A renamed file can point at the wrong size; the YAML id already won, but
    // retry it explicitly (and the file-name hint only as the last resort)
    // before reporting an architecture mismatch.
    const fallbackId = info.fallbackTemplateId ?? templateIdForTask(templateIdFromName(sourceName), info.task);
    if (!fallbackId || fallbackId === info.templateId || !isTemplateMismatch(error)) throw error;
    const fallback = await loadTemplate(templateBase, fallbackId);
    const result = buildImportedGraph(info, fallback, fallbackId);
    info.templateId = fallbackId;
    return result;
  }
}

export const PT_COCO_LABELS = COCO_CLASSES;
