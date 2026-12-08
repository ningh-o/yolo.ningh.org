/**
 * Portable graph format shared by the Python exporter and the browser runtime.
 *
 * The format intentionally keeps the ONNX tensor layout. The runtime is
 * responsible for translating ONNX conventions (NCHW, OIHW filters, explicit
 * pads) to TensorFlow.js conventions at operation boundaries.
 */

export type EngineDType = 'float32' | 'int32' | 'int64' | 'bool';

export type EngineTask = 'detect' | 'pose' | 'segment' | 'obb' | 'classify' | 'semantic' | 'depth';

export type EngineAttrValue = number | string | boolean | number[] | string[];

export interface EngineTensorInfo {
  name: string;
  dims: number[];
  dtype: EngineDType;
  /** Byte offset into the concatenated weight blob. */
  offset: number;
  /** Number of elements, not bytes. */
  length: number;
  /**
   * True for tensors whose values come from the checkpoint's state dict and
   * are re-read on every import; false for constants baked into the template.
   */
  trainable: boolean;
}

export interface EngineNode {
  opType: string;
  name: string;
  inputs: string[];
  outputs: string[];
  attrs: Record<string, EngineAttrValue>;
}

export interface EngineGraph {
  format: 'yolo-engine/1';
  modelId: string;
  family: 'v5u' | 'v8' | 'v11' | 'v26';
  size: 'n' | 's' | 'm' | 'l' | 'x';
  /** Number of classes emitted by the graph. */
  numClasses: number;
  /** Fixed square input size of the exported graph. */
  inputSize: number;
  /** Optional detection adapter; raw YOLO is the default. */
  outputLayout?: 'raw' | 'end2end';
  /** Task adapter; omitted means classic detection. */
  task?: EngineTask;
  /** Pose metadata, required when task === 'pose'. */
  keypoints?: { count: number; dims: 2 | 3 };
  /** Proto-mask metadata, required when task === 'segment'. */
  maskProtos?: { channels: number; height: number; width: number };
  semantic?: { classes: number; height: number; width: number };
  depth?: { height: number; width: number };
  labels?: string[];
  inputName: string;
  outputNames: string[];
  nodes: EngineNode[];
  initializers: EngineTensorInfo[];
  /** Weight-blob parts, relative to the graph URL directory. */
  weightParts: string[];
  /** Total bytes in the concatenated weight blob. */
  weightBytes: number;
}

export interface EngineModelManifestEntry {
  modelId: string;
  family: EngineGraph['family'];
  size: EngineGraph['size'];
  numClasses: number;
  inputSize: number;
  graphBytes: number;
  weightBytes: number;
  /** Number of downloadable parts; all parts are required. */
  weightParts: number;
  sha256?: string;
  /**
   * Annotation task. Omitted for the bundled detection graphs, which predate
   * the field; a task entry also needs `labels`.
   */
  task?: EngineTask;
  /**
   * Class names in graph order. The inference adapter requires one label per
   * output class, and a task graph's list is not COCO (1000 ImageNet names for
   * `-cls`, 15 DOTA names for `-obb`, 19 semantic classes, one for pose/depth).
   */
  labels?: string[];
  /**
   * Cache key used by `prepare-engine-assets` to decide whether a graph is
   * still current: the importer version plus a hash of its template.
   */
  cacheKey?: string;
}

export interface EngineManifest {
  format: 'yolo-engine-manifest/1';
  models: EngineModelManifestEntry[];
}

/** Browser execution backend. WebGL is optional and never preferred. */
export type EngineBackendName = 'webgpu' | 'wasm' | 'webgl' | 'cpu';

export interface EngineModelOptions {
  /** Graph JSON as returned by the exporter. */
  graph: EngineGraph;
  /** Concatenated weight parts. */
  weights: ArrayBuffer;
  /** Base URL used to resolve weight parts when loading from a URL. */
  baseUrl?: string;
}
