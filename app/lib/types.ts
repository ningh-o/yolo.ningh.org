/**
 * Domain types shared by the model zoo, the playground and the inference
 * worker. Everything here is persisted in IndexedDB or passed between Web
 * Workers; keep it structured-clone friendly.
 */

/**
 * What a model labels. The values match the engine graph's task adapter, so a
 * task head and its labels can be compared without a translation table.
 */
export type DatasetTask = 'detect' | 'pose' | 'segment' | 'obb' | 'classify' | 'semantic' | 'depth';

export type DecoderKind = 'auto' | 'yolov5' | 'yolov8' | 'end2end';

export interface PoseKeypoint {
  x: number;
  y: number;
  score: number;
}

export interface SegmentationMask {
  data: Uint8Array;
  width: number;
  height: number;
  /** Mask cells are in this proto resolution; 1 means foreground. */
  threshold: number;
  /**
   * Source-frame pixel region the mask grid covers. Present on playground
   * predictions: the mask is cropped to the instance box in proto space, so
   * the renderer stretches it over exactly this rectangle.
   */
  srcRect?: { x: number; y: number; w: number; h: number };
}

export interface ObbBox {
  cx: number;
  cy: number;
  w: number;
  h: number;
  angle: number;
  corners: Array<{ x: number; y: number }>;
}

export interface Detection {
  cls: number;
  label: string;
  conf: number;
  /** Pixel coordinates in the source frame, top-left origin. */
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  trackId?: number;
  /** Present for pose predictions; pixel coordinates in the source frame. */
  keypoints?: PoseKeypoint[];
  /** Present for oriented boxes; coordinates are in the source frame. */
  obb?: ObbBox;
  mask?: SegmentationMask;
}

export interface InferenceTiming {
  preprocessMs: number;
  inferenceMs: number;
  postprocessMs: number;
  totalMs: number;
}

/** A top classification result: the class index, its name and the score. */
export interface ClassScore {
  cls: number;
  label: string;
  score: number;
}

/** Per-pixel class indices on a grid aligned with the source frame. */
export interface DenseClassMap {
  width: number;
  height: number;
  data: Uint8Array;
}

/** Per-pixel relative depth quantised to 0-255, aligned with the source frame. */
export interface DenseDepthMap {
  width: number;
  height: number;
  data: Uint8Array;
}

/**
 * What a task head returns beyond box detections. Pose, OBB and instance
 * segmentation ride on `detections` (keypoints / obb / mask attachments), so
 * the extras cover only the heads with nothing box-shaped to report.
 */
export type TaskExtras =
  | { kind: 'cls'; top: ClassScore[] }
  | { kind: 'sem'; map: DenseClassMap }
  | { kind: 'depth'; map: DenseDepthMap };

export interface InferenceResult {
  detections: Detection[];
  /** Present when the resident model is a cls / semantic / depth head. */
  extras?: TaskExtras;
  width: number;
  height: number;
  timing: InferenceTiming;
  backend: string;
}

export interface DetectOptions {
  conf: number;
  iou: number;
  maxDet?: number;
  classes?: number[];
}

export interface RuntimePresetModel {
  id: string;
  family: 'yolov5' | 'yolov8' | 'yolo11' | 'yolo26';
  label: string;
  size: 'n' | 's' | 'm' | 'l' | 'x';
  /** Square model input size. */
  inputSize: number;
  decoder: Exclude<DecoderKind, 'auto'>;
  paramsM: number;
  gflops: number;
  map5095: number;
  speedMs?: number;
  /** LiteRT file name inside `litert/`. */
  file: string;
  /** Direct download of the original Ultralytics checkpoint. */
  ptUrl: string;
  license: string;
  note?: string;
}

export type ModelRef = { kind: 'preset'; id: string } | { kind: 'local'; id: string };

export interface LoadedModelInfo {
  ref: ModelRef;
  name: string;
  labels: string[];
  inputSize: number;
  decoder: Exclude<DecoderKind, 'auto'>;
  backend: 'webgpu' | 'wasm';
  loadMs: number;
}

export interface DetectionEvent {
  type: 'detections';
  detections: Detection[];
  timing: InferenceTiming;
  width: number;
  height: number;
}
