/**
 * Pure playground helpers: viewport mapping, source decisions, class
 * filtering, rolling frame rate, keyboard mapping and query parsing. Nothing
 * here touches the DOM, the worker or IndexedDB, so every rule in this file is
 * unit tested without a canvas.
 */

import { isTaskModelId, type LitertTask } from '@/lib/inference/litert-assets';
import { findPreset, findPresetByFile } from '@/lib/model-catalog';
import type { Detection, RuntimePresetModel } from '@/lib/types';
import type { ModelSelection } from './detector';

/** Smallest YOLO11 export that ships with the site. */
export const DEFAULT_PRESET_ID = 'yolo11n';

export const DEFAULT_MAX_DETECTIONS = 100;
/** Dense aerial OBB scenes become unreadable when every label is allowed through. */
export const OBB_DEFAULT_MAX_DETECTIONS = 40;

export function defaultMaxDetections(task: LitertTask): number {
  return task === 'obb' ? OBB_DEFAULT_MAX_DETECTIONS : DEFAULT_MAX_DETECTIONS;
}

/**
 * Carry an untouched default across a task switch, but preserve a non-default
 * value. This keeps dense OBB demos readable without lowering the cap for
 * detection or overwriting a non-default setting.
 */
export function maxDetectionsForTaskChange(current: number, previous: LitertTask, next: LitertTask): number {
  if (previous === next || current !== defaultMaxDetections(previous)) return current;
  return defaultMaxDetections(next);
}

export type SourceKind = 'image' | 'video' | 'webcam';
export type Facing = 'user' | 'environment';

export interface ContainRect {
  x: number;
  y: number;
  w: number;
  h: number;
  scale: number;
}

/**
 * Largest aspect-preserving rectangle inside the destination box. All values
 * are in destination pixels (the canvas backing store, so device pixels).
 */
export function containRect(srcWidth: number, srcHeight: number, dstWidth: number, dstHeight: number): ContainRect {
  if (srcWidth <= 0 || srcHeight <= 0 || dstWidth <= 0 || dstHeight <= 0) {
    return { x: 0, y: 0, w: 0, h: 0, scale: 0 };
  }
  const scale = Math.min(dstWidth / srcWidth, dstHeight / srcHeight);
  const w = srcWidth * scale;
  const h = srcHeight * scale;
  return { x: (dstWidth - w) / 2, y: (dstHeight - h) / 2, w, h, scale };
}

/**
 * Map a detection from source pixels onto the contain rectangle. A mirrored
 * frame (front camera) is flipped by the renderer, so its boxes flip too.
 */
export function projectBox(
  det: Detection,
  rect: ContainRect,
  mirrored: boolean,
): { x1: number; y1: number; x2: number; y2: number } {
  const left = mirrored ? rect.x + rect.w - det.x2 * rect.scale : rect.x + det.x1 * rect.scale;
  const right = mirrored ? rect.x + rect.w - det.x1 * rect.scale : rect.x + det.x2 * rect.scale;
  return {
    x1: left,
    y1: rect.y + det.y1 * rect.scale,
    x2: right,
    y2: rect.y + det.y2 * rect.scale,
  };
}

/** Overlay caption: optional track id, class name and rounded confidence. */
export function boxLabel(det: Detection, withTrackId: boolean, displayLabel?: string): string {
  const id = withTrackId && det.trackId !== undefined ? `#${det.trackId} ` : '';
  return `${id}${displayLabel ?? det.label} ${Math.round(det.conf * 100)}%`;
}

/** Map a source-frame point onto the contain rectangle (mirroring included). */
export function projectPoint(x: number, y: number, rect: ContainRect, mirrored: boolean): { x: number; y: number } {
  return {
    x: mirrored ? rect.x + rect.w - x * rect.scale : rect.x + x * rect.scale,
    y: rect.y + y * rect.scale,
  };
}

/**
 * Only the front camera is mirrored. A rear camera, a video file and a still
 * image are shown as recorded so boxes stay readable against the scene.
 */
export function shouldMirror(kind: SourceKind | null, facing: Facing): boolean {
  return kind === 'webcam' && facing === 'user';
}

export function mirroredFacing(facing: Facing): Facing {
  return facing === 'user' ? 'environment' : 'user';
}

/** Live sources run continuously; a still image is inferred once per change. */
export function isLiveSource(kind: SourceKind): boolean {
  return kind === 'video' || kind === 'webcam';
}

export function sourceKindForMime(mime: string): 'image' | 'video' | null {
  if (mime.startsWith('image/')) return 'image';
  if (mime.startsWith('video/')) return 'video';
  return null;
}

/**
 * Classes handed to the detector. `null` means "no filter" so the worker is
 * not asked to walk a list every frame; an empty array means every class is
 * hidden and inference can be skipped.
 */
export function activeClassFilter(labelCount: number, hidden: ReadonlySet<number>): number[] | null {
  if (hidden.size === 0) return null;
  const active: number[] = [];
  for (let cls = 0; cls < labelCount; cls++) {
    if (!hidden.has(cls)) active.push(cls);
  }
  return active;
}

export function filterDetections(detections: readonly Detection[], hidden: ReadonlySet<number>): Detection[] {
  if (hidden.size === 0) return detections.slice();
  return detections.filter((det) => !hidden.has(det.cls));
}

export function sortByConfidence(detections: readonly Detection[]): Detection[] {
  return [...detections].sort((a, b) => b.conf - a.conf);
}

/**
 * Rolling detection rate. Timestamps are completion times, so the number is
 * the throughput a user actually sees, not the requestAnimationFrame rate.
 */
export class FpsMeter {
  private timestamps: number[] = [];

  constructor(private readonly windowMs = 1500) {}

  record(now: number): void {
    this.timestamps.push(now);
    this.prune(now);
  }

  fps(now: number): number {
    this.prune(now);
    if (this.timestamps.length < 2) return 0;
    const first = this.timestamps[0]!;
    const last = this.timestamps[this.timestamps.length - 1]!;
    const span = last - first;
    if (span <= 0) return 0;
    return ((this.timestamps.length - 1) / span) * 1000;
  }

  reset(): void {
    this.timestamps = [];
  }

  private prune(now: number): void {
    while (this.timestamps.length > 0 && now - this.timestamps[0]! > this.windowMs) {
      this.timestamps.shift();
    }
  }
}

export function formatMs(value: number, digits = 1): string {
  if (!Number.isFinite(value) || value < 0) return '—';
  return `${value.toFixed(digits)} ms`;
}

export type PlaygroundCommand = 'toggle-pause' | 'reset' | 'snapshot';

export interface KeyboardInput {
  key: string;
  target: EventTarget | null;
  metaKey?: boolean;
  ctrlKey?: boolean;
  altKey?: boolean;
}

const TEXT_ENTRY_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT']);

/**
 * Space toggles pause, R resets and S saves a snapshot — except while the user
 * is typing or a button already owns the key.
 */
export function keyboardCommand(input: KeyboardInput): PlaygroundCommand | null {
  if (input.metaKey || input.ctrlKey || input.altKey) return null;
  const target = input.target as (EventTarget & { tagName?: string; isContentEditable?: boolean }) | null;
  if (target && typeof target.tagName === 'string') {
    if (TEXT_ENTRY_TAGS.has(target.tagName) || target.isContentEditable === true) return null;
    if (target.tagName === 'BUTTON' && input.key === ' ') return null;
  }
  if (input.key === ' ') return 'toggle-pause';
  if (input.key === 's' || input.key === 'S') return 'snapshot';
  if (input.key === 'r' || input.key === 'R') return 'reset';
  return null;
}

export interface PlaygroundQuery {
  model: string | null;
  /** `?backend=wasm` pins the CPU runtime; `auto` (the default) prefers WebGPU. */
  backend: 'auto' | 'wasm';
}

/** `?model=yolo11s` (id or file name) and the optional `?backend=wasm`. */
export function parsePlaygroundQuery(search: string): PlaygroundQuery {
  const params = new URLSearchParams(search.startsWith('?') ? search : `?${search}`);
  return {
    model: params.get('model')?.trim() || null,
    backend: params.get('backend')?.trim().toLowerCase() === 'wasm' ? 'wasm' : 'auto',
  };
}

/** Resolve a preset id or exported file name, falling back to the bundled default. */
export function resolvePresetModel(value: string | null): RuntimePresetModel {
  const fallback = findPreset(DEFAULT_PRESET_ID);
  if (!fallback) throw new Error(`The default preset ${DEFAULT_PRESET_ID} is missing from the catalog.`);
  if (!value) return fallback;
  // Old links named the exported file; accept any known model extension.
  const id = value.replace(/\.(tflite|pt|onnx)$/i, '');
  return findPreset(value) ?? findPresetByFile(value) ?? findPreset(id) ?? findPresetByFile(`${id}.tflite`) ?? fallback;
}

/** URL prefix that names a model compiled in this browser, e.g. `local:abc`. */
export const LOCAL_SELECTION_PREFIX = 'local:';

/**
 * Resolve `?model=` to a selection: a catalogue preset, a task head such as
 * `yolo11n-pose`, or `local:<compiledModelId>`. `null` means the link named a
 * model this build cannot identify, so the page can say so and use its default.
 */
export function resolveSelectionId(value: string | null): ModelSelection | null {
  if (!value) return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith(LOCAL_SELECTION_PREFIX)) {
    const id = trimmed.slice(LOCAL_SELECTION_PREFIX.length);
    return id ? { kind: 'local', id } : null;
  }
  if (isTaskModelId(trimmed)) return { kind: 'preset', id: trimmed };
  // Old links named the exported file; accept any known model extension.
  const id = trimmed.replace(/\.(tflite|pt|onnx)$/i, '');
  const preset = findPreset(trimmed) ?? findPresetByFile(trimmed) ?? findPreset(id) ?? findPresetByFile(`${id}.tflite`);
  return preset ? { kind: 'preset', id: preset.id } : null;
}

/**
 * The inference worker's dead-engine failures: the resident model is gone and
 * only a fresh load can run again. The page stops its retry loop on these
 * instead of hammering a worker that will never answer.
 */
const DEAD_ENGINE_PREFIXES = ['The inference worker crashed.', 'The model stopped responding;'];
const DEAD_ENGINE_MESSAGES = new Set(['Load a model before running inference.']);

export function isDeadEngineError(message: string): boolean {
  const trimmed = message.trim();
  return DEAD_ENGINE_MESSAGES.has(trimmed) || DEAD_ENGINE_PREFIXES.some((prefix) => trimmed.startsWith(prefix));
}

export type LoadErrorAdvice = 'retry' | 'zoo';

/**
 * Which advice belongs beside a load failure. Download, integrity, timeout and
 * worker failures are worth a retry; a missing or stale artifact needs the zoo,
 * where the `.pt` can be imported or the model compiled again. `null` means the
 * message speaks for itself and only the retry action is offered.
 */
export function loadErrorAdvice(message: string): LoadErrorAdvice | null {
  const text = message.trim();
  if (
    /^(Could not load the LiteRT model inventory|Could not download |The model download failed its integrity check|Loading the model timed out|The model stopped responding|The inference worker crashed|This browser cannot run the inference worker)/.test(
      text,
    )
  ) {
    return 'retry';
  }
  if (
    /(not part of this build|no longer stored in this browser|compile it again|Not enough storage|is in the catalogue but not built in|^Unknown preset|missing from this build)/i.test(
      text,
    )
  ) {
    return 'zoo';
  }
  return null;
}

/** Timestamp stem shared by every exported file name. */
function timestampSlug(timestamp: number): string {
  return new Date(timestamp).toISOString().replace(/[:.]/g, '-').slice(0, 19);
}

export function snapshotFilename(timestamp: number): string {
  return `yolo-playground-${timestampSlug(timestamp)}.png`;
}

export function detectionsFilename(timestamp: number): string {
  return `yolo-detections-${timestampSlug(timestamp)}.json`;
}

export interface DetectionExportEntry {
  label: string;
  score: number;
  /** Source-frame pixels, top-left origin. */
  box: { x1: number; y1: number; x2: number; y2: number };
  keypoints?: Array<{ x: number; y: number; score: number }>;
  obb?: Detection['obb'];
}

export interface DetectionExport {
  width: number;
  height: number;
  detections: DetectionExportEntry[];
}

/**
 * The detections as portable JSON: class name, score and the source-pixel box,
 * plus keypoints or an oriented box when the task produced them. Instance masks
 * are canvas-sized arrays and stay out of the file.
 */
export function detectionsJson(detections: readonly Detection[], width: number, height: number): DetectionExport {
  return {
    width,
    height,
    detections: detections.map((det) => ({
      label: det.label,
      score: det.conf,
      box: { x1: det.x1, y1: det.y1, x2: det.x2, y2: det.y2 },
      ...(det.keypoints && det.keypoints.length > 0
        ? { keypoints: det.keypoints.map((point) => ({ x: point.x, y: point.y, score: point.score })) }
        : {}),
      ...(det.obb ? { obb: det.obb } : {}),
    })),
  };
}
