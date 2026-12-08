import type { DecoderKind, ModelRef } from '@/lib/types';
import type { LitertTask } from './litert-assets';

/** What the worker measured and where the model really runs. */
export interface RuntimeReport {
  backend: 'webgpu' | 'wasm';
  /** Accelerator asked for before LiteRT's delegation check. */
  requested: 'webgpu' | 'wasm';
  fullyAccelerated: boolean;
  compileMs: number;
  /** A second inference, after the first JIT / allocation run. */
  warmMs: number;
  outputs: { dims: number[]; finite: boolean }[];
  task: LitertTask | null;
}

export interface InitSourceBuffer {
  kind: 'buffer';
  buffer: ArrayBuffer;
}

export interface InitSourceChunks {
  kind: 'chunks';
  parts: string[];
  bytes: number;
  /** Manifest digest of the assembled artifact; checked before compiling. */
  sha256?: string;
}

export type WorkerRequest =
  | {
      type: 'init';
      requestId: number;
      /** Which head the graph carries, so decode can be skipped. */
      task: LitertTask | null;
      ref: ModelRef;
      name: string;
      labels: string[];
      inputSize: number;
      decoder: DecoderKind;
      /**
       * Bundled presets are fetched as chunk URLs; a model this browser
       * compiled is handed over as the artifact's bytes.
       */
      source: InitSourceBuffer | InitSourceChunks;
      baseUrl: string;
      preferredBackend: 'auto' | 'wasm';
    }
  | {
      type: 'detect';
      id: number;
      bitmap: ImageBitmap;
      conf: number;
      iou: number;
      maxDet: number;
      classes?: number[];
    }
  | {
      type: 'dispose';
      /**
       * Load generation this dispose belongs to. The worker ignores a stale
       * dispose so a superseded engine cannot release the model the user just
       * asked for.
       */
      requestId: number;
    };

export type LoadPhase = 'runtime' | 'model' | 'compile';

export interface WorkerProgress {
  type: 'progress';
  requestId: number;
  phase: LoadPhase;
  loaded: number;
  total: number;
}

export interface WorkerReady {
  type: 'ready';
  requestId: number;
  info: {
    name: string;
    backend: 'webgpu' | 'wasm';
    loadMs: number;
    /** LiteRT reports compile/warm timings and the real accelerator here. */
    report: RuntimeReport | null;
  };
}

export interface WorkerResult {
  type: 'result';
  id: number;
  detections: import('@/lib/types').Detection[];
  /** cls / semantic / depth heads report their frame here instead of boxes. */
  extras?: import('@/lib/types').TaskExtras;
  timing: import('@/lib/types').InferenceTiming;
  width: number;
  height: number;
  backend: 'webgpu' | 'wasm';
}

export interface WorkerFailure {
  type: 'error';
  requestId?: number;
  id?: number;
  message: string;
}

export type WorkerResponse = WorkerProgress | WorkerReady | WorkerResult | WorkerFailure;

export interface DetectInput {
  bitmap: ImageBitmap;
  width: number;
  height: number;
}
