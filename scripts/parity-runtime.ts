/**
 * Browser half of the `.tflite` exporter parity gate.
 *
 * `scripts/smoke-parity.mjs` bundles this module with Vite, injects it into a
 * headless Chrome page served by `pnpm preview`, and calls
 * `globalThis.__parity.run(modelId)` once per bundled graph. Everything that
 * needs a real device happens here:
 *
 *  1. load `public/engine/<id>.json` plus its weight parts and build the engine
 *     model (the reference);
 *  2. run it on a deterministic input with TensorFlow.js WebGPU;
 *  3. export the same graph + weights with `exportTfliteModel`;
 *  4. feed the identical input to LiteRT, once on WASM (fp32 reference) and once
 *     on WebGPU (fp16 kernels);
 *  5. report the per-tensor numbers, so the driver applies the thresholds.
 *
 * The input is a fixed low-discrepancy ramp: channel `c` at pixel `p` holds
 * `((p * 37 + c * 101) % 251) / 251`, which is exactly reproducible in every
 * browser and never depends on a random source or a bundled image.
 */
/// <reference lib="dom" />
import { selectEngineBackend } from '@/lib/engine/core/backend';
import { loadEngineModel } from '@/lib/engine/core/graph';
import type { EngineGraph } from '@/lib/engine/core/types';
import { exportTfliteModel } from '@/lib/engine/export/tflite';
import { createLitertRuntime } from '@/lib/inference/litert-session';

const ENGINE_ROOT = new URL('engine/', document.baseURI).toString();
const WASM_ROOT = new URL('litert/wasm/', document.baseURI).toString();

export interface ParityOutputStats {
  dims: number[];
  /** Largest absolute difference against the engine reference. */
  maxAbsDiff: number;
  /** `maxAbsDiff` relative to the reference tensor's largest magnitude. */
  relativeDiff: number;
  cosine: number;
  finite: boolean;
}

export interface ParityRuntimeStats {
  backend: string;
  fullyAccelerated: boolean;
  compileMs: number;
  warmMs: number;
  inferenceMs: number;
  outputs: ParityOutputStats[];
}

export interface ParityModelReport {
  id: string;
  task: string;
  inputSize: number;
  engineBackend: string;
  engineMs: number;
  engineOutputs: number[][];
  exportMs: number;
  exportBytes: number;
  exportOperators: number;
  exportTensors: number;
  wasm: ParityRuntimeStats | null;
  webgpu: ParityRuntimeStats | null;
  /** Anything that stopped a stage from producing numbers. */
  error: string | null;
}

/** Deterministic `[0, 1)` input in NCHW order, shared by both runtimes. */
function parityInput(size: number): Float32Array {
  const values = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let channel = 0; channel < 3; channel++) {
    for (let pixel = 0; pixel < plane; pixel++) {
      values[channel * plane + pixel] = ((pixel * 37 + channel * 101) % 251) / 251;
    }
  }
  return values;
}

async function fetchEngineBundle(id: string): Promise<{ graph: EngineGraph; weights: ArrayBuffer }> {
  const graphResponse = await fetch(`${ENGINE_ROOT}${id}.json`);
  if (!graphResponse.ok) throw new Error(`${id}: graph HTTP ${graphResponse.status}`);
  const graph = (await graphResponse.json()) as EngineGraph;
  const parts: Uint8Array[] = [];
  let total = 0;
  for (const part of graph.weightParts) {
    const response = await fetch(`${ENGINE_ROOT}${part}`);
    if (!response.ok) throw new Error(`${id}: weight part ${part} HTTP ${response.status}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    parts.push(bytes);
    total += bytes.byteLength;
  }
  if (total !== graph.weightBytes) {
    throw new Error(`${id}: weight parts hold ${total} bytes, the graph declares ${graph.weightBytes}`);
  }
  const weights = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    weights.set(part, offset);
    offset += part.byteLength;
  }
  return { graph, weights: weights.buffer };
}

function outputStats(
  reference: Float32Array,
  candidate: Float32Array,
  dims: readonly number[],
  candidateDims: readonly number[] = dims,
): ParityOutputStats {
  // `decoder.ts` picks channels-first/last from the declared dims, so a
  // same-size but transposed output would decode silently wrong. Compare the
  // shapes, not just the element count.
  if (dims.length !== candidateDims.length || dims.some((dim, index) => dim !== candidateDims[index])) {
    throw new Error(`LiteRT emitted [${candidateDims.join(',')}], the engine emitted [${dims.join(',')}]`);
  }
  if (reference.length !== candidate.length) {
    throw new Error(
      `tensor [${dims.join(',')}] holds ${candidate.length} values, the engine emitted ${reference.length}`,
    );
  }
  let maxAbsDiff = 0;
  let scale = 0;
  let dot = 0;
  let referenceNorm = 0;
  let candidateNorm = 0;
  let finite = true;
  for (let index = 0; index < reference.length; index++) {
    const expected = reference[index] ?? 0;
    const actual = candidate[index] ?? 0;
    if (!Number.isFinite(actual)) finite = false;
    const difference = Math.abs(actual - expected);
    if (difference > maxAbsDiff) maxAbsDiff = difference;
    if (Math.abs(expected) > scale) scale = Math.abs(expected);
    dot += expected * actual;
    referenceNorm += expected * expected;
    candidateNorm += actual * actual;
  }
  const norm = Math.sqrt(referenceNorm) * Math.sqrt(candidateNorm);
  return {
    dims: [...dims],
    maxAbsDiff,
    relativeDiff: scale === 0 ? maxAbsDiff : maxAbsDiff / scale,
    cosine: norm === 0 ? 1 : dot / norm,
    finite,
  };
}

let engineSelection: Promise<Awaited<ReturnType<typeof selectEngineBackend>>> | null = null;

function engineBackendSelection() {
  if (!engineSelection) engineSelection = selectEngineBackend('webgpu');
  return engineSelection;
}

async function runModel(id: string): Promise<ParityModelReport> {
  const selection = await engineBackendSelection();
  const tf = selection.tf;
  const { graph, weights } = await fetchEngineBundle(id);
  const input = parityInput(graph.inputSize);
  const report: ParityModelReport = {
    id,
    task: graph.task ?? 'detect',
    inputSize: graph.inputSize,
    engineBackend: selection.name,
    engineMs: 0,
    engineOutputs: [],
    exportMs: 0,
    exportBytes: 0,
    exportOperators: 0,
    exportTensors: 0,
    wasm: null,
    webgpu: null,
    error: null,
  };

  const model = loadEngineModel({ graph, weights });
  let reference: { dims: number[]; data: Float32Array }[];
  try {
    const started = performance.now();
    // `dataSync` copies out of the device inside `tidy`, so the forward pass and
    // every intermediate are released before the export allocates anything.
    reference = tf.tidy(() => {
      const tensor = tf.tensor4d(input, [1, 3, graph.inputSize, graph.inputSize]);
      return model.run(tensor).map((output) => ({
        dims: [...output.shape],
        data: Float32Array.from(output.dataSync() as Float32Array),
      }));
    });
    report.engineMs = performance.now() - started;
    report.engineOutputs = reference.map((entry) => entry.dims);
  } finally {
    model.dispose();
  }

  const started = performance.now();
  const artifact = exportTfliteModel({ graph, weights });
  report.exportMs = performance.now() - started;
  report.exportBytes = artifact.bytes.byteLength;
  report.exportOperators = artifact.operators;
  report.exportTensors = artifact.tensors;

  for (const accelerator of ['wasm', 'webgpu'] as const) {
    const runtime = await createLitertRuntime({
      bytes: artifact.bytes,
      wasmBase: WASM_ROOT,
      preferred: accelerator === 'wasm' ? 'wasm' : 'auto',
      webgpu: accelerator === 'webgpu',
      inputSize: graph.inputSize,
      task: null,
    });
    try {
      const run = await runtime.infer(input);
      if (run.outputs.length !== reference.length) {
        throw new Error(`LiteRT emitted ${run.outputs.length} tensors, the engine emitted ${reference.length}`);
      }
      const outputs = run.outputs.map((output, index) => {
        const expected = reference[index];
        if (!expected) throw new Error(`LiteRT emitted output ${index}, the engine did not`);
        return outputStats(expected.data, output.data, expected.dims, output.dims);
      });
      report[accelerator] = {
        backend: runtime.report.backend,
        fullyAccelerated: runtime.report.fullyAccelerated,
        compileMs: runtime.report.compileMs,
        warmMs: runtime.report.warmMs,
        inferenceMs: run.inferenceMs,
        outputs,
      };
    } finally {
      runtime.dispose();
    }
  }

  return report;
}

export interface ParityApi {
  run(id: string): Promise<ParityModelReport>;
  /** Backend the engine reference ran on, so the driver can refuse a slow run. */
  engineBackend(): Promise<string>;
}

/** The page needs a handle on the API; the driver waits for this property. */
interface ParityWindow {
  __parity?: ParityApi;
}

const parityWindow = window as unknown as ParityWindow;

parityWindow.__parity = {
  run: async (id: string) => {
    try {
      return await runModel(id);
    } catch (error) {
      return {
        id,
        task: 'unknown',
        inputSize: 0,
        engineBackend: (await engineBackendSelection()).name,
        engineMs: 0,
        engineOutputs: [],
        exportMs: 0,
        exportBytes: 0,
        exportOperators: 0,
        exportTensors: 0,
        wasm: null,
        webgpu: null,
        error: error instanceof Error ? error.message : String(error),
      } satisfies ParityModelReport;
    }
  },
  engineBackend: async () => (await engineBackendSelection()).name,
};
