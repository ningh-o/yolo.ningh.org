/**
 * The LiteRT runtime, used by the inference worker for every bundled preset.
 *
 * `@litertjs/core` loads three things from a directory at runtime: the
 * Emscripten glue (a classic script), its `.wasm` binary, and then the `.tflite`
 * graph. The glue is injected with `importScripts()`, which a module worker
 * does not have, so this module pre-imports the glue as an ES module and hands
 * the loader a synchronous installer instead. Nothing else about the loader is
 * replaced, and the wasm location comes from the same directory.
 *
 * One compiled model is resident at a time; the caller disposes the previous
 * one. Tensors are manual memory in LiteRT, so every tensor is deleted after
 * its values have been read.
 */

import {
  type CompiledModel,
  Tensor as LiteRtTensor,
  loadAndCompile,
  loadLiteRt,
  type Tensor,
  type TypedArray,
} from '@litertjs/core';
import type { OutputTensor } from './decoder';
import { downloadHttpError, downloadNetworkError } from './download';
import {
  chooseAccelerator,
  LITERT_WASM_VARIANTS,
  type LitertTask,
  reportedBackend,
  withWasmFallback,
} from './litert-assets';
import type { RuntimeReport } from './protocol';

interface WorkerGlobals {
  importScripts?: (url: string) => void;
  ModuleFactory?: unknown;
  Module?: Record<string, unknown>;
}

const scope = self as unknown as WorkerGlobals;

let runtimePromise: Promise<void> | null = null;

/**
 * Import both Emscripten glue variants and remember their factories by URL.
 * `loadLiteRt` picks relaxed-SIMD `internal` or `compat_internal`; whichever it
 * asks for, the factory is already in hand.
 */
async function preloadGlue(wasmBase: string): Promise<Map<string, unknown>> {
  const factories = new Map<string, unknown>();
  for (const variant of LITERT_WASM_VARIANTS) {
    const url = new URL(`litert_wasm_${variant}.js`, wasmBase).toString();
    let response: Response;
    try {
      response = await fetch(url);
    } catch {
      throw downloadNetworkError(url);
    }
    if (!response.ok) throw downloadHttpError(url, response.status);
    const source = await response.text();
    const moduleUrl = URL.createObjectURL(
      new Blob([`${source}\nexport default ModuleFactory;\n`], { type: 'text/javascript' }),
    );
    try {
      const module = (await import(/* @vite-ignore */ moduleUrl)) as { default: unknown };
      factories.set(url, module.default);
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
  }
  return factories;
}

async function ensureRuntime(wasmBase: string): Promise<void> {
  if (runtimePromise) return runtimePromise;
  runtimePromise = (async () => {
    const factories = await preloadGlue(wasmBase);
    scope.importScripts = (url: string) => {
      const factory = factories.get(url);
      if (!factory) throw new Error(`LiteRT requested an unexpected runtime script: ${url}`);
      scope.ModuleFactory = factory;
    };
    scope.Module = {
      locateFile: (path: string) => new URL(path, wasmBase).toString(),
      // The C++ runtime reports progress on stderr. Forwarding that to
      // console.error would make a healthy load look like a page error.
      print: (...args: unknown[]) => console.log(...args),
      printErr: (...args: unknown[]) => console.warn(...args),
    };
    await loadLiteRt(wasmBase);
  })().catch((error: unknown) => {
    // A failed bootstrap must not poison the next load attempt.
    runtimePromise = null;
    throw error;
  });
  return runtimePromise;
}

function asFloat32(values: TypedArray): Float32Array {
  if (values instanceof Float32Array) return values;
  const out = new Float32Array(values.length);
  for (let index = 0; index < values.length; index++) out[index] = Number(values[index]!);
  return out;
}

function toNhwc(source: Float32Array, size: number, out: Float32Array): Float32Array {
  const plane = size * size;
  for (let pixel = 0; pixel < plane; pixel++) {
    out[pixel * 3] = source[pixel]!;
    out[pixel * 3 + 1] = source[plane + pixel]!;
    out[pixel * 3 + 2] = source[plane * 2 + pixel]!;
  }
  return out;
}

export interface LitertRuntimeOptions {
  /** Reassembled `.tflite` bytes. */
  bytes: Uint8Array;
  /** Absolute directory holding the runtime js/wasm files. */
  wasmBase: string;
  preferred: 'auto' | 'wasm';
  /** Whether this realm exposes a WebGPU adapter API. */
  webgpu: boolean;
  /** Square letterbox size the preprocessor already produces. */
  inputSize: number;
  task: LitertTask | null;
  /**
   * Called once the runtime itself is loaded, before the graph is compiled.
   * The worker uses this to switch the progress label from "runtime" to
   * "compile" at the point the download actually ends.
   */
  onRuntimeReady?: () => void;
}

export interface LitertRuntime {
  /** Where the resident model runs, and what the load-time checks measured. */
  report: RuntimeReport;
  /** Square input size the graph itself declares. */
  inputSize: number;
  infer(data: Float32Array): Promise<{ outputs: OutputTensor[]; inferenceMs: number }>;
  dispose(): void;
}

interface RunOutcome {
  outputs: OutputTensor[];
  inferenceMs: number;
}

/** One compiled graph plus the closures that read its declared shape. */
interface BuiltModel {
  compiled: CompiledModel;
  accelerator: 'webgpu' | 'wasm';
  size: number;
  compileMs: number;
  run(data: Float32Array): Promise<RunOutcome>;
}

function startupError(error: unknown): Error {
  return new Error(`Could not start LiteRT. ${error instanceof Error ? error.message : String(error)}`.trim());
}

function outputReport(warm: RunOutcome): RuntimeReport['outputs'] {
  return warm.outputs.map((output) => ({
    dims: [...output.dims],
    finite: output.data.every((value) => Number.isFinite(value)),
  }));
}

export async function createLitertRuntime(options: LitertRuntimeOptions): Promise<LitertRuntime> {
  await ensureRuntime(options.wasmBase);
  options.onRuntimeReady?.();

  const build = async (accelerator: 'webgpu' | 'wasm'): Promise<BuiltModel> => {
    const started = performance.now();
    const compiled = await loadAndCompile(options.bytes, { accelerator });
    const compileMs = performance.now() - started;
    try {
      const input = compiled.getInputDetails()[0];
      if (!input) throw new Error('The LiteRT graph exposes no input tensor.');
      const shape = Array.from(input.shape);
      if (input.dtype !== 'float32') {
        throw new Error(`This graph expects ${input.dtype} input; this lab feeds float32 images.`);
      }
      if (shape.length !== 4 || shape[0] !== 1) {
        throw new Error(`Unsupported graph input [${shape.join(', ')}]. Expected a single 4-D image tensor.`);
      }
      const channelsFirst = shape[1] === 3;
      if (!channelsFirst && shape[3] !== 3) {
        throw new Error(`Unsupported graph input [${shape.join(', ')}]. Expected 3 colour channels.`);
      }
      const height = channelsFirst ? shape[2]! : shape[1]!;
      const width = channelsFirst ? shape[3]! : shape[2]!;
      const size = height;
      if (height !== width) {
        throw new Error(`This graph expects a ${width}×${height} input, not a square ${size}px one.`);
      }
      if (size !== options.inputSize) {
        throw new Error(`This graph expects ${size}px inputs but the manifest declares ${options.inputSize}px.`);
      }

      const tensorShape = channelsFirst ? [1, 3, size, size] : [1, size, size, 3];
      let nhwcScratch: Float32Array | null = null;

      const run = async (data: Float32Array): Promise<RunOutcome> => {
        const runStarted = performance.now();
        if (!channelsFirst && !nhwcScratch) nhwcScratch = new Float32Array(3 * size * size);
        const inputValues = channelsFirst || !nhwcScratch ? data : toNhwc(data, size, nhwcScratch);
        const inputTensor = new LiteRtTensor(inputValues, tensorShape);
        const tensors: Tensor[] = [];
        try {
          const produced = (await compiled.run(inputTensor)) as Tensor[];
          // Hold every tensor before reading, so a throw halfway through the loop
          // still deletes the ones already handed back.
          tensors.push(...produced);
          const outputs: OutputTensor[] = [];
          for (const tensor of produced) {
            const values = await tensor.data();
            outputs.push({ data: asFloat32(values), dims: Array.from(tensor.shape) });
          }
          return { outputs, inferenceMs: performance.now() - runStarted };
        } finally {
          for (const tensor of tensors) tensor.delete();
          inputTensor.delete();
        }
      };

      return { compiled, accelerator, size, compileMs, run };
    } catch (error) {
      // Never leak a graph this module cannot drive.
      try {
        compiled.delete();
      } catch {
        // Releasing a half-built model must not mask the validation error.
      }
      throw error;
    }
  };

  const warmUp = async (built: BuiltModel): Promise<RunOutcome> => {
    // First run pays shader / kernel compilation and buffer allocation; the
    // second one is the number a frame actually costs.
    const zeros = new Float32Array(3 * built.size * built.size);
    await built.run(zeros);
    return built.run(zeros);
  };

  const attempt = async (accelerator: 'webgpu' | 'wasm') => {
    const built = await build(accelerator);
    try {
      return { built, warm: await warmUp(built) };
    } catch (error) {
      try {
        built.compiled.delete();
      } catch {
        // A failed warm-up must not leak the graph either.
      }
      throw error;
    }
  };

  let result: { built: BuiltModel; warm: RunOutcome };
  try {
    // A WebGPU adapter can exist and still reject this graph, its shaders or
    // its first dispatch; the policy retries the whole build on WASM once.
    result = (await withWasmFallback(chooseAccelerator(options.preferred, options.webgpu), attempt)).value;
  } catch (error) {
    throw startupError(error);
  }

  let current = result.built;
  const report: RuntimeReport = {
    backend: reportedBackend(current.accelerator, current.compiled.isFullyAccelerated),
    requested: current.accelerator,
    fullyAccelerated: current.compiled.isFullyAccelerated,
    compileMs: current.compileMs,
    warmMs: result.warm.inferenceMs,
    outputs: outputReport(result.warm),
    task: options.task,
  };

  // A device can be lost after a successful warm-up (sleep, GPU-process reset,
  // OOM on the first real frame). Rebuild once on WASM and report it, so the
  // session does not stay pinned to a dead device.
  const rebuildOnWasm = async (): Promise<void> => {
    try {
      current.compiled.delete();
    } catch {
      // The dead session is being discarded; a delete failure cannot help.
    }
    const built = await build('wasm');
    let warm: RunOutcome;
    try {
      warm = await warmUp(built);
    } catch (error) {
      try {
        built.compiled.delete();
      } catch {
        // Keep the warm-up error as the reason the rebuild failed.
      }
      throw error;
    }
    current = built;
    report.backend = reportedBackend('wasm', built.compiled.isFullyAccelerated);
    report.requested = 'wasm';
    report.fullyAccelerated = built.compiled.isFullyAccelerated;
    report.compileMs = built.compileMs;
    report.warmMs = warm.inferenceMs;
    report.outputs = outputReport(warm);
  };

  const infer = async (data: Float32Array): Promise<RunOutcome> => {
    // A run-time WebGPU failure is retried by the same policy: rebuild on WASM
    // first, then dispatch the frame again. A WASM failure propagates.
    const { value } = await withWasmFallback(current.accelerator, async (accelerator) => {
      if (accelerator === 'wasm' && current.accelerator !== 'wasm') await rebuildOnWasm();
      return current.run(data);
    });
    return value;
  };

  return {
    report,
    inputSize: current.size,
    infer,
    dispose: () => current.compiled.delete(),
  };
}
