# LiteRT runtime

The browser inference path, and the only one. Bundled COCO presets, task heads
and every model the visitor compiles from an official `.pt` run on
[LiteRT](https://ai.google.dev/edge/litert) (`@litertjs/core` 2.6.0) in the
inference worker. The engine graph runtime imports and validates the graph (see
[engine.md](engine.md)); the exporter in `app/lib/engine/export/` turns it into
LiteRT bytes and is the only bridge between the two. No shipped inference path
runs on the engine. Nothing here needs a server: the graphs, the runtime and the
worker are static files.

- `app/lib/inference/litert-assets.ts` — the manifest contract, id → URL
  resolution, accelerator choice and the expected output layout per task.
- `app/lib/inference/litert-session.ts` — worker-side bootstrap, compile, warm
  run and inference.
- `app/lib/inference/worker.ts` — the message protocol host: compiles one graph
  (inventory chunks or a browser-compiled `ArrayBuffer`) and runs the shared
  letterbox preprocessing.
- `scripts/prepare-litert.mjs` — stages everything under `public/litert`.
- `scripts/smoke-litert.ts` — `pnpm smoke:litert`, the headless check.
- `scripts/smoke-parity.mjs` + `scripts/parity-runtime.ts` — `pnpm smoke:parity`,
  the engine-versus-artifact parity gate.

## Asset layout

`pnpm prepare:litert` (also run by `dev`, `build`, `test` and `verify`) writes a
git-ignored tree:

```
public/litert/
  manifest.json                 inventory (see below)
  yolo11n.tflite                a graph under the deploy limit
  yolov8s.tflite.part-00 …      a graph over the limit, split in order
  wasm/litert_wasm_internal.js          Emscripten glue, relaxed SIMD
  wasm/litert_wasm_internal.wasm
  wasm/litert_wasm_compat_internal.js   glue, plain SIMD fallback
  wasm/litert_wasm_compat_internal.wasm
```

The `.tflite` sources come from `scripts/export-tflite.py` (output directory
`LITERT_ASSET_DIR`, default `/tmp/litert-all`) or from `pnpm assets:fetch`, which
restores the published graphs into the same folder. The script then rebuilds the
manifest from the files it finds, so a fresh CI checkout gets an inventory
without the Python exporter. A checkout with nothing staged still builds: the
script writes an empty manifest and the app reports "not in this build" instead
of requesting a missing file. `public/litert/` is never committed; the manifest
is generated from the files that are actually present.

### Manifest

```json
{
  "format": "litert-manifest/1",
  "inputSize": 640,
  "models": [
    {
      "id": "yolo11n",
      "file": "yolo11n.tflite",
      "task": "detect",
      "inputSize": 640,
      "bytes": 10763698,
      "sha256": "89cb6e47…",
      "parts": ["yolo11n.tflite"]
    }
  ]
}
```

`parts` is always present: one entry for a whole graph, several for a split one.
The worker fetches the parts in order, concatenates them and checks the total
against `bytes` before compiling; `pnpm test` re-verifies that every part exists,
that the concatenation matches both `bytes` and `sha256`, and that no staged file
exceeds 25 MiB. `format` and every field except `task`/`parts` are mandatory, and
a malformed manifest is treated like a missing one.

`task` is `detect` for the four families (`yolov5`, `yolov8`, `yolo11`, `yolo26`
at `n`/`s`), or `pose`, `obb`, `seg`, `cls`, `sem`, `depth` for the task heads.
The inventory only holds graphs the build ships, so a catalogue-only size (`m`,
`l`, `x`) has no entry and the picker points at the browser compile path.

## Download once, then from this device

`yolo-engine` (IndexedDB, schema version 2) keeps every bundled graph this
browser has already downloaded, so the second visit reads 6–43 MB from disk
instead of the wire (`app/lib/inference/graph-cache.ts`):

- the key is the manifest's `sha256` for the model id. A release that replaces a
  graph changes the digest, so the old copy is never compiled, and an entry
  whose bytes fail their own digest is dropped and downloaded again;
- `graphCache` / `graphBytes` hold the metadata and the bytes, with a 128 MiB
  budget and least-recently-used eviction. A full quota, private mode or a
  blocked upgrade only means this browser does not remember the graph: the load
  itself still succeeds;
- the worker reads the cache before `fetchParts` and writes back only after
  `verifyModelBytes` passed, so a partial or corrupted download is never stored;
- the "reset all data" action clears the cache together with the compiled
  models.

Downloads are watched for **silence**, not speed. An attempt is aborted after
`STALL_TIMEOUT_MS` (20 s) without a single byte. When the host advertises byte
ranges (`Accept-Ranges: bytes`), retries resume where the aborted attempt
stopped with `Range: bytes=N-` (`If-Range` catches a file that changed) and the
attempt budget resets whenever new bytes are kept; on a host that does not serve
ranges — including Cloudflare Workers static assets, which answer `Range` with
`200` and the full file — retries restart the part from byte zero without
sending `Range` and stop after three failed attempts (`… (no data received)` on
silence). The assembled artifact is then checked against `bytes` and `sha256`,
so a resumed download can never mix two releases.

The main thread's load watchdog is idle-based too: the worker reports download
progress and heartbeats while the wasm boots, and only a long silence (90 s,
above the downloader's own failure window) recycles it.

## Runtime bootstrap

`loadLiteRt(directory)` picks a wasm build from the browser's SIMD support and
injects the Emscripten glue with `importScripts()` — which a module worker does
not have. `litert-session.ts` therefore preloads both glue variants, imports each
one as an ES module (the classic script is wrapped in a blob module that exports
`ModuleFactory`; no `eval`), and installs an `importScripts` hook that hands the
loader the factory it asks for. The wasm binary location comes from the same
directory through `Module.locateFile`, and the runtime's stderr logging is
forwarded to `console.warn` so an INFO line does not read as a page error.

Only the `internal` (relaxed SIMD) and `compat_internal` variants are shipped.
The `threaded` and `jspi` builds are not: they need cross-origin isolation, and
this app is a plain static site. The consequence is documented under
[limits](#limits).

## Accelerator selection and reporting

```ts
chooseAccelerator(preferred, webgpuAvailable); // auto + adapter API → 'webgpu'
reportedBackend(requested, fullyAccelerated);  // webgpu only when fully accelerated
```

- `preferred: 'wasm'` (the UI's `?backend=wasm` switch) never upgrades itself.
- Without an adapter API the accelerator is `wasm`.
- LiteRT silently falls back to WASM when a graph cannot be fully delegated on a
  browser without JSPI, so the worker asks the compiled model
  (`isFullyAccelerated`) and reports `webgpu` only when the answer is yes. The
  Performance panel shows the request, the delegation (`full`/`partial`) and the
  backend that actually ran; the page never claims WebGPU it did not get.
- If compiling for WebGPU throws (adapter present but unusable), the worker
  recompiles for WASM and reports `wasm`.

One model is compiled at a time. A new `init` deletes the previous compiled
model before downloading the next, and `delete()` is called on the compiled model
on dispose; every tensor created for a frame is deleted after its values are
read.

## Preprocessing, outputs and decoding

Frames are letterboxed to the graph's own square input (grey `#727272` padding,
`c / 255` scaling) and fed as a single float32 tensor. The graph's input is
inspected at compile time: `[1, 3, S, S]` is fed channels-first, `[1, S, S, 3]` is
transposed, any other dtype or size is rejected with a message instead of
silently misaligned boxes. A graph whose input size disagrees with the manifest
is an error, not a rescale.

Outputs are read with `Tensor.data()` (which copies a WebGPU buffer to WASM) and
handed to `decoder.ts`, so letterbox decoding and NMS stay in this project. The
exports emit **normalized 0-1 box and keypoint coordinates** even though the
head layout is raw: both `decoder.ts` and `task-decode.ts` measure the box
channels per tensor (a maximum of at most 2 cannot be pixels on a 640 canvas)
and scale up to letterbox pixels before un-letterboxing. The
exports keep the raw head layout — `[1, 84, 8400]` for detection, `[1, 56, 8400]`
for pose, `[1, 20, 8400]` for OBB, `[1, 116, 8400]` + `[1, 32, 160, 160]` for
segmentation, `[1, 1000]` for classification, `[1, C, 640, 640]` for semantic and
`[1, 1, 640, 640]` for depth — and `expectedOutputLayout()` encodes exactly that
per task so the smoke test can fail on a layout change.

That table describes the published presets. The semantic engine template ends on
an 80 × 80 grid (`[1, 19, 80, 80]`), so a graph compiled in the browser reports a
smaller map than the 640 × 640 preset; `expectedOutputLayout()` is applied to
manifest presets, not to a browser-compiled graph.

A task head has no detector layout, so it gets its own decoder in
`app/lib/inference/task-decode.ts`: pose keypoints and OBB corners ride on the
`Detection` attachments (`keypoints`, `obb`), instance masks on `mask`, and
the frame-level heads (cls top-5, semantic class map, depth map) come back as
`InferenceResult.extras`. The Playground draws all of it on the frame —
skeletons, rotated quads, tinted masks, the Cityscapes palette or a depth
colour map — and the Performance panel keeps the raw output shapes. That is
what makes the pose/obb/seg/cls/sem/depth graphs runnable in the Playground
instead of only existing as files.

## Models compiled in the browser

A model the visitor owns takes the same runtime path after one extra step:

```text
.pt            importPtCheckpoint (bundled templates)  ─┐
                                                        ├─ engine graph + weights
                                                        │
                                                exportTfliteModel (0.3 s for yolo11n)
                                                            ▼
                                      yolo-engine IndexedDB: metadata + .tflite bytes
                                                            │
                                              init(source: { kind: 'buffer' }) → worker
```

- `app/lib/engine/export/local-model.ts` holds the pure contract: it validates
  that the checkpoint belongs to the graph, writes the checkpoint's weights into
  a copy of the published weight blob, exports, and builds the metadata record
  (`labels`, `task`, `inputSize`, `decoder`, `bytes`).
- `app/lib/engine/export/compile.ts` orchestrates it for both entry points and
  stores the artifact in `yolo-engine` (stores `compiledModels` and
  `compiledBytes`).
- `app/features/zoo/use-compile-model.ts` is the shared UI state: reading,
  importing, loading the base graph, exporting, storing — with progress and
  error surfaces used by the model zoo and the Playground picker.

Only official architectures are accepted. A `.pt` whose family/size cannot be
matched to a bundled template is rejected with its own message; the exporter
also rejects any operator it has no mapping for, so a silently wrong graph is not
possible. Task heads compile too, and the Playground decodes and draws their
outputs (keypoints, rotated boxes, masks, class maps, top-5) exactly like the
bundled task graphs.

The export runs on the main thread and blocks for roughly 0.3 s on `yolo11n`
(1–2 s for a 600-node graph on a phone); the UI reports an `export` phase rather
than freezing a download bar.

## Precision

`pnpm smoke:parity` measures the parity between the engine graph and the exported
artifact instead of assuming it. For each bundled graph it runs the engine
executor (TensorFlow.js WebGPU, fp32) and the exported `.tflite` on the same
deterministic input, and applies two different rules because the two
accelerators are not the same arithmetic:

- **WASM (XNNPACK, fp32).** The exported graph reproduces the engine output:
  max absolute difference < 1e-2 in 640-px units, or relative difference < 1e-5.
  This is the reference.
- **WebGPU.** The accelerator runs most kernels in **fp16**, so its output is
  close to but not bit-identical with fp32: cosine similarity stays ≥ 0.9999 and
  box coordinates can differ by a fraction of a pixel. Detections do not move
  between backends at the default thresholds, but a borderline score near `conf`
  can flip. The UI reports the backend that actually ran, so a WebGPU frame is
  never presented as the fp32 result.

Worst output tensor per graph, measured with `pnpm smoke:parity` in headless
Chrome on an M-series laptop (every one of the 17 graphs is fully delegated to
WebGPU, so no number here is a WASM run mislabelled as WebGPU):

| graph | export | WASM maxDiff | WASM relative | WebGPU cosine |
| --- | --- | --- | --- | --- |
| yolov5nu | 10.8 MB / 279 ops | 1.98e-3 | 3.12e-6 | 1.000000 |
| yolov5su | 36.8 MB / 279 ops | 1.77e-3 | 2.77e-6 | 1.000000 |
| yolov8n | 12.9 MB / 259 ops | 1.10e-3 | 1.72e-6 | 1.000000 |
| yolov8s | 44.9 MB / 259 ops | 1.47e-3 | 2.30e-6 | 1.000000 |
| yolo11n | 10.7 MB / 352 ops | 2.08e-3 | 3.25e-6 | 1.000000 |
| yolo11s | 38.0 MB / 352 ops | 1.65e-3 | 2.59e-6 | 1.000000 |
| yolo26n | 9.9 MB / 401 ops | 1.47e-3 | 2.16e-6 | 1.000000 |
| yolo26s | 38.3 MB / 401 ops | 3.05e-3 | 4.54e-6 | 0.999999 |
| yolo11n-pose | 11.9 MB / 389 ops | 1.86e-3 | 2.83e-6 | 1.000000 |
| yolo11n-obb | 10.8 MB / 393 ops | 2.05e-3 | 3.20e-6 | 1.000000 |
| yolo11n-seg | 11.8 MB / 392 ops | 2.17e-3 | 6.32e-6 | 0.999979 |
| yolo11n-cls | 11.3 MB / 161 ops | 3.73e-7 | 2.59e-6 | 0.999975 |
| yolo26n-pose | 12.1 MB / 437 ops | 1.16e-3 | 1.71e-6 | 1.000000 |
| yolo26n-obb | 10.0 MB / 439 ops | 7.94e-4 | 1.24e-6 | 1.000000 |
| yolo26n-cls | 11.3 MB / 161 ops | 1.25e-6 | 5.99e-6 | 0.999977 |
| yolo26n-sem | 6.3 MB / 258 ops | 3.05e-5 | 1.67e-6 | 0.999995 |
| yolo26n-depth | 20.8 MB / 358 ops | 6.68e-5 | 4.51e-6 | 0.999999 |

Every WASM comparison also satisfies the relative rule (largest 6.3e-6), and the
largest absolute difference (3.1e-3 on yolo26s) stays more than 3× under the
1e-2 tolerance. The `.cls` graphs are the tightest in absolute terms because
their output is already a probability distribution in [0, 1].

## Measured numbers

Headless Chrome 141 on an M-series laptop, `pnpm smoke:litert` (warm = a second
inference after the first run, including the output readback):

| backend | model | compile | warm |
| --- | --- | --- | --- |
| WebGPU | yolov5nu | 115 ms | 11 ms |
| WebGPU | yolov5su | 143 ms | 10 ms |
| WebGPU | yolov8n | 120 ms | 9 ms |
| WebGPU | yolov8s | 156 ms | 10 ms |
| WebGPU | yolo11n | 129 ms | 9 ms |
| WebGPU | yolo11s | 139 ms | 11 ms |
| WebGPU | yolo26n | 123 ms | 14 ms |
| WebGPU | yolo26s | 144 ms | 12 ms |
| WebGPU | yolo11n-pose | 128 ms | 20 ms |
| WebGPU | yolo11n-seg | 127 ms | 12 ms |
| WebGPU | yolo26n-sem | 101 ms | 21 ms |
| WASM | yolo11n | 26 ms | 110 ms |

Compile time is dominated by shader compilation and weight upload, not by the
download: every graph comes from the same static host as the page. The first
inference after a compile pays kernel setup, which is why the reported warm
number is the second run.

## Testing

```bash
pnpm prepare:litert   # stage the runtime and rebuild the manifest
pnpm test             # manifest contract, accelerator rules, staged parts,
                      # checkpoint → tflite → decode integration
pnpm build && pnpm preview &
pnpm smoke:litert     # all 17 graphs in a real browser
pnpm smoke:parity     # the same 17 graphs: engine floor vs exported artifact
```

`pnpm smoke:litert` loads every manifest entry through `/playground?model=<id>`,
clicks the bundled sample and asserts: the reported backend matches
`navigator.gpu` + delegation, compile/warm timings are present, the output
shapes match the task's expected layout, every output value is finite, and a
detection appears for each detector. It then pins the CPU runtime with
`?backend=wasm` and checks that a build with an empty manifest renders the load
error rather than crashing. `LITERT_SMOKE_ONLY=yolo11n` narrows the run.

`pnpm smoke:parity` covers the exporter itself. It bundles
`scripts/parity-runtime.ts` with Vite, injects it into a page served by
`pnpm preview`, and for every bundled graph: loads `public/engine/<id>.json` plus
its weight parts, runs the engine executor on a deterministic NCHW input
(TensorFlow.js WebGPU, fp32), exports the same graph with `exportTfliteModel`,
and feeds the identical input to LiteRT on WASM and on WebGPU. It fails on a
missing output, a non-finite value, a WASM difference outside the tolerance, a
WebGPU cosine below 0.9999, or a graph the WebGPU delegate does not fully
accelerate (a silent fp32 claim is exactly what the gate exists to prevent).
`PARITY_SMOKE_ONLY=yolo11n` narrows the run.

Headless Chrome always exposes `navigator.gpu`, including inside the worker
realm, so the CPU test uses the query switch; the "no adapter API means WASM"
rule is unit tested in `litert-assets.test.ts`.

## Limits

- **No JSPI / threads.** Both need cross-origin isolation headers a plain static
  host does not set. Without JSPI, a graph that cannot be fully delegated to
  WebGPU runs entirely on WASM; the reported backend reflects that instead of
  hiding it. WASM is roughly an order of magnitude slower than WebGPU here.
- **No integer-quantised graphs.** The exports are float32; the loader rejects a
  graph whose input dtype is not float32 rather than feeding it the wrong
  tensor.
- **No custom `.tflite` upload.** The UI compiles an official `.pt` in the
  browser; it does not import a pre-built `.tflite`. A `.tflite` produced
  elsewhere carries its own layout and label contract, which the exporter owns
  today.
- **25 MiB per file.** Cloudflare Workers static assets reject anything larger,
  so a graph over the limit is split into ≤20 MiB parts and the manifest lists
  them. Deploying a split graph without its parts fails with "Asset chunk not
  found".
- **MIME types.** Serve `.wasm` as `application/wasm` (Cloudflare Workers static
  assets and Vite do); the glue is fetched as text and imported as a module, so
  `.js` must be `text/javascript`. `.tflite` is fetched as an array buffer, so
  its MIME type does not matter.
- **Memory.** A 44 MB graph is copied into the WASM heap and into GPU buffers;
  mobile browsers can evict the tab. One model stays resident, which bounds it.
