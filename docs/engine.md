# Browser YOLO engine

The engine is a small, self-contained graph runtime for the official YOLO
graphs. **The engine imports and compiles; LiteRT runs inference**; the exporter
in `app/lib/engine/export/` bridges the two. The fine-tuning framework that used
to live beside it is not part of this build.

## Layers

```text
scripts/prepare-engine-assets.ts  .pt -> graph JSON + float32 weight parts (build)
app/lib/engine/core/types.ts      Portable graph format
app/lib/engine/core/ops.ts        Graph ops implemented with TensorFlow.js
app/lib/engine/core/graph.ts      Graph executor
app/lib/engine/core/backend.ts    WebGPU / WASM / WebGL / CPU selection
app/lib/engine/import/pt.ts       Restricted pickle parser for official .pt
app/lib/engine/export/tflite.ts   Graph + weights -> .tflite flatbuffer
app/lib/engine/export/compile.ts  Browser orchestration + yolo-engine cache
```

TensorFlow.js supplies the executor's numerical kernels and is a
**devDependency**: the executor runs in the parity gate and the test suite,
never in the shipped app — every shipped model runs on LiteRT. The graph
format, operator translation and the LiteRT export belong to this project.
That distinction is important: the engine does not claim to implement its own
GPU kernels.

Bundled engine assets: every detection family in `n` and `s`, plus one `n` graph
per task head (pose, OBB, segmentation, classification, semantic, depth) so the
model zoo can demo each task without an upload. `pnpm prepare:engine` compiles
them from the official `.pt` checkpoints with the same `importPtCheckpoint` path
the browser uses, so a bundled graph is exactly what an upload would produce.
`pnpm engine:export:task` (`YOLO_PT_DIR=...`) materialises a task graph outside
the bundled inventory; it is not part of the build. Each manifest
entry for a task graph carries its `task` and `labels` (1000 ImageNet names for
`-cls`, 15 DOTA names for `-obb`, 19 semantic classes, one for pose/depth): the
detector needs one label per output class and would otherwise reject a non-COCO
head. Every `n` graph is a single `.bin`; only the `s` detection graphs are split
into parts. `pnpm prepare:engine` writes the manifest twice: the served copy at
`public/engine/manifest.json` and the importable copy at
`app/lib/engine/manifest.generated.json`, because Vite refuses `import`
statements that reach into `public/` while the catalog reads the manifest
synchronously during render. `pnpm engine:check` verifies the two copies are
byte-identical.

`pnpm prepare:engine` compiles only the `.pt` checkpoints on disk, reuses a
graph whose outputs are newer than its checkpoint, and accepts
`YOLO_MODELS=id,id` to narrow the set; `YOLO_FORCE_ENGINE=1` rebuilds after an
importer change. A dev checkout therefore bundles what it fetched, and the
playground/zoo send every other preset to the `.pt` import lane.

An uploaded official `.pt` never reaches this runtime as a graph the visitor
cannot run: it is imported with the same templates, then exported to LiteRT (see
[litert.md](litert.md)), and `pnpm smoke:parity` checks that the export reproduces
the engine's own numbers for every bundled graph. m/l/x users therefore need no
build step either: the browser compiles the official `.pt`.

## Operator coverage

`core/ops.ts` contains the YOLO hot path. `core/ops-extra.ts` adds the standard
operators beyond it, drawn from the ESP-DL opset-18 support matrix:

The bundled graphs and all 47 bundled templates (`public/engine/templates/`) use
only the hot path — `Conv`, `Sigmoid`, `Mul`, `Add`, `Concat`, `MaxPool`,
`Resize`, `Reshape`, `Transpose`, `Softmax`, `Slice`, `Sub`, `Div`, `Split`,
`MatMul`, `Cos`, `Sin`, `ConvTranspose`, `GlobalAveragePool`, `Flatten`, `Gemm`,
`Clip`, `Exp` — so nothing under `ops-extra.ts` runs on a shipped model. It is
kept for what the format accepts and not what any bundled graph needs: the
executor implements those operators so a graph that uses one fails at the
exporter, where the reason is a missing TFLite mapping, instead of at run time
with an unknown op, and `ops-extra.test.ts` covers each of them. The extra
operators are not mappable to LiteRT (`op-map.ts` covers the 24 the exporter
emits), so a graph that depends on one cannot be compiled by the visitor either.

```text
Add, AveragePool, BatchNormalization, Cast, Clip, Concat, Conv, DepthToSpace,
Div, Elu, Equal, Exp, Expand, Flatten, GRU, Gather, GatherElements, Gemm,
GlobalAveragePool, Greater, GreaterOrEqual, HardSigmoid, HardSwish, Identity,
LSTM, LeakyRelu, Less, LessOrEqual, Log, MatMul, MaxPool, Mod, Mul, Neg, PRelu,
Pad, Pow, ReduceL1, ReduceL2, ReduceLogSum, ReduceLogSumExp, ReduceMax,
ReduceMean, ReduceMin, ReduceProd, ReduceSum, ReduceSumSquare, Relu, Reshape,
Resize, ReverseSequence, ScatterND, Sigmoid, Slice, Softmax, SpaceToDepth,
Split, Sqrt, Squeeze, Sub, Swish, Tanh, TopK, Transpose, Unsqueeze
```

Additional common operators implemented in `ops-extra.ts` include `Abs`, `Sin`,
`Cos`, `Tan`, `Sinh`, `Cosh`, `Erf`, `Scan`-free shape helpers (`Shape`, `Size`,
`Range`, `Tile`), `Where`, `GatherND`, `OneHot`, `NonZero`, `Max`, `Min`,
`Sum`, `Mean`, `ConvTranspose` and the common activation/logical operators.

The YOLO graphs use only GPU-friendly operators. The non-YOLO additions (GRU, LSTM,
ScatterND, ReverseSequence) execute on the CPU with TensorFlow.js tensor
reads/writes; they are for inference-only graphs of an imported format this app
does not ship. Attributes not implemented by a given operator still fail loudly
instead of being silently ignored.

Attributes and layouts that are easy to get wrong:

- **Reduction axes.** Opset 18 supplies `axes` as an optional second input as
  well as the legacy attribute. `ReduceMax/Mean/Sum/Min/Prod/L1/L2/LogSum/
  LogSumExp/SumSquare` read either form, so a newer export is not reduced over
  every axis by accident.
- **Pooling.** `MaxPool` honours `ceil_mode` by padding the tail so the trailing
  window still has a valid footprint. `AveragePool` with
  `count_include_pad=0` counts only cells that exist in the input; the divisor
  comes from a mask built on the unpadded tensor and padded once.
- **`ConstantOfShape`.** Its fill value is a one-element tensor attribute. The
  importer keeps that scalar, so a non-zero constant survives the import
  instead of silently becoming zero.
- **`ScatterND`.** The result keeps the data tensor's dtype; returning float32
  for an int32 input would change what downstream `Cast`/`Shape` logic sees.
- **`ReduceLogSumExp`.** Computed max-shifted, so large finite inputs do not
  overflow through `exp` before the logarithm.

## Raw graph contract

All four detection families are exported in their raw, pre-NMS form:

```text
input:  images  [1, 3, 640, 640]  NCHW, RGB, 0..1
output: output0 [1, 84, 8400]     4 xyxy boxes in input pixels + 80 class scores
```

The 8400 anchors are the concatenation of P3 (80x80), P4 (40x40), and P5
(20x20), strides 8/16/32. The v26 export is produced with the end-to-end branch
disabled so it has the same raw contract as v5u/v8/v11. NMS is done by the
inference worker's decoder.

## Backends

| backend | role |
| --- | --- |
| WebGPU | preferred; used when the browser exposes it |
| WASM | portable CPU fallback; the TFJS WASM binaries are served locally |
| WebGL | optional fallback; never the preferred path |
| CPU | test and last-resort fallback |

The selected backend is reported by the UI. A backend failure falls back rather
than breaking the page.

## Training honesty

The fine-tune stack — target assignment, per-task losses, checkpoints and the
optimiser loop — is not part of this build. If it ever returns, keep its honesty
rules: static centre/size assignment rather than Ultralytics TAL, no objectness
invention, and no PyTorch-equivalence claim.

## Official PyTorch `.pt` files

The model zoo compiles **official Ultralytics detection, pose, OBB,
segmentation, semantic, depth and classification checkpoints** directly in the browser. Detection covers v5u / v8 / v11 / v26
n/s/m/l/x; pose and OBB cover the official YOLO11/YOLO26 checkpoints and
segmentation covers YOLO11, all with bundled templates:

```text
.pt ZIP
  data.pkl   -> restricted, inert pickle parser (no GLOBAL execution)
  data/*     -> raw tensor storage
       |
       +-> bundled graph template in public/engine/templates/<model>.json
       +-> BatchNorm folded into Conv weights/biases
       +-> EngineGraph + float32 weight blob
       +-> app/lib/engine/export/ -> .tflite -> LiteRT inference
```

The parser is in `app/lib/engine/import/pt.ts`. It only understands the pickle
opcodes used by official checkpoints, never invokes arbitrary Python globals,
and caps input size. The templates under `public/engine/templates/` contain
topology, initializer metadata and non-trainable constants, not model weights.
They are committed artifacts: the maintainer toolchain that produced them from
official exports is not part of the deployment and is not needed to build, test
or run the app — `pnpm prepare:engine` and `pnpm engine:export:task` consume them
from `.pt` checkpoints.

Limits of direct `.pt` loading:

- detection, pose, OBB, YOLO11 segmentation, YOLO26 semantic/depth and
  classification; nothing is silently treated as detection
- segmentation supports the raw two-output YOLO11 shape: [1, 116, 8400] plus
  [1, 32, 160, 160]; masks are drawn as an overlay
- OBB currently supports raw `xywh + classes + angle` output and uses polygon
  IoU for NMS
- pose currently supports the raw `[1, 56, 8400]` output (17 keypoints, 3 dims)
- detection templates use the official 80 classes; pose uses one person class
- classification templates use the official 1000 ImageNet classes at 224 px
- semantic templates are the YOLO26 `-sem` graphs at 640 px with a `[1, C, 80, 80]`
  logits output (19 Cityscapes-style classes). The template keeps the head's
  logits instead of the `ArgMax` a standard export folds in, because a
  class-index output would destroy the per-class probabilities the decoder needs
- depth templates are the YOLO26 `-depth` graphs at 640 px with a `[1, 1, 640, 640]`
  output; the value is relative depth (see docs/tasks.md), not metres
- the classification graph ends in its own Softmax and its preprocessing is
  scale-and-centre, not letterbox, so no box coordinate exists anywhere in that
  path
- fixed 640 px input, matching the exported templates
- custom modules and custom heads are rejected

Custom architectures are out of scope. Only official v5u/v8/v11/v26 graphs have a
bundled template, and the exporter rejects any operator it cannot map, so a
converted custom module cannot be silently half-supported.
