# Task support matrix

The browser inference path is expanded one task at a time. Detection remains
the stable default; a task head ships only when its decoder, labels and
documentation exist together. Annotation and browser training were removed from
this build: there are no annotation routes, no trainer and no checkpoint code.
The historical design is summarised at the end.

| Task | Inference | `.pt` templates |
| --- | --- | --- |
| Detection | ✅ boxes + NMS | ✅ 20 official models |
| Pose | ✅ decoded · drawn | ✅ 6 official models |
| OBB | ✅ decoded · drawn | ✅ 6 official models |
| Segmentation | ✅ decoded · drawn | ✅ 3 official YOLO11 models |
| Semantic | ✅ decoded · drawn | ✅ 3 official YOLO26 models |
| Depth | ✅ decoded · drawn | ✅ 3 official YOLO26 models |
| Classification | ✅ top-5 | ✅ 6 official YOLO11/YOLO26 models |

`Inference` means how far the **browser inference path** gets. Every task is
decoded in the inference worker (`app/lib/inference/task-decode.ts`): pose
keypoints and OBB corners ride on the `Detection` attachments, instance masks
on `mask`, and the frame-level heads (cls top-5, semantic class map, depth map)
come back as `InferenceResult.extras`. The playground draws skeletons, rotated
quads, tinted masks, the Cityscapes palette and the depth colour map, and the
Performance panel keeps the raw output shapes.

Every task also ships one bundled `n` graph (see `docs/model-assets.md`), so the
model zoo can run a demo of that head without an upload: `yolo11n-{pose,obb,
seg,cls}` and `yolo26n-{pose,obb,cls,sem,depth}`. YOLO26 has no segmentation
template, so the segmentation demo uses the YOLO11 graph.

## Detection

```text
input:  [1, 3, 640, 640]   NCHW, RGB, 0..1
output: [1, 84, 8400]      4 xyxy boxes in input pixels + 80 class scores
```

Inference: raw anchor-free output; decode, class-wise NMS and un-letterbox in
the worker. The 8400 anchors are P3/P4/P5 at strides 8/16/32. The boxes are
already absolute pixels in the letterboxed frame and the class scores are
already sigmoid-ed, so there is no objectness multiply and no softmax. YOLO26
is exported with `end2end=False`, so it shares this raw contract. The v5u, v8,
v11 and v26 exports all decode through the same path.

Limits: the published presets are 80-class COCO detectors; a detection's
confidence is its winning class score; class-wise greedy NMS is capped at 300
detections by default (the playground exposes `conf` and `iou`).

## Pose (`-pose`)

```text
input:  [1, 3, 640, 640]
output: [1, 56, 8400]   4 box + 1 person score + 17 × (x, y, visibility)
```

Inference: decoded into person boxes, 17 COCO keypoints and the skeleton; the
playground draws boxes, joints and edges. Keypoints are `(x, y, visibility)` in
letterbox pixels, un-letterboxed like boxes. The visibility channel is a
confidence that the joint is present and unoccluded, and the overlay hides any
point or edge below 0.25.

Limits: one person class; the skeleton is drawing metadata, not part of the
tensor; boxes are NMS-suppressed like detection. Keypoint jitter between frames
is a post-processing and resolution effect as much as a model effect.

Historical (removed build): annotation stored 17 keypoints with a COCO
visibility flag and training used L1 on coordinates plus BCE on visibility.
Neither ships.

## OBB (`-obb`)

```text
input:  [1, 3, 640, 640]
output: [1, 20, 8400]   4 cx,cy,w,h + 15 class scores + 1 angle
```

Inference: the four corners are rebuilt from centre, sides and angle,
un-letterboxed point-wise (letterboxing is a uniform scale plus a translation,
so the angle is not rescaled), and suppressed with polygon IoU. The playground
strokes the rotated quads. The 15 classes are DOTA v1, not COCO.

Limits: the angle is periodic — a half-turn is the same rectangle and `w`/`h`
can be swapped with a quarter-turn shift — so an angle cannot be compared with
a plain difference; corner ordering matters. Polygon NMS is O(n²) in kept
candidates, so the 300-detection cap matters more here.

Historical (removed build): annotation stored four normalised corners
(YOLO-OBB rows) and training used CIoU plus class BCE plus a half-turn-wrapped
angle loss. Neither ships.

## Segmentation (`-seg`)

```text
input:  [1, 3, 640, 640]
output: [1, 4 + C + 32, 8400]  boxes, class scores, 32 mask coefficients
        [1, 32, 160, 160]      prototype masks
```

Inference: boxes and class scores decode exactly like detection. The 32 extra
channels are coefficients, not pixels: a surviving box's mask is
`sigmoid(coefficients · prototype) ≥ 0.5`, drawn as a tinted overlay at
prototype resolution (160 × 160, one cell per 4 × 4 input pixels). Two outputs
per frame, so transfer and allocation cost roughly doubles, and masks are
computed after NMS, so cost scales with kept boxes.

Limits: masks stay at prototype resolution rather than source resolution; the
prototype tensor alone is 32 × 160 × 160 × 4 B ≈ 3.3 MB per frame. YOLO26 has
no segmentation template, so only YOLO11 seg checkpoints and graphs ship.

Historical (removed build): annotation stored normalised polygons and training
used a BCE-plus-Dice mask term at proto resolution. Neither ships.

## Classification (`-cls`)

```text
input:  [1, 3, 224, 224]   the checkpoint's training resolution (-cls exports at 224)
output: [1, C]             a softmax distribution over the classes
```

Inference: decoded into a top-5 list, both for the bundled `-cls` graphs and
for an official `.pt` compiled in **Your models**. The graphs published in
`assets-v1` today were exported at 640 px before the export rule changed; the
next maintainer export and release produces them at 224 px. Read `inputSize`
from `public/litert/manifest.json` instead of assuming either value.

Limits: one label per image; multi-label classification (sigmoid outputs, one
loss per tag) is a different head and is not shipped. The graph's class count
is fixed at 1000 ImageNet classes. The shared inference worker letterboxes
every graph (grey pad, no crop), so the framing is not the scale-and-centre
preprocessing a classifier would normally use; a task-specific preprocessor is
future work, not a shipped feature.

Historical (removed build): a training design fine-tuned `-cls` with
cross-entropy on the graph's softmax probabilities and recorded top-1/top-5.
Neither the trainer nor the checkpoint path ships.

## Semantic segmentation (`-sem`)

```text
input:  [1, 3, 640, 640]   letterboxed like detection, not centre-cropped
output: [1, 19, 80, 80]    per-pixel class logits at stride 8 (engine template)
```

Inference: the logits are argmaxed per cell and the playground paints the class
palette over the frame; the Performance panel keeps the raw output shape. The
bundled engine template emits `[1, 19, 80, 80]` for the YOLO26n graph, while a
full-resolution LiteRT preset can emit `[1, C, 640, 640]` logits; read the
manifest and the reported shape rather than assuming one grid.

Limits: one class per pixel, so touching instances are one region; there is no
NMS, no per-object confidence and no notion of separate objects. A boundary is
only as sharp as the logits grid. The class imbalance of a street scene is not
re-weighted, and pixel accuracy alone is misleading (background dominates).

Historical (removed build): annotation stored a dense index map and training
used per-pixel cross-entropy with mIoU. Neither ships.

## Depth (`-depth`)

```text
input:  [1, 3, 640, 640]   letterboxed like detection
output: [1, 1, H, W]       one positive depth per pixel (640 × 640 in the templates)
```

Inference: the depth map is normalised to the frame's range and the playground
shades it with a colour ramp.

The value is *relative* depth: the YOLO26 head emits
`exp(cal_a · log depth + cal_b)` with the log-depth clamped to `[-4, 5]`, so the
numbers run about 0.018–148 and are defined only up to an unknown scale. A
street scene through the n checkpoint spans roughly 2.4–19 with a median near 5.

Limits: relative units, not metres — never compare the output with a metric
benchmark without stating a scale alignment. Only one depth value per pixel is
produced (no ordinal or distributional head), and the colour ramp is a viewer,
not a calibrated colour map. A depth graph that emits several scales, inverse
depth or normalised disparity is a different contract and needs its own
adapter.

Historical (removed build): annotation stored a dense depth map plus a validity
plane and training used a masked log-space L1 with AbsRel and δ<1.25. Neither
the annotation tool nor the trainer ships.

## What is tested today

Unit and integration suites (`pnpm test`):

- inference — `app/lib/inference/{decoder,task-decode,litert-assets,litert-assets.manifest,client,worker,download}.test.ts` decode every head, enforce the manifest contract and cover the worker protocol;
- engine — `app/lib/engine/**` covers the catalog, the `.pt` importer, the exporter (flatbuffer, shapes, local model, compile), the store and the operator/graph suites;
- rooms — `app/features/playground/{lib,media,overlay,panels,model-memory}.test.*`, `app/features/zoo/{catalog,use-compile-model,your-models}.test.*`, the Learn and architecture suites, and `app/components/{ui,layout}.test.tsx`;
- scripts — `scripts/server-url.test.mjs`.

Gates:

- `pnpm engine:check` — bundled graphs, templates, offsets and operator coverage;
- `pnpm assets:verify --profile release` — every locked weight by size and SHA-256;
- `pnpm smoke` — every route renders its expected heading, and the playground renders a canvas and labels `?model=yolo11n`;
- `pnpm smoke:litert` — loads every bundled graph, checks the backend/delegation report, timings, expected output layout, finite values and a detection per detector;
- `pnpm smoke:parity` — engine reference versus the exported `.tflite` on WASM and WebGPU;
- `pnpm build` — prerenders every route and fails on a missing page or a file over 25 MiB.

The Learn curriculum is updated alongside each supported stage; it must not
claim a task is available before its inference contract is real.

## Historical: the removed annotation/training build

A previous lineage shipped annotation rooms and a browser trainer. It is not in
this build: there is no `annotate/` or `train/` code, no annotation route, no
checkpoint format and no `pnpm smoke:engine`. Its dataset schema, label
formats, losses and metrics are recorded in
[goals/full-task-support.md](goals/full-task-support.md) (historical) and in the
git history. Do not describe those features as current in a lesson or a doc.
