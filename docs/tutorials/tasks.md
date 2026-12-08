# Task families

One backbone, one neck, one deployment target — and seven different output
contracts. A YOLO task family is not a different network so much as a different
promise about what a tensor means: a list of boxes, a list of boxes plus
coefficients, a class per pixel, a depth per pixel, a box with joints, a box
with an angle, or a single score vector. Choosing the task fixes the head, the
label file, the post-processing, the metric and what "correct" means.

This document is the syllabus for teaching those seven contracts, one at a time.
It is an outline, not a lesson: nothing here is imported by the app, and it is
written so that each section can become one Learn lesson without further
research.

- Support matrix (the source of truth for what runs): [../tasks.md](../tasks.md)
- Graph runtime and raw tensor contract: [../engine.md](../engine.md)
- Curriculum accuracy rules: [../content.md](../content.md)

> **Status, 2026.** This build ships inference only: the playground runs bundled
> LiteRT graphs, and **Your models** on `/zoo` compiles an official `.pt` to
> LiteRT. Annotation and browser fine-tuning are not part of this build. The
> label formats, output contracts and metrics below are reference specifications
> for that future work, not descriptions of shipped UI.

## Status vocabulary

Every section states one of two statuses, used strictly:

| status | meaning |
| --- | --- |
| **inference only** | the model zoo compiles an official `.pt` to LiteRT and the playground reports the task's output tensors; there is no annotation tool and no training in this build |
| **planned** | no browser code exists for the task; the contract below is the specification to build against |

What this lab actually runs today:

- **Detection** — inference only. The playground decodes raw detection graphs.
- **Pose** — inference only. The playground decodes boxes, 17 keypoints and the
  skeleton.
- **OBB** — inference only. The playground decodes rotated boxes.
- **Instance segmentation** — inference only. The playground decodes boxes and
  masks.
- **Classification** — inference only. The playground decodes the class score
  vector.
- **Semantic segmentation** — inference only. The playground decodes dense class
  logits.
- **Depth** — inference only. The playground decodes the relative-depth map.

The annotation formats, training losses and evaluation metrics below describe
what a future annotation/training feature would need; they are not shipped
behaviour.

## At a glance

| Task | Suffix | What one row of the output is | Post-processing | Label file | Primary metric | In this lab |
| --- | --- | --- | --- | --- | --- | --- |
| Detection | *(none)* | 4 box coords + C class scores | class-wise NMS, un-letterbox | `cls cx cy w h` | COCO AP@0.5:0.95 | inference only |
| Instance segmentation | `-seg` | detection row + 32 mask coefficients | NMS, then coefficient · prototype | polygon points | mask AP | inference only |
| Semantic segmentation | `-sem` | one class per pixel, nothing per object | per-pixel argmax + palette | index mask PNG | mIoU | inference only |
| Depth | `-depth` | one relative depth per pixel | colormap from the frame range | 16-bit depth PNG + validity PNG | AbsRel, δ<1.25 | inference only |
| Pose | `-pose` | 4 box coords + 1 person score + 17 × (x, y, v) | NMS, visibility threshold | `cls cx cy w h px py v …` | OKS AP | inference only |
| OBB | `-obb` | 4 rotated-box numbers + 15 class scores + 1 angle | polygon IoU NMS | 8 corner coords | rotated AP@0.5 | inference only |
| Classification | `-cls` | one score vector per image | softmax + top-k | folder per class | top-1 / top-5 | inference only |

## Detection

**Status: inference only.** `yolo11n.pt` and the bundled `yolo11n` graph are the
reference; v5u, v8, v11 and v26 all share the same raw contract.

### Output contract

```text
input:  images  [1, 3, 640, 640]   NCHW, RGB, 0..1
output: output0 [1, 84, 8400]      4 xyxy boxes in input pixels + 80 class scores
```

8400 anchors are P3 (80 × 80, stride 8), P4 (40 × 40, stride 16) and P5
(20 × 20, stride 32) flattened row-major. The boxes are already absolute pixels
in the letterboxed 640 frame and the class scores are already sigmoid-ed, so
decoding is a threshold, an NMS and an un-letterbox — not a softmax and not an
objectness multiply. There is no objectness channel in these graphs; a
detection's confidence is its winning class score.

The engine graphs are exported with the head left raw. YOLO26 is exported with
`end2end=False`, so `yolo26n` has the same `[1, 84, 8400]` shape, and the
bundled LiteRT `yolo26n.tflite` uses that raw contract too. YOLO26 *can* be
exported end-to-end as `[1, 300, 6]` (`x1, y1, x2, y2, score, class`), which
needs no NMS, but this build ships no such graph: the decoder and
`expectedOutputLayout` expect the raw anchor-free layout for every bundled
preset. Mixing the two layouts is the most common integration bug when you
bring your own graph.

### Annotation format

Ultralytics YOLO text, one file per image, one row per object:

```text
cls cx cy w h
```

`cls` is a zero-based class index resolved through `data.yaml` `names`; the four
coordinates are normalised to the **original** image, not to 640 and not to the
letterboxed frame. Annotation tooling stores every box as normalised `cx, cy, w, h` and
only converts at the render and export boundary. Export writes
`data.yaml` plus `images/<split>/…` and `labels/<split>/…`; import accepts
`data.yaml`, `classes.txt` or `obj.names` to recover class names.

### Evaluation metric

COCO AP. Per image and per class, predictions are sorted by score and greedily
matched to ground truth at the IoU threshold being evaluated (0.5 for AP50), then
precision/recall is integrated over the ranked list to give AP. mAP@0.5:0.95
averages AP over ten thresholds (0.50, 0.55, … 0.95), which is why it is always
lower than AP50. Report AP50, AP75 and the small/medium/large splits separately
when the object-size mix matters — a single mAP hides a detector that only works
on buses.

The browser does not compute COCO AP; the playground reports counts and
timing; losses need a training setup outside this build. Honest local evaluation means exporting the labelled split
and running the official evaluator offline.

### Training loss

This project's loss consumes the pre-NMS tensor directly:

```text
box:   (1 - CIoU) + 0.5 * smoothL1   on assigned anchors
class: binary cross entropy on clipped probabilities, positive weight 10
```

Assignment is a documented static centre/size rule with a 3 × 3 neighbourhood,
not Ultralytics TAL. There is no objectness term because the graph has no
objectness channel. Ultralytics' own trainer uses TAL plus (in v8/v11) a DFL box
term that v26 removes — worth teaching as the difference between "the graph is
the same" and "the optimisation is not".

### Browser constraints

- Fixed 640 input; letterbox before the graph runs (an `OffscreenCanvas` in the
  inference worker, canvas and `ImageData` in the playground) and un-letterbox
  back to source pixels before the UI sees anything.
- Class-wise greedy NMS over the decoded arrays, capped at 300 detections by
  default; the Playground exposes `conf` and `iou` sliders seeded at 0.25 / 0.45,
  and the task heads use the same defaults without sliders.
- WebGPU is preferred, WASM is the portable fallback, WebGL is optional and CPU
  is a last resort. One model resident at a time; a load disposes the previous
  session.
- Batch 1 for both inference and training. Full backpropagation is memory-bound;
  start at nano.

### Lab exercise

1. Open `/playground`, choose `yolo11n`, start the webcam at the default
   `conf=0.25`, `iou=0.45`, and note the detection count.
2. Raise `conf` to 0.6, then 0.8. Record which classes vanish first. A detector
   that loses small or occluded objects early is confidence-limited, not
   class-limited.
3. Lower `iou` to 0.2 with `conf` back at 0.25 on a crowd scene. Two nearby
   people merging into one box is suppression, not a model error.
4. In an external annotation tool, create a dataset, box 10 images, and export
   the zip. Check that every row has exactly five columns, that the class index
   matches `data.yaml`, and that the coordinates are 0..1 fractions of the
   original image.
5. Optional: in an external training setup, pick `yolo11n`, run a single epoch
   and confirm the loss falls before you trust any of the numbers.

## Instance segmentation (`-seg`)

**Status: inference only.** `yolo11{n,s,m}-seg` templates decode boxes and masks in
the model zoo. Annotation and training are not part of this build; the format
below is the specification a future tool would follow.

### Output contract

```text
input:       images     [1, 3, 640, 640]
output 0:    output0    [1, 116, 8400]   4 + 80 classes + 32 mask coefficients
output 1:    output1    [1, 32, 160, 160]  prototype masks
```

Boxes and class scores decode exactly like detection. The extra 32 channels are
coefficients, not pixels: the mask for a surviving box is
`sigmoid(coefficients · prototype) ≥ 0.5`, evaluated once per NMS survivor. The
prototype grid is 160 × 160, i.e. one cell per 4 × 4 input pixels, and this lab
keeps masks at that resolution — the overlay is a display artefact, not a polygon
you can export. The prototype tensor alone is 32 × 160 × 160 × 4 B ≈ 3.3 MB per
frame, and the per-pixel coefficient loop is the dominant post-processing cost.

### Annotation format

YOLO segmentation text, one row per object: class index followed by normalised
polygon points.

```text
cls x1 y1 x2 y2 x3 y3 …
```

At least three points, ordered around the boundary, normalised to the original
image. Upstream rasterises polygons to masks during training; holes and
multi-part objects need either several polygons for the same object or a mask
format, and the format below cannot express a hole.

A future annotation tool would store exactly those polygons. Its mask room would add a polygon with a new-mask action, click
each vertex and click the first point again to close the shape; drag a vertex to
reshape it, drag inside the mask to move it, **Add point** splits the edge after
the selected vertex and **Remove point** deletes one. A mask may never drop below
three points, and the class palette assigns the class index the row carries.

Export writes `cls x1 y1 …` rows plus a `# yolo-lab-task: segment` comment in
`data.yaml`. Ultralytics ignores YAML comments; the import design reads the marker first
because row width alone is ambiguous — nine columns are also a four-point OBB row
and eleven are also a two-keypoint pose row.

### Evaluation metric

COCO mask AP: identical greedy matching and AP integration, but IoU is computed
between rasterised masks instead of boxes. Report box AP and mask AP together —
a mask head adds no localisation to the box, so a good mask AP with a poor box AP
means the polygons are drawn from shrunken boxes.

This build does not compute COCO mask AP. The training design would report
mean mask IoU over the labelled objects plus an object-level mask AP@0.5, which
ranks one detection per object before any NMS. Both are useful for watching a run
converge and neither is a benchmark number: export the split and run the official
evaluator for that.

### Training loss

Detection losses (CIoU box + BCE class) plus a mask term: BCE over
`coefficients · prototype` after a sigmoid, with the ground-truth mask cropped to
its box and resampled to prototype resolution. Masks are only supervised for
positive samples, and only inside the box — the pixels outside the assigned box
are not evidence. A Dice term is optional but not the default; a segmentation
checkpoint is not "detection with a free mask".

The training design's term is `segMaskLoss`: BCE from the mask logits plus a per-object Dice
term, both at 160 × 160. It is evaluated on the logits rather than a thresholded
mask, so the gradient reaches both the coefficient channels and the proto branch —
which is why a fine-tuned segmentation graph changes both. The ground-truth mask
is the rasterised polygon at proto resolution, sampled at cell centres in
letterboxed input pixels; it is not cropped to the box, because the polygon is
already the object. Each labelled object claims the same 3 × 3 anchor
neighbourhood its box claims, the resulting slots are padded and masked per
batch, and epoch metrics record `maskLoss` next to `boxLoss` and `classLoss`.

### Browser constraints

- Two outputs per frame, so the transfer and allocation cost roughly doubles.
- Masks are computed after NMS, so cost scales with kept boxes, not with the
  8400 raw anchors.
- Store 160 × 160 per mask (25.6 kB as `Uint8Array`), draw by scaling 4 px per
  cell at 640 input; do not upsample to source resolution.
- Fine-tuning adds the 160 × 160 target raster to every sample. It is small next
  to a 640 × 640 × 3 input, but the mask term makes each step read back more
  tensors, so a segmentation epoch is slower than a detection epoch at the same
  batch size.
- Assignment is still the documented static centre/size rule, not TAL. The mask
  target is a rasterised polygon at 160 × 160; a hole or a second part needs a
  second polygon, which the loss treats as a second object.

### Lab exercise

1. Open `/zoo`, drop the official `yolo11n-seg.pt` into **Your models** (the
   importer reads the task from the checkpoint's model class and the
   family/size from the filename, and the compile starts by itself), then run
   it in the playground on an image with thin structures (bike spokes,
   railings, a chair frame).
2. Compare each mask to its box. Where the mask is much tighter than the box, a
   box-only detector would have been wrong about the geometry; where the mask
   leaks outside the object, the coefficient · prototype product crosses the 0.5
   threshold outside the object and the box is the only thing holding it back.
3. Note that the threshold is fixed at 0.5 in the decode path. Pick a
   semi-transparent object and describe what a per-class threshold would change.
4. Check the reported inference time against the same image with `yolo11n.pt`.
   The difference is the second head's compute, not mask drawing.
5. In an external annotation tool, make a mask dataset, add two photos, and
   outline one object in each with six or more points. Export the YOLO seg zip
   and open a label file: the row is the class id followed by x y pairs, and
   `data.yaml` carries `# yolo-lab-task: segment`.
6. Import that zip back into the same external tool. It reopens the mask
   editor, not the box editor, because the declared task travels with the
   dataset. Split one image into val, load
   `yolo11n-seg.pt` in an external training setup, and start one epoch: the metrics table gains
   `mask`, `mask IoU` and `mask AP50` columns, and the checkpoint records
   `task: segment` with the proto shape.
7. Compare the reported mask IoU against what your eyes say about the boundary.
   A high IoU with a visibly wrong silhouette means the object is large relative
   to the mask grid, and 160 × 160 is the resolution that decision is made at.

## Semantic segmentation (`-sem`)

**Status: inference only.** `yolo26n-sem.pt` is the reference; its bundled template
emits `[1, 19, 80, 80]` logits at 640 px.

### Output contract

```text
input:  images  [1, 3, 640, 640]   letterboxed like detection
output: output0 [1, 19, 80, 80]    one logit vector per grid cell
```

There are no boxes and no per-object scores. Every grid cell is a prediction over
the C classes, reduced with an argmax at inference and consumed as logits by the
training loss. Nothing is suppressed: no NMS, no per-object confidence and no
notion of "20 objects in this image".

A standard export folds an `ArgMax` into the semantic graph and
emits `[1, H, W]` class indices. That layout is fine for a demo and useless for
training — it has no gradient and no per-class score — so the bundled templates
are exported from the classifier logits instead. `decodeSemanticTensor` refuses a
non-rank-4 output rather than guessing which one it received.

### Annotation format

One label image per input image, same size, one value per pixel:

- a single-channel PNG of class indices (`0..254`), `255` for "no label";
- class names in `data.yaml`, plus a `# yolo-lab-task: semantic` marker the annotation design
  writes and reads back;
- no text rows and no boxes.

The future annotation tool would store the map on its own grid (capped at 512 px on the longer side)
and paint cells with a round brush; export resamples nearest-neighbour up to the
source size, so the PNG never claims sub-cell detail. Import maps a value that
names no class to void instead of clamping it onto a real class, and reads a
coloured palette PNG through its red channel with a warning: a palette carries no
class index.

### Evaluation metric

mIoU: per class, intersection over union of the predicted and ground-truth pixel
sets, ignoring void pixels; then the unweighted mean over the classes that appear
in the split. Pixel accuracy is reported next to it only because it is the number
that looks good while a model predicts background everywhere — a 95 % background
dataset gives 95 % accuracy to that model.

### Training loss

Per-pixel cross-entropy over the class logits with the void index masked out of
both the numerator and the divisor. There is no box term and no assignment step:
every labelled pixel is a training sample, which is why semantic segmentation
tolerates ragged objects that detection cannot box cleanly. Letterbox padding
becomes void, so the loss never teaches a class for the grey bars.

### Browser constraints

- A dense output is `H × W × C` floats; at 640 × 640 with 19 classes that is
  ~31 MB in fp32 before reduction. The executor reduces with argmax as early as
  possible and keeps the index map.
- Display needs a palette and alpha compositing; drawing 20+ classes as boxes is
  not an option, so the inspection UI is a canvas overlay, not a box editor.
- No NMS means stable frame-to-frame output but also no way to filter a bad
  region — temporal smoothing belongs in the display layer.
- Preprocessing follows the detection letterbox (the bundled graph was exported
  that way), and the training target is projected through the same letterbox so
  both paths agree.

### Lab exercise

1. In an external annotation tool, create a semantic dataset with three
   classes, paint one region per class on an image, export the zip and open
   `masks/train/<image>.png` in an image editor. Confirm
   the pixel values are the class indices and that unpainted pixels are
   255.
2. Import that zip into a second dataset in the same external tool and confirm
   the classes and the mask survive the round trip; a value the class list does
   not name must come back as void, not as class 0.
3. In an external training setup, fine-tune `yolo26n-sem` for a few epochs on
   the dataset and watch mIoU. Then
   predict one class everywhere and compare mIoU with pixel accuracy: the gap is
   the reason mIoU is the headline metric.

## Depth (`-depth`)

**Status: inference only.** `yolo26n-depth.pt` is the reference; its bundled
template emits `[1, 1, 640, 640]` relative depth at 640 px.

### Output contract

One value per pixel: relative depth, positive everywhere.

```text
input:  images  [1, 3, 640, 640]   letterboxed like detection
output: output0 [1, 1, 640, 640]   one depth per pixel, no boxes and no scores
```

The YOLO26 head emits `exp(cal_a · log depth + cal_b)` with the log-depth clamped
to `[-4, 5]`, so the values run about 0.018–148 and the calibration pair is
identity unless the checkpoint was calibrated. That means *relative* depth: the
map orders the scene correctly and is defined only up to an unknown scale, not in
metres. Measure the shape and range of your own checkpoint before trusting a
colormap; a street scene through the n checkpoint spans roughly 2.4–19 with a
median near 5.

As with `-sem`, the exported shape must be measured, not assumed. A depth head
that emits several scales, an inverse depth, or a normalised disparity is a
different contract and needs its own adapter, not a reinterpretation of this one.

### Annotation format

A dense depth map aligned to the image plus a validity plane:

- `depth/<split>/<stem>.png` — 16-bit greyscale, `code = round(depth × 100)`, so
  0.01 units of resolution up to 655.35;
- `depth_valid/<split>/<stem>.png` — 8-bit greyscale, 0 means "no label", any
  other value means labelled;
- class names in `data.yaml` (one placeholder for a depth dataset, because a
  dataset record always carries a class list) and a `# yolo-lab-task: depth`
  marker the annotation design writes and reads back;
- no text rows and no boxes.

The future annotation tool would store the map on its own grid (capped at 512 px on the longer side)
as a `Float32Array` of depths plus a `Uint8Array` of validity flags. It paints a
round brush at the depth chosen on a logarithmic slider, erases back to "no label"
(clearing the value, so no stale depth stays under an invalid cell), and refuses
to store an all-invalid map: an image nobody painted stays unlabelled. Export
resamples nearest-neighbour up to the source size; import samples down to the
editing grid, reads a missing validity plane as "non-zero sample is a label",
warns about an 8-bit depth plane because 255 steps is coarse, and turns a value
that is not positive and finite into an invalid cell instead of clamping it onto a
surface nobody measured.

### Evaluation metric

On the labelled pixels only:

- **AbsRel** — `mean |pred − truth| / truth`, the headline ranking number;
- **δ<1.25** — the share of pixels whose `max(pred/truth, truth/pred)` stays
  strictly under 1.25;
- **RMSE** and **log10 RMSE** are the usual companions when the unit is known;
  the training design reports the first two and leaves the rest to a notebook.

All of them assume the prediction and the ground truth are in the same scale.
A trainer following this design fine-tunes a checkpoint from its own convention, so it does not add a
median alignment step; comparing a relative-depth prediction against a metric
benchmark without one is a category error, and the tutorial says so out loud.

### Training loss

Masked log-space L1 on the graph's own output grid:

```text
loss = sum(valid · |log pred - log truth|) / max(sum(valid), 1)
```

Log space is what makes the term fair for a relative-depth head: doubling the
predicted distance costs the same at 2 m and at 20 m, whereas a linear L1 charges
ten times more for the far mistake and pushes the model to optimise the near
field only. The stored map and its validity plane are projected through the
letterbox, so the grey padding bars and the cells nobody painted are multiplied
out of both the numerator and the denominator — an image with no label yields
exactly 0, not a loss against an invented surface.

There is no box term, no class term, no anchor and no NMS in this path:
`classLoss` carries the regression and `boxLoss` is reported as 0. What stays out:
scale/shift alignment, ordinal or distributional heads, and an edge-aware
smoothness term.

### Browser constraints

- A 640 × 640 fp32 depth map is 1.6 MB per frame and the loss keeps a second
  float tensor of the same size for the validity mask. Downsample for display,
  keep the raw map only while it is needed.
- Per-frame min/max normalisation makes an overlay flicker as the scene changes.
  The future annotation tool derives the ramp from the painted map's own range once, and the
  playground uses the frame's range for its depth overlay; the choice is
  visible in both places.
- A canvas is 8-bit RGBA, so the label codec is pure TypeScript: a 16-bit plane
  survives only if nothing round-trips it through `getImageData`.
- No NMS and no confidence: a bad pixel is not filtered, it is painted, which is
  why the validity plane exists at all.

### Lab exercise

1. In an external annotation tool, create a depth dataset, paint two bands at
   different values on one image, then export the zip and open
   `depth/train/<image>.png` in an image editor. Confirm
   the pixel values are `round(depth × 100)` and that unpainted pixels are 0 in
   both planes.
2. Import that zip into a second dataset in the same external tool and confirm
   the values and the holes come back; a 0-depth sample that the validity plane
   marks as labelled must come back as invalid, not as a surface 0 units away.
3. Compute AbsRel and δ<1.25 by hand for a 2 × 2 map, once with a median scale
   alignment and once without. The difference is why alignment must be stated
   with any depth metric, and why a trainer following this design only compares a checkpoint with itself.
4. In an external training setup, fine-tune `yolo26n-depth` for a few epochs and watch AbsRel fall. Then predict
   one constant depth everywhere: AbsRel tells the truth about it and the ramp
   looks plausible, which is the depth version of the "predict background
   everywhere" trap in semantic segmentation.

## Pose (`-pose`)

**Status: inference only.** `yolo11{n,s,m}-pose` and `yolo26{n,s,m}-pose`
templates decode boxes, 17 COCO keypoints and the skeleton in the playground.
Annotation and training are not part of this build; the format below is the
specification a future tool would follow.

### Output contract

```text
input:  images   [1, 3, 640, 640]
output: output0  [1, 56, 8400]   4 box + 1 person score + 17 × (x, y, visibility)
```

One class only: a person. The 51 keypoint channels are (x, y, visibility) triplets
in input pixels; x and y are already absolute coordinates in the letterboxed
frame with no anchor offset left to add, and the visibility channel is a
confidence that the joint is present and unoccluded. The
COCO skeleton (shoulders–elbows–wrists, hips–knees–ankles, facial points) is
drawing metadata, not part of the tensor. Because the graph exposes keypoint
metadata to the engine, the decoder knows the count and never guesses it.

### Annotation format

YOLO pose text, one row per person: class index, box, then every keypoint as
normalised `x y v`.

```text
cls cx cy w h px1 py1 v1 px2 py2 v2 … px17 py17 v17
```

Box and keypoints are normalised to the original image. `v` is the visibility
flag: 0 = not labelled, 1 = labelled but outside the box, 2 = labelled and
visible. A missing or dropped keypoint still occupies its three columns —
compacting the row is the classic way to shift every subsequent joint by one.

### Evaluation metric

OKS AP. Object Keypoint Similarity is an IoU-style score for point sets:

```text
OKS = mean over joints of exp(-d² / (2 · s² · k²))
```

where `d` is the distance between predicted and ground-truth joint, `s` is the
object scale (the square root of the box area, so `s²` is the area), and `k` is
the per-keypoint annotation variance from the COCO protocol. Because `k` is small
for tightly annotated joints (nose, eyes) and larger for loose ones (hips), a
nose error costs more than a hip error. Reports use AP over OKS thresholds
0.50:0.05:0.95, AP50, and per-keypoint error, plus PCK at a fraction of the box
diagonal for a more intuitive number.

### Training loss

Detection losses for the box and the person score, plus a keypoint term: L1 on
the (x, y) positions of labelled keypoints and BCE on visibility. The box
regression is what keeps the keypoints in the right place; a pose model with a
broken box head produces good joints in the wrong part of the image.

In the training design the box term is CIoU + smooth-L1 and the person score is BCE, both
from the detection objective with one class. `poseKeypointLoss` adds:

- **Coordinates**: L1 in input pixels, masked to keypoints whose label is not
  zero. An unlabelled joint is stored as `0 0`, so regressing it would teach the
  head that a person's missing wrist lives in the top-left corner.
- **Visibility**: BCE on the third channel, weighted the same way. This is the
  term that teaches the model to report an occluded joint as occluded instead of
  inventing a position for it.

The two terms keep the defaults `coordinates = 1/640`, `visibility = 1`, so one
pixel of keypoint error is worth 1/640 of the visibility term at a 640 px input.
Epoch metrics report `keypointLoss` and `visibilityLoss` next to `boxLoss` and
`classLoss`, on train and validation. What the browser does **not** do is
Ultralytics' OKS-based target assignment: it reuses the documented static
centre/size assignment share with detection, so keypoints ride on the anchors
the person box claims. That is a training-quality limitation, not a different
architecture.

### Browser constraints

- 17 keypoints per person is cheap; drawing is a polyline per skeleton edge.
  The overlay hides any point or edge whose endpoint scores below 0.25, so
  low-confidence joints do not become visual facts.
- Pose is one class, so class filtering is pointless; the useful knobs are the
  person confidence threshold and the keypoint display threshold (0.25 in the
  current overlay).
- Pose fine-tuning is not part of this build. When it returns, a trainer
  resolves the task from the graph and refuses a dataset/graph mismatch, and the
  checkpoint records its task, so a pose checkpoint cannot be applied to a
  detection graph later.
- An annotation tool derives the box from labelled keypoints. Drawing a box first and
  hoping the joints land inside it is the wrong direction: the box is a
  consequence of the joints, which is also why a pose label with no visible
  keypoints is not exported.

### Lab exercise

1. Open `/zoo`, drop `yolo11n-pose.pt` into **Your models**, and step
   back until the person box is small. Watch which skeleton points survive: the
   ankles and wrists drop out before the shoulders, because their scores fall
   under the 0.25 display threshold first.
2. Cover one wrist with your other hand. The wrist point and the two forearm
   edges disappear while the upper arm stays. That is a visibility score doing
   its job, and it is exactly what a visibility loss is trained to predict.
3. Load `yolo26n-pose.pt` on the same pose and compare how much the points move
   between two consecutive frames. Jitter is a post-processing and resolution
   effect as much as a model effect.
4. In an external annotation tool, make a pose dataset, add two people photos,
   and place 17 keypoints on each. Export the YOLO pose
   zip and open `data.yaml`: `kpt_shape: [17, 3]` is what tells a consumer the
   row width without parsing a label file.
5. Import that zip back into the same external tool. It reopens the pose editor,
   not the box editor, because the task travels with the dataset. Then split one
   image into val, load `yolo11n-pose.pt` in an external training setup and start
   one epoch: the metrics table
   now has a `keypoint` column, and the checkpoint records `task: pose`.
6. Write down which joints you would weight most for a fall-detection product.
   The answer is not the same as COCO's variance weights, and that difference is
   the reason custom keypoint datasets define their own OKS sigmas.

## OBB (`-obb`)

**Status: inference only.** `yolo11{n,s,m}-obb` and `yolo26{n,s,m}-obb` templates
decode rotated boxes, 15 DOTA classes and polygon NMS in the playground.
Annotation and training are not part of this build; the format below is the
specification a future tool would follow.

### Output contract

```text
input:  images   [1, 3, 640, 640]
output: output0  [1, 20, 8400]   4 cx,cy,w,h + 15 class scores + 1 angle
```

The angle is in radians in the exported tensor. A rotated rectangle is not
uniquely parameterised: the same rectangle can be written with `w` and `h`
swapped and the angle shifted by a quarter turn, and adding half a turn changes
nothing. Decode rotates the box around its centre and emits four corners in
source pixels; suppression then uses polygon IoU, because axis-aligned IoU is
wrong for a diagonal ship. The 15 classes are DOTA v1 — `plane`, `ship`,
`storage-tank`, … — not COCO.

### Annotation format

Two common encodings, and a lesson must show both:

- **DOTA-style**, 8 normalised corner coordinates plus class and difficulty:
  `x1 y1 x2 y2 x3 y3 x4 y4 cls difficult`, ordered around the quadrilateral;
- **YOLO-OBB**, `cls x1 y1 x2 y2 x3 y3 x4 y4` — the eight-corner form the annotation design
  writes and reads, keeping the order the labeller set; the centre form
  `cls cx cy w h angle` is what the head predicts.

Converting between them is where bugs live: corner order, clockwise vs
counter-clockwise, angle sign and period, and the `w`/`h` swap. A box that looks
right and scores zero rotated IoU is usually an angle-period bug, not a bad
model. The design avoids the ambiguity on the data side by keeping corners and on
the training side by fitting one canonical frame — longer side as the width —
from those corners.

### Evaluation metric

Rotated IoU AP, most often reported on DOTA at IoU 0.5 (DOTA's own protocol
reports AP per class and averages them). The angle is periodic, so a naive
regression loss or a plain L1 error on angle is meaningless: 179° and −1°
describe the same box. Evaluate with rotated IoU only, and check the corner
ordering before blaming the model.

### Training loss

Box regression has to approximate rotated IoU with something differentiable:
ProbIoU, Gaussian Wasserstein distance or a KLD-style surrogate, plus BCE for the
classes. Production trainers carry the angle inside that regression so it stays
continuous across the period; the design does not. What it does instead, and says
so: CIoU on the rectangle's own centre and side lengths (rotation-agnostic),
class BCE, and a separate angle term — the masked absolute error of
`atan2(sin 2Δ, cos 2Δ) / 2`, normalised by π/2 so one scalar in [0, 1] covers
"wrong by a quarter turn". A π-turn error costs nothing, which is exactly the
period of a rectangle.

Validation therefore cannot use axis-aligned IoU: a correct 45° ship scores
badly under it. The OBB run matches anchors with rotated polygon IoU and reports
precision/recall from that, plus `angleLoss` next to `boxLoss` and `classLoss`.

### Browser constraints

- Polygon NMS is O(n²) in kept candidates and more expensive per pair than
  axis-aligned IoU; the 300-detection cap matters more here.
- A future annotation tool's rectangle constraints run in image pixels: a rectangle in
  normalised coordinates is a parallelogram on a non-square image, so dragging a
  corner there would silently change the shape on save.
- Letterbox and un-letterbox still apply. The angle is not rescaled: corners are
  mapped point-wise with the same scale and padding, which is exact because
  letterboxing is a uniform scale plus a translation.
- Drawing a rotated quad needs different hit-testing than a rectangle; the
  current overlay strokes the polygon and prints the label, with no corner
  editing.

### Lab exercise

1. Open `/zoo`, drop `yolo11n-obb.pt` into **Your models**, and run an aerial or overhead image.
   Confirm the class names are DOTA classes, not COCO.
2. Find a diagonal object and compare the drawn polygon against the axis-aligned
   box you would have drawn by hand. Note how much background the axis-aligned
   box includes.
3. Rotate the same photo by 90° in an image editor and run it again. The polygon
   still covers the object, but the reported angle changes — the
   parameterisation is periodic, which is why an angle cannot be compared with a
   plain difference.
4. Find two adjacent overlapping diagonal objects (planes on a tarmac, ships in
   a harbour). Each keeps its own polygon because suppression compares rotated
   outlines; the axis-aligned boxes around those objects overlap far more, and a
   class-wise NMS on them would have deleted one. That is why the task needed a
   different NMS, not just a different loss.

## Classification (`-cls`)

**Status: inference only.** The playground decodes the `[1, 1000]` softmax
output into a top-5 list on the bundled `-cls` graphs and on an official `.pt`
compiled in **Your models**. There is no annotation room and no trainer in this
build; the folder-per-class format below is the specification an external tool
would use, and training happens in an external setup.

### Output contract

One score vector per image:

```text
input:  images        [1, 3, 224, 224]   (classification checkpoints are trained at 224)
output: probabilities [1, 1000]          ImageNet-1k scores, after the graph's Softmax
```

The graphs published in `assets-v1` today were exported at 640 px; the exporter
now emits `-cls` checkpoints at 224 px, so the next maintainer export and
release moves the bundled presets to 224. Read `inputSize` from the manifest
instead of assuming either value.

No boxes, no anchors and no NMS: the whole image is one prediction. A typical
classification pipeline uses a resize plus a centre crop at the checkpoint's
training resolution, which destroys the aspect ratio — a wide image loses its
edges. This build's shared inference worker letterboxes the input like every
other graph (grey pad, no crop), so the framing here is not a classifier's
native one; a task-specific preprocessor is future work.

### Annotation format

No label rows at all: one directory per class.

```text
dataset/images/train/<class-name>/<image>.jpg
dataset/images/val/<class-name>/<image>.jpg
dataset/data.yaml                     # nc, names, # yolo-lab-task: classify
```

The directory name is the label, and `data.yaml` still lists the classes, so an
import can name them and a rename cannot silently reorder them. The annotation design stores
that label as a single `kind: 'class'` annotation on the image — one class, no
geometry — and writes the same folders back out. An image without a class stays
in the split folder instead of being exported into an invented "unlabelled"
class, so it re-imports as unlabelled rather than as a class nobody named.

Import is tolerant in the ways real archives are: class names come from
`data.yaml` or `classes.txt`, numeric folders (`0/`, `1/`) mean class indices,
and a folder the list does not name is adopted as a new class. An archive with no
label rows anywhere, a declared class list and image folders named after those
classes is recognized as classification even without the marker.

Multi-label classification (several tags on one image) needs sigmoid outputs, one
loss per tag and a differently built dataset; it is a different head, not a free
extension of the softmax checkpoint, and this lab does not ship it.

### Evaluation metric

Top-1 and top-5 accuracy on a held-out split. The training design reports both per epoch and
nothing else: it does not split them per class, so a lopsided dataset still hides
behind the average. For imbalanced problems also report per-class recall and a
confusion matrix, because top-1 accuracy is dominated by the head classes — the
same trap as pixel accuracy in semantic segmentation.

### Training loss

Cross-entropy, one label per image, one loss term, no assignment. Because the
exported graph already ends in a Softmax, the training design computes `-log p[target]` from
those probabilities instead of applying a second softmax to a distribution; doing
both would flatten the ranking and weaken the gradient. Ultralytics recipes
usually add label smoothing (about 0.1) to keep logits from saturating; this
browser path does not, so its calibration is worse than a PyTorch run's. This is
the cheapest task to train and the easiest to fool with a leaky split —
near-duplicate frames across train and val inflate accuracy by tens of points.

### Browser constraints

- No NMS: post-processing is a ranking of 1000 numbers and a top-5 list. The
  design's preprocessing is a scale onto the input square with the overflowing
  side cropped, but the shipped worker letterboxes every graph; a
  classifier-specific preprocessor is the gap a future trainer would close, so
  a fine-tuned head would then see at inference what it saw during training.
- 224 input is 8× cheaper than 640, which makes classification the one task that
  comfortably runs on CPU/WASM in a tab (the currently published presets are
  still the 640 px exports).
- The graph's class count is fixed: a dataset with five classes trains the first
  five channels of a 1000-class head, and the checkpoint pads the rest with
  placeholders exactly like a detection checkpoint with fewer than 80 classes.

### Lab exercise

1. Import `yolo11n-cls.pt` in the model zoo and print the output shape. Confirm
   `[1, 1000]` and note the 224 px input the template declares.
2. In an external annotation tool, create a classification dataset with three
   classes, label a handful of images with its class palette, export the zip
   and inspect it: there are no `labels/` files at all, only class folders and a
   `data.yaml`. Re-import it and confirm the classes come back.
3. Fine-tune that dataset for a few epochs in an external training setup and watch `top-1`
   apart from the loss. A falling loss with a flat top-1 means the head is
   becoming confident about the wrong answer.
4. Take an image of two objects and one of a single object. Argue which label the
   checkpoint would produce and why a detector is the honest model for the first
   case.
5. Build a confusion matrix for a 3-class toy dataset with one leaky duplicate
   and watch top-1 accuracy jump without any model change. That is the split
   lesson, not a modelling lesson.

Run the same image at 224 and at 640 and check whether the labels agree.
Disagreement is a resolution/preprocessing effect, not a different model.

## Reading a graph's contract

The shapes in this document are properties of the official checkpoints, and this
app reads them directly: the model zoo imports the `.pt` with a bundled
template, then exports LiteRT. There is no intermediate file to download or
inspect, and no separate export step is required for the seven tasks.

If you are working outside the app and want to confirm the head layout of a
checkpoint, the shape to look for is the graph's own output tensor. In this lab,
`app/lib/inference/litert-assets.ts` encodes the expected layout per task
(`expectedOutputLayout`) and `pnpm smoke:litert` fails when a shipped graph
deviates from it:

```text
detect   [1, 4 + C, 8400]
pose     [1, 56, 8400]
obb      [1, 20, 8400]
seg      [1, 116, 8400] + [1, 32, 160, 160]
cls      [1, 1000]
sem      [1, C, 640, 640] logits
depth    [1, 1, 640, 640]
```

A graph whose output is `[1, 300, 6]` is the YOLO26 end-to-end export. This
build ships the raw `[1, 4 + C, 8400]` graphs listed above and does not accept
the end-to-end layout for a bundled preset; an uploaded `.pt` is compiled
through the same raw templates. Custom architectures are not supported — only
official v5u/v8/v11/v26 graphs have a template, and the LiteRT exporter rejects
an operator it cannot map rather than silently dropping it.

## What not to say

Honesty rules for whoever writes the lessons from this outline:

- This build has **no annotation editor and no fine-tune**. Do not describe a
  task as having an editor, an import/export round-trip or a trainer; the
  labelling, export and training sections are specifications for future work.
  Only inference — including compiling an official `.pt` in **Your models** —
  ships.
- Do not call the removed static centre/size assignment TAL, and do not claim
  PyTorch parity for browser fine-tuning: there is no browser training path in
  this build.
- Depth is relative, not metric. Do not quote metres, do not claim the lab
  reports RMSE, and do not compare a prediction with a metric benchmark without
  saying which scale alignment was applied.
- Semantic segmentation labels one class per pixel and cannot separate two
  touching instances, and its mIoU is computed on the graph's 80 × 80 logits
  grid. Do not describe it as instance-aware or as boundary-accurate.
- Classification labels the whole image with one class. Do not describe it as
  multi-label, and do not promise per-class accuracy: a future trainer would
  report top-1 and top-5 over the whole validation split only.
- Do not claim the lab exports annotation formats. Pose keypoints, OBB corners,
  segmentation polygons, image-level classes, dense semantic class maps
  (index-map PNG) and dense depth maps (16-bit depth PNG + validity PNG) are
  format specifications, not shipped writers. A segmentation mask is a polygon,
  not a raster; say that a semantic or depth label is a raster with a defined
  writer, not one the lab has today.
- Quote metric names, not invented scores. Published numbers belong to their
  benchmark: COCO val2017 at 640 px for detection, DOTA for OBB, ImageNet for
  classification, and the depth dataset named by the checkpoint's own model card.
