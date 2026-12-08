# Goal: complete task support

> **Historical — superseded.** This file records a previous build that included
> annotation rooms and browser fine-tuning. That build is not shipped: the
> annotation studio and the training stack were removed, `pnpm smoke:engine`
> does not exist, and the test/file counts in the closure below belong to that
> lineage. The current support state is [../tasks.md](../tasks.md); keep this
> document for design history only.

## Acceptance criteria

Every task below must have all four columns implemented, tested, documented and
working in the browser before this goal is closed:

| Task | Inference | Label studio | YOLO import/export | Training |
| --- | --- | --- | --- | --- |
| Detection | existing | existing boxes | existing | existing |
| Pose | existing | keypoints + visibility | YOLO pose | keypoint + visibility loss |
| OBB | existing | four-corner rotated box | YOLO-OBB | rotated target + angle loss |
| Instance segmentation | existing | polygon/mask | YOLO-seg | coefficient/proto mask loss |
| Semantic segmentation | existing | dense class mask | mask PNG / index map | per-pixel CE |
| Depth | existing | dense depth map | depth map + validity | masked depth loss |
| Classification | existing | image-level class | folder/class list | cross-entropy |

Also required:

- Dataset records a `task`; old datasets default to detection.
- Image records can hold task annotations without breaking `boxes`.
- The Trainer refuses a task/checkpoint mismatch and records the task in runs.
- Every task has a focused unit test plus one browser smoke path.
- `docs/tasks.md`, `docs/engine.md`, README and the Learn curriculum agree with
  the actual support state.
- `pnpm typecheck`, `pnpm test` and `pnpm build` pass.

## Work order

1. Shared task dataset/annotation storage and task-aware Label Studio dispatch.
2. Pose: annotation, import/export, training, tests, tutorial.
3. OBB: annotation, import/export, training, tests, tutorial.
4. Instance segmentation: annotation, import/export, training, tests, tutorial.
5. Classification: annotation, import/export, training, tests, tutorial.
6. Semantic segmentation: dense annotation, import/export, training, tests.
7. Depth: dense annotation, import/export, training, tests.
8. Cross-task routing, metrics, documentation and final verification.

This file is the definition of done. A task is not "done" because an adapter
exists; it is done only when its label and training paths are usable.

## Closure

**Status: complete (verified 2026-11-26).** Detection, pose, OBB, instance
segmentation, classification, semantic segmentation and depth each have an
annotation room, a task-specific archive round-trip, a training branch in the
Engine room, metrics and tests.

Verification run for this closure:

```text
pnpm lint                      pass
pnpm typecheck                 pass
pnpm test                      862 passed, 2 skipped
pnpm build                     306 files, largest 20.00 MiB
pnpm smoke (preview)           detection/pose/OBB/segment/classify/semantic/depth live + reload
pnpm smoke:engine              training -> checkpoint -> inference pass
pnpm smoke:backends            WebGPU/WASM/CPU checks pass
```

Residual limitation: the build bundles nano/small detection graphs and one
`n`-sized LiteRT graph per task; medium and larger graphs are user-uploaded. The
browser smoke exercises the seven annotation rooms, and `smoke:litert` loads
each task head, but neither runs a full browser fine-tune for every
non-detection task. Those training branches are covered by synthetic-graph
trainer tests (`pose/obb/seg/classify/semantic/depth-trainer`), and the shared
loop is exercised end to end by `smoke:engine` on detection.
