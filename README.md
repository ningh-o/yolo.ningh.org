# YOLO Lab

A browser-first lab for the YOLO family. Run official checkpoints in real
time on your camera, a video or an image; turn your own official `.pt` into a
runnable model without leaving the tab; and study every generation of the
family in a bilingual curriculum. Everything happens locally in the browser —
the deployed site is plain static files, with no server, no account and no
telemetry.

**Live app:** <https://yolo.ningh.org> · **License:** AGPL-3.0-or-later

> The annotation studio and the browser fine-tune room are not part of this
> build.

## What it does

- **Real-time inference** — YOLOv5u, YOLOv8, YOLO11 and YOLO26 on a webcam, a
  video file or an image, with boxes, timing and FPS. Inference runs on LiteRT
  in a worker: WebGPU when available, WASM otherwise.
- **Every task has a demo** — detection, pose, rotated boxes, instance
  segmentation, classification, semantic segmentation and depth estimation all
  run from official templates. [docs/tasks.md](docs/tasks.md) is the matrix.
- **Bring your own checkpoint** — drop any official YOLO `.pt` (any size, any
  task) into the model zoo and the browser converts it to a LiteRT model,
  caches it on your device and lists it next to the presets. Custom modules
  are rejected rather than half-supported.
- **Learn the family** — 32 bilingual lessons in five courses, 14 architecture
  generations, an evolution timeline, a glossary, final assessments and
  interactive NMS / shape / assignment labs.
- **Browse the zoo** — 20 presets with parameters, FLOPs and COCO mAP. Nano
  and small models ship ready to run; medium and larger ones compile in the
  browser from the official `.pt`.
- **Local-first** — no accounts, no uploads, no telemetry, no backend. What
  you compile stays in this browser's storage.

## Quick start

```bash
pnpm install
pnpm assets:setup # dev profile: yolo11n + yolo11n-pose (~33 MiB), SHA-256 checked
pnpm dev          # starts on an OS-assigned port, printed on start
pnpm verify       # lint + typecheck + coverage + build
pnpm preview      # serve the built site
```

`pnpm assets:setup` is the fast path. For the full 17-model release set use
`pnpm assets:fetch:release`; `pnpm test` fetches it automatically, and
`pnpm build` refuses to run without it.

Node 22.22+ and pnpm 10+. Python 3 is needed by the exporter's unit test and
by a maintainer re-exporting the LiteRT graphs, never at runtime.

## Model assets

Weights are fetched, not committed. `pnpm assets:fetch` downloads the
published LiteRT graphs and the official Ultralytics `.pt` checkpoints pinned
by `assets.lock.json` (SHA-256 verified), either the fast `dev` profile or the
full `release` profile. A release build bundles the nano and small detection
graphs plus one nano graph per task head, so every task has a runnable demo;
a checkout that fetched only a subset shows the missing models as importable
rather than built in. Medium, large and x-large checkpoints are **not**
bundled — upload the official `.pt` in the model zoo and the browser compiles it
locally. Ultralytics checkpoints are AGPL-3.0 and the compiled graphs inherit
that license; provenance, sizes and licenses are in
[docs/model-assets.md](docs/model-assets.md).

## How it works

Inference always runs a `.tflite` graph on LiteRT inside a worker: frames are
letterboxed, the graph runs, the output is decoded, NMS-suppressed and mapped
back onto your media. An uploaded `.pt` is converted in the browser by this
project's graph engine and cached on your device — nothing is sent to any
server. The internals are documented in [docs/engine.md](docs/engine.md) and
[docs/litert.md](docs/litert.md).

## Deploy

`pnpm build` prerenders every route into `build/client`; deploy that folder to
any static host. No SPA rewrite is needed or wanted. The configured GitHub
Actions path deploys only yolo.ningh.org when `master` is pushed to `deploy`;
it runs `pnpm verify` before Wrangler. See
[docs/deployment.md](docs/deployment.md) for that pipeline, manual Cloudflare
Workers deployment, asset-size limits and the weight release.

## Project map

- `app/features/*` — the rooms: home (introduction landing), playground, zoo,
  learn, about.
- `app/routes.ts` + `react-router.config.ts` — route tree and prerender list.
- `app/lib/inference/` — the LiteRT worker and the decode pipeline.
- `app/lib/engine/` — the graph engine and the in-browser `.pt` → `.tflite`
  compiler.
- `content/*.json` — the learning data.
- `docs/` — architecture, assets, deployment, i18n and the task matrix
  ([docs/tasks.md](docs/tasks.md)).

Read [AGENTS.md](AGENTS.md) before changing anything; it is the contract for
humans and coding agents.

## License and source offer

The application code is AGPL-3.0-or-later. Because the app is served over a
network, AGPL §13 applies: keep the source link in the chrome pointing at the
exact source for the deployed build (`VITE_SOURCE_URL`). Third-party notices
are in [NOTICE](NOTICE). No warranty.

YOLO Lab is an independent educational project, not affiliated with
Ultralytics. "YOLO" names are used descriptively for the model lineage.
