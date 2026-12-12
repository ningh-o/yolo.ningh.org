# AGENTS.md — YOLO Lab

A standalone, AGPL-licensed YOLO learning + browser inference lab: run the
official checkpoints, compile your own `.pt`, study the family. The annotation
studio and the fine-tune room are not part of this build — no routes, no
feature code.
React Router 8 framework mode: SSR at build time, every
route prerendered, static deployment. Read
[docs/architecture.md](docs/architecture.md) before touching a module.

## Non-negotiables

1. **Static deployment.** No runtime server, API routes, Worker runtime or
   database service. `react-router build` prerenders into `build/client`;
   deploy only that. The server bundle exists solely to render at build time.
2. **Browser data stays local.** IndexedDB is the only persistence. No
   analytics, telemetry, remote logs or uploads.
3. **SSR-safe render.** No `window`, `document`, `navigator`, canvas, IndexedDB
   or LiteRT call during render or module initialization. Put them in
   effects, handlers, workers, or a `ClientOnly` route shell. Query-driven pages
   must adopt their query after hydration so prerendered HTML never mismatches.
4. **TypeScript strict.** No `any`, no `@ts-ignore`, no non-null assertion
   chains to hide real checks. Aliases: `@/` → `app/`, `@content/` → `content/`.
5. **Honesty about training.** No training code ships in this build. If it ever
   returns, do not call it a PyTorch-equivalent fine-tune, and do not invent an
   objectness term or a different architecture.
6. **The engine compiles, LiteRT infers.** The engine graph runtime
   (`app/lib/engine/`) imports official graphs and exports them; it is never an
   inference runtime. Every inference path — presets, task heads, uploaded
   `.pt` — runs a `.tflite` on LiteRT in the inference worker. The bridge is
   `app/lib/engine/export/`: an official-architecture graph plus weights goes
   through `exportTfliteModel`, is cached in `yolo-engine` with its labels, task,
   input size and decoder, and is loaded from an `ArrayBuffer`. Never add a
   second inference runtime, and never invent a way to infer with the engine.
7. **AGPL.** Keep the source link and license visible. Do not paste code with
   an incompatible license.
8. **English code, bilingual learner UI.** Code, comments and commits stay
   English. Every learner-facing room uses `pick(language, en, zh)`; no visible
   UI copy may be English-only in Chinese mode. Thrown messages stay English for
   diagnostics, but a component renders them through `localizeError`
   (`app/lib/i18n.tsx`); a raw `caught.message` is a Chinese-mode English leak. The
   Learn room keeps full English and Chinese versions of every lesson, course,
   family and glossary entry. Chinese lessons must mirror the English block
   structure and remain textbook-depth prose, not stubs or one-paragraph
   summaries. Enforce this in `content/curriculum.test.ts` (per-field prose
   check, quiz answer/option parity) and add both locales for new strings.
9. **Operator coverage is explicit.** The engine importer and executor must
   agree on the operator set; new operators need implementation, a test in
   `app/lib/engine/core/ops-extra.test.ts`, and an update to `docs/engine.md`.
   The LiteRT exporter must agree with them too: an op without a mapping in
   `app/lib/engine/export/op-map.ts` is an error, never a silent skip. Never
   silently skip an unknown operator on either side. `pnpm engine:check` fails
   when a bundled graph or a template under `public/engine/templates/` uses an
   operator the executor does not implement or the exporter cannot map, so the
   gap cannot ship build-green.
10. **No commits/pushes** without explicit owner approval. Never `git push`.

## Commands

```bash
pnpm dev             # prepare the models already on disk, then react-router dev
pnpm assets:setup    # first checkout: fetch the dev profile + prepare engine/litert
pnpm clean           # remove stale build/client + build/server
pnpm build           # verify the release assets, clean, prerender -> build/client
pnpm preview         # serve build/client on an OS-assigned port
pnpm typecheck       # compile the engine manifest, typegen, then tsc -b
pnpm test            # fetch the release assets, prepare, then vitest
pnpm test:coverage   # vitest + v8 coverage (CI runs this; thresholds in vitest.config.ts)
pnpm test:watch
pnpm smoke           # headless route/UI smoke against the running dev/preview server
pnpm smoke:litert    # every bundled LiteRT graph in a real browser (17 models)
pnpm smoke:parity    # engine graph vs its exported .tflite on LiteRT (17 graphs)
pnpm smoke:backends  # WebGPU/WASM/WebGL reference-op smoke (wasm served from node_modules)
pnpm lint            # Biome lint + format check (warnings fail the gate)
pnpm format          # Biome formatter
pnpm verify          # lint + typecheck + test:coverage + build
pnpm assets:fetch    # download/verify every weight blob pinned by assets.lock.json
pnpm assets:fetch:dev       # fetch only assets/models.json profiles.dev
pnpm assets:fetch:release   # fetch only assets/models.json profiles.release
pnpm assets:verify   # fail on a missing or tampered weight file
pnpm assets:lock     # rewrite the lock after regenerating weights
pnpm assets:pack     # stage the LiteRT weights for a release upload
pnpm prepare:engine  # compile public/engine from the .pt files on disk (cached)
pnpm prepare:litert  # stage the LiteRT runtime + rebuild public/litert/manifest.json
pnpm engine:check    # engine graph/weight manifest, offsets and ops
pnpm engine:export:task # materialise one n task graph outside the inventory (YOLO_PT_DIR=...; maintainer only)
```

`pnpm dev` does not download weights: a model whose `.pt`/`.tflite` is not on
disk is simply not bundled, and the UI routes it to the `.pt` import lane.
`assets/models.json` defines the `dev` (`yolo11n`, `yolo11n-pose`) and `release`
(17) profiles; `--profile dev|release|present` narrows `assets:fetch` and
`assets:verify` (`present` = ids whose `.pt` checkpoint is already in
`.assets-pt`), and `YOLO_MODELS=id,id` narrows those two plus `prepare:engine`
and `engine:check`. `pnpm test` fetches the release profile automatically, and
`pnpm build` verifies it instead of downloading silently. Set
`YOLO_FORCE_ENGINE=1` after changing the importer. `pnpm assets:setup` fetches
the dev profile and rewrites the tracked `public/engine/manifest.json` to those
two entries, so expect `git status` to show it modified (re-run
`pnpm prepare:engine` with the release checkpoints on disk to restore it).
`pnpm typecheck` also runs `prepare:engine` first — on a checkout with no
checkpoint it writes an empty typed manifest, which is all `tsc` needs.

Run `pnpm verify` (lint + typecheck + test + build) before declaring a change
done. `pnpm smoke:litert` is the browser gate for the 17 bundled graphs and
runs in CI on the WASM path. `pnpm smoke:parity` is the exporter gate: it runs
every engine graph, exports it and runs the result on LiteRT, requiring WASM
fp32 max difference < 1e-2 (640-px units) or relative < 1e-5, and WebGPU cosine
similarity ≥ 0.9999 with the fp16 behaviour documented in `docs/litert.md`; it
requires WebGPU, so it runs locally or on a GPU runner. `pnpm smoke:backends`
serves the TensorFlow.js wasm binaries from `node_modules`, so it needs a
running dev or preview server but no build output. `pnpm lint` must report zero
diagnostics and passes `--error-on-warnings`: keep the one scoped `biome.json`
override narrow (see docs/architecture.md), and give any inline suppression a
one-line justification. No test may depend on WebGPU, WebGL, a camera, or the
network. `pnpm build` also fails when a declared route, lesson or course
produced no prerendered HTML (`scripts/check-deploy.mjs`). The `.pt` import test
runs automatically when `.assets-pt/yolov8n.pt` is present (CI restores it); set
`YOLO_PT_DIR` to override the directory.

`.github/workflows/deploy.yml` is the production path for **yolo.ningh.org
only**. A push to `deploy` restores the locked release weights, runs `pnpm
verify`, then deploys the root `wrangler.jsonc` with
`cloudflare/wrangler-action@v4` (Wrangler `4.42.0`). The workflow does not
deploy the monorepo or publish model assets. It requires the
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` Actions secrets; the usual
owner command is `git push origin master:deploy`, which remains subject to the
no-push rule above. See [docs/deployment.md](docs/deployment.md).

## Routes and rendering

- `app/routes.ts` is the route tree. Route modules are thin: feature islands live
  under `app/features/<room>/`.
- `react-router.config.ts` lists every prerender path. Add a static route there
  or it will 404 in the built site. Lesson paths are generated from
  `content/curriculum.json`.
- The removed Annotate and Fine-tune rooms have no routes or nav entries.
- Playground/compare/glossary read query state only after mount; keep it that
  way.
- Root `app/root.tsx` owns the document, `<Meta/>`, `<Links/>`,
  `<ScrollRestoration/>`, `<Scripts/>` and the error boundary.
- Build output: `build/client` is the site. `build/server` is not deployed.
  `wrangler.jsonc` points at `build/client` (Cloudflare Workers static assets)
  and attaches `yolo.ningh.org` with `custom_domain: true`; there is no SPA
  rewrite. `public/_headers` (copied to `build/client/_headers`)
  makes only hashed `/assets/*` immutable and marks both manifests
  `max-age=0, must-revalidate`; do not add overlapping rules or a long cache
  for the stable-named graphs and weight files (the file inherits every
  matching rule).
- A self-hosted build must set `VITE_SOURCE_URL` (AGPL §13); it otherwise
  advertises the upstream repository. `PUBLIC_BASE` handles subpath deploys.

## Architecture ownership (parallel agents)

Shared files are integrator-owned; do not edit them while lanes run:

- `app/lib/{types,vision,storage,format,model-catalog,model-assets}.ts`
- `app/lib/inference/**`, `app/lib/engine/**`,
  `app/components/{layout,ui,charts,app-status}.tsx`
- `app/root.tsx`, `app/routes.ts`, `app/routes/**`, `app/styles.css`
- `vite.config.ts`, `vitest.config.ts`, `react-router.config.ts`,
  `package.json`, `content/**`

Feature lanes own their tree under `app/features/<room>/` and their dedicated
library folders (diagrams). A lane
that needs a shared change reports it; it does not make it.

## Layout and style

- Dark instrument panel; use the CSS primitives (`.panel`, `.btn`, `.field`,
  `.chip`, `.eyebrow`, `.mono`, `.display`) and `components/ui.tsx`. Don't add a
  component library or CSS framework beyond Tailwind v4.
- Dense data views, tabular numerals, 1px hairlines, no glassmorphism. Accent
  lime `#c8ff4d`, cyan/amber/rose for data series.
- Charts are hand-built SVG (`components/charts.tsx`). Don't add Chart.js.
- Mobile: rail collapses; every lab stays usable at 360 px.
- Keyboard: dialogues close on Escape.

## Data invariants

- Pixel detections from a model are un-letterboxed before they reach the UI.
- One live IndexedDB database: `yolo-engine` (schema version 2), holding the
  compiled LiteRT models and their bytes in `compiledModels`/`compiledBytes`
  and the bundled graphs this browser already downloaded in
  `graphCache`/`graphBytes`, keyed by the manifest's SHA-256 with a 128 MiB LRU
  budget. Version 1 upgrades in place. The status aggregation
  (`app/components/app-status.tsx`) and the reset must cover everything that
  lives. A cache write is best effort: a full quota or private mode must never
  fail a model load, only skip the memory.
- A bundled graph is downloaded once per browser. Never re-fetch a graph the
  manifest digest already covers, and never serve a cached one whose bytes do
  not match it. Downloads are watched for silence (`STALL_TIMEOUT_MS`), resumed
  with `Range` where the host allows it, and re-verified against `bytes` and
  `sha256`; a speed-based timeout is a bug, not a policy.
- One model is resident in the inference worker at a time. Loads dispose the
  previous session.
- `public/litert/manifest.json` is generated from the files actually present;
  never hand-maintain the availability list. Large assets are split into
  ≤20 MiB parts by `scripts/prepare-litert.mjs`; never ship a file over
  Cloudflare's 25 MiB static-asset limit (`scripts/check-deploy.mjs` enforces it
  on the built site).
- Weight blobs are not committed. `assets.lock.json` pins the published LiteRT
  graphs (`public/litert/*.tflite*`) and the official `.pt` checkpoints
  (`.assets-pt/*.pt`) by size and SHA-256. The engine graph JSON and weight parts
  under `public/engine/` are **generated** by `pnpm prepare:engine` from those
  checkpoints; only `assets/models.json`, `public/engine/templates/` and the
  generated `public/engine/manifest.json` are tracked. `pnpm dev`, `pnpm build`
  and `pnpm verify` fetch then compile; `pnpm test` runs `prepare:engine` itself
  and fails with one message when the checkpoints are missing. Add a model to
  `assets/models.json`, then `pnpm assets:lock` (and `pnpm assets:pack` + a
  release). `YOLO_ASSETS_BASE_URL` selects a mirror for the LiteRT set.
  `scripts/export-tflite.py` normalizes appended metadata timestamps after
  every export so the byte-for-byte lock check is reproducible; do not bypass
  that normalization when producing or repinning graphs.
- A local model's metadata (labels, `task`, `inputSize`, `decoder`) lives in
  `yolo-engine` next to its `.tflite` bytes. The worker loads it from an
  `ArrayBuffer`; never re-derive a local model's class list from its file name.
- Detection ships the nano/small (`n`/`s`) graphs; every task head ships one
  `n` graph so each task has a runnable demo (`prepare:engine` compiles them
  from the release checkpoints; `engine:export:task` adds one outside the
  inventory). Medium/large/x-large presets stay in the catalogue for
  reference and metrics; the UI compiles the official `.pt` in the browser
  instead of fetching a missing file. Task manifest entries carry `task` and
  `labels`; the detector requires one label per output class and a task head is
  not COCO.

## Model + content sources

- Presets come from official Ultralytics checkpoints; export settings and
  licenses are in [docs/model-assets.md](docs/model-assets.md).
- Learning facts follow [docs/content.md](docs/content.md): cite the benchmark,
  distinguish independent research releases, never invent a metric. If a number
  is unknown, use `null` and say so.
- Do not copy prose from papers or documentation; write original summaries.

## Definition of done

- `pnpm typecheck`, `pnpm test:coverage`, `pnpm build` pass; every route has prerendered
  HTML in `build/client`.
- New logic has tests for boundaries and regressions; UI has empty/error states,
  not just the happy path.
- No dead debug code, no commented-out blocks, no unresolved TODOs.
- The feature degrades without WebGPU (WASM) and without WebGL (message, no
  crash).
- Update this file or `docs/` when a rule, command or architecture boundary
  changes (freshness rule).
