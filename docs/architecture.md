# yolo.ningh.org — architecture

A **static, browser-first YOLO lab** built with **React Router framework mode**.
SSR is used at build time to prerender every route; the deployed artifact is a
folder of HTML/JS/WASM/TFLite served by any static host. There is no runtime
server, no API, no Worker and no account.

```
app/
  root.tsx               document shell, meta, error boundary
  entry.client.tsx       hydrateRoot(<HydratedRouter/>)
  entry.server.tsx       build-time renderToReadableStream
  routes.ts              route tree (layout + child routes)
  routes/                thin route modules
  components/            layout, primitives, charts, status, diagrams
  features/
    home/                introduction landing: hero, YOLO primer, pillars
    playground/          webcam / video / image inference
    zoo/                 preset catalogue, .pt compile, local models
    learn/               curriculum, timeline, compare, glossary
    about/               license, limits, storage
  lib/                   types, storage, inference, engine, vision
content/                  families, curriculum, glossary (JSON)
public/litert/            LiteRT graphs + runtime (generated, fetched from the release)
public/engine/            bundled n/s engine graphs + weight parts
react-router.config.ts    ssr:true + the full prerender path list
```

The Annotate and Fine-tune rooms are not part of this build: no routes, no
feature code.

## Rendering contract

- **SSR is build-time only.** `react-router.config.ts` sets `ssr: true` and
  enumerates every static path, every lesson slug, `/404`. `react-router build`
  writes prerendered HTML to `build/client` and a server bundle only used to
  produce it. `routeDiscovery: { mode: 'initial' }` ships the route manifest as
  a static asset so the browser never asks a server for it.
- **No SPA fallback.** Each URL has its own `index.html`; unknown paths get the
  prerendered 404. Hosts should serve the directory index, not rewrite
  everything to `/`.
- **Query state is adopted after hydration.** Playground, compare and glossary
  start from the same default the server rendered, then read `?model=`
  (playground), `?families=` and `?size=` (compare), or `?q=`, `?category=`
  and `?term=` (glossary) in an effect. Lesson progress starts empty and loads
  localStorage after mount.

## Runtime contracts

**Model presets.** `app/lib/model-catalog.ts` is the single list. Every bundled
entry has a LiteRT file under `public/litert/`, a decoder (`yolov8` anchor-free
or `end2end`), its export input size and labels. Detection runs at 640 px;
classification checkpoints are exported at 224 px on the next export (the
currently published graphs are 640 until then), and the other task heads use
their checkpoint's 640 px contract. `/litert/manifest.json` is generated from
the files actually present, so the zoo can distinguish "bundled" from "compile
it from the .pt" without HEAD probes. Medium/large/x-large catalogue entries
have no bundled file and are compiled from the official `.pt` in the browser.
See [litert.md](litert.md).

**Inference.** `app/lib/inference/client.ts` owns a module worker, and LiteRT is
the only runtime in it. The worker compiles one `.tflite` graph (WebGPU when
fully delegated, WASM otherwise), letterboxes frames on an OffscreenCanvas, runs
the graph, decodes the raw tensor, NMS-suppresses and un-letterboxes back to
source pixels. The UI only sees `InferenceResult`. Two sources feed it: the
build's inventory (chunk URLs, served from the browser's copy of the graph when
it already has one) and a `.tflite` this browser compiled from a `.pt` (an
`ArrayBuffer`).

**Compile, don't import.** `app/lib/engine/export/` turns an engine graph plus
weights into that `.tflite` (`exportTfliteModel`) and caches it in `yolo-engine`
with its labels, task, input size and decoder. The model zoo's **Your models**
lane and the Playground picker use the same pipeline;
only official architectures are accepted, and an unmappable operator is an error.

**Annotation and training are closed rooms.** Both were removed from the tree
together with their code.

**Content.** `/content/*.json` is the single source for learning pages. The
schema lives in `app/lib/content-types.ts`; the accuracy rules and coverage
list live in [content.md](content.md). Learning components must tolerate a family
with missing optional metrics.

**Local data.** No analytics, no uploads, no remote writes. The only network
requests are static assets: the app shell, the LiteRT graphs and runtime, engine
graph parts, and the continuous-integration weight release. One IndexedDB
database holds everything that persists: `yolo-engine` (schema version 2) keeps
the compiled LiteRT models and their bytes, and the bundled graphs this browser
already downloaded, keyed by the manifest's SHA-256 and capped at 128 MiB with
LRU eviction. Version 1 databases upgrade in place, so compiled models survive.
The reset also clears the three localStorage keys (language, lesson progress and
the playground's remembered selection); the status aggregation
(`components/app-status.tsx`) covers everything that lives and the storage chip
counts both caches.

## Visual language

Dark instrument panel, near-black `#07080a`, panels `#0c0e11`, hairline borders,
signal lime `#c8ff4d`, cyan/amber/rose for data series. Display and body type is
Space Grotesk Variable; data and labels use JetBrains Mono Variable. Use the
primitives in `components/ui.tsx` (`.panel`, `.btn`, `.field`, `.chip`,
`.eyebrow`) instead of inventing new chrome. Dense tables, tabular numbers,
no glassmorphism. Gradients stay faint and confined: the panel wash, and the
home hero's radial glows plus its lime→cyan title accent — nowhere else.

The rail groups the rooms along the site's three pillars: **Intro** (home,
evolution), **Learn** (curriculum, compare, glossary), **Showcase**
(playground, model zoo), plus About.

## Boundaries

- Static deployment only: no `fetch('/api/...')`, no service that must run.
- Route modules stay thin; feature islands own their UI and tests.
- Shared files (`types.ts`, `vision.ts`, `inference/**`, `model-catalog.ts`,
  root/shell/layout, UI primitives, styles) are owned by the integrator.
- Keep dependencies fixed; React Router is the framework, not a router library
  inside a hand-rolled SPA.
- Lint is a gate, not a suggestion: `pnpm lint` must report **zero**
  diagnostics. One scoped override in `biome.json` is deliberate and must stay
  narrow: `features/learn/**` + `components/architecture/**` turn off
  `noArrayIndexKey` because that content renders in file order and is never
  reordered or filtered. New dynamic lists belong outside those paths or use a
  real key.
- Errors and warnings shown in the UI go through `localizeError`; see
  [i18n.md](i18n.md). A raw `caught.message` in a
  component is a Chinese-mode English leak.
