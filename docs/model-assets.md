# Model assets

Three kinds of file reach the browser, and none of them is converted by a
server at request time:

- **LiteRT graphs** (`.tflite`) for inference, served from `public/litert/`;
- **engine graphs** (JSON + float32 parts) for the in-browser `.pt` compile,
  compiled at build time from the official `.pt` checkpoints into
  `public/engine/`;
- **weights**, which are fetched from a release and pinned by
  `assets.lock.json`.

A model the visitor owns — an official `.pt` — is converted to `.tflite` **in
the browser** and cached in IndexedDB. No build step and no upload is involved.
A bundled preset is downloaded once and then read from the same database, keyed
by the manifest's digest (see [litert.md](litert.md#download-once-then-from-this-device)).

## What the build ships

| set | files | approx. |
| --- | --- | --- |
| LiteRT detection | `yolov5nu`, `yolov5su`, `yolov8n`, `yolov8s`, `yolo11n`, `yolo11s`, `yolo26n`, `yolo26s` (`.tflite`) | 193 MB |
| LiteRT task heads | `yolo11n-{pose,obb,seg,cls}`, `yolo26n-{pose,obb,cls,sem,depth}` (`.tflite`) | 102 MB |
| Engine graphs | the same 17 models as graph JSON + `.bin` parts | 293 MB |
| Engine templates | 47 `.pt` topology templates in `public/engine/templates/` | 17 MB |

The LiteRT inventory is `public/litert/manifest.json`, generated from the files
actually present (`scripts/prepare-litert.mjs`). The zoo and the picker read it,
so neither can claim a graph the build cannot serve. `assets/models.json` is the
inventory of model ids the export scripts and `pnpm assets:fetch` iterate. Its
`profiles` object names the `dev` (`yolo11n`, `yolo11n-pose`) and `release`
(17-model) sets; a checkout can fetch either, or `present` for the ids whose
official `.pt` checkpoint is already in `.assets-pt`.

### Export sizes

`scripts/export-tflite.py` exports each checkpoint at the resolution it was
trained for: **224 px for classification** (`-cls`) checkpoints and 640 px for
every other bundled task. The suffix rule is in the script; `--imgsz` sets the
non-classification default and does not override the 224 px classification
rule. The `litert-manifest.json` record the export writes carries the input size
per file.

Classification graphs produced by the current exporter run at 224 px. Older
artifacts may still carry a 640 px inventory entry, so consumers must read
`manifest.json` instead of assuming either resolution. Moving an older graph to
224 px changes the model bytes, so its lock and release must change together;
do not expect the old and new classification graphs to have the same digest.

Medium/large/x-large are deliberately not bundled: 20 graphs would be ~4.4 GB.
The zoo lists them from `app/lib/model-catalog.ts`, links the official `.pt`, and
points at the model zoo's **Your models** lane, which compiles the checkpoint in the browser.

### Cloudflare-safe parts

Cloudflare Workers static assets cap a single file at **25 MiB**.
`scripts/prepare-litert.mjs` splits every `.tflite` over 20 MiB into
`<file>.part-00`, `.part-01`, … and lists the parts in the manifest; the worker
fetches them in order, concatenates and checks the total before compiling. The
same rule applies to engine weight blobs (`prepare-engine-assets.ts`). The four
`s` detection graphs are the only split models. `pnpm build` ends with
`scripts/check-deploy.mjs`, which fails when any file in `build/client` exceeds
25 MiB.

## Engine graph assets

`public/engine/` is **generated**, not tracked: `pnpm prepare:engine` compiles
each bundled graph from the official `.pt` checkpoint with the browser's own
`importPtCheckpoint` (template topology, BatchNorm folding, labels), repacks the
weights contiguously and splits a blob over 20 MiB into parts. Only the
inventory (`assets/models.json`), the 47 templates and the generated
`manifest.json` are in git; the graph JSON and weight parts are gitignored and
rebuilt in about two seconds by `dev`, `test` and `build`.

Nine `n` task graphs are bundled as well — `yolo11n-{pose,obb,seg,cls}` and
`yolo26n-{pose,obb,cls,sem,depth}` — so every task has a runnable demo. The
manifest entry carries `task` and `labels`, because a task head is not COCO
(ImageNet, DOTA, the semantic taxonomy, one label for pose/depth). YOLO26 has no
`-seg` template, so segmentation is the YOLO11 graph.

`pnpm engine:export:task` remains available to materialise a task graph from a
checkpoint outside the bundled inventory (it takes `YOLO_PT_DIR`); it is not part
of the build.

The templates in `public/engine/templates/` are committed artifacts produced
once by a maintainer toolchain from official exports; regenerating them is a
maintainer task outside this repository's build, and no deployed file is ever an
ONNX graph. The build, the tests and the browser consume graph JSON, weight
parts and `.pt`/`.tflite` files only.

## Local models: `.pt` and checkpoints

The model zoo (and the Playground picker) can turn a model the visitor owns
into a LiteRT artifact without a maintainer step:

```text
.pt ──importPtCheckpoint (templates)── engine graph + weights ──exportTfliteModel── .tflite
                                                                                         │
                                                                              yolo-engine / IndexedDB
                                                                                         │
                                                                           inference worker (LiteRT)
```

- `app/lib/engine/export/local-model.ts` is the pure half: checkpoint validation,
  the weight extraction, the export call and the cached metadata.
- `app/lib/engine/export/compile.ts` orchestrates it: resolve the base graph,
  export, store the artifact together with labels, task, input size and decoder.
  It hashes the source `.pt`; compiling the same bytes again reuses the stored
  artifact instead of writing a second copy.
- `app/lib/engine/store/` (database `yolo-engine`, version 1) holds
  `compiledModels` (metadata) and `compiledBytes` (the `.tflite`).
- The worker's `init` accepts an `ArrayBuffer` for these models, so local and
  bundled graphs take the same code path. Only official architectures are
  supported: a `.pt` whose family template is missing fails with its own message
  instead of producing an unmappable graph.

The export is synchronous on the main thread (about 0.3 s for `yolo11n`); the UI
shows an export phase instead of a frozen progress bar.

## Weights are fetched, not committed

`assets.lock.json` pins every fetched input by byte length and SHA-256:
`public/litert/*.tflite*` (the published LiteRT artifacts, ~295 MiB) and
`.assets-pt/*.pt` (the official Ultralytics checkpoints, ~156 MiB). The engine
graph JSON and weight parts are build outputs, not inputs, so they are not in the
lock. `scripts/sync-assets.mjs` restores the inputs:

```bash
pnpm assets:setup         # first checkout: dev profile + prepare engine/litert
pnpm assets:fetch:dev     # profiles.dev (yolo11n, yolo11n-pose)
pnpm assets:fetch:release # the 17-model release set
pnpm assets:fetch --profile present  # ids whose .pt checkpoint is already in .assets-pt
pnpm assets:verify --profile release # fail on a missing file or a hash mismatch
pnpm assets:lock          # rewrite the lock after regenerating a graph
pnpm assets:pack          # stage graphs + manifest.json + assets.lock.json for publishing
```

A checkout downloads only what it asks for. `pnpm dev` never downloads: it
prepares the models already on disk, and a model whose files are absent is "not
in this build" — the playground and zoo link it to the `.pt` import lane.
`pnpm test` and `pnpm test:coverage` fetch the release profile automatically
because the suites assert the bundled inventory. `pnpm build` verifies the
release profile and fails with an actionable message instead of downloading
silently. `pnpm verify` runs the same gates. `YOLO_MODELS=id,id` narrows
`assets:fetch`/`assets:verify` and `prepare:engine`/`engine:check` to explicit
ids, and `YOLO_FORCE_ENGINE=1` rebuilds the cached engine graphs after an
importer change.

Selection is per file, not per archive: a present file with the locked size and
SHA-256 is skipped, anything missing or tampered is downloaded, and `--force`
re-downloads the selected files. `YOLO_ASSETS_BASE_URL` chooses the source,
`pnpm assets:verify` checks without downloading.

The default base URL lives in `assets.lock.json`
(`https://github.com/ningh-o/yolo.ningh.org/releases/download/assets-v1/`).
Override it with `YOLO_ASSETS_BASE_URL` when the weights are mirrored
elsewhere or you are running a fork.

The release carries **only** the published LiteRT files (`public/litert/*.tflite*`),
`manifest.json` and the `assets.lock.json` that pins them. The `.pt`
checkpoints come from `ultralytics/assets`, and the LiteRT runtime ships with
the app; neither belongs in this release.

### Publishing

The normal path is a push that changes `assets.lock.json`,
`assets/models.json`, the exporter or the asset scripts: `.github/workflows/assets.yml`
re-exports every graph and publishes it. The workflow installs
`requirements-export.txt` (the pinned `ultralytics` / `litert-torch` / `torchao`
set) and requires the re-export to reproduce the committed lock **byte for
byte**; export on your machine with the same file before committing a lock.

After every export, `scripts/export-tflite.py` normalizes the appended
`metadata.json` and its ZIP entry to a fixed timestamp and stores the JSON
uncompressed. The TFLite flatbuffer prefix is untouched. This removes the
wall-clock dates and compressor differences that would otherwise change every
file's digest on every run, and is what makes the byte-for-byte gate
reproducible. Do not bypass `normalize_tflite_metadata` when producing a lock.

On a first publish where the lock does not match the new export yet (for
example after the classification 224 px change), run the export and
`pnpm assets:lock` once locally and commit the lock **before** the first push.
If you push first, the workflow stops with the recovery artifact described
below and the release is not created, so CI's wait step eventually fails.

When the bytes do not match, nothing is published. Instead the run uploads the
freshly exported graphs, the manifest and a regenerated lock as the
`litert-lock-recovery` artifact and prints the recovery steps in the job
summary. The artifact keeps the repository-relative paths, so after
downloading and extracting it:

```bash
cp -R litert-lock-recovery/public/litert/. public/litert/
cp litert-lock-recovery/assets.lock.json assets.lock.json
pnpm assets:lock
git add assets.lock.json && git commit -m "chore(assets): repin the LiteRT export" && git push
```

The next run exports the same pins and publishes.

The manual path stages exactly the same file set:

```bash
pnpm assets:lock
pnpm assets:pack                 # .assets-release/: graphs + manifest.json + assets.lock.json
gh release create assets-v1 .assets-release/* --title "Model assets" \
  --notes "Pinned by assets.lock.json"        # first publish only
gh release upload assets-v1 .assets-release/* --clobber   # every later update
```

`gh release create` works once; after that the tag exists and updates use
`gh release upload --clobber`.

`.github/workflows/assets.yml` verifies every downloaded or cached `.pt`
checkpoint against `assets.lock.json` before `torch.load`, exports every graph
unsplit (`--max-bytes 0`), runs `LITERT_ASSET_DIR=<tmp> pnpm prepare:litert` so
the split parts and `public/litert/manifest.json` come from the same code a
build uses, asserts that the staged part names and digests are exactly the
locked ones, publishes them, and then checks that every locked name is present
on the release. Consumers re-verify the bytes with `pnpm assets:verify`. Only
the owner's default branch may publish; a `workflow_dispatch` from another
branch exports and verifies but does not touch `assets-v1`.

### Forks and mirrors

A fork does not own the release. Set the repository variable
`YOLO_ASSETS_BASE_URL` to a mirror of the LiteRT files (any static URL serving
the locked names); CI then skips the "wait for the release" step and
`assets:fetch` downloads from the mirror, still verifying every digest. Without
the variable the wait is still skipped for a fork, and the fetch falls back to
the lock's default URL (the owner's public release). A fork can also publish its
own `assets-v1` release from its own default branch after changing the `baseUrl`
in `assets.lock.json` (or setting the variable) and adjusting the repository
guard in `.github/workflows/assets.yml`.

Adding a model: put its official `.pt` in `.assets-pt/`, add the id to
`assets/models.json`, export with `requirements-export.txt` into
`/tmp/litert-all` (keep the other locked graphs there too — `prepare:litert`
refuses a partial export set), run `pnpm prepare:litert` and `pnpm assets:lock`,
then commit the lock and push (the workflow publishes) — or run the manual path
above.

## Demo images

The playground samples and the home-page hero frame are inference demos, not
training data. `bus.jpg`, `zidane.jpg`, `boats.jpg`, `vehicles.jpg`,
`home-objects.jpg` and `african-wildlife.jpg` come from the Ultralytics assets
release (AGPL-3.0); `hero-detections.jpg` is a screenshot of the bundled
YOLO11n graph running on `bus.jpg`, so its boxes and scores are a real output.
The semantic and depth heads are urban-scene models, which is why `bus.jpg`
stays their demo; OBB uses the aerial marina (`boats.jpg`) because rotated
objects are what that head is trained for.

`baseball.jpg` and `bear.jpg` are demo images whose origin is not recorded in
this repository; they are shipped only as inference demos too. Their source
should be documented or the files replaced with attributed images before a
public redistribution relies on them (tracked in `NOTICE`).

## Licenses

YOLOv5, YOLOv8, YOLO11 and YOLO26 checkpoints and code are **AGPL-3.0** from
Ultralytics. The exported `.tflite` graphs and engine weights are derivative
weights and are distributed here under the same terms. LiteRT.js is
Apache-2.0; TensorFlow.js is Apache-2.0; COCO class names are metadata. This
repository's own code is AGPL-3.0-or-later — see `LICENSE` and `NOTICE`.

The original anchor-based YOLOv5 checkpoints are not loadable by modern
Ultralytics. The browser uses the official YOLOv5u re-release, labelled honestly
in the zoo.
