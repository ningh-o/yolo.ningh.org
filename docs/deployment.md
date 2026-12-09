# Deploying the static lab

`pnpm build` runs React Router's SSR build once, prerenders every route, and
writes the deployable site to **`build/client`**. Upload that folder. The
`build/server` directory is only the build-time renderer; it is not a runtime
dependency.

No server, no database, no Worker runtime, no API.

## Requirements

- Weights are not in the repository. `pnpm build` runs
  `pnpm assets:verify --profile release`, which proves the inputs pinned by
  `assets.lock.json` are present and untampered (SHA-256): the published LiteRT
  graphs (~295 MiB) and the official `.pt` checkpoints (~156 MiB). Fetch them
  explicitly first with `pnpm assets:fetch:release` (CI does). `pnpm
  prepare:engine` then compiles the engine graph JSON and weight parts from the
  checkpoints on disk, and `pnpm prepare:litert` rebuilds the LiteRT inventory
  from the files on disk, so no graph weight is committed. The host needs egress
  to the release URL and to `github.com/ultralytics/assets` when fetching; set
  `YOLO_ASSETS_BASE_URL` to mirror the LiteRT set. Cache `public/litert` and
  `.assets-pt` (`assets-${{ hashFiles('assets.lock.json') }}` in the bundled
  workflow).
- Serve directory indexes (`/learn/lesson/index.html` for `/learn/lesson`).
- Serve `.wasm` as `application/wasm`.
- Keep `public/_headers` in the uploaded tree. It makes only the content-hashed
  `/assets/*` build output immutable, and marks `/litert/manifest.json` and
  `/engine/manifest.json` as `max-age=0, must-revalidate`; the stable-named
  graph and weight files fall through to the host's default revalidation.
  `_headers` inherits every matching rule and allows one splat per pattern, so
  do not add overlapping rules or a long cache for stable names — a release
  replaces graphs in place under the same names. A subpath deployment
  (`PUBLIC_BASE=/yolo/`) also has to prefix the patterns in `_headers` with the
  base path.
- Do not add a catch-all rewrite to `/index.html`. Each route has real HTML;
  unknown paths should use the prerendered `/404.html`.

## Hosts

The deployment target is **Cloudflare Workers static assets**. `wrangler.jsonc`
points at `build/client`, has no script or binding, uses the prerendered
`404.html` for unknown paths (`not_found_handling: "404-page"`), and attaches
`yolo.ningh.org` with `custom_domain: true`. The deployment is intentionally
custom-domain only (`workers_dev: false`):

```bash
pnpm build
npx wrangler@4.42.0 deploy   # pin the version; `npx wrangler@4 deploy` tracks the latest 4.x
```

`wrangler` is intentionally not a dependency: it pulls a deploy toolchain the
static build does not need. Pin the exact version in your deploy environment
(bare `npx wrangler deploy` follows `latest`, whose flags can change).

Authenticate once with `npx wrangler login`, or set `CLOUDFLARE_API_TOKEN` (and
`CLOUDFLARE_ACCOUNT_ID`) in CI. No application secrets exist or are needed;
never add a private key to the static bundle.

Any other static host works the same way: build with `pnpm build`, publish
`build/client` (the build copies `/404/index.html` to `404.html`), serve
directory indexes and `.wasm` as `application/wasm`, and honour `_headers` if
the host reads it (Cloudflare and Netlify do). There is no SPA rewrite and no
runtime.

**Cloudflare Workers Static Assets note:** the per-file limit is **25 MiB**
(26,214,400 bytes), not 25 MB, and it applies to every plan; a Worker can serve
up to 20,000 files. The default build fits both limits.
`scripts/prepare-litert.mjs` splits every graph over 20 MiB into parts listed in
the manifest, and the worker reassembles them before compiling. `pnpm build`
ends with `scripts/check-deploy.mjs`, which fails when any file in
`build/client` is over the limit, so an oversized asset cannot ship silently.

The bundled LiteRT graphs total ~295 MB, the engine weights are compiled at
build time to ~293 MB, the engine graph JSON and templates are ~17 MB, and the
LiteRT runtime adds **22.4 MiB** (the relaxed-SIMD `internal` build plus its
`compat_internal` fallback, js and wasm each). Every individual file fits
Workers Static Assets: only the four `s` detection graphs exceed 20 MiB, and
those are split into parts.

## Local preview

```bash
pnpm build
pnpm preview      # vite preview --outDir build/client, OS-assigned port
```

`pnpm dev` runs `react-router dev` on an OS-assigned port. Both scripts record
the address in `.vite-server.json`, which `pnpm smoke` reads; the port changes
on every start, so open the URL the server prints.

## Asset size

The default build is ~630 MiB because the 17 LiteRT graphs, their converted
engine graphs and the nine `n` task graphs are copied. Only detection ships
`n`+`s`; the task heads ship `n` only, so every task has a runnable demo without
an upload.

There is no supported prune switch. `pnpm build` verifies the release profile,
and three gates hard-code the 17-model set: `scripts/check-engine-assets.mjs`
(`REQUIRED_MODEL_IDS`), `scripts/smoke-litert.ts` (`EXPECTED_IDS`) and
`scripts/prepare-litert.mjs` (the ids in `assets.lock.json`). Removing `s`
entries from `assets/models.json` therefore fails the build instead of
shrinking it. A fork that must host a subset has to change all three lists and
regenerate the lock deliberately; this repository does not support that
variant.

Keep `public/litert/manifest.json`: it is the inventory the zoo, the picker and
the worker read. It is generated on every build from the files present; never
hand-edit it.

## Cross-origin isolation

WebGPU works without special headers. The LiteRT wasm runtime this build ships
(`internal` and `compat_internal`) needs no threads, so no COOP/COEP headers are
required. Adding them later would only be useful for a threaded runtime, which
is not deployed.

## Environment

| variable          | purpose                                                              |
| ----------------- | -------------------------------------------------------------------- |
| `PUBLIC_BASE`     | Vite base path; shell env or `.env.local` (e.g. `/yolo/`)             |
| `VITE_SOURCE_URL` | AGPL §13 source offer in the chrome; **set it on every self-hosted build** |

`VITE_SOURCE_URL` defaults to `https://github.com/ningh-o/yolo.ningh.org`, which
is the Corresponding Source for the owner's deployment only. A modified
self-hosted build that leaves the default advertises the wrong source; point it
at the exact public repository (and commit) of *your* build.

No secrets are needed. Never add a private API key to a static bundle.

## Continuous integration and production deploys

`.github/workflows/ci.yml` runs on pushes to `master` and `main`; the default
branch name is the owner's choice, and both are wired. Source links in the app
use `/blob/HEAD/`, so they follow the repository's default branch rather than
hard-coding `main` or `master`. A fork either sets the `YOLO_ASSETS_BASE_URL`
repository variable to its own mirror (the 70-minute release wait is skipped)
or publishes its own `assets-v1` release. See
[docs/model-assets.md](model-assets.md).

`.github/workflows/deploy.yml` deploys **only yolo.ningh.org**, and only when a
push reaches `deploy`. It restores the locked release weights, runs the full
`pnpm verify` gate, then deploys this repository's root `wrangler.jsonc` through
`cloudflare/wrangler-action@v4` with Wrangler `4.42.0`. It does not check out the
monorepo, deploy another app, or publish model assets; `assets-v1` must already
be available. To deploy the current `master` through GitHub Actions:

```bash
git push origin master:deploy
```

The job reads `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` from GitHub
Actions secrets, supports the same optional `YOLO_ASSETS_BASE_URL` repository
variable as CI, and derives `VITE_SOURCE_URL` from the repository being built.
Never place those Cloudflare values in `VITE_*` variables or the static bundle.
