import { existsSync } from 'node:fs';
import path from 'node:path';

/**
 * The engine and importer suites read the real weight files, which are not in
 * git (see docs/model-assets.md). Failing once, before any suite starts, beats
 * sixty `ENOENT` stack traces on a fresh clone.
 */
export default function setup(): void {
  const marker = path.join(process.cwd(), 'public/engine/yolo11n.bin');
  if (!existsSync(marker)) {
    throw new Error(
      'Model weights are missing. Run `pnpm test` (it fetches the assets and compiles the engine graphs), ' +
        'or run `pnpm assets:fetch` (pinned by assets.lock.json; set YOLO_ASSETS_BASE_URL for a mirror) ' +
        'followed by `pnpm prepare:engine`, then run the tests again.',
    );
  }
}
