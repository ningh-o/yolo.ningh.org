/**
 * The inventory this checkout actually stages in `public/litert`.
 *
 * `scripts/prepare-litert.mjs` is the only writer, so these assertions are the
 * contract between the script and the worker: every bundled graph is listed,
 * a split graph reassembles to the declared byte length and SHA-256, and no
 * staged file breaks Cloudflare's 25 MiB static-asset limit.
 *
 * An empty or partial inventory is a failure, not a skip: `pnpm assets:fetch`
 * restores the published tree before `pnpm test`, and a green suite over
 * `models: []` would let a release with no runnable presets ship. The last test
 * checks the staged files against `assets.lock.json`, a record the generator
 * does not write, so a copy of the wrong graph cannot describe itself as valid.
 */
import { createHash } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { type LitertManifest, parseLitertManifest } from './litert-assets';

const STAGE_DIR = path.join(process.cwd(), 'public/litert');
const LOCK_FILE = path.join(process.cwd(), 'assets.lock.json');
const MAX_DEPLOY_BYTES = 25 * 1024 * 1024;
const EXPECTED_IDS = [
  'yolov5nu',
  'yolov5su',
  'yolov8n',
  'yolov8s',
  'yolo11n',
  'yolo11s',
  'yolo26n',
  'yolo26s',
  'yolo11n-pose',
  'yolo11n-obb',
  'yolo11n-seg',
  'yolo11n-cls',
  'yolo26n-pose',
  'yolo26n-obb',
  'yolo26n-cls',
  'yolo26n-sem',
  'yolo26n-depth',
];

interface LockEntry {
  path: string;
  bytes: number;
  sha256: string;
  url?: string;
}

async function readStageManifest(): Promise<LitertManifest | null> {
  const raw = await readFile(path.join(STAGE_DIR, 'manifest.json'), 'utf8').catch(() => null);
  if (raw === null) return null;
  return parseLitertManifest(JSON.parse(raw));
}

async function readLockedFiles(): Promise<Map<string, LockEntry>> {
  const lock = JSON.parse(await readFile(LOCK_FILE, 'utf8')) as { files?: LockEntry[] };
  const locked = new Map<string, LockEntry>();
  for (const entry of lock.files ?? []) {
    if (!entry.path.startsWith('public/litert/')) continue;
    locked.set(path.basename(entry.path), entry);
  }
  return locked;
}

const manifest = await readStageManifest();

/** Every inventory test needs the staged tree; fail with the command that restores it. */
function requireManifest(): LitertManifest {
  if (!manifest) {
    throw new Error('public/litert/manifest.json is empty or missing; run `pnpm assets:fetch`');
  }
  return manifest;
}

describe('staged LiteRT inventory', () => {
  it('lists every bundled graph exactly once', () => {
    const models = requireManifest().models;
    const ids = models.map((model) => model.id);
    expect(new Set(ids).size).toBe(ids.length);
    expect([...ids].sort()).toEqual([...EXPECTED_IDS].sort());
  });

  it('records the class count the semantic and classification heads emit', () => {
    const models = requireManifest().models;
    expect(models.find((model) => model.id === 'yolo26n-sem')?.classes).toBe(19);
    expect(models.find((model) => model.id === 'yolo11n-cls')?.classes).toBe(1000);
    expect(models.find((model) => model.id === 'yolo26n-depth')?.classes).toBe(1);
  });

  it('reassembles every split graph to its declared bytes and digest', async () => {
    for (const model of requireManifest().models) {
      const digest = createHash('sha256');
      let total = 0;
      for (const part of model.parts) {
        const bytes = await readFile(path.join(STAGE_DIR, part));
        total += bytes.byteLength;
        digest.update(bytes);
      }
      // The worker concatenates the parts in manifest order; a mismatch would
      // hand LiteRT a corrupt flatbuffer with no useful error.
      expect(`${model.id}: ${total}`).toBe(`${model.id}: ${model.bytes}`);
      expect(`${model.id}: ${digest.digest('hex')}`).toBe(`${model.id}: ${model.sha256}`);
      if (model.bytes > MAX_DEPLOY_BYTES) expect(model.parts.length).toBeGreaterThan(1);
    }
  });

  it('keeps every staged file under the deploy limit', async () => {
    for (const model of requireManifest().models) {
      for (const part of model.parts) {
        const info = await stat(path.join(STAGE_DIR, part));
        expect(`${part}: ${info.size <= MAX_DEPLOY_BYTES}`).toBe(`${part}: true`);
      }
    }
  });

  it('matches the file list and digests pinned by assets.lock.json', async () => {
    const locked = await readLockedFiles();
    const staged = new Set(requireManifest().models.flatMap((model) => model.parts));
    expect([...staged].sort()).toEqual([...locked.keys()].sort());
    for (const [name, entry] of locked) {
      const bytes = await readFile(path.join(STAGE_DIR, name));
      expect(`${name}: ${bytes.byteLength}`).toBe(`${name}: ${entry.bytes}`);
      expect(`${name}: ${createHash('sha256').update(bytes).digest('hex')}`).toBe(`${name}: ${entry.sha256}`);
    }
  });

  it('pins a fetchable URL for every .pt checkpoint', async () => {
    const lock = JSON.parse(await readFile(LOCK_FILE, 'utf8')) as { files?: LockEntry[] };
    const checkpoints = (lock.files ?? []).filter((entry) => entry.path.startsWith('.assets-pt/'));
    // The published LiteRT release does not carry the .pt source files; without
    // a per-entry URL, a cold `pnpm assets:fetch` asks the wrong release and CI
    // fails before the first test runs.
    expect(checkpoints.length).toBeGreaterThan(0);
    for (const entry of checkpoints) {
      expect(entry.url, entry.path).toMatch(/^https:\/\/github\.com\/ultralytics\/assets\/releases\/download\//);
    }
  });
});
