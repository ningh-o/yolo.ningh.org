#!/usr/bin/env node
/**
 * Fail the deploy check when the build is not shippable:
 *  - any file in build/client exceeds Cloudflare's 25 MiB static-asset limit
 *  - a route that `app/routes.ts` declares statically, a lesson slug, or a
 *    course id produced no prerendered HTML (a green build would 404 that URL)
 *  - the `404.html` copy the build step makes is missing
 *
 * Run after `react-router build`.
 */
import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dir = path.join(root, 'build/client');
const MAX_FILE_BYTES = 25 * 1024 * 1024;
let largest = { file: '', bytes: 0 };
let files = 0;
let failures = 0;

async function walk(current) {
  for (const name of await readdir(current)) {
    const full = path.join(current, name);
    const info = await stat(full);
    if (info.isDirectory()) {
      await walk(full);
      continue;
    }
    files++;
    if (info.size > largest.bytes) largest = { file: full, bytes: info.size };
    if (info.size > MAX_FILE_BYTES) {
      console.error(`[deploy] ${path.relative(root, full)} is ${info.size} bytes (> 25 MiB)`);
      failures++;
    }
  }
}

await walk(dir);
console.log(
  `[deploy] ${files} files; largest ${path.relative(root, largest.file)} = ${(largest.bytes / 1024 / 1024).toFixed(2)} MiB`,
);

/**
 * Paths that must exist as real HTML: the static routes in the route tree plus
 * everything enumerated from content. Parsing the route tree (rather than
 * duplicating a list) means a new `route('…')` cannot be forgotten here.
 */
const routesSource = await readFile(path.join(root, 'app/routes.ts'), 'utf8');
const declared = [...routesSource.matchAll(/route\(\s*'([^']+)'/g)].map((match) => match[1]);
const curriculum = JSON.parse(await readFile(path.join(root, 'content/curriculum.json'), 'utf8'));
const courses = JSON.parse(await readFile(path.join(root, 'content/courses.json'), 'utf8'));

const paths = new Set(['/']);
for (const routePath of declared) {
  // Dynamic segments and the catch-all are data-driven; the content pass below
  // enumerates their real URLs.
  if (routePath.includes(':') || routePath.includes('*')) continue;
  paths.add(`/${routePath}`);
}
for (const lesson of curriculum.lessons ?? []) paths.add(`/learn/${lesson.slug}`);
for (const course of courses.courses ?? []) paths.add(`/learn/course/${course.id}`);

for (const routePath of paths) {
  const file = routePath === '/' ? path.join(dir, 'index.html') : path.join(dir, routePath, 'index.html');
  const info = await stat(file).catch(() => null);
  if (!info?.isFile() || info.size === 0) {
    console.error(`[deploy] missing prerendered HTML for ${routePath}`);
    failures++;
  }
}

// The build copies the prerendered 404 into a top-level file for hosts that
// serve `404.html` directly instead of the directory index.
const notFound = await stat(path.join(dir, '404.html')).catch(() => null);
if (!notFound?.isFile() || notFound.size === 0) {
  console.error('[deploy] missing the top-level 404.html copy');
  failures++;
}

if (failures > 0) {
  console.error(`[deploy] ${failures} problem(s); the build/client folder is not deployable`);
  process.exitCode = 1;
} else {
  console.log(`[deploy] ${paths.size} prerendered routes verified`);
}
