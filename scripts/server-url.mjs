import { readFile, rm, writeFile } from 'node:fs/promises';
import process from 'node:process';

/** Where `scripts/start-server.mjs` records the running server for `pnpm smoke`. */
export const SERVER_URL_FILE = new URL('../.vite-server.json', import.meta.url);

/**
 * Returns the recorded `{ url, pid }`, or null when the file is missing,
 * unreadable or does not describe an HTTP origin.
 */
export async function readServerRecord(file = SERVER_URL_FILE) {
  try {
    const record = JSON.parse(await readFile(file, 'utf8'));
    if (typeof record?.url !== 'string') return null;
    const url = new URL(record.url);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return null;
    return { url: url.origin, pid: typeof record.pid === 'number' ? record.pid : undefined };
  } catch {
    return null;
  }
}

export async function readServerUrl(file = SERVER_URL_FILE) {
  const record = await readServerRecord(file);
  return record?.url ?? null;
}

/**
 * Resolves the server to test: BASE_URL when set, otherwise the address
 * `scripts/start-server.mjs` recorded, verified with a HEAD request.
 */
export async function findServerUrl() {
  if (process.env.BASE_URL) return process.env.BASE_URL;
  const recorded = await readServerUrl();
  if (recorded && (await responds(recorded))) return recorded;
  throw new Error('No server answered: run `pnpm dev` or `pnpm preview` first, or set BASE_URL.');
}

async function responds(url) {
  try {
    const response = await fetch(url, { method: 'HEAD' });
    return response.ok;
  } catch {
    return false;
  }
}

export async function writeServerUrl(url, file = SERVER_URL_FILE) {
  await writeFile(file, `${JSON.stringify({ url, pid: process.pid })}\n`);
}

/**
 * Removes the record only when it belongs to `pid`, so stopping one of two
 * running servers cannot erase the other one's address.
 */
export async function clearServerUrl(file = SERVER_URL_FILE, pid = process.pid) {
  const record = await readServerRecord(file);
  if (record?.pid !== pid) return;
  await rm(file, { force: true });
}
