import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { clearServerUrl, readServerRecord, readServerUrl, writeServerUrl } from './server-url.mjs';

let dir;
let file;

beforeEach(async () => {
  dir = await mkdtemp(path.join(os.tmpdir(), 'yolo-server-'));
  file = path.join(dir, 'server.json');
});

afterEach(async () => {
  await rm(dir, { recursive: true, force: true });
});

describe('server url record', () => {
  it('round-trips the url and pid written by the launcher', async () => {
    await writeServerUrl('http://localhost:49152', file);
    expect(await readServerUrl(file)).toBe('http://localhost:49152');
    expect((await readServerRecord(file))?.pid).toBe(process.pid);
  });

  it('ignores a missing file and malformed JSON', async () => {
    expect(await readServerUrl(file)).toBeNull();
    await writeFile(file, 'not json');
    expect(await readServerUrl(file)).toBeNull();
  });

  it('rejects a record that is not an http origin', async () => {
    await writeFile(file, JSON.stringify({ url: 'ftp://example.com/models', pid: 1 }));
    expect(await readServerUrl(file)).toBeNull();
    await writeFile(file, JSON.stringify({ url: 42, pid: 1 }));
    expect(await readServerUrl(file)).toBeNull();
  });

  it('normalizes a trailing slash to the origin', async () => {
    await writeFile(file, JSON.stringify({ url: 'http://localhost:3000/', pid: 1 }));
    expect(await readServerUrl(file)).toBe('http://localhost:3000');
  });

  it('only clears the record owned by the given pid', async () => {
    await writeFile(file, JSON.stringify({ url: 'http://localhost:3000', pid: 123 }));
    await clearServerUrl(file, process.pid);
    expect(await readServerUrl(file)).toBe('http://localhost:3000');
    await clearServerUrl(file, 123);
    expect(await readServerUrl(file)).toBeNull();
  });
});
