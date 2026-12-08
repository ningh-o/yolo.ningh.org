#!/usr/bin/env node
/**
 * Starts the dev or preview server on an OS-assigned free port and records that
 * address in `.vite-server.json`, which `pnpm smoke` reads. No fixed port, no
 * guessing: the port changes on every start.
 */
import { spawn } from 'node:child_process';
import net from 'node:net';
import process from 'node:process';
import { clearServerUrl, writeServerUrl } from './server-url.mjs';

const TARGETS = {
  dev: { command: 'react-router', args: ['dev'] },
  preview: { command: 'vite', args: ['preview', '--outDir', 'build/client'] },
};

const target = TARGETS[process.argv[2]];
if (!target) {
  console.error('usage: node scripts/start-server.mjs <dev|preview>');
  process.exit(1);
}

function pickFreePort() {
  return new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.on('error', reject);
    probe.listen(0, '127.0.0.1', () => {
      const address = probe.address();
      const port = typeof address === 'object' && address !== null ? address.port : null;
      if (port === null) {
        probe.close(() => reject(new Error('Could not read the assigned port.')));
        return;
      }
      probe.close(() => resolve(port));
    });
  });
}

const port = await pickFreePort();
await writeServerUrl(`http://localhost:${port}`);

const child = spawn(target.command, [...target.args, '--port', String(port), '--strictPort'], {
  stdio: 'inherit',
});

child.on('error', async (error) => {
  await clearServerUrl();
  console.error(error.message);
  process.exit(1);
});
for (const signal of /** @type {NodeJS.Signals[]} */ (['SIGINT', 'SIGTERM'])) {
  process.on(signal, () => child.kill(signal));
}

child.on('exit', async (code, signal) => {
  await clearServerUrl();
  process.exit(code ?? (signal ? 1 : 0));
});
