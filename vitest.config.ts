import { fileURLToPath, URL } from 'node:url';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./app', import.meta.url)),
      '@content': fileURLToPath(new URL('./content', import.meta.url)),
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./app/test/setup.ts'],
    // One actionable failure when the released weights are not fetched yet.
    globalSetup: ['./app/test/global-setup.ts'],
    include: ['app/**/*.test.{ts,tsx}', 'content/**/*.test.ts', 'scripts/**/*.test.mjs'],
    exclude: ['node_modules', 'build'],
    // Real graph JSON + weight parts are loaded and executed in the graph suites. A single
    // 640px graph run is ~15-20 s on an M-series laptop, so a 20 s budget timed
    // out on a 2-core CI runner; this only guards against a hung test.
    testTimeout: 120_000,
    // `pnpm test` measures coverage; the graph suites dominate runtime and the
    // prerender-only shells are covered by `pnpm build` + `check-deploy`.
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json-summary'],
      reportsDirectory: './coverage',
      include: ['app/**/*.{ts,tsx}', 'content/**/*.ts'],
      exclude: [
        'app/**/*.test.{ts,tsx}',
        'app/test/**',
        'app/entry.client.tsx',
        'app/entry.server.tsx',
        'app/root.tsx',
        'app/routes.ts',
        'app/routes/**',
        'app/vite-env.d.ts',
      ],
      thresholds: { statements: 60, branches: 55, functions: 60, lines: 60 },
    },
  },
});
