import { fileURLToPath, URL } from 'node:url';
import { reactRouter } from '@react-router/dev/vite';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  // `process.env` only holds shell variables; `.env.local` values have to be
  // loaded explicitly or `PUBLIC_BASE=/yolo/` would be silently ignored.
  const env = loadEnv(mode, process.cwd(), '');
  return {
    base: env.PUBLIC_BASE ?? '/',
    plugins: [tailwindcss(), reactRouter()],
    resolve: {
      alias: {
        '@': fileURLToPath(new URL('./app', import.meta.url)),
        '@content': fileURLToPath(new URL('./content', import.meta.url)),
      },
    },
    optimizeDeps: {
      include: ['@tensorflow/tfjs', '@litertjs/core', 'katex'],
    },
    worker: { format: 'es' },
    build: {
      target: 'es2022',
      chunkSizeWarningLimit: 1800,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (id.includes('@tensorflow') || id.includes('tfjs')) return 'tfjs';
            if (id.includes('@litertjs')) return 'litert';
            if (id.includes('katex')) return 'katex';
          },
        },
      },
    },
  };
});
