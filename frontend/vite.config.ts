import { defineConfig } from 'vite';

export default defineConfig({
  resolve: {
    alias: [
      { find: /^three$/, replacement: 'three/webgpu' },
    ],
    dedupe: ['three'],
  },
  optimizeDeps: {
    esbuildOptions: {
      target: 'esnext',
    },
  },
  build: {
    target: 'esnext',
    outDir: 'dist',
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
      },
      '/api': {
        target: 'http://localhost:8000',
      },
    },
  },
});
