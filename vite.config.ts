import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [
    react(),
    {
      // Pre-bundled onnxruntime-web appends ?import to dynamic /vad/*.mjs fetches; strip it so Vite serves public/vad directly in dev.
      name: 'serve-public-vad-mjs',
      configureServer(server) {
        server.middlewares.use((req, _res, next) => {
          if (req.url && req.url.startsWith('/vad/') && req.url.includes('.mjs?')) {
            req.url = req.url.split('?')[0];
          }
          next();
        });
      },
    },
  ],
  // entries: scan only our app, not HTML inside server/rvc_env (gradio). Pre-bundle vad-web + onnxruntime-web/wasm together so CJS require("onnxruntime-web/wasm") resolves in dev.
  optimizeDeps: {
    entries: ['index.html'],
    include: ['@ricky0123/vad-web', 'onnxruntime-web/wasm'],
    esbuildOptions: { target: 'es2022' },
  },
  build: { target: 'es2022' },
  worker: { format: 'es' },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    host: true,
    watch: {
      ignored: ['**/server/**', '**/dist-electron/**', '**/release/**'],
    },
    warmup: {
      clientFiles: ['./src/main.tsx', './src/App.tsx', './src/index.css'],
    },
  },
});
