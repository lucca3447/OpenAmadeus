import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'path';

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  // entries: scan only our app, not HTML inside server/rvc_env (gradio) — exclude vad-web & ORT so Vite doesn't emit a broken CJS Dynamic require for onnxruntime-web/wasm
  optimizeDeps: { entries: ['index.html'], exclude: ['@ricky0123/vad-web', 'onnxruntime-web', 'onnxruntime-web/wasm'] },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5173,
    host: true,
    warmup: {
      clientFiles: ['./src/main.tsx', './src/App.tsx', './src/index.css'],
    },
  },
});
