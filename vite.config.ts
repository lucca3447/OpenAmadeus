import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import fs from 'fs';
import path from 'path';
import { build as esbuild } from 'esbuild';

const pkgJson = JSON.parse(fs.readFileSync(path.resolve(__dirname, 'package.json'), 'utf-8')) as {
  version?: string;
};
const APP_VERSION = pkgJson.version || '0.0.0';

const LIVE2D_SANDBOX_VIRTUAL_ID = 'virtual:live2d-sandbox-script';
const LIVE2D_SANDBOX_RESOLVED_ID = `\0${LIVE2D_SANDBOX_VIRTUAL_ID}`;
const LIVE2D_SANDBOX_ENTRY = path.resolve(__dirname, 'src/services/avatar/live2d/sandboxEntry.ts');

// https://vitejs.dev/config/
export default defineConfig({
  define: {
    __APP_VERSION__: JSON.stringify(APP_VERSION),
  },
  plugins: [
    react(),
    {
      // Bundles the clean-room Live2D sandbox runner as an inline IIFE string for <iframe sandbox="allow-scripts" srcDoc>
      name: 'live2d-sandbox-virtual-bundle',
      resolveId(id) {
        if (id === LIVE2D_SANDBOX_VIRTUAL_ID) return LIVE2D_SANDBOX_RESOLVED_ID;
        return null;
      },
      async load(id) {
        if (id !== LIVE2D_SANDBOX_RESOLVED_ID) return null;
        const result = await esbuild({
          entryPoints: [LIVE2D_SANDBOX_ENTRY],
          bundle: true,
          write: false,
          format: 'iife',
          target: 'es2022',
          minify: process.env.NODE_ENV === 'production',
        });
        const code = result.outputFiles?.[0]?.text ?? '';
        return `export default ${JSON.stringify(code)};`;
      },
      handleHotUpdate(ctx) {
        if (ctx.file.includes(path.join('services', 'avatar', 'live2d'))) {
          const mod = ctx.server.moduleGraph.getModuleById(LIVE2D_SANDBOX_RESOLVED_ID);
          if (mod) ctx.server.moduleGraph.invalidateModule(mod);
        }
      },
    },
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
