# `electron/` — Desktop Shell & Managed Sidecar

Windows `x64` Electron 45 desktop wrapper that hosts the built Vite renderer, manages the portable Python 3.12 CPU-only FastAPI sidecar, enforces hardened browser security boundaries, and provides native desktop integration.

## Entry Points & Structure

- `main.ts` — App lifecycle, window creation, global shortcuts (PTT `Ctrl+Shift+Space`, Floating Companion `Ctrl+Shift+M`), hardened `webPreferences`, and IPC handlers.
- `preload.ts` — Sandboxed `contextBridge` API exposed to the renderer (carries fallback `appVersion = '0.10.5'`).
- `sidecarManager.ts` & `sidecarConfig.ts` — Spawns and supervises the managed Python 3.12 CPU FastAPI backend (`server/run_sidecar.py`) with sanitized environment variables.
- `staticServer.ts` — Local static server for packaged renderer assets.
- `trayIcon.ts` — System Tray menu and icons.
- `updateChecker.ts` — Opt-in `electron-updater` integration (`autoDownload=false`, `autoInstallOnAppQuit=false`) with fallback to GitHub Releases + `SHA256SUMS.txt`.
- `logger.ts` — Structured desktop log writer surfaced in **Setup → SYSTEM → Desktop Log Viewer**.

## Security & Packaging Rules

- Keep `sandbox`, `contextIsolation`, and `webSecurity` enabled; block unexpected webviews via `will-attach-webview`.
- Packaged sidecar uses **Python 3.12 CPU-only** (`server/requirements-desktop.txt`, hash-pinned `--require-hashes --no-deps`). **Zero PyTorch, zero `grpcio`.**
- Never expose raw tokens or secrets through IPC logs or renderer URLs.

## Checks & Build

```bash
npm run typecheck
npm run test:frontend   # includes sidecarConfig.check.ts, updateChecker.check.ts, trayIcon.check.ts
npm run build:electron
npm run dev:electron
```
