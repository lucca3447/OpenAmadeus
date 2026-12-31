# `electron/` — Desktop Shell & Managed Sidecar

Windows `x64` **Electron 45** desktop wrapper that hosts the built Vite renderer, manages the portable Python 3.12 CPU-only FastAPI sidecar, enforces hardened browser security boundaries, and provides native desktop integration.

## Entry Points & Modules

- `main.ts` — App lifecycle, main & Floating Companion window creation, global shortcuts (PTT `Ctrl+Shift+Space`, Floating Companion `Ctrl+Shift+M`), hardened `webPreferences`, and IPC handlers.
- `preload.ts` — Sandboxed `contextBridge` API exposed to the renderer (carries fallback `appVersion = '0.10.5'`).
- `sidecarManager.ts` — Spawns, health-checks, and gracefully terminates the managed Python 3.12 CPU sidecar (`server/run_sidecar.py`) with sanitized environment variables.
- `sidecarConfig.ts` — Resolves sidecar runtime paths, ports, and flags (tested in `sidecarConfig.check.ts`).
- `staticServer.ts` — Loopback static HTTP server for packaged `dist/` renderer assets.
- `trayIcon.ts` — System Tray menu and status icons (tested in `trayIcon.check.ts`).
- `updateChecker.ts` — Opt-in `electron-updater` wrapper (`autoDownload=false`, `autoInstallOnAppQuit=false`) with fallback to GitHub Releases + `SHA256SUMS.txt` when pre-SignPath signature checks fail (tested in `updateChecker.check.ts`).
- `logger.ts` — Structured rotating desktop logger surfaced in **Setup → SYSTEM → Desktop Log Viewer**.

## Startup & IPC Flow

```text
Electron main.ts
  → staticServer.ts serves dist/ on loopback
  → sidecarManager.ts spawns portable Python 3.12 CPU sidecar (run_sidecar.py, sanitized env)
  → BrowserWindow loads renderer with sandbox + contextIsolation + webSecurity
  → preload.ts exposes typed IPC bridge:
      • Global PTT & Floating Companion click-through toggle
      • Desktop log viewer tailing
      • Opt-in update checks (updateChecker.ts)
      • App version / platform metadata
  → On app quit: terminates sidecar cleanly via stdin EOF watcher
```

## Where to Edit When Adding X

| Task | Files to Touch |
| :--- | :--- |
| **Add an IPC channel** | Handle in `main.ts` → expose typed narrow method in `preload.ts` → add interface in `src/types/`. |
| **Change sidecar env/flags** | `sidecarConfig.ts` → `sidecarManager.ts` → update `sidecarConfig.check.ts`. |
| **Change tray menu or shortcut** | `trayIcon.ts` / `main.ts` (avoid colliding with user OS shortcuts). |
| **Change update behavior** | `updateChecker.ts` → `updateChecker.check.ts` (keep `autoDownload=false` opt-in). |

## Security & Packaging Rules

- Keep `sandbox`, `contextIsolation`, and `webSecurity` enabled; block unexpected webviews via `will-attach-webview`.
- Packaged sidecar uses **Python 3.12 CPU-only** (`server/requirements-desktop.txt`, hash-pinned `--require-hashes --no-deps`). **Zero PyTorch, zero `grpcio`.**
- Never log raw API keys, Bearer tokens, or user-private URLs in `logger.ts`.

## Checks, Dev & Packaging

```bash
npm run typecheck        # includes tsconfig.electron.json
npm run test:frontend    # includes sidecarConfig.check.ts, updateChecker.check.ts, trayIcon.check.ts
npm run build:electron   # compiles dist-electron/
npm run dev:electron     # runs Vite + Electron + local backend together
npm run dist:win:dir     # unpacked staging build in release/
npm run dist:win         # NSIS installer (release/OpenAmadeus-Setup-0.10.5-win-x64.exe)
```
