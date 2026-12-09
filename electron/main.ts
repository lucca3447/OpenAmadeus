import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { app, desktopCapturer, dialog, globalShortcut, ipcMain, session, shell } from 'electron';
import { DEFAULT_PTT_SHORTCUT, registerGlobalPtt, registerMascotToggleShortcut } from './hotkeys.js';
import { AppLogger } from './logger.js';
import { InteractiveRect, OverlayController } from './overlay.js';
import { SidecarManager } from './sidecar.js';
import {
  allocateBackendPort,
  FloatingSize,
  isTrustedElectronPermission,
  loadDesktopConfig,
  normalizeFloatingSize,
  normalizeOrigin,
  resolveDataDir,
  selectDesktopCaptureSource,
} from './sidecarHelpers.js';
import { startStaticUiServer, StaticUiServer } from './staticServer.js';
import { setupSystemTray, TrayController } from './tray.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const appRoot = path.resolve(__dirname, '..');

function resolveIconPath(): string {
  const candidates = [
    path.join(appRoot, 'build', 'icons', 'icon.ico'),
    path.join(appRoot, 'build', 'icons', '32x32.png'),
  ];
  return candidates.find((p) => fs.existsSync(p)) || candidates[0];
}

const gotSingleInstanceLock = app.requestSingleInstanceLock();
if (!gotSingleInstanceLock) {
  app.quit();
} else {
  let overlay: OverlayController | null = null;
  let sidecar: SidecarManager | null = null;
  let trayCtrl: TrayController | null = null;
  let staticServer: StaticUiServer | null = null;
  let cleanupStarted = false;
  let cleanupDone = false;

  const cleanupAndExit = async () => {
    if (cleanupStarted) return;
    cleanupStarted = true;
    overlay?.markQuitting();
    globalShortcut.unregisterAll();
    trayCtrl?.destroy();
    if (staticServer) {
      await staticServer.close().catch(() => {});
    }
    if (sidecar) {
      await sidecar.shutdown();
    }
  };

  app.on('second-instance', () => {
    overlay?.showAndFocus();
  });

  app.on('before-quit', (event) => {
    if (cleanupDone) return;
    event.preventDefault();
    void cleanupAndExit().finally(() => {
      cleanupDone = true;
      app.exit(0);
    });
  });

  app.on('window-all-closed', () => {
    if (!sidecar?.closeToTray) {
      app.quit();
    }
  });

  process.on('SIGINT', () => {
    void cleanupAndExit().finally(() => {
      cleanupDone = true;
      app.exit(0);
    });
  });
  process.on('SIGTERM', () => {
    void cleanupAndExit().finally(() => {
      cleanupDone = true;
      app.exit(0);
    });
  });

  void app.whenReady().then(async () => {
    const devUrl = (process.env.AMADEUS_ELECTRON_DEV_URL || '').trim().replace(/\/+$/, '');
    let uiOrigin = devUrl;
    if (!uiOrigin) {
      const distDir = path.join(appRoot, 'dist');
      staticServer = await startStaticUiServer(distDir);
      uiOrigin = staticServer.origin;
    }

    const dataDir = resolveDataDir();
    const logger = new AppLogger(dataDir);
    logger.info('Main', `OpenAmadeus Electron starting (uiOrigin=${uiOrigin}, dataDir=${dataDir})`);
    process.on('uncaughtException', (err) => {
      logger.error('Main', `uncaughtException: ${err?.stack || String(err)}`);
    });
    process.on('unhandledRejection', (reason) => {
      logger.error('Main', `unhandledRejection: ${reason instanceof Error ? reason.stack || reason.message : String(reason)}`);
    });

    const trustedOrigin = normalizeOrigin(uiOrigin);
    let pendingDisplaySource: { id: string; expiresAt: number } | null = null;
    const consumePendingDisplaySource = (): string | null => {
      if (!pendingDisplaySource) return null;
      const { id, expiresAt } = pendingDisplaySource;
      pendingDisplaySource = null;
      return Date.now() <= expiresAt ? id : null;
    };

    session.defaultSession.setPermissionCheckHandler((_wc, permission, requestingOrigin, details) => {
      const origin = normalizeOrigin(requestingOrigin || details?.requestingUrl);
      if (origin !== trustedOrigin) return false;
      return isTrustedElectronPermission(permission);
    });
    session.defaultSession.setPermissionRequestHandler((_wc, permission, callback, details) => {
      const reqOrigin = normalizeOrigin(details.requestingUrl);
      if (reqOrigin !== trustedOrigin) {
        callback(false);
        return;
      }
      callback(isTrustedElectronPermission(permission));
    });

    const handleDisplayMediaRequest = async (
      request: Electron.DisplayMediaRequestHandlerHandlerRequest,
      callback: (streams: Electron.Streams) => void
    ) => {
      const reqOrigin = normalizeOrigin(request.frame?.url || request.securityOrigin);
      if (reqOrigin && reqOrigin !== trustedOrigin) {
        logger.warn('Vision', `Blocked display media request from untrusted origin: ${reqOrigin}`);
        callback({});
        return;
      }
      const preferredId = consumePendingDisplaySource();
      try {
        const sources = await desktopCapturer.getSources({ types: ['screen', 'window'] });
        const chosen = selectDesktopCaptureSource(sources, preferredId);
        if (chosen) {
          callback({ video: chosen });
          return;
        }
        logger.warn('Vision', 'No desktop capture sources available for getDisplayMedia');
      } catch (err) {
        logger.error('Vision', `desktopCapturer.getSources failed: ${err instanceof Error ? err.message : String(err)}`);
      }
      callback({});
    };

    // useSystemPicker is only supported on macOS 15+; omitting it on Windows/Linux avoids broken native picker paths.
    if (process.platform === 'darwin') {
      session.defaultSession.setDisplayMediaRequestHandler(handleDisplayMediaRequest, { useSystemPicker: true });
    } else {
      session.defaultSession.setDisplayMediaRequestHandler(handleDisplayMediaRequest);
    }

    const cfg = loadDesktopConfig(dataDir);
    const port = await allocateBackendPort(8000);
    logger.info('Main', `Allocated backend port ${port}`);
    sidecar = new SidecarManager(port, dataDir, cfg);

    const iconPath = resolveIconPath();
    const preloadPath = path.join(__dirname, 'preload.cjs');

    overlay = new OverlayController({
      preloadPath,
      iconPath,
      uiOrigin,
      shouldCloseToTray: () => Boolean(sidecar?.closeToTray),
      getFloatingPrefs: () => ({
        size: normalizeFloatingSize(sidecar?.config.floating_size),
        x: sidecar?.config.floating_x ?? null,
        y: sidecar?.config.floating_y ?? null,
      }),
      saveFloatingPrefs: (patch) => {
        sidecar?.updateConfig({
          ...(patch.size !== undefined ? { floating_size: patch.size } : {}),
          ...(patch.x !== undefined ? { floating_x: patch.x } : {}),
          ...(patch.y !== undefined ? { floating_y: patch.y } : {}),
        });
      },
      onLog: (level, source, msg) => logger.write(level, source, msg),
      onStateChanged: () => trayCtrl?.refreshMenu(),
    });

    ipcMain.handle('get_backend_port', () => sidecar?.port ?? 8000);
    ipcMain.handle('get_floating_mode', () => overlay?.isFloatingMode() ?? false);
    ipcMain.handle('set_floating_mode', (_e, args: { enabled?: boolean }) =>
      overlay?.setFloatingMode(Boolean(args?.enabled)) ?? false
    );
    ipcMain.handle('get_floating_size', () => overlay?.getFloatingSize() ?? 'md');
    ipcMain.handle('set_floating_size', (_e, args: { size?: FloatingSize }) =>
      overlay?.setFloatingSize(normalizeFloatingSize(args?.size)) ?? 'md'
    );
    ipcMain.handle('set_always_on_top', (_e, args: { enabled?: boolean }) =>
      overlay?.setAlwaysOnTop(Boolean(args?.enabled)) ?? false
    );
    ipcMain.handle('get_click_through', () => overlay?.isClickThrough() ?? false);
    ipcMain.handle('set_click_through', (_e, args: { enabled?: boolean }) =>
      overlay?.setClickThrough(Boolean(args?.enabled)) ?? false
    );
    ipcMain.handle('update_interactive_rects', (_e, args: { rects?: InteractiveRect[] }) => {
      overlay?.updateInteractiveRects(args?.rects ?? []);
    });
    ipcMain.handle('hide_window', () => {
      overlay?.hide();
    });
    ipcMain.handle('open_logs_folder', async () => {
      await shell.openPath(dataDir);
    });
    ipcMain.handle('set_close_to_tray', (_e, args: { enabled?: boolean }) => {
      sidecar?.updateConfig({ close_to_tray: Boolean(args?.enabled) });
    });
    ipcMain.handle('set_global_ptt_shortcut', (_e, args: { shortcut?: string }) => {
      const next = String(args?.shortcut || '').trim();
      const res = registerGlobalPtt(next, () => {
        overlay?.emit('amadeus://global-ptt', { pressed: true, mode: 'toggle' });
      });
      if (!res.ok) return false;
      sidecar?.updateConfig({ global_ptt_shortcut: next });
      return true;
    });
    ipcMain.handle('pick_folder_dialog', async (_e, args: { defaultPath?: string | null }) => {
      const win = overlay?.getWindow();
      const opts: Electron.OpenDialogOptions = {
        properties: ['openDirectory'],
        ...(args?.defaultPath && args.defaultPath.trim() ? { defaultPath: args.defaultPath.trim() } : {}),
      };
      const result = win ? await dialog.showOpenDialog(win, opts) : await dialog.showOpenDialog(opts);
      if (result.canceled || result.filePaths.length === 0) return null;
      return result.filePaths[0];
    });
    ipcMain.handle('list_desktop_sources', async () => {
      try {
        const sources = await desktopCapturer.getSources({
          types: ['screen', 'window'],
          thumbnailSize: { width: 320, height: 180 },
        });
        return sources
          .filter((s) => Boolean(s.name && s.name.trim()))
          .map((s) => ({
            id: s.id,
            name: s.name.trim(),
            kind: s.id.startsWith('screen:') ? ('screen' as const) : ('window' as const),
            thumbnailDataUrl: s.thumbnail.isEmpty() ? '' : s.thumbnail.toDataURL(),
          }))
          .sort((a, b) => (a.kind === b.kind ? 0 : a.kind === 'screen' ? -1 : 1));
      } catch (err) {
        logger.error('Vision', `list_desktop_sources failed: ${err instanceof Error ? err.message : String(err)}`);
        return [];
      }
    });
    ipcMain.handle('select_desktop_source', (_e, args: { sourceId?: string | null }) => {
      const id = typeof args?.sourceId === 'string' ? args.sourceId.trim() : '';
      pendingDisplaySource = id ? { id, expiresAt: Date.now() + 15_000 } : null;
      return Boolean(pendingDisplaySource);
    });

    trayCtrl = setupSystemTray(iconPath, overlay, sidecar, () => {
      overlay?.markQuitting();
      void cleanupAndExit();
    });

    const pttShortcut = cfg.global_ptt_shortcut || DEFAULT_PTT_SHORTCUT;
    registerGlobalPtt(pttShortcut, () => {
      overlay?.emit('amadeus://global-ptt', { pressed: true, mode: 'toggle' });
    });
    registerMascotToggleShortcut(() => {
      if (!overlay) return;
      overlay.setFloatingMode(!overlay.isFloatingMode());
    });

    overlay.createWindow(false);
    void sidecar.spawn(uiOrigin, (msg) => {
      logger.info('Sidecar', msg);
      overlay?.emit('amadeus://boot-progress', msg);
    });
  });
}
