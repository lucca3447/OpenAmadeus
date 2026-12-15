import { app, BrowserWindow, ipcMain, session, shell } from 'electron';
import path from 'node:path';
import { FileLogger } from './logger';
import {
  pickAvailablePort,
  resolveDataDir,
  resolveLogPath,
} from './sidecarConfig';
import { SidecarManager, type SidecarStatus } from './sidecarManager';
import { startProductionStaticServer, type StaticServerHandle } from './staticServer';

const DEV_URL = (process.env.AMADEUS_DEV_URL || '').trim().replace(/\/+$/, '');
const IS_DEV = Boolean(DEV_URL);
const REPO_ROOT = path.resolve(__dirname, '..');

let mainWindow: BrowserWindow | null = null;
let sidecar: SidecarManager | null = null;
let staticServer: StaticServerHandle | null = null;
let logger: FileLogger | null = null;
let isShuttingDown = false;
let shutdownPromise: Promise<void> | null = null;

function parseEnvPort(name: string, fallback: number): number {
  const raw = (process.env[name] || '').trim();
  const parsed = Number.parseInt(raw, 10);
  return Number.isInteger(parsed) && parsed > 0 && parsed <= 65535 ? parsed : fallback;
}

function broadcastSidecarStatus(status: SidecarStatus): void {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  try {
    mainWindow.webContents.send('amadeus:sidecar-status', status);
  } catch {
    // Window may be tearing down
  }
}

async function shutdownAll(reason: string): Promise<void> {
  if (shutdownPromise) return shutdownPromise;
  isShuttingDown = true;
  shutdownPromise = (async () => {
    logger?.info('electron', `Shutdown initiated (${reason}).`);
    try {
      await sidecar?.stop();
    } catch (err) {
      logger?.error('electron', `Error stopping sidecar: ${String(err)}`);
    }
    try {
      await staticServer?.close();
    } catch (err) {
      logger?.error('electron', `Error closing static server: ${String(err)}`);
    }
    logger?.info('electron', 'Electron desktop shell exited cleanly.');
    await logger?.close();
  })();
  return shutdownPromise;
}

function configureSessionPermissions(allowedOrigin: string): void {
  const allowedPermissions = new Set(['media', 'audioCapture', 'mediaKeySystem']);
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    try {
      const currentOrigin = new URL(webContents.getURL()).origin;
      if (currentOrigin === allowedOrigin && allowedPermissions.has(permission)) {
        callback(true);
        return;
      }
    } catch {
      // Malformed URL
    }
    callback(false);
  });

  session.defaultSession.setPermissionCheckHandler((_webContents, permission, requestingOrigin) => {
    return requestingOrigin === allowedOrigin && allowedPermissions.has(permission);
  });
}

function createMainWindow(params: {
  uiUrl: string;
  uiOrigin: string;
  backendUrl: string;
  dataDir: string;
  logPath: string;
}): BrowserWindow {
  const win = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 960,
    minHeight: 640,
    title: 'OpenAmadeus',
    backgroundColor: '#09090b',
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      additionalArguments: [
        `--amadeus-backend-url=${params.backendUrl}`,
        `--amadeus-data-dir=${params.dataDir}`,
        `--amadeus-log-path=${params.logPath}`,
      ],
    },
  });

  win.once('ready-to-show', () => {
    win.show();
  });

  win.webContents.setWindowOpenHandler(({ url }) => {
    try {
      const parsed = new URL(url);
      if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
        void shell.openExternal(url);
      }
    } catch {
      // Ignore invalid URLs
    }
    return { action: 'deny' };
  });

  win.webContents.on('will-navigate', (event, targetUrl) => {
    try {
      if (new URL(targetUrl).origin !== params.uiOrigin) {
        event.preventDefault();
        logger?.warn('electron', `Blocked external navigation to ${targetUrl}`);
      }
    } catch {
      event.preventDefault();
    }
  });

  win.webContents.on('console-message', (event) => {
    // Electron 35+ WebContentsConsoleMessageEventParams: level is 'info' | 'warning' | 'error' | 'debug'
    if (event.level === 'warning' || event.level === 'error') {
      const tag = event.level === 'error' ? 'ERROR' : 'WARN';
      const src = event.sourceId ? `${event.sourceId}:${event.lineNumber}` : 'renderer';
      logger?.write('renderer', tag, `${event.message} (${src})`);
    }
  });

  win.webContents.on('render-process-gone', (_event, details) => {
    logger?.error('electron', `Renderer process gone: reason=${details.reason}, exitCode=${details.exitCode}`);
  });

  win.on('closed', () => {
    if (mainWindow === win) {
      mainWindow = null;
    }
  });

  void win.loadURL(params.uiUrl);
  return win;
}

// Enforce single desktop instance so SQLite/ChromaDB/ports never collide
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  process.on('uncaughtException', (err) => {
    logger?.error('electron', `Uncaught exception: ${err.stack || err.message}`);
  });

  process.on('unhandledRejection', (reason) => {
    logger?.error('electron', `Unhandled rejection: ${String(reason)}`);
  });

  for (const sig of ['SIGINT', 'SIGTERM'] as const) {
    process.on(sig, () => {
      void shutdownAll(sig).finally(() => app.exit(0));
    });
  }

  app.on('before-quit', (event) => {
    if (isShuttingDown) return;
    event.preventDefault();
    void shutdownAll('before-quit').finally(() => {
      app.exit(0);
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });

  app.whenReady().then(async () => {
    const dataDir = resolveDataDir({
      isPackaged: app.isPackaged,
      userDataDir: app.getPath('userData'),
      repoRoot: REPO_ROOT,
    });
    const logPath = resolveLogPath(dataDir);

    logger = new FileLogger({
      logPath,
      mirrorToConsole: IS_DEV || process.env.AMADEUS_CONSOLE_LOG === '1',
    });

    logger.info(
      'electron',
      `Starting OpenAmadeus Electron shell (mode=${IS_DEV ? 'dev' : 'prod'}, packaged=${app.isPackaged}, dataDir=${dataDir}, logPath=${logPath})`,
    );

    let uiUrl: string;
    let uiOrigin: string;

    if (IS_DEV) {
      uiUrl = DEV_URL;
      uiOrigin = new URL(DEV_URL).origin;
    } else {
      const distDir = app.isPackaged
        ? path.join(app.getAppPath(), 'dist')
        : path.join(REPO_ROOT, 'dist');
      const preferredUiPort = parseEnvPort('AMADEUS_UI_PORT', 5174);
      staticServer = await startProductionStaticServer(distDir, preferredUiPort);
      uiOrigin = staticServer.origin;
      uiUrl = `${staticServer.origin}/`;
      logger.info('electron', `Production static UI server listening on ${uiOrigin}`);
    }

    const attachExisting = process.env.AMADEUS_ATTACH_BACKEND === '1';
    const preferredBackendPort = parseEnvPort('AMADEUS_BACKEND_PORT', 8000);
    const backendPort = attachExisting
      ? preferredBackendPort
      : await pickAvailablePort(preferredBackendPort, 8010, 8029, '127.0.0.1');
    const backendUrl = `http://127.0.0.1:${backendPort}`;

    configureSessionPermissions(uiOrigin);

    sidecar = new SidecarManager({
      isPackaged: app.isPackaged,
      resourcesPath: process.resourcesPath,
      repoRoot: REPO_ROOT,
      dataDir,
      logPath,
      backendPort,
      uiOrigin,
      logger,
      attachExisting,
      onStatusChange: (status) => broadcastSidecarStatus(status),
    });

    ipcMain.handle('amadeus:get-sidecar-status', () => sidecar?.getStatus() ?? null);

    mainWindow = createMainWindow({
      uiUrl,
      uiOrigin,
      backendUrl,
      dataDir,
      logPath,
    });

    // Launch sidecar in parallel with window render so UI opens immediately without blocking
    void sidecar.start();
  }).catch((err) => {
    logger?.error('electron', `Fatal startup error: ${err instanceof Error ? err.stack || err.message : String(err)}`);
    void shutdownAll('startup-error').finally(() => app.exit(1));
  });
}
