import {
  app,
  BrowserWindow,
  desktopCapturer,
  globalShortcut,
  ipcMain,
  Menu,
  nativeImage,
  screen,
  session,
  shell,
  Tray,
  type NativeImage,
  type Rectangle,
  type WebContents,
} from 'electron';
import path from 'node:path';
import { FileLogger, LogBatcher } from './logger';
import {
  normalizeOrigin,
  pickAvailablePort,
  resolveDataDir,
  resolveLogPath,
} from './sidecarConfig';
import { SidecarManager, type SidecarStatus } from './sidecarManager';
import { startProductionStaticServer, type StaticServerHandle } from './staticServer';
import { createTrayIconPngBuffer } from './trayIcon';
import { checkForUpdates, isSafeReleaseUrl, type DesktopUpdateInfo } from './updateChecker';

const DEV_URL = (process.env.AMADEUS_DEV_URL || '').trim().replace(/\/+$/, '');
const IS_DEV = Boolean(DEV_URL);
const REPO_ROOT = path.resolve(__dirname, '..');

const COMPANION_SHORTCUT = 'CommandOrControl+Shift+M';
const DEFAULT_PTT_SHORTCUT = 'CommandOrControl+Shift+Space';
const PTT_DEBOUNCE_MS = 250;
const CAPTURE_PICKER_TIMEOUT_MS = 60_000;

interface RuntimeContext {
  uiUrl: string;
  uiOrigin: string;
  backendUrl: string;
  dataDir: string;
  logPath: string;
  appVersion: string;
  icon: NativeImage;
}

let runtimeCtx: RuntimeContext | null = null;
let mainWindow: BrowserWindow | null = null;
let companionWindow: BrowserWindow | null = null;
let tray: Tray | null = null;
let sidecar: SidecarManager | null = null;
let staticServer: StaticServerHandle | null = null;
let logger: FileLogger | null = null;
let isQuitting = false;
let isShuttingDown = false;
let shutdownPromise: Promise<void> | null = null;

// Live log streaming (active only while SystemTab subscribes)
let logSubscriberContents: WebContents | null = null;
let logUnsubscribeLogger: (() => void) | null = null;
let logBatcher: LogBatcher | null = null;

// Global PTT shortcut state
let registeredPttAccelerator: string | null = null;
let pttEnabled = true;
let lastPttTriggerAt = 0;

// Pending screen/window capture picker request
let pendingCapture: {
  requestId: string;
  resolve: (sourceId: string | null) => void;
  timer: NodeJS.Timeout;
} | null = null;
let captureRequestSeq = 1;

// Floating Companion state
let companionModeActive = false;
let savedCompanionBounds: Rectangle | null = null;
let lastCompanionState: unknown = null;
let companionDragState: {
  cursorX: number;
  cursorY: number;
  bounds: Rectangle;
} | null = null;

// Lightweight update notifier state
let latestUpdateInfo: DesktopUpdateInfo | null = null;
let updateCheckTimer: NodeJS.Timeout | null = null;

function parseEnvPort(name: string, fallback: number): number {
  const raw = (process.env[name] || '').trim();
  const parsed = Number.parseInt(raw, 10);
  return Number.isInteger(parsed) && parsed > 0 && parsed <= 65535 ? parsed : fallback;
}

function safeSend(win: BrowserWindow | null, channel: string, ...args: unknown[]): void {
  if (!win || win.isDestroyed()) return;
  try {
    win.webContents.send(channel, ...args);
  } catch {
    // Window may be tearing down
  }
}

function broadcastSidecarStatus(status: SidecarStatus): void {
  safeSend(mainWindow, 'amadeus:sidecar-status', status);
}

function stopLogStreaming(): void {
  logUnsubscribeLogger?.();
  logUnsubscribeLogger = null;
  logBatcher?.dispose();
  logBatcher = null;
  logSubscriberContents = null;
}

function cancelPendingCapture(): void {
  if (!pendingCapture) return;
  const active = pendingCapture;
  pendingCapture = null;
  clearTimeout(active.timer);
  active.resolve(null);
}

async function openLogFile(): Promise<boolean> {
  const targetPath = runtimeCtx?.logPath || logger?.logPath;
  if (!targetPath) return false;
  try {
    const errMsg = await shell.openPath(targetPath);
    if (errMsg) {
      logger?.warn('electron', `Failed to open app.log (${targetPath}): ${errMsg}`);
      return false;
    }
    return true;
  } catch (err) {
    logger?.warn('electron', `Failed to open app.log: ${String(err)}`);
    return false;
  }
}

function getActiveWindow(): BrowserWindow | null {
  if (companionModeActive && companionWindow && !companionWindow.isDestroyed()) {
    return companionWindow;
  }
  return mainWindow && !mainWindow.isDestroyed() ? mainWindow : null;
}

function showActiveWindow(): void {
  const win = getActiveWindow();
  if (!win) return;
  if (win.isMinimized()) win.restore();
  if (win === companionWindow) {
    win.showInactive();
  } else {
    win.show();
    win.focus();
  }
  rebuildTrayMenu();
}

function toggleActiveWindowVisibility(): void {
  const win = getActiveWindow();
  if (!win) return;
  if (win.isVisible() && !win.isMinimized()) {
    win.hide();
  } else {
    if (win.isMinimized()) win.restore();
    if (win === companionWindow) {
      win.showInactive();
    } else {
      win.show();
      win.focus();
    }
  }
  rebuildTrayMenu();
}

function rebuildTrayMenu(): void {
  if (!tray || tray.isDestroyed()) return;
  const activeWin = getActiveWindow();
  const isVisible = Boolean(activeWin && activeWin.isVisible() && !activeWin.isMinimized());
  const menu = Menu.buildFromTemplate([
    {
      label: isVisible ? 'Ocultar OpenAmadeus' : 'Abrir OpenAmadeus',
      click: () => toggleActiveWindowVisibility(),
    },
    {
      label: 'Modo Companion (Ctrl+Shift+M)',
      type: 'checkbox',
      checked: companionModeActive,
      click: () => {
        setCompanionMode(!companionModeActive);
      },
    },
    { type: 'separator' },
    {
      label: 'Abrir app.log',
      click: () => {
        void openLogFile();
      },
    },
    { type: 'separator' },
    {
      label: 'Sair',
      click: () => {
        isQuitting = true;
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
}

function createSystemTray(icon: NativeImage): Tray {
  const t = new Tray(icon);
  t.setToolTip('OpenAmadeus');
  t.on('click', () => toggleActiveWindowVisibility());
  tray = t;
  rebuildTrayMenu();
  return t;
}

function buildCompanionUrl(baseUiUrl: string): string {
  const parsed = new URL(baseUiUrl);
  parsed.searchParams.set('mode', 'companion');
  return parsed.toString();
}

function ensureCompanionWindow(): BrowserWindow | null {
  if (companionWindow && !companionWindow.isDestroyed()) {
    return companionWindow;
  }
  if (!runtimeCtx) return null;

  const { workArea } = screen.getPrimaryDisplay();
  const minWidth = 340;
  const minHeight = 460;
  const maxWidth = 780;
  const maxHeight = 980;
  const defaultWidth = Math.min(440, Math.max(minWidth, Math.round(workArea.width * 0.28)));
  const defaultHeight = Math.min(640, Math.max(minHeight, Math.round(workArea.height * 0.72)));
  const rawBounds = savedCompanionBounds ?? {
    width: defaultWidth,
    height: defaultHeight,
    x: Math.max(workArea.x + 16, workArea.x + workArea.width - defaultWidth - 24),
    y: Math.max(workArea.y + 16, workArea.y + workArea.height - defaultHeight - 24),
  };
  const clampedWidth = Math.min(maxWidth, Math.min(workArea.width - 16, Math.max(minWidth, rawBounds.width)));
  const clampedHeight = Math.min(maxHeight, Math.min(workArea.height - 16, Math.max(minHeight, rawBounds.height)));
  const bounds = {
    width: clampedWidth,
    height: clampedHeight,
    x: Math.min(Math.max(workArea.x + 8, rawBounds.x), workArea.x + workArea.width - clampedWidth - 8),
    y: Math.min(Math.max(workArea.y + 8, rawBounds.y), workArea.y + workArea.height - clampedHeight - 8),
  };

  const win = new BrowserWindow({
    ...bounds,
    minWidth,
    minHeight,
    maxWidth,
    maxHeight,
    title: 'OpenAmadeus Companion',
    icon: runtimeCtx.icon,
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    focusable: false,
    hasShadow: false,
    resizable: true,
    minimizable: false,
    maximizable: false,
    skipTaskbar: true,
    backgroundColor: '#00000000',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      allowRunningInsecureContent: false,
      webviewTag: false,
      navigateOnDragDrop: false,
      additionalArguments: [
        `--amadeus-backend-url=${runtimeCtx.backendUrl}`,
        `--amadeus-data-dir=${runtimeCtx.dataDir}`,
        `--amadeus-log-path=${runtimeCtx.logPath}`,
        `--amadeus-app-version=${runtimeCtx.appVersion}`,
      ],
    },
  });

  const rememberBounds = () => {
    if (!win.isDestroyed()) {
      savedCompanionBounds = win.getBounds();
    }
  };
  win.on('move', rememberBounds);
  win.on('resize', rememberBounds);
  win.on('show', rebuildTrayMenu);
  win.on('hide', () => {
    companionDragState = null;
    rebuildTrayMenu();
  });

  win.on('close', (event) => {
    if (!isQuitting && !isShuttingDown) {
      event.preventDefault();
      setCompanionMode(false);
    }
  });

  win.on('closed', () => {
    companionDragState = null;
    if (companionWindow === win) {
      companionWindow = null;
    }
  });

  win.webContents.on('did-finish-load', () => {
    if (lastCompanionState) {
      safeSend(win, 'amadeus:companion-state', lastCompanionState);
    }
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
    if (normalizeOrigin(targetUrl) !== runtimeCtx?.uiOrigin) {
      event.preventDefault();
    }
  });

  void win.loadURL(buildCompanionUrl(runtimeCtx.uiUrl));
  companionWindow = win;
  return win;
}

function setCompanionMode(active: boolean): boolean {
  if (companionModeActive === active) {
    if (active && companionWindow && !companionWindow.isDestroyed()) {
      companionWindow.setAlwaysOnTop(true, 'floating');
      companionWindow.showInactive();
    }
    return companionModeActive;
  }

  companionModeActive = active;
  if (active) {
    const cWin = ensureCompanionWindow();
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.hide();
    }
    if (cWin && !cWin.isDestroyed()) {
      cWin.setFocusable(false);
      cWin.setIgnoreMouseEvents(false);
      cWin.setAlwaysOnTop(true, 'floating');
      cWin.showInactive();
    }
    logger?.info('electron', 'Switched to Floating Companion Mode.');
  } else {
    companionDragState = null;
    lastCompanionState = null;
    if (companionWindow && !companionWindow.isDestroyed()) {
      companionWindow.setFocusable(false);
      savedCompanionBounds = companionWindow.getBounds();
      companionWindow.hide();
    }
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    }
    logger?.info('electron', 'Returned to OpenAmadeus Workbench.');
  }

  safeSend(mainWindow, 'amadeus:companion-mode-changed', companionModeActive);
  rebuildTrayMenu();
  return companionModeActive;
}

function configureGlobalPtt(config: { enabled: boolean; accelerator: string }): {
  ok: boolean;
  enabled: boolean;
  accelerator: string;
  error?: string | null;
} {
  const cleanAccel = (config.accelerator || DEFAULT_PTT_SHORTCUT).trim() || DEFAULT_PTT_SHORTCUT;

  if (registeredPttAccelerator) {
    try {
      globalShortcut.unregister(registeredPttAccelerator);
    } catch {
      // Ignore already-unregistered shortcut
    }
    registeredPttAccelerator = null;
  }

  pttEnabled = Boolean(config.enabled);
  if (!pttEnabled) {
    logger?.info('electron', 'Global Push-to-Talk shortcut disabled.');
    return { ok: true, enabled: false, accelerator: cleanAccel, error: null };
  }

  try {
    const ok = globalShortcut.register(cleanAccel, () => {
      const now = Date.now();
      if (now - lastPttTriggerAt < PTT_DEBOUNCE_MS) return;
      lastPttTriggerAt = now;
      safeSend(mainWindow, 'amadeus:global-ptt');
    });
    if (!ok) {
      const msg = `Shortcut "${cleanAccel}" could not be registered (already used by another app).`;
      logger?.warn('electron', msg);
      return { ok: false, enabled: false, accelerator: cleanAccel, error: msg };
    }
    registeredPttAccelerator = cleanAccel;
    logger?.info('electron', `Global Push-to-Talk registered on ${cleanAccel}.`);
    return { ok: true, enabled: true, accelerator: cleanAccel, error: null };
  } catch (err) {
    const msg = `Invalid Global PTT shortcut "${cleanAccel}": ${err instanceof Error ? err.message : String(err)}`;
    logger?.warn('electron', msg);
    return { ok: false, enabled: false, accelerator: cleanAccel, error: msg };
  }
}

async function shutdownAll(reason: string): Promise<void> {
  if (shutdownPromise) return shutdownPromise;
  isQuitting = true;
  isShuttingDown = true;
  shutdownPromise = (async () => {
    logger?.info('electron', `Shutdown initiated (${reason}).`);
    if (updateCheckTimer) {
      clearTimeout(updateCheckTimer);
      updateCheckTimer = null;
    }
    cancelPendingCapture();
    stopLogStreaming();
    try {
      globalShortcut.unregisterAll();
    } catch {
      // Ignore shortcut teardown errors
    }
    if (companionWindow && !companionWindow.isDestroyed()) {
      companionWindow.destroy();
      companionWindow = null;
    }
    if (tray && !tray.isDestroyed()) {
      tray.destroy();
      tray = null;
    }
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
  const allowedPermissions = new Set([
    'media',
    'audioCapture',
    'videoCapture',
    'display-capture',
    'mediaKeySystem',
    'clipboard-sanitized-write',
  ]);

  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    const reqOrigin = normalizeOrigin(details?.requestingUrl || webContents.getURL());
    if (reqOrigin === allowedOrigin && allowedPermissions.has(permission)) {
      callback(true);
      return;
    }
    logger?.warn(
      'electron',
      `Denied permission "${permission}" for origin "${reqOrigin ?? 'unknown'}" (expected "${allowedOrigin}").`,
    );
    callback(false);
  });

  session.defaultSession.setPermissionCheckHandler((_webContents, permission, requestingOrigin) => {
    return normalizeOrigin(requestingOrigin) === allowedOrigin && allowedPermissions.has(permission);
  });

  session.defaultSession.setDisplayMediaRequestHandler(async (request, callback) => {
    const reqOrigin = normalizeOrigin(request.securityOrigin || request.frame?.url);
    if (reqOrigin !== allowedOrigin) {
      logger?.warn('electron', `Blocked display media request from untrusted origin "${reqOrigin ?? 'unknown'}".`);
      callback({});
      return;
    }

    if (!mainWindow || mainWindow.isDestroyed()) {
      callback({});
      return;
    }

    try {
      const sources = await desktopCapturer.getSources({
        types: ['screen', 'window'],
        thumbnailSize: { width: 320, height: 180 },
        fetchWindowIcons: false,
      });

      if (sources.length === 0) {
        callback({});
        return;
      }

      cancelPendingCapture();
      const requestId = `cap_${captureRequestSeq++}_${Date.now()}`;
      const chosenId = await new Promise<string | null>((resolve) => {
        const timer = setTimeout(() => {
          if (pendingCapture?.requestId === requestId) {
            pendingCapture = null;
          }
          resolve(null);
        }, CAPTURE_PICKER_TIMEOUT_MS);

        pendingCapture = { requestId, resolve, timer };
        safeSend(mainWindow, 'amadeus:capture-sources-request', {
          requestId,
          sources: sources.map((s) => ({
            id: s.id,
            name: s.name,
            kind: s.id.startsWith('screen:') ? 'screen' : 'window',
            thumbnailDataUrl: s.thumbnail.toDataURL(),
          })),
        });
      });

      if (!chosenId) {
        callback({});
        return;
      }

      const chosen = sources.find((s) => s.id === chosenId);
      if (!chosen) {
        callback({});
        return;
      }

      callback({ video: chosen });
    } catch (err) {
      logger?.error('electron', `Display media capture failed: ${String(err)}`);
      callback({});
    }
  });
}

function createMainWindow(ctx: RuntimeContext): BrowserWindow {
  const win = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 960,
    minHeight: 640,
    title: 'OpenAmadeus',
    icon: ctx.icon,
    backgroundColor: '#09090b',
    autoHideMenuBar: true,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      allowRunningInsecureContent: false,
      webviewTag: false,
      navigateOnDragDrop: false,
      // Keep audio playback, lip-sync, Silero VAD and Global PTT responsive while hidden in Tray or Companion Mode
      backgroundThrottling: false,
      additionalArguments: [
        `--amadeus-backend-url=${ctx.backendUrl}`,
        `--amadeus-data-dir=${ctx.dataDir}`,
        `--amadeus-log-path=${ctx.logPath}`,
        `--amadeus-app-version=${ctx.appVersion}`,
      ],
    },
  });

  win.once('ready-to-show', () => {
    win.show();
    rebuildTrayMenu();
  });

  win.webContents.on('did-finish-load', () => {
    const currentStatus = sidecar?.getStatus();
    if (currentStatus) {
      safeSend(win, 'amadeus:sidecar-status', currentStatus);
    }
  });

  win.on('show', rebuildTrayMenu);
  win.on('hide', rebuildTrayMenu);
  win.on('minimize', rebuildTrayMenu);
  win.on('restore', rebuildTrayMenu);

  win.on('close', (event) => {
    if (!isQuitting && !isShuttingDown) {
      event.preventDefault();
      cancelPendingCapture();
      win.hide();
      rebuildTrayMenu();
    }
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
    if (normalizeOrigin(targetUrl) !== ctx.uiOrigin) {
      event.preventDefault();
      logger?.warn('electron', `Blocked external navigation to ${targetUrl}`);
    } else {
      cancelPendingCapture();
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
    cancelPendingCapture();
    logger?.error('electron', `Renderer process gone: reason=${details.reason}, exitCode=${details.exitCode}`);
  });

  win.on('closed', () => {
    cancelPendingCapture();
    if (mainWindow === win) {
      mainWindow = null;
    }
  });

  void win.loadURL(ctx.uiUrl);
  return win;
}

function registerIpcHandlers(): void {
  ipcMain.handle('amadeus:get-sidecar-status', () => sidecar?.getStatus() ?? null);

  ipcMain.handle('amadeus:open-log-file', () => openLogFile());

  ipcMain.handle('amadeus:logs-subscribe', (event) => {
    stopLogStreaming();
    if (!logger) return [];
    const sender = event.sender;
    logSubscriberContents = sender;
    logBatcher = new LogBatcher({
      flushMs: 120,
      maxBatchSize: 50,
      maxQueueSize: 800,
      onFlush: (batch) => {
        if (!logSubscriberContents || logSubscriberContents.isDestroyed()) {
          stopLogStreaming();
          return;
        }
        try {
          logSubscriberContents.send('amadeus:logs-batch', batch);
        } catch {
          stopLogStreaming();
        }
      },
    });
    logUnsubscribeLogger = logger.subscribe((entry) => {
      logBatcher?.push(entry);
    });
    sender.once('destroyed', () => {
      if (logSubscriberContents === sender) {
        stopLogStreaming();
      }
    });
    return logger.getEntries();
  });

  ipcMain.on('amadeus:logs-unsubscribe', (event) => {
    if (logSubscriberContents === event.sender) {
      stopLogStreaming();
    }
  });

  ipcMain.handle(
    'amadeus:configure-global-ptt',
    (_event, config: { enabled: boolean; accelerator: string }) => configureGlobalPtt(config),
  );

  ipcMain.on(
    'amadeus:capture-sources-response',
    (_event, payload: { requestId?: string; sourceId?: string | null }) => {
      if (!pendingCapture || payload?.requestId !== pendingCapture.requestId) return;
      const active = pendingCapture;
      pendingCapture = null;
      clearTimeout(active.timer);
      active.resolve(typeof payload.sourceId === 'string' ? payload.sourceId : null);
    },
  );

  ipcMain.handle('amadeus:toggle-companion-mode', () => setCompanionMode(!companionModeActive));
  ipcMain.handle('amadeus:set-companion-mode', (_event, active: boolean) =>
    setCompanionMode(Boolean(active)),
  );
  ipcMain.handle('amadeus:get-companion-mode', () => companionModeActive);
  ipcMain.handle('amadeus:get-companion-state', () => lastCompanionState);

  ipcMain.on('amadeus:companion-state', (_event, state: unknown) => {
    lastCompanionState = state;
    safeSend(companionWindow, 'amadeus:companion-state', state);
  });

  ipcMain.on('amadeus:companion-action', (_event, action: { type?: string }) => {
    if (action?.type === 'exit') {
      setCompanionMode(false);
      return;
    }
    safeSend(mainWindow, 'amadeus:companion-action', action);
  });

  ipcMain.on('amadeus:companion-ignore-mouse', (_event, ignore: boolean) => {
    if (!companionWindow || companionWindow.isDestroyed()) return;
    // Always pass { forward: true } so renderer still receives mousemove to re-enable clicks over opaque pixels
    companionWindow.setIgnoreMouseEvents(Boolean(ignore), { forward: true });
  });

  ipcMain.on('amadeus:companion-set-focusable', (_event, focusable: boolean) => {
    if (!companionWindow || companionWindow.isDestroyed()) return;
    const allow = Boolean(focusable);
    companionWindow.setFocusable(allow);
    if (allow) {
      companionWindow.focus();
    }
  });

  ipcMain.on('amadeus:companion-drag-start', () => {
    if (!companionWindow || companionWindow.isDestroyed()) return;
    const cursor = screen.getCursorScreenPoint();
    companionDragState = {
      cursorX: cursor.x,
      cursorY: cursor.y,
      bounds: companionWindow.getBounds(),
    };
  });

  ipcMain.on('amadeus:companion-drag-move', () => {
    if (!companionDragState || !companionWindow || companionWindow.isDestroyed()) return;
    const cursor = screen.getCursorScreenPoint();
    const dx = cursor.x - companionDragState.cursorX;
    const dy = cursor.y - companionDragState.cursorY;
    // Use setBounds with fixed width/height to avoid Windows fractional-DPI window shrinkage on setPosition
    companionWindow.setBounds({
      x: Math.round(companionDragState.bounds.x + dx),
      y: Math.round(companionDragState.bounds.y + dy),
      width: companionDragState.bounds.width,
      height: companionDragState.bounds.height,
    });
  });

  ipcMain.on('amadeus:companion-drag-end', () => {
    if (companionWindow && !companionWindow.isDestroyed()) {
      savedCompanionBounds = companionWindow.getBounds();
    }
    companionDragState = null;
  });

  ipcMain.handle('amadeus:get-update-info', () => latestUpdateInfo);
  ipcMain.handle('amadeus:open-release-url', async (_event, rawUrl: string) => {
    if (!isSafeReleaseUrl(rawUrl)) {
      logger?.warn('electron', `Blocked unsafe release URL: ${String(rawUrl)}`);
      return false;
    }
    try {
      await shell.openExternal(rawUrl);
      return true;
    } catch (err) {
      logger?.warn('electron', `Failed to open release URL: ${String(err)}`);
      return false;
    }
  });
}

// Enforce single desktop instance so SQLite/ChromaDB/ports never collide
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    showActiveWindow();
  });

  app.on('web-contents-created', (_event, contents) => {
    contents.on('will-attach-webview', (event) => {
      event.preventDefault();
    });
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
    isQuitting = true;
    event.preventDefault();
    void shutdownAll('before-quit').finally(() => {
      app.exit(0);
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin' && isQuitting) {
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

    const appVersion = app.getVersion();
    const icon = nativeImage.createFromBuffer(createTrayIconPngBuffer(64));
    runtimeCtx = {
      uiUrl,
      uiOrigin,
      backendUrl,
      dataDir,
      logPath,
      appVersion,
      icon,
    };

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

    registerIpcHandlers();
    createSystemTray(icon);

    mainWindow = createMainWindow(runtimeCtx);

    // Register global shortcuts: Floating Companion (Ctrl+Shift+M) + Global PTT
    const companionShortcutOk = globalShortcut.register(COMPANION_SHORTCUT, () => {
      setCompanionMode(!companionModeActive);
    });
    if (companionShortcutOk) {
      logger.info('electron', `Floating Companion shortcut registered on ${COMPANION_SHORTCUT}.`);
    } else {
      logger.warn('electron', `Could not register Floating Companion shortcut (${COMPANION_SHORTCUT}).`);
    }
    configureGlobalPtt({ enabled: pttEnabled, accelerator: DEFAULT_PTT_SHORTCUT });

    // Launch sidecar in parallel with window render so UI opens immediately without blocking
    void sidecar.start();

    // Non-blocking GitHub Releases update check (silent fallback when offline)
    if (process.env.AMADEUS_DISABLE_UPDATE_CHECK !== '1') {
      updateCheckTimer = setTimeout(() => {
        updateCheckTimer = null;
        void checkForUpdates({ currentVersion: appVersion }).then((info) => {
          latestUpdateInfo = info;
          if (info.available && info.latestVersion) {
            logger?.info('electron', `New OpenAmadeus release available: v${info.latestVersion} (${info.releaseUrl})`);
            safeSend(mainWindow, 'amadeus:update-available', info);
          }
        });
      }, 4_000);
    }
  }).catch((err) => {
    logger?.error('electron', `Fatal startup error: ${err instanceof Error ? err.stack || err.message : String(err)}`);
    void shutdownAll('startup-error').finally(() => app.exit(1));
  });
}
