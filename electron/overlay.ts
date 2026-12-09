import { BrowserWindow, screen, shell } from 'electron';

export interface InteractiveRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface OverlayWindowHooks {
  preloadPath: string;
  iconPath?: string;
  uiOrigin: string;
  shouldCloseToTray: () => boolean;
  onStateChanged?: () => void;
}

export class OverlayController {
  private window: BrowserWindow | null = null;
  private floatingMode = false;
  private alwaysOnTop = false;
  private clickThrough = false;
  private interactiveRects: InteractiveRect[] = [];
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private lastIgnoring = false;
  private quitting = false;
  private readonly hooks: OverlayWindowHooks;

  constructor(hooks: OverlayWindowHooks) {
    this.hooks = hooks;
  }

  public getWindow(): BrowserWindow | null {
    return this.window && !this.window.isDestroyed() ? this.window : null;
  }

  public isFloatingMode(): boolean {
    return this.floatingMode;
  }

  public isAlwaysOnTop(): boolean {
    return this.alwaysOnTop;
  }

  public isClickThrough(): boolean {
    return this.clickThrough;
  }

  public markQuitting(): void {
    this.quitting = true;
    this.stopWatchdog();
  }

  public emit(channel: string, payload: unknown): void {
    const win = this.getWindow();
    if (win) {
      win.webContents.send(channel, payload);
    }
  }

  public createWindow(floating = this.floatingMode): BrowserWindow {
    this.stopWatchdog();
    this.floatingMode = floating;
    this.alwaysOnTop = floating ? true : this.alwaysOnTop;
    if (!floating) {
      this.clickThrough = false;
    }

    const win = new BrowserWindow({
      title: 'OpenAmadeus Companion',
      width: floating ? 420 : 1280,
      height: floating ? 620 : 800,
      minWidth: floating ? 320 : 420,
      minHeight: floating ? 420 : 520,
      resizable: true,
      frame: !floating,
      transparent: floating,
      hasShadow: !floating,
      alwaysOnTop: this.alwaysOnTop,
      backgroundColor: floating ? '#00000000' : '#09090b',
      autoHideMenuBar: true,
      icon: this.hooks.iconPath,
      center: true,
      show: false,
      webPreferences: {
        preload: this.hooks.preloadPath,
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
      },
    });

    win.webContents.setWindowOpenHandler(({ url }) => {
      try {
        const parsed = new URL(url);
        if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
          void shell.openExternal(url);
        }
      } catch {
        // ignore invalid URL
      }
      return { action: 'deny' };
    });

    win.webContents.on('will-navigate', (event, targetUrl) => {
      if (!targetUrl.startsWith(this.hooks.uiOrigin)) {
        event.preventDefault();
      }
    });

    win.once('ready-to-show', () => {
      if (!win.isDestroyed()) {
        win.show();
      }
    });

    win.webContents.on('did-fail-load', (_event, code, desc, validatedUrl) => {
      console.error(`[Electron] did-fail-load (${code}): ${desc} -> ${validatedUrl}`);
    });
    win.webContents.on('render-process-gone', (_event, details) => {
      console.error('[Electron] render-process-gone:', details.reason, details.exitCode);
    });
    win.webContents.on('console-message', (details) => {
      if (details.level === 'error' || details.level === 'warning') {
        console.error(`[Renderer ${details.level}] ${details.message} (${details.sourceId}:${details.lineNumber})`);
      }
    });
    win.webContents.on('before-input-event', (event, input) => {
      if (
        input.type === 'keyDown' &&
        (input.key === 'F12' || (input.control && input.shift && input.key.toLowerCase() === 'i'))
      ) {
        win.webContents.toggleDevTools();
        event.preventDefault();
      }
    });

    win.on('close', (event) => {
      if (!this.quitting && this.hooks.shouldCloseToTray()) {
        event.preventDefault();
        win.hide();
      }
    });

    win.on('closed', () => {
      if (this.window === win) {
        this.window = null;
        this.stopWatchdog();
      }
    });

    const targetUrl = floating ? `${this.hooks.uiOrigin}/?floating=1` : this.hooks.uiOrigin;
    void win.loadURL(targetUrl);

    this.window = win;
    this.hooks.onStateChanged?.();
    return win;
  }

  public showAndFocus(): void {
    const win = this.getWindow();
    if (!win) {
      this.createWindow(this.floatingMode);
      return;
    }
    if (win.isMinimized()) win.restore();
    win.show();
    win.focus();
  }

  public hide(): void {
    this.getWindow()?.hide();
  }

  public setFloatingMode(enabled: boolean): boolean {
    if (enabled === this.floatingMode && this.getWindow()) {
      return true;
    }
    const prev = this.getWindow();
    this.floatingMode = enabled;
    this.alwaysOnTop = enabled;
    if (!enabled) {
      this.clickThrough = false;
    }

    const nextWin = this.createWindow(enabled);
    if (prev && !prev.isDestroyed()) {
      prev.removeAllListeners('close');
      prev.close();
    }
    nextWin.webContents.once('did-finish-load', () => {
      this.emit('amadeus://floating-mode', enabled);
    });
    return true;
  }

  public setAlwaysOnTop(enabled: boolean): boolean {
    this.alwaysOnTop = enabled;
    const win = this.getWindow();
    if (!win) return false;
    win.setAlwaysOnTop(enabled);
    this.hooks.onStateChanged?.();
    return true;
  }

  public updateInteractiveRects(rects: InteractiveRect[]): void {
    this.interactiveRects = Array.isArray(rects) ? rects : [];
  }

  public setClickThrough(enabled: boolean): boolean {
    this.clickThrough = enabled;
    const win = this.getWindow();
    if (!win) return false;

    if (!enabled) {
      this.stopWatchdog();
      win.setIgnoreMouseEvents(false);
      this.lastIgnoring = false;
      this.hooks.onStateChanged?.();
      return true;
    }

    win.setIgnoreMouseEvents(true, { forward: true });
    this.lastIgnoring = true;
    this.startWatchdog();
    this.hooks.onStateChanged?.();
    return true;
  }

  private startWatchdog(): void {
    if (this.watchdogTimer) return;
    this.watchdogTimer = setInterval(() => {
      const win = this.getWindow();
      if (!win || !this.clickThrough) {
        this.stopWatchdog();
        return;
      }
      const cursor = screen.getCursorScreenPoint();
      const bounds = win.getContentBounds();
      const relX = cursor.x - bounds.x;
      const relY = cursor.y - bounds.y;
      const inside = this.interactiveRects.some(
        (r) => relX >= r.x && relX <= r.x + r.width && relY >= r.y && relY <= r.y + r.height
      );
      const shouldIgnore = !inside;
      if (shouldIgnore !== this.lastIgnoring) {
        win.setIgnoreMouseEvents(shouldIgnore, { forward: true });
        this.lastIgnoring = shouldIgnore;
      }
    }, 40);
  }

  private stopWatchdog(): void {
    if (this.watchdogTimer) {
      clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }
}
