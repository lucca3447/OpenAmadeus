import { BrowserWindow, screen, shell } from 'electron';
import {
  FLOATING_SIZE_PRESETS,
  FloatingSize,
  normalizeFloatingSize,
  resolveFloatingBounds,
} from './sidecarHelpers.js';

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
  getFloatingPrefs: () => { size: FloatingSize; x: number | null; y: number | null };
  saveFloatingPrefs: (patch: { size?: FloatingSize; x?: number | null; y?: number | null }) => void;
  onLog?: (level: 'INFO' | 'WARN' | 'ERROR', source: string, message: string) => void;
  onStateChanged?: () => void;
}

export class OverlayController {
  private window: BrowserWindow | null = null;
  private floatingMode = false;
  private floatingSize: FloatingSize = 'md';
  private alwaysOnTop = false;
  private clickThrough = false;
  private interactiveRects: InteractiveRect[] = [];
  private watchdogTimer: ReturnType<typeof setInterval> | null = null;
  private moveSaveTimer: ReturnType<typeof setTimeout> | null = null;
  private lastIgnoring = false;
  private quitting = false;
  private readonly hooks: OverlayWindowHooks;

  constructor(hooks: OverlayWindowHooks) {
    this.hooks = hooks;
    this.floatingSize = normalizeFloatingSize(hooks.getFloatingPrefs().size);
  }

  public getWindow(): BrowserWindow | null {
    return this.window && !this.window.isDestroyed() ? this.window : null;
  }

  public isFloatingMode(): boolean {
    return this.floatingMode;
  }

  public getFloatingSize(): FloatingSize {
    return this.floatingSize;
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

    const prefs = this.hooks.getFloatingPrefs();
    this.floatingSize = normalizeFloatingSize(prefs.size);
    const workAreas = screen.getAllDisplays().map((d) => d.workArea);
    const floatingBounds = resolveFloatingBounds(prefs.x, prefs.y, this.floatingSize, workAreas);

    const win = new BrowserWindow({
      title: 'OpenAmadeus Companion',
      width: floating ? floatingBounds.width : 1280,
      height: floating ? floatingBounds.height : 800,
      ...(floating ? { x: floatingBounds.x, y: floatingBounds.y } : { center: true }),
      minWidth: floating ? 240 : 420,
      minHeight: floating ? 340 : 520,
      resizable: !floating,
      frame: !floating,
      transparent: floating,
      hasShadow: !floating,
      alwaysOnTop: this.alwaysOnTop,
      backgroundColor: floating ? '#00000000' : '#09090b',
      autoHideMenuBar: true,
      icon: this.hooks.iconPath,
      show: false,
      webPreferences: {
        preload: this.hooks.preloadPath,
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
      },
    });

    if (floating && this.alwaysOnTop) {
      win.setAlwaysOnTop(true, 'screen-saver');
    }

    if (floating) {
      win.on('moved', () => {
        if (this.moveSaveTimer) clearTimeout(this.moveSaveTimer);
        this.moveSaveTimer = setTimeout(() => {
          if (!win.isDestroyed()) {
            const b = win.getBounds();
            this.hooks.saveFloatingPrefs({ x: b.x, y: b.y });
          }
        }, 300);
      });
    }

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
      this.hooks.onLog?.('ERROR', 'Overlay', `did-fail-load (${code}): ${desc} -> ${validatedUrl}`);
    });
    win.webContents.on('render-process-gone', (_event, details) => {
      this.hooks.onLog?.('ERROR', 'Overlay', `render-process-gone: ${details.reason} (exit=${details.exitCode})`);
    });
    win.webContents.on('console-message', (details) => {
      if (details.level === 'error') {
        this.hooks.onLog?.('ERROR', 'Renderer', `${details.message} (${details.sourceId}:${details.lineNumber})`);
      } else if (details.level === 'warning') {
        this.hooks.onLog?.('WARN', 'Renderer', `${details.message} (${details.sourceId}:${details.lineNumber})`);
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

  public setFloatingSize(nextSize: FloatingSize): FloatingSize {
    const normalized = normalizeFloatingSize(nextSize);
    this.floatingSize = normalized;
    this.hooks.saveFloatingPrefs({ size: normalized });

    const win = this.getWindow();
    if (win && this.floatingMode) {
      const prev = win.getBounds();
      const target = FLOATING_SIZE_PRESETS[normalized];
      const anchorX = prev.x + prev.width - target.width;
      const anchorY = prev.y + prev.height - target.height;
      const workAreas = screen.getAllDisplays().map((d) => d.workArea);
      const nextBounds = resolveFloatingBounds(anchorX, anchorY, normalized, workAreas);
      win.setBounds(nextBounds);
      this.hooks.saveFloatingPrefs({ x: nextBounds.x, y: nextBounds.y });
    }
    this.emit('amadeus://floating-size', normalized);
    return normalized;
  }

  public setAlwaysOnTop(enabled: boolean): boolean {
    this.alwaysOnTop = enabled;
    const win = this.getWindow();
    if (!win) return false;
    win.setAlwaysOnTop(enabled, enabled ? 'screen-saver' : 'normal');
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
      this.emit('amadeus://click-through', false);
      this.hooks.onStateChanged?.();
      return true;
    }

    win.setIgnoreMouseEvents(true, { forward: true });
    this.lastIgnoring = true;
    this.startWatchdog();
    this.emit('amadeus://click-through', true);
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
