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
  private companionWindow: BrowserWindow | null = null;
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

  public getCompanionWindow(): BrowserWindow | null {
    return this.companionWindow && !this.companionWindow.isDestroyed() ? this.companionWindow : null;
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
    const comp = this.getCompanionWindow();
    if (comp) {
      comp.removeAllListeners('close');
      comp.close();
    }
  }

  public emit(channel: string, payload: unknown): void {
    const win = this.getWindow();
    if (win) {
      win.webContents.send(channel, payload);
    }
  }

  public emitToCompanion(channel: string, payload: unknown): void {
    const comp = this.getCompanionWindow();
    if (comp) {
      comp.webContents.send(channel, payload);
    }
  }

  private attachCommonWebContentsHandlers(win: BrowserWindow, label: string): void {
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

    win.webContents.on('did-fail-load', (_event, code, desc, validatedUrl) => {
      this.hooks.onLog?.('ERROR', label, `did-fail-load (${code}): ${desc} -> ${validatedUrl}`);
    });
    win.webContents.on('render-process-gone', (_event, details) => {
      this.hooks.onLog?.('ERROR', label, `render-process-gone: ${details.reason} (exit=${details.exitCode})`);
    });
    win.webContents.on('console-message', (details) => {
      if (details.level === 'error') {
        this.hooks.onLog?.('ERROR', `${label}:Renderer`, `${details.message} (${details.sourceId}:${details.lineNumber})`);
      } else if (details.level === 'warning') {
        this.hooks.onLog?.('WARN', `${label}:Renderer`, `${details.message} (${details.sourceId}:${details.lineNumber})`);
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
  }

  public createWindow(floating = false): BrowserWindow {
    const existing = this.getWindow();
    if (existing) {
      if (floating) this.setFloatingMode(true);
      return existing;
    }

    const win = new BrowserWindow({
      title: 'OpenAmadeus Companion',
      width: 1280,
      height: 800,
      center: true,
      minWidth: 420,
      minHeight: 520,
      resizable: true,
      frame: true,
      transparent: false,
      hasShadow: true,
      alwaysOnTop: this.alwaysOnTop,
      backgroundColor: '#09090b',
      autoHideMenuBar: true,
      icon: this.hooks.iconPath,
      show: false,
      webPreferences: {
        preload: this.hooks.preloadPath,
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
        // Keep audio, VAD and SSE alive while hidden behind Companion mode
        backgroundThrottling: false,
      },
    });

    this.attachCommonWebContentsHandlers(win, 'Workbench');

    win.once('ready-to-show', () => {
      if (!win.isDestroyed() && !this.floatingMode) {
        win.show();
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
        const comp = this.getCompanionWindow();
        if (comp) {
          comp.removeAllListeners('close');
          comp.close();
        }
      }
    });

    void win.loadURL(this.hooks.uiOrigin);
    this.window = win;
    this.hooks.onStateChanged?.();

    if (floating) {
      this.setFloatingMode(true);
    }
    return win;
  }

  private ensureCompanionWindow(): BrowserWindow {
    const existing = this.getCompanionWindow();
    if (existing) return existing;

    const prefs = this.hooks.getFloatingPrefs();
    this.floatingSize = normalizeFloatingSize(prefs.size);
    const workAreas = screen.getAllDisplays().map((d) => d.workArea);
    const bounds = resolveFloatingBounds(prefs.x, prefs.y, this.floatingSize, workAreas);

    const comp = new BrowserWindow({
      title: 'OpenAmadeus Companion',
      width: bounds.width,
      height: bounds.height,
      x: bounds.x,
      y: bounds.y,
      minWidth: 240,
      minHeight: 340,
      resizable: false,
      frame: false,
      transparent: true,
      hasShadow: false,
      alwaysOnTop: true,
      backgroundColor: '#00000000',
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

    comp.setAlwaysOnTop(true, 'screen-saver');
    this.attachCommonWebContentsHandlers(comp, 'Companion');

    comp.on('moved', () => {
      if (this.moveSaveTimer) clearTimeout(this.moveSaveTimer);
      this.moveSaveTimer = setTimeout(() => {
        if (!comp.isDestroyed()) {
          const b = comp.getBounds();
          this.hooks.saveFloatingPrefs({ x: b.x, y: b.y });
        }
      }, 300);
    });

    comp.once('ready-to-show', () => {
      if (!comp.isDestroyed() && this.floatingMode) {
        comp.show();
      }
    });

    // Closing the companion window returns to workbench rather than exiting
    comp.on('close', (event) => {
      if (!this.quitting) {
        event.preventDefault();
        this.setFloatingMode(false);
      }
    });

    comp.on('closed', () => {
      if (this.companionWindow === comp) {
        this.companionWindow = null;
        this.stopWatchdog();
      }
    });

    void comp.loadURL(`${this.hooks.uiOrigin}/?floating=1`);
    this.companionWindow = comp;
    return comp;
  }

  public showAndFocus(): void {
    const active = this.floatingMode ? this.ensureCompanionWindow() : this.getWindow();
    if (!active) {
      this.createWindow(this.floatingMode);
      return;
    }
    if (active.isMinimized()) active.restore();
    active.show();
    active.focus();
  }

  public hide(): void {
    this.getWindow()?.hide();
    this.getCompanionWindow()?.hide();
  }

  public setFloatingMode(enabled: boolean): boolean {
    const workbench = this.getWindow() ?? this.createWindow(false);
    this.floatingMode = enabled;

    if (enabled) {
      const comp = this.ensureCompanionWindow();
      this.alwaysOnTop = true;
      comp.setAlwaysOnTop(true, 'screen-saver');
      workbench.hide();
      if (!comp.webContents.isLoading()) {
        comp.show();
      }
      this.emit('amadeus://floating-mode', true);
      this.emitToCompanion('amadeus://floating-mode', true);
    } else {
      this.setClickThrough(false);
      this.alwaysOnTop = false;
      this.getCompanionWindow()?.hide();
      if (workbench.isMinimized()) workbench.restore();
      workbench.show();
      workbench.focus();
      this.emit('amadeus://floating-mode', false);
      this.emitToCompanion('amadeus://floating-mode', false);
    }

    this.hooks.onStateChanged?.();
    return true;
  }

  public setFloatingSize(nextSize: FloatingSize): FloatingSize {
    const normalized = normalizeFloatingSize(nextSize);
    this.floatingSize = normalized;
    this.hooks.saveFloatingPrefs({ size: normalized });

    const comp = this.getCompanionWindow();
    if (comp) {
      const prev = comp.getBounds();
      const target = FLOATING_SIZE_PRESETS[normalized];
      const anchorX = prev.x + prev.width - target.width;
      const anchorY = prev.y + prev.height - target.height;
      const workAreas = screen.getAllDisplays().map((d) => d.workArea);
      const nextBounds = resolveFloatingBounds(anchorX, anchorY, normalized, workAreas);
      comp.setBounds(nextBounds);
      this.hooks.saveFloatingPrefs({ x: nextBounds.x, y: nextBounds.y });
    }
    this.emitToCompanion('amadeus://floating-size', normalized);
    return normalized;
  }

  public setAlwaysOnTop(enabled: boolean): boolean {
    this.alwaysOnTop = enabled;
    const target = this.floatingMode ? this.getCompanionWindow() : this.getWindow();
    if (!target) return false;
    target.setAlwaysOnTop(enabled, enabled ? 'screen-saver' : 'normal');
    this.hooks.onStateChanged?.();
    return true;
  }

  public updateInteractiveRects(rects: InteractiveRect[]): void {
    this.interactiveRects = Array.isArray(rects) ? rects : [];
  }

  public setClickThrough(enabled: boolean): boolean {
    this.clickThrough = enabled;
    const comp = this.getCompanionWindow();
    if (!comp) return false;

    if (!enabled) {
      this.stopWatchdog();
      comp.setIgnoreMouseEvents(false);
      this.lastIgnoring = false;
      this.emitToCompanion('amadeus://click-through', false);
      this.hooks.onStateChanged?.();
      return true;
    }

    comp.setIgnoreMouseEvents(true, { forward: true });
    this.lastIgnoring = true;
    this.startWatchdog();
    this.emitToCompanion('amadeus://click-through', true);
    this.hooks.onStateChanged?.();
    return true;
  }

  private startWatchdog(): void {
    if (this.watchdogTimer) return;
    this.watchdogTimer = setInterval(() => {
      const comp = this.getCompanionWindow();
      if (!comp || !this.clickThrough) {
        this.stopWatchdog();
        return;
      }
      const cursor = screen.getCursorScreenPoint();
      const bounds = comp.getContentBounds();
      const relX = cursor.x - bounds.x;
      const relY = cursor.y - bounds.y;
      const inside = this.interactiveRects.some(
        (r) => relX >= r.x && relX <= r.x + r.width && relY >= r.y && relY <= r.y + r.height
      );
      const shouldIgnore = !inside;
      if (shouldIgnore !== this.lastIgnoring) {
        comp.setIgnoreMouseEvents(shouldIgnore, { forward: true });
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
