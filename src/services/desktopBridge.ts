/**
 * Transparent Tauri v2 desktop bridge with safe browser fallback.
 * Works identically in `npm run dev` / browser / Docker (no-op defaults)
 * and inside the native Windows Tauri v2 desktop shell.
 */

export interface DesktopRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DesktopRuntimeState {
  isDesktop: boolean;
  backendUrl: string;
  floatingMode: boolean;
  alwaysOnTop: boolean;
  clickThrough: boolean;
  closeToTray: boolean;
  globalPttShortcut: string;
}

export type TauriInvokeFn = <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
export type TauriListenFn = <T = unknown>(
  event: string,
  handler: (payload: { payload: T }) => void
) => Promise<() => void>;

interface TauriGlobalInternals {
  invoke?: TauriInvokeFn;
}

function getTauriInternals(): TauriGlobalInternals | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    __TAURI_INTERNALS__?: TauriGlobalInternals;
    __TAURI__?: { core?: { invoke?: TauriInvokeFn } };
  };
  if (w.__TAURI_INTERNALS__?.invoke) return w.__TAURI_INTERNALS__;
  if (w.__TAURI__?.core?.invoke) return { invoke: w.__TAURI__.core.invoke };
  return null;
}

export function isTauriDesktop(): boolean {
  return getTauriInternals() !== null;
}

export async function invokeDesktop<T = unknown>(
  cmd: string,
  args?: Record<string, unknown>
): Promise<T | null> {
  const internals = getTauriInternals();
  if (!internals?.invoke) return null;
  try {
    return await internals.invoke<T>(cmd, args);
  } catch (err) {
    console.warn(`[DesktopBridge] invoke('${cmd}') failed:`, err);
    return null;
  }
}

export async function resolveDesktopBackendUrl(fallbackUrl: string): Promise<string> {
  const port = await invokeDesktop<number>('get_backend_port');
  if (typeof port === 'number' && port > 0 && port <= 65535) {
    return `http://127.0.0.1:${port}`;
  }
  return fallbackUrl;
}

export async function setFloatingMascotMode(enabled: boolean): Promise<boolean> {
  const res = await invokeDesktop<boolean>('set_floating_mode', { enabled });
  return Boolean(res);
}

export async function setAlwaysOnTop(enabled: boolean): Promise<boolean> {
  const res = await invokeDesktop<boolean>('set_always_on_top', { enabled });
  return Boolean(res);
}

export async function setClickThrough(enabled: boolean): Promise<boolean> {
  const res = await invokeDesktop<boolean>('set_click_through', { enabled });
  return Boolean(res);
}

export async function updateInteractiveRects(rects: DesktopRect[]): Promise<void> {
  if (!isTauriDesktop()) return;
  await invokeDesktop('update_interactive_rects', { rects });
}

export async function setCloseToTrayPreference(enabled: boolean): Promise<void> {
  if (!isTauriDesktop()) return;
  await invokeDesktop('set_close_to_tray', { enabled });
}

export async function setGlobalPttShortcut(shortcut: string): Promise<boolean> {
  const res = await invokeDesktop<boolean>('set_global_ptt_shortcut', { shortcut });
  return Boolean(res);
}

export async function pickFolderDialog(defaultPath?: string): Promise<string | null> {
  if (!isTauriDesktop()) return null;
  return await invokeDesktop<string | null>('pick_folder_dialog', { defaultPath: defaultPath || null });
}
