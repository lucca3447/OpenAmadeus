/**
 * Transparent Electron desktop bridge with safe browser fallback.
 * Works identically in `npm run dev` / browser / Docker (no-op defaults)
 * and inside the Electron desktop shell via `window.amadeusDesktop`.
 */

export type CompanionSize = 'sm' | 'md' | 'lg';

export interface DesktopRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DesktopDisplaySource {
  id: string;
  name: string;
  kind: 'screen' | 'window';
  thumbnailDataUrl: string;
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

export type DesktopInvokeFn = <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
export type DesktopEventUnsubscribe = () => void;

interface ElectronDesktopBridge {
  platform?: string;
  invoke?: DesktopInvokeFn;
  onEvent?: (eventName: string, handler: (payload: unknown) => void) => DesktopEventUnsubscribe;
}

function getDesktopBridge(): ElectronDesktopBridge | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    amadeusDesktop?: ElectronDesktopBridge;
  };
  if (w.amadeusDesktop?.invoke) return w.amadeusDesktop;
  return null;
}

export function isDesktopApp(): boolean {
  return getDesktopBridge() !== null;
}

export function getDesktopPlatform(): string | null {
  return getDesktopBridge()?.platform ?? null;
}

export async function invokeDesktop<T = unknown>(
  cmd: string,
  args?: Record<string, unknown>
): Promise<T | null> {
  const bridge = getDesktopBridge();
  if (!bridge?.invoke) return null;
  try {
    return await bridge.invoke<T>(cmd, args);
  } catch (err) {
    console.warn(`[DesktopBridge] invoke('${cmd}') failed:`, err);
    return null;
  }
}

export function onDesktopEvent<T = unknown>(
  eventName: string,
  handler: (payload: T) => void
): DesktopEventUnsubscribe {
  const bridge = getDesktopBridge();
  if (!bridge?.onEvent) return () => {};
  return bridge.onEvent(eventName, (payload) => handler(payload as T));
}

export async function resolveDesktopBackendUrl(fallbackUrl: string): Promise<string> {
  const port = await invokeDesktop<number>('get_backend_port');
  if (typeof port === 'number' && port > 0 && port <= 65535) {
    return `http://127.0.0.1:${port}`;
  }
  return fallbackUrl;
}

export async function getCompanionMode(): Promise<boolean> {
  const res = await invokeDesktop<boolean>('get_floating_mode');
  return Boolean(res);
}

export async function setCompanionMode(enabled: boolean): Promise<boolean> {
  const res = await invokeDesktop<boolean>('set_floating_mode', { enabled });
  return Boolean(res);
}

export async function getCompanionSize(): Promise<CompanionSize> {
  const res = await invokeDesktop<CompanionSize>('get_floating_size');
  return res === 'sm' || res === 'lg' ? res : 'md';
}

export async function setCompanionSize(size: CompanionSize): Promise<CompanionSize> {
  const res = await invokeDesktop<CompanionSize>('set_floating_size', { size });
  return res === 'sm' || res === 'lg' ? res : 'md';
}

/** Workbench -> companion window state mirror (main validates the sender). */
export async function publishCompanionState(snapshot: unknown): Promise<void> {
  if (!isDesktopApp()) return;
  await invokeDesktop('companion_publish', { snapshot });
}

/** Companion window -> workbench command; resolves with the workbench reply. */
export async function sendCompanionCommand<T = unknown>(type: string, args: Record<string, unknown> = {}): Promise<T | null> {
  return await invokeDesktop<T>('companion_command', { type, args });
}

export async function replyCompanionCommand(id: string, result: unknown): Promise<void> {
  if (!isDesktopApp()) return;
  await invokeDesktop('companion_reply', { id, result });
}

export async function getClickThroughState(): Promise<boolean> {
  const res = await invokeDesktop<boolean>('get_click_through');
  return Boolean(res);
}

export async function hideDesktopWindow(): Promise<void> {
  if (!isDesktopApp()) return;
  await invokeDesktop('hide_window');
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
  if (!isDesktopApp()) return;
  await invokeDesktop('update_interactive_rects', { rects });
}

export async function setCloseToTrayPreference(enabled: boolean): Promise<void> {
  if (!isDesktopApp()) return;
  await invokeDesktop('set_close_to_tray', { enabled });
}

export async function setGlobalPttShortcut(shortcut: string): Promise<boolean> {
  const res = await invokeDesktop<boolean>('set_global_ptt_shortcut', { shortcut });
  return Boolean(res);
}

export async function pickFolderDialog(defaultPath?: string): Promise<string | null> {
  if (!isDesktopApp()) return null;
  return await invokeDesktop<string | null>('pick_folder_dialog', { defaultPath: defaultPath || null });
}

export async function listDesktopSources(): Promise<DesktopDisplaySource[]> {
  if (!isDesktopApp()) return [];
  const res = await invokeDesktop<DesktopDisplaySource[]>('list_desktop_sources');
  return Array.isArray(res) ? res : [];
}

export async function selectDesktopSource(sourceId: string | null): Promise<boolean> {
  if (!isDesktopApp()) return false;
  const res = await invokeDesktop<boolean>('select_desktop_source', { sourceId });
  return Boolean(res);
}
