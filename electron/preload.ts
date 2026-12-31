import { contextBridge, ipcRenderer } from 'electron';

export type SidecarState = 'starting' | 'ready' | 'error' | 'stopped';
export type SidecarStage = 'launching' | 'waiting_health' | 'ready' | 'error' | 'stopped';

export interface AmadeusSidecarStatus {
  state: SidecarState;
  stage?: SidecarStage;
  backendUrl: string;
  dataDir: string;
  logPath: string;
  pid: number | null;
  error?: string | null;
}

function readArg(prefix: string, fallback: string): string {
  const hit = process.argv.find((arg) => arg.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : fallback;
}

function subscribeChannel<T>(channel: string, listener: (payload: T) => void): () => void {
  const handler = (_event: Electron.IpcRendererEvent, payload: T) => {
    listener(payload);
  };
  ipcRenderer.on(channel, handler);
  return () => {
    ipcRenderer.removeListener(channel, handler);
  };
}

const backendUrl = readArg('--amadeus-backend-url=', 'http://127.0.0.1:8000');
const dataDir = readArg('--amadeus-data-dir=', '');
const logPath = readArg('--amadeus-log-path=', '');
const appVersion = readArg('--amadeus-app-version=', '0.10.5');

contextBridge.exposeInMainWorld('amadeusDesktop', {
  isDesktop: true as const,
  platform: process.platform,
  appVersion,
  backendUrl,
  dataDir,
  logPath,

  getSidecarStatus: (): Promise<AmadeusSidecarStatus> =>
    ipcRenderer.invoke('amadeus:get-sidecar-status'),
  onSidecarStatus: (listener: (status: AmadeusSidecarStatus) => void): (() => void) =>
    subscribeChannel('amadeus:sidecar-status', listener),

  // Live logs
  subscribeLogs: () => ipcRenderer.invoke('amadeus:logs-subscribe'),
  unsubscribeLogs: () => {
    ipcRenderer.send('amadeus:logs-unsubscribe');
  },
  onLogBatch: (listener: (entries: unknown[]) => void): (() => void) =>
    subscribeChannel('amadeus:logs-batch', listener),
  openLogFile: (): Promise<boolean> => ipcRenderer.invoke('amadeus:open-log-file'),

  // Global Push-to-Talk
  configureGlobalPtt: (config: { enabled: boolean; accelerator: string }) =>
    ipcRenderer.invoke('amadeus:configure-global-ptt', config),
  onGlobalPtt: (listener: () => void): (() => void) => {
    const handler = () => listener();
    ipcRenderer.on('amadeus:global-ptt', handler);
    return () => {
      ipcRenderer.removeListener('amadeus:global-ptt', handler);
    };
  },

  // Screen / Window capture picker
  onCaptureSourcesRequest: (listener: (req: unknown) => void): (() => void) =>
    subscribeChannel('amadeus:capture-sources-request', listener),
  respondCaptureSources: (requestId: string, sourceId: string | null) => {
    ipcRenderer.send('amadeus:capture-sources-response', { requestId, sourceId });
  },

  // Floating Companion Mode
  toggleCompanionMode: (): Promise<boolean> => ipcRenderer.invoke('amadeus:toggle-companion-mode'),
  setCompanionMode: (active: boolean): Promise<boolean> =>
    ipcRenderer.invoke('amadeus:set-companion-mode', active),
  getCompanionMode: (): Promise<boolean> => ipcRenderer.invoke('amadeus:get-companion-mode'),
  getCompanionState: (): Promise<unknown> => ipcRenderer.invoke('amadeus:get-companion-state'),
  onCompanionModeChanged: (listener: (active: boolean) => void): (() => void) =>
    subscribeChannel('amadeus:companion-mode-changed', listener),
  sendCompanionState: (state: unknown) => {
    ipcRenderer.send('amadeus:companion-state', state);
  },
  onCompanionState: (listener: (state: unknown) => void): (() => void) =>
    subscribeChannel('amadeus:companion-state', listener),
  sendCompanionAction: (action: unknown) => {
    ipcRenderer.send('amadeus:companion-action', action);
  },
  onCompanionAction: (listener: (action: unknown) => void): (() => void) =>
    subscribeChannel('amadeus:companion-action', listener),
  setCompanionIgnoreMouseEvents: (ignore: boolean) => {
    ipcRenderer.send('amadeus:companion-ignore-mouse', Boolean(ignore));
  },
  setCompanionFocusable: (focusable: boolean) => {
    ipcRenderer.send('amadeus:companion-set-focusable', Boolean(focusable));
  },
  startCompanionDrag: () => {
    ipcRenderer.send('amadeus:companion-drag-start');
  },
  moveCompanionDrag: () => {
    ipcRenderer.send('amadeus:companion-drag-move');
  },
  endCompanionDrag: () => {
    ipcRenderer.send('amadeus:companion-drag-end');
  },

  // Desktop updater (opt-in electron-updater + GitHub Releases fallback)
  getUpdateInfo: () => ipcRenderer.invoke('amadeus:get-update-info'),
  onUpdateAvailable: (listener: (info: unknown) => void): (() => void) =>
    subscribeChannel('amadeus:update-available', listener),
  getUpdateState: () => ipcRenderer.invoke('amadeus:get-update-state'),
  onUpdateState: (listener: (state: unknown) => void): (() => void) =>
    subscribeChannel('amadeus:update-state', listener),
  checkForUpdatesNow: () => ipcRenderer.invoke('amadeus:check-for-updates'),
  downloadUpdate: () => ipcRenderer.invoke('amadeus:download-update'),
  installUpdate: (): Promise<boolean> => ipcRenderer.invoke('amadeus:install-update'),
  openReleaseUrl: (url: string): Promise<boolean> =>
    ipcRenderer.invoke('amadeus:open-release-url', url),
});
