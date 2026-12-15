import { contextBridge, ipcRenderer } from 'electron';

export type SidecarState = 'starting' | 'ready' | 'error' | 'stopped';

export interface AmadeusSidecarStatus {
  state: SidecarState;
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

const backendUrl = readArg('--amadeus-backend-url=', 'http://127.0.0.1:8000');
const dataDir = readArg('--amadeus-data-dir=', '');
const logPath = readArg('--amadeus-log-path=', '');

contextBridge.exposeInMainWorld('amadeusDesktop', {
  isDesktop: true as const,
  platform: process.platform,
  backendUrl,
  dataDir,
  logPath,
  getSidecarStatus: (): Promise<AmadeusSidecarStatus> =>
    ipcRenderer.invoke('amadeus:get-sidecar-status'),
  onSidecarStatus: (listener: (status: AmadeusSidecarStatus) => void): (() => void) => {
    const handler = (_event: Electron.IpcRendererEvent, status: AmadeusSidecarStatus) => {
      listener(status);
    };
    ipcRenderer.on('amadeus:sidecar-status', handler);
    return () => {
      ipcRenderer.removeListener('amadeus:sidecar-status', handler);
    };
  },
});
