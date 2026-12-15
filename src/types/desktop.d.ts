export type AmadeusSidecarState = 'starting' | 'ready' | 'error' | 'stopped';

export interface AmadeusSidecarStatus {
  state: AmadeusSidecarState;
  backendUrl: string;
  dataDir: string;
  logPath: string;
  pid: number | null;
  error?: string | null;
}

export interface AmadeusDesktopBridge {
  readonly isDesktop: true;
  readonly platform: string;
  readonly backendUrl: string;
  readonly dataDir: string;
  readonly logPath: string;
  getSidecarStatus(): Promise<AmadeusSidecarStatus | null>;
  onSidecarStatus(listener: (status: AmadeusSidecarStatus) => void): () => void;
}

declare global {
  interface Window {
    amadeusDesktop?: AmadeusDesktopBridge;
  }
}

export {};
