export type AmadeusSidecarState = 'starting' | 'ready' | 'error' | 'stopped';
export type AmadeusSidecarStage = 'launching' | 'waiting_health' | 'ready' | 'error' | 'stopped';

export interface AmadeusSidecarStatus {
  state: AmadeusSidecarState;
  stage?: AmadeusSidecarStage;
  backendUrl: string;
  dataDir: string;
  logPath: string;
  pid: number | null;
  error?: string | null;
}

export type DesktopLogLevel = 'INFO' | 'WARN' | 'ERROR';

export interface DesktopLogEntry {
  id: number;
  ts: string;
  source: string;
  level: DesktopLogLevel;
  message: string;
  line: string;
}

export interface DesktopGlobalPttConfig {
  enabled: boolean;
  accelerator: string;
}

export interface DesktopGlobalPttResult {
  ok: boolean;
  enabled: boolean;
  accelerator: string;
  error?: string | null;
}

export interface DesktopCaptureSourceItem {
  id: string;
  name: string;
  kind: 'screen' | 'window';
  thumbnailDataUrl: string;
}

export interface DesktopCaptureSourcesRequest {
  requestId: string;
  sources: DesktopCaptureSourceItem[];
}

export interface DesktopCompanionState {
  callState: 'incoming' | 'connected' | 'disconnected';
  personaId?: string;
  personaName: string;
  emotion: string;
  pose: string;
  camera?: string;
  cameraMode: string;
  mouthState: 'closed' | 'half' | 'open';
  isSpeaking: boolean;
  isListening: boolean;
  isTranscribing?: boolean;
  isProcessing: boolean;
  subtitle: string;
  interimTranscript: string;
  micError?: string | null;
  uiLang: 'pt' | 'en' | 'ja' | 'zh';
  showEmotionHud: boolean;
  screenActive?: boolean;
  visionPaused?: boolean;
  proactiveMode?: 'off' | 'silent' | 'voice';
  proactiveChecking?: boolean;
  isGamePaused?: boolean;
  nowPlaying?: string | null;
  pomodoro?: {
    phase: string;
    clock: string;
    isPaused: boolean;
  } | null;
  spriteConfig?: {
    backendBaseUrl: string;
    activePackId: string;
    revision: number;
    depthCount?: number;
    customManifest: unknown;
  };
  avatarRenderer?: 'sprite_2d' | 'sprite_25d' | 'vrm_3d' | 'live2d';
  vrmRevision?: number;
  live2dRevision?: number;
  affectState?: {
    pleasure: number;
    arousal: number;
    dominance: number;
    rapport: number;
    stageLabel: string;
    tsundereActive: boolean;
  } | null;
}

export type DesktopCompanionAction =
  | { type: 'toggle-mic' }
  | { type: 'stop-speaking' }
  | { type: 'accept-call' }
  | { type: 'send-message'; text: string }
  | { type: 'react-screen' }
  | { type: 'cycle-proactive' }
  | { type: 'request-state' }
  | { type: 'exit' };

export interface DesktopUpdateInfo {
  available: boolean;
  currentVersion: string;
  latestVersion: string | null;
  releaseUrl: string | null;
  releaseName: string | null;
  publishedAt: string | null;
}

export type DesktopUpdateStatus =
  | 'idle'
  | 'checking'
  | 'available'
  | 'up_to_date'
  | 'downloading'
  | 'downloaded'
  | 'fallback_manual'
  | 'error';

export interface DesktopUpdateState extends DesktopUpdateInfo {
  status: DesktopUpdateStatus;
  downloadPercent: number | null;
  canAutoInstall: boolean;
  message: string | null;
}

export interface AmadeusDesktopBridge {
  readonly isDesktop: true;
  readonly platform: string;
  readonly appVersion?: string;
  readonly backendUrl: string;
  readonly dataDir: string;
  readonly logPath: string;
  getSidecarStatus(): Promise<AmadeusSidecarStatus | null>;
  onSidecarStatus(listener: (status: AmadeusSidecarStatus) => void): () => void;

  // Live logs (SystemTab)
  subscribeLogs(): Promise<DesktopLogEntry[]>;
  unsubscribeLogs(): void;
  onLogBatch(listener: (entries: DesktopLogEntry[]) => void): () => void;
  openLogFile(): Promise<boolean>;

  // Global Push-to-Talk
  configureGlobalPtt(config: DesktopGlobalPttConfig): Promise<DesktopGlobalPttResult>;
  onGlobalPtt(listener: () => void): () => void;

  // Screen / Window capture picker
  onCaptureSourcesRequest(listener: (req: DesktopCaptureSourcesRequest) => void): () => void;
  respondCaptureSources(requestId: string, sourceId: string | null): void;

  // Floating Companion Mode (Ctrl+Shift+M)
  toggleCompanionMode(): Promise<boolean>;
  setCompanionMode(active: boolean): Promise<boolean>;
  getCompanionMode(): Promise<boolean>;
  getCompanionState?(): Promise<DesktopCompanionState | null>;
  onCompanionModeChanged(listener: (active: boolean) => void): () => void;
  sendCompanionState(state: DesktopCompanionState): void;
  onCompanionState(listener: (state: DesktopCompanionState) => void): () => void;
  sendCompanionAction(action: DesktopCompanionAction): void;
  onCompanionAction(listener: (action: DesktopCompanionAction) => void): () => void;
  setCompanionIgnoreMouseEvents?(ignore: boolean): void;
  setCompanionFocusable?(focusable: boolean): void;
  startCompanionDrag?(): void;
  moveCompanionDrag?(): void;
  endCompanionDrag?(): void;

  // Desktop updater (opt-in electron-updater + GitHub Releases fallback)
  getUpdateInfo(): Promise<DesktopUpdateInfo | null>;
  onUpdateAvailable(listener: (info: DesktopUpdateInfo) => void): () => void;
  getUpdateState?(): Promise<DesktopUpdateState | null>;
  onUpdateState?(listener: (state: DesktopUpdateState) => void): () => void;
  checkForUpdatesNow?(): Promise<DesktopUpdateState | null>;
  downloadUpdate?(): Promise<DesktopUpdateState | null>;
  installUpdate?(): Promise<boolean>;
  openReleaseUrl(url: string): Promise<boolean>;
}

declare global {
  interface Window {
    amadeusDesktop?: AmadeusDesktopBridge;
  }
}

export {};
