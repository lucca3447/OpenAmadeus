import React, { useState, useEffect, useRef, useCallback } from 'react';
import { useModalDialog } from '../hooks/useModalDialog';
import { getStoredWorkerToken } from '../utils/workerEndpoint';
import { OpenAmadeusMark } from './OpenAmadeusBrand';
import {
  Volume2,
  X,
  Check,
  Cpu,
  Layers,
  Mic,
  Package,
  Sliders,
  Shield,
  Eye,
} from 'lucide-react';
import {
  AffectState,
  VoiceSettings,
  QwenWorkerStatus,
  SettingsSectionId,
  LLMFallbackSettings,
  TtsFallbackEngine,
  AppLanguage,
  ClientTurnTelemetry,
  BackendMetricsSnapshot,
  McpToolsSnapshot,
  PersonaSummary,
  VoiceEngineStatus,
} from '../types/amadeus';
import type { AvatarRendererKind } from '../types/avatar';
import type { SpeechToFaceDriverPreference } from '../services/avatar/types';
import { SpeechService } from '../services/speechService';
import { findEnabledGroqKey } from '../services/llmCatalog';
import {
  BackendService,
  BackendHealth,
  type SetupStatusSnapshot,
  type SpritesStatusSnapshot,
} from '../services/backendService';
import { getBcp47Lang, getUiText, normalizeAppLang } from '../i18n';
import { DEFAULT_TTS_FALLBACKS } from '../hooks/usePersistedSettings';
import { DEFAULT_VISION_SETTINGS, type VisionSettings } from '../services/vision/types';
import { CortexTab } from './settings/CortexTab';
import { VoiceTab } from './settings/VoiceTab';
import { WhisperTab } from './settings/WhisperTab';
import { VisionTab } from './settings/VisionTab';
import { DisplayTab } from './settings/DisplayTab';
import { ModelHubPanel } from './settings/ModelHubPanel';
import { SystemTab } from './settings/SystemTab';
import { modelHubMonitor } from '../services/modelHubMonitor';
import type { ModelHubFilter } from '../services/modelHub';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  initialSection?: SettingsSectionId;
  apiKey: string;
  onSaveApiKey: (key: string) => void;
  voiceSettings: VoiceSettings;
  onSaveVoiceSettings: (settings: VoiceSettings) => void;
  llmSettings?: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
  scanlines: boolean;
  onToggleScanlines: (enabled: boolean) => void;
  vrmHukeStyle?: boolean;
  onToggleVrmHukeStyle?: (enabled: boolean) => void;
  showEmotionHud?: boolean;
  onToggleEmotionHud?: (enabled: boolean) => void;
  showThinkingBubble?: boolean;
  onToggleThinkingBubble?: (enabled: boolean) => void;
  defaultCamera?: 'auto' | 'closeup' | 'medium' | 'full';
  onSaveDefaultCamera?: (camera: 'auto' | 'closeup' | 'medium' | 'full') => void;
  avatarRenderer?: AvatarRendererKind;
  onSelectAvatarRenderer?: (renderer: AvatarRendererKind) => void;
  speechDriverPreference?: SpeechToFaceDriverPreference;
  onSelectSpeechDriver?: (driver: SpeechToFaceDriverPreference) => void;
  lang?: string;
  uiLang?: AppLanguage;
  onChangeUiLang?: (lang: AppLanguage) => void;
  lastTurnTelemetry?: ClientTurnTelemetry | null;
  turnTelemetryHistory?: ClientTurnTelemetry[];
  serverLlmProvider?: string;
  affectState?: AffectState | null;
  onAffectReset?: (next: AffectState) => void;
  visionSettings?: VisionSettings;
  onSaveVisionSettings?: (patch: Partial<VisionSettings>) => void;
  onRevokeCloudConsents?: () => void;
  onVisionStatusUpdated?: (status: import('../services/backendService').VisionStatusSnapshot) => void;
  activePersonaId?: string;
  personas?: PersonaSummary[];
  onSelectPersona?: (personaId: string) => void;
  onPersonasUpdated?: (deletedPersonaId?: string) => void;
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
  onVrmUpdated?: (status: import('../services/backendService').VrmAssetsStatusSnapshot) => void;
  onLive2DUpdated?: (status: import('../services/backendService').Live2DStatusSnapshot) => void;
  onReopenOnboarding?: () => void;
}

const CAPSULE_SECTIONS: { id: SettingsSectionId; label: string; icon: React.FC<{ className?: string }> }[] = [
  { id: 'cortex', label: 'CÓRTEX', icon: Cpu },
  { id: 'voice', label: 'VOICE', icon: Volume2 },
  { id: 'whisper', label: 'WHISPER', icon: Mic },
  { id: 'vision', label: 'VISION', icon: Eye },
  { id: 'display', label: 'DISPLAY', icon: Sliders },
  { id: 'models', label: 'MODEL HUB', icon: Package },
  { id: 'system', label: 'SYSTEM', icon: Shield },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  initialSection = 'cortex',
  apiKey,
  onSaveApiKey: _onSaveApiKey,
  voiceSettings,
  onSaveVoiceSettings,
  llmSettings = { allowModelFallback: true, allowOfflineSimulatorFallback: true },
  onSaveLlmSettings,
  scanlines,
  onToggleScanlines,
  vrmHukeStyle,
  onToggleVrmHukeStyle,
  showEmotionHud = true,
  onToggleEmotionHud,
  showThinkingBubble = true,
  onToggleThinkingBubble,
  defaultCamera = 'auto',
  onSaveDefaultCamera,
  avatarRenderer = 'sprite_25d',
  onSelectAvatarRenderer,
  speechDriverPreference = 'auto',
  onSelectSpeechDriver,
  lang,
  uiLang,
  onChangeUiLang,
  lastTurnTelemetry,
  turnTelemetryHistory = [],
  serverLlmProvider = 'offline',
  affectState,
  onAffectReset,
  visionSettings = DEFAULT_VISION_SETTINGS,
  onSaveVisionSettings,
  onRevokeCloudConsents,
  onVisionStatusUpdated,
  activePersonaId = 'amadeus_kurisu',
  personas = [],
  onSelectPersona,
  onPersonasUpdated,
  onSpritesUpdated,
  onVrmUpdated,
  onLive2DUpdated,
  onReopenOnboarding,
}) => {
  const ui = getUiText(uiLang || lang);
  const t = ui.settingsModal;
  const currentUiLang = normalizeAppLang(uiLang || lang);
  const currentConvLang = normalizeAppLang(voiceSettings.lang || lang);
  const [activeSection, setActiveSection] = useState<SettingsSectionId>(initialSection);
  const [modelHubFilter, setModelHubFilter] = useState<ModelHubFilter>('all');
  const handleOpenModelHub = useCallback((filter: ModelHubFilter = 'all') => {
    setModelHubFilter(filter);
    setActiveSection('models');
  }, []);
  const [tempSttKey, setTempSttKey] = useState<string>(
    () => voiceSettings.separateGroqSttKey || localStorage.getItem('amadeus_groq_stt_key') || ''
  );
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [savedSuccess, setSavedSuccess] = useState(false);
  const [isTestingVoice, setIsTestingVoice] = useState(false);
  const [voiceTestError, setVoiceTestError] = useState<string | null>(null);
  const [qwenPingStatus, setQwenPingStatus] = useState<QwenWorkerStatus | null>(null);
  const [isPinging, setIsPinging] = useState(false);
  const [availableRvcModels, setAvailableRvcModels] = useState<string[]>(['KurisuRVCv147']);
  const [backendMetrics, setBackendMetrics] = useState<BackendMetricsSnapshot | null>(null);
  const [diagHealth, setDiagHealth] = useState<BackendHealth | null>(null);
  const effectiveServerProvider = diagHealth?.activeLlmProvider || serverLlmProvider;
  const [diagVoice, setDiagVoice] = useState<VoiceEngineStatus | null>(null);
  const [diagTools, setDiagTools] = useState<McpToolsSnapshot | null>(null);
  const [setupStatus, setSetupStatus] = useState<SetupStatusSnapshot | null>(null);
  const [localAffect, setLocalAffect] = useState<AffectState | null>(affectState ?? null);
  const [isResettingAffect, setIsResettingAffect] = useState(false);
  const [affectResetNotice, setAffectResetNotice] = useState<string | null>(null);
  const [isRunningDiag, setIsRunningDiag] = useState(false);
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const bodyScrollRef = useRef<HTMLDivElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (affectState) setLocalAffect(affectState);
  }, [affectState]);

  const handleRunDiagnostics = async (force = true) => {
    setIsRunningDiag(true);
    const remoteUrl = voiceSettings.qwenMode === 'local' ? undefined : voiceSettings.qwenRemoteUrl;

    // 1. Fast local telemetry, MCP tools & system probe — never blocked by remote/local TTS worker pings
    const fastPromise = Promise.all([
      BackendService.getMetrics(),
      BackendService.checkHealth(force),
      BackendService.listTools(),
      BackendService.getAffectState(currentUiLang, activePersonaId),
      BackendService.getSetupStatus(force),
    ]).then(([m, h, tools, aff, setup]) => {
      if (!mountedRef.current) return;
      setBackendMetrics(m);
      setDiagHealth(h);
      setDiagTools(tools);
      if (aff) setLocalAffect(aff);
      if (setup) setSetupStatus(setup);
    });

    // 2. Slower voice sub-engine ping runs independently without delaying MCP/Telemetry UI
    const voicePromise = BackendService.getVoiceStatus(remoteUrl, getStoredWorkerToken()).then((v) => {
      if (!mountedRef.current) return;
      setDiagVoice(v);
    });

    await Promise.allSettled([fastPromise, voicePromise]);
    if (mountedRef.current) setIsRunningDiag(false);
  };

  const handleResetAffectPad = async () => {
    setIsResettingAffect(true);
    setAffectResetNotice(null);
    const next = await BackendService.resetAffectState(false, currentUiLang, activePersonaId);
    if (!mountedRef.current) return;
    if (next) {
      setLocalAffect(next);
      onAffectReset?.(next);
      setAffectResetNotice(t.systemSec.affectResetDone);
    }
    setIsResettingAffect(false);
  };

  const handleResetMetrics = async () => {
    await BackendService.resetMetrics();
    const m = await BackendService.getMetrics();
    if (!mountedRef.current) return;
    setBackendMetrics(m);
  };

  useEffect(() => {
    if (isOpen && activeSection === 'system') {
      void handleRunDiagnostics(false);
    }
  }, [isOpen, activeSection]);

  useEffect(() => {
    if (isOpen) {
      // Keep shared modelHubMonitor warm so Voice/Whisper/Vision/Display read installed status without embedding ModelHubPanel
      void modelHubMonitor.refreshCatalog(false, { silent: true });
    }
  }, [isOpen]);

  useEffect(() => {
    if (bodyScrollRef.current) {
      bodyScrollRef.current.scrollTop = 0;
    }
  }, [activeSection]);

  useModalDialog(dialogRef, isOpen);

  useEffect(() => {
    if (isOpen && initialSection) {
      setActiveSection(initialSection);
    }
  }, [isOpen, initialSection]);

  useEffect(() => {
    setTempSttKey(voiceSettings.separateGroqSttKey || localStorage.getItem('amadeus_groq_stt_key') || '');
  }, [voiceSettings.separateGroqSttKey]);

  const handlePingWorker = async (targetUrl?: string) => {
    const url = (
      targetUrl !== undefined
        ? targetUrl
        : voiceSettings.qwenMode === 'local'
          ? 'http://127.0.0.1:8005'
          : voiceSettings.qwenRemoteUrl || ''
    ).trim();
    if (!url) {
      setQwenPingStatus({
        status: 'offline',
        mode: 'remote',
        error: 'Remote Colab URL not configured',
      });
      return;
    }
    setIsPinging(true);
    const res = await BackendService.pingQwenWorker(url, getStoredWorkerToken());
    if (!mountedRef.current) return;
    setQwenPingStatus(res);
    setIsPinging(false);
  };

  useEffect(() => {
    if (!isOpen || activeSection !== 'voice') return;
    let cancelled = false;
    BackendService.getVoiceModels().then((data) => {
      if (!cancelled && mountedRef.current && data?.rvc_models && data.rvc_models.length > 0) {
        setAvailableRvcModels(data.rvc_models);
      }
    });
    if ((voiceSettings.engine || 'qwen3') === 'qwen3') {
      void handlePingWorker();
    }
    return () => {
      cancelled = true;
    };
  }, [isOpen, activeSection, voiceSettings.engine, voiceSettings.qwenMode]);

  useEffect(() => {
    if (!isOpen || activeSection !== 'voice' || availableVoices.length > 0) return;
    let cancelled = false;
    SpeechService.getAvailableVoices().then((voices) => {
      if (!cancelled && mountedRef.current) {
        setAvailableVoices(voices);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [isOpen, activeSection, availableVoices.length]);

  const commitKeys = () => {
    const trimmedStt = tempSttKey.trim();
    localStorage.setItem('amadeus_groq_stt_key', trimmedStt);
    if (trimmedStt !== (voiceSettings.separateGroqSttKey || '')) {
      onSaveVoiceSettings({ ...voiceSettings, separateGroqSttKey: trimmedStt });
    }
  };

  const commitKeysRef = useRef(commitKeys);
  commitKeysRef.current = commitKeys;

  if (!isOpen) return null;

  const handleDialogClose = () => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    setSavedSuccess(false);
    if (dialogRef.current) {
      dialogRef.current.returnValue = '';
    }
    commitKeysRef.current();
    onClose();
  };

  const handleApplyAndClose = () => {
    commitKeys();
    setSavedSuccess(true);
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setSavedSuccess(false);
      if (dialogRef.current?.open) {
        dialogRef.current.close();
      } else {
        onClose();
      }
    }, 350);
  };

  const handleTestVoice = async () => {
    setIsTestingVoice(true);
    setVoiceTestError(null);
    const sampleText =
      (voiceSettings.engine || 'qwen3') === 'qwen3'
        ? t.voiceSec.testPhraseQwen
        : voiceSettings.engine === 'kokoro'
          ? t.voiceSec.testPhraseKokoro
          : voiceSettings.neuralVoice?.startsWith('ja-JP')
            ? 'こんにちは！神経接続および音声合成テスト完了。'
            : voiceSettings.neuralVoice?.startsWith('zh-CN')
              ? '你好！神经连接与语音合成测试已完成。'
              : t.voiceSec.testPhraseDefault;

    try {
      await SpeechService.speak(sampleText, {
        lang: getBcp47Lang(currentConvLang),
        voiceURI: voiceSettings.voiceURI,
        rate: voiceSettings.rate,
        pitch: voiceSettings.pitch,
        volume: voiceSettings.volume,
        engine: voiceSettings.engine || 'qwen3',
        qwenMode: voiceSettings.qwenMode || 'remote',
        qwenRemoteUrl: voiceSettings.qwenMode === 'local' ? undefined : voiceSettings.qwenRemoteUrl,
        emotion: 'neutral',
        stream: (voiceSettings.engine || 'qwen3') === 'qwen3' ? Boolean(voiceSettings.stream) : false,
        useNeural: voiceSettings.useNeural !== false,
        neuralVoice: voiceSettings.neuralVoice || 'pt-BR-FranciscaNeural',
        useRvc: Boolean(voiceSettings.useRvc),
        rvcModel: voiceSettings.rvcModel || 'KurisuRVCv147',
        rvcPitch: voiceSettings.rvcPitch ?? 0,
        rvcIndexRate: voiceSettings.rvcIndexRate ?? 0.75,
        rvcProtect: voiceSettings.rvcProtect ?? 0.33,
        allowTtsFallback: voiceSettings.allowTtsFallback !== false,
        allowedTtsFallbacks: voiceSettings.allowedTtsFallbacks || DEFAULT_TTS_FALLBACKS,
        onEnd: () => {
          if (mountedRef.current) setIsTestingVoice(false);
        },
        onError: (err) => {
          if (!mountedRef.current) return;
          setIsTestingVoice(false);
          setVoiceTestError(err);
        },
      });
    } finally {
      if (mountedRef.current) setIsTestingVoice(false);
    }
  };

  const toggleFallbackEngine = (engineId: TtsFallbackEngine) => {
    const current = voiceSettings.allowedTtsFallbacks || DEFAULT_TTS_FALLBACKS;
    const exists = current.includes(engineId);
    const next = exists ? current.filter((item) => item !== engineId) : [...current, engineId];
    onSaveVoiceSettings({ ...voiceSettings, allowedTtsFallbacks: next });
  };

  const handleCapsuleKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let nextIdx: number | null = null;
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      nextIdx = (idx + 1) % CAPSULE_SECTIONS.length;
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      nextIdx = (idx - 1 + CAPSULE_SECTIONS.length) % CAPSULE_SECTIONS.length;
    } else if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = CAPSULE_SECTIONS.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      setActiveSection(CAPSULE_SECTIONS[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  const isMainKeyGroq = Boolean(findEnabledGroqKey(llmSettings.connections)) || apiKey.trim().startsWith('gsk_');
  const sttMode = voiceSettings.sttKeyMode || 'unified';

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="amadeus-setup-title"
      onClose={handleDialogClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="amadeus-modal-dialog animate-fadeIn select-none"
    >
      {/* Main Technical Workbench Frame */}
      <div className="relative w-[calc(100vw-1rem)] sm:w-[calc(100vw-3rem)] max-w-5xl max-h-[90dvh] flex flex-col md:flex-row chalkboard-grid border border-orange-500/40 shadow-[0_0_50px_rgba(0,0,0,0.95)] overflow-hidden">
        {/* Subtle Radial Amber Spotlight */}
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_60%_25%,rgba(234,88,12,0.09),transparent_65%)] pointer-events-none" />

        {/* ================= LEFT COLUMN: COPPER PCB CAPSULES + VERTICAL POWER BUS ================= */}
        <aside className="relative md:w-64 shrink-0 border-b md:border-b-0 md:border-r border-amber-900/40 bg-black/45 p-3 sm:p-4 flex flex-col justify-between z-10">
          {/* Vertical Glowing Conductor Line */}
          <div className="hidden md:block absolute left-9 top-6 bottom-16 bus-line-vertical z-0" />

          {/* Capsule Tab List */}
          <div
            role="tablist"
            aria-label={t.footer.sectionAria}
            className="relative z-10 flex md:flex-col gap-2.5 overflow-x-auto md:overflow-visible pb-1 md:pb-0"
          >
            {CAPSULE_SECTIONS.map((sec, idx) => {
              const Icon = sec.icon;
              const selected = activeSection === sec.id;
              return (
                <button
                  key={sec.id}
                  ref={(el) => {
                    tabRefs.current[idx] = el;
                  }}
                  id={`setup-tab-${sec.id}`}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={`setup-panel-${sec.id}`}
                  tabIndex={selected ? 0 : -1}
                  data-selected={selected}
                  onClick={() => setActiveSection(sec.id)}
                  onKeyDown={(e) => handleCapsuleKeyDown(e, idx)}
                  className="copper-capsule px-3 py-2 sm:px-4 sm:py-2.5 flex items-center gap-2.5 sm:gap-3 text-left shrink-0 md:w-full"
                >
                  <span
                    className={`w-2.5 h-2.5 rounded-full shrink-0 transition-all ${
                      selected
                        ? 'bg-orange-400 shadow-[0_0_8px_#fb923c]'
                        : 'bg-amber-900/70'
                    }`}
                  />
                  <Icon className={`w-4 h-4 shrink-0 ${selected ? 'text-orange-400' : 'text-amber-200/70'}`} />
                  <span
                    className={`engraved-serif font-bold text-xs md:text-sm tracking-widest ${
                      selected ? 'text-amber-100' : 'text-amber-200/70'
                    }`}
                  >
                    {(t.capsules as Record<string, string>)[sec.id] || sec.label}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Bottom SETUP MENU Rectangular Plate + Horizontal Bus Line */}
          <div className="hidden md:block relative z-10 pt-6">
            <div className="bg-black/95 border border-orange-500/60 px-3 py-2 shadow-[0_0_20px_rgba(249,115,22,0.2)] flex items-center gap-2.5">
              <OpenAmadeusMark showDockAccent className="w-6 h-6 shrink-0" />
              <div>
                <div className="engraved-serif text-sm font-bold tracking-widest text-amber-100">
                  SETUP MENU
                </div>
                <div className="text-[9px] font-mono text-orange-400/80 tracking-widest uppercase">
                  OPENAMADEUS WORKBENCH
                </div>
              </div>
            </div>
            <div className="bus-line-horizontal w-full mt-1" />
          </div>
        </aside>

        {/* ================= RIGHT COLUMN: ENGRAVED TECHNICAL WORKSPACE ================= */}
        <div className="relative z-10 flex-1 flex flex-col min-h-0 min-w-0">
          {/* Top Section Header Bar */}
          <div className="flex items-center justify-between gap-2 px-4 py-3 sm:px-6 sm:py-4 border-b border-amber-900/40 bg-black/50">
            <div className="min-w-0">
              <h2 id="amadeus-setup-title" className="engraved-heading text-base sm:text-lg md:text-xl font-bold uppercase truncate">
                {(t.sectionHeaders as Record<string, { title: string; sub: string }>)[activeSection]?.title}
              </h2>
              <p className="text-[10px] sm:text-[11px] font-mono text-orange-400/80 tracking-wider uppercase mt-0.5 truncate">
                {(t.sectionHeaders as Record<string, { title: string; sub: string }>)[activeSection]?.sub}
              </p>
            </div>

            <button
              type="button"
              onClick={handleApplyAndClose}
              title={t.footer.applyCloseTitle}
              aria-label={t.footer.applyCloseTitle}
              className="w-8 h-8 rounded-full border border-amber-900/60 bg-black/60 flex items-center justify-center text-zinc-400 hover:text-amber-200 hover:border-orange-400 transition-colors shrink-0"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Scrollable Section Body */}
          <div
            ref={bodyScrollRef}
            role="tabpanel"
            id={`setup-panel-${activeSection}`}
            aria-labelledby={`setup-tab-${activeSection}`}
            className="flex-1 overflow-y-auto px-4 py-4 sm:px-6 sm:py-5 space-y-6 font-mono text-xs"
          >
            {activeSection === 'cortex' && (
              <CortexTab
                t={t}
                uiLang={currentUiLang}
                activePersonaId={activePersonaId}
                personas={personas}
                onSelectPersona={onSelectPersona}
                onPersonasUpdated={onPersonasUpdated}
                effectiveServerProvider={effectiveServerProvider}
                llmSettings={llmSettings}
                onSaveLlmSettings={onSaveLlmSettings}
                onOpenModelHub={handleOpenModelHub}
              />
            )}

            {activeSection === 'voice' && (
              <VoiceTab
                t={t}
                currentUiLang={currentUiLang}
                currentConvLang={currentConvLang}
                onChangeUiLang={onChangeUiLang}
                voiceSettings={voiceSettings}
                onSaveVoiceSettings={onSaveVoiceSettings}
                availableVoices={availableVoices}
                availableRvcModels={availableRvcModels}
                qwenPingStatus={qwenPingStatus}
                isPinging={isPinging}
                handlePingWorker={handlePingWorker}
                toggleFallbackEngine={toggleFallbackEngine}
                handleTestVoice={handleTestVoice}
                isTestingVoice={isTestingVoice}
                voiceTestError={voiceTestError}
                onOpenModelHub={handleOpenModelHub}
              />
            )}

            {activeSection === 'whisper' && (
              <WhisperTab
                t={t}
                voiceSettings={voiceSettings}
                onSaveVoiceSettings={onSaveVoiceSettings}
                sttMode={sttMode}
                isMainKeyGroq={isMainKeyGroq}
                tempSttKey={tempSttKey}
                setTempSttKey={setTempSttKey}
                onOpenModelHub={handleOpenModelHub}
              />
            )}

            {activeSection === 'vision' && (
              <VisionTab
                visionSettings={visionSettings}
                onSaveVisionSettings={(patch) => onSaveVisionSettings?.(patch)}
                onRevokeCloudConsents={() => onRevokeCloudConsents?.()}
                onOpenModelHub={handleOpenModelHub}
                onVisionStatusUpdated={onVisionStatusUpdated}
                lang={currentUiLang}
              />
            )}

            {activeSection === 'display' && (
              <DisplayTab
                t={t}
                scanlines={scanlines}
                onToggleScanlines={onToggleScanlines}
                vrmHukeStyle={vrmHukeStyle}
                onToggleVrmHukeStyle={onToggleVrmHukeStyle}
                showEmotionHud={showEmotionHud}
                onToggleEmotionHud={onToggleEmotionHud}
                showThinkingBubble={showThinkingBubble}
                onToggleThinkingBubble={onToggleThinkingBubble}
                defaultCamera={defaultCamera}
                onSaveDefaultCamera={onSaveDefaultCamera}
                avatarRenderer={avatarRenderer}
                onSelectAvatarRenderer={onSelectAvatarRenderer}
                speechDriverPreference={speechDriverPreference}
                onSelectSpeechDriver={onSelectSpeechDriver}
                onSpritesUpdated={onSpritesUpdated}
                onVrmUpdated={onVrmUpdated}
                onLive2DUpdated={onLive2DUpdated}
                onOpenModelHub={handleOpenModelHub}
                llmSettings={llmSettings}
                onSaveLlmSettings={onSaveLlmSettings}
              />
            )}

            {activeSection === 'models' && (
              <ModelHubPanel
                t={t}
                filter={modelHubFilter}
                lang={uiLang || lang}
                avatarMode={
                  avatarRenderer === 'vrm_3d'
                    ? 'vrm_3d'
                    : avatarRenderer === 'live2d'
                      ? 'live2d'
                      : '2d'
                }
                ttsRoute={
                  voiceSettings.engine === 'kokoro'
                    ? 'kokoro'
                    : voiceSettings.engine === 'pocket'
                      ? 'pocket'
                      : voiceSettings.engine === 'qwen3' && voiceSettings.qwenMode === 'local'
                        ? 'qwen_local'
                        : 'auto'
                }
                onFilterChange={setModelHubFilter}
                onOpenStorage={() => setActiveSection('system')}
              />
            )}

            {activeSection === 'system' && (
              <SystemTab
                t={t}
                voiceSettings={voiceSettings}
                llmSettings={llmSettings}
                onSaveLlmSettings={onSaveLlmSettings}
                lastTurnTelemetry={lastTurnTelemetry}
                turnTelemetryHistory={turnTelemetryHistory}
                backendMetrics={backendMetrics}
                diagHealth={diagHealth}
                diagVoice={diagVoice}
                diagTools={diagTools}
                setupStatus={setupStatus}
                onSetupStatusChange={setSetupStatus}
                localAffect={localAffect}
                isRunningDiag={isRunningDiag}
                handleRunDiagnostics={handleRunDiagnostics}
                handleResetMetrics={handleResetMetrics}
                isResettingAffect={isResettingAffect}
                handleResetAffectPad={handleResetAffectPad}
                affectResetNotice={affectResetNotice}
                tempApiKey={apiKey}
                tempSttKey={tempSttKey}
                effectiveServerProvider={effectiveServerProvider}
                setActiveSection={setActiveSection}
                onReopenOnboarding={
                  onReopenOnboarding
                    ? () => {
                        handleDialogClose();
                        onReopenOnboarding();
                      }
                    : undefined
                }
              />
            )}
          </div>

          {/* Bottom Action Bar */}
          <div className="px-4 py-3 sm:px-6 sm:py-3.5 border-t border-amber-900/40 bg-black/75 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-[10px] sm:text-[11px] font-mono text-zinc-400 min-w-0">
              <Layers className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span className="truncate">{t.footer.busPersistence}</span>
            </div>
            <button
              type="button"
              onClick={handleApplyAndClose}
              className="copper-capsule px-4 sm:px-5 py-2 flex items-center gap-2 text-amber-100 hover:text-white shrink-0 ml-auto"
            >
              {savedSuccess ? (
                <Check className="w-4 h-4 text-emerald-400" />
              ) : (
                <Check className="w-4 h-4 text-orange-400" />
              )}
              <span className="engraved-serif text-xs font-bold tracking-widest">
                {savedSuccess ? t.footer.calibratedBtn : t.footer.applyCloseBtn}
              </span>
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
};
