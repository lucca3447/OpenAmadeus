import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  AffectState,
  CameraFraming,
  CharacterPose,
  ChatMessage,
  Emotion,
  PersonaProfile,
  PersonaSummary,
  CallSession,
  SettingsSectionId,
  ClientTurnTelemetry,
} from './types/amadeus';
import type { AmadeusSidecarStatus, DesktopUpdateInfo } from './types/desktop';
import { SessionCache } from './services/sessionCache';
import {
  BACKEND_URL,
  BackendService,
  BackendConnectionState,
  BackendHealth,
  DEFAULT_PERSONA_STUB,
  type SpritesStatusSnapshot,
} from './services/backendService';
import { SpeechService } from './services/speechService';
import { modelHubMonitor } from './services/modelHubMonitor';
import { CallHeader } from './components/CallHeader';
import { AvatarStage } from './components/AvatarStage';
import { configureSpriteRuntime, preloadPrimarySprites, resolveKurisuSprite } from './services/spriteCatalog';
import amadeusAvatarUrl from './assets/amadeus-avatar.svg';
import { AudioOscilloscope } from './components/AudioOscilloscope';
import { SubtitleBox } from './components/SubtitleBox';
import { ControlBar } from './components/ControlBar';
import { IncomingCallScreen } from './components/IncomingCallScreen';
import { LabBackground } from './components/LabBackground';
import { AppSidebar } from './components/AppSidebar';
import { ChatFeedStream } from './components/ChatFeedStream';
import { CompanionPanel } from './components/CompanionPanel';
import { PromptBar } from './components/PromptBar';
import { ToolApprovalCard } from './components/ToolApprovalCard';
import { Phone, MicOff, X, Sparkles, Eye, Upload } from 'lucide-react';
import { normalizeAppLang } from './i18n';
import { usePersistedSettings } from './hooks/usePersistedSettings';
import { useToolApprovals } from './hooks/useToolApprovals';
import { useIdleInitiative } from './hooks/useIdleInitiative';
import { useVoiceInput } from './hooks/useVoiceInput';
import { useChatTurn } from './hooks/useChatTurn';
import { useVision } from './hooks/useVision';
import { useVisionCoPilot } from './hooks/useVisionCoPilot';
import { useDesktopCompanion } from './hooks/useDesktopCompanion';
import { useDesktopSensors } from './hooks/useDesktopSensors';
import { usePomodoro } from './hooks/usePomodoro';
import { CloudVisionConsentModal } from './components/vision/CloudVisionConsentModal';
import { DesktopCapturePickerModal } from './components/vision/DesktopCapturePickerModal';
import { VisionPipOverlay } from './components/vision/VisionPipOverlay';
import { AttachmentPreviewModal } from './components/vision/AttachmentPreviewModal';
import type { PreviewableAttachment } from './components/vision/AttachmentTray';

import { MemoryInspectorModal } from './components/MemoryInspectorModal';
import { SettingsModal } from './components/SettingsModal';
import { LegalNoticeModal } from './components/LegalNoticeModal';
import { OnboardingWizard } from './components/onboarding/OnboardingWizard';

// Fast initial boot polling (~400ms) while sidecar/local server starts, then bounded background retries
const BOOT_FAST_POLL_MS = 400;
const WEB_BOOT_WINDOW_MS = 10_000;
const DESKTOP_BOOT_TIMEOUT_MS = 65_000;
const POST_BOOT_RETRY_DELAYS_MS = [3000, 6000, 10000];

export const App: React.FC = () => {
  const [callState, setCallState] = useState<'incoming' | 'connected' | 'disconnected'>('incoming');
  const activeTurnIdRef = useRef(0);
  const mountedRef = useRef(true);
  const lastUserSentRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });
  const leadTransitionTimerRef = useRef<number | null>(null);
  const idleStageRef = useRef<number>(0);
  const idleTimerRef = useRef<number | null>(null);
  const bootRetryTimerRef = useRef<number | null>(null);

  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [backendState, setBackendState] = useState<BackendConnectionState>('starting');
  const backendStateRef = useRef<BackendConnectionState>('starting');
  backendStateRef.current = backendState;
  const sidecarStateRef = useRef<AmadeusSidecarStatus['state'] | null>(null);
  const wasBackendOnlineRef = useRef<boolean>(false);
  const [persona, setPersona] = useState<PersonaProfile>(DEFAULT_PERSONA_STUB);
  const [personas, setPersonas] = useState<PersonaSummary[]>([]);
  const [currentEmotion, setCurrentEmotion] = useState<Emotion>('neutral');
  const [currentPose, setCurrentPose] = useState<CharacterPose>('default');
  const [currentCamera, setCurrentCamera] = useState<CameraFraming | undefined>(undefined);
  const [memoryPulse, setMemoryPulse] = useState<number>(0);
  const [recalledMemoryIds, setRecalledMemoryIds] = useState<string[]>([]);
  const [learnedNotification, setLearnedNotification] = useState<string | null>(null);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const [affectState, setAffectState] = useState<AffectState | null>(null);

  // Read active session ONCE on boot instead of 3 separate localStorage parses
  const bootSessionRef = useRef<{ sessionId: string; messages: ChatMessage[] } | null>(null);
  if (bootSessionRef.current === null) {
    bootSessionRef.current = SessionCache.getActiveSession();
  }
  const [sessionId, setSessionId] = useState<string>(bootSessionRef.current.sessionId);
  const sessionIdRef = useRef<string>(sessionId);
  sessionIdRef.current = sessionId;
  const [history, setHistory] = useState<ChatMessage[]>(bootSessionRef.current.messages);
  const [sessions, setSessions] = useState<CallSession[]>(() => SessionCache.getSessionLogs());
  const [currentSubtitle, setCurrentSubtitle] = useState<string>(() => {
    const msgs = bootSessionRef.current?.messages || [];
    const lastMsg = [...msgs].reverse().find((m) => m.sender === 'amadeus');
    return lastMsg ? lastMsg.content : '';
  });

  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [ttfaMs, setTtfaMs] = useState<number | null>(null);
  const [lastTurnTelemetry, setLastTurnTelemetry] = useState<ClientTurnTelemetry | null>(null);
  const [turnTelemetryHistory, setTurnTelemetryHistory] = useState<ClientTurnTelemetry[]>([]);

  // Modal states
  const [isMemoryModalOpen, setIsMemoryModalOpen] = useState(false);
  const [isSettingsModalOpen, setIsSettingsModalOpen] = useState(false);
  const [settingsSection, setSettingsSection] = useState<SettingsSectionId>('cortex');
  const [isLegalModalOpen, setIsLegalModalOpen] = useState(false);
  const [isOnboardingOpen, setIsOnboardingOpen] = useState<boolean>(() => {
    try {
      return localStorage.getItem('amadeus_onboarding_done') !== 'true';
    } catch {
      return false;
    }
  });
  const [spriteRevision, setSpriteRevision] = useState<number>(1);
  const [vrmRevision, setVrmRevision] = useState<number>(1);
  const [live2dRevision, setLive2dRevision] = useState<number>(1);
  const [previewAttachment, setPreviewAttachment] = useState<PreviewableAttachment | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [desktopUpdate, setDesktopUpdate] = useState<DesktopUpdateInfo | null>(null);
  const [dismissedUpdateVer, setDismissedUpdateVer] = useState<string>(() => {
    try {
      return localStorage.getItem('amadeus_dismissed_update_v1') || '';
    } catch {
      return '';
    }
  });

  useEffect(() => {
    const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
    if (!bridge?.getUpdateInfo || !bridge?.onUpdateAvailable) return;
    let active = true;
    const unsub = bridge.onUpdateAvailable((info) => {
      if (active && info?.available) setDesktopUpdate(info);
    });
    void bridge.getUpdateInfo().then((initial) => {
      if (active && initial?.available) setDesktopUpdate(initial);
    });
    return () => {
      active = false;
      unsub();
    };
  }, []);

  const visibleDesktopUpdate =
    desktopUpdate?.available &&
    desktopUpdate.latestVersion &&
    desktopUpdate.latestVersion !== dismissedUpdateVer
      ? desktopUpdate
      : null;

  const handleOpenUpdateRelease = useCallback(() => {
    const url = visibleDesktopUpdate?.releaseUrl;
    if (!url) return;
    void window.amadeusDesktop?.openReleaseUrl?.(url);
  }, [visibleDesktopUpdate]);

  const handleDismissUpdate = useCallback(() => {
    const ver = visibleDesktopUpdate?.latestVersion;
    if (!ver) return;
    setDismissedUpdateVer(ver);
    try {
      localStorage.setItem('amadeus_dismissed_update_v1', ver);
    } catch {
      // Ignore storage errors
    }
  }, [visibleDesktopUpdate]);

  const handleSpritesUpdated = useCallback((status: SpritesStatusSnapshot) => {
    configureSpriteRuntime({
      backendBaseUrl: BACKEND_URL,
      activePackId: status.active_pack_id,
      revision: status.revision,
      depthCount: status.depth_count ?? 0,
      customManifest: status.active_manifest ?? null,
    });
    if (typeof status.lipsync_model_installed === 'boolean') {
      SpeechService.setLipSync2dAvailable(status.lipsync_model_installed);
    }
    setSpriteRevision(status.revision);
  }, []);

  const settings = usePersistedSettings({
    backendHealth,
    affectState,
    setIsSpeaking,
    setTtfaMs,
    setErrorNotice,
  });

  const {
    activePersonaId,
    handleSelectPersona,
    viewMode,
    isSidebarOpen,
    setIsSidebarOpen,
    apiKey,
    aiStatus,
    setAiStatus,
    llmSettings,
    voiceSettings,
    defaultCamera,
    avatarRenderer,
    speechDriverPreference,
    scanlines,
    vrmHukeStyle,
    showEmotionHud,
    showThinkingBubble,
    uiLang,
    convLang,
    t,
    canonicalJp,
    langOpts,
    serverLlmProvider,
    modelOptions,
    modelNotice,
    setModelNotice,
    currentModel,
    setCurrentModel,
    handleSaveLlmSettings,
    handleSelectModel,
    handleSaveDefaultCamera,
    handleSelectAvatarRenderer,
    handleSelectSpeechDriver,
    handleSwitchViewMode,
    handleToggleSidebar,
    handleSaveApiKey,
    handleSaveVoiceSettings,
    handleToggleScanlines,
    handleToggleVrmHukeStyle,
    handleToggleEmotionHud,
    handleToggleThinkingBubble,
    handleToggleStream,
    handleToggleMicMode,
    handleSelectUiLang,
    handleSelectConvLang,
    buildSpeakOptions,
    getConvSpeakFallback,
    speak,
  } = settings;

  const {
    activeToolStatus,
    setActiveToolStatus,
    sessionPendingApprovals,
    setSessionPendingApprovals,
    hydrateCognitiveState,
    handleDismissApproval,
    handleApproveTool,
    handleRejectTool,
  } = useToolApprovals({
    sessionId,
    personaId: activePersonaId,
    sessionIdRef,
    mountedRef,
    convLang,
    history,
    setHistory,
    setSessions,
    setAffectState,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    speak,
  });

  // Auto-dismiss real-time learning toast after 5s
  useEffect(() => {
    if (!learnedNotification) return;
    const id = window.setTimeout(() => setLearnedNotification(null), 5000);
    return () => window.clearTimeout(id);
  }, [learnedNotification]);

  // Unified turn/stream/timer reset (replaces 4× duplicated teardown blocks)
  const resetActiveTurn = useCallback((stopMic = false) => {
    activeTurnIdRef.current += 1;
    BackendService.cancelChatStream();
    idleStageRef.current = 0;
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }
    if (leadTransitionTimerRef.current !== null) {
      window.clearTimeout(leadTransitionTimerRef.current);
      leadTransitionTimerRef.current = null;
    }
    SpeechService.stopSpeaking();
    if (stopMic) SpeechService.stopListening(true);
    setIsSpeaking(false);
    setIsProcessing(false);
    setActiveToolStatus(null);
    setErrorNotice(null);
  }, [setActiveToolStatus]);

  const handleOpenSettingsWithSection = useCallback((section: SettingsSectionId = 'cortex') => {
    setSettingsSection(section);
    setIsSettingsModalOpen(true);
  }, []);

  const handleStopSpeaking = useCallback(() => {
    SpeechService.stopSpeaking();
    setIsSpeaking(false);
  }, []);

  const refreshPersonaMemories = useCallback(
    async (precheckedHealth?: BackendHealth | null, targetPersonaId?: string) => {
      const health = precheckedHealth !== undefined ? precheckedHealth : await BackendService.checkHealth();
      if (!mountedRef.current) return;
      setBackendHealth(health);
      if (health) {
        setBackendState('online');
      } else if (wasBackendOnlineRef.current) {
        setBackendState('offline');
      }
      if (!health) return;

      const pid = targetPersonaId || activePersonaId;
      const [remotePersona, remoteMemories, remoteCatalog] = await Promise.all([
        BackendService.getPersona(pid),
        BackendService.getMemories({ personaId: pid }).catch(() => []),
        BackendService.listPersonas().catch(() => []),
      ]);
      if (!mountedRef.current) return;
      if (remoteCatalog.length > 0) {
        setPersonas(remoteCatalog);
        if (!remotePersona && !remoteCatalog.some((p) => p.id === pid)) {
          SessionCache.setActivePersona('amadeus_kurisu');
          handleSelectPersona('amadeus_kurisu');
        }
      }

      const basePersona = remotePersona ?? DEFAULT_PERSONA_STUB;
      if (remoteMemories.length > 0) {
        const canonicalKeywords = new Map(
          basePersona.memories.map((m) => [m.id, m.triggerKeywords])
        );
        const hydrated = remoteMemories.map((m) => ({
          ...m,
          triggerKeywords:
            m.triggerKeywords && m.triggerKeywords.length > 0
              ? m.triggerKeywords
              : canonicalKeywords.get(m.id) || [],
        }));
        setPersona({ ...basePersona, memories: hydrated });
      } else {
        setPersona(basePersona);
      }
    },
    [activePersonaId, handleSelectPersona]
  );

  const handleOpenMemoryModal = useCallback(() => {
    setIsMemoryModalOpen(true);
    void refreshPersonaMemories(backendHealth ?? undefined, activePersonaId);
  }, [refreshPersonaMemories, backendHealth, activePersonaId]);

  const hydrateOnlineBackend = useCallback(
    (health: BackendHealth, langOverride?: string) => {
      if (!mountedRef.current) return;
      wasBackendOnlineRef.current = true;
      setBackendHealth(health);
      setBackendState('online');
      setErrorNotice((prev) => (prev === t.appNotices.backendOffline ? null : prev));
      if (bootRetryTimerRef.current !== null) {
        window.clearTimeout(bootRetryTimerRef.current);
        bootRetryTimerRef.current = null;
      }

      const targetSessionId = sessionIdRef.current;
      void refreshPersonaMemories(health, activePersonaId);
      const effectiveLang = normalizeAppLang(langOverride || uiLang);
      void hydrateCognitiveState(effectiveLang, targetSessionId, activePersonaId);
      BackendService.listSessions(activePersonaId).then((remoteSessions) => {
        if (!mountedRef.current || remoteSessions === null || SessionCache.getActivePersona() !== activePersonaId) return;
        const { sessions: synced, activeCleared, freshSessionId } = SessionCache.syncRemoteSessions(
          remoteSessions,
          activePersonaId
        );
        setSessions(synced);
        if (activeCleared && freshSessionId && sessionIdRef.current === targetSessionId) {
          sessionIdRef.current = freshSessionId;
          setSessionId(freshSessionId);
          setHistory([]);
          setCurrentSubtitle('');
        }
      });
    },
    [refreshPersonaMemories, hydrateCognitiveState, activePersonaId, uiLang, t.appNotices.backendOffline]
  );

  const hydrateOnlineBackendRef = useRef(hydrateOnlineBackend);
  hydrateOnlineBackendRef.current = hydrateOnlineBackend;

  const handleRetryBackend = useCallback(async (opts?: { silent?: boolean }) => {
    if (bootRetryTimerRef.current !== null) {
      window.clearTimeout(bootRetryTimerRef.current);
      bootRetryTimerRef.current = null;
    }
    if (!opts?.silent) {
      setBackendState('starting');
    }
    const health = await BackendService.checkHealth(true);
    if (!mountedRef.current) return;
    if (health) {
      hydrateOnlineBackend(health);
    } else {
      setBackendHealth(null);
      if (sidecarStateRef.current === 'starting' && opts?.silent) {
        setBackendState('starting');
      } else {
        setBackendState('offline');
        if (!opts?.silent) {
          setErrorNotice(t.appNotices.backendOffline);
        }
      }
    }
  }, [hydrateOnlineBackend, t.appNotices.backendOffline]);

  const handleSwitchPersona = useCallback(
    async (nextPersonaId: string) => {
      if (!nextPersonaId || nextPersonaId === activePersonaId) return;
      resetActiveTurn(false);
      if (history.length > 0) {
        SessionCache.saveActiveSession(sessionId, history, false, activePersonaId);
        void BackendService.closeSession(sessionId);
      }
      SessionCache.setActivePersona(nextPersonaId);
      handleSelectPersona(nextPersonaId);
      setRecalledMemoryIds([]);
      setCurrentEmotion('neutral');
      setCurrentPose('default');
      setCurrentCamera('closeup');

      const freshSessionId = SessionCache.archiveAndStartNewSession([], true, nextPersonaId);
      sessionIdRef.current = freshSessionId;
      setSessionId(freshSessionId);
      setHistory([]);
      setCurrentSubtitle('');
      setSessions(SessionCache.getSessionLogs(nextPersonaId));

      if (backendHealth) {
        void refreshPersonaMemories(backendHealth, nextPersonaId);
        void hydrateCognitiveState(uiLang, freshSessionId, nextPersonaId);
        BackendService.listSessions(nextPersonaId).then((remoteSessions) => {
          if (!mountedRef.current || remoteSessions === null || SessionCache.getActivePersona() !== nextPersonaId) return;
          const { sessions: synced } = SessionCache.syncRemoteSessions(remoteSessions, nextPersonaId);
          setSessions(synced);
        });
      }
    },
    [
      activePersonaId,
      backendHealth,
      handleSelectPersona,
      history,
      hydrateCognitiveState,
      refreshPersonaMemories,
      resetActiveTurn,
      sessionId,
      uiLang,
    ]
  );

  const handlePersonasUpdated = useCallback(
    async (deletedPersonaId?: string) => {
      const remoteCatalog = await BackendService.listPersonas().catch(() => []);
      if (!mountedRef.current) return;
      if (remoteCatalog.length > 0) setPersonas(remoteCatalog);
      if (deletedPersonaId && deletedPersonaId === activePersonaId) {
        await handleSwitchPersona('amadeus_kurisu');
      }
    },
    [activePersonaId, handleSwitchPersona]
  );

  // Keep backendState aligned if a runtime chat turn later reports backend offline
  useEffect(() => {
    if (backendHealth) {
      wasBackendOnlineRef.current = true;
      setBackendState('online');
    } else if (wasBackendOnlineRef.current) {
      setBackendState('offline');
    }
  }, [backendHealth]);

  // Boot health check (fast ~400ms polling during boot window; never flashes Offline while starting)
  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    const isDesktopBoot = typeof window !== 'undefined' && Boolean(window.amadeusDesktop?.isDesktop);
    const bootStartedAt = Date.now();
    const bootWindowMs = isDesktopBoot ? DESKTOP_BOOT_TIMEOUT_MS : WEB_BOOT_WINDOW_MS;
    preloadPrimarySprites('closeup');

    const probeBackend = (postBootAttempt: number) => {
      BackendService.checkHealth(true).then((health) => {
        if (cancelled || !mountedRef.current) return;
        if (health) {
          let bootLang = 'pt';
          try {
            bootLang = localStorage.getItem('amadeus_ui_lang') || 'pt';
          } catch {}
          hydrateOnlineBackendRef.current(health, bootLang);
          return;
        }

        // In Electron, stop polling immediately if sidecar already failed or stopped
        if (sidecarStateRef.current === 'error' || sidecarStateRef.current === 'stopped') {
          setBackendHealth(null);
          setBackendState('offline');
          return;
        }

        const elapsed = Date.now() - bootStartedAt;
        if (elapsed < bootWindowMs) {
          setBackendState('starting');
          bootRetryTimerRef.current = window.setTimeout(() => {
            bootRetryTimerRef.current = null;
            if (!cancelled && mountedRef.current && backendStateRef.current !== 'online') {
              probeBackend(0);
            }
          }, BOOT_FAST_POLL_MS);
        } else {
          setBackendHealth(null);
          setBackendState('offline');
          if (postBootAttempt < POST_BOOT_RETRY_DELAYS_MS.length) {
            bootRetryTimerRef.current = window.setTimeout(() => {
              bootRetryTimerRef.current = null;
              if (!cancelled && mountedRef.current && backendStateRef.current !== 'online') {
                probeBackend(postBootAttempt + 1);
              }
            }, POST_BOOT_RETRY_DELAYS_MS[postBootAttempt]);
          }
        }
      });
    };

    probeBackend(0);
    return () => {
      cancelled = true;
      mountedRef.current = false;
      activeTurnIdRef.current += 1;
      BackendService.cancelChatStream();
      SpeechService.stopSpeaking();
      SpeechService.stopListening(true);
      if (bootRetryTimerRef.current !== null) {
        window.clearTimeout(bootRetryTimerRef.current);
        bootRetryTimerRef.current = null;
      }
      if (leadTransitionTimerRef.current !== null) {
        window.clearTimeout(leadTransitionTimerRef.current);
        leadTransitionTimerRef.current = null;
      }
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
    };
  }, []);

  // Hydrate Sprite Studio runtime & hot-reload state when backend comes online
  useEffect(() => {
    if (!backendHealth) return;
    let active = true;
    void BackendService.getSpritesStatus(false).then((st) => {
      if (active && st && mountedRef.current) {
        handleSpritesUpdated(st);
      }
    });
    void modelHubMonitor.refreshCatalog(false, { silent: true });
    return () => {
      active = false;
    };
  }, [backendHealth, handleSpritesUpdated]);

  // Sync with Electron desktop sidecar lifecycle (keeps 'starting' during boot; instant hydration on 'ready')
  useEffect(() => {
    const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
    if (!bridge) return;
    let active = true;
    const handleSidecarStatus = (status: AmadeusSidecarStatus) => {
      if (!active || !mountedRef.current) return;
      sidecarStateRef.current = status.state;
      if (status.state === 'starting') {
        if (backendStateRef.current !== 'online') {
          setBackendState('starting');
        }
      } else if (status.state === 'ready') {
        if (backendStateRef.current !== 'online') {
          void handleRetryBackend({ silent: true });
        }
      } else if (status.state === 'error' || status.state === 'stopped') {
        if (bootRetryTimerRef.current !== null) {
          window.clearTimeout(bootRetryTimerRef.current);
          bootRetryTimerRef.current = null;
        }
        setBackendHealth(null);
        setBackendState('offline');
        if (status.state === 'error' && status.error) {
          const logHint = status.logPath ? ` (${status.logPath})` : '';
          setErrorNotice(`${status.error}${logHint}`);
        }
      }
    };
    const unsubscribe = bridge.onSidecarStatus(handleSidecarStatus);
    void bridge.getSidecarStatus().then((st) => {
      if (st) handleSidecarStatus(st);
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, [handleRetryBackend]);

  const handleDocumentExtractStart = useCallback(() => {
    if (!voiceSettings.enabled || !voiceSettings.microFillersEnabled) return () => {};
    let cancelled = false;
    const ctrl = new AbortController();
    const speakOpts = buildSpeakOptions();
    const variant = Math.floor(Math.random() * 3);
    const timer = window.setTimeout(() => {
      if (cancelled) return;
      SpeechService.fetchCachedFiller(speakOpts, variant, ctrl.signal, 'document_extract')
        .then((res) => {
          if (!res || cancelled) return;
          const sp = SpeechService.createSentenceSpeaker(speakOpts);
          sp.enqueueCachedResponse(res);
        })
        .catch(() => {});
    }, 650);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [buildSpeakOptions, voiceSettings.enabled, voiceSettings.microFillersEnabled]);

  const vision = useVision({
    callState,
    apiKey,
    serverLlmProvider,
    anyModalOpen:
      isMemoryModalOpen ||
      isSettingsModalOpen ||
      isLegalModalOpen ||
      isOnboardingOpen ||
      Boolean(previewAttachment),
    onDocumentExtractStart: handleDocumentExtractStart,
  });

  // Keep VisionStatus synced when Model Hub vision packs finish downloading with SettingsModal closed
  useEffect(() => {
    return modelHubMonitor.onVisionStatusRefreshed((st) => {
      if (mountedRef.current) {
        vision.applyVisionStatus(st);
      }
    });
  }, [vision.applyVisionStatus]);

  const desktopSensors = useDesktopSensors({
    callState,
    backendHealth,
    autoPauseGames: llmSettings.autoPauseGames !== false,
    musicSensorEnabled: llmSettings.musicSensorEnabled !== false,
  });

  // Keep live callbacks in a ref so EventSource never tears down when affectState/speak updates
  const mcpEventHandlersRef = useRef({
    speak,
    voiceEnabled: voiceSettings.enabled,
    autoSpeak: voiceSettings.autoSpeak,
    isGamePaused: desktopSensors.isGamePaused,
    refreshPersonaMemories,
    activePersonaId,
    learnedPrefix: t.appNotices.learnedToastPrefix,
  });
  mcpEventHandlersRef.current = {
    speak,
    voiceEnabled: voiceSettings.enabled,
    autoSpeak: voiceSettings.autoSpeak,
    isGamePaused: desktopSensors.isGamePaused,
    refreshPersonaMemories,
    activePersonaId,
    learnedPrefix: t.appNotices.learnedToastPrefix,
  };

  // Live SSE bridge for external `amadeus-mcp` events (opt-in only; speaks alerts, updates mood & memories)
  const isBackendOnline = Boolean(backendHealth);
  useEffect(() => {
    if (!isBackendOnline) return;
    let active = true;
    void BackendService.getAffectState(uiLang, activePersonaId).then((next) => {
      if (active && mountedRef.current && next) setAffectState(next);
    });
    return () => {
      active = false;
    };
  }, [isBackendOnline, uiLang, activePersonaId]);

  useEffect(() => {
    if (!isBackendOnline) return;
    let active = true;
    let unsub: (() => void) | null = null;

    const connectIfEnabled = (enabled: boolean) => {
      unsub?.();
      unsub = null;
      if (!active || !enabled) return;
      unsub = BackendService.subscribeMcpServerEvents(
        (ev) => {
          if (!active) return;
          const p = ev.payload || {};
          const live = mcpEventHandlersRef.current;
          if (ev.kind === 'mood_updated') {
            if (typeof p.emotion === 'string' && p.emotion) {
              setCurrentEmotion(p.emotion as Emotion);
            }
            if (p.affectState && typeof p.affectState === 'object') {
              setAffectState(p.affectState as AffectState);
            }
          } else if (ev.kind === 'memory_added') {
            const title = typeof p.title === 'string' ? p.title.trim() : '';
            if (title) {
              setLearnedNotification(`${live.learnedPrefix}: ${title}`);
              setMemoryPulse((n) => n + 1);
            }
            void live.refreshPersonaMemories(undefined, live.activePersonaId);
          } else if (ev.kind === 'speak_alert') {
            const alertText = typeof p.text === 'string' ? p.text.trim() : '';
            if (!alertText) return;
            const alertEmotion = (typeof p.emotion === 'string' && p.emotion ? p.emotion : 'neutral') as Emotion;
            setCurrentEmotion(alertEmotion);
            setCurrentSubtitle(alertText);
            setHistory((prev) => [
              ...prev,
              {
                id: `mcp_alert_${ev.id}_${Date.now()}`,
                sender: 'amadeus',
                content: alertText,
                emotion: alertEmotion,
                timestamp: Date.now(),
              },
            ]);
            if (live.voiceEnabled && live.autoSpeak && !live.isGamePaused) {
              live.speak(alertText, alertEmotion);
            }
          }
        },
        () => {
          unsub = null;
        }
      );
    };

    void BackendService.getMcpServerConfig().then((res) => {
      if (active && res?.config?.enabled) {
        connectIfEnabled(true);
      }
    });

    const onCfgChanged = (e: Event) => {
      const detail = (e as CustomEvent<{ enabled?: boolean }>).detail;
      connectIfEnabled(Boolean(detail?.enabled));
    };
    window.addEventListener('amadeus:mcp-server-config-changed', onCfgChanged);

    return () => {
      active = false;
      window.removeEventListener('amadeus:mcp-server-config-changed', onCfgChanged);
      unsub?.();
    };
  }, [isBackendOnline]);

  const { handleSendMessage, triggerCallGreeting, buildVoiceDuplexChatRequest } = useChatTurn({
    sessionId,
    personaId: activePersonaId,
    sessionIdRef,
    activeTurnIdRef,
    mountedRef,
    lastUserSentRef,
    leadTransitionTimerRef,
    idleStageRef,
    idleTimerRef,
    history,
    setHistory,
    setSessions,
    apiKey,
    currentModel,
    setCurrentModel,
    modelOptions,
    llmSettings,
    voiceSettings,
    canonicalJp,
    langOpts,
    isProcessing,
    setIsProcessing,
    setIsSpeaking,
    setLearnedNotification,
    setErrorNotice,
    setActiveToolStatus,
    setSessionPendingApprovals,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setCurrentSubtitle,
    setTtfaMs,
    setLastTurnTelemetry,
    setTurnTelemetryHistory,
    setRecalledMemoryIds,
    setMemoryPulse,
    setAffectState,
    setAiStatus,
    setModelNotice,
    backendHealth,
    setBackendHealth,
    refreshPersonaMemories,
    buildSpeakOptions,
    getConvSpeakFallback,
    speak,
    learnedToastPrefix: t.appNotices.learnedToastPrefix,
    connectionErrorMsg: t.appNotices.connectionError,
    backendOfflineMsg: t.appNotices.backendOffline,
    hasPendingAttachments: vision.hasPendingAttachments,
    prepareTurnVisionPayload: vision.prepareTurnVisionPayload,
    nowPlaying: desktopSensors.nowPlaying,
  });

  const handleAcceptCall = useCallback(() => {
    idleStageRef.current = 0;
    setCallState('connected');
    if (history.length === 0) {
      void triggerCallGreeting(sessionId, true);
    } else {
      const lastMsg = [...history].reverse().find((m) => m.sender === 'amadeus');
      if (lastMsg) {
        setCurrentSubtitle(lastMsg.content);
        setCurrentEmotion(lastMsg.emotion || 'neutral');
        setCurrentPose(
          lastMsg.pose || (lastMsg.emotion === 'thinking' ? 'crossed_arms' : 'default')
        );
      }
    }
  }, [history, sessionId, triggerCallGreeting]);

  const {
    isListening,
    setIsListening,
    isTranscribing,
    interimTranscript,
    setInterimTranscript,
    micError,
    setMicError,
    handleToggleMic,
    backchannelRef,
  } = useVoiceInput({
    callState,
    voiceSettings,
    convLang,
    sessionId,
    personaId: activePersonaId,
    canonicalVoice: langOpts.canonicalVoice,
    mediaPlaying: desktopSensors.media?.status === 'playing',
    apiKey,
    isBackendOnline: Boolean(backendHealth),
    isProcessing,
    anyModalOpen: isMemoryModalOpen || isSettingsModalOpen || isLegalModalOpen || isOnboardingOpen,
    micUnsupportedMsg: t.appNotices.micUnsupported,
    onAcceptCall: handleAcceptCall,
    onTranscript: handleSendMessage,
    buildVoiceDuplexChatRequest,
    setCurrentEmotion,
  });

  const isCoPilotActive =
    callState === 'connected' &&
    !vision.isPaused &&
    vision.visionSettings.proactiveMode !== 'off' &&
    (vision.screenActive || (vision.visionSettings.proactiveIncludeCamera && vision.cameraActive));

  const pomodoro = usePomodoro({
    callState,
    sessionId,
    personaId: activePersonaId,
    sessionIdRef,
    mountedRef,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setAffectState,
    setHistory,
    setSessions,
    speak,
  });

  useIdleInitiative({
    callState,
    sessionId,
    personaId: activePersonaId,
    sessionIdRef,
    activeTurnIdRef,
    mountedRef,
    idleStageRef,
    idleTimerRef,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    isProcessing,
    isSpeaking,
    isListening,
    isTranscribing,
    interimTranscript,
    suppressForCoPilot: isCoPilotActive || desktopSensors.isGamePaused || pomodoro.isFocusActive,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setAffectState,
    setHistory,
    setSessions,
    speak,
  });

  const { proactivePausedReason, proactiveStatus, triggerManualProactiveCheck } = useVisionCoPilot({
    callState,
    sessionId,
    personaId: activePersonaId,
    sessionIdRef,
    activeTurnIdRef,
    mountedRef,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    isProcessing,
    isSpeaking,
    isListening,
    isTranscribing,
    interimTranscript,
    visionSettings: vision.visionSettings,
    effectiveCloudProvider: vision.effectiveCloudProvider,
    screenActive: vision.screenActive,
    cameraActive: vision.cameraActive,
    screenOwner: vision.screenOwner,
    cameraOwner: vision.cameraOwner,
    isPaused: vision.isPaused || desktopSensors.isGamePaused,
    frameSource: vision.frameSource,
    buildVisionRequestConfig: vision.buildVisionRequestConfig,
    onFrameSent: vision.markFrameSent,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setAffectState,
    setHistory,
    setSessions,
    speak,
  });

  const historyLenRef = useRef<number>(history.length);
  historyLenRef.current = history.length;

  useEffect(() => {
    const onPageHide = () => {
      const sid = sessionIdRef.current;
      if (sid && historyLenRef.current > 0) {
        void BackendService.closeSession(sid);
      }
    };
    window.addEventListener('pagehide', onPageHide);
    return () => window.removeEventListener('pagehide', onPageHide);
  }, []);

  const handleCycleProactiveMode = useCallback(() => {
    const cur = vision.visionSettings.proactiveMode;
    const next = cur === 'off' ? 'voice' : cur === 'voice' ? 'silent' : 'off';
    vision.updateVisionSettings({ proactiveMode: next });
  }, [vision]);

  const handleNewSession = (skipArchive: boolean = false) => {
    resetActiveTurn(false);
    if (!skipArchive && history.length > 0) {
      SessionCache.saveActiveSession(sessionId, history, false);
      void BackendService.closeSession(sessionId);
    }
    const newSessionId = SessionCache.archiveAndStartNewSession(history, skipArchive);
    sessionIdRef.current = newSessionId;
    setSessionId(newSessionId);
    if (backendHealth) void hydrateCognitiveState(uiLang, newSessionId);
    void triggerCallGreeting(newSessionId, false);
  };

  const handleSelectSession = async (selectedId: string) => {
    if (selectedId === sessionId) return;
    const expectedFromId = sessionId;
    resetActiveTurn(false);

    if (history.length > 0) {
      SessionCache.saveActiveSession(sessionId, history, false);
      void BackendService.closeSession(sessionId);
    }

    let loaded = SessionCache.loadSession(selectedId);
    if (!loaded || loaded.length === 0) {
      loaded = await BackendService.getSessionMessages(selectedId);
      if (!mountedRef.current || sessionIdRef.current !== expectedFromId) return;
      if (loaded && loaded.length > 0) {
        SessionCache.saveActiveSession(selectedId, loaded, false);
      }
    }

    if (loaded && loaded.length > 0) {
      sessionIdRef.current = selectedId;
      setSessionId(selectedId);
      setHistory(loaded);
      setSessions(SessionCache.getSessionLogs());
      if (backendHealth) void hydrateCognitiveState(uiLang, selectedId);
      const lastAi = [...loaded].reverse().find((m) => m.sender === 'amadeus');
      if (lastAi) {
        setCurrentSubtitle(lastAi.content);
        setCurrentEmotion(lastAi.emotion || 'neutral');
        setCurrentPose(lastAi.pose || 'default');
      }
    }
  };

  const handleDeleteSession = (delId: string) => {
    SessionCache.deleteSession(delId);
    BackendService.deleteSession(delId);
    setSessions(SessionCache.getSessionLogs());
    if (sessionId === delId) {
      handleNewSession(true);
    }
  };

  const { isDesktop, handleToggleCompanionMode } = useDesktopCompanion({
    callState,
    personaId: activePersonaId,
    personaName: persona.name,
    emotion: currentEmotion,
    pose: currentPose,
    camera: currentCamera,
    cameraMode: defaultCamera,
    spriteRevision,
    vrmRevision,
    live2dRevision,
    avatarRenderer,
    affectState,
    isSpeaking,
    isListening,
    isTranscribing,
    isProcessing,
    subtitle: currentSubtitle,
    interimTranscript,
    micError,
    uiLang,
    showEmotionHud,
    screenActive: vision.screenActive,
    visionPaused: vision.isPaused,
    proactiveMode: vision.visionSettings.proactiveMode,
    proactiveChecking: proactiveStatus.state === 'checking',
    isGamePaused: desktopSensors.isGamePaused,
    nowPlaying: desktopSensors.nowPlaying,
    pomodoro: pomodoro.isActive
      ? {
          phase: pomodoro.state.phase,
          clock: pomodoro.formattedClock,
          isPaused: pomodoro.state.isPaused,
        }
      : null,
    onAcceptCall: handleAcceptCall,
    onToggleMic: handleToggleMic,
    onStopSpeaking: handleStopSpeaking,
    onSendMessage: handleSendMessage,
    onReactScreen: triggerManualProactiveCheck,
    onCycleProactive: handleCycleProactiveMode,
  });

  const handleEndCall = () => {
    resetActiveTurn(true);
    setIsListening(false);
    setInterimTranscript('');
    if (history.length > 0) {
      void BackendService.closeSession(sessionId);
    }
    setCallState('disconnected');
  };

  if (callState === 'incoming') {
    return (
      <IncomingCallScreen
        lang={uiLang}
        persona={persona}
        isFirstRun={isOnboardingOpen}
        onChangeUiLang={(code) => {
          handleSelectUiLang(code);
          handleSelectConvLang(code);
        }}
        onAccept={handleAcceptCall}
        onDecline={() => setCallState('disconnected')}
        scanlines={scanlines}
        spriteRevision={spriteRevision}
        backendState={backendState}
      />
    );
  }

  if (callState === 'disconnected') {
    return (
      <div className="relative w-full min-h-[100dvh] flex flex-col items-center justify-center p-4 sm:p-6 bg-[#09090b] font-mono text-center select-none overflow-y-auto">
        <LabBackground scanlines={scanlines} />
        <div className="p-6 sm:p-8 border border-amber-900/60 bg-[#0d0c0e]/95 max-w-md w-full space-y-5 shadow-[0_0_35px_rgba(0,0,0,0.9)] z-10">
          <div className="w-12 h-12 rounded-full border border-rose-500/60 bg-rose-950/50 text-rose-400 mx-auto flex items-center justify-center">
            <Phone className="w-6 h-6 rotate-[135deg]" />
          </div>
          <div className="engraved-heading text-rose-400 font-bold text-lg tracking-widest">
            {t.disconnected.title}
          </div>
          <div className="text-xs text-zinc-400 font-sans">{t.disconnected.desc}</div>
          <button
            onClick={() => setCallState('incoming')}
            className="copper-capsule w-full py-3 text-amber-200 font-bold text-xs hover:text-white transition-all flex items-center justify-center gap-2"
          >
            <Phone className="w-4 h-4 text-orange-400" />
            <span className="engraved-serif tracking-widest">{t.disconnected.reconnectBtn}</span>
          </button>
        </div>
      </div>
    );
  }

  const latestAmadeusMsg =
    history.length > 0 && history[history.length - 1].sender === 'amadeus'
      ? history[history.length - 1]
      : null;
  const isThinking = isProcessing && Boolean(latestAmadeusMsg?.thinking);
  const isToolRunning = activeToolStatus?.status === 'running';
  const isVisionChecking = proactiveStatus.state === 'checking';

  return (
    <div
      className="relative w-full h-[100dvh] min-h-0 flex flex-col justify-between bg-[#09090b] overflow-hidden select-none font-mono"
      onDragOver={(e) => {
        if (e.dataTransfer?.types?.includes('Files')) {
          e.preventDefault();
          setIsDraggingFile(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingFile(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDraggingFile(false);
        if (e.dataTransfer?.files && e.dataTransfer.files.length > 0) {
          void vision.addFiles(e.dataTransfer.files);
        }
      }}
    >
      <LabBackground scanlines={scanlines} />

      {isDraggingFile && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm border-2 border-dashed border-orange-400 flex flex-col items-center justify-center gap-3 pointer-events-none">
          <Upload className="w-10 h-10 text-orange-400 animate-bounce" />
          <div className="engraved-heading text-sm text-amber-100 uppercase tracking-widest">
            {t.vision.dropzoneTitle}
          </div>
          <div className="text-xs text-zinc-400 font-sans">{t.vision.dropzoneHint}</div>
        </div>
      )}

      <CallHeader
        lang={uiLang}
        uiLang={uiLang}
        convLang={convLang}
        viewMode={viewMode}
        onSwitchViewMode={handleSwitchViewMode}
        scanlines={scanlines}
        onToggleScanlines={() => handleToggleScanlines()}
        onToggleSidebar={handleToggleSidebar}
        isCalling={true}
        aiStatus={aiStatus}
        personaName={persona.name}
        onNewCall={() => handleNewSession()}
        backendHealth={backendHealth}
        backendState={backendState}
        onRetryBackend={() => void handleRetryBackend()}
        onOpenLegal={() => setIsLegalModalOpen(true)}
        voiceSettings={voiceSettings}
        llmSettings={llmSettings}
        onOpenSettingsWithSection={handleOpenSettingsWithSection}
        ttfaMs={ttfaMs}
        lastTurnTelemetry={lastTurnTelemetry}
        onChangeUiLang={handleSelectUiLang}
        onChangeConvLang={handleSelectConvLang}
        onToggleCanonicalJp={() =>
          handleSaveVoiceSettings({ ...voiceSettings, canonicalJpVoice: !voiceSettings.canonicalJpVoice })
        }
        visionLive={vision.screenActive || vision.cameraActive}
        visionModeLabel={
          vision.visionSettings.engineMode === 'local'
            ? 'LOCAL'
            : vision.visionSettings.engineMode === 'dedicated_cloud'
              ? 'DEDIC.'
              : 'AUTO'
        }
        onToggleCompanionMode={isDesktop ? handleToggleCompanionMode : undefined}
        isGamePaused={desktopSensors.isGamePaused}
        nowPlaying={desktopSensors.nowPlaying}
        pomodoro={pomodoro}
        updateInfo={visibleDesktopUpdate}
        onOpenUpdateRelease={handleOpenUpdateRelease}
        onDismissUpdate={handleDismissUpdate}
      />

      {vision.visionError && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-50 w-full max-w-2xl px-3 sm:px-4">
          <div className="flex items-start gap-2 p-2.5 rounded border border-amber-500/50 bg-[#261505]/95 text-amber-200 text-xs font-sans shadow-lg">
            <Eye className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
            <span className="flex-1 min-w-0 break-words">{vision.visionError}</span>
            <button onClick={() => vision.setVisionError(null)} className="shrink-0 hover:text-white" aria-label="Dismiss">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {micError && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-50 w-full max-w-2xl px-3 sm:px-4">
          <div className="flex items-start gap-2 p-2.5 rounded border border-orange-500/50 bg-[#261505]/95 text-amber-200 text-xs font-sans shadow-lg">
            <MicOff className="w-4 h-4 shrink-0 mt-0.5 text-orange-400" />
            <span className="flex-1 min-w-0 break-words">{micError}</span>
            <button onClick={() => setMicError(null)} className="shrink-0 hover:text-white" title="Fechar aviso">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {learnedNotification && (
        <div className="absolute top-16 left-4 right-4 sm:left-auto sm:right-6 max-w-md z-50 px-3.5 py-2 rounded bg-[#1b152b] border border-purple-500 text-purple-200 text-xs shadow-[0_0_20px_rgba(168,85,247,0.4)] flex items-center gap-2 animate-bounce font-mono">
          <Sparkles className="w-4 h-4 text-purple-400 shrink-0" />
          <span className="font-bold flex-1 min-w-0 break-words">{learnedNotification}</span>
          <button
            type="button"
            onClick={() => setLearnedNotification(null)}
            className="ml-1 text-purple-300 hover:text-white shrink-0"
            aria-label="Dismiss"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <div className="flex-1 flex min-h-0 min-w-0 overflow-hidden relative z-10">
        {viewMode === 'terminal' ? (
          <>
            <AppSidebar
              lang={uiLang}
              isOpen={isSidebarOpen}
              onClose={() => setIsSidebarOpen(false)}
              sessions={sessions}
              activeSessionId={sessionId}
              onSelectSession={handleSelectSession}
              onNewSession={() => handleNewSession()}
              onDeleteSession={handleDeleteSession}
              onOpenMemory={handleOpenMemoryModal}
              onOpenSettings={() => handleOpenSettingsWithSection('cortex')}
              backendHealth={backendHealth}
        backendState={backendState}
        onRetryBackend={() => void handleRetryBackend()}
            />

            <main className="flex-1 min-w-0 min-h-0 flex flex-col justify-between overflow-hidden relative">
              <ChatFeedStream
                lang={uiLang}
                messages={history}
                isProcessing={isProcessing}
                activeToolStatus={activeToolStatus}
                pendingApprovals={sessionPendingApprovals}
                activeSessionId={sessionId}
                showEmotionHud={showEmotionHud}
                showThinkingBubble={showThinkingBubble}
                onApproveTool={handleApproveTool}
                onRejectTool={handleRejectTool}
                onDismissApproval={handleDismissApproval}
                errorNotice={errorNotice}
                onDismissError={() => setErrorNotice(null)}
                modelNotice={modelNotice}
                onDismissModelNotice={() => setModelNotice(null)}
                onReplayAudio={(text, emotion, ttsResponse) => speak(text, emotion, ttsResponse, true)}
                personaAvatarUrl={(() => {
                  const activeSummary = personas.find((p) => p.id === activePersonaId);
                  if (activeSummary?.hasAvatar) {
                    return BackendService.getPersonaAvatarUrl(activePersonaId);
                  }
                  const resolvedSprite = resolveKurisuSprite('neutral', 'closed', false, 'default', 'closeup');
                  if (spriteRevision > 0 && /^https?:\/\//i.test(resolvedSprite)) {
                    return resolvedSprite;
                  }
                  return amadeusAvatarUrl;
                })()}
                personaName={persona.name}
              />

              <PromptBar
                lang={uiLang}
                onSendMessage={handleSendMessage}
                isListening={isListening}
                onToggleMic={handleToggleMic}
                micMode={voiceSettings.micMode || 'ptt'}
                onToggleMicMode={handleToggleMicMode}
                interimTranscript={interimTranscript}
                voiceEnabled={voiceSettings.enabled}
                onToggleVoice={() => {
                  const next = !voiceSettings.enabled;
                  if (!next) handleStopSpeaking();
                  handleSaveVoiceSettings({ ...voiceSettings, enabled: next });
                }}
                isSpeaking={isSpeaking}
                onStopSpeaking={handleStopSpeaking}
                streamEnabled={Boolean(voiceSettings.stream)}
                onToggleStream={handleToggleStream}
                isQwen={(voiceSettings.engine || 'qwen3') === 'qwen3'}
                currentModel={currentModel}
                onSelectModel={handleSelectModel}
                modelOptions={modelOptions}
                onEndCall={handleEndCall}
                disabled={isProcessing}
                screenActive={vision.screenActive}
                cameraActive={vision.cameraActive}
                onToggleScreen={() => void vision.toggleScreen()}
                onToggleCamera={() => void vision.toggleCamera()}
                onAttachFiles={(files) => void vision.addFiles(files)}
                onPaste={(e) => void vision.handlePasteEvent(e)}
                pendingImages={vision.pendingImages}
                pendingTextFiles={vision.pendingTextFiles}
                isExtractingFile={vision.isExtractingFile}
                onRemovePendingImage={vision.removePendingImage}
                onRemovePendingTextFile={vision.removePendingTextFile}
                onPreviewAttachment={setPreviewAttachment}
              />
            </main>

            <CompanionPanel
              lang={uiLang}
              emotion={currentEmotion}
              pose={currentPose}
              camera={currentCamera}
              cameraMode={defaultCamera}
              onChangeCameraMode={handleSaveDefaultCamera}
              onOpenSpritesSetup={() => handleOpenSettingsWithSection('display')}
              spriteRevision={spriteRevision}
              vrmRevision={vrmRevision}
              live2dRevision={live2dRevision}
              onLive2DUpdated={(status) => setLive2dRevision(status.revision)}
              avatarRenderer={avatarRenderer}
              isProcessing={isProcessing}
              isThinking={isThinking}
              isToolRunning={isToolRunning}
              isVisionChecking={isVisionChecking}
              memoryPulse={memoryPulse}
              isSpeaking={isSpeaking}
              isListening={isListening}
              scanlines={scanlines}
              vrmHukeStyle={vrmHukeStyle}
              experimentalNeuralMotion={(llmSettings.openAniMode ?? 'off') !== 'off'}
              personaId={activePersonaId}
              personaName={persona.name}
              affectState={affectState}
              showEmotionHud={showEmotionHud}
              onToggleEmotionHud={() => handleToggleEmotionHud()}
            />
          </>
        ) : (
          <main className="flex-1 min-w-0 min-h-0 flex flex-col justify-between items-center relative overflow-hidden">
            <div className="relative flex-1 w-full min-h-0 overflow-hidden flex items-center justify-center">
              <AvatarStage
                renderer={avatarRenderer}
                lang={uiLang}
                personaId={activePersonaId}
                personaName={persona.name}
                emotion={currentEmotion}
                pose={currentPose}
                camera={currentCamera}
                cameraMode={defaultCamera}
                onChangeCameraMode={handleSaveDefaultCamera}
                onOpenSpritesSetup={() => handleOpenSettingsWithSection('display')}
                spriteRevision={spriteRevision}
                vrmRevision={vrmRevision}
                live2dRevision={live2dRevision}
                onLive2DUpdated={(status) => setLive2dRevision(status.revision)}
                isListening={isListening}
                isProcessing={isProcessing}
                affectState={affectState}
                isThinking={isThinking}
                isToolRunning={isToolRunning}
                isVisionChecking={isVisionChecking}
                cameraGazeRef={vision.cameraGazeRef}
                backchannelRef={backchannelRef}
                memoryPulse={memoryPulse}
                isSpeaking={isSpeaking}
                scanlines={scanlines}
                vrmHukeStyle={vrmHukeStyle}
                experimentalNeuralMotion={(llmSettings.openAniMode ?? 'off') !== 'off'}
                className="h-full w-full"
              />
            </div>

            <div className="w-full shrink-0 bg-gradient-to-t from-[#08090d] via-[#0c0e12]/95 to-transparent px-2.5 sm:px-4 pb-2 z-20 space-y-1.5 sm:space-y-2 max-h-[58dvh] overflow-y-auto">
              <div className="w-full max-w-5xl mx-auto">
                <AudioOscilloscope
                  lang={uiLang}
                  isActive={isSpeaking}
                  isListening={isListening}
                  className="h-9 sm:h-12 w-full"
                />
              </div>

              {sessionPendingApprovals.some((a) => a.status === 'pending') && (
                <div className="w-full max-w-5xl mx-auto space-y-2">
                  {sessionPendingApprovals
                    .filter((a) => a.status === 'pending')
                    .map((appr) => (
                      <ToolApprovalCard
                        key={appr.id}
                        approval={appr}
                        onApprove={handleApproveTool}
                        onReject={handleRejectTool}
                        onDismiss={handleDismissApproval}
                        lang={uiLang}
                        compact
                      />
                    ))}
                </div>
              )}

              <SubtitleBox
                lang={uiLang}
                speakerName={persona.name}
                text={currentSubtitle}
                emotion={currentEmotion}
                isProcessing={isProcessing}
                onTopicClick={handleSendMessage}
                showEmotionHud={showEmotionHud}
              />

              <ControlBar
                lang={uiLang}
                onSendMessage={handleSendMessage}
                isListening={isListening}
                onToggleMic={handleToggleMic}
                micMode={voiceSettings.micMode || 'ptt'}
                onToggleMicMode={handleToggleMicMode}
                interimTranscript={interimTranscript}
                voiceEnabled={voiceSettings.enabled}
                onToggleVoice={() => {
                  const next = !voiceSettings.enabled;
                  if (!next) handleStopSpeaking();
                  handleSaveVoiceSettings({ ...voiceSettings, enabled: next });
                }}
                isSpeaking={isSpeaking}
                onStopSpeaking={handleStopSpeaking}
                streamEnabled={Boolean(voiceSettings.stream)}
                onToggleStream={handleToggleStream}
                isQwen={(voiceSettings.engine || 'qwen3') === 'qwen3'}
                onOpenMemory={handleOpenMemoryModal}
                onOpenSettings={() => handleOpenSettingsWithSection('cortex')}
                onEndCall={handleEndCall}
                disabled={isProcessing}
                screenActive={vision.screenActive}
                cameraActive={vision.cameraActive}
                onToggleScreen={() => void vision.toggleScreen()}
                onToggleCamera={() => void vision.toggleCamera()}
                onAttachFiles={(files) => void vision.addFiles(files)}
                onPaste={(e) => void vision.handlePasteEvent(e)}
                pendingImages={vision.pendingImages}
                pendingTextFiles={vision.pendingTextFiles}
                isExtractingFile={vision.isExtractingFile}
                onRemovePendingImage={vision.removePendingImage}
                onRemovePendingTextFile={vision.removePendingTextFile}
                onPreviewAttachment={setPreviewAttachment}
              />
            </div>
          </main>
        )}
      </div>

      {isMemoryModalOpen && (
        <MemoryInspectorModal
          lang={uiLang}
          isOpen={isMemoryModalOpen}
          onClose={() => setIsMemoryModalOpen(false)}
          persona={persona}
          recalledMemoryIds={recalledMemoryIds}
          onMemoryAdded={refreshPersonaMemories}
          backendHealth={backendHealth}
        />
      )}

      {isSettingsModalOpen && (
        <SettingsModal
          lang={uiLang}
          uiLang={uiLang}
          onChangeUiLang={handleSelectUiLang}
          isOpen={isSettingsModalOpen}
          onClose={() => setIsSettingsModalOpen(false)}
          initialSection={settingsSection}
          apiKey={apiKey}
          onSaveApiKey={handleSaveApiKey}
          serverLlmProvider={serverLlmProvider}
          voiceSettings={voiceSettings}
          onSaveVoiceSettings={handleSaveVoiceSettings}
          llmSettings={llmSettings}
          onSaveLlmSettings={handleSaveLlmSettings}
          scanlines={scanlines}
          onToggleScanlines={handleToggleScanlines}
          vrmHukeStyle={vrmHukeStyle}
          onToggleVrmHukeStyle={handleToggleVrmHukeStyle}
          showEmotionHud={showEmotionHud}
          onToggleEmotionHud={(val) => handleToggleEmotionHud(val)}
          showThinkingBubble={showThinkingBubble}
          onToggleThinkingBubble={(val) => handleToggleThinkingBubble(val)}
          defaultCamera={defaultCamera}
          onSaveDefaultCamera={handleSaveDefaultCamera}
          avatarRenderer={avatarRenderer}
          onSelectAvatarRenderer={handleSelectAvatarRenderer}
          speechDriverPreference={speechDriverPreference}
          onSelectSpeechDriver={handleSelectSpeechDriver}
          lastTurnTelemetry={lastTurnTelemetry}
          turnTelemetryHistory={turnTelemetryHistory}
          affectState={affectState}
          onAffectReset={setAffectState}
          visionSettings={vision.visionSettings}
          onSaveVisionSettings={vision.updateVisionSettings}
          onRevokeCloudConsents={vision.revokeAllCloudConsents}
          onVisionStatusUpdated={vision.applyVisionStatus}
          activePersonaId={activePersonaId}
          personas={personas}
          onSelectPersona={(pid) => void handleSwitchPersona(pid)}
          onPersonasUpdated={(deletedId) => void handlePersonasUpdated(deletedId)}
          onSpritesUpdated={handleSpritesUpdated}
          onVrmUpdated={(status) => setVrmRevision(status.revision)}
          onLive2DUpdated={(status) => setLive2dRevision(status.revision)}
          onReopenOnboarding={() => setIsOnboardingOpen(true)}
        />
      )}

      {isOnboardingOpen && (
        <OnboardingWizard
          isOpen={isOnboardingOpen}
          onClose={() => setIsOnboardingOpen(false)}
          uiLang={uiLang}
          convLang={convLang}
          onChangeUiLang={handleSelectUiLang}
          voiceSettings={voiceSettings}
          onSaveVoiceSettings={handleSaveVoiceSettings}
          apiKey={apiKey}
          onSaveApiKey={handleSaveApiKey}
          personas={personas}
          activePersonaId={activePersonaId}
          onSelectPersona={(pid) => void handleSwitchPersona(pid)}
          onSpritesUpdated={handleSpritesUpdated}
          onOpenModelHub={() => handleOpenSettingsWithSection('models')}
        />
      )}

      <VisionPipOverlay
        screenStream={vision.screenStream}
        cameraStream={vision.cameraStream}
        screenActive={vision.screenActive}
        cameraActive={vision.cameraActive}
        screenOwner={vision.screenOwner}
        cameraOwner={vision.cameraOwner}
        symbolicStatus={vision.symbolicStatus}
        cameraPreviewEnabled={vision.cameraPreviewEnabled}
        onToggleCameraPreview={vision.toggleCameraPreview}
        isPaused={vision.isPaused}
        onTogglePause={() => {
          vision.setIsPaused((prev) => {
            const next = !prev;
            void BackendService.updatePerceptionConfig({ paused: next });
            return next;
          });
        }}
        onStopScreen={vision.stopScreen}
        onStopCamera={vision.stopCamera}
        engineMode={vision.visionSettings.engineMode}
        effectiveCloudProvider={vision.effectiveCloudProvider}
        lastFrameSentAt={vision.lastFrameSentAt}
        proactiveMode={vision.visionSettings.proactiveMode}
        proactiveStatus={proactiveStatus}
        proactivePausedReason={proactivePausedReason}
        onCycleProactiveMode={handleCycleProactiveMode}
        onReactNow={triggerManualProactiveCheck}
        lookNowArmed={vision.lookNowArmed}
        onLookNow={vision.armLookNow}
        lang={uiLang}
      />

      {vision.pendingConsent && (
        <CloudVisionConsentModal
          isOpen={Boolean(vision.pendingConsent)}
          provider={vision.pendingConsent.provider}
          onApprove={vision.approveCloudConsent}
          onConfigureLocal={() => {
            vision.dismissCloudConsent();
            vision.updateVisionSettings({ engineMode: 'local' });
            handleOpenSettingsWithSection('vision');
          }}
          onCancel={vision.dismissCloudConsent}
          lang={uiLang}
        />
      )}

      <AttachmentPreviewModal
        target={previewAttachment}
        onClose={() => setPreviewAttachment(null)}
        onRemove={(target) => {
          if (target.kind === 'image') vision.removePendingImage(target.item.id);
          else vision.removePendingTextFile(target.item.id);
        }}
        lang={uiLang}
      />

      {isDesktop && <DesktopCapturePickerModal lang={uiLang} />}

      {isLegalModalOpen && (
        <LegalNoticeModal
          lang={uiLang}
          isOpen={isLegalModalOpen}
          onClose={() => setIsLegalModalOpen(false)}
        />
      )}
    </div>
  );
};
