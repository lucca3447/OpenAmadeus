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
import { SessionCache } from './services/sessionCache';
import {
  BACKEND_URL,
  BackendService,
  BackendHealth,
  DEFAULT_PERSONA_STUB,
  type SpritesStatusSnapshot,
} from './services/backendService';
import { SpeechService } from './services/speechService';
import { CallHeader } from './components/CallHeader';
import { AmadeusSpriteView } from './components/AmadeusSpriteView';
import { configureSpriteRuntime, preloadPrimarySprites } from './services/spriteCatalog';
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
import { CloudVisionConsentModal } from './components/vision/CloudVisionConsentModal';
import { DesktopSourcePickerModal } from './components/vision/DesktopSourcePickerModal';
import { VisionPipOverlay } from './components/vision/VisionPipOverlay';
import { AttachmentPreviewModal } from './components/vision/AttachmentPreviewModal';
import type { PreviewableAttachment } from './components/vision/AttachmentTray';

import { MemoryInspectorModal } from './components/MemoryInspectorModal';
import { SettingsModal } from './components/SettingsModal';
import { LegalNoticeModal } from './components/LegalNoticeModal';
import { OnboardingWizard } from './components/onboarding/OnboardingWizard';
import { FloatingMascotView } from './components/FloatingMascotView';
import { onDesktopEvent } from './services/desktopBridge';

// Bounded cold-start retries for local FastAPI/Electron sidecar boot (non-blocking)
const BOOT_RETRY_DELAYS_MS = [1500, 3000, 5000];

export const App: React.FC = () => {
  const [isFloatingMascot, setIsFloatingMascot] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return new URLSearchParams(window.location.search).get('floating') === '1';
  });
  const [callState, setCallState] = useState<'incoming' | 'connected' | 'disconnected'>(() => {
    if (typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('floating') === '1') {
      return 'connected';
    }
    return 'incoming';
  });
  const activeTurnIdRef = useRef(0);
  const mountedRef = useRef(true);
  const lastUserSentRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });
  const leadTransitionTimerRef = useRef<number | null>(null);
  const idleStageRef = useRef<number>(0);
  const idleTimerRef = useRef<number | null>(null);
  const bootRetryTimerRef = useRef<number | null>(null);

  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [backendChecked, setBackendChecked] = useState<boolean>(false);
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
      if (typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('floating') === '1') {
        return false;
      }
      return localStorage.getItem('amadeus_onboarding_done') !== 'true';
    } catch {
      return false;
    }
  });
  const [spriteRevision, setSpriteRevision] = useState<number>(1);
  const [previewAttachment, setPreviewAttachment] = useState<PreviewableAttachment | null>(null);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  const handleSpritesUpdated = useCallback((status: SpritesStatusSnapshot) => {
    configureSpriteRuntime({
      backendBaseUrl: BACKEND_URL,
      activePackId: status.active_pack_id,
      revision: status.revision,
      customManifest: status.active_manifest ?? null,
    });
    setSpriteRevision(status.revision);
  }, []);

  // Hydrate Sprite Studio runtime & Local Offline STT availability when backend is online
  useEffect(() => {
    if (!backendHealth) return;
    void BackendService.getSpritesStatus(false).then((st) => {
      if (st && mountedRef.current) handleSpritesUpdated(st);
    });
    void BackendService.getVoiceHubCatalog(false).then((cat) => {
      if (!cat || !mountedRef.current) return;
      const localStt = cat.items.find((i) => i.id === 'whisper_local')?.installed ?? false;
      SpeechService.setLocalSttAvailable(localStt);
    });
  }, [backendHealth, handleSpritesUpdated]);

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
    scanlines,
    showEmotionHud,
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
    handleSwitchViewMode,
    handleToggleSidebar,
    handleSaveApiKey,
    handleSaveVoiceSettings,
    handleToggleScanlines,
    handleToggleEmotionHud,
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
      setBackendChecked(true);
      if (!health) return;

      const pid = targetPersonaId || activePersonaId;
      const [remotePersona, remoteMemories, remoteCatalog] = await Promise.all([
        BackendService.getPersona(pid),
        BackendService.getMemories({ personaId: pid }).catch(() => []),
        BackendService.listPersonas().catch(() => []),
      ]);
      if (!mountedRef.current) return;
      if (remoteCatalog.length > 0) setPersonas(remoteCatalog);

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
    [activePersonaId]
  );

  const handleRetryBackend = useCallback(async () => {
    if (bootRetryTimerRef.current !== null) {
      window.clearTimeout(bootRetryTimerRef.current);
      bootRetryTimerRef.current = null;
    }
    const health = await BackendService.checkHealth(true);
    if (!mountedRef.current) return;
    setBackendHealth(health);
    setBackendChecked(true);
    if (health) {
      setErrorNotice(null);
      void refreshPersonaMemories(health, activePersonaId);
      void hydrateCognitiveState(uiLang, sessionIdRef.current, activePersonaId);
      const retrySessionId = sessionIdRef.current;
      BackendService.listSessions(activePersonaId).then((remoteSessions) => {
        if (!mountedRef.current || remoteSessions === null || SessionCache.getActivePersona() !== activePersonaId) return;
        const { sessions: synced, activeCleared, freshSessionId } = SessionCache.syncRemoteSessions(
          remoteSessions,
          activePersonaId
        );
        setSessions(synced);
        if (activeCleared && freshSessionId && sessionIdRef.current === retrySessionId) {
          sessionIdRef.current = freshSessionId;
          setSessionId(freshSessionId);
          setHistory([]);
          setCurrentSubtitle('');
        }
      });
    } else {
      setErrorNotice(t.appNotices.backendOffline);
    }
  }, [refreshPersonaMemories, hydrateCognitiveState, activePersonaId, uiLang, t.appNotices.backendOffline]);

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

  // Boot health check (with bounded local-sidecar cold-start retry), sprite preload & session sync
  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    preloadPrimarySprites('closeup');

    const probeBackend = (attempt: number) => {
      BackendService.checkHealth(attempt > 0).then((health) => {
        if (cancelled || !mountedRef.current) return;
        setBackendHealth(health);
        setBackendChecked(true);
        if (health) {
          if (bootRetryTimerRef.current !== null) {
            window.clearTimeout(bootRetryTimerRef.current);
            bootRetryTimerRef.current = null;
          }
          const bootSessionId = sessionIdRef.current;
          void refreshPersonaMemories(health, activePersonaId);
          let bootLang = 'pt';
          try {
            bootLang = localStorage.getItem('amadeus_ui_lang') || 'pt';
          } catch {}
          void hydrateCognitiveState(normalizeAppLang(bootLang), bootSessionId, activePersonaId);
          BackendService.listSessions(activePersonaId).then((remoteSessions) => {
            if (cancelled || !mountedRef.current || remoteSessions === null || SessionCache.getActivePersona() !== activePersonaId) return;
            const { sessions: synced, activeCleared, freshSessionId } = SessionCache.syncRemoteSessions(
              remoteSessions,
              activePersonaId
            );
            setSessions(synced);
            if (activeCleared && freshSessionId && sessionIdRef.current === bootSessionId) {
              sessionIdRef.current = freshSessionId;
              setSessionId(freshSessionId);
              setHistory([]);
              setCurrentSubtitle('');
            }
          });
        } else if (attempt < BOOT_RETRY_DELAYS_MS.length) {
          bootRetryTimerRef.current = window.setTimeout(() => {
            bootRetryTimerRef.current = null;
            if (!cancelled && mountedRef.current) {
              probeBackend(attempt + 1);
            }
          }, BOOT_RETRY_DELAYS_MS[attempt]);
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
  }, [refreshPersonaMemories, hydrateCognitiveState]);

  const vision = useVision({
    callState,
    apiKey,
    serverLlmProvider,
    anyModalOpen: isMemoryModalOpen || isSettingsModalOpen || isLegalModalOpen || Boolean(previewAttachment),
  });

  const { handleSendMessage, triggerCallGreeting } = useChatTurn({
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
  });

  const {
    isListening,
    setIsListening,
    interimTranscript,
    setInterimTranscript,
    micError,
    setMicError,
    handleToggleMic,
  } = useVoiceInput({
    callState,
    voiceSettings,
    convLang,
    apiKey,
    isProcessing,
    anyModalOpen: isMemoryModalOpen || isSettingsModalOpen || isLegalModalOpen,
    micUnsupportedMsg: t.appNotices.micUnsupported,
    onTranscript: handleSendMessage,
    setCurrentEmotion,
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
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setAffectState,
    setHistory,
    setSessions,
    speak,
  });

  const { proactivePausedReason } = useVisionCoPilot({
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
    visionSettings: vision.visionSettings,
    effectiveCloudProvider: vision.effectiveCloudProvider,
    screenActive: vision.screenActive,
    cameraActive: vision.cameraActive,
    isPaused: vision.isPaused,
    frameSource: vision.frameSource,
    buildVisionRequestConfig: vision.buildVisionRequestConfig,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setAffectState,
    setHistory,
    setSessions,
    speak,
  });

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

  const handleAcceptCall = () => {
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
  };

  const handleEndCall = () => {
    resetActiveTurn(true);
    setIsListening(false);
    setInterimTranscript('');
    if (history.length > 0) {
      void BackendService.closeSession(sessionId);
    }
    setCallState('disconnected');
  };

  const toggleMicRef = useRef(handleToggleMic);
  toggleMicRef.current = handleToggleMic;

  useEffect(() => {
    const unsubFloating = onDesktopEvent<boolean>('amadeus://floating-mode', (enabled) => {
      const next = Boolean(enabled);
      setIsFloatingMascot(next);
      if (next) setCallState('connected');
    });
    const unsubPtt = onDesktopEvent('amadeus://global-ptt', () => {
      toggleMicRef.current();
    });
    return () => {
      unsubFloating();
      unsubPtt();
    };
  }, []);

  if (isFloatingMascot) {
    return (
      <>
        <FloatingMascotView
          lang={uiLang}
          personaName={persona.name}
          emotion={currentEmotion}
          pose={currentPose}
          camera={currentCamera}
          cameraMode={defaultCamera}
          spriteRevision={spriteRevision}
          isSpeaking={isSpeaking}
          isListening={isListening}
          isProcessing={isProcessing}
          memoryPulse={memoryPulse}
          currentSubtitle={currentSubtitle}
          interimTranscript={interimTranscript}
          screenActive={vision.screenActive}
          pendingApprovals={sessionPendingApprovals}
          onToggleMic={handleToggleMic}
          onStopSpeaking={handleStopSpeaking}
          onSendMessage={handleSendMessage}
          onToggleScreen={() => void vision.toggleScreen()}
          onApproveTool={handleApproveTool}
          onRejectTool={handleRejectTool}
          onDismissApproval={handleDismissApproval}
        />
        {vision.visionError && (
          <div className="fixed top-2 left-2 right-2 z-50 pointer-events-auto">
            <div className="flex items-start gap-2 p-2 rounded border border-amber-500/50 bg-[#261505]/95 text-amber-200 text-[11px] font-sans shadow-lg">
              <Eye className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400" />
              <span className="flex-1">{vision.visionError}</span>
              <button onClick={() => vision.setVisionError(null)} className="shrink-0 hover:text-white" aria-label="Dismiss">
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}
        {vision.pendingConsent && (
          <CloudVisionConsentModal
            isOpen={Boolean(vision.pendingConsent)}
            provider={vision.pendingConsent.provider}
            onApprove={vision.approveCloudConsent}
            onConfigureLocal={() => {
              vision.dismissCloudConsent();
              vision.updateVisionSettings({ engineMode: 'local' });
            }}
            onCancel={vision.dismissCloudConsent}
            lang={uiLang}
          />
        )}
        {vision.desktopSources && (
          <DesktopSourcePickerModal
            isOpen={Boolean(vision.desktopSources)}
            sources={vision.desktopSources}
            isLoading={vision.isLoadingDesktopSources}
            onSelect={(id) => void vision.confirmDesktopSource(id)}
            onRefresh={() => void vision.refreshDesktopSources()}
            onCancel={vision.cancelDesktopSourcePicker}
            lang={uiLang}
          />
        )}
      </>
    );
  }

  if (callState === 'incoming') {
    return (
      <IncomingCallScreen
        lang={uiLang}
        persona={persona}
        onAccept={handleAcceptCall}
        onDecline={() => setCallState('disconnected')}
        scanlines={scanlines}
      />
    );
  }

  if (callState === 'disconnected') {
    return (
      <div className="relative w-full h-screen flex flex-col items-center justify-center p-6 bg-[#09090b] font-mono text-center select-none">
        <LabBackground scanlines={scanlines} />
        <div className="p-8 border border-amber-900/60 bg-[#0d0c0e]/95 max-w-md w-full space-y-5 shadow-[0_0_35px_rgba(0,0,0,0.9)] z-10">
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

  return (
    <div
      className="relative w-full h-screen flex flex-col justify-between bg-[#09090b] overflow-hidden select-none font-mono"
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
        backendChecked={backendChecked}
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
      />

      {vision.visionError && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-50 w-full max-w-2xl px-4">
          <div className="flex items-start gap-2 p-2.5 rounded border border-amber-500/50 bg-[#261505]/95 text-amber-200 text-xs font-sans shadow-lg">
            <Eye className="w-4 h-4 shrink-0 mt-0.5 text-amber-400" />
            <span className="flex-1">{vision.visionError}</span>
            <button onClick={() => vision.setVisionError(null)} className="shrink-0 hover:text-white" aria-label="Dismiss">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {micError && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-50 w-full max-w-2xl px-4">
          <div className="flex items-start gap-2 p-2.5 rounded border border-orange-500/50 bg-[#261505]/95 text-amber-200 text-xs font-sans shadow-lg">
            <MicOff className="w-4 h-4 shrink-0 mt-0.5 text-orange-400" />
            <span className="flex-1">{micError}</span>
            <button onClick={() => setMicError(null)} className="shrink-0 hover:text-white" title="Fechar aviso">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {learnedNotification && (
        <div className="absolute top-16 right-6 z-50 px-4 py-2 rounded bg-[#1b152b] border border-purple-500 text-purple-200 text-xs shadow-[0_0_20px_rgba(168,85,247,0.4)] flex items-center gap-2 animate-bounce font-mono">
          <Sparkles className="w-4 h-4 text-purple-400" />
          <span className="font-bold">{learnedNotification}</span>
          <button
            type="button"
            onClick={() => setLearnedNotification(null)}
            className="ml-1 text-purple-300 hover:text-white"
            aria-label="Dismiss"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <div className="flex-1 flex overflow-hidden relative z-10">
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
              onOpenMemory={() => setIsMemoryModalOpen(true)}
              onOpenSettings={() => handleOpenSettingsWithSection('cortex')}
              backendHealth={backendHealth}
        backendChecked={backendChecked}
        onRetryBackend={() => void handleRetryBackend()}
            />

            <main className="flex-1 flex flex-col justify-between overflow-hidden relative">
              <ChatFeedStream
                lang={uiLang}
                messages={history}
                isProcessing={isProcessing}
                activeToolStatus={activeToolStatus}
                pendingApprovals={sessionPendingApprovals}
                activeSessionId={sessionId}
                showEmotionHud={showEmotionHud}
                onApproveTool={handleApproveTool}
                onRejectTool={handleRejectTool}
                onDismissApproval={handleDismissApproval}
                errorNotice={errorNotice}
                onDismissError={() => setErrorNotice(null)}
                modelNotice={modelNotice}
                onDismissModelNotice={() => setModelNotice(null)}
                onReplayAudio={(text, emotion, ttsResponse) => speak(text, emotion, ttsResponse, true)}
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
              isProcessing={isProcessing}
              memoryPulse={memoryPulse}
              isSpeaking={isSpeaking}
              isListening={isListening}
              scanlines={scanlines}
              personaName={persona.name}
              affectState={affectState}
              showEmotionHud={showEmotionHud}
              onToggleEmotionHud={() => handleToggleEmotionHud()}
              onOpenSpritesSetup={() => handleOpenSettingsWithSection('display')}
              spriteRevision={spriteRevision}
            />
          </>
        ) : (
          <main className="flex-1 flex flex-col justify-between items-center relative overflow-hidden">
            <div className="relative flex-1 w-full min-h-0 overflow-hidden flex items-center justify-center">
              <AmadeusSpriteView
                lang={uiLang}
                emotion={currentEmotion}
                pose={currentPose}
                camera={currentCamera}
                cameraMode={defaultCamera}
                onChangeCameraMode={handleSaveDefaultCamera}
                onOpenSpritesSetup={() => handleOpenSettingsWithSection('display')}
                spriteRevision={spriteRevision}
                isListening={isListening}
                isProcessing={isProcessing}
                memoryPulse={memoryPulse}
                isSpeaking={isSpeaking}
                scanlines={scanlines}
                className="h-full w-full"
              />
            </div>

            <div className="w-full bg-gradient-to-t from-[#08090d] via-[#0c0e12]/95 to-transparent px-4 pb-2 z-20 space-y-2">
              <div className="w-full max-w-5xl mx-auto">
                <AudioOscilloscope
                  lang={uiLang}
                  isActive={isSpeaking}
                  isListening={isListening}
                  className="h-12 w-full"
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
                onOpenMemory={() => setIsMemoryModalOpen(true)}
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
          showEmotionHud={showEmotionHud}
          onToggleEmotionHud={(val) => handleToggleEmotionHud(val)}
          defaultCamera={defaultCamera}
          onSaveDefaultCamera={handleSaveDefaultCamera}
          lastTurnTelemetry={lastTurnTelemetry}
          turnTelemetryHistory={turnTelemetryHistory}
          affectState={affectState}
          onAffectReset={setAffectState}
          visionSettings={vision.visionSettings}
          onSaveVisionSettings={vision.updateVisionSettings}
          onRevokeCloudConsents={vision.revokeAllCloudConsents}
          activePersonaId={activePersonaId}
          personas={personas}
          onSelectPersona={(pid) => void handleSwitchPersona(pid)}
          onSpritesUpdated={handleSpritesUpdated}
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
        />
      )}

      <VisionPipOverlay
        screenStream={vision.screenStream}
        cameraStream={vision.cameraStream}
        isPaused={vision.isPaused}
        onTogglePause={() => vision.setIsPaused((prev) => !prev)}
        onStopScreen={vision.stopScreen}
        onStopCamera={vision.stopCamera}
        engineMode={vision.visionSettings.engineMode}
        effectiveCloudProvider={vision.effectiveCloudProvider}
        lastFrameSentAt={vision.lastFrameSentAt}
        proactivePausedReason={proactivePausedReason}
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

      {vision.desktopSources && (
        <DesktopSourcePickerModal
          isOpen={Boolean(vision.desktopSources)}
          sources={vision.desktopSources}
          isLoading={vision.isLoadingDesktopSources}
          onSelect={(id) => void vision.confirmDesktopSource(id)}
          onRefresh={() => void vision.refreshDesktopSources()}
          onCancel={vision.cancelDesktopSourcePicker}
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
