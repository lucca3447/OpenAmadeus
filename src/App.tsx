import React, { useState, useEffect, useRef } from 'react';
import {
  AffectState,
  ApprovalDecisionResponse,
  AutonomousEventType,
  CameraFraming,
  CharacterPose,
  ChatMessage,
  Emotion,
  PendingToolApproval,
  PersonaProfile,
  ToolExecutionEvent,
  VoiceSettings,
  CallSession,
  MemoryItem,
  LLMFallbackSettings,
  SettingsSectionId,
  AppLanguage,
  ClientTurnTelemetry,
} from './types/amadeus';
import { MemoryService } from './services/memoryService';
import {
  AIService,
  AIProvider,
  AIStatus,
  ModelOption,
  OFFLINE_MODEL_ID,
  getProviderFromKey,
  getModelOptionsForKey,
  getModelOptionsForProvider,
} from './services/aiService';
import { BackendService, BackendHealth } from './services/backendService';
import { SpeechService, applyAffectProsody, type SentenceSpeaker, type SpeakOptions } from './services/speechService';
import { CallHeader } from './components/CallHeader';
import { AmadeusSpriteView } from './components/AmadeusSpriteView';
import { preloadPrimarySprites, preloadEmotionSprites } from './services/spriteCatalog';
import { AudioOscilloscope } from './components/AudioOscilloscope';
import { SubtitleBox } from './components/SubtitleBox';
import { ControlBar } from './components/ControlBar';
const MemoryInspectorModal = React.lazy(() =>
  import('./components/MemoryInspectorModal').then((m) => ({ default: m.MemoryInspectorModal }))
);
const SettingsModal = React.lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal }))
);
const LegalNoticeModal = React.lazy(() =>
  import('./components/LegalNoticeModal').then((m) => ({ default: m.LegalNoticeModal }))
);
import { IncomingCallScreen } from './components/IncomingCallScreen';
import { LabBackground } from './components/LabBackground';
import { AppSidebar } from './components/AppSidebar';
import { ChatFeedStream } from './components/ChatFeedStream';
import { CompanionPanel } from './components/CompanionPanel';
import { PromptBar } from './components/PromptBar';
import { ToolApprovalCard } from './components/ToolApprovalCard';
import { Phone, MicOff, X, Sparkles } from 'lucide-react';
import { getBcp47Lang, getUiText, normalizeAppLang } from './i18n';

const newId = () => `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

export const App: React.FC = () => {
  // Call state: 'incoming' | 'connected' | 'disconnected'
  const [callState, setCallState] = useState<'incoming' | 'connected' | 'disconnected'>('incoming');
  const activeTurnIdRef = useRef(0);
  const mountedRef = useRef(true);
  const lastUserSentRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });

  // Hybrid View Mode: 'terminal' (modern AI chat) | 'call' (visual novel call)
  const [viewMode, setViewMode] = useState<'terminal' | 'call'>(() => {
    const saved = localStorage.getItem('amadeus_view_mode');
    return saved === 'call' ? 'call' : 'terminal';
  });

  // Sidebar toggle state
  const [isSidebarOpen, setIsSidebarOpen] = useState<boolean>(() => {
    const saved = localStorage.getItem('amadeus_sidebar_open');
    return saved !== null ? saved === 'true' : true;
  });

  // Configuration and persistence
  const [apiKey, setApiKey] = useState<string>(() => localStorage.getItem('amadeus_gemini_key') || '');
  const [aiStatus, setAiStatus] = useState<AIStatus>(() =>
    localStorage.getItem('amadeus_gemini_key') ? { kind: 'pending' } : { kind: 'offline' }
  );

  const [llmSettings, setLlmSettings] = useState<LLMFallbackSettings>(() => {
    const raw = localStorage.getItem('amadeus_llm_settings');
    if (raw) {
      try {
        return JSON.parse(raw);
      } catch (e) {
        console.error(e);
      }
    }
    return {
      allowModelFallback: true,
      allowOfflineSimulatorFallback: true,
      idleInitiativeMode: 'voice',
      allowAutoOpenMedia: false,
    };
  });

  const handleSaveLlmSettings = (next: LLMFallbackSettings) => {
    setLlmSettings(next);
    localStorage.setItem('amadeus_llm_settings', JSON.stringify(next));
  };

  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);

  // Active AI Model and dynamic options
  const serverLlmProvider: AIProvider = backendHealth?.activeLlmProvider || 'offline';
  const currentProvider: AIProvider = apiKey.trim()
    ? getProviderFromKey(apiKey)
    : serverLlmProvider;
  const hasLlmKey = Boolean(apiKey.trim()) || serverLlmProvider !== 'offline';
  const [modelOptions, setModelOptions] = useState<ModelOption[]>(() => getModelOptionsForKey(apiKey));
  const [modelNotice, setModelNotice] = useState<string | null>(null);

  const [currentModel, setCurrentModel] = useState<string>(() => {
    const saved = localStorage.getItem('amadeus_selected_model');
    const initialOptions = getModelOptionsForKey(localStorage.getItem('amadeus_gemini_key') || '');
    return initialOptions.some((m) => m.id === saved) ? (saved as string) : initialOptions[0].id;
  });

  const handleSelectModel = (model: string) => {
    setCurrentModel(model);
    localStorage.setItem('amadeus_selected_model', model);
  };

  // Persona and cognitive state
  const [persona, setPersona] = useState<PersonaProfile>(() => MemoryService.getPersona('kurisu'));
  const [currentEmotion, setCurrentEmotion] = useState<Emotion>('neutral');
  const [currentPose, setCurrentPose] = useState<CharacterPose>('default');
  const [currentCamera, setCurrentCamera] = useState<CameraFraming | undefined>(undefined);
  const leadTransitionTimerRef = useRef<number | null>(null);
  const idleStageRef = useRef<number>(0);
  const idleTimerRef = useRef<number | null>(null);
  const lastTypingAtRef = useRef<number>(0);
  const [defaultCamera, setDefaultCamera] = useState<'auto' | 'closeup' | 'medium' | 'full'>(() => {
    const saved = localStorage.getItem('amadeus_default_camera');
    return saved === 'closeup' || saved === 'medium' || saved === 'full' ? saved : 'auto';
  });

  const handleSaveDefaultCamera = (cam: 'auto' | 'closeup' | 'medium' | 'full') => {
    setDefaultCamera(cam);
    localStorage.setItem('amadeus_default_camera', cam);
  };

  const [memoryPulse, setMemoryPulse] = useState<number>(0);
  const [recalledMemoryIds, setRecalledMemoryIds] = useState<string[]>([]);
  const [learnedNotification, setLearnedNotification] = useState<string | null>(null);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const [affectState, setAffectState] = useState<AffectState | null>(null);
  const [activeToolStatus, setActiveToolStatus] = useState<ToolExecutionEvent | null>(null);
  const [sessionPendingApprovals, setSessionPendingApprovals] = useState<PendingToolApproval[]>([]);

  // Active Session & History
  const [sessionId, setSessionId] = useState<string>(() => MemoryService.getActiveSession().sessionId);
  const sessionIdRef = useRef<string>(sessionId);
  sessionIdRef.current = sessionId;
  const [history, setHistory] = useState<ChatMessage[]>(() => {
    const active = MemoryService.getActiveSession();
    return active.messages.length > 0 ? active.messages : [];
  });
  const [sessions, setSessions] = useState<CallSession[]>(() => MemoryService.getSessionLogs());

  // Dialogue and speech state
  const [currentSubtitle, setCurrentSubtitle] = useState<string>(() => {
    const active = MemoryService.getActiveSession();
    if (active.messages.length > 0) {
      const lastMsg = [...active.messages].reverse().find((m) => m.sender === 'amadeus');
      if (lastMsg) return lastMsg.content;
    }
    return '';
  });

  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [ttfaMs, setTtfaMs] = useState<number | null>(null);
  const [lastTurnTelemetry, setLastTurnTelemetry] = useState<ClientTurnTelemetry | null>(null);
  const [turnTelemetryHistory, setTurnTelemetryHistory] = useState<ClientTurnTelemetry[]>([]);
  const [isListening, setIsListening] = useState<boolean>(false);
  const [interimTranscript, setInterimTranscript] = useState<string>('');
  const [micError, setMicError] = useState<string | null>(null);

  const [scanlines, setScanlines] = useState<boolean>(() => {
    const val = localStorage.getItem('amadeus_scanlines');
    return val !== null ? val === 'true' : false;
  });

  const [showEmotionHud, setShowEmotionHud] = useState<boolean>(() => {
    const val = localStorage.getItem('amadeus_show_emotion_hud');
    return val !== null ? val === 'true' : true;
  });

  const handleToggleEmotionHud = (forced?: boolean) => {
    setShowEmotionHud((prev) => {
      const next = typeof forced === 'boolean' ? forced : !prev;
      localStorage.setItem('amadeus_show_emotion_hud', String(next));
      return next;
    });
  };

  const [voiceSettings, setVoiceSettings] = useState<VoiceSettings>(() => {
    const val = localStorage.getItem('amadeus_voice_settings');
    if (val) {
      try {
        return JSON.parse(val);
      } catch (e) {
        console.error(e);
      }
    }
    return {
      enabled: true,
      voiceURI: null,
      rate: 1.05,
      pitch: 1.15,
      volume: 1.0,
      autoSpeak: true,
      lang: 'pt-BR',
      engine: 'qwen3',
      qwenMode: 'remote',
      qwenRemoteUrl: '',
      stream: false,
      useNeural: true,
      neuralVoice: 'pt-BR-FranciscaNeural',
      useRvc: true,
      rvcModel: 'KurisuRVCv147',
      micMode: 'ptt',
      sttKeyMode: 'unified',
      separateGroqSttKey: localStorage.getItem('amadeus_groq_stt_key') || '',
      allowSttWebSpeechFallback: true,
      vadSensitivity: 1.0,
      allowTtsFallback: true,
      allowedTtsFallbacks: ['qwen_local', 'kokoro', 'edge_rvc', 'web_speech'],
      prosodyFromAffect: false,
      smartTurnEnabled: true,
      microFillersEnabled: false,
    };
  });

  // Modal states
  const [isMemoryModalOpen, setIsMemoryModalOpen] = useState(false);
  const [isSettingsModalOpen, setIsSettingsModalOpen] = useState(false);
  const [settingsSection, setSettingsSection] = useState<SettingsSectionId>('cortex');
  const [isLegalModalOpen, setIsLegalModalOpen] = useState(false);

  const handleOpenSettingsWithSection = (section: SettingsSectionId = 'cortex') => {
    setSettingsSection(section);
    setIsSettingsModalOpen(true);
  };

  // Sync memories from Python backend when online, fallback to LocalStorage when offline
  const refreshPersonaMemories = async (precheckedHealth?: BackendHealth | null) => {
    const health = precheckedHealth !== undefined ? precheckedHealth : await BackendService.checkHealth();
    if (!mountedRef.current) return;
    setBackendHealth(health);
    if (health) {
      const remoteMemories = await BackendService.getMemories();
      if (!mountedRef.current) return;
      if (remoteMemories.length > 0) {
        const localCanonical = new Map(
          MemoryService.getPersona('kurisu').memories.map((m) => [m.id, m.triggerKeywords])
        );
        const hydrated = remoteMemories.map((m) => ({
          ...m,
          triggerKeywords:
            m.triggerKeywords && m.triggerKeywords.length > 0
              ? m.triggerKeywords
              : localCanonical.get(m.id) || [],
        }));
        setPersona((prev) => ({ ...prev, memories: hydrated }));
        return;
      }
    }
    setPersona(MemoryService.getPersona('kurisu'));
  };

  const hydrateCognitiveState = async (
    langCode: string = 'pt',
    targetSessionId: string = sessionIdRef.current
  ) => {
    const [aff, pending] = await Promise.all([
      BackendService.getAffectState(langCode),
      BackendService.listToolApprovals('pending', 30, targetSessionId),
    ]);
    if (!mountedRef.current || sessionIdRef.current !== targetSessionId) return;
    if (aff) setAffectState(aff);
    setSessionPendingApprovals(pending);

    // Reconcile any stale pendingApprovals persisted inside localStorage messages
    const activeSnap = MemoryService.loadSession(targetSessionId) || MemoryService.getActiveSession().messages;
    const livePendingIds = new Set(pending.map((p) => p.id));
    const staleIds = new Set<string>();
    for (const msg of activeSnap) {
      for (const a of msg.pendingApprovals || []) {
        if (a.status === 'pending' && !livePendingIds.has(a.id)) {
          staleIds.add(a.id);
        }
      }
    }
    if (staleIds.size === 0) return;

    const resolvedMap = new Map<string, PendingToolApproval>();
    await Promise.all(
      Array.from(staleIds).map(async (id) => {
        const remote = await BackendService.getToolApproval(id);
        if (remote) {
          resolvedMap.set(id, remote);
        }
      })
    );
    if (!mountedRef.current || sessionIdRef.current !== targetSessionId) return;

    setHistory((prev) => {
      if (sessionIdRef.current !== targetSessionId) return prev;
      let changed = false;
      const next = prev.map((msg) => {
        if (!msg.pendingApprovals?.some((a) => staleIds.has(a.id))) return msg;
        changed = true;
        return {
          ...msg,
          pendingApprovals: msg.pendingApprovals.map((a) => {
            if (!staleIds.has(a.id)) return a;
            return resolvedMap.get(a.id) || { ...a, status: 'expired' };
          }),
        };
      });
      if (changed) {
        MemoryService.saveActiveSession(targetSessionId, next, false);
      }
      return changed ? next : prev;
    });
  };

  // Check Python backend health on mount & preload baseline sprites early
  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    preloadPrimarySprites('closeup');
    BackendService.checkHealth().then((health) => {
      if (cancelled || !mountedRef.current) return;
      setBackendHealth(health);
      if (health) {
        const bootSessionId = sessionIdRef.current;
        void refreshPersonaMemories(health);
        void hydrateCognitiveState(
          normalizeAppLang(localStorage.getItem('amadeus_ui_lang') || 'pt'),
          bootSessionId
        );
        BackendService.listSessions().then((remoteSessions) => {
          if (cancelled || !mountedRef.current) return;
          if (remoteSessions && remoteSessions.length > 0) {
            const localLogs = MemoryService.getSessionLogs();
            const mergedMap = new Map<string, CallSession>();
            remoteSessions.forEach((s) => mergedMap.set(s.id, s));
            localLogs.forEach((s) => mergedMap.set(s.id, s));
            const merged = Array.from(mergedMap.values()).sort(
              (a, b) => (b.endedAt || b.startedAt || 0) - (a.endedAt || a.startedAt || 0)
            );
            localStorage.setItem('amadeus_sessions_log', JSON.stringify(merged.slice(0, 30)));
            setSessions(merged.slice(0, 30));
          }
        });
      }
    });
    return () => {
      cancelled = true;
      mountedRef.current = false;
      activeTurnIdRef.current += 1;
      BackendService.cancelChatStream();
      SpeechService.stopSpeaking();
      SpeechService.stopListening(true);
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

  // Synchronize model options on apiKey or server .env provider changes, fetching active models when a UI key is set
  useEffect(() => {
    const initial = getModelOptionsForProvider(currentProvider);
    setModelOptions(initial);

    if (!hasLlmKey) {
      setCurrentModel(OFFLINE_MODEL_ID);
      if (backendHealth !== null) {
        localStorage.setItem('amadeus_selected_model', OFFLINE_MODEL_ID);
      }
      return;
    }

    if (!apiKey.trim()) {
      const saved = localStorage.getItem('amadeus_selected_model');
      const nextModel =
        saved && saved !== OFFLINE_MODEL_ID && initial.some((m) => m.id === saved)
          ? saved
          : initial[0].id;
      setCurrentModel(nextModel);
      localStorage.setItem('amadeus_selected_model', nextModel);
      setAiStatus((prev) => (prev.kind === 'offline' ? { kind: 'pending' } : prev));
      return;
    }

    let isMounted = true;
    AIService.fetchLiveModelOptions(apiKey)
      .then((liveModels) => {
        if (!isMounted || liveModels.length === 0) return;
        setModelOptions(liveModels);

        setCurrentModel((prevModel) => {
          if (prevModel === OFFLINE_MODEL_ID) return prevModel;
          const exists = liveModels.some((m) => m.id === prevModel);
          if (!exists) {
            const fallbackId = liveModels[0]?.id || OFFLINE_MODEL_ID;
            const fallbackLabel = liveModels[0]?.label || fallbackId;
            setModelNotice(
              `${t.appNotices.modelMigratedPrefix} ${fallbackLabel}.`
            );
            localStorage.setItem('amadeus_selected_model', fallbackId);
            return fallbackId;
          }
          return prevModel;
        });
      })
      .catch((err) => {
        console.warn('[Amadeus] Background model fetch notice:', err);
      });

    return () => {
      isMounted = false;
    };
  }, [apiKey, serverLlmProvider]);

  // Keyboard shortcut Ctrl+B for sidebar
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setIsSidebarOpen((prev) => {
          const next = !prev;
          localStorage.setItem('amadeus_sidebar_open', String(next));
          return next;
        });
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const handleSwitchViewMode = (mode: 'terminal' | 'call') => {
    setViewMode(mode);
    localStorage.setItem('amadeus_view_mode', mode);
  };

  const handleToggleSidebar = () => {
    setIsSidebarOpen((prev) => {
      const next = !prev;
      localStorage.setItem('amadeus_sidebar_open', String(next));
      return next;
    });
  };

  // Save settings
  const handleSaveApiKey = (key: string) => {
    const trimmed = key.trim();
    setApiKey(trimmed);
    localStorage.setItem('amadeus_gemini_key', trimmed);
    AIService.clearModelCache();
    setAiStatus(trimmed ? { kind: 'pending' } : { kind: 'offline' });
  };

  const handleSaveVoiceSettings = (settings: VoiceSettings) => {
    setVoiceSettings(settings);
    localStorage.setItem('amadeus_voice_settings', JSON.stringify(settings));
  };

  const handleToggleScanlines = (forced?: boolean) => {
    setScanlines((prev) => {
      const next = typeof forced === 'boolean' ? forced : !prev;
      localStorage.setItem('amadeus_scanlines', String(next));
      return next;
    });
  };

  const handleToggleStream = () => {
    const next = !voiceSettings.stream;
    handleSaveVoiceSettings({ ...voiceSettings, stream: next });
  };

  const handleToggleMicMode = () => {
    const next = (voiceSettings.micMode || 'ptt') === 'ptt' ? 'hands_free' : 'ptt';
    handleSaveVoiceSettings({ ...voiceSettings, micMode: next });
  };

  const handleStopSpeaking = () => {
    SpeechService.stopSpeaking();
    setIsSpeaking(false);
  };

  const [uiLang, setUiLang] = useState<AppLanguage>(() => {
    const stored = localStorage.getItem('amadeus_ui_lang');
    if (stored) return normalizeAppLang(stored);
    return normalizeAppLang(voiceSettings.uiLang || voiceSettings.lang || 'pt');
  });

  const handleSelectUiLang = (newLang: AppLanguage) => {
    setUiLang(newLang);
    localStorage.setItem('amadeus_ui_lang', newLang);
    setVoiceSettings((prev) => {
      const updated = { ...prev, uiLang: newLang };
      localStorage.setItem('amadeus_voice_settings', JSON.stringify(updated));
      return updated;
    });
  };

  const handleSelectConvLang = (newLang: AppLanguage) => {
    const bcp = getBcp47Lang(newLang);
    setVoiceSettings((prev) => {
      const updated = { ...prev, lang: bcp };
      localStorage.setItem('amadeus_voice_settings', JSON.stringify(updated));
      return updated;
    });
  };

  const convLang = normalizeAppLang(voiceSettings.lang);
  const t = getUiText(uiLang);
  const canonicalJp = Boolean(voiceSettings.canonicalJpVoice) && convLang !== 'ja';
  const langOpts = { lang: convLang, canonicalVoice: canonicalJp };

  const buildSpeakOptions = (emotion?: string): SpeakOptions => {
    const prosody = applyAffectProsody(voiceSettings.rate, voiceSettings.pitch, affectState, {
      enabled: Boolean(voiceSettings.prosodyFromAffect),
      useRvc: Boolean(voiceSettings.useRvc),
    });
    return {
      lang: canonicalJp ? 'ja-JP' : getBcp47Lang(convLang),
      voiceURI: voiceSettings.voiceURI,
      rate: prosody.rate,
      pitch: prosody.pitch,
      volume: voiceSettings.volume,
      engine: voiceSettings.engine || 'qwen3',
      qwenMode: voiceSettings.qwenMode || 'remote',
      qwenRemoteUrl: voiceSettings.qwenMode === 'local' ? undefined : (voiceSettings.qwenRemoteUrl || undefined),
      emotion,
      stream: voiceSettings.engine === 'qwen3' ? Boolean(voiceSettings.stream) : false,
      useNeural: voiceSettings.useNeural !== false,
      neuralVoice: canonicalJp
        ? (voiceSettings.neuralVoice?.startsWith('ja-JP') ? voiceSettings.neuralVoice : 'ja-JP-NanamiNeural')
        : (voiceSettings.neuralVoice || 'pt-BR-FranciscaNeural'),
      useRvc: Boolean(voiceSettings.useRvc),
      rvcModel: voiceSettings.rvcModel || 'KurisuRVCv147',
      rvcPitch: voiceSettings.rvcPitch ?? 0,
      rvcIndexRate: voiceSettings.rvcIndexRate ?? 0.75,
      rvcProtect: voiceSettings.rvcProtect ?? 0.33,
      allowTtsFallback: voiceSettings.allowTtsFallback !== false,
      allowedTtsFallbacks: voiceSettings.allowedTtsFallbacks || [
        'qwen_local',
        'kokoro',
        'edge_rvc',
        'web_speech',
      ],
      onStart: () => setIsSpeaking(true),
      onEnd: () => setIsSpeaking(false),
      onError: (msg) => {
        setIsSpeaking(false);
        setErrorNotice(msg);
      },
    };
  };

  const getConvSpeakFallback = (): Partial<SpeakOptions> => {
    const defaultNeural = convLang === 'en' ? 'en-US-JennyNeural' : (convLang === 'ja' ? 'ja-JP-NanamiNeural' : 'pt-BR-FranciscaNeural');
    return {
      lang: getBcp47Lang(convLang),
      neuralVoice: voiceSettings.neuralVoice?.startsWith('ja-JP')
        ? defaultNeural
        : (voiceSettings.neuralVoice || defaultNeural),
    };
  };

  const speak = (text: string, emotion?: string, ttsResponse?: string, force = false, onFinished?: () => void) => {
    if (!voiceSettings.enabled || (!force && !voiceSettings.autoSpeak)) {
      onFinished?.();
      return;
    }
    const sentAt = performance.now();
    const baseOpts = buildSpeakOptions(emotion);
    const hasJaTts = Boolean(canonicalJp && ttsResponse);
    const opts: SpeakOptions = (canonicalJp && !hasJaTts) ? { ...baseOpts, ...getConvSpeakFallback() } : baseOpts;
    const origStart = opts.onStart;
    const origEnd = opts.onEnd;
    opts.onStart = () => {
      const ms = Math.round(performance.now() - sentAt);
      setTtfaMs(ms);
      console.info(`[OpenAmadeus] ttfa_ms=${ms}`);
      origStart?.();
    };
    opts.onEnd = () => {
      origEnd?.();
      onFinished?.();
    };
    const spokenText = hasJaTts ? ttsResponse! : text;
    SpeechService.speak(spokenText, opts);
  };

  const mergeUpdatedApproval = (updated: PendingToolApproval, targetSessionId: string = sessionId) => {
    setSessionPendingApprovals((prev) => {
      const exists = prev.some((item) => item.id === updated.id);
      return exists
        ? prev.map((item) => (item.id === updated.id ? updated : item))
        : [...prev, updated];
    });
    setHistory((prev) => {
      const hasTarget = prev.some((msg) => msg.pendingApprovals?.some((a) => a.id === updated.id));
      if (!hasTarget) return prev;
      const next = prev.map((msg) =>
        msg.pendingApprovals && msg.pendingApprovals.some((a) => a.id === updated.id)
          ? {
              ...msg,
              pendingApprovals: msg.pendingApprovals.map((a) =>
                a.id === updated.id ? updated : a
              ),
            }
          : msg
      );
      MemoryService.saveActiveSession(targetSessionId, next, false);
      return next;
    });
  };

  const handleDismissApproval = (approvalId: string) => {
    setSessionPendingApprovals((prev) => prev.filter((item) => item.id !== approvalId));
    setHistory((prev) => {
      const hasTarget = prev.some((msg) => msg.pendingApprovals?.some((a) => a.id === approvalId));
      if (!hasTarget) return prev;
      const next = prev.map((msg) => {
        if (!msg.pendingApprovals?.some((a) => a.id === approvalId)) return msg;
        const remaining = msg.pendingApprovals.filter((a) => a.id !== approvalId);
        return {
          ...msg,
          pendingApprovals: remaining.length > 0 ? remaining : undefined,
        };
      });
      MemoryService.saveActiveSession(sessionId, next, false);
      return next;
    });
  };

  const appendApprovalConfirmation = (res: ApprovalDecisionResponse) => {
    const msgText = res.confirmation_message?.trim();
    if (!msgText) return;
    const emo: Emotion = res.confirmation_emotion || (res.ok ? 'smile' : 'worried');
    const confMsg: ChatMessage = {
      id: newId(),
      sender: 'amadeus',
      content: msgText,
      timestamp: Date.now(),
      emotion: emo,
      pose: 'default',
      ttsResponse: res.confirmation_ja || undefined,
    };
    setCurrentSubtitle(msgText);
    setCurrentEmotion(emo);
    setCurrentPose('default');
    setHistory((prev) => {
      const next = [...prev, confMsg];
      MemoryService.saveActiveSession(sessionId, next);
      return next;
    });
    setSessions(MemoryService.getSessionLogs());
    speak(msgText, emo, res.confirmation_ja || undefined);
  };

  const reconcileFailedApproval = async (approvalId: string): Promise<ApprovalDecisionResponse | null> => {
    const remote = await BackendService.getToolApproval(approvalId);
    const fallback = sessionPendingApprovals.find((a) => a.id === approvalId) ||
      history.flatMap((m) => m.pendingApprovals || []).find((a) => a.id === approvalId);
    const reconciled: PendingToolApproval | null = remote || (fallback ? { ...fallback, status: 'expired' } : null);
    if (!reconciled) return null;
    mergeUpdatedApproval(reconciled);
    return { ok: false, approval: reconciled };
  };

  const handleApproveTool = async (approvalId: string): Promise<ApprovalDecisionResponse> => {
    try {
      const res = await BackendService.approveToolApproval(approvalId, convLang);
      mergeUpdatedApproval(res.approval);
      appendApprovalConfirmation(res);
      return res;
    } catch (err: unknown) {
      const status = typeof err === 'object' && err !== null && 'status' in err ? (err as { status?: number }).status : undefined;
      if (status === 409 || status === 410 || status === 404) {
        const reconciled = await reconcileFailedApproval(approvalId);
        if (reconciled) return reconciled;
      }
      throw err;
    }
  };

  const handleRejectTool = async (approvalId: string): Promise<ApprovalDecisionResponse> => {
    try {
      const res = await BackendService.rejectToolApproval(approvalId, convLang);
      mergeUpdatedApproval(res.approval);
      appendApprovalConfirmation(res);
      return res;
    } catch (err: unknown) {
      const status = typeof err === 'object' && err !== null && 'status' in err ? (err as { status?: number }).status : undefined;
      if (status === 409 || status === 410 || status === 404) {
        const reconciled = await reconcileFailedApproval(approvalId);
        if (reconciled) return reconciled;
      }
      throw err;
    }
  };

  // Process user input
  const handleSendMessage = async (text: string) => {
    const cleanInput = text.trim();
    if (!cleanInput) return;
    const nowMs = Date.now();
    if (isProcessing && cleanInput === lastUserSentRef.current.text && nowMs - lastUserSentRef.current.at < 1200) {
      return;
    }
    lastUserSentRef.current = { text: cleanInput, at: nowMs };
    const turnId = ++activeTurnIdRef.current;
    const turnSessionId = sessionId;

    if (leadTransitionTimerRef.current !== null) {
      window.clearTimeout(leadTransitionTimerRef.current);
      leadTransitionTimerRef.current = null;
    }

    idleStageRef.current = 0;
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }

    const matched = MemoryService.matchMemories(cleanInput, persona);

    SpeechService.stopSpeaking();
    setIsSpeaking(false);
    setLearnedNotification(null);

    const userMessage: ChatMessage = {
      id: newId(),
      sender: 'user',
      content: cleanInput,
      timestamp: nowMs,
    };

    const nextHistory = [...history, userMessage];
    setHistory((prev) => {
      const updated = [...prev, userMessage];
      MemoryService.saveActiveSession(turnSessionId, updated);
      return updated;
    });
    setSessions(MemoryService.getSessionLogs());
    setErrorNotice(null);
    setActiveToolStatus(null);
    setIsProcessing(true);
    const preReaction = AIService.inferListeningReaction(cleanInput);
    setCurrentEmotion(preReaction.emotion);
    setCurrentPose(preReaction.pose);
    if (preReaction.camera) setCurrentCamera(preReaction.camera);

    // v0.2.2 sentence streaming: the speaker is created BEFORE the request (it stops previous speech/streams)
    const turnSttMs = SpeechService.consumeLastSttMs();
    const turnTs = Date.now();
    const speakOpts = buildSpeakOptions();
    const fillerVariant = Math.floor(Math.random() * 3);
    let shouldWarmFillerOnEnd = false;
    const baseSpeakOnEnd = speakOpts.onEnd;
    speakOpts.onEnd = () => {
      baseSpeakOnEnd?.();
      if (shouldWarmFillerOnEnd) {
        shouldWarmFillerOnEnd = false;
        void SpeechService.warmFillerCache(speakOpts, fillerVariant);
      }
    };
    speakOpts.onMetrics = (audioMetrics) => {
      if (activeTurnIdRef.current !== turnId) return;
      setLastTurnTelemetry((prev) =>
        prev && prev.timestamp === turnTs ? { ...prev, audio: audioMetrics } : prev
      );
    };
    const isTurnActive = () =>
      mountedRef.current && activeTurnIdRef.current === turnId && sessionIdRef.current === turnSessionId;
    const speaker: SentenceSpeaker | null =
      voiceSettings.enabled && voiceSettings.autoSpeak ? SpeechService.createSentenceSpeaker(speakOpts) : null;
    const sentAt = performance.now();
    const aiMsgId = newId();
    let streamedAny = false;
    let streamDone = false;
    let streamedToolEvents: ToolExecutionEvent[] = [];
    let streamedApprovals: PendingToolApproval[] = [];
    const mergeApprovals = (
      existing: PendingToolApproval[] | undefined,
      incoming: PendingToolApproval[]
    ): PendingToolApproval[] | undefined => {
      const merged = new Map<string, PendingToolApproval>();
      for (const item of incoming) merged.set(item.id, item);
      for (const prevItem of existing || []) {
        const cur = merged.get(prevItem.id);
        if (!cur || (cur.status === 'pending' && prevItem.status !== 'pending')) {
          merged.set(prevItem.id, prevItem);
        }
      }
      return merged.size > 0 ? Array.from(merged.values()) : undefined;
    };
    let ttfaLogged = false;
    let measuredTtfaMs: number | null = null;
    setLastTurnTelemetry({ timestamp: turnTs, e2eTtfaMs: null, sttMs: turnSttMs, backend: null, audio: { underruns: 0 } });
    let subtitleText = '';
    let accumulatedTtsText = '';
    let fullStreamResponse = '';
    let fullStreamTts = '';
    let currentMeta: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming; recalledIds?: string[] } = {
      emotion: 'neutral',
      pose: 'default',
      camera: 'closeup',
    };

    // Opt-in cached micro-fillers (default OFF): only trigger after 1200ms wait (or 650ms once a tool runs).
    let fillerTimer: number | null = null;
    let fillerTriggered = false;
    let fillerCancelled = false;
    const fillerCtrl = new AbortController();
    const cancelPendingFiller = () => {
      fillerCancelled = true;
      if (fillerTimer !== null) {
        window.clearTimeout(fillerTimer);
        fillerTimer = null;
      }
      fillerCtrl.abort();
    };
    const scheduleFiller = (delayMs: number) => {
      if (!speaker || !voiceSettings.microFillersEnabled || fillerTriggered || fillerCancelled || streamedAny) return;
      if (fillerTimer !== null) window.clearTimeout(fillerTimer);
      fillerTimer = window.setTimeout(() => {
        fillerTimer = null;
        if (fillerTriggered || fillerCancelled || streamedAny) return;
        fillerTriggered = true;
        SpeechService.fetchCachedFiller(speakOpts, fillerVariant, fillerCtrl.signal)
          .then((res) => {
            if (res && !fillerCancelled && !streamedAny) {
              speaker.enqueueCachedResponse(res);
            }
          })
          .catch(() => {});
      }, delayMs);
    };
    scheduleFiller(1200);

    try {
      const result = await AIService.queryAmadeus(
        text,
        persona,
        matched,
        apiKey,
        nextHistory,
        sessionId,
        currentModel,
        {
          ...llmSettings,
          ...langOpts,
          stream: {
            onToolStatus: (ev) => {
              if (!isTurnActive()) return;
              setActiveToolStatus(ev);
              streamedToolEvents = [...streamedToolEvents, ev];
              scheduleFiller(650);
            },
            onToolApprovalRequired: (appr) => {
              if (!isTurnActive()) return;
              if (!streamedApprovals.some((a) => a.id === appr.id)) {
                streamedApprovals = [...streamedApprovals, appr];
              }
              setSessionPendingApprovals((prev) =>
                prev.some((p) => p.id === appr.id) ? prev : [...prev, appr]
              );
            },
            onMeta: (m) => {
              if (!isTurnActive()) return;
              currentMeta = { ...currentMeta, emotion: m.emotion, pose: m.pose, camera: m.camera };
              speakOpts.emotion = m.emotion;
              preloadEmotionSprites(m.emotion, m.pose || 'default', m.camera);
              setCurrentEmotion(m.emotion);
              if (m.pose) setCurrentPose(m.pose);
              if (m.camera) setCurrentCamera(m.camera);
            },
            onSentence: (sentence, _index, visual, ttsText) => {
              if (!isTurnActive() || (!sentence && !ttsText)) return;
              cancelPendingFiller();
              streamedAny = true;
              if (ttsText) {
                accumulatedTtsText = accumulatedTtsText ? `${accumulatedTtsText} ${ttsText}` : ttsText;
              }
              if (visual?.emotion) {
                preloadEmotionSprites(visual.emotion, visual.pose || currentMeta.pose || 'default', visual.camera || currentMeta.camera);
              }
              // Subtitle, chat history & sprite pose/expression update as each sentence becomes audible (or immediately when voice is off)
              const reveal = () => {
                if (!isTurnActive()) return;
                setIsProcessing(false);
                if (visual?.emotion) {
                  currentMeta = {
                    ...currentMeta,
                    emotion: visual.emotion,
                    pose: visual.pose || currentMeta.pose,
                    camera: visual.camera || currentMeta.camera,
                  };
                  setCurrentEmotion(visual.emotion);
                  if (visual.pose) setCurrentPose(visual.pose);
                  if (visual.camera) setCurrentCamera(visual.camera);
                }
                if (sentence) {
                  subtitleText = subtitleText ? `${subtitleText} ${sentence}` : sentence;
                  setCurrentSubtitle(subtitleText);
                }
                if (!ttfaLogged) {
                  ttfaLogged = true;
                  const ms = Math.round(performance.now() - sentAt);
                  measuredTtfaMs = ms;
                  setTtfaMs(ms);
                  setLastTurnTelemetry((prev) =>
                    prev && prev.timestamp === turnTs
                      ? { ...prev, e2eTtfaMs: ms, audio: SpeechService.getLastAudioMetrics() }
                      : prev
                  );
                  console.info(`[OpenAmadeus] ttfa_ms=${ms}`);
                }
                setHistory((prev) => {
                  if (!isTurnActive()) return prev;
                  const existing = prev.find((m) => m.id === aiMsgId);
                  const mergedToolEvents =
                    existing?.toolEvents && existing.toolEvents.length > 0
                      ? existing.toolEvents
                      : (streamedToolEvents.length > 0 ? streamedToolEvents : undefined);
                  const mergedApprovals = mergeApprovals(existing?.pendingApprovals, streamedApprovals);
                  const partialMsg: ChatMessage = {
                    id: aiMsgId,
                    sender: 'amadeus',
                    content: streamDone && existing ? existing.content : (fullStreamResponse || subtitleText),
                    timestamp: existing?.timestamp ?? Date.now(),
                    emotion: streamDone && existing ? existing.emotion : currentMeta.emotion,
                    pose: streamDone && existing ? existing.pose : currentMeta.pose,
                    camera: streamDone && existing ? existing.camera : currentMeta.camera,
                    recalledMemories: currentMeta.recalledIds ?? matched.map((m: MemoryItem) => m.id),
                    ttsResponse:
                      streamDone && existing ? existing.ttsResponse : (fullStreamTts || accumulatedTtsText || undefined),
                    toolEvents: mergedToolEvents,
                    pendingApprovals: mergedApprovals,
                  };
                  const nextList = existing
                    ? prev.map((m) => (m.id === aiMsgId ? partialMsg : m))
                    : [...prev, partialMsg];
                  MemoryService.saveActiveSession(turnSessionId, nextList);
                  return nextList;
                });
              };
              // canonical JP mode: speak the Japanese line, or fallback safely to convLang only when no <!--ja:...--> appeared at all
              if (canonicalJp) {
                if (ttsText) {
                  if (speaker) speaker.enqueue(ttsText, reveal, visual?.emotion);
                  else reveal();
                } else if (accumulatedTtsText) {
                  if (speaker) speaker.enqueue('', reveal, visual?.emotion);
                  else reveal();
                } else {
                  if (speaker) speaker.enqueue(sentence, reveal, visual?.emotion, getConvSpeakFallback());
                  else reveal();
                }
              } else {
                if (speaker) speaker.enqueue(sentence, reveal, visual?.emotion);
                else reveal();
              }
            },
          },
        }
      );

      if (result.aborted || !isTurnActive()) {
        speaker?.cancel();
        return;
      }

      streamDone = true;
      if (result.toolEvents && result.toolEvents.length > 0) {
        streamedToolEvents = result.toolEvents;
      }
      if (result.pendingApprovals && result.pendingApprovals.length > 0) {
        streamedApprovals = result.pendingApprovals;
      }

      const finalEntry: ClientTurnTelemetry = {
        timestamp: turnTs,
        e2eTtfaMs: measuredTtfaMs ?? Math.round(performance.now() - sentAt),
        sttMs: turnSttMs,
        backend: result.metrics ?? null,
        audio: SpeechService.getLastAudioMetrics(),
      };
      setLastTurnTelemetry(finalEntry);
      setTurnTelemetryHistory((prev) => [...prev.slice(-19), finalEntry]);

      const finalRecalledIds = result.recalledMemories ?? matched.map((m: MemoryItem) => m.id);
      setRecalledMemoryIds(finalRecalledIds);
      if (finalRecalledIds.length > 0) setMemoryPulse((p) => p + 1);
      if (result.affectState) setAffectState(result.affectState);
      if (result.pendingApprovals && result.pendingApprovals.length > 0) {
        setSessionPendingApprovals((prev) => {
          const map = new Map(prev.map((a) => [a.id, a]));
          result.pendingApprovals!.forEach((a) => map.set(a.id, a));
          return Array.from(map.values());
        });
      }

      setAiStatus(result.status);
      if (!streamedAny) setCurrentSubtitle(result.response);
      if (leadTransitionTimerRef.current !== null) {
        window.clearTimeout(leadTransitionTimerRef.current);
        leadTransitionTimerRef.current = null;
      }

      const finalPose = result.pose || 'default';
      currentMeta = { ...currentMeta, recalledIds: finalRecalledIds };
      if (!streamedAny) {
        currentMeta = { emotion: result.emotion, pose: result.pose, camera: result.camera, recalledIds: finalRecalledIds };
        if (result.leadEmotion && (result.leadEmotion !== result.emotion || (result.leadPose && result.leadPose !== finalPose))) {
          const initialPose = result.leadPose || 'default';
          preloadEmotionSprites(result.leadEmotion, initialPose, result.camera);
          preloadEmotionSprites(result.emotion, finalPose, result.camera);
          setCurrentEmotion(result.leadEmotion);
          setCurrentPose(initialPose);
          setCurrentCamera(result.camera);
          leadTransitionTimerRef.current = window.setTimeout(() => {
            leadTransitionTimerRef.current = null;
            if (!isTurnActive()) return;
            setCurrentEmotion(result.emotion);
            setCurrentPose(finalPose);
            setCurrentCamera(result.camera);
          }, 1500);
        } else {
          setCurrentEmotion(result.emotion);
          setCurrentPose(finalPose);
          setCurrentCamera(result.camera);
          if (result.affectState) setAffectState(result.affectState);
        }
      }

      if (result.decommissionNotice) {
        setModelNotice(result.decommissionNotice);
      }
      if (result.fallbackModel && result.fallbackModel !== currentModel) {
        setCurrentModel(result.fallbackModel);
        localStorage.setItem('amadeus_selected_model', result.fallbackModel);
      }

      if (result.isError) {
        cancelPendingFiller();
        speaker?.cancel();
        setErrorNotice(result.response);
        setCurrentEmotion('worried');
        setCurrentPose('default');
        return;
      }

      if (voiceSettings.microFillersEnabled && streamedAny) {
        if (speaker) {
          shouldWarmFillerOnEnd = true;
        } else {
          void SpeechService.warmFillerCache(speakOpts, fillerVariant);
        }
      }

      if (result.learnedMemory) {
        if (result.learnedMemory.id) {
          await refreshPersonaMemories(backendHealth);
          if (!isTurnActive()) return;
        } else {
          MemoryService.addMemory(persona.id, {
            category: 'user',
            title: result.learnedMemory.title,
            triggerKeywords: [result.learnedMemory.title.toLowerCase()],
            content: result.learnedMemory.content,
            emotionalWeight: result.learnedMemory.emotionalWeight || 'Factual',
            source: 'learned',
          });
          setPersona(MemoryService.getPersona(persona.id));
        }
        setLearnedNotification(`${t.appNotices.learnedToastPrefix}: "${result.learnedMemory.title}"`);
      }

      preloadEmotionSprites(result.emotion, result.pose, result.camera);

      if (streamedAny) {
        fullStreamResponse = result.response || subtitleText;
        fullStreamTts = result.ttsResponse || accumulatedTtsText;
        currentMeta = {
          emotion: result.emotion,
          pose: result.pose,
          camera: result.camera,
          recalledIds: finalRecalledIds,
        };
        if (fullStreamResponse) {
          setHistory((prev) => {
            if (!isTurnActive()) return prev;
            const existing = prev.find((m) => m.id === aiMsgId);
            const finalMsg: ChatMessage = {
              id: aiMsgId,
              sender: 'amadeus',
              content: fullStreamResponse,
              timestamp: existing?.timestamp ?? Date.now(),
              emotion: result.emotion,
              pose: result.pose,
              camera: result.camera,
              recalledMemories: finalRecalledIds,
              ttsResponse: fullStreamTts || undefined,
              toolEvents:
                result.toolEvents && result.toolEvents.length > 0
                  ? result.toolEvents
                  : existing?.toolEvents,
              pendingApprovals: mergeApprovals(existing?.pendingApprovals, streamedApprovals),
            };
            const syncedHistory = existing
              ? prev.map((m) => (m.id === aiMsgId ? finalMsg : m))
              : [...prev, finalMsg];
            MemoryService.saveActiveSession(turnSessionId, syncedHistory);
            return syncedHistory;
          });
        }
        setSessions(MemoryService.getSessionLogs());
        speaker?.end();
      } else {
        speaker?.cancel();
        const aiMessage: ChatMessage = {
          id: aiMsgId,
          sender: 'amadeus',
          content: result.response,
          timestamp: Date.now(),
          emotion: result.emotion,
          pose: result.pose,
          camera: result.camera,
          recalledMemories: finalRecalledIds,
          ttsResponse: result.ttsResponse,
          toolEvents: result.toolEvents && result.toolEvents.length > 0 ? result.toolEvents : undefined,
          pendingApprovals: result.pendingApprovals && result.pendingApprovals.length > 0 ? result.pendingApprovals : undefined,
        };
        setHistory((prev) => {
          if (!isTurnActive()) return prev;
          const updatedHistory = [...prev, aiMessage];
          MemoryService.saveActiveSession(turnSessionId, updatedHistory);
          return updatedHistory;
        });
        setSessions(MemoryService.getSessionLogs());
        speak(
          result.response,
          result.emotion,
          result.ttsResponse,
          false,
          voiceSettings.microFillersEnabled
            ? () => {
                void SpeechService.warmFillerCache(speakOpts, fillerVariant);
              }
            : undefined
        );
      }
    } catch (err: unknown) {
      if (!isTurnActive()) return;
      speaker?.cancel();
      console.error('Failed to query Amadeus:', err);
      const message = t.appNotices.connectionError;
      setCurrentSubtitle(message);
      setErrorNotice(message);
      setCurrentEmotion('worried');
      setCurrentPose('default');
    } finally {
      cancelPendingFiller();
      if (isTurnActive()) {
        setActiveToolStatus(null);
        setIsProcessing(false);
      }
    }
  };

  const triggerCallGreeting = async (targetSessionId: string, shouldSpeak: boolean) => {
    const turnId = ++activeTurnIdRef.current;
    const isGreetingActive = () =>
      mountedRef.current && activeTurnIdRef.current === turnId && sessionIdRef.current === targetSessionId;

    const localGreet = AIService.queryOfflineAutonomousEvent('call_greeting', [], convLang);
    const initialMsgId = newId();
    const initialMsgs: ChatMessage[] = [
      {
        id: initialMsgId,
        sender: 'amadeus',
        content: localGreet.response,
        timestamp: Date.now(),
        emotion: localGreet.emotion,
        pose: localGreet.pose,
        camera: localGreet.camera,
      },
    ];
    setHistory(initialMsgs);
    setCurrentSubtitle(localGreet.response);
    setCurrentEmotion(localGreet.emotion);
    setCurrentPose(localGreet.pose);
    setCurrentCamera(localGreet.camera);
    MemoryService.saveActiveSession(targetSessionId, initialMsgs, true);
    setSessions(MemoryService.getSessionLogs());

    const canQueryOnline =
      (llmSettings.idleInitiativeMode || 'voice') !== 'off' &&
      hasLlmKey &&
      currentModel !== OFFLINE_MODEL_ID;

    if (!canQueryOnline) {
      if (shouldSpeak && isGreetingActive()) speak(localGreet.response, localGreet.emotion);
      return;
    }

    try {
      const greetStart = performance.now();
      const greetTs = Date.now();
      const result = await AIService.queryAmadeus(
        '[ATENDIMENTO]',
        persona,
        [],
        apiKey,
        [],
        targetSessionId,
        currentModel,
        { ...llmSettings, ...langOpts, systemEvent: 'call_greeting' }
      );
      if (!isGreetingActive()) return;
      if (!result.isError && result.response) {
        const greetMs = Math.round(performance.now() - greetStart);
        const greetEntry: ClientTurnTelemetry = {
          timestamp: greetTs,
          e2eTtfaMs: greetMs,
          sttMs: null,
          backend: result.metrics ?? null,
          audio: SpeechService.getLastAudioMetrics(),
        };
        setTtfaMs(greetMs);
        setLastTurnTelemetry(greetEntry);
        setTurnTelemetryHistory((prev) => [...prev.slice(-19), greetEntry]);
        const liveMsg: ChatMessage = {
          id: initialMsgId,
          sender: 'amadeus',
          content: result.response,
          timestamp: Date.now(),
          emotion: result.emotion,
          pose: result.pose || 'default',
          camera: result.camera,
          ttsResponse: result.ttsResponse,
        };
        setAiStatus(result.status);
        if (result.affectState) setAffectState(result.affectState);
        setHistory((prev) => (prev.length <= 1 ? [liveMsg] : prev));
        setCurrentSubtitle(result.response);
        setCurrentEmotion(result.emotion);
        setCurrentPose(result.pose || 'default');
        setCurrentCamera(result.camera);
        MemoryService.saveActiveSession(targetSessionId, [liveMsg], true);
        setSessions(MemoryService.getSessionLogs());
        if (shouldSpeak) speak(result.response, result.emotion, result.ttsResponse);
        return;
      }
    } catch (e) {
      if (!isGreetingActive()) return;
      console.warn('[OpenAmadeus] Dynamic call greeting fallback:', e);
    }
    if (shouldSpeak && isGreetingActive()) speak(localGreet.response, localGreet.emotion);
  };

  // Start new clean conversation
  const handleNewSession = (skipArchive: boolean = false) => {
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
    setIsSpeaking(false);
    setIsProcessing(false);
    setActiveToolStatus(null);
    setErrorNotice(null);
    if (!skipArchive && history.length > 0) {
      MemoryService.saveActiveSession(sessionId, history, false);
      void BackendService.closeSession(sessionId);
    }
    const newSessionId = MemoryService.archiveAndStartNewSession(history, skipArchive);
    sessionIdRef.current = newSessionId;
    setSessionId(newSessionId);
    if (backendHealth) void hydrateCognitiveState(uiLang, newSessionId);
    void triggerCallGreeting(newSessionId, false);
  };

  // Switch to a previous session from the sidebar (without altering list order)
  const handleSelectSession = async (selectedId: string) => {
    if (selectedId === sessionId) return;
    const expectedFromId = sessionId;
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
    setIsSpeaking(false);
    setIsProcessing(false);
    setActiveToolStatus(null);
    setErrorNotice(null);

    if (history.length > 0) {
      MemoryService.saveActiveSession(sessionId, history, false);
      void BackendService.closeSession(sessionId);
    }

    let loaded = MemoryService.loadSession(selectedId);
    if (!loaded || loaded.length === 0) {
      loaded = await BackendService.getSessionMessages(selectedId);
      if (!mountedRef.current || sessionIdRef.current !== expectedFromId) return;
      if (loaded && loaded.length > 0) {
        MemoryService.saveActiveSession(selectedId, loaded, false);
      }
    }

    if (loaded && loaded.length > 0) {
      sessionIdRef.current = selectedId;
      setSessionId(selectedId);
      setHistory(loaded);
      setSessions(MemoryService.getSessionLogs());
      if (backendHealth) void hydrateCognitiveState(uiLang, selectedId);
      const lastAi = [...loaded].reverse().find((m) => m.sender === 'amadeus');
      if (lastAi) {
        setCurrentSubtitle(lastAi.content);
        setCurrentEmotion(lastAi.emotion || 'neutral');
        setCurrentPose(lastAi.pose || 'default');
      }
    }
  };

  // Delete session
  const handleDeleteSession = (delId: string) => {
    MemoryService.deleteSession(delId);
    BackendService.deleteSession(delId);
    setSessions(MemoryService.getSessionLogs());
    if (sessionId === delId) {
      handleNewSession(true);
    }
  };

  // Speech recognition initialization & mic config sync
  const sendRef = useRef(handleSendMessage);
  sendRef.current = handleSendMessage;

  useEffect(() => {
    SpeechService.setMicConfig({
      mode: voiceSettings.micMode || 'ptt',
      apiKey,
      sttKeyMode: voiceSettings.sttKeyMode || 'unified',
      separateGroqSttKey: voiceSettings.separateGroqSttKey || localStorage.getItem('amadeus_groq_stt_key') || '',
      allowSttWebSpeechFallback: voiceSettings.allowSttWebSpeechFallback !== false,
      vadSensitivity: voiceSettings.vadSensitivity ?? 1.0,
      smartTurnEnabled: voiceSettings.smartTurnEnabled !== false,
      lang: getBcp47Lang(convLang),
    });
  }, [
    convLang,
    voiceSettings.micMode,
    voiceSettings.sttKeyMode,
    voiceSettings.separateGroqSttKey,
    voiceSettings.allowSttWebSpeechFallback,
    voiceSettings.vadSensitivity,
    voiceSettings.smartTurnEnabled,
    apiKey,
  ]);

  useEffect(() => {
    SpeechService.initRecognition(
      (transcript) => {
        setInterimTranscript('');
        if (transcript.trim()) sendRef.current(transcript.trim());
      },
      (listening) => {
        setIsListening(listening);
        if (listening) setMicError(null);
        else setInterimTranscript('');
      },
      (message) => setMicError(message),
      (interim) => setInterimTranscript(interim),
      () => setCurrentEmotion('thinking')
    );
  }, []);

  // Spacebar Push-to-Talk shortcut when focus is outside inputs and modals
  useEffect(() => {
    if (callState !== 'connected' || isMemoryModalOpen || isSettingsModalOpen || isLegalModalOpen)
      return;

    const isInteractiveElement = (el: EventTarget | null): boolean => {
      if (!(el instanceof HTMLElement)) return false;
      const tag = el.tagName;
      return (
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        tag === 'BUTTON' ||
        el.isContentEditable
      );
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      if ((voiceSettings.micMode || 'ptt') !== 'ptt' || isProcessing) return;
      if (isInteractiveElement(e.target)) return;
      e.preventDefault();
      SpeechService.startPushToTalk();
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      if ((voiceSettings.micMode || 'ptt') !== 'ptt') return;
      if (isInteractiveElement(e.target)) return;
      e.preventDefault();
      SpeechService.stopPushToTalk();
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [callState, voiceSettings.micMode, isProcessing, isMemoryModalOpen, isSettingsModalOpen, isLegalModalOpen]);

  const handleToggleMic = () => {
    if (!SpeechService.isRecognitionSupported()) {
      setMicError(t.appNotices.micUnsupported);
      return;
    }
    SpeechService.toggleListening();
  };

  // Reset impatience timer while the operator is actively typing
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) {
        lastTypingAtRef.current = Date.now();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // 2-Stage Contextual Impatience when conversation stops mid-way
  useEffect(() => {
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }

    const initiativeMode = llmSettings.idleInitiativeMode || 'voice';
    const hasUserSpoken = history.some((m) => m.sender === 'user');
    if (
      callState !== 'connected' ||
      initiativeMode === 'off' ||
      !hasUserSpoken ||
      isProcessing ||
      isSpeaking ||
      isListening ||
      idleStageRef.current >= 2
    ) {
      return;
    }

    const nextStage: AutonomousEventType =
      idleStageRef.current === 0 ? 'idle_stage_1' : 'idle_stage_2';
    const delayMs =
      idleStageRef.current === 0
        ? 95_000 + Math.floor(Math.random() * 25_000)
        : 145_000 + Math.floor(Math.random() * 25_000);
    const effectSessionId = sessionId;
    const effectTurnSnap = activeTurnIdRef.current;

    const scheduleIdle = (waitMs: number) => {
      idleTimerRef.current = window.setTimeout(async () => {
        idleTimerRef.current = null;
        if (!mountedRef.current || sessionIdRef.current !== effectSessionId || activeTurnIdRef.current !== effectTurnSnap) {
          return;
        }
        const elapsedSinceTyping = Date.now() - lastTypingAtRef.current;
        if (elapsedSinceTyping < delayMs) {
          scheduleIdle(delayMs - elapsedSinceTyping);
          return;
        }
        idleStageRef.current += 1;
        try {
          const result = await AIService.queryAmadeus(
            '[SILENCIO]',
            persona,
            [],
            apiKey,
            history,
            effectSessionId,
            currentModel,
            { ...llmSettings, ...langOpts, systemEvent: nextStage }
          );
          if (!mountedRef.current || sessionIdRef.current !== effectSessionId || activeTurnIdRef.current !== effectTurnSnap) {
            return;
          }
          if (!result.isError && result.response) {
            const finalPose = result.pose || 'crossed_arms';
            preloadEmotionSprites(result.emotion, finalPose, result.camera);
            setCurrentSubtitle(result.response);
            setCurrentEmotion(result.emotion);
            setCurrentPose(finalPose);
            setCurrentCamera(result.camera);
            if (result.affectState) setAffectState(result.affectState);

            const idleMsg: ChatMessage = {
              id: newId(),
              sender: 'amadeus',
              content: result.response,
              timestamp: Date.now(),
              emotion: result.emotion,
              pose: finalPose,
              camera: result.camera,
              ttsResponse: result.ttsResponse,
            };
            setHistory((prev) => {
              if (sessionIdRef.current !== effectSessionId) return prev;
              const updated = [...prev, idleMsg];
              MemoryService.saveActiveSession(effectSessionId, updated);
              return updated;
            });
            setSessions(MemoryService.getSessionLogs());

            if (initiativeMode === 'voice') {
              speak(result.response, result.emotion, result.ttsResponse);
            }
          }
        } catch (err) {
          console.warn('[OpenAmadeus] Idle initiative skipped:', err);
        }
      }, waitMs);
    };

    scheduleIdle(delayMs);

    return () => {
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
    };
  }, [
    callState,
    llmSettings.idleInitiativeMode,
    history,
    isProcessing,
    isSpeaking,
    isListening,
  ]);

  // Connect Call Handler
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

  // Disconnect Call Handler
  const handleEndCall = () => {
    activeTurnIdRef.current += 1;
    BackendService.cancelChatStream();
    if (leadTransitionTimerRef.current !== null) {
      window.clearTimeout(leadTransitionTimerRef.current);
      leadTransitionTimerRef.current = null;
    }
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }
    SpeechService.stopSpeaking();
    SpeechService.stopListening(true);
    setIsSpeaking(false);
    setIsProcessing(false);
    setActiveToolStatus(null);
    setIsListening(false);
    setInterimTranscript('');
    if (history.length > 0) {
      void BackendService.closeSession(sessionId);
    }
    setCallState('disconnected');
  };

  // Re-dial Call
  const handleRestartCall = () => {
    setCallState('incoming');
  };

  // Render Incoming Call Screen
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

  // Render Disconnected Screen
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
            onClick={handleRestartCall}
            className="copper-capsule w-full py-3 text-amber-200 font-bold text-xs hover:text-white transition-all flex items-center justify-center gap-2"
          >
            <Phone className="w-4 h-4 text-orange-400" />
            <span className="engraved-serif tracking-widest">{t.disconnected.reconnectBtn}</span>
          </button>
        </div>
      </div>
    );
  }

  // Render Connected Workspace (Hybrid: Terminal Mode OR Call Mode)
  return (
    <div className="relative w-full h-screen flex flex-col justify-between bg-[#09090b] overflow-hidden select-none font-mono">
      {/* Background Grid & Binary Texture */}
      <LabBackground scanlines={scanlines} />

      {/* Top Header Bar */}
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
        onOpenLegal={() => setIsLegalModalOpen(true)}
        voiceSettings={voiceSettings}
        llmSettings={llmSettings}
        onOpenSettingsWithSection={handleOpenSettingsWithSection}
        ttfaMs={ttfaMs}
        lastTurnTelemetry={lastTurnTelemetry}
        onChangeUiLang={handleSelectUiLang}
        onChangeConvLang={handleSelectConvLang}
        onToggleCanonicalJp={() => handleSaveVoiceSettings({ ...voiceSettings, canonicalJpVoice: !voiceSettings.canonicalJpVoice })}
      />

      {/* Microphone problem banner */}
      {micError && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-50 w-full max-w-2xl px-4">
          <div className="flex items-start gap-2 p-2.5 rounded border border-orange-500/50 bg-[#261505]/95 text-amber-200 text-xs font-sans shadow-lg">
            <MicOff className="w-4 h-4 shrink-0 mt-0.5 text-orange-400" />
            <span className="flex-1">{micError}</span>
            <button
              onClick={() => setMicError(null)}
              className="shrink-0 hover:text-white"
              title="Fechar aviso"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {/* Real-Time Learning Toast */}
      {learnedNotification && (
        <div className="absolute top-16 right-6 z-50 px-4 py-2 rounded bg-[#1b152b] border border-purple-500 text-purple-200 text-xs shadow-[0_0_20px_rgba(168,85,247,0.4)] flex items-center gap-2 animate-bounce font-mono">
          <Sparkles className="w-4 h-4 text-purple-400" />
          <span className="font-bold">{learnedNotification}</span>
        </div>
      )}

      {/* ================= MAIN CONTENT AREA ================= */}
      <div className="flex-1 flex overflow-hidden relative z-10">
        {viewMode === 'terminal' ? (
          /* ================= VIEW 1: TERMINAL & CHAT MODE (Split-View) ================= */
          <>
            {/* Left Collapsible Sidebar */}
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
            />

            {/* Central Chat Feed & Prompt Bar */}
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
              />
            </main>

            {/* Right Companion Panel: Kurisu Live Stage */}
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
            />
          </>
        ) : (
          /* ================= VIEW 2: VISUAL NOVEL CALL MODE (Cinematic Fullscreen) ================= */
          <main className="flex-1 flex flex-col justify-between items-center relative overflow-hidden">
            {/* Center Character Stage */}
            <div className="relative flex-1 w-full min-h-0 overflow-hidden flex items-center justify-center">
              <AmadeusSpriteView
                lang={uiLang}
                emotion={currentEmotion}
                pose={currentPose}
                camera={currentCamera}
                cameraMode={defaultCamera}
                onChangeCameraMode={handleSaveDefaultCamera}
                isListening={isListening}
                isProcessing={isProcessing}
                memoryPulse={memoryPulse}
                isSpeaking={isSpeaking}
                scanlines={scanlines}
                className="h-full w-full"
              />
            </div>

            {/* Bottom Section: Voice Oscilloscope, Subtitles & Control Bar */}
            <div className="w-full bg-gradient-to-t from-[#08090d] via-[#0c0e12]/95 to-transparent px-4 pb-2 z-20 space-y-2">
              {/* Atmospheric Voice Oscilloscope prominently above subtitles in Call Mode */}
              <div className="w-full max-w-5xl mx-auto">
                <AudioOscilloscope
                  lang={uiLang}
                  isActive={isSpeaking}
                  isListening={isListening}
                  className="h-12 w-full"
                />
              </div>

              {/* Compact HITL Tool Approval Banner in Call Mode */}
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

              {/* Widescreen Brushed Steel Deck Subtitle Box */}
              <SubtitleBox
                lang={uiLang}
                speakerName={persona.name}
                text={currentSubtitle}
                emotion={currentEmotion}
                isProcessing={isProcessing}
                onTopicClick={handleSendMessage}
                showEmotionHud={showEmotionHud}
              />

              {/* Clockwork Astrolabe & Metallic Pill Call Control Bar */}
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
              />
            </div>
          </main>
        )}
      </div>

      {/* Modais Carregados Sob Demanda (Lazy Loaded) */}
      <React.Suspense fallback={null}>
        {isMemoryModalOpen && (
          <MemoryInspectorModal
            lang={uiLang}
            isOpen={isMemoryModalOpen}
            onClose={() => setIsMemoryModalOpen(false)}
            persona={persona}
            recalledMemoryIds={recalledMemoryIds}
            onMemoryAdded={refreshPersonaMemories}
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
          />
        )}

        {isLegalModalOpen && (
          <LegalNoticeModal
            lang={uiLang}
            isOpen={isLegalModalOpen}
            onClose={() => setIsLegalModalOpen(false)}
          />
        )}
      </React.Suspense>
    </div>
  );
};
