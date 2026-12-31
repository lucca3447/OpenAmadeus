import { useState, useEffect, useCallback, useRef } from 'react';
import { getStoredWorkerToken } from '../utils/workerEndpoint';
import {
  AffectState,
  AppLanguage,
  AudioTurnMetrics,
  LLMFallbackSettings,
  TtsFallbackEngine,
  VoiceSettings,
} from '../types/amadeus';
import type { AvatarRendererKind } from '../types/avatar';
import type { SpeechToFaceDriverPreference } from '../services/avatar/types';
import { isAmadeusPersona, VRM_HUKE_STORAGE_KEY } from '../services/avatar/vrmHukeConfig';
import {
  AIProvider,
  AIStatus,
  ModelOption,
  OFFLINE_MODEL_ID,
  OFFLINE_MODEL_OPTION,
  OFFLINE_ONLY_OPTION,
  clearModelCache,
  createConnectionFromPreset,
  findEnabledGroqKey,
  getModelOptionsForProvider,
  migrateLegacyLlmSettings,
  suggestPresetFromKeyPrefix,
} from '../services/llmCatalog';
import { BackendHealth, BackendService } from '../services/backendService';
import { SpeechService, applyAffectProsody, type SpeakOptions } from '../services/speechService';
import { getBcp47Lang, getUiText, normalizeAppLang } from '../i18n';

export const DEFAULT_TTS_FALLBACKS: TtsFallbackEngine[] = [
  'qwen_local',
  'pocket',
  'kokoro',
  'edge_rvc',
  'web_speech',
];

export const DEFAULT_LLM_SETTINGS: LLMFallbackSettings = {
  allowModelFallback: true,
  allowOfflineSimulatorFallback: true,
  idleInitiativeMode: 'voice',
  allowAutoOpenMedia: false,
  enableSubtext: false,
  enableReasoning: false,
  autoPauseGames: true,
  musicSensorEnabled: true,
  openAniMode: 'off',
};

export const DEFAULT_VOICE_SETTINGS: VoiceSettings = {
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
  pocketRefVoice: '',
  pocketVoiceConsent: false,
  stream: false,
  useNeural: true,
  neuralVoice: 'pt-BR-FranciscaNeural',
  useRvc: true,
  rvcModel: 'KurisuRVCv147',
  micMode: 'ptt',
  micDeviceId: '',
  sttKeyMode: 'unified',
  separateGroqSttKey: '',
  localSttEngine: 'auto',
  allowSttWebSpeechFallback: true,
  vadSensitivity: 1.0,
  allowTtsFallback: true,
  allowedTtsFallbacks: DEFAULT_TTS_FALLBACKS,
  prosodyFromAffect: false,
  smartTurnEnabled: true,
  voiceDuplexEnabled: true,
  microFillersEnabled: false,
  speakerphoneMode: false,
  minSpeechMs: 350,
  wakeWordEnabled: false,
  wakeWordPhrases: 'amadeus, kurisu',
  wakeWordWindowSec: 15,
};

function safeGet(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSet(key: string, value: string): void {
  try {
    localStorage.setItem(key, value);
  } catch {
    // ignore storage quota / private mode errors
  }
}

interface UsePersistedSettingsParams {
  backendHealth: BackendHealth | null;
  affectState: AffectState | null;
  setIsSpeaking: (v: boolean) => void;
  setTtfaMs: (v: number | null) => void;
  setErrorNotice: (msg: string | null) => void;
}

export function usePersistedSettings({
  backendHealth,
  affectState,
  setIsSpeaking,
  setTtfaMs,
  setErrorNotice,
}: UsePersistedSettingsParams) {
  const [activePersonaId, setActivePersonaId] = useState<string>(() => {
    const saved = (safeGet('amadeus_persona_id') || '').trim();
    if (!saved || saved === 'kurisu') return 'amadeus_kurisu';
    return saved;
  });

  const [viewMode, setViewMode] = useState<'terminal' | 'call'>(() =>
    safeGet('amadeus_view_mode') === 'call' ? 'call' : 'terminal'
  );

  const [isSidebarOpen, setIsSidebarOpen] = useState<boolean>(() => {
    if (typeof window !== 'undefined' && window.innerWidth < 768) return false;
    const saved = safeGet('amadeus_sidebar_open');
    return saved !== null ? saved === 'true' : true;
  });

  const [llmSettings, setLlmSettings] = useState<LLMFallbackSettings>(() => {
    const legacyKey = safeGet('amadeus_gemini_key') || '';
    let base: LLMFallbackSettings = { ...DEFAULT_LLM_SETTINGS };
    const raw = safeGet('amadeus_llm_settings');
    if (raw) {
      try {
        base = { ...DEFAULT_LLM_SETTINGS, ...JSON.parse(raw) };
      } catch (e) {
        console.error(e);
      }
    }
    const migrated = migrateLegacyLlmSettings(legacyKey, base);
    if (migrated !== base) {
      safeSet('amadeus_llm_settings', JSON.stringify(migrated));
    }
    return migrated;
  });

  const connections = llmSettings.connections || [];
  const enabledConnections = connections.filter((c) => c.enabled);
  const firstCloudKey = enabledConnections.find((c) => Boolean(c.apiKey && c.apiKey.trim()))?.apiKey?.trim() || '';
  const groqUnifiedKey = findEnabledGroqKey(connections);
  const apiKey = groqUnifiedKey || firstCloudKey;

  const [aiStatus, setAiStatus] = useState<AIStatus>(() =>
    enabledConnections.length > 0 ? { kind: 'pending' } : { kind: 'offline' }
  );

  const [voiceSettings, setVoiceSettings] = useState<VoiceSettings>(() => {
    const val = safeGet('amadeus_voice_settings');
    const sttKeyFallback = safeGet('amadeus_groq_stt_key') || '';
    if (val) {
      try {
        const parsed = JSON.parse(val);
        return {
          ...DEFAULT_VOICE_SETTINGS,
          separateGroqSttKey: sttKeyFallback,
          ...parsed,
          allowedTtsFallbacks: Array.isArray(parsed.allowedTtsFallbacks)
            ? parsed.allowedTtsFallbacks
            : DEFAULT_TTS_FALLBACKS,
        };
      } catch (e) {
        console.error(e);
      }
    }
    return { ...DEFAULT_VOICE_SETTINGS, separateGroqSttKey: sttKeyFallback };
  });

  const [defaultCamera, setDefaultCamera] = useState<'auto' | 'closeup' | 'medium' | 'full'>(() => {
    const saved = safeGet('amadeus_default_camera');
    return saved === 'closeup' || saved === 'medium' || saved === 'full' ? saved : 'auto';
  });

  const [avatarRenderer, setAvatarRenderer] = useState<AvatarRendererKind>(() => {
    const saved = safeGet('amadeus_avatar_renderer');
    if (saved === 'sprite_2d' || saved === 'vrm_3d' || saved === 'live2d') return saved;
    return 'sprite_25d';
  });

  const [speechDriverPreference, setSpeechDriverPreference] = useState<SpeechToFaceDriverPreference>(() => {
    const saved = safeGet('amadeus_speech_driver');
    if (
      saved === 'headaudio' ||
      saved === 'wlipsync' ||
      saved === 'callable_lipsync' ||
      saved === 'formant'
    ) {
      return saved;
    }
    return 'auto';
  });

  useEffect(() => {
    SpeechService.setActiveAvatarRenderer(avatarRenderer);
  }, [avatarRenderer]);

  useEffect(() => {
    SpeechService.setSpeechDriverPreference(speechDriverPreference);
  }, [speechDriverPreference]);

  const [scanlines, setScanlines] = useState<boolean>(() => safeGet('amadeus_scanlines') === 'true');
  const [vrmHukeOverride, setVrmHukeOverride] = useState<boolean | null>(() => {
    const val = safeGet(VRM_HUKE_STORAGE_KEY);
    if (val === 'true') return true;
    if (val === 'false') return false;
    return null;
  });
  const vrmHukeStyle = vrmHukeOverride ?? isAmadeusPersona(activePersonaId);
  const [showEmotionHud, setShowEmotionHud] = useState<boolean>(() => {
    const val = safeGet('amadeus_show_emotion_hud');
    return val !== null ? val === 'true' : true;
  });
  const [showThinkingBubble, setShowThinkingBubble] = useState<boolean>(() => {
    const val = safeGet('amadeus_show_thinking_bubble');
    return val !== null ? val === 'true' : true;
  });

  const [uiLang, setUiLang] = useState<AppLanguage>(() => {
    const stored = safeGet('amadeus_ui_lang');
    if (stored) return normalizeAppLang(stored);
    return normalizeAppLang(voiceSettings.uiLang || voiceSettings.lang || 'pt');
  });

  const convLang = normalizeAppLang(voiceSettings.lang);
  const t = getUiText(uiLang);
  const tRef = useRef(t);
  tRef.current = t;

  const canonicalJp = Boolean(voiceSettings.canonicalJpVoice) && convLang !== 'ja';
  const langOpts = { lang: convLang, canonicalVoice: canonicalJp };

  const serverLlmProvider: AIProvider = backendHealth?.activeLlmProvider || 'offline';
  const hasLlmKey = enabledConnections.length > 0 || serverLlmProvider !== 'offline';
  const selectedConnectionId = llmSettings.selectedConnectionId || null;
  const cognitiveConnectionId = llmSettings.cognitiveConnectionId || null;

  // Stable signature of enabled connections to avoid redundant catalog fetches on health-only updates
  const connectionsSig = enabledConnections
    .map((c) => `${c.id}|${c.codec}|${c.baseUrl}|${c.apiKey || ''}|${c.model || ''}|${c.presetId || ''}`)
    .join(';;');

  // Keep BackendService runtime LLM & VRAM Guard config in sync for all chat/voice callers
  useEffect(() => {
    BackendService.setActiveLlmConfig(
      connections,
      {
        vramProfile: llmSettings.vramProfile || 'auto',
        autoOffloadLocalTts: llmSettings.autoOffloadLocalTts !== false,
        autoOffloadLocalVision: llmSettings.autoOffloadLocalVision !== false,
      },
      selectedConnectionId,
      cognitiveConnectionId
    );
  }, [
    connectionsSig,
    connections.length,
    selectedConnectionId,
    cognitiveConnectionId,
    llmSettings.vramProfile,
    llmSettings.autoOffloadLocalTts,
    llmSettings.autoOffloadLocalVision,
  ]);

  useEffect(() => {
    if (!backendHealth) return;
    const remoteUrl = voiceSettings.qwenMode === 'local' ? '' : (voiceSettings.qwenRemoteUrl || '');
    void BackendService.configureGpuWorker(remoteUrl, getStoredWorkerToken() || undefined);
    void BackendService.updateVramProfile({
      profile: llmSettings.vramProfile || 'auto',
      autoOffloadLocalTts: llmSettings.autoOffloadLocalTts !== false,
      autoOffloadLocalVision: llmSettings.autoOffloadLocalVision !== false,
      openAniMode: llmSettings.openAniMode || 'off',
      ttsEngine: voiceSettings.engine || 'qwen3',
      qwenMode: voiceSettings.qwenMode || 'remote',
      qwenRemoteUrl: remoteUrl,
    });
  }, [
    backendHealth,
    llmSettings.vramProfile,
    llmSettings.autoOffloadLocalTts,
    llmSettings.autoOffloadLocalVision,
    llmSettings.openAniMode,
    voiceSettings.engine,
    voiceSettings.qwenMode,
    voiceSettings.qwenRemoteUrl,
  ]);

  const [modelOptions, setModelOptions] = useState<ModelOption[]>(() =>
    enabledConnections.length > 0 ? getModelOptionsForProvider('online') : [OFFLINE_ONLY_OPTION]
  );
  const [modelNotice, setModelNotice] = useState<string | null>(null);
  const [currentModel, setCurrentModel] = useState<string>(() => {
    const saved = safeGet('amadeus_selected_model');
    if (saved) return saved;
    const pinned = enabledConnections[0]?.model?.trim();
    return pinned || OFFLINE_MODEL_ID;
  });

  useEffect(() => {
    if (!hasLlmKey) {
      setModelOptions([OFFLINE_ONLY_OPTION]);
      setCurrentModel(OFFLINE_MODEL_ID);
      if (backendHealth !== null) {
        safeSet('amadeus_selected_model', OFFLINE_MODEL_ID);
      }
      return;
    }

    setAiStatus((prev) => (prev.kind === 'offline' ? { kind: 'pending' } : prev));

    // Seed immediately from pinned connection models while backend catalog resolves
    const pinnedSeed: ModelOption[] = enabledConnections
      .filter((c) => Boolean(c.model && c.model.trim()))
      .map((c, idx) => ({
        id: c.model!.trim(),
        label: c.model!.trim(),
        provider: c.presetId || (c.codec === 'gemini' ? 'gemini' : 'openai_compat'),
        connectionId: c.id,
        connectionLabel: c.label,
        codec: c.codec,
        isRecommended: idx === 0,
      }));
    if (pinnedSeed.length > 0) {
      setModelOptions((prev) => (prev.length <= 1 ? [...pinnedSeed, OFFLINE_MODEL_OPTION] : prev));
    }

    if (!backendHealth) return;

    let isMounted = true;
    BackendService.fetchLlmCatalog(enabledConnections, false)
      .then((snap) => {
        if (!isMounted || !snap || !snap.ok) return;
        const mapped: ModelOption[] = (snap.models || []).map((m) => ({
          id: m.id,
          label: m.label,
          provider: m.presetId || (m.isLocal ? 'local' : m.codec === 'gemini' ? 'gemini' : 'openai_compat'),
          connectionId: m.connectionId || null,
          connectionLabel: m.connectionLabel || null,
          codec: m.codec,
          isLocal: m.isLocal,
          isFree: m.isFree,
          loaded: m.loaded,
          estimatedVramMb: m.estimatedVramMb,
          capabilities: m.capabilities,
          isRecommended: m.isRecommended,
        }));
        const merged = mapped.length > 0 ? [...mapped, OFFLINE_MODEL_OPTION] : [...pinnedSeed, OFFLINE_MODEL_OPTION];
        setModelOptions(merged);
        try {
          localStorage.setItem('amadeus_cached_catalog_models', JSON.stringify(mapped));
        } catch {}
        setCurrentModel((prevModel) => {
          if (prevModel === OFFLINE_MODEL_ID && mapped.length > 0) {
            const firstId = mapped[0].id;
            safeSet('amadeus_selected_model', firstId);
            return firstId;
          }
          if (prevModel === OFFLINE_MODEL_ID) return prevModel;
          const exists = merged.some((m) => m.id === prevModel);
          if (!exists && mapped.length > 0) {
            const fallbackId = mapped[0].id;
            const fallbackLabel = mapped[0].label || fallbackId;
            setModelNotice(`${tRef.current.appNotices.modelMigratedPrefix} ${fallbackLabel}.`);
            safeSet('amadeus_selected_model', fallbackId);
            return fallbackId;
          }
          return prevModel;
        });
      })
      .catch((err) => {
        console.warn('[Amadeus] Background catalog fetch notice:', err);
      });

    return () => {
      isMounted = false;
    };
  }, [connectionsSig, hasLlmKey, backendHealth]);

  // Keyboard shortcut Ctrl+B for sidebar
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setIsSidebarOpen((prev) => {
          const next = !prev;
          safeSet('amadeus_sidebar_open', String(next));
          return next;
        });
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const handleSelectPersona = useCallback((personaId: string) => {
    const clean = (personaId || '').trim() || 'amadeus_kurisu';
    setActivePersonaId(clean);
    safeSet('amadeus_persona_id', clean);
  }, []);

  const handleSaveLlmSettings = useCallback((next: LLMFallbackSettings) => {
    const normalized: LLMFallbackSettings = {
      ...next,
      registryVersion: 2,
      connections: Array.isArray(next.connections) ? next.connections : [],
    };
    setLlmSettings(normalized);
    safeSet('amadeus_llm_settings', JSON.stringify(normalized));
  }, []);

  const handleSelectModel = useCallback(
    (model: string, connectionId?: string | null) => {
      setCurrentModel(model);
      safeSet('amadeus_selected_model', model);
      const resolvedConnId =
        connectionId !== undefined
          ? connectionId
          : model === OFFLINE_MODEL_ID
            ? null
            : modelOptions.find((m) => m.id === model)?.connectionId || null;
      setLlmSettings((prev) => {
        if ((prev.selectedConnectionId || null) === (resolvedConnId || null)) return prev;
        const next = { ...prev, selectedConnectionId: resolvedConnId || null };
        safeSet('amadeus_llm_settings', JSON.stringify(next));
        return next;
      });
    },
    [modelOptions]
  );

  const handleSaveDefaultCamera = useCallback((cam: 'auto' | 'closeup' | 'medium' | 'full') => {
    setDefaultCamera(cam);
    safeSet('amadeus_default_camera', cam);
  }, []);

  const handleSelectAvatarRenderer = useCallback((renderer: AvatarRendererKind) => {
    setAvatarRenderer(renderer);
    safeSet('amadeus_avatar_renderer', renderer);
  }, []);

  const handleSelectSpeechDriver = useCallback((driver: SpeechToFaceDriverPreference) => {
    setSpeechDriverPreference(driver);
    safeSet('amadeus_speech_driver', driver);
  }, []);

  const handleSwitchViewMode = useCallback((mode: 'terminal' | 'call') => {
    setViewMode(mode);
    safeSet('amadeus_view_mode', mode);
  }, []);

  const handleToggleSidebar = useCallback(() => {
    setIsSidebarOpen((prev) => {
      const next = !prev;
      safeSet('amadeus_sidebar_open', String(next));
      return next;
    });
  }, []);

  const handleSaveApiKey = useCallback((key: string, presetOverride?: string) => {
    const trimmed = key.trim();
    clearModelCache();
    setLlmSettings((prev) => {
      const list = [...(prev.connections || [])];
      if (!trimmed) {
        return prev;
      }
      const presetId = presetOverride || suggestPresetFromKeyPrefix(trimmed) || 'gemini';
      const existingIdx = list.findIndex((c) => (c.apiKey || '').trim() === trimmed);
      if (existingIdx >= 0) {
        list[existingIdx] = { ...list[existingIdx], enabled: true };
      } else {
        list.unshift(createConnectionFromPreset(presetId, { apiKey: trimmed, enabled: true }));
      }
      const next: LLMFallbackSettings = { ...prev, registryVersion: 2, connections: list };
      safeSet('amadeus_llm_settings', JSON.stringify(next));
      return next;
    });
    setAiStatus(trimmed ? { kind: 'pending' } : { kind: 'offline' });
  }, []);

  const handleSaveVoiceSettings = useCallback((settings: VoiceSettings) => {
    setVoiceSettings(settings);
    safeSet('amadeus_voice_settings', JSON.stringify(settings));
  }, []);

  const handleToggleScanlines = useCallback((forced?: boolean) => {
    setScanlines((prev) => {
      const next = typeof forced === 'boolean' ? forced : !prev;
      safeSet('amadeus_scanlines', String(next));
      return next;
    });
  }, []);

  const handleToggleVrmHukeStyle = useCallback((forced?: boolean) => {
    setVrmHukeOverride((prev) => {
      const current = prev ?? isAmadeusPersona(activePersonaId);
      const next = typeof forced === 'boolean' ? forced : !current;
      safeSet(VRM_HUKE_STORAGE_KEY, String(next));
      return next;
    });
  }, [activePersonaId]);

  const handleToggleEmotionHud = useCallback((forced?: boolean) => {
    setShowEmotionHud((prev) => {
      const next = typeof forced === 'boolean' ? forced : !prev;
      safeSet('amadeus_show_emotion_hud', String(next));
      return next;
    });
  }, []);

  const handleToggleThinkingBubble = useCallback((forced?: boolean) => {
    setShowThinkingBubble((prev) => {
      const next = typeof forced === 'boolean' ? forced : !prev;
      safeSet('amadeus_show_thinking_bubble', String(next));
      return next;
    });
  }, []);

  const handleToggleStream = useCallback(() => {
    setVoiceSettings((prev) => {
      const updated = { ...prev, stream: !prev.stream };
      safeSet('amadeus_voice_settings', JSON.stringify(updated));
      return updated;
    });
  }, []);

  const handleToggleMicMode = useCallback(() => {
    setVoiceSettings((prev) => {
      const next = (prev.micMode || 'ptt') === 'ptt' ? 'hands_free' : 'ptt';
      const updated: VoiceSettings = { ...prev, micMode: next };
      safeSet('amadeus_voice_settings', JSON.stringify(updated));
      return updated;
    });
  }, []);

  const handleSelectUiLang = useCallback((newLang: AppLanguage) => {
    setUiLang(newLang);
    safeSet('amadeus_ui_lang', newLang);
    setVoiceSettings((prev) => {
      const updated = { ...prev, uiLang: newLang };
      safeSet('amadeus_voice_settings', JSON.stringify(updated));
      return updated;
    });
  }, []);

  const handleSelectConvLang = useCallback((newLang: AppLanguage) => {
    const bcp = getBcp47Lang(newLang);
    setVoiceSettings((prev) => {
      const updated = { ...prev, lang: bcp };
      safeSet('amadeus_voice_settings', JSON.stringify(updated));
      return updated;
    });
  }, []);

  const buildSpeakOptions = useCallback(
    (emotion?: string): SpeakOptions => {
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
        pocketRefVoice: voiceSettings.pocketVoiceConsent ? (voiceSettings.pocketRefVoice || undefined) : undefined,
        pocketVoiceConsent: Boolean(voiceSettings.pocketVoiceConsent),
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
        allowedTtsFallbacks: voiceSettings.allowedTtsFallbacks || DEFAULT_TTS_FALLBACKS,
        onStart: () => setIsSpeaking(true),
        onEnd: () => setIsSpeaking(false),
        onError: (msg) => {
          setIsSpeaking(false);
          setErrorNotice(msg);
        },
      };
    },
    [voiceSettings, affectState, canonicalJp, convLang, setIsSpeaking, setErrorNotice]
  );

  const getConvSpeakFallback = useCallback((): Partial<SpeakOptions> => {
    const defaultNeural =
      convLang === 'en'
        ? 'en-US-JennyNeural'
        : convLang === 'ja'
          ? 'ja-JP-NanamiNeural'
          : convLang === 'zh'
            ? 'zh-CN-XiaoxiaoNeural'
            : 'pt-BR-FranciscaNeural';
    return {
      lang: getBcp47Lang(convLang),
      neuralVoice: voiceSettings.neuralVoice?.startsWith('ja-JP')
        ? defaultNeural
        : (voiceSettings.neuralVoice || defaultNeural),
    };
  }, [convLang, voiceSettings.neuralVoice]);

  const speak = useCallback(
    (
      text: string,
      emotion?: string,
      ttsResponse?: string,
      force = false,
      onFinished?: () => void,
      onMetrics?: (metrics: AudioTurnMetrics) => void
    ) => {
      if (!voiceSettings.enabled || (!force && !voiceSettings.autoSpeak)) {
        onFinished?.();
        return;
      }
      const sentAt = performance.now();
      const baseOpts = buildSpeakOptions(emotion);
      const hasJaTts = Boolean(canonicalJp && ttsResponse);
      const opts: SpeakOptions = canonicalJp && !hasJaTts ? { ...baseOpts, ...getConvSpeakFallback() } : baseOpts;
      if (onMetrics) opts.onMetrics = onMetrics;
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
    },
    [voiceSettings.enabled, voiceSettings.autoSpeak, buildSpeakOptions, canonicalJp, getConvSpeakFallback, setTtfaMs]
  );

  return {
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
    hasLlmKey,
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
  };
}
