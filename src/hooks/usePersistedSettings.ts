import { useState, useEffect, useCallback, useRef } from 'react';
import {
  AffectState,
  AppLanguage,
  AudioTurnMetrics,
  LLMFallbackSettings,
  TtsFallbackEngine,
  VoiceSettings,
} from '../types/amadeus';
import {
  AIProvider,
  AIStatus,
  ModelOption,
  OFFLINE_MODEL_ID,
  clearModelCache,
  detectCloudKeyFormat,
  fetchLiveModelOptions,
  getModelOptionsForKey,
  getModelOptionsForProvider,
} from '../services/llmCatalog';
import { BackendHealth, BackendService } from '../services/backendService';
import { SpeechService, applyAffectProsody, type SpeakOptions } from '../services/speechService';
import { getBcp47Lang, getUiText, normalizeAppLang } from '../i18n';

export const DEFAULT_TTS_FALLBACKS: TtsFallbackEngine[] = [
  'qwen_local',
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
  stream: false,
  useNeural: true,
  neuralVoice: 'pt-BR-FranciscaNeural',
  useRvc: true,
  rvcModel: 'KurisuRVCv147',
  micMode: 'ptt',
  micDeviceId: '',
  sttKeyMode: 'unified',
  separateGroqSttKey: '',
  allowSttWebSpeechFallback: true,
  vadSensitivity: 1.0,
  allowTtsFallback: true,
  allowedTtsFallbacks: DEFAULT_TTS_FALLBACKS,
  prosodyFromAffect: false,
  smartTurnEnabled: true,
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

  const [apiKey, setApiKey] = useState<string>(() => safeGet('amadeus_gemini_key') || '');
  const [aiStatus, setAiStatus] = useState<AIStatus>(() =>
    safeGet('amadeus_gemini_key') ? { kind: 'pending' } : { kind: 'offline' }
  );

  const [llmSettings, setLlmSettings] = useState<LLMFallbackSettings>(() => {
    const raw = safeGet('amadeus_llm_settings');
    if (raw) {
      try {
        return { ...DEFAULT_LLM_SETTINGS, ...JSON.parse(raw) };
      } catch (e) {
        console.error(e);
      }
    }
    return DEFAULT_LLM_SETTINGS;
  });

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

  const [scanlines, setScanlines] = useState<boolean>(() => safeGet('amadeus_scanlines') === 'true');
  const [showEmotionHud, setShowEmotionHud] = useState<boolean>(() => {
    const val = safeGet('amadeus_show_emotion_hud');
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
  const hasLocalLlmConfigured = Boolean(
    llmSettings.llmMode === 'local' ||
      llmSettings.llmMode === 'openai_compat' ||
      (llmSettings.localLlmBaseUrl && llmSettings.localLlmBaseUrl.trim()) ||
      (llmSettings.localLlmModel && llmSettings.localLlmModel.trim())
  );
  const primaryKeyFormat = detectCloudKeyFormat(apiKey);
  const firstValidBackupKey = (llmSettings.backupApiKeys || []).find((k) => {
    const fmt = detectCloudKeyFormat(k);
    return fmt === 'groq' || fmt === 'openrouter' || fmt === 'gemini';
  });
  const firstValidBackupFormat = firstValidBackupKey ? detectCloudKeyFormat(firstValidBackupKey) : 'empty';
  const effectiveCatalogKey =
    primaryKeyFormat === 'groq' || primaryKeyFormat === 'openrouter' || primaryKeyFormat === 'gemini'
      ? apiKey.trim()
      : firstValidBackupKey || '';

  const currentProvider: AIProvider =
    llmSettings.llmMode === 'local' || llmSettings.llmMode === 'openai_compat'
      ? llmSettings.llmMode
      : primaryKeyFormat === 'groq' || primaryKeyFormat === 'openrouter' || primaryKeyFormat === 'gemini'
        ? primaryKeyFormat
        : firstValidBackupFormat === 'groq' || firstValidBackupFormat === 'openrouter' || firstValidBackupFormat === 'gemini'
          ? firstValidBackupFormat
          : serverLlmProvider !== 'offline'
            ? serverLlmProvider
            : hasLocalLlmConfigured
              ? 'local'
              : 'offline';
  const hasLlmKey =
    Boolean(apiKey.trim()) ||
    Boolean(llmSettings.backupApiKeys && llmSettings.backupApiKeys.length > 0) ||
    serverLlmProvider !== 'offline' ||
    hasLocalLlmConfigured;

  // Keep BackendService runtime LLM & VRAM Guard config in sync for all chat/voice callers
  useEffect(() => {
    const mode = llmSettings.llmMode || 'auto';
    BackendService.setActiveLlmConfig(llmSettings.backupApiKeys || [], {
      mode,
      baseUrl: llmSettings.localLlmBaseUrl?.trim() || null,
      localModel: llmSettings.localLlmModel?.trim() || null,
      customApiKey: llmSettings.localLlmApiKey?.trim() || null,
      vramProfile: llmSettings.vramProfile || 'auto',
      autoOffloadLocalTts: llmSettings.autoOffloadLocalTts !== false,
      autoOffloadLocalVision: llmSettings.autoOffloadLocalVision !== false,
    });
  }, [
    llmSettings.backupApiKeys,
    llmSettings.llmMode,
    llmSettings.localLlmBaseUrl,
    llmSettings.localLlmModel,
    llmSettings.localLlmApiKey,
    llmSettings.vramProfile,
    llmSettings.autoOffloadLocalTts,
    llmSettings.autoOffloadLocalVision,
  ]);

  useEffect(() => {
    if (!backendHealth) return;
    void BackendService.updateVramProfile({
      profile: llmSettings.vramProfile || 'auto',
      autoOffloadLocalTts: llmSettings.autoOffloadLocalTts !== false,
      autoOffloadLocalVision: llmSettings.autoOffloadLocalVision !== false,
    });
  }, [
    backendHealth,
    llmSettings.vramProfile,
    llmSettings.autoOffloadLocalTts,
    llmSettings.autoOffloadLocalVision,
  ]);

  const [modelOptions, setModelOptions] = useState<ModelOption[]>(() => getModelOptionsForKey(apiKey));
  const [modelNotice, setModelNotice] = useState<string | null>(null);
  const [currentModel, setCurrentModel] = useState<string>(() => {
    const saved = safeGet('amadeus_selected_model');
    const initialOptions = getModelOptionsForKey(safeGet('amadeus_gemini_key') || '');
    return initialOptions.some((m) => m.id === saved) ? (saved as string) : initialOptions[0].id;
  });

  useEffect(() => {
    const mergeLocalOption = (opts: ModelOption[]): ModelOption[] => {
      const localId = (llmSettings.localLlmModel || '').trim();
      if (!localId) return opts;
      const localOpt: ModelOption = {
        id: localId,
        label: `${localId} (Local)`,
        provider: llmSettings.llmMode === 'openai_compat' ? 'openai_compat' : 'local',
        isRecommended: llmSettings.llmMode === 'local' || llmSettings.llmMode === 'openai_compat',
      };
      const filtered = opts.filter((o) => o.id !== localId && (o.id !== OFFLINE_MODEL_ID || opts.length > 1));
      const base =
        llmSettings.llmMode === 'local' || llmSettings.llmMode === 'openai_compat'
          ? [localOpt, ...filtered]
          : [...filtered, localOpt];
      if (!base.some((o) => o.id === OFFLINE_MODEL_ID)) {
        base.push({ id: OFFLINE_MODEL_ID, label: 'Simulação Offline', provider: 'offline' });
      }
      return base;
    };

    const initial = mergeLocalOption(getModelOptionsForProvider(currentProvider));
    setModelOptions(initial);

    if (!hasLlmKey) {
      setCurrentModel(OFFLINE_MODEL_ID);
      if (backendHealth !== null) {
        safeSet('amadeus_selected_model', OFFLINE_MODEL_ID);
      }
      return;
    }

    if (!effectiveCatalogKey) {
      const saved = safeGet('amadeus_selected_model');
      const localId = (llmSettings.localLlmModel || '').trim();
      const nextModel =
        (llmSettings.llmMode === 'local' || llmSettings.llmMode === 'openai_compat') && localId
          ? localId
          : saved && saved !== OFFLINE_MODEL_ID && initial.some((m) => m.id === saved)
            ? saved
            : initial[0].id;
      setCurrentModel(nextModel);
      safeSet('amadeus_selected_model', nextModel);
      setAiStatus((prev) => (prev.kind === 'offline' ? { kind: 'pending' } : prev));
      return;
    }

    let isMounted = true;
    fetchLiveModelOptions(effectiveCatalogKey)
      .then((liveModels) => {
        if (!isMounted || liveModels.length === 0) return;
        const merged = mergeLocalOption(liveModels);
        setModelOptions(merged);
        setCurrentModel((prevModel) => {
          if (prevModel === OFFLINE_MODEL_ID) return prevModel;
          const exists = merged.some((m) => m.id === prevModel);
          if (!exists) {
            const fallbackId = merged[0]?.id || OFFLINE_MODEL_ID;
            const fallbackLabel = merged[0]?.label || fallbackId;
            setModelNotice(`${tRef.current.appNotices.modelMigratedPrefix} ${fallbackLabel}.`);
            safeSet('amadeus_selected_model', fallbackId);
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
  }, [
    apiKey,
    effectiveCatalogKey,
    currentProvider,
    serverLlmProvider,
    llmSettings.llmMode,
    llmSettings.localLlmModel,
    llmSettings.localLlmBaseUrl,
    llmSettings.backupApiKeys,
  ]);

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
    setLlmSettings(next);
    safeSet('amadeus_llm_settings', JSON.stringify(next));
  }, []);

  const handleSelectModel = useCallback((model: string) => {
    setCurrentModel(model);
    safeSet('amadeus_selected_model', model);
  }, []);

  const handleSaveDefaultCamera = useCallback((cam: 'auto' | 'closeup' | 'medium' | 'full') => {
    setDefaultCamera(cam);
    safeSet('amadeus_default_camera', cam);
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

  const handleSaveApiKey = useCallback((key: string) => {
    const trimmed = key.trim();
    setApiKey(trimmed);
    safeSet('amadeus_gemini_key', trimmed);
    clearModelCache();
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

  const handleToggleEmotionHud = useCallback((forced?: boolean) => {
    setShowEmotionHud((prev) => {
      const next = typeof forced === 'boolean' ? forced : !prev;
      safeSet('amadeus_show_emotion_hud', String(next));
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
      convLang === 'en' ? 'en-US-JennyNeural' : convLang === 'ja' ? 'ja-JP-NanamiNeural' : 'pt-BR-FranciscaNeural';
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
    scanlines,
    showEmotionHud,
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
  };
}
