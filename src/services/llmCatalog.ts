import type {
  AffectState,
  CameraFraming,
  CharacterPose,
  ChatTurnMetrics,
  Emotion,
  LLMFallbackSettings,
  LlmCapabilities,
  LlmCodec,
  LlmConnection,
  LlmPresetSpec,
  PendingToolApproval,
  ToolExecutionEvent,
} from '../types/amadeus';

const MODEL_CACHE_KEY = 'amadeus_model';
const MODEL_CACHE_FINGERPRINT = 'amadeus_model_key_fp';

/** Sentinel model ID selected in the UI to route turns to the backend's local offline simulator. */
export const OFFLINE_MODEL_ID = 'offline';
export const OPENROUTER_DEFAULT_MODEL = 'openrouter/free';

export type AIProvider = 'offline' | 'groq' | 'openrouter' | 'gemini' | 'deepseek' | 'mistral' | 'local' | 'openai_compat' | string;

/** Offline mirror of backend declarative presets (used before /api/llm/status responds). */
export const BUILTIN_LLM_PRESETS: LlmPresetSpec[] = [
  {
    id: 'gemini',
    label: 'Google Gemini',
    codec: 'gemini',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    isLocal: false,
    requiresKey: true,
    dialect: 'gemini',
  },
  {
    id: 'groq',
    label: 'Groq Cloud',
    codec: 'openai',
    baseUrl: 'https://api.groq.com/openai/v1',
    isLocal: false,
    requiresKey: true,
    dialect: 'groq',
  },
  {
    id: 'openrouter',
    label: 'OpenRouter',
    codec: 'openai',
    baseUrl: 'https://openrouter.ai/api/v1',
    isLocal: false,
    requiresKey: true,
    dialect: 'openrouter',
    defaultModel: OPENROUTER_DEFAULT_MODEL,
  },
  {
    id: 'deepseek',
    label: 'DeepSeek',
    codec: 'openai',
    baseUrl: 'https://api.deepseek.com/v1',
    isLocal: false,
    requiresKey: true,
    dialect: 'generic',
  },
  {
    id: 'mistral',
    label: 'Mistral AI',
    codec: 'openai',
    baseUrl: 'https://api.mistral.ai/v1',
    isLocal: false,
    requiresKey: true,
    dialect: 'generic',
  },
  {
    id: 'ollama',
    label: 'Ollama Local',
    codec: 'openai',
    baseUrl: 'http://127.0.0.1:11434/v1',
    isLocal: true,
    requiresKey: false,
    dialect: 'ollama',
  },
  {
    id: 'lmstudio',
    label: 'LM Studio',
    codec: 'openai',
    baseUrl: 'http://127.0.0.1:1234/v1',
    isLocal: true,
    requiresKey: false,
    dialect: 'lmstudio',
  },
  {
    id: 'llamacpp',
    label: 'llama.cpp Server',
    codec: 'openai',
    baseUrl: 'http://127.0.0.1:8080/v1',
    isLocal: true,
    requiresKey: false,
    dialect: 'llamacpp',
  },
  {
    id: 'custom',
    label: 'Custom OpenAI-Compatible',
    codec: 'openai',
    baseUrl: '',
    isLocal: false,
    requiresKey: false,
    dialect: 'generic',
  },
];

export function parseMultiApiKeys(raw: string | string[] | undefined | null): string[] {
  const parts: string[] = [];
  if (typeof raw === 'string') {
    for (const piece of raw.split(/[\r\n,;]+/)) {
      const clean = piece.trim();
      if (clean) parts.push(clean);
    }
  } else if (Array.isArray(raw)) {
    for (const item of raw) {
      if (typeof item === 'string') {
        parts.push(...parseMultiApiKeys(item));
      }
    }
  }
  const seen = new Set<string>();
  return parts.filter((k) => {
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

export function maskApiKey(key: string): string {
  const clean = (key || '').trim();
  if (!clean) return '';
  if (clean.length <= 10) return `${clean.slice(0, 3)}•••`;
  return `${clean.slice(0, 6)}••••${clean.slice(-4)}`;
}

/**
 * Non-binding UI hint when pasting a key into a new connection or onboarding input.
 * Never blocks, never rejects unknown/valid keys like AQ.* or custom provider tokens.
 */
export function suggestPresetFromKeyPrefix(key?: string | null): string | null {
  const trimmed = (key || '').trim();
  if (!trimmed) return null;
  if (trimmed.startsWith('gsk_')) return 'groq';
  if (trimmed.startsWith('sk-or-')) return 'openrouter';
  if (trimmed.startsWith('AIza') || trimmed.startsWith('AQ.')) return 'gemini';
  return null;
}

export function isLocalBaseUrl(url?: string | null): boolean {
  const raw = (url || '').trim();
  if (!raw) return false;
  try {
    const host = new URL(raw).hostname.toLowerCase();
    return host === 'localhost' || host === '127.0.0.1' || host === '::1';
  } catch {
    return /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])/i.test(raw);
  }
}

export function createConnectionFromPreset(
  presetId: string,
  overrides: Partial<LlmConnection> = {},
  presets: LlmPresetSpec[] = BUILTIN_LLM_PRESETS
): LlmConnection {
  const preset = presets.find((p) => p.id === presetId) || BUILTIN_LLM_PRESETS.find((p) => p.id === 'custom')!;
  const id =
    overrides.id ||
    `conn_${preset.id}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
  return {
    id,
    label: overrides.label ?? preset.label,
    presetId: preset.id,
    codec: (overrides.codec || preset.codec) as LlmCodec,
    baseUrl: overrides.baseUrl !== undefined ? overrides.baseUrl : preset.baseUrl,
    apiKey: overrides.apiKey ?? '',
    model: overrides.model ?? (preset.defaultModel || ''),
    enabled: overrides.enabled !== false,
    ...(overrides.extraHeaders ? { extraHeaders: overrides.extraHeaders } : {}),
    ...(overrides.capabilities ? { capabilities: overrides.capabilities } : {}),
    lastHealth: overrides.lastHealth ?? null,
  };
}

function inferLocalPresetFromUrl(url: string): string {
  try {
    const port = new URL(url).port;
    if (port === '11434') return 'ollama';
    if (port === '1234') return 'lmstudio';
    if (port === '8080') return 'llamacpp';
  } catch {
    // fall through
  }
  return 'custom';
}

/**
 * Pure, idempotent one-time migration from legacy (apiKey + backupApiKeys + localLlm* + llmMode)
 * into the explicit ordered Connection Registry (registryVersion: 2).
 */
export function migrateLegacyLlmSettings(
  legacyPrimaryKey: string,
  settings: LLMFallbackSettings
): LLMFallbackSettings {
  if (settings.registryVersion === 2 && Array.isArray(settings.connections)) {
    return settings;
  }

  const cloudConns: LlmConnection[] = [];
  const seenKeyUrl = new Set<string>();

  const pushKeyConn = (rawKey: string, id: string, idx: number) => {
    const clean = (rawKey || '').trim();
    if (!clean) return;
    const presetId = suggestPresetFromKeyPrefix(clean) || 'gemini';
    const preset = BUILTIN_LLM_PRESETS.find((p) => p.id === presetId)!;
    const dedup = `${preset.baseUrl}|${clean}`;
    if (seenKeyUrl.has(dedup)) return;
    seenKeyUrl.add(dedup);
    const sameCount = cloudConns.filter((c) => c.presetId === presetId).length;
    cloudConns.push(
      createConnectionFromPreset(presetId, {
        id,
        label: sameCount > 0 ? `${preset.label} #${sameCount + 1}` : preset.label,
        apiKey: clean,
        enabled: true,
        model: presetId === 'openrouter' ? OPENROUTER_DEFAULT_MODEL : '',
      })
    );
    void idx;
  };

  if (legacyPrimaryKey && legacyPrimaryKey.trim()) {
    pushKeyConn(legacyPrimaryKey, 'migrated-primary', 0);
  }
  (settings.backupApiKeys || []).forEach((bk, i) => {
    pushKeyConn(bk, `migrated-backup-${i + 1}`, i + 1);
  });

  const legacyMode = settings.llmMode || 'auto';
  const rawLocalUrl = (settings.localLlmBaseUrl || '').trim();
  const rawLocalModel = (settings.localLlmModel || '').trim();
  const rawLocalKey = (settings.localLlmApiKey || '').trim();
  const hasLocal = Boolean(
    rawLocalUrl || rawLocalModel || legacyMode === 'local' || legacyMode === 'openai_compat'
  );

  let localConn: LlmConnection | null = null;
  if (hasLocal) {
    const effUrl = rawLocalUrl || 'http://127.0.0.1:11434/v1';
    const localPreset = inferLocalPresetFromUrl(effUrl);
    localConn = createConnectionFromPreset(localPreset, {
      id: 'migrated-local',
      baseUrl: effUrl,
      apiKey: rawLocalKey,
      model: rawLocalModel,
      enabled: legacyMode !== 'cloud',
    });
  }

  let ordered: LlmConnection[] = [];
  if (legacyMode === 'local' || legacyMode === 'openai_compat') {
    if (localConn) ordered.push(localConn);
    ordered.push(...cloudConns);
  } else {
    ordered.push(...cloudConns);
    if (localConn) ordered.push(localConn);
  }

  return {
    ...settings,
    registryVersion: 2,
    connections: ordered,
  };
}

/** Finds the first enabled Groq connection API key (used by Whisper unified STT mode). */
export function findEnabledGroqKey(connections?: LlmConnection[] | null): string {
  if (!Array.isArray(connections)) return '';
  for (const c of connections) {
    if (!c.enabled) continue;
    const isGroq =
      c.presetId === 'groq' || (c.baseUrl || '').toLowerCase().includes('api.groq.com');
    if (isGroq && c.apiKey && c.apiKey.trim()) {
      return c.apiKey.trim();
    }
  }
  return '';
}

export interface ModelOption {
  id: string;
  label: string;
  provider: AIProvider;
  connectionId?: string | null;
  connectionLabel?: string | null;
  codec?: LlmCodec;
  isLocal?: boolean;
  isFree?: boolean | null;
  loaded?: boolean;
  estimatedVramMb?: number | null;
  capabilities?: LlmCapabilities;
  isRecommended?: boolean;
  isDecommissioned?: boolean;
}

export type AIStatus =
  | { kind: 'offline' }
  | { kind: 'pending' }
  | { kind: 'online'; model: string }
  | { kind: 'error'; message: string };

export interface LearnedMemoryInfo {
  id?: string;
  title: string;
  content: string;
  emotionalWeight?: string;
}

export interface AIResult {
  response: string;
  ttsResponse?: string;
  thinking?: string;
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  leadEmotion?: Emotion;
  leadPose?: CharacterPose;
  recalledMemories?: string[];
  status: AIStatus;
  /** true when the response is an error report, not something Amadeus "said" */
  isError: boolean;
  /** true when the local FastAPI backend (:8000) could not be reached */
  backendOffline?: boolean;
  /** non-fatal warning when a stream cut off mid-response after partial text */
  streamError?: string;
  learnedMemory?: LearnedMemoryInfo;
  sessionId?: string;
  fallbackModel?: string;
  decommissionNotice?: string;
  /** stream cancelled before any sentence (barge-in / newer message) */
  aborted?: boolean;
  metrics?: ChatTurnMetrics;
  affectState?: AffectState | null;
  toolEvents?: ToolExecutionEvent[];
  pendingApprovals?: PendingToolApproval[];
  visionModelUsed?: string;
  secretsRedactedCount?: number;
  noComment?: boolean;
  proactiveState?: 'SILENCE' | 'STANDBY' | 'RESPONSE';
  proactiveTopicKey?: string;
}

export const OFFLINE_ONLY_OPTION: ModelOption = {
  id: OFFLINE_MODEL_ID,
  label: 'Simulador Local Offline',
  provider: 'offline',
  isRecommended: true,
};

export const OFFLINE_MODEL_OPTION: ModelOption = {
  id: OFFLINE_MODEL_ID,
  label: 'Simulação Offline',
  provider: 'offline',
};

/** Default fallback list for PromptBar before backend catalog loads. */
export const MODEL_OPTIONS: ModelOption[] = [OFFLINE_ONLY_OPTION];

export function formatModelOptionLabel(id: string, provider: AIProvider): string {
  if (id === OFFLINE_MODEL_ID) return 'Simulação Offline';
  if (id === OPENROUTER_DEFAULT_MODEL) return 'OpenRouter Auto (Free)';

  if (provider === 'groq') {
    if (id.includes('llama-3.3-70b')) return 'Llama 3.3 70B (Versatile)';
    if (id.includes('llama-3.1-8b')) return 'Llama 3.1 8B (Instant)';
    if (id.includes('gpt-oss-120b')) return 'GPT-OSS 120B';
    return id.replace(/^(meta-llama\/|openai\/|qwen\/)/i, '');
  }

  if (provider === 'openrouter') {
    const isFree = id.endsWith(':free');
    const clean = id.replace(':free', '').split('/').pop() || id;
    return isFree ? `${clean} (Free)` : clean;
  }

  if (provider === 'local') {
    const clean = id.replace(/^(local:|ollama:|lmstudio:|llamacpp:)/i, '');
    return `${clean} (Local)`;
  }

  if (provider === 'openai_compat') {
    return `${id} (OpenAI-Compat)`;
  }

  return id;
}

export function getModelOptionsForProvider(provider: AIProvider): ModelOption[] {
  if (provider === 'offline') {
    return [OFFLINE_ONLY_OPTION];
  }
  if (typeof localStorage !== 'undefined') {
    try {
      const cachedJson = localStorage.getItem('amadeus_cached_catalog_models');
      if (cachedJson) {
        const parsed: ModelOption[] = JSON.parse(cachedJson);
        if (Array.isArray(parsed) && parsed.length > 0) {
          const withoutOffline = parsed.filter((m) => m.id !== OFFLINE_MODEL_ID);
          return [...withoutOffline, OFFLINE_MODEL_OPTION];
        }
      }
    } catch {
      // ignore cache errors
    }
  }
  return [OFFLINE_ONLY_OPTION];
}

export function clearModelCache(): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.removeItem(MODEL_CACHE_KEY);
    localStorage.removeItem(MODEL_CACHE_FINGERPRINT);
    localStorage.removeItem('amadeus_cached_catalog_models');
  } catch {}
}

/**
 * Instant pre-LLM listening micro-reaction (<16ms) based on the user's message tone.
 */
export function inferListeningReaction(
  userMessage: string
): { emotion: Emotion; pose: CharacterPose; camera?: CameraFraming } {
  const uLow = (userMessage || '').toLowerCase();
  if (/\b(?:barata|fujiko|inseto|cockroach)\b|ゴキブリ|ふじこ/i.test(uLow)) {
    return { emotion: 'holding_back_tears', pose: 'default', camera: 'closeup' };
  }
  if (/\b(?:nullpo|nurupo)\b|ぬるぽ/i.test(uLow) || uLow.includes('?!')) {
    return { emotion: 'surprised', pose: 'default', camera: 'closeup' };
  }
  if (/\b(?:christina|assistente|zombie|celebcas|pervertida|assistant)\b|クリスティーナ|助手|ゾンビ/i.test(uLow)) {
    return { emotion: 'annoyed', pose: 'crossed_arms', camera: 'medium' };
  }
  if (/\b(?:linda|fofa|bonita|maravilhosa|perfeita|cute|pretty|beautiful)\b|かわいい|可愛い|綺麗/i.test(uLow)) {
    return { emotion: 'blushing', pose: 'crossed_arms', camera: 'closeup' };
  }
  const letters = userMessage.replace(/[^A-Za-zÀ-ÿ]/g, '');
  const shouting = letters.length >= 4 && letters === letters.toUpperCase();
  if (shouting || (userMessage.includes('!') && userMessage.trim().length <= 40)) {
    return { emotion: 'surprised', pose: 'default', camera: 'closeup' };
  }
  if (
    /\b(?:teoria|f[íi]sica|c[óo]digo|python|bug|arquitetura|hip[óo]tese|como|por que|explica|why|how|explain|theory|physics)\b|なぜ|どうして|説明|理論|\?/i.test(
      uLow
    )
  ) {
    return { emotion: 'thinking', pose: 'crossed_arms', camera: 'medium' };
  }
  return { emotion: 'thinking', pose: 'default' };
}
