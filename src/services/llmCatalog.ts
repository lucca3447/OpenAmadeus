import type {
  AffectState,
  CameraFraming,
  CharacterPose,
  ChatTurnMetrics,
  Emotion,
  PendingToolApproval,
  ToolExecutionEvent,
} from '../types/amadeus';

const GEMINI_API_BASE = 'https://generativelanguage.googleapis.com/v1beta';

const PREFERRED_GEMINI_MODELS = [
  'gemini-3.5-flash-lite',
  'gemini-2.5-flash-lite',
  'gemini-3.5-flash',
  'gemini-3.8-flash',
  'gemini-2.5-flash',
  'gemini-flash-lite-latest',
  'gemini-flash-latest',
];

const MODEL_CACHE_KEY = 'amadeus_model';
const MODEL_CACHE_FINGERPRINT = 'amadeus_model_key_fp';

/** Sentinel model ID selected in the UI to route turns to the backend's local offline simulator. */
export const OFFLINE_MODEL_ID = 'offline';

export type AIProvider = 'offline' | 'groq' | 'openrouter' | 'gemini' | 'local' | 'openai_compat';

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

export interface ModelOption {
  id: string;
  label: string;
  provider: AIProvider;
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

export const GROQ_DEFAULT_MODELS: ModelOption[] = [
  { id: 'openai/gpt-oss-120b', label: 'GPT-OSS 120B', provider: 'groq', isRecommended: true },
  { id: 'openai/gpt-oss-20b', label: 'GPT-OSS 20B', provider: 'groq' },
  { id: 'qwen/qwen3.8-27b', label: 'Qwen 3.8 27B', provider: 'groq' },
  { id: 'llama-3.3-70b-versatile', label: 'Llama 3.3 70B (Versatile)', provider: 'groq' },
  { id: 'llama-3.1-8b-instant', label: 'Llama 3.1 8B (Instant)', provider: 'groq' },
];

export const OPENROUTER_DEFAULT_MODELS: ModelOption[] = [
  { id: 'google/gemma-4-31b-it:free', label: 'Gemma 4 31B (Free)', provider: 'openrouter', isRecommended: true },
  { id: 'liquid/lfm-2.5-2.6b:free', label: 'Liquid LFM 2.5 (Free)', provider: 'openrouter' },
  { id: 'nvidia/nemotron-3.5-lightning:free', label: 'Nemotron 3.5 (Free)', provider: 'openrouter' },
  { id: 'poolside/laguna-s-2.1:free', label: 'Laguna S 2.1 (Free)', provider: 'openrouter' },
];

export const GEMINI_DEFAULT_MODELS: ModelOption[] = [
  { id: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash Lite', provider: 'gemini', isRecommended: true },
  { id: 'gemini-2.5-flash-lite', label: 'Gemini 2.5 Flash Lite', provider: 'gemini' },
  { id: 'gemini-3.5-flash', label: 'Gemini 3.5 Flash', provider: 'gemini' },
  { id: 'gemini-2.5-flash', label: 'Gemini 2.5 Flash', provider: 'gemini' },
  { id: 'gemini-flash-lite-latest', label: 'Gemini Flash Lite (Latest)', provider: 'gemini' },
  { id: 'gemini-flash-latest', label: 'Gemini Flash (Latest)', provider: 'gemini' },
  { id: 'gemini-2.5-pro', label: 'Gemini 2.5 Pro', provider: 'gemini' },
];

/** Default fallback list for PromptBar when no live options are passed. */
export const MODEL_OPTIONS: { id: string; label: string }[] = [
  ...GEMINI_DEFAULT_MODELS.map((m) => ({ id: m.id, label: m.label })),
  { id: OFFLINE_MODEL_ID, label: 'Simulação Offline' },
];

export function isOpenRouterKey(key: string): boolean {
  return key.trim().startsWith('sk-or-');
}

export function isGroqKey(key: string): boolean {
  return key.trim().startsWith('gsk_');
}

export function isGeminiKey(key: string): boolean {
  const trimmed = key.trim();
  return trimmed.startsWith('AIza') || trimmed.startsWith('AQ.');
}

export type CloudKeyFormat = 'empty' | 'groq' | 'openrouter' | 'gemini' | 'unknown';

export function detectCloudKeyFormat(key?: string | null): CloudKeyFormat {
  const trimmed = (key || '').trim();
  if (!trimmed) return 'empty';
  if (isGroqKey(trimmed)) return 'groq';
  if (isOpenRouterKey(trimmed)) return 'openrouter';
  if (isGeminiKey(trimmed)) return 'gemini';
  return 'unknown';
}

export function getProviderFromKey(key?: string | null): AIProvider {
  if (!key || !key.trim()) return 'offline';
  const trimmed = key.trim();
  if (isGroqKey(trimmed)) return 'groq';
  if (isOpenRouterKey(trimmed)) return 'openrouter';
  return 'gemini';
}

export function formatModelOptionLabel(id: string, provider: AIProvider): string {
  if (id === OFFLINE_MODEL_ID) return 'Simulação Offline';

  if (provider === 'groq') {
    if (id.includes('llama-3.3-70b')) return 'Llama 3.3 70B (Versatile)';
    if (id.includes('llama-3.1-8b')) return 'Llama 3.1 8B (Instant)';
    if (id.includes('qwen-2.5-32b')) return 'Qwen 2.5 32B';
    if (id.includes('qwen3.8-27b') || id.includes('qwen')) return 'Qwen (Groq)';
    if (id.includes('gpt-oss-120b')) return 'GPT-OSS 120B';
    return id.replace(/^(meta-llama\/|openai\/|qwen\/)/i, '');
  }

  if (provider === 'openrouter') {
    const clean = id
      .replace(':free', '')
      .replace(/^(google\/|liquid\/|nvidia\/|poolside\/|meta-llama\/|dots-studio\/)/i, '');
    if (clean.includes('gemma-4')) return `Gemma 4 (${clean}) (Free)`;
    if (clean.includes('lfm')) return `Liquid LFM (${clean}) (Free)`;
    if (clean.includes('nemotron')) return `Nemotron (${clean}) (Free)`;
    if (clean.includes('laguna')) return `Laguna (${clean}) (Free)`;
    return `${clean} (Free)`;
  }

  if (provider === 'gemini') {
    if (id === 'gemini-3.5-flash-lite') return 'Gemini 3.5 Flash Lite';
    if (id === 'gemini-3.5-flash') return 'Gemini 3.5 Flash';
    if (id === 'gemini-2.5-flash') return 'Gemini 2.5 Flash';
    if (id === 'gemini-2.5-flash-lite') return 'Gemini 2.5 Flash Lite';
    if (id === 'gemini-2.5-pro') return 'Gemini 2.5 Pro';
    if (id === 'gemini-1.5-flash') return 'Gemini 1.5 Flash';
    if (id === 'gemini-1.5-pro') return 'Gemini 1.5 Pro';
    return id;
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

/** Synchronous, non-blocking resolver for model options (cache + default catalogs). */
export function getModelOptionsForProvider(provider: AIProvider): ModelOption[] {
  if (provider === 'offline') {
    return [OFFLINE_ONLY_OPTION];
  }

  if (typeof localStorage !== 'undefined') {
    try {
      const cachedJson = localStorage.getItem(`amadeus_cached_models_${provider}`);
      if (cachedJson) {
        const parsed: ModelOption[] = JSON.parse(cachedJson);
        if (Array.isArray(parsed) && parsed.length > 0) {
          const withoutOffline = parsed.filter((m) => m.id !== OFFLINE_MODEL_ID);
          return [...withoutOffline, OFFLINE_MODEL_OPTION];
        }
      }
    } catch {
      // fallback to default catalog
    }
  }

  if (provider === 'groq') return [...GROQ_DEFAULT_MODELS, OFFLINE_MODEL_OPTION];
  if (provider === 'openrouter') return [...OPENROUTER_DEFAULT_MODELS, OFFLINE_MODEL_OPTION];
  return [...GEMINI_DEFAULT_MODELS, OFFLINE_MODEL_OPTION];
}

export function getModelOptionsForKey(key?: string | null): ModelOption[] {
  return getModelOptionsForProvider(getProviderFromKey(key));
}

export function clearModelCache(): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.removeItem(MODEL_CACHE_KEY);
    localStorage.removeItem(MODEL_CACHE_FINGERPRINT);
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

function scoreGeminiModel(name: string): number {
  const match = name.match(/gemini-(\d+(?:\.\d+)?)/);
  const version = match ? parseFloat(match[1]) : 0;
  let score = version * 100;
  if (name.includes('lite')) score -= 30;
  if (name.includes('preview') || name.includes('exp')) score -= 10;
  return score;
}

async function fetchCandidateGroqModels(apiKey: string): Promise<string[]> {
  try {
    const res = await fetch('https://api.groq.com/openai/v1/models', {
      headers: { Authorization: `Bearer ${apiKey}` },
    });
    if (res.ok) {
      const data = await res.json();
      const models = (data.data || [])
        .filter(
          (m: any) =>
            typeof m?.id === 'string' &&
            m?.active !== false &&
            !/whisper|tts|audio|embed|guard|orpheus|safeguard/i.test(m.id)
        )
        .map((m: any) => m.id as string);
      if (models.length > 0) {
        const score = (name: string): number => {
          let s = 0;
          if (name.includes('llama-3.3-70b')) s += 160;
          else if (name.includes('70b')) s += 110;
          else if (name.includes('120b')) s += 100;
          else if (name.includes('27b') || name.includes('32b')) s += 85;
          else if (name.includes('20b')) s += 70;
          else if (name.includes('8b')) s += 50;
          if (name.includes('llama')) s += 30;
          if (name.includes('versatile')) s += 20;
          if (name.includes('qwen')) s += 20;
          if (name.includes('gpt-oss')) s += 10;
          if (name.includes('instant')) s += 10;
          return s;
        };
        models.sort((a: string, b: string) => score(b) - score(a));
        return models;
      }
    }
  } catch (e) {
    console.warn('[Amadeus] Could not fetch Groq models list:', e);
  }
  return GROQ_DEFAULT_MODELS.map((m) => m.id);
}

async function fetchCandidateOpenRouterModels(apiKey: string): Promise<string[]> {
  try {
    const res = await fetch('https://openrouter.ai/api/v1/models', {
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'HTTP-Referer': 'http://localhost:5173',
        'X-Title': 'Amadeus System',
      },
    });
    if (res.ok) {
      const data = await res.json();
      const models = (data.data || [])
        .filter((m: any) => {
          if (typeof m?.id !== 'string') return false;
          const isFree =
            m.id.endsWith(':free') ||
            (m.pricing && m.pricing.prompt === '0' && m.pricing.completion === '0');
          if (!isFree) return false;
          return !/embed|clip|tts|audio|whisper|flux|diffusion|moderation|guard/i.test(m.id);
        })
        .map((m: any) => m.id as string);
      if (models.length > 0) {
        const score = (name: string): number => {
          let s = 0;
          if (name.includes('gemma-4')) s += 100;
          else if (name.includes('gemma')) s += 80;
          if (name.includes('liquid') || name.includes('lfm')) s += 90;
          if (name.includes('nemotron')) s += 85;
          if (name.includes('laguna')) s += 75;
          if (name.includes('qwen')) s += 70;
          if (name.includes('llama')) s += 60;
          return s;
        };
        models.sort((a: string, b: string) => score(b) - score(a));
        return models;
      }
    }
  } catch (e) {
    console.warn('[Amadeus] Could not fetch OpenRouter models list:', e);
  }
  return OPENROUTER_DEFAULT_MODELS.map((m) => m.id);
}

async function fetchCandidateGeminiModels(apiKey: string): Promise<string[]> {
  const res = await fetch(`${GEMINI_API_BASE}/models?pageSize=1000`, {
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
  });
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    throw new Error(`[${res.status}] ${errData?.error?.message || res.statusText}`);
  }
  const data = await res.json();
  const rawList: any[] = Array.isArray(data?.models) ? data.models : [];
  const usable = rawList
    .filter(
      (m) =>
        Array.isArray(m.supportedGenerationMethods) &&
        m.supportedGenerationMethods.includes('generateContent') &&
        typeof m.name === 'string' &&
        m.name.replace('models/', '').startsWith('gemini') &&
        !/tts|image|audio|live|embedding/i.test(m.name)
    )
    .map((m) => m.name.replace('models/', ''));

  const candidates: string[] = [];
  for (const pref of PREFERRED_GEMINI_MODELS) {
    if (usable.includes(pref) && !candidates.includes(pref)) candidates.push(pref);
  }
  const flash = usable.filter((m) => m.includes('flash') && !candidates.includes(m));
  flash.sort((a, b) => scoreGeminiModel(b) - scoreGeminiModel(a));
  candidates.push(...flash);
  const rest = usable.filter((m) => !candidates.includes(m));
  rest.sort((a, b) => scoreGeminiModel(b) - scoreGeminiModel(a));
  candidates.push(...rest);
  return candidates;
}

/**
 * Background fetch & cache updater for live active models when a browser override API key is set.
 */
export async function fetchLiveModelOptions(apiKey: string): Promise<ModelOption[]> {
  const key = apiKey.trim();
  const provider = getProviderFromKey(key);
  if (provider === 'offline') return [OFFLINE_ONLY_OPTION];

  try {
    let live: string[] = [];
    if (provider === 'groq') live = await fetchCandidateGroqModels(key);
    else if (provider === 'openrouter') live = await fetchCandidateOpenRouterModels(key);
    else live = (await fetchCandidateGeminiModels(key)).slice(0, 8);

    if (live.length > 0) {
      const options: ModelOption[] = live.map((id, index) => ({
        id,
        label: formatModelOptionLabel(id, provider),
        provider,
        isRecommended: index === 0,
      }));
      try {
        localStorage.setItem(`amadeus_cached_models_${provider}`, JSON.stringify(options));
      } catch {}
      return [...options, OFFLINE_MODEL_OPTION];
    }
  } catch (e) {
    console.warn('[Amadeus] Failed to fetch live models in background:', e);
  }
  return getModelOptionsForKey(key);
}

/**
 * Validates a user-entered API key in SettingsModal (Groq, OpenRouter, or Gemini).
 */
export async function testApiKeyConnection(
  apiKey: string
): Promise<{ ok: boolean; model?: string; message: string }> {
  const key = apiKey.trim();
  if (!key) return { ok: false, message: 'Cole uma chave antes de testar.' };

  if (isGroqKey(key) || isOpenRouterKey(key)) {
    const isGroq = isGroqKey(key);
    const url = isGroq
      ? 'https://api.groq.com/openai/v1/chat/completions'
      : 'https://openrouter.ai/api/v1/chat/completions';
    const candidates = isGroq
      ? await fetchCandidateGroqModels(key)
      : OPENROUTER_DEFAULT_MODELS.map((m) => m.id);
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${key}`,
      ...(isGroq ? {} : { 'HTTP-Referer': 'http://localhost:5173', 'X-Title': 'Amadeus System' }),
    };
    let lastMsg = 'Erro de conexão.';
    for (const model of candidates) {
      try {
        const res = await fetch(url, {
          method: 'POST',
          headers,
          body: JSON.stringify({ model, messages: [{ role: 'user', content: 'ping' }], max_tokens: 10 }),
        });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          const msg = errData?.error?.message || res.statusText || 'Erro no provedor';
          lastMsg = `[${res.status}] ${msg}`;
          if ([400, 404, 429, 502, 503].includes(res.status)) continue;
          return { ok: false, message: lastMsg };
        }
        const cleanName = isGroq ? model : model.replace(':free', '');
        const suffix = isGroq ? '(Groq LPU)' : '(OpenRouter)';
        return {
          ok: true,
          model: `${cleanName} ${suffix}`,
          message: `Conectado ao ${isGroq ? 'Groq Cloud' : 'OpenRouter'} (${cleanName})!`,
        };
      } catch (err: any) {
        lastMsg = `[REDE] ${err?.message || String(err)}`;
        break;
      }
    }
    return { ok: false, message: lastMsg };
  }

  try {
    const candidates = await fetchCandidateGeminiModels(key);
    let lastMsg = 'Nenhum modelo Gemini disponível para esta chave.';
    for (const model of candidates) {
      const res = await fetch(`${GEMINI_API_BASE}/models/${model}:generateContent`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
        body: JSON.stringify({
          contents: [{ role: 'user', parts: [{ text: 'Responda apenas: ok' }] }],
          generationConfig: { maxOutputTokens: 32 },
        }),
      });
      if (res.ok) {
        try {
          localStorage.setItem(MODEL_CACHE_KEY, model);
          localStorage.setItem(MODEL_CACHE_FINGERPRINT, key.slice(-8));
        } catch {}
        return { ok: true, model, message: `Conectado: ${model}` };
      }
      const errData = await res.json().catch(() => ({}));
      lastMsg = `[${res.status}] ${errData?.error?.message || res.statusText}`;
      if ([404, 429, 503].includes(res.status)) continue;
      break;
    }
    return { ok: false, message: lastMsg };
  } catch (err: any) {
    return { ok: false, message: err?.message || String(err) };
  }
}
