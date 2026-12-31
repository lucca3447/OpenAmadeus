import { parseSseJsonBlock, splitSseBlocks } from './frontendParsers.ts';
import { OFFLINE_MODEL_ID, type AIResult } from './llmCatalog';
import { normalizeEmotionClockEvents } from './speech/audioClockSync';
import type { EmotionClockEvent } from './speech/types';
import type {
  VisionImagePayload,
  VisionProactiveStyle,
  VisionRequestConfigPayload,
  VisionTextAttachmentPayload,
} from './vision/types';
import type { CustomSpriteManifest } from './spriteCatalog';
import type { PdfExtractionResult } from './vision/fileIntake';
import {
  AffectState,
  ApprovalDecisionResponse,
  AutonomousEventType,
  BackendMetricsSnapshot,
  CameraFraming,
  CharacterPose,
  ChatMessage,
  ChatTurnMetrics,
  CoreMemorySnapshot,
  Emotion,
  LlmCapabilities,
  LlmCodec,
  LlmConnection,
  LlmConnectionHealth,
  LlmPresetSpec,
  McpToolsSnapshot,
  MemoryItem,
  CallSession,
  PendingToolApproval,
  PersonaProfile,
  PersonaSummary,
  QwenWorkerStatus,
  ToolExecutionEvent,
  TurnCheckResult,
  VoiceEngineStatus,
} from '../types/amadeus';

/** Lightweight UI placeholder before GET /api/personas/{id} responds (or while backend is offline). */
export const DEFAULT_PERSONA_STUB: PersonaProfile = {
  id: 'amadeus_kurisu',
  name: 'Amadeus [Kurisu]',
  codeName: 'Amadeus [Kurisu] — SG0',
  title: 'IA Cognitiva (Backup de Março/2010)',
  affiliation: 'Viktor Chondria University — Lab 304',
  canonScope: 'amadeus_sg0',
  description: 'IA construída a partir do backup sináptico de Makise Kurisu em março de 2010.',
  avatarPrefix: 'CRS_JLD_',
  systemPrompt: '',
  memories: [],
};

const desktopBackendUrl =
  typeof window !== 'undefined' ? window.amadeusDesktop?.backendUrl?.trim() : undefined;

export const BACKEND_URL =
  desktopBackendUrl ||
  (import.meta as unknown as { env?: { VITE_API_URL?: string } }).env?.VITE_API_URL ||
  'http://localhost:8000';

export type BackendConnectionState = 'starting' | 'online' | 'offline';

export type MemoryExportFormat = 'json' | 'markdown' | 'obsidian' | 'anki';

export interface BackendHealth {
  status: string;
  system: string;
  database: string;
  vectorStore: string;
  sqliteVecVersion?: string;
  vectorCount?: number;
  chromaCount: number;
  totalMemories: number;
  totalSessions: number;
  edgeTtsAvailable: boolean;
  configuredProviders?: {
    groq: boolean;
    openrouter: boolean;
    gemini: boolean;
    deepseek?: boolean;
    mistral?: boolean;
    local?: boolean;
  };
  configuredKeyCounts?: {
    gemini: number;
    groq: number;
    openrouter: number;
    deepseek?: number;
    mistral?: number;
  };
  activeLlmProvider?: string;
  vramProfile?: string;
  cognitiveWorker?: {
    workerRunning: boolean;
    queueDepth: number;
    circuitOpen: boolean;
    circuitCooldownRemainingSec: number | null;
    consecutiveFailures: number;
    activeBgTargetsCount: number;
    lastStatus: string | null;
    lastErrorCode: string | null;
    lastError: string | null;
    lastProvider: string | null;
    lastModel: string | null;
    lastRunAt: number | null;
    lastFactsSaved: number;
    coreMemoryBlocks: number;
  };
}

export interface EnvConnectionSummary {
  id: string;
  label: string;
  presetId?: string | null;
  codec: LlmCodec;
  baseUrl: string;
  model?: string | null;
  isLocal: boolean;
  hasKey: boolean;
  enabled: boolean;
}

export interface CatalogModelPayload {
  id: string;
  label: string;
  connectionId?: string | null;
  connectionLabel?: string | null;
  presetId?: string | null;
  codec: LlmCodec;
  isLocal: boolean;
  isFree?: boolean | null;
  isRecommended?: boolean;
  loaded?: boolean;
  sizeMb?: number | null;
  vramMb?: number | null;
  estimatedVramMb?: number | null;
  visionLikely?: boolean;
  capabilities?: LlmCapabilities;
}

export interface CatalogConnectionSummary {
  id: string;
  label: string;
  presetId?: string | null;
  codec: LlmCodec;
  baseUrl: string;
  isLocal: boolean;
  runtime: string;
  source: 'live' | 'cache' | 'pinned' | 'emergency_fallback' | 'error' | string;
  ok: boolean;
  health: LlmConnectionHealth;
  error?: string | null;
  models: CatalogModelPayload[];
}

export interface LlmCatalogSnapshot {
  ok: boolean;
  presets: LlmPresetSpec[];
  connections: CatalogConnectionSummary[];
  models: CatalogModelPayload[];
}

export interface LlmRequestConfigPayload {
  mode?: 'auto' | 'cloud' | 'local' | 'openai_compat';
  baseUrl?: string | null;
  localModel?: string | null;
  customApiKey?: string | null;
  vramProfile?: import('../types/amadeus').VramProfileMode;
  autoOffloadLocalTts?: boolean;
  autoOffloadLocalVision?: boolean;
}

export interface LocalLlmModelEntry {
  id: string;
  visionLikely: boolean;
  loaded: boolean;
  sizeMb: number | null;
  vramMb: number | null;
  estimatedVramMb: number;
}

export interface LocalLlmDiscoverResult {
  ok: boolean;
  baseUrl: string;
  runtime: string;
  models: LocalLlmModelEntry[];
  endpoints?: Array<{
    ok: boolean;
    baseUrl: string;
    runtime: string;
    models: LocalLlmModelEntry[];
  }>;
  error?: string | null;
}

export interface LlmTestResult {
  ok: boolean;
  connectionId?: string | null;
  provider?: string;
  codec?: LlmCodec;
  runtime?: string;
  baseUrl?: string;
  model?: string | null;
  reply?: string;
  latencyMs?: number | null;
  health?: LlmConnectionHealth | null;
  discoveredModels?: CatalogModelPayload[];
  error?: string | null;
}

export interface VramCoexistencePlan {
  llm: string[];
  tts: string;
  continuous_perception: string;
  coexistence: boolean;
  kv_cache_quant: string;
}

export interface VramEnvelopeSubprofile {
  id: string;
  envelope: string;
  vram_ceiling_mb: number;
  desktop_reserve_mb: number;
  anti_sysmem_margin_mb: number;
  neural_vram_budget_mb: number;
  expected_free_margin_mb: number;
  ram_budget_mb: number;
  active_stack: string[];
}

export interface LlamacppGuardSnapshot {
  model: string;
  isQwen35: boolean;
  cudaGraphOptEnv: string | null;
  blockedEnvVars: string[];
  flags: string[];
  warnings: string[];
  kvReprocessCount: number;
}

export interface VramPolicySnapshot {
  profile_requested: string;
  effective_profile: string;
  allow_local_qwen_tts: boolean;
  allow_local_vision: boolean;
  recommended_tts_route: string;
  recommended_vision_route: string;
  reason_code: string;
  gpu: {
    available: boolean;
    name: string | null;
    vram_total_mb: number | null;
    vram_free_mb: number | null;
  };
  local_llm_active: boolean;
  local_llm_model: string;
  estimated_local_llm_mb: number;
  game_mode_active: boolean;
  qwen_local_running: boolean;
  auto_offload_local_tts: boolean;
  auto_offload_local_vision: boolean;
  vram_tier?: 'cpu_only' | '6gb' | '8gb' | '12gb' | '16gb_plus' | string;
  continuous_perception_vram_mb?: number;
  coexistence_plan?: VramCoexistencePlan | null;
  kv_cache_flags?: string[];
  envelope?: 'E0' | 'E1' | 'E2' | 'E3' | string;
  active_subprofile?: 'E0' | 'E1-A' | 'E1-B' | 'E1-C' | 'E1-D' | 'E2' | 'E3' | string;
  available_subprofiles?: Record<string, VramEnvelopeSubprofile>;
  desktop_reserve_mb?: number;
  anti_sysmem_margin_mb?: number;
  llamacpp_flags?: string[];
  llamacpp_warnings?: string[];
  openani_mode?: 'auto' | 'cpu' | 'off' | string;
  openani_device?: 'gpu' | 'cpu' | 'disabled' | string;
  openani_locked_device?: 'gpu' | 'cpu' | null;
  openani_reason_code?: string;
  effective_free_vram_mb?: number;
  local_neural_committed_mb?: number;
  tts_is_remote?: boolean;
  motion_profile_alias?: string | null;
}

export interface LlmStatusSnapshot {
  ok: boolean;
  presets?: LlmPresetSpec[];
  envConnections?: EnvConnectionSummary[];
  connectionHealth?: Record<string, LlmConnectionHealth>;
  configuredProviders: {
    gemini: boolean;
    groq: boolean;
    openrouter: boolean;
    deepseek?: boolean;
    mistral?: boolean;
    local: boolean;
  };
  configuredKeyCounts: {
    gemini: number;
    groq: number;
    openrouter: number;
    deepseek?: number;
    mistral?: number;
  };
  localDefaults: {
    ollama: string;
    lmstudio: string;
    llamacpp: string;
    envUrl: string | null;
    envModel: string | null;
  };
  cooldowns: { models: Record<string, number>; providers: Record<string, number> };
  llamacppGuard?: LlamacppGuardSnapshot;
  vram: VramPolicySnapshot;
}

export interface BackendChatResponse {
  response: string;
  ttsResponse?: string;
  thinking?: string | null;
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  leadEmotion?: Emotion;
  leadPose?: CharacterPose;
  recalledMemories: string[];
  sessionId?: string;
  model?: string;
  fallbackModel?: string;
  learnedMemory?: {
    id?: string;
    title: string;
    content: string;
    emotionalWeight?: string;
  };
  error?: string;
  metrics?: ChatTurnMetrics;
  affectState?: AffectState | null;
  toolEvents?: ToolExecutionEvent[];
  pendingApprovals?: PendingToolApproval[];
  visionModelUsed?: string;
  secretsRedactedCount?: number;
  noComment?: boolean;
  proactiveState?: 'SILENCE' | 'STANDBY' | 'RESPONSE';
  proactiveTopicKey?: string;
  /** true when the stream was cancelled (barge-in / new message) before any sentence arrived */
  aborted?: boolean;
}

export interface VisionChatOptions {
  images?: VisionImagePayload[];
  textAttachments?: VisionTextAttachmentPayload[];
  visionConfig?: VisionRequestConfigPayload;
  forceVisualRefresh?: boolean;
  silentNoComment?: boolean;
  proactiveStyle?: VisionProactiveStyle;
  activeWindowTitle?: string;
  nowPlaying?: string;
}

export interface DesktopSensorsSnapshot {
  gameMode: {
    supported: boolean;
    active: boolean;
    state: string;
    stateCode: number;
  };
  media: {
    supported: boolean;
    source: string;
    status: string;
    title: string | null;
    artist: string | null;
    album: string | null;
    app: string | null;
  };
  nowPlaying: string | null;
}

export interface VisionTelemetrySnapshot {
  revision: number;
  activeWindow: string;
  screenSource: string;
  camera: {
    active: boolean;
    presence: boolean;
    gaze_x: number;
    gaze_y: number;
    gaze_confidence: number;
    posture: string;
    fatigue_proxy: number;
    affect_hint: string;
  };
  attentionGate: {
    suppressed: boolean;
    suppressReason: string | null;
  };
}

export interface VisionStatusSnapshot {
  ok: boolean;
  documentExtractor?: string;
  documentExtractorAvailable?: boolean;
  pypdfAvailable: boolean;
  supportedDocumentExtensions?: string[];
  windowSensorSupported: boolean;
  defaultLocalUrl: string;
  cloudVisionProviders: { gemini: boolean; groq: boolean; openrouter: boolean };
  nativeCapture?: {
    supported: boolean;
    owner: 'sidecar_native' | 'browser_fallback';
    backend: string;
    dxcamAvailable?: boolean;
    windowsCapAvailable?: boolean;
    uiaAvailable?: boolean;
    winrtOcrAvailable?: boolean;
    rapidOcrAvailable?: boolean;
    cameraWorkerAvailable?: boolean;
  };
  limits: {
    maxImages: number;
    maxImageBytes: number;
    maxTotalAttachmentChars: number;
    maxPdfBytes: number;
    maxDocumentBytes?: number;
  };
}

export interface LocalVisionModelEntry {
  id: string;
  visionLikely: boolean;
}

export interface ActiveWindowSnapshot {
  supported: boolean;
  title: string | null;
  isSensitive: boolean;
  matchedRule: string | null;
}

export interface SetupDoctorCheck {
  id: string;
  status: 'ok' | 'warn' | 'error';
  code?: string;
  params?: Record<string, string | number | boolean | null>;
  detail: string;
}

export interface SetupDiskInfo {
  path: string;
  free_mb: number | null;
  total_mb: number | null;
  writable: boolean;
}

export interface SetupStatusSnapshot {
  os: string;
  os_release: string;
  arch: string;
  python_version: string;
  cpu_cores: number;
  ram: { total_mb: number | null; available_mb: number | null };
  gpu: {
    available: boolean;
    name: string | null;
    vram_total_mb: number;
    vram_free_mb: number;
    driver_version: string | null;
  };
  storage: {
    data_dir: SetupDiskInfo;
    weights_dir: SetupDiskInfo;
    runtime_dir: string;
  };
  uv_available: boolean;
  uv_path?: string | null;
  runtimes: Record<string, string | null>;
  weights: Record<string, boolean>;
  recommended_voice_tier: 'qwen3_local' | 'rvc_local' | 'kokoro_onnx' | 'edge_cloud';
  doctor: SetupDoctorCheck[];
  desktop_mode: boolean;
  server_llm_provider: string;
}

export interface StorageUpdateResult {
  status: string;
  weights_dir: string;
  free_mb: number;
  total_mb: number;
}

export interface BackupRestoreResult {
  status: string;
  restored: string[];
  restart_required: boolean;
}

export interface ModelHubGpuInfo {
  available: boolean;
  name: string | null;
  vram_total_mb: number;
  vram_free_mb: number;
  driver_version: string | null;
}

export interface ModelHubReadyManifest {
  torch_version?: string;
  cuda_version?: string;
  gpu_name?: string;
  python_version?: string;
  installed_at?: string;
}

export interface ModelHubDriftDetails {
  saved_requirements_sha256?: string;
  expected_requirements_sha256?: string;
  saved_python_version?: string;
  expected_python_version?: string;
  weights_present?: boolean;
}

export type ModelHubUxTier = 'essential' | 'optional' | 'gpu_upgrade' | 'experimental';

export interface ModelHubRecommendationBundle {
  lang: string;
  hardware_envelope: string;
  avatar_mode: string;
  tts_route: string;
  item_ids: string[];
  pending_item_ids: string[];
  installed_item_ids: string[];
  total_size_mb: number;
  pending_size_mb: number;
  all_installed: boolean;
}

export interface ModelHubCatalogParams {
  lang?: string;
  avatarMode?: string;
  ttsRoute?: string;
}

export interface ModelHubItem {
  id:
    | 'kokoro_onnx'
    | 'pocket_tts_en_int8'
    | 'qwen3-tts-gpu'
    | 'parakeet_tdt_v3_int8'
    | 'moonshine_base_en_int8'
    | 'kws_zipformer_en_int8'
    | 'duplex_turn_nano'
    | 'duplex_turn_small'
    | 'whisper_local'
    | 'lipsync_2d'
    | 'depth_anything_v2_small'
    | 'callable_lipsync_tiny'
    | 'wav2arkit_cpu'
    | 'face3d_lam'
    | 'openani_1'
    | 'rapidocr_ppocrv5'
    | 'camera_local_telemetry'
    | 'multilingual_e5_small'
    | 'hs_rerank_1'
    | string;
  tier: 'tts' | 'stt' | 'avatar' | 'vision' | 'memory' | string;
  ux_tier?: ModelHubUxTier | string;
  experimental?: boolean;
  size_mb: number;
  languages: string[];
  installed: boolean;
  recommended: boolean;
  requires_gpu?: boolean;
  min_free_mb?: number;
  min_vram_mb?: number | null;
  recommended_vram_mb?: number | null;
  gpu_compatible?: boolean;
  needs_repair?: boolean;
  drift_reasons?: string[];
  drift_details?: ModelHubDriftDetails | null;
  ready_manifest?: ModelHubReadyManifest | null;
  active_job?: ModelHubJobEvent | null;
}

export interface ModelHubCatalogSnapshot {
  items: ModelHubItem[];
  recommended_voice_tier: string;
  recommendation_bundle?: ModelHubRecommendationBundle;
  weights_dir: SetupDiskInfo;
  gpu?: ModelHubGpuInfo;
  uv_available: boolean;
  hf_endpoint?: string | null;
  hf_endpoint_source?: 'env' | 'env_invalid' | 'config' | 'default' | string;
  sha256_enforced?: boolean;
}

export interface ModelHubJobEvent {
  job_id: string;
  item_id: string;
  status?: 'queued' | 'running' | 'done' | 'cancelled' | 'error' | string;
  stage:
    | 'queued'
    | 'validating_hardware'
    | 'creating_venv'
    | 'installing_deps'
    | 'installing_cuda_runtime'
    | 'downloading'
    | 'downloading_weights'
    | 'verifying_weights'
    | 'verifying_cuda'
    | 'done'
    | 'cancelled'
    | 'error'
    | string;
  progress?: number;
  percent: number;
  downloaded_mb: number;
  total_mb: number;
  eta_s: number | null;
  message: string;
  done: boolean;
  cancelled: boolean;
  error: string | null;
  catalog?: ModelHubCatalogSnapshot;
}

export interface LocalSttResult {
  text: string;
  language: string;
  latency_ms: number;
  backend: string;
}

export interface SpritePackInfo {
  id: string;
  name: string;
  author?: string;
  kind: 'canonical' | 'builtin' | 'custom';
  count: number;
  expected?: number;
  depth_count?: number;
  ready?: boolean;
  manifest?: CustomSpriteManifest;
}

export interface SpritesStatusSnapshot {
  count: number;
  expected: number;
  ready: boolean;
  active_pack_id: string;
  active_manifest?: CustomSpriteManifest | null;
  revision: number;
  packs: SpritePackInfo[];
  steam_detected_path?: string | null;
  sprites_dir?: string;
  depth_count?: number;
  depth_model_installed?: boolean;
  lipsync_model_installed?: boolean;
}

export interface SpriteJobEvent {
  job_id: string;
  stage: string;
  current: number;
  total: number;
  percent: number;
  message: string;
  done: boolean;
  error?: string | null;
  result?: Record<string, unknown> | null;
  status?: SpritesStatusSnapshot;
}

export interface PersonaImportResult {
  ok: boolean;
  persona: PersonaSummary;
  lorebookEntries: number;
  format: 'png' | 'charx' | string;
}

export type { EmotionClockEvent };

export interface ChatStreamHandlers {
  onTurnStart?: (turnId: string, sessionId?: string) => void;
  onMeta?: (meta: {
    emotion: Emotion;
    pose?: CharacterPose;
    camera?: CameraFraming;
    turnId?: string;
    sentenceIdx?: number;
    audioClockMs?: number;
    emotionEvents?: EmotionClockEvent[];
  }) => void;
  onThinking?: (text: string) => void;
  onThinkingReset?: () => void;
  onSentence?: (
    text: string,
    index: number,
    visual?: {
      emotion: Emotion;
      pose?: CharacterPose;
      camera?: CameraFraming;
      turnId?: string;
      sentenceIdx?: number;
      audioClockMs?: number;
      emotionEvents?: EmotionClockEvent[];
    },
    ttsText?: string
  ) => void;
  onToolStatus?: (ev: ToolExecutionEvent) => void;
  onToolApprovalRequired?: (approval: PendingToolApproval) => void;
}

export class BackendService {
  private static chatStreamCtrl: AbortController | null = null;
  private static pendingTruncatePromise: Promise<void> | null = null;
  private static activeConnections: LlmConnection[] = [];
  private static activeSelectedConnectionId: string | null = null;
  private static activeCognitiveConnectionId: string | null = null;
  private static activeLlmConfig: LlmRequestConfigPayload | null = null;

  static setActiveLlmConfig(
    connections: LlmConnection[],
    llmConfig: LlmRequestConfigPayload | null,
    selectedConnectionId?: string | null,
    cognitiveConnectionId?: string | null
  ): void {
    this.activeConnections = Array.isArray(connections) ? connections : [];
    this.activeLlmConfig = llmConfig;
    this.activeSelectedConnectionId = selectedConnectionId?.trim() || null;
    this.activeCognitiveConnectionId = cognitiveConnectionId?.trim() || null;
  }

  static getActiveVramVoiceConfig(): { vramProfile?: string; autoOffloadLocalTts?: boolean } {
    if (!this.activeLlmConfig) return {};
    return {
      vramProfile: this.activeLlmConfig.vramProfile,
      autoOffloadLocalTts: this.activeLlmConfig.autoOffloadLocalTts,
    };
  }
  private static isAvailable: boolean | null = null;
  private static cachedHealth: BackendHealth | null = null;
  private static inflightHealthCheck: Promise<BackendHealth | null> | null = null;
  private static lastCheckTime = 0;
  private static ONLINE_CHECK_INTERVAL_MS = 15000;
  private static OFFLINE_CHECK_INTERVAL_MS = 2000; // Short negative TTL so local sidecar cold-start recovers quickly

  /**
   * Probes if the local FastAPI Python backend (SQLite + ChromaDB) is running.
   * Caches online results for 15s and offline results for 2s unless `force` is true.
   */
  static async checkHealth(force = false): Promise<BackendHealth | null> {
    const now = Date.now();
    const ttl = this.isAvailable ? this.ONLINE_CHECK_INTERVAL_MS : this.OFFLINE_CHECK_INTERVAL_MS;
    if (!force && this.isAvailable !== null && now - this.lastCheckTime < ttl) {
      return this.isAvailable ? this.cachedHealth : null;
    }
    if (!force && this.inflightHealthCheck) {
      return this.inflightHealthCheck;
    }

    const probe = (async (): Promise<BackendHealth | null> => {
      const controller = new AbortController();
      // Must exceed backend nvidia-smi probe cap (2.5s) so GPU wake-up never fakes an offline backend
      const timeoutId = setTimeout(() => controller.abort(), 3500);
      try {
        const res = await fetch(`${BACKEND_URL}/api/health`, {
          signal: controller.signal,
        });

        if (res.ok) {
          const data = (await res.json()) as BackendHealth;
          this.isAvailable = true;
          this.cachedHealth = data;
          this.lastCheckTime = Date.now();
          return data;
        }
      } catch {
        // Backend not running
      } finally {
        clearTimeout(timeoutId);
      }

      this.isAvailable = false;
      this.cachedHealth = null;
      this.lastCheckTime = Date.now();
      return null;
    })();

    this.inflightHealthCheck = probe;
    try {
      return await probe;
    } finally {
      if (this.inflightHealthCheck === probe) {
        this.inflightHealthCheck = null;
      }
    }
  }

  /**
   * Queries OpenAmadeus via the Python backend (with ChromaDB semantic retrieval & SQLite persistence)
   */
  static buildVoiceChatRequestPayload(params: {
    sessionId: string | null;
    personaId?: string;
    apiKey: string;
    history: ChatMessage[];
    selectedModel?: string;
    allowModelFallback?: boolean;
    allowOfflineSimulatorFallback?: boolean;
    lang?: string;
    canonicalVoice?: boolean;
    allowAutoOpenMedia?: boolean;
    enableSubtext?: boolean;
    enableReasoning?: boolean;
    nowPlaying?: string | null;
  }): Record<string, unknown> {
    const raw = this.chatBody(
      '',
      params.sessionId,
      params.apiKey,
      params.history,
      params.selectedModel,
      params.allowModelFallback !== false,
      params.allowOfflineSimulatorFallback !== false,
      undefined,
      params.lang,
      Boolean(params.canonicalVoice),
      Boolean(params.allowAutoOpenMedia),
      params.nowPlaying ? { nowPlaying: params.nowPlaying } : undefined,
      params.personaId || 'amadeus_kurisu',
      Boolean(params.enableSubtext),
      Boolean(params.enableReasoning)
    );
    return JSON.parse(raw) as Record<string, unknown>;
  }

  private static chatBody(
    message: string,
    sessionId: string | null,
    apiKey: string,
    history: ChatMessage[],
    selectedModel: string | undefined,
    allowModelFallback: boolean,
    allowOfflineSimulatorFallback: boolean,
    systemEvent?: AutonomousEventType,
    lang?: string,
    canonicalVoice?: boolean,
    allowAutoOpenMedia: boolean = false,
    visionOpts?: VisionChatOptions,
    personaId: string = 'amadeus_kurisu',
    enableSubtext: boolean = false,
    enableReasoning: boolean = false
  ): string {
    const formattedHistory = history.slice(-20).map((msg) => ({
      role: msg.sender === 'user' ? 'user' : 'model',
      content:
        msg.sender !== 'user' && msg.emotion
          ? `<!--emotion:${msg.emotion},pose:${msg.pose || 'default'},camera:${msg.camera || 'closeup'}--> ${msg.content}`
          : msg.content,
    }));

    let clientTimezone: string | null = null;
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
      if (typeof tz === 'string' && tz.trim()) {
        clientTimezone = tz.trim().slice(0, 64);
      }
    } catch {
      clientTimezone = null;
    }

    return JSON.stringify({
      message,
      sessionId,
      personaId: personaId || 'amadeus_kurisu',
      lang: (lang || 'pt').slice(0, 2).toLowerCase(),
      ...(clientTimezone ? { clientTimezone } : {}),
      canonicalVoice: Boolean(canonicalVoice),
      enableSubtext: Boolean(enableSubtext),
      enableReasoning: Boolean(enableReasoning),
      systemEvent: systemEvent || null,
      apiKey: this.activeConnections.length === 0 ? apiKey || null : null,
      ...(this.activeConnections.length > 0
        ? {
            llmConnections: this.activeConnections.map((c) => ({
              id: c.id,
              label: c.label,
              presetId: c.presetId || null,
              codec: c.codec,
              baseUrl: c.baseUrl,
              apiKey: c.apiKey?.trim() || null,
              model: c.model?.trim() || null,
              enabled: c.enabled !== false,
              ...(c.extraHeaders ? { extraHeaders: c.extraHeaders } : {}),
              ...(c.capabilities ? { capabilities: c.capabilities } : {}),
              reasoningLevel: c.reasoningLevel || 'auto',
            })),
          }
        : {}),
      ...(this.activeSelectedConnectionId ? { selectedConnectionId: this.activeSelectedConnectionId } : {}),
      ...(this.activeCognitiveConnectionId ? { cognitiveConnectionId: this.activeCognitiveConnectionId } : {}),
      ...(this.activeLlmConfig ? { llmConfig: this.activeLlmConfig } : {}),
      history: formattedHistory,
      selectedModel: selectedModel || null,
      allowModelFallback,
      allowOfflineSimulatorFallback,
      allowAutoOpenMedia: Boolean(allowAutoOpenMedia),
      ...(visionOpts?.images && visionOpts.images.length > 0 ? { images: visionOpts.images } : {}),
      ...(visionOpts?.textAttachments && visionOpts.textAttachments.length > 0
        ? { textAttachments: visionOpts.textAttachments }
        : {}),
      ...(visionOpts?.visionConfig ? { visionConfig: visionOpts.visionConfig } : {}),
      ...(visionOpts?.forceVisualRefresh ? { forceVisualRefresh: true } : {}),
      ...(visionOpts?.silentNoComment ? { silentNoComment: true } : {}),
      ...(visionOpts?.proactiveStyle ? { proactiveStyle: visionOpts.proactiveStyle } : {}),
      ...(visionOpts?.activeWindowTitle ? { activeWindowTitle: visionOpts.activeWindowTitle } : {}),
      ...(visionOpts?.nowPlaying ? { nowPlaying: visionOpts.nowPlaying } : {}),
    });
  }

  static async queryChat(
    message: string,
    sessionId: string | null,
    apiKey: string,
    history: ChatMessage[],
    selectedModel?: string,
    allowModelFallback: boolean = true,
    allowOfflineSimulatorFallback: boolean = true,
    systemEvent?: AutonomousEventType,
    lang?: string,
    canonicalVoice?: boolean,
    allowAutoOpenMedia: boolean = false,
    signal?: AbortSignal,
    visionOpts?: VisionChatOptions,
    personaId: string = 'amadeus_kurisu',
    enableSubtext: boolean = false,
    enableReasoning: boolean = false
  ): Promise<BackendChatResponse> {
    const res = await fetch(`${BACKEND_URL}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: this.chatBody(
        message,
        sessionId,
        apiKey,
        history,
        selectedModel,
        allowModelFallback,
        allowOfflineSimulatorFallback,
        systemEvent,
        lang,
        canonicalVoice,
        allowAutoOpenMedia,
        visionOpts,
        personaId,
        enableSubtext,
        enableReasoning
      ),
    });

    if (!res.ok) {
      const errorText = await res.text().catch(() => 'Erro no servidor Python');
      throw new Error(`[Backend ${res.status}] ${errorText}`);
    }

    return (await res.json()) as BackendChatResponse;
  }

  /** Aborts the in-flight /chat/stream (barge-in or a newer message); the backend stops the LLM on disconnect. */
  static cancelChatStream(): void {
    this.chatStreamCtrl?.abort();
    this.chatStreamCtrl = null;
  }

  /**
   * Synchronizes interrupted assistant playback with SQLite (idempotent UPSERT).
   * Stored in `pendingTruncatePromise` so the next `queryChatStream` awaits completion first.
   */
  static truncateTurn(
    sessionId: string,
    turnId: string,
    playedText: string,
    emotion?: string,
    personaId?: string
  ): Promise<void> {
    if (!sessionId || !turnId) return Promise.resolve();
    const task = fetch(`${BACKEND_URL}/api/chat/truncate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
      keepalive: true,
      body: JSON.stringify({
        sessionId,
        turnId,
        playedText,
        ...(emotion ? { emotion } : {}),
        ...(personaId ? { personaId } : {}),
      }),
    })
      .then(() => undefined)
      .catch(() => undefined);

    const tracked = task.finally(() => {
      if (this.pendingTruncatePromise === tracked) {
        this.pendingTruncatePromise = null;
      }
    });
    this.pendingTruncatePromise = tracked;
    return tracked;
  }

  /**
   * SSE variant of queryChat (v0.2.2). Throws only when nothing was received (caller falls back to queryChat);
   * a stream cut after the first sentence resolves with the sentences already delivered.
   */
  static async queryChatStream(
    message: string,
    sessionId: string | null,
    apiKey: string,
    history: ChatMessage[],
    selectedModel: string | undefined,
    allowModelFallback: boolean,
    allowOfflineSimulatorFallback: boolean,
    systemEvent: AutonomousEventType | undefined,
    handlers: ChatStreamHandlers,
    lang?: string,
    canonicalVoice?: boolean,
    allowAutoOpenMedia: boolean = false,
    visionOpts?: VisionChatOptions,
    personaId: string = 'amadeus_kurisu',
    enableSubtext: boolean = false,
    enableReasoning: boolean = false
  ): Promise<BackendChatResponse> {
    this.cancelChatStream();
    if (this.pendingTruncatePromise) {
      await this.pendingTruncatePromise;
    }
    const ctrl = new AbortController();
    this.chatStreamCtrl = ctrl;

    const spoken: string[] = [];
    let streamedThinking = '';
    const MAX_STREAMED_THINKING_CHARS = 12000;
    const streamedToolEvents: ToolExecutionEvent[] = [];
    const streamedApprovals: PendingToolApproval[] = [];
    let lastMeta: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming } | null = null;
    let finalResponse: BackendChatResponse | null = null;
    let streamError: string | undefined;
    let timedOut = false;
    let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
    let idleTimer: number | null = null;
    const IDLE_TIMEOUT_MS = 35000;

    const resetIdleTimer = () => {
      if (idleTimer !== null) window.clearTimeout(idleTimer);
      idleTimer = window.setTimeout(() => {
        timedOut = true;
        ctrl.abort();
      }, IDLE_TIMEOUT_MS);
    };

    const processSseBlock = (block: string) => {
      const ev = parseSseJsonBlock(block);
      if (!ev) return;
      if (ev.event === 'turn') {
        if (typeof ev.turnId === 'string' && ev.turnId) {
          handlers.onTurnStart?.(ev.turnId, typeof ev.sessionId === 'string' ? ev.sessionId : undefined);
        }
      } else if (ev.event === 'meta') {
        lastMeta = { emotion: ev.emotion, pose: ev.pose ?? undefined, camera: ev.camera ?? undefined };
        const emotionEvents = normalizeEmotionClockEvents(ev.emotionEvents);
        handlers.onMeta?.({
          ...lastMeta,
          turnId: typeof ev.turnId === 'string' ? ev.turnId : undefined,
          sentenceIdx: typeof ev.sentenceIdx === 'number' ? ev.sentenceIdx : -1,
          audioClockMs: typeof ev.audioClockMs === 'number' ? ev.audioClockMs : 0,
          emotionEvents,
        });
      } else if (ev.event === 'thinking') {
        if (typeof ev.text === 'string' && ev.text) {
          if (streamedThinking.length < MAX_STREAMED_THINKING_CHARS) {
            streamedThinking += ev.text.slice(0, MAX_STREAMED_THINKING_CHARS - streamedThinking.length);
          }
          handlers.onThinking?.(ev.text);
        }
      } else if (ev.event === 'thinking_reset') {
        streamedThinking = '';
        handlers.onThinkingReset?.();
      } else if (ev.event === 'sentence') {
        if (ev.text) spoken.push(ev.text);
        const emotionEvents = normalizeEmotionClockEvents(ev.emotionEvents);
        const baseVisual: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming } | undefined = ev.emotion
          ? { emotion: ev.emotion as Emotion, pose: (ev.pose ?? undefined) as CharacterPose | undefined, camera: (ev.camera ?? undefined) as CameraFraming | undefined }
          : lastMeta ?? undefined;
        if (baseVisual) lastMeta = baseVisual;
        const visual = baseVisual
          ? {
              ...baseVisual,
              turnId: typeof ev.turnId === 'string' ? ev.turnId : undefined,
              sentenceIdx: typeof ev.sentenceIdx === 'number' ? ev.sentenceIdx : ev.index,
              audioClockMs: typeof ev.audioClockMs === 'number' ? ev.audioClockMs : 0,
              emotionEvents,
            }
          : emotionEvents
            ? {
                emotion: emotionEvents[0].emotion,
                pose: emotionEvents[0].pose,
                camera: emotionEvents[0].camera,
                turnId: typeof ev.turnId === 'string' ? ev.turnId : undefined,
                sentenceIdx: typeof ev.sentenceIdx === 'number' ? ev.sentenceIdx : ev.index,
                audioClockMs: typeof ev.audioClockMs === 'number' ? ev.audioClockMs : 0,
                emotionEvents,
              }
            : undefined;
        handlers.onSentence?.(ev.text, ev.index, visual, typeof ev.ttsText === 'string' ? ev.ttsText : undefined);
      } else if (ev.event === 'tool_status') {
        const toolEv: ToolExecutionEvent = {
          tool_name: String(ev.tool_name || ''),
          server_id: String(ev.server_id || ''),
          mcp_name: String(ev.mcp_name || ''),
          risk_level: ev.risk_level || 'mutating',
          status: ev.status || 'executed',
          latency_ms: ev.latency_ms ?? null,
          approval_id: ev.approval_id ?? null,
          preview: ev.preview ?? null,
          error: ev.error ?? null,
        };
        streamedToolEvents.push(toolEv);
        handlers.onToolStatus?.(toolEv);
      } else if (ev.event === 'tool_approval_required' && ev.approval) {
        const appr = ev.approval as PendingToolApproval;
        streamedApprovals.push(appr);
        handlers.onToolApprovalRequired?.(appr);
      } else if (ev.event === 'done') {
        finalResponse = ev.response as BackendChatResponse;
      } else if (ev.event === 'error') {
        streamError = typeof ev.message === 'string' && ev.message.trim() ? ev.message.trim() : 'Stream interrupted by provider';
        console.warn('[OpenAmadeus] Chat stream cut by provider:', streamError);
      }
    };

    try {
      resetIdleTimer();
      const res = await fetch(`${BACKEND_URL}/api/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ctrl.signal,
        body: this.chatBody(
          message,
          sessionId,
          apiKey,
          history,
          selectedModel,
          allowModelFallback,
          allowOfflineSimulatorFallback,
          systemEvent,
          lang,
          canonicalVoice,
          allowAutoOpenMedia,
          visionOpts,
          personaId,
          enableSubtext,
          enableReasoning
        ),
      });
      if (!res.ok || !res.body) {
        const errorText = await res.text().catch(() => 'Erro no servidor Python');
        throw new Error(`[Backend ${res.status}] ${errorText}`);
      }

      reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          buf += decoder.decode();
          const { blocks } = splitSseBlocks(buf, true);
          for (const block of blocks) {
            processSseBlock(block);
          }
          break;
        }
        resetIdleTimer();
        buf += decoder.decode(value, { stream: true });
        const { blocks, rest } = splitSseBlocks(buf, false);
        buf = rest;
        for (const block of blocks) {
          processSseBlock(block);
        }
      }
    } catch (err) {
      if (timedOut) {
        if (spoken.length === 0) {
          const timeoutErr = new Error('[Backend] Timeout no stream de chat (35s sem resposta)');
          timeoutErr.name = 'StreamTimeoutError';
          throw timeoutErr;
        }
        console.warn('[OpenAmadeus] Chat stream idle timeout after partial sentences.');
      } else if (!ctrl.signal.aborted && spoken.length === 0) {
        throw err;
      } else if (!ctrl.signal.aborted) {
        console.warn('[OpenAmadeus] Chat stream interrupted:', err);
      }
    } finally {
      if (idleTimer !== null) window.clearTimeout(idleTimer);
      try {
        reader?.releaseLock();
      } catch {}
      if (this.chatStreamCtrl === ctrl) this.chatStreamCtrl = null;
    }

    if (finalResponse) return finalResponse;
    if (spoken.length === 0) {
      if (ctrl.signal.aborted && !timedOut) return { response: '', emotion: 'neutral', recalledMemories: [], aborted: true };
      throw new Error('[Backend] Stream de chat vazio');
    }
    const resolvedMeta = lastMeta as { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming } | null;
    return {
      response: spoken.join(' '),
      thinking: streamedThinking.trim() || undefined,
      emotion: resolvedMeta?.emotion ?? 'neutral',
      pose: resolvedMeta?.pose,
      camera: resolvedMeta?.camera,
      recalledMemories: [],
      toolEvents: streamedToolEvents,
      pendingApprovals: streamedApprovals,
      aborted: ctrl.signal.aborted || undefined,
      error: streamError,
    };
  }

  private static normalizeMemoryItems(rawList: unknown[]): MemoryItem[] {
    return rawList
      .filter((m): m is Partial<MemoryItem> & Record<string, unknown> => typeof m === 'object' && m !== null)
      .map((m) => ({
        ...(m as unknown as MemoryItem),
        triggerKeywords: Array.isArray(m.triggerKeywords) ? m.triggerKeywords : [],
        entityTags: Array.isArray(m.entityTags)
          ? m.entityTags.filter((tag): tag is string => typeof tag === 'string' && tag.trim().length > 0)
          : undefined,
      }));
  }

  /**
   * Lists all available personas from the FastAPI backend (`server/personas/*.json`).
   */
  static async listPersonas(): Promise<PersonaSummary[]> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/personas`);
      if (!res.ok) return [];
      const data = (await res.json()) as { personas?: PersonaSummary[] };
      return Array.isArray(data?.personas) ? data.personas : [];
    } catch {
      return [];
    }
  }

  /**
   * Fetches the canonical persona profile from the FastAPI backend (`server/personas/{id}.json`).
   */
  static async getPersona(personaId = 'amadeus_kurisu'): Promise<PersonaProfile | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/personas/${encodeURIComponent(personaId)}`);
      if (!res.ok) return null;
      const data = (await res.json()) as Partial<PersonaProfile>;
      return {
        ...DEFAULT_PERSONA_STUB,
        ...data,
        memories: this.normalizeMemoryItems(Array.isArray(data?.memories) ? data.memories : []),
      };
    } catch {
      return null;
    }
  }

  static async importPersonaCard(file: File): Promise<PersonaImportResult> {
    const safeName = encodeURIComponent(file.name || 'character.png');
    const res = await fetch(`${BACKEND_URL}/api/personas/import`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': safeName,
        'X-Amadeus-Request': '1',
      },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Character card import failed (HTTP ${res.status})`);
    }
    return (await res.json()) as PersonaImportResult;
  }

  static getPersonaExportUrl(personaId: string, format: 'png' | 'charx' = 'png'): string {
    return `${BACKEND_URL}/api/personas/${encodeURIComponent(personaId)}/export?format=${encodeURIComponent(format)}`;
  }

  static async exportPersonaCard(
    personaId: string,
    format: 'png' | 'charx' = 'png'
  ): Promise<{ blob: Blob; filename: string }> {
    const res = await fetch(this.getPersonaExportUrl(personaId, format));
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Character card export failed (HTTP ${res.status})`);
    }
    const cd = res.headers.get('content-disposition') || '';
    const match = cd.match(/filename="([^"]+)"/i);
    const filename = match?.[1] || `${personaId}.${format}`;
    return { blob: await res.blob(), filename };
  }

  static getPersonaAvatarUrl(personaId: string): string {
    return `${BACKEND_URL}/api/personas/${encodeURIComponent(personaId)}/avatar`;
  }

  static async deletePersona(personaId: string): Promise<{ ok: boolean; deleted: string }> {
    const res = await fetch(`${BACKEND_URL}/api/personas/${encodeURIComponent(personaId)}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Persona deletion failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { ok: boolean; deleted: string };
  }

  /**
   * Single-source-of-truth turn dispatch through the FastAPI backend (streaming SSE, non-streaming,
   * autonomous events, and backend offline simulator). Returns a clear backendOffline error when :8000 is down.
   */
  static async queryTurn(params: {
    message: string;
    sessionId: string | null;
    apiKey?: string;
    history?: ChatMessage[];
    selectedModel?: string;
    allowModelFallback?: boolean;
    allowOfflineSimulatorFallback?: boolean;
    allowAutoOpenMedia?: boolean;
    enableSubtext?: boolean;
    enableReasoning?: boolean;
    personaId?: string;
    systemEvent?: AutonomousEventType;
    lang?: string;
    canonicalVoice?: boolean;
    stream?: ChatStreamHandlers;
    offlineMessage?: string;
    vision?: VisionChatOptions;
  }): Promise<AIResult> {
    const key = params.apiKey?.trim() || '';
    const history = params.history || [];
    const selectedModel = params.selectedModel || undefined;
    const allowModelFallback = params.allowModelFallback !== false;
    const allowOfflineFallback = params.allowOfflineSimulatorFallback !== false;
    const allowAutoOpenMedia = Boolean(params.allowAutoOpenMedia);
    const offlineMsg =
      params.offlineMessage ||
      `[BACKEND OFFLINE] Servidor FastAPI (${BACKEND_URL}) indisponível. Inicie o backend local para conversar.`;

    const health = await this.checkHealth();
    if (!health) {
      return {
        response: offlineMsg,
        emotion: 'worried',
        pose: 'default',
        status: { kind: 'error', message: offlineMsg },
        isError: true,
        backendOffline: true,
      };
    }

    try {
      const backendRes = params.stream
        ? await this.queryChatStream(
            params.message,
            params.sessionId,
            key,
            history,
            selectedModel,
            allowModelFallback,
            allowOfflineFallback,
            params.systemEvent,
            params.stream,
            params.lang,
            params.canonicalVoice,
            allowAutoOpenMedia,
            params.vision,
            params.personaId || 'amadeus_kurisu',
            Boolean(params.enableSubtext),
            Boolean(params.enableReasoning)
          ).catch((streamErr) => {
            if (streamErr?.name === 'AbortError') {
              return { response: '', emotion: 'neutral' as Emotion, recalledMemories: [], aborted: true };
            }
            if (streamErr?.name === 'StreamTimeoutError') {
              // Do not double latency by retrying a full non-streaming /chat turn after the stream timed out.
              throw streamErr;
            }
            console.warn('[OpenAmadeus] /chat/stream failed before the first sentence, using /chat:', streamErr);
            return this.queryChat(
              params.message,
              params.sessionId,
              key,
              history,
              selectedModel,
              allowModelFallback,
              allowOfflineFallback,
              params.systemEvent,
              params.lang,
              params.canonicalVoice,
              allowAutoOpenMedia,
              undefined,
              params.vision,
              params.personaId || 'amadeus_kurisu',
              Boolean(params.enableSubtext),
              Boolean(params.enableReasoning)
            );
          })
        : await this.queryChat(
            params.message,
            params.sessionId,
            key,
            history,
            selectedModel,
            allowModelFallback,
            allowOfflineFallback,
            params.systemEvent,
            params.lang,
            params.canonicalVoice,
            allowAutoOpenMedia,
            undefined,
            params.vision,
            params.personaId || 'amadeus_kurisu',
            Boolean(params.enableSubtext),
            Boolean(params.enableReasoning)
          );

      const isOfflineSim =
        backendRes.metrics?.provider === 'offline' || selectedModel === OFFLINE_MODEL_ID;
      const trimmedResp = (backendRes.response || '').trim();
      const trimmedErr = (backendRes.error || '').trim();
      const isHardError = Boolean(
        trimmedErr &&
          (!trimmedResp ||
            trimmedResp === trimmedErr ||
            /^\[ERRO(?:\s|\])/i.test(trimmedResp))
      );
      return {
        aborted: backendRes.aborted,
        response: isHardError ? trimmedErr : backendRes.response,
        ttsResponse: isHardError ? undefined : backendRes.ttsResponse,
        thinking: isHardError ? undefined : backendRes.thinking || undefined,
        emotion: backendRes.emotion,
        pose: backendRes.pose,
        camera: backendRes.camera,
        leadEmotion: backendRes.leadEmotion,
        leadPose: backendRes.leadPose,
        recalledMemories: backendRes.recalledMemories || [],
        status: backendRes.error
          ? { kind: 'error', message: backendRes.error }
          : isOfflineSim
            ? { kind: 'offline' }
            : { kind: 'online', model: backendRes.model || 'sqlite-vec + SQLite (Python)' },
        isError: isHardError,
        streamError: !isHardError && trimmedErr ? trimmedErr : undefined,
        learnedMemory: backendRes.learnedMemory,
        sessionId: backendRes.sessionId,
        fallbackModel: backendRes.fallbackModel,
        metrics: backendRes.metrics,
        affectState: backendRes.affectState,
        toolEvents: backendRes.toolEvents,
        pendingApprovals: backendRes.pendingApprovals,
        visionModelUsed: backendRes.visionModelUsed,
        secretsRedactedCount: backendRes.secretsRedactedCount,
        noComment: backendRes.noComment,
        proactiveState: backendRes.proactiveState,
        proactiveTopicKey: backendRes.proactiveTopicKey,
      };
    } catch (err: any) {
      const errMsg = err?.message || String(err);
      const isBackendAppError =
        err?.name === 'StreamTimeoutError' ||
        (typeof errMsg === 'string' && /^\[Backend(?:\s+\d+|\])/.test(errMsg));
      if (!isBackendAppError) {
        this.isAvailable = false;
        this.cachedHealth = null;
        this.lastCheckTime = Date.now();
        return {
          response: offlineMsg,
          emotion: 'worried',
          pose: 'default',
          status: { kind: 'error', message: offlineMsg },
          isError: true,
          backendOffline: true,
        };
      }
      return {
        response: errMsg,
        emotion: 'worried',
        pose: 'default',
        status: { kind: 'error', message: errMsg },
        isError: true,
      };
    }
  }

  /**
   * Retrieves memories from ChromaDB + SQLite (with optional bitemporal history)
   */
  static async getMemories(opts?: {
    includeHistory?: boolean;
    asOf?: number;
    personaId?: string;
  }): Promise<MemoryItem[]> {
    const params = new URLSearchParams();
    if (opts?.includeHistory) params.set('include_history', 'true');
    if (opts?.asOf != null) params.set('as_of', String(opts.asOf));
    if (opts?.personaId) params.set('persona_id', opts.personaId);
    const qs = params.toString() ? `?${params.toString()}` : '';
    const res = await fetch(`${BACKEND_URL}/api/memories${qs}`);
    if (!res.ok) throw new Error('Falha ao buscar memórias do servidor');
    const data: unknown = await res.json();
    return this.normalizeMemoryItems(Array.isArray(data) ? data : []);
  }

  /**
   * Exports bitemporal memories as MEMORY.md, Obsidian .zip vault, Anki .tsv, or JSON
   */
  static async exportMemories(opts: {
    format: MemoryExportFormat;
    includeHistory?: boolean;
    asOf?: number;
    personaId?: string;
  }): Promise<{ blob: Blob; filename: string }> {
    const params = new URLSearchParams();
    params.set('format', opts.format);
    if (opts.includeHistory) params.set('include_history', 'true');
    if (opts.asOf != null) params.set('as_of', String(opts.asOf));
    if (opts.personaId) params.set('persona_id', opts.personaId);
    const res = await fetch(`${BACKEND_URL}/api/memories/export?${params.toString()}`);
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Memory export failed (HTTP ${res.status})`);
    }
    const cd = res.headers.get('content-disposition') || '';
    const match = cd.match(/filename="([^"]+)"/i);
    const fallbackExt =
      opts.format === 'markdown' ? 'md' : opts.format === 'obsidian' ? 'zip' : opts.format === 'anki' ? 'tsv' : 'json';
    const filename = match?.[1] || `openamadeus_memories.${fallbackExt}`;
    return { blob: await res.blob(), filename };
  }

  /**
   * Retrieves the chronological bitemporal version chain for a single memory ID
   */
  static async getMemoryHistory(memoryId: string): Promise<MemoryItem[]> {
    const res = await fetch(`${BACKEND_URL}/api/memories/${encodeURIComponent(memoryId)}/history`);
    if (!res.ok) return [];
    const data = (await res.json()) as { chain?: unknown[]; history?: unknown[] };
    const list = Array.isArray(data?.chain) ? data.chain : Array.isArray(data?.history) ? data.history : [];
    return this.normalizeMemoryItems(list);
  }

  /**
   * Reads RAM-resident Core Memory blocks
   */
  static async getCoreMemory(personaId?: string): Promise<CoreMemorySnapshot | null> {
    try {
      const qs = personaId ? `?persona_id=${encodeURIComponent(personaId)}` : '';
      const res = await fetch(`${BACKEND_URL}/api/core-memory${qs}`);
      if (res.ok) return (await res.json()) as CoreMemorySnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async updatePersonaMemory(
    personaId: string,
    patch: Record<string, string>
  ): Promise<CoreMemorySnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/persona-memory/${encodeURIComponent(personaId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => 'Falha ao atualizar Diário da Persona');
      throw new Error(text);
    }
    return (await res.json()) as CoreMemorySnapshot;
  }

  static async deletePersonaMemoryBlock(
    personaId: string,
    blockKey: string
  ): Promise<CoreMemorySnapshot> {
    const res = await fetch(
      `${BACKEND_URL}/api/persona-memory/${encodeURIComponent(personaId)}/${encodeURIComponent(blockKey)}`,
      {
        method: 'DELETE',
        headers: { 'X-Amadeus-Request': '1' },
      }
    );
    if (!res.ok) {
      const text = await res.text().catch(() => 'Falha ao limpar bloco do Diário');
      throw new Error(text);
    }
    return (await res.json()) as CoreMemorySnapshot;
  }

  /**
   * Updates one or more Core Memory blocks in SQLite + RAM
   */
  static async updateCoreMemory(patch: Record<string, string>): Promise<CoreMemorySnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/core-memory`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => 'Falha ao atualizar Core Memory');
      throw new Error(text);
    }
    return (await res.json()) as CoreMemorySnapshot;
  }

  /**
   * Deletes a single Core Memory block by key
   */
  static async deleteCoreMemoryBlock(blockKey: string): Promise<CoreMemorySnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/core-memory/${encodeURIComponent(blockKey)}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const text = await res.text().catch(() => 'Falha ao remover bloco do Core Memory');
      throw new Error(text);
    }
    return (await res.json()) as CoreMemorySnapshot;
  }

  /**
   * Reads continuous 3D PAD + Rapport affective state
   */
  static async getAffectState(lang: string = 'pt', personaId: string = 'amadeus_kurisu'): Promise<AffectState | null> {
    try {
      const params = new URLSearchParams({ lang, persona_id: personaId });
      const res = await fetch(`${BACKEND_URL}/api/affect?${params.toString()}`);
      if (res.ok) return (await res.json()) as AffectState;
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Resets active persona's PAD coordinates to baseline (preserving rapport by default)
   */
  static async resetAffectState(
    resetRapport: boolean = false,
    lang: string = 'pt',
    personaId: string = 'amadeus_kurisu'
  ): Promise<AffectState | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/affect/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify({ resetRapport, lang, personaId }),
      });
      if (res.ok) {
        const data = await res.json();
        return (data?.affect || null) as AffectState | null;
      }
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Lists connected MCP servers and registered tools
   */
  static async listTools(): Promise<McpToolsSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/tools`);
      if (res.ok) return (await res.json()) as McpToolsSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Fetches external `amadeus-mcp` server opt-in config and client JSON snippet
   */
  static async getMcpServerConfig(): Promise<{
    config: {
      enabled: boolean;
      allow_speak_alert: boolean;
      allow_set_mood: boolean;
      allow_remember_fact: boolean;
      allow_lab_notes: boolean;
    };
    sdkVersion: string;
    clientSnippet: Record<string, unknown>;
  } | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/mcp-server/config`);
      if (res.ok) return await res.json();
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Updates external `amadeus-mcp` server opt-in config (CSRF-protected JSON POST)
   */
  static async updateMcpServerConfig(patch: {
    enabled?: boolean;
    allow_speak_alert?: boolean;
    allow_set_mood?: boolean;
    allow_remember_fact?: boolean;
    allow_lab_notes?: boolean;
  }): Promise<{
    config: {
      enabled: boolean;
      allow_speak_alert: boolean;
      allow_set_mood: boolean;
      allow_remember_fact: boolean;
      allow_lab_notes: boolean;
    };
    clientSnippet: Record<string, unknown>;
  } | null> {
    const res = await fetch(`${BACKEND_URL}/api/mcp-server/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return await res.json();
  }

  /**
   * Subscribes to live external `amadeus-mcp` SSE events (`speak_alert`, `mood_updated`)
   */
  static subscribeMcpServerEvents(
    onEvent: (ev: { id: number; kind: string; payload: Record<string, any>; createdAt: number }) => void,
    onDisabled?: () => void
  ): () => void {
    const es = new EventSource(`${BACKEND_URL}/api/mcp-server/events`);
    const handle = (e: MessageEvent) => {
      try {
        const parsed = JSON.parse(e.data);
        if (parsed && typeof parsed === 'object') onEvent(parsed);
      } catch {
        // ignore malformed frame
      }
    };
    es.addEventListener('speak_alert', handle as EventListener);
    es.addEventListener('mood_updated', handle as EventListener);
    es.addEventListener('memory_added', handle as EventListener);
    es.addEventListener('disabled', () => {
      es.close();
      onDisabled?.();
    });
    es.onerror = () => {
      // EventSource retries automatically unless closed by cleanup or disabled event
    };
    return () => {
      es.close();
    };
  }

  /**
   * Lists HITL tool approval records (filterable by status and sessionId)
   */
  static async listToolApprovals(
    status?: string,
    limit: number = 30,
    sessionId?: string
  ): Promise<PendingToolApproval[]> {
    try {
      const params = new URLSearchParams({ limit: String(limit) });
      if (status) params.set('status', status);
      if (sessionId) params.set('session_id', sessionId);
      const res = await fetch(`${BACKEND_URL}/api/tools/approvals?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        return Array.isArray(data?.approvals) ? (data.approvals as PendingToolApproval[]) : [];
      }
    } catch {
      // ignore
    }
    return [];
  }

  /**
   * Fetches the live backend state of a single HITL approval token
   */
  static async getToolApproval(approvalId: string): Promise<PendingToolApproval | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/tools/approvals/${encodeURIComponent(approvalId)}`);
      if (res.ok) return (await res.json()) as PendingToolApproval;
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Atomically approves and executes a pending mutating MCP tool call
   */
  static async approveToolApproval(approvalId: string, lang: string = 'pt'): Promise<ApprovalDecisionResponse> {
    const q = lang ? `?lang=${encodeURIComponent(lang)}` : '';
    const res = await fetch(`${BACKEND_URL}/api/tools/approvals/${encodeURIComponent(approvalId)}/approve${q}`, {
      method: 'POST',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      const err = new Error(data?.detail || `HTTP ${res.status}`) as Error & { status?: number };
      err.status = res.status;
      throw err;
    }
    return (await res.json()) as ApprovalDecisionResponse;
  }

  /**
   * Atomically rejects a pending mutating MCP tool call
   */
  static async rejectToolApproval(approvalId: string, lang: string = 'pt'): Promise<ApprovalDecisionResponse> {
    const q = lang ? `?lang=${encodeURIComponent(lang)}` : '';
    const res = await fetch(`${BACKEND_URL}/api/tools/approvals/${encodeURIComponent(approvalId)}/reject${q}`, {
      method: 'POST',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      const err = new Error(data?.detail || `HTTP ${res.status}`) as Error & { status?: number };
      err.status = res.status;
      throw err;
    }
    return (await res.json()) as ApprovalDecisionResponse;
  }

  /**
   * Adds a new memory to ChromaDB + SQLite
   */
  static async addMemory(memory: {
    category: string;
    title: string;
    content: string;
    triggerKeywords?: string[];
    emotionalWeight?: string;
    source?: string;
    personaId?: string;
  }): Promise<MemoryItem> {
    const res = await fetch(`${BACKEND_URL}/api/memories`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(memory),
    });
    if (!res.ok) throw new Error('Falha ao adicionar memória no servidor');
    return res.json();
  }

  /**
   * Deletes a memory from ChromaDB + SQLite
   */
  static async deleteMemory(memoryId: string): Promise<boolean> {
    const res = await fetch(`${BACKEND_URL}/api/memories/${encodeURIComponent(memoryId)}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    return res.ok;
  }

  /**
   * Clears learned memories from ChromaDB + SQLite (scoped to personaId when provided)
   */
  static async clearLearnedMemories(personaId?: string): Promise<boolean> {
    const qs = personaId ? `?persona_id=${encodeURIComponent(personaId)}` : '';
    const res = await fetch(`${BACKEND_URL}/api/memories${qs}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    return res.ok;
  }

  /**
   * Lists sessions from SQLite (scoped to personaId when provided).
   * Returns null on network/HTTP error so callers can distinguish offline from an empty DB.
   */
  static async listSessions(personaId?: string): Promise<CallSession[] | null> {
    try {
      const qs = personaId ? `?persona_id=${encodeURIComponent(personaId)}` : '';
      const res = await fetch(`${BACKEND_URL}/api/sessions${qs}`);
      if (!res.ok) return null;
      const data = await res.json();
      return Array.isArray(data) ? data : null;
    } catch {
      return null;
    }
  }

  /**
   * Retrieves messages for a specific session from SQLite
   */
  static async getSessionMessages(sessionId: string): Promise<ChatMessage[]> {
    const res = await fetch(`${BACKEND_URL}/api/sessions/${encodeURIComponent(sessionId)}/messages`);
    if (!res.ok) return [];
    return res.json();
  }

  /**
   * Deletes a session from SQLite
   */
  static async deleteSession(sessionId: string): Promise<boolean> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/sessions/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        headers: { 'X-Amadeus-Request': '1' },
      });
      return res.ok;
    } catch {}
    return false;
  }

  /**
   * Generates single-pass episodic summary and marks session as ended in SQLite
   */
  static async closeSession(sessionId: string): Promise<boolean> {
    if (!sessionId) return false;
    try {
      const res = await fetch(`${BACKEND_URL}/api/sessions/${encodeURIComponent(sessionId)}/close`, {
        method: 'POST',
        headers: { 'X-Amadeus-Request': '1' },
        keepalive: true,
      });
      return res.ok;
    } catch {}
    return false;
  }

  /**
   * Stores remote GPU worker URL and Bearer token in sidecar RAM (token sent via header, never query string).
   */
  static async configureGpuWorker(
    remoteUrl?: string,
    workerToken?: string,
    clearToken = false,
  ): Promise<{ status: string; remote_url: string; token_configured: boolean } | null> {
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      const cleanToken = (workerToken || '').trim();
      if (cleanToken) {
        headers['X-Amadeus-Worker-Token'] = cleanToken;
      }
      const res = await fetch(`${BACKEND_URL}/api/gpu-worker/config`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          remoteUrl: remoteUrl !== undefined ? remoteUrl.trim() : undefined,
          clearToken,
        }),
      });
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Pings Qwen-TTS / Unified GPU worker (remote or local) via backend proxy
   */
  static async pingQwenWorker(remoteUrl?: string, workerToken?: string): Promise<QwenWorkerStatus> {
    try {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      const cleanToken = (workerToken || '').trim();
      if (cleanToken) {
        headers['X-Amadeus-Worker-Token'] = cleanToken;
      }
      const res = await fetch(`${BACKEND_URL}/api/voice/ping`, {
        method: 'POST',
        headers,
        body: JSON.stringify({ remoteUrl }),
      });
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // ignore
    }
    return {
      status: 'offline',
      mode: remoteUrl ? 'remote' : 'local',
      error: 'Backend proxy unreachable',
    };
  }

  /**
   * Classifies trailing 16 kHz PCM16LE mono audio for semantic end-of-turn completion.
   */
  static async checkTurnEnd(
    pcm16leBuffer: ArrayBuffer,
    timeoutMs = 350,
    externalSignal?: AbortSignal,
  ): Promise<TurnCheckResult | null> {
    if (!pcm16leBuffer || pcm16leBuffer.byteLength < 2 || externalSignal?.aborted) return null;
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    const onExternalAbort = () => ctrl.abort();
    externalSignal?.addEventListener('abort', onExternalAbort, { once: true });
    try {
      const res = await fetch(`${BACKEND_URL}/api/voice/turn-check`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: pcm16leBuffer,
        signal: ctrl.signal,
      });
      if (res.ok) {
        return (await res.json()) as TurnCheckResult;
      }
    } catch {
      // ignore timeout, cancellation, or offline backend; caller falls back to committing the turn
    } finally {
      window.clearTimeout(timer);
      externalSignal?.removeEventListener('abort', onExternalAbort);
    }
    return null;
  }

  /**
   * Checks full modular voice engine status (token sent via header, never query string)
   */
  static async getVoiceStatus(remoteUrl?: string, workerToken?: string): Promise<VoiceEngineStatus | null> {
    try {
      const q = remoteUrl ? `?remote_url=${encodeURIComponent(remoteUrl)}` : '';
      const headers: Record<string, string> = {};
      const cleanToken = (workerToken || '').trim();
      if (cleanToken) {
        headers['X-Amadeus-Worker-Token'] = cleanToken;
      }
      const res = await fetch(`${BACKEND_URL}/api/voice/status${q}`, { headers });
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Discovers available RVC, Kokoro ONNX, and local STT capabilities
   */
  static async getVoiceModels(): Promise<{
    rvc_models: string[];
    kokoro_voices: string[];
    kokoro_onnx_available?: boolean;
    pocket_tts_available?: boolean;
    pocket_ref_voices?: string[];
    local_stt_available?: boolean;
    wake_word_available?: boolean;
    wake_word_backend?: string;
    edge_voices: string[];
  } | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/voice/models`);
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // ignore
    }
    return null;
  }

  static async uploadPocketReference(
    file: File,
    consent: boolean
  ): Promise<{ ref_id: string; pocket_ref_voices: string[] }> {
    const form = new FormData();
    form.append('file', file);
    form.append('consent', consent ? 'true' : 'false');
    const res = await fetch(`${BACKEND_URL}/api/voice/pocket/reference`, {
      method: 'POST',
      body: form,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data?.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  static async deletePocketReference(refId: string): Promise<{ removed: boolean; pocket_ref_voices: string[] }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/pocket/reference/${encodeURIComponent(refId)}`, {
      method: 'DELETE',
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data?.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  /**
   * Fetches aggregated runtime latency and reliability metrics from backend
   */
  static async getMetrics(): Promise<BackendMetricsSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/metrics`);
      if (res.ok) {
        return (await res.json()) as BackendMetricsSnapshot;
      }
    } catch {
      // ignore
    }
    return null;
  }

  static async resetMetrics(): Promise<boolean> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/metrics/reset`, {
        method: 'POST',
        headers: { 'X-Amadeus-Request': '1' },
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  static async getVisionStatus(): Promise<VisionStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/status`);
      if (res.ok) return (await res.json()) as VisionStatusSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async updatePerceptionConfig(patch: {
    screenEnabled?: boolean;
    cameraEnabled?: boolean;
    paused?: boolean;
    cameraPreviewEnabled?: boolean;
    cameraIndex?: number;
    sessionId?: string;
  }): Promise<boolean> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/perception/config`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  static async syncAttentionGate(patch: {
    pomodoroRunning?: boolean;
    pomodoroPhase?: 'idle' | 'focus' | 'break';
    userPaused?: boolean;
  }): Promise<boolean> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/attention-gate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  static subscribeVisionTelemetry(
    sessionId: string,
    onTelemetry: (snap: VisionTelemetrySnapshot) => void,
  ): () => void {
    if (typeof EventSource === 'undefined') return () => {};
    const params = new URLSearchParams({ sessionId: sessionId || '_default' });
    const es = new EventSource(`${BACKEND_URL}/api/vision/telemetry/stream?${params.toString()}`);
    const handler = (ev: MessageEvent) => {
      try {
        const parsed = JSON.parse(ev.data) as VisionTelemetrySnapshot;
        onTelemetry(parsed);
      } catch {
        // ignore malformed telemetry chunk
      }
    };
    es.addEventListener('telemetry', handler as EventListener);
    return () => {
      es.removeEventListener('telemetry', handler as EventListener);
      es.close();
    };
  }

  static async fetchCameraPreviewBlobUrl(): Promise<string | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/camera/preview.jpg`, {
        method: 'GET',
        headers: { 'X-Amadeus-Preview': '1' },
        cache: 'no-store',
      });
      if (!res.ok) return null;
      const blob = await res.blob();
      return URL.createObjectURL(blob);
    } catch {
      return null;
    }
  }

  static async listLocalVisionModels(baseUrl?: string): Promise<{
    ok: boolean;
    baseUrl: string;
    models: LocalVisionModelEntry[];
    error?: string | null;
  }> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/local/models`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ baseUrl: baseUrl || undefined }),
      });
      if (res.ok) return await res.json();
    } catch (err: any) {
      return { ok: false, baseUrl: baseUrl || '', models: [], error: err?.message || 'Backend unreachable' };
    }
    return { ok: false, baseUrl: baseUrl || '', models: [], error: 'Failed to query local vision models' };
  }

  static async testLocalVision(
    baseUrl: string | undefined,
    model: string
  ): Promise<{ ok: boolean; model?: string; latency_ms?: number | null; reply?: string; error?: string }> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/local/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ baseUrl: baseUrl || undefined, model }),
      });
      if (res.ok) return await res.json();
      const text = await res.text().catch(() => `HTTP ${res.status}`);
      return { ok: false, error: text };
    } catch (err: any) {
      return { ok: false, error: err?.message || 'Backend unreachable' };
    }
  }

  static async getActiveWindow(): Promise<ActiveWindowSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/vision/active-window`);
      if (res.ok) return (await res.json()) as ActiveWindowSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async extractDocument(file: File, redact = true): Promise<PdfExtractionResult> {
    const params = new URLSearchParams({
      filename: file.name || 'document.pdf',
      redact: redact ? 'true' : 'false',
    });
    const res = await fetch(`${BACKEND_URL}/api/vision/extract-document?${params.toString()}`, {
      method: 'POST',
      headers: { 'Content-Type': file.type || 'application/octet-stream' },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Document extraction failed (HTTP ${res.status})`);
    }
    return (await res.json()) as PdfExtractionResult;
  }

  static async extractPdf(file: File, redact = true): Promise<PdfExtractionResult> {
    return BackendService.extractDocument(file, redact);
  }

  static async getSetupStatus(force = false): Promise<SetupStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/setup/status${force ? '?force=true' : ''}`);
      if (res.ok) return (await res.json()) as SetupStatusSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async updateWeightsDir(weightsDir: string): Promise<StorageUpdateResult> {
    const res = await fetch(`${BACKEND_URL}/api/setup/storage`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ weights_dir: weightsDir }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Storage update failed (HTTP ${res.status})`);
    }
    return (await res.json()) as StorageUpdateResult;
  }

  static getBackupDownloadUrl(): string {
    return `${BACKEND_URL}/api/setup/backup`;
  }

  static async restoreBackup(file: File): Promise<BackupRestoreResult> {
    const res = await fetch(`${BACKEND_URL}/api/setup/restore`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Backup restore failed (HTTP ${res.status})`);
    }
    return (await res.json()) as BackupRestoreResult;
  }

  static async getModelHubCatalog(
    force = false,
    params?: ModelHubCatalogParams,
  ): Promise<ModelHubCatalogSnapshot | null> {
    try {
      const qs = new URLSearchParams();
      if (force) qs.set('force', 'true');
      if (params?.lang) qs.set('lang', params.lang);
      if (params?.avatarMode) qs.set('avatar_mode', params.avatarMode);
      if (params?.ttsRoute) qs.set('tts_route', params.ttsRoute);
      const query = qs.toString();
      const res = await fetch(`${BACKEND_URL}/api/voice/hub/catalog${query ? `?${query}` : ''}`);
      if (res.ok) return (await res.json()) as ModelHubCatalogSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async updateModelHubMirror(hfEndpoint: string | null): Promise<ModelHubCatalogSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/mirror`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
      body: JSON.stringify({ hfEndpoint }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Mirror update failed (HTTP ${res.status})`);
    }
    return (await res.json()) as ModelHubCatalogSnapshot;
  }

  static async installModelHubItem(itemId: string): Promise<{ job_id: string; item_id: string }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/install/${encodeURIComponent(itemId)}`, {
      method: 'POST',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Install request failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { job_id: string; item_id: string };
  }

  static async repairModelHubItem(itemId: string): Promise<{ job_id: string; item_id: string }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/repair/${encodeURIComponent(itemId)}`, {
      method: 'POST',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Repair request failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { job_id: string; item_id: string };
  }

  static async cancelModelHubJob(jobId: string): Promise<boolean> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/voice/hub/cancel/${encodeURIComponent(jobId)}`, {
        method: 'POST',
        headers: { 'X-Amadeus-Request': '1' },
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  static async deleteModelHubWeights(itemId: string): Promise<{ status: string; item_id: string; removed: boolean }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/weights/${encodeURIComponent(itemId)}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Delete weights failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { status: string; item_id: string; removed: boolean };
  }

  static async unloadUnusedVoiceEngines(targetEngine: string, qwenMode?: string): Promise<void> {
    try {
      await fetch(`${BACKEND_URL}/api/voice/unload`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify({ target_engine: targetEngine, qwen_mode: qwenMode || 'remote' }),
      });
    } catch {
      // Non-blocking best-effort VRAM/RAM release
    }
  }

  static subscribeModelHubJob(
    jobId: string,
    onEvent: (ev: ModelHubJobEvent) => void,
    onError?: (message: string) => void,
  ): () => void {
    const ctrl = new AbortController();
    (async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/voice/hub/jobs/${encodeURIComponent(jobId)}/events`, {
          headers: { Accept: 'text/event-stream' },
          signal: ctrl.signal,
        });
        if (!res.ok || !res.body) {
          throw new Error(`SSE stream failed (HTTP ${res.status})`);
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split('\n\n');
          buffer = frames.pop() ?? '';
          for (const frame of frames) {
            for (const line of frame.split('\n')) {
              if (!line.startsWith('data: ')) continue;
              const parsed = JSON.parse(line.slice(6)) as ModelHubJobEvent;
              onEvent(parsed);
            }
          }
        }
      } catch (err: any) {
        if (err?.name === 'AbortError' || ctrl.signal.aborted) return;
        onError?.(err?.message || 'SSE connection lost');
      }
    })();
    return () => ctrl.abort();
  }

  static async transcribeLocalAudio(
    audioBlob: Blob,
    lang: string = 'pt',
    signal?: AbortSignal,
    engine: string = 'auto',
  ): Promise<LocalSttResult> {
    const params = new URLSearchParams({ lang });
    if (engine && engine !== 'auto') {
      params.set('engine', engine);
    }
    const res = await fetch(`${BACKEND_URL}/api/voice/transcribe?${params.toString()}`, {
      method: 'POST',
      headers: {
        'Content-Type': audioBlob.type || 'audio/webm',
        'X-Amadeus-Request': '1',
      },
      body: audioBlob,
      signal,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Local STT HTTP ${res.status}`);
    }
    return (await res.json()) as LocalSttResult;
  }

  static async getSpritesStatus(probeSteam = true): Promise<SpritesStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/sprites/status?probe_steam=${probeSteam ? 'true' : 'false'}`);
      if (res.ok) return (await res.json()) as SpritesStatusSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async importSpritesFromSteam(): Promise<{ job_id: string; source: string }> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/import/steam`, {
      method: 'POST',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Steam import failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { job_id: string; source: string };
  }

  static async importSpritesFromPath(path: string): Promise<{ job_id: string; source: string }> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/import/path`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Amadeus-Request': '1',
      },
      body: JSON.stringify({ path }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Path import failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { job_id: string; source: string };
  }

  static async importSpritesFromUpload(file: File): Promise<{ job_id: string; bytes: number; filename: string }> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/import/upload`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': file.name || 'sprites.zip',
        'X-Amadeus-Request': '1',
      },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Sprite upload failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { job_id: string; bytes: number; filename: string };
  }

  static subscribeSpriteJob(
    jobId: string,
    onEvent: (ev: SpriteJobEvent) => void,
    onError?: (message: string) => void,
  ): () => void {
    const ctrl = new AbortController();
    (async () => {
      try {
        const res = await fetch(`${BACKEND_URL}/api/sprites/jobs/${encodeURIComponent(jobId)}/events`, {
          headers: { Accept: 'text/event-stream' },
          signal: ctrl.signal,
        });
        if (!res.ok || !res.body) {
          throw new Error(`SSE stream failed (HTTP ${res.status})`);
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split('\n\n');
          buffer = frames.pop() ?? '';
          for (const frame of frames) {
            for (const line of frame.split('\n')) {
              if (!line.startsWith('data: ')) continue;
              const parsed = JSON.parse(line.slice(6)) as SpriteJobEvent;
              onEvent(parsed);
            }
          }
        }
      } catch (err: any) {
        if (err?.name === 'AbortError' || ctrl.signal.aborted) return;
        onError?.(err?.message || 'SSE connection lost');
      }
    })();
    return () => ctrl.abort();
  }

  static async setActiveSpritePack(packId: string): Promise<SpritesStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/packs/active`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Amadeus-Request': '1',
      },
      body: JSON.stringify({ pack_id: packId }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Pack switch failed (HTTP ${res.status})`);
    }
    return (await res.json()) as SpritesStatusSnapshot;
  }

  static getSpriteTemplateUrl(): string {
    return `${BACKEND_URL}/api/sprites/template`;
  }

  static getLipsync2dModelUrl(): string {
    return `${BACKEND_URL}/api/assets/models/lipsync-2d.onnx`;
  }

  static async generateSpriteDepthMaps(
    packId?: string,
    overwrite = false,
  ): Promise<{ job_id: string; pack_id: string; total: number }> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/depth/generate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Amadeus-Request': '1',
      },
      body: JSON.stringify({ pack_id: packId ?? null, overwrite }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Depth generation failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { job_id: string; pack_id: string; total: number };
  }

  static async getSensorsContext(opts?: {
    includeBusy?: boolean;
    includeMedia?: boolean;
  }): Promise<DesktopSensorsSnapshot | null> {
    try {
      const params = new URLSearchParams({
        include_busy: String(opts?.includeBusy ?? true),
        include_media: String(opts?.includeMedia ?? true),
      });
      const res = await fetch(`${BACKEND_URL}/api/sensors/context?${params.toString()}`);
      if (!res.ok) return null;
      return (await res.json()) as DesktopSensorsSnapshot;
    } catch {
      return null;
    }
  }

  static async releaseVramForGameMode(): Promise<string[]> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/sensors/release-vram`, {
        method: 'POST',
        headers: { 'X-Amadeus-Request': '1' },
      });
      if (!res.ok) return [];
      const data = await res.json();
      return Array.isArray(data?.unloaded) ? data.unloaded : [];
    } catch {
      return [];
    }
  }

  static async getLlmStatus(): Promise<LlmStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/llm/status`);
      if (!res.ok) return null;
      return (await res.json()) as LlmStatusSnapshot;
    } catch {
      return null;
    }
  }

  static async discoverLocalLlms(baseUrl?: string, apiKey?: string): Promise<LocalLlmDiscoverResult> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/llm/local/discover`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify({
          baseUrl: baseUrl?.trim() || null,
          apiKey: apiKey?.trim() || null,
        }),
      });
      if (!res.ok) {
        return { ok: false, baseUrl: baseUrl || '', runtime: 'none', models: [], error: `HTTP ${res.status}` };
      }
      return (await res.json()) as LocalLlmDiscoverResult;
    } catch {
      return { ok: false, baseUrl: baseUrl || '', runtime: 'none', models: [], error: 'Backend offline' };
    }
  }

  static async fetchLlmCatalog(
    connections: LlmConnection[] = [],
    forceRefresh = false
  ): Promise<LlmCatalogSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/llm/catalog`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify({
          connections: connections.map((c) => ({
            id: c.id,
            label: c.label,
            presetId: c.presetId || null,
            codec: c.codec,
            baseUrl: c.baseUrl,
            apiKey: c.apiKey?.trim() || null,
            model: c.model?.trim() || null,
            enabled: c.enabled !== false,
            ...(c.extraHeaders ? { extraHeaders: c.extraHeaders } : {}),
            ...(c.capabilities ? { capabilities: c.capabilities } : {}),
          })),
          forceRefresh,
        }),
      });
      if (!res.ok) return null;
      return (await res.json()) as LlmCatalogSnapshot;
    } catch {
      return null;
    }
  }

  static async testLlmConnection(params: {
    connection?: LlmConnection;
    mode?: 'cloud' | 'local' | 'openai_compat';
    apiKey?: string;
    baseUrl?: string;
    model?: string;
  }): Promise<LlmTestResult> {
    try {
      const payload = params.connection
        ? {
            connection: {
              id: params.connection.id,
              label: params.connection.label,
              presetId: params.connection.presetId || null,
              codec: params.connection.codec,
              baseUrl: params.connection.baseUrl,
              apiKey: params.connection.apiKey?.trim() || null,
              model: params.connection.model?.trim() || null,
              enabled: params.connection.enabled !== false,
              ...(params.connection.extraHeaders ? { extraHeaders: params.connection.extraHeaders } : {}),
              ...(params.connection.capabilities ? { capabilities: params.connection.capabilities } : {}),
            },
          }
        : {
            mode: params.mode,
            apiKey: params.apiKey?.trim() || null,
            baseUrl: params.baseUrl?.trim() || null,
            model: params.model?.trim() || null,
          };
      const res = await fetch(`${BACKEND_URL}/api/llm/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        return { ok: false, error: `HTTP ${res.status}` };
      }
      return (await res.json()) as LlmTestResult;
    } catch {
      return { ok: false, error: 'Backend offline' };
    }
  }

  static async updateVramProfile(params: {
    profile?: import('../types/amadeus').VramProfileMode;
    autoOffloadLocalTts?: boolean;
    autoOffloadLocalVision?: boolean;
    openAniMode?: import('../types/amadeus').OpenAniMode;
    ttsEngine?: string;
    qwenMode?: string;
    qwenRemoteUrl?: string;
  }): Promise<{ ok: boolean; unloadedLocalQwen: boolean; vram: VramPolicySnapshot } | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/llm/vram-profile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify(params),
      });
      if (!res.ok) return null;
      return (await res.json()) as { ok: boolean; unloadedLocalQwen: boolean; vram: VramPolicySnapshot };
    } catch {
      return null;
    }
  }

  static async getVrmStatus(): Promise<VrmAssetsStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/avatars/vrm/status`);
      if (res.ok) return (await res.json()) as VrmAssetsStatusSnapshot;
    } catch {
      // ignore offline
    }
    return null;
  }

  static async importVrmAsset(file: File): Promise<{ imported_id: string; kind: 'models' | 'animations'; filename: string; display_name: string; bytes: number; status: VrmAssetsStatusSnapshot }> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/vrm/import`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': encodeURIComponent(file.name || 'avatar.vrm'),
        'X-Amadeus-Request': '1',
      },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `VRM import failed (HTTP ${res.status})`);
    }
    return (await res.json()) as {
      imported_id: string;
      kind: 'models' | 'animations';
      filename: string;
      display_name: string;
      bytes: number;
      status: VrmAssetsStatusSnapshot;
    };
  }

  static async setActiveVrmAssets(patch: {
    model_id?: string | null;
    animation_id?: string | null;
  }): Promise<VrmAssetsStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/vrm/active`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed updating VRM selection (HTTP ${res.status})`);
    }
    return (await res.json()) as VrmAssetsStatusSnapshot;
  }

  static async deleteVrmAsset(
    kind: 'models' | 'animations',
    assetId: string,
  ): Promise<VrmAssetsStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/vrm/${kind}/${encodeURIComponent(assetId)}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed deleting VRM asset (HTTP ${res.status})`);
    }
    return (await res.json()) as VrmAssetsStatusSnapshot;
  }

  static async setVrmaClipTag(
    assetId: string,
    slotTag: VrmaSlotTagOption,
  ): Promise<VrmAssetsStatusSnapshot> {
    const res = await fetch(
      `${BACKEND_URL}/api/avatars/vrm/animations/${encodeURIComponent(assetId)}/tag`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
        body: JSON.stringify({ slot_tag: slotTag === 'auto' ? null : slotTag }),
      },
    );
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed updating VRMA slot tag (HTTP ${res.status})`);
    }
    return (await res.json()) as VrmAssetsStatusSnapshot;
  }

  static async getVrmMotionStatus(): Promise<VrmMotionStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/avatars/vrm/motion/status`);
      if (res.ok) return (await res.json()) as VrmMotionStatusSnapshot;
    } catch {
      // ignore offline
    }
    return null;
  }

  static async getLive2DStatus(): Promise<Live2DStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/status`);
      if (res.ok) return (await res.json()) as Live2DStatusSnapshot;
    } catch {
      // ignore offline
    }
    return null;
  }

  static async importLive2DRuntime(
    file: File,
    options?: { allowUnverified?: boolean },
  ): Promise<Live2DRuntimeImportResult> {
    const qs = options?.allowUnverified ? '?allow_unverified=true' : '';
    const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/runtime/import${qs}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Live2D-Filename': encodeURIComponent(file.name || 'live2dcubismcore.min.js'),
        ...(options?.allowUnverified ? { 'X-Allow-Unverified-Runtime': 'true' } : {}),
        'X-Amadeus-Request': '1',
      },
      body: file,
    });
    if (res.status === 409) {
      const data = await res.json().catch(() => null);
      if (data?.code === 'unverified_runtime_hash' && typeof data?.sha256 === 'string') {
        return {
          ok: false,
          needsConfirmation: true,
          sha256: data.sha256,
          detail: data.detail || 'Unverified Live2D runtime hash.',
        };
      }
      throw new Error(data?.detail || 'Live2D runtime verification conflict (HTTP 409)');
    }
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Live2D runtime import failed (HTTP ${res.status})`);
    }
    const payload = (await res.json()) as { ok: true; status: Live2DStatusSnapshot };
    return { ok: true, status: payload.status };
  }

  static async deleteLive2DRuntime(): Promise<Live2DStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/runtime`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed removing Live2D runtime (HTTP ${res.status})`);
    }
    return (await res.json()) as Live2DStatusSnapshot;
  }

  static async fetchLive2DRuntimeBuffer(revision = 1): Promise<{ buffer: ArrayBuffer; sha256Header: string }> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/runtime?v=${revision}`, {
      cache: 'no-store',
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed loading Live2D runtime (HTTP ${res.status})`);
    }
    const sha256Header = (res.headers.get('X-Live2D-Runtime-SHA256') || '').toLowerCase();
    const buffer = await res.arrayBuffer();
    return { buffer, sha256Header };
  }

  static async importLive2DModelZip(file: File): Promise<{ ok: true; model: Live2DModelInfo; status: Live2DStatusSnapshot }> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/models/import`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Live2D-Filename': encodeURIComponent(file.name || 'live2d_model.zip'),
        'X-Amadeus-Request': '1',
      },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Live2D ZIP import failed (HTTP ${res.status})`);
    }
    return (await res.json()) as { ok: true; model: Live2DModelInfo; status: Live2DStatusSnapshot };
  }

  static async setActiveLive2DModel(
    modelId: string | null,
    modelFile?: string | null,
  ): Promise<Live2DStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/active`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Amadeus-Request': '1' },
      body: JSON.stringify({
        model_id: modelId,
        ...(modelFile !== undefined ? { model_file: modelFile } : {}),
      }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed selecting Live2D model (HTTP ${res.status})`);
    }
    return (await res.json()) as Live2DStatusSnapshot;
  }

  static async deleteLive2DModel(modelId: string): Promise<Live2DStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/avatars/live2d/models/${encodeURIComponent(modelId)}`, {
      method: 'DELETE',
      headers: { 'X-Amadeus-Request': '1' },
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Failed removing Live2D model (HTTP ${res.status})`);
    }
    return (await res.json()) as Live2DStatusSnapshot;
  }

  static async fetchLive2DAssetBuffer(modelId: string, relPath: string, revision = 1): Promise<ArrayBuffer> {
    const encodedPath = relPath
      .split('/')
      .map((seg) => encodeURIComponent(seg))
      .join('/');
    const res = await fetch(`${BACKEND_URL}/api/assets/live2d/${encodeURIComponent(modelId)}/${encodedPath}?v=${revision}`);
    if (!res.ok) {
      throw new Error(`Failed loading Live2D asset "${relPath}" (HTTP ${res.status})`);
    }
    return await res.arrayBuffer();
  }
}

export type VrmaSlotTag =
  | 'idle'
  | 'listening'
  | 'thinking'
  | 'speaking'
  | 'happy'
  | 'tsundere'
  | 'crossed_arms';

export type VrmaSlotTagOption = 'auto' | VrmaSlotTag;

export interface VrmLicenseMetadata {
  title: string | null;
  authors: string[];
  version: string | null;
  license_name: string | null;
  license_url: string | null;
  commercial_usage: string | null;
  credit_notation: string | null;
  redistribution: string | null;
  modification: string | null;
  avatar_permission: string | null;
}

export interface VrmArkit52Report {
  matched_count: number;
  total: number;
  has_arkit: boolean;
  missing_keys: string[];
}

export interface VrmBudgetReport {
  triangles: number;
  materials: number;
  spring_bones: number;
  triangles_status: 'ok' | 'warn';
  materials_status: 'ok' | 'warn';
  spring_bones_status: 'ok' | 'warn';
  overall_status: 'ok' | 'warn';
}

export interface VrmModelInspection {
  spec_version: '0.0' | '1.0' | 'unknown' | string;
  license: VrmLicenseMetadata;
  arkit52: VrmArkit52Report;
  budget: VrmBudgetReport;
}

export interface VrmMotionStatusSnapshot {
  installed: boolean;
  running: boolean;
  mode: 'off' | 'auto' | 'cpu' | string;
  recommended_device: 'gpu' | 'cpu' | 'disabled' | string;
  locked_device: 'gpu' | 'cpu' | null;
  reason_code: string;
  fps: number;
  has_face: boolean;
}

export interface VrmAssetItem {
  id: string;
  kind: 'models' | 'animations';
  filename: string;
  display_name: string;
  bytes: number;
  updated_at: number;
  url: string;
  inspection?: VrmModelInspection | null;
  slot_tag?: VrmaSlotTag | null;
}

export interface VrmAssetsStatusSnapshot {
  active_model_id: string | null;
  active_model_url: string | null;
  active_animation_id: string | null;
  active_animation_url: string | null;
  revision: number;
  models: VrmAssetItem[];
  animations: VrmAssetItem[];
}

export interface Live2DRuntimeInfo {
  installed: boolean;
  runtime_kind: 'cubism_core' | 'purism_core';
  display_name: string | null;
  sha256: string | null;
  verification_status: 'verified' | 'user_trusted' | 'missing' | string;
  sdk_label: string | null;
  bytes: number;
  imported_at: number;
  url: string | null;
}

export interface Live2DModelEntry {
  model_file: string;
  name: string;
  moc_version: number;
  texture_count: number;
  has_physics: boolean;
  expressions: string[];
  motion_groups: Record<string, number>;
  motion_count: number;
  hit_areas: string[];
}

export interface Live2DModelInfo {
  id: string;
  display_name: string;
  bytes: number;
  file_count: number;
  active_model_file: string;
  model_url: string | null;
  entries: Live2DModelEntry[];
  moc_version: number;
  has_physics: boolean;
  expressions: string[];
  motion_groups: Record<string, number>;
  motion_count: number;
  hit_areas: string[];
  imported_at: number;
}

export interface Live2DStatusSnapshot {
  revision: number;
  runtime: Live2DRuntimeInfo;
  supported_runtime_kinds: string[];
  active_model_id: string | null;
  active_model: Live2DModelInfo | null;
  models: Live2DModelInfo[];
  storage_dir: string;
  limits: {
    max_zip_mb: number;
    max_uncompressed_mb: number;
    max_files: number;
  };
}

export type Live2DRuntimeImportResult =
  | { ok: true; status: Live2DStatusSnapshot }
  | { ok: false; needsConfirmation: true; sha256: string; detail: string };
