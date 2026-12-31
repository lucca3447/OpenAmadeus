export type CanonicalEmotion = 
  | 'neutral'
  | 'wink'
  | 'annoyed'
  | 'worried'
  | 'sad'
  | 'happy'
  | 'stern'
  | 'blushing'
  | 'thinking'
  | 'eyes_closed'
  | 'surprised'
  | 'holding_back_tears'
  | 'disdain'
  | 'analytical';

export type LegacyEmotion = 
  | 'smile'
  | 'serious'
  | 'tsundere'
  | 'smug'
  | 'flustered'
  | 'puzzled'
  | 'desperate'
  | 'look_side';

export type Emotion = CanonicalEmotion | LegacyEmotion;

export type CharacterPose = 'default' | 'crossed_arms' | 'backview';
export type CameraFraming = 'closeup' | 'medium' | 'full';
export type CameraMode = 'auto' | CameraFraming;

export type MouthState = 'closed' | 'half' | 'open';
export type AppLanguage = 'pt' | 'en' | 'ja' | 'zh';
export type MicMode = 'ptt' | 'hands_free';
export type SttKeyMode = 'unified' | 'separate';
export type TtsFallbackEngine = 'qwen_local' | 'pocket' | 'kokoro' | 'edge_rvc' | 'web_speech';
export type SettingsSectionId = 'cortex' | 'voice' | 'whisper' | 'vision' | 'display' | 'models' | 'system';

export type IdleInitiativeMode = 'off' | 'silent' | 'voice';
export type AutonomousEventType =
  | 'call_greeting'
  | 'idle_stage_1'
  | 'idle_stage_2'
  | 'vision_proactive'
  | 'pomodoro_break'
  | 'pomodoro_focus_start';

export type LlmInferenceMode = 'auto' | 'cloud' | 'local' | 'openai_compat';
export type OpenAniMode = 'auto' | 'cpu' | 'off';

export type VramProfileMode =
  | 'auto'
  | 'tier_6gb'
  | 'tier_8gb'
  | 'tier_12gb'
  | 'tier_16gb'
  | 'tier_24gb'
  | 'balanced_8gb'
  | 'gpu_abundant'
  | 'cloud_cpu'
  | 'manual'
  | 'e0'
  | 'e1_a'
  | 'e1_b'
  | 'e1_c'
  | 'e1_d';
export type LlmCodec = 'openai' | 'gemini';
export type LlmHealthStatus =
  | 'ok'
  | 'auth_error'
  | 'rate_limited'
  | 'model_not_found'
  | 'no_models'
  | 'unreachable'
  | 'cooldown'
  | 'unknown';

export type LlmReasoningLevel = 'auto' | 'off' | 'low' | 'medium' | 'high';

export interface LlmCapabilities {
  vision?: boolean;
  tools?: boolean;
  reasoning?: boolean;
}

export interface LlmConnectionHealth {
  status: LlmHealthStatus;
  code?: number | null;
  message?: string | null;
  checkedAt?: number | null;
  cooldownRemainingSec?: number | null;
  latencyMs?: number | null;
  model?: string | null;
}

export interface LlmConnection {
  id: string;
  label: string;
  presetId?: string | null;
  codec: LlmCodec;
  baseUrl: string;
  apiKey?: string;
  model?: string;
  enabled: boolean;
  extraHeaders?: Record<string, string>;
  capabilities?: LlmCapabilities;
  reasoningLevel?: LlmReasoningLevel;
  lastHealth?: LlmConnectionHealth | null;
}

export interface LlmPresetSpec {
  id: string;
  label: string;
  codec: LlmCodec;
  baseUrl: string;
  isLocal: boolean;
  requiresKey: boolean;
  dialect: string;
  defaultModel?: string | null;
}

export interface LLMFallbackSettings {
  allowModelFallback: boolean;
  allowOfflineSimulatorFallback: boolean;
  idleInitiativeMode?: IdleInitiativeMode;
  allowAutoOpenMedia?: boolean;
  enableSubtext?: boolean;
  enableReasoning?: boolean;
  autoPauseGames?: boolean;
  musicSensorEnabled?: boolean;
  // v0.7.0 Wave 1.5: Explicit Ordered Connection Registry
  registryVersion?: number;
  connections?: LlmConnection[];
  selectedConnectionId?: string | null;
  cognitiveConnectionId?: string | null;
  // Legacy v0.7.0 Wave 1 fields (kept optional for automatic one-time migration)
  backupApiKeys?: string[];
  llmMode?: LlmInferenceMode;
  localLlmBaseUrl?: string;
  localLlmModel?: string;
  localLlmApiKey?: string;
  vramProfile?: VramProfileMode;
  autoOffloadLocalTts?: boolean;
  autoOffloadLocalVision?: boolean;
  openAniMode?: OpenAniMode;
}

export type MemorySource = 'canonical' | 'learned' | 'custom' | 'mcp_external';
export type MemoryType = 'semantic' | 'episodic' | 'procedural' | 'opinion';
export type MemoryClosureState = 'open' | 'closed' | 'sensitive_ask_first';
export type MemoryLifeDomain =
  | 'work_code'
  | 'personal_emotions'
  | 'hobbies_media'
  | 'relationships'
  | 'routine_health'
  | 'general';

export interface MemoryItem {
  id: string;
  category: 'biography' | 'research' | 'relationship' | 'secret' | 'anecdote' | 'user';
  title: string;
  triggerKeywords: string[];
  content: string;
  emotionalWeight?: string;
  source?: MemorySource;
  createdAt?: number;
  distance?: number;
  confidence?: number;
  validFrom?: number;
  validTo?: number | null;
  validUntil?: number | null;
  supersededBy?: string | null;
  accessCount?: number;
  lastAccessedAt?: number | null;
  memoryType?: MemoryType;
  closureState?: MemoryClosureState;
  emotionalIntensity?: number;
  lifeDomain?: MemoryLifeDomain;
  entityTags?: string[];
  evidenceCount?: number;
  correctiveContext?: string;
}

export interface AffectTrajectoryEntry {
  tone: string;
  emotion: string;
  trigger: string;
}

export interface AffectState {
  personaId: string;
  pleasure: number;
  arousal: number;
  dominance: number;
  rapport: number;
  rapportStage: 'initial' | 'debate' | 'labmem' | 'confidant' | string;
  stageLabel: string;
  dominantEmotion: Emotion;
  lastEmotion: Emotion;
  tsundereActive: boolean;
  updatedAt: number;
  trust?: number;
  intimacy?: number;
  friction?: number;
  trajectory?: AffectTrajectoryEntry[];
}

export interface CoreMemoryBlock {
  content: string;
  updatedAt: number;
  version: number;
}

export interface CoreMemorySnapshot {
  blocks: Record<string, CoreMemoryBlock>;
  personaId?: string;
  personaBlocks?: Record<string, CoreMemoryBlock>;
  maxBlockChars?: number;
}

export type ToolRiskLevel = 'read_only' | 'mutating' | 'blocked';

export type FillerReason = 'mcp_tool' | 'document_extract' | 'inspect_visual_high';

export interface ToolExecutionEvent {
  tool_name: string;
  server_id: string;
  mcp_name: string;
  risk_level: ToolRiskLevel;
  status: 'executed' | 'approval_required' | 'blocked' | 'failed' | 'timeout' | 'invalid_args' | 'running' | string;
  latency_ms?: number | null;
  approval_id?: string | null;
  preview?: string | null;
  error?: string | null;
  resolution?: 'medium' | 'high' | string | null;
  filler_reason?: FillerReason | null;
}

export interface PendingToolApproval {
  id: string;
  session_id?: string | null;
  server_id: string;
  tool_name: string;
  mcp_name: string;
  arguments: Record<string, any>;
  risk_level: ToolRiskLevel;
  status: 'pending' | 'executing' | 'executed' | 'failed' | 'rejected' | 'expired' | string;
  created_at: number;
  expires_at: number;
  decided_at?: number | null;
  result_preview?: string | null;
  error?: string | null;
}

export interface ApprovalDecisionResponse {
  ok: boolean;
  approval: PendingToolApproval;
  output?: string | null;
  latency_ms?: number | null;
  confirmation_message?: string | null;
  confirmation_ja?: string | null;
  confirmation_emotion?: Emotion | null;
}

export interface McpToolSpec {
  full_name: string;
  server_id: string;
  mcp_name: string;
  description: string;
  input_schema: Record<string, any>;
  risk_level: ToolRiskLevel;
}

export interface McpToolsSnapshot {
  servers: Record<string, any>[];
  tools: McpToolSpec[];
}

export interface PersonaSummary {
  id: string;
  name: string;
  codeName: string;
  title: string;
  description: string;
  descriptions?: Record<string, string>;
  affiliation: string;
  canonScope?: 'amadeus_sg0' | 'steins_gate' | 'real_world' | 'custom_card' | string;
  avatarPrefix: string;
  isDefault?: boolean;
  isCanonical?: boolean;
  isCustom?: boolean;
  hasAvatar?: boolean;
  lorebookCount?: number;
  cardSpec?: string;
}

export interface PersonaProfile extends PersonaSummary {
  systemPrompt: string;
  systemPrompts?: Record<string, string>;
  languageProfiles?: Record<string, string>;
  canonicalVoicePrompt?: string;
  memories: MemoryItem[];
}

export interface ChatAttachmentMeta {
  id: string;
  kind: 'screen' | 'camera' | 'file' | 'clipboard' | 'code' | 'text' | 'pdf';
  label: string;
  redactedCount?: number;
  estimatedTokens?: number;
  /** Ephemeral in-memory thumbnail URL; stripped before localStorage persistence. */
  previewDataUrl?: string;
}

export interface ChatMessage {
  id: string;
  sender: 'user' | 'amadeus' | 'system';
  content: string;
  timestamp: number;
  emotion?: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  recalledMemories?: string[];
  ttsResponse?: string;
  thinking?: string;
  toolEvents?: ToolExecutionEvent[];
  pendingApprovals?: PendingToolApproval[];
  attachments?: ChatAttachmentMeta[];
}

export interface CallSession {
  id: string;
  startedAt: number;
  endedAt?: number;
  summary?: string;
  messageCount?: number;
  messages?: ChatMessage[];
}

export type LocalSttEngine = 'auto' | 'parakeet' | 'moonshine' | 'whisper';

export interface VoiceSettings {
  enabled: boolean;
  voiceURI: string | null;
  rate: number;
  pitch: number;
  volume: number;
  autoSpeak: boolean;
  lang: string;
  uiLang?: AppLanguage;
  canonicalJpVoice?: boolean;
  engine?: 'qwen3' | 'pocket' | 'kokoro' | 'edge_rvc';
  qwenMode?: 'remote' | 'local' | 'auto';
  qwenRemoteUrl?: string;
  pocketRefVoice?: string;
  pocketVoiceConsent?: boolean;
  stream?: boolean;
  useNeural?: boolean;
  neuralVoice?: string;
  useRvc?: boolean;
  rvcModel?: string;
  rvcPitch?: number;
  rvcIndexRate?: number;
  rvcProtect?: number;
  micMode?: MicMode;
  micDeviceId?: string;
  sttKeyMode?: SttKeyMode;
  separateGroqSttKey?: string;
  preferLocalStt?: boolean;
  localSttEngine?: LocalSttEngine;
  allowSttWebSpeechFallback?: boolean;
  vadSensitivity?: number;
  allowTtsFallback?: boolean;
  allowedTtsFallbacks?: TtsFallbackEngine[];
  prosodyFromAffect?: boolean;
  smartTurnEnabled?: boolean;
  voiceDuplexEnabled?: boolean;
  microFillersEnabled?: boolean;
  speakerphoneMode?: boolean;
  minSpeechMs?: number;
  wakeWordEnabled?: boolean;
  wakeWordPhrases?: string;
  wakeWordWindowSec?: number;
}

export interface QwenWorkerStatus {
  status: 'ready' | 'warming_up' | 'initializing' | 'offline' | 'error' | string;
  device?: string | null;
  vram_allocated_mb?: number | null;
  ping_ms?: number | null;
  mode: 'remote' | 'local';
  url?: string | null;
  error?: string | null;
  modules?: Record<string, string> | null;
  model_id?: string | null;
  warning?: string | null;
}

export interface VoiceEngineStatus {
  qwen_remote: QwenWorkerStatus;
  qwen_local: QwenWorkerStatus;
  kokoro_available: boolean;
  pocket_available?: boolean;
  rvc_available: boolean;
  rvc_models: string[];
  active_engine: string;
  smart_turn_available?: boolean;
  turn_detector_backend?: string;
  wake_word_available?: boolean;
  wake_word_backend?: string;
  local_stt_engines?: {
    parakeet: boolean;
    moonshine: boolean;
    whisper: boolean;
    active_engine?: string | null;
  };
}

export interface TurnCheckResult {
  complete: boolean;
  probability: number;
  backend: string;
  latency_ms: number;
  threshold: number;
  duration_ms: number;
  media_calibrated?: boolean;
  recommended_hold_ms?: number;
}

export interface ChatTurnMetrics {
  ts?: number;
  status: 'ok' | 'error' | 'aborted' | string;
  provider: string;
  model: string;
  stream: boolean;
  cold_start: boolean;
  rag_ms: number | null;
  model_discovery_ms: number | null;
  llm_fallback_attempts: number;
  fallback_hops?: string[];
  llm_ttft_ms: number | null;
  llm_first_sentence_ms: number | null;
  llm_total_ms: number | null;
  total_ms: number | null;
  sentences_count: number;
  recalled_count: number;
  canonical_ja_tags: number;
  lang: string;
}

export interface AudioTurnMetrics {
  ttsEngine?: string;
  ttsMode?: string;
  ttsFallback?: boolean;
  ttsHandshakeMs?: number | null;
  ttsTtfbMs?: number | null;
  underruns: number;
}

export interface ClientTurnTelemetry {
  timestamp: number;
  e2eTtfaMs: number | null;
  sttMs: number | null;
  backend?: ChatTurnMetrics | null;
  audio?: AudioTurnMetrics | null;
}

export interface MetricSeriesSummary {
  count: number;
  avg: number | null;
  p50: number | null;
  p95: number | null;
  min: number | null;
  max: number | null;
}

export interface BackendMetricsSnapshot {
  uptimeSeconds: number;
  windowSize: number;
  counters: {
    chat_total: number;
    chat_errors: number;
    chat_aborts: number;
    llm_fallbacks: number;
    llamacpp_kv_reprocess_events?: number;
    tts_total: number;
    tts_errors: number;
    tts_aborts: number;
    tts_fallbacks: number;
    chat_error_rate: number;
    tts_fallback_rate: number;
  };
  chat: {
    last: ChatTurnMetrics | null;
    rag_ms: MetricSeriesSummary;
    model_discovery_ms: MetricSeriesSummary;
    llm_ttft_ms: MetricSeriesSummary;
    llm_first_sentence_ms: MetricSeriesSummary;
    llm_total_ms: MetricSeriesSummary;
    total_ms: MetricSeriesSummary;
    cold_vs_warm: {
      cold_count: number;
      cold_avg_total_ms: number | null;
      cold_avg_discovery_ms: number | null;
      warm_count: number;
      warm_avg_total_ms: number | null;
      warm_avg_discovery_ms: number | null;
    };
  };
  tts: {
    last: Record<string, any> | null;
    handshake_ms: MetricSeriesSummary;
    ttfb_ms: MetricSeriesSummary;
    total_ms: MetricSeriesSummary;
    realtime_speed_x: MetricSeriesSummary;
    engines: Record<string, number>;
  };
  cognitive?: {
    jobs_enqueued: number;
    jobs_coalesced: number;
    jobs_dropped_full: number;
    jobs_completed: number;
    jobs_skipped_noop: number;
    jobs_failed: number;
    schema_retries: number;
    provider_failovers: number;
    queue_depth: number;
    worker_running: boolean;
    core_memory_blocks: number;
    circuit_open: boolean;
    last: Record<string, any> | null;
    bg_latency_ms: MetricSeriesSummary;
  };
  tools?: {
    calls_total: number;
    calls_auto_executed: number;
    calls_approval_required: number;
    calls_blocked_policy: number;
    calls_failed: number;
    calls_timeout: number;
    approvals_approved: number;
    approvals_rejected: number;
    loop_max_steps_hit: number;
    active_servers: number;
    registered_tools: number;
    pending_approvals: number;
    last: Record<string, any> | null;
    tool_latency_ms: MetricSeriesSummary;
  };
  turn_taking?: {
    checks_total: number;
    complete_count: number;
    held_count: number;
    onnx_count: number;
    fallback_count: number;
    last: Record<string, any> | null;
    latency_ms: MetricSeriesSummary;
  };
  vision?: {
    turns_with_images: number;
    screen_frames: number;
    camera_frames: number;
    file_attachments: number;
    local_vlm_turns: number;
    proactive_checks: number;
    proactive_no_comment: number;
    proactive_spoken: number;
    secrets_redacted: number;
    last: Record<string, any> | null;
    latency_ms: MetricSeriesSummary;
  };
  recent: {
    chat: ChatTurnMetrics[];
    tts: Record<string, any>[];
    cognitive?: Record<string, any>[];
    tools?: Record<string, any>[];
    vision?: Record<string, any>[];
  };
}

