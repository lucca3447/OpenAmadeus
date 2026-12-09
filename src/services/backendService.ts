import { parseSseJsonBlock, splitSseBlocks } from './frontendParsers.ts';
import { OFFLINE_MODEL_ID, type AIResult } from './llmCatalog';
import { resolveDesktopBackendUrl } from './desktopBridge';
import type {
  VisionImagePayload,
  VisionRequestConfigPayload,
  VisionTextAttachmentPayload,
} from './vision/types';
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

const INITIAL_BACKEND_URL =
  (import.meta as unknown as { env?: { VITE_API_URL?: string } }).env?.VITE_API_URL || 'http://localhost:8000';

export let BACKEND_URL = INITIAL_BACKEND_URL;

export function getBackendUrl(): string {
  return BACKEND_URL;
}

export async function initDesktopBackendUrl(): Promise<string> {
  BACKEND_URL = await resolveDesktopBackendUrl(INITIAL_BACKEND_URL);
  return BACKEND_URL;
}

export interface BackendHealth {
  status: string;
  system: string;
  database: string;
  vectorStore: string;
  chromaCount: number;
  totalMemories: number;
  totalSessions: number;
  edgeTtsAvailable: boolean;
  configuredProviders?: {
    groq: boolean;
    openrouter: boolean;
    gemini: boolean;
  };
  activeLlmProvider?: 'offline' | 'groq' | 'openrouter' | 'gemini';
}

export interface BackendChatResponse {
  response: string;
  ttsResponse?: string;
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
  /** true when the stream was cancelled (barge-in / new message) before any sentence arrived */
  aborted?: boolean;
}

export interface VisionChatOptions {
  images?: VisionImagePayload[];
  textAttachments?: VisionTextAttachmentPayload[];
  visionConfig?: VisionRequestConfigPayload;
  silentNoComment?: boolean;
  activeWindowTitle?: string;
}

export interface VisionStatusSnapshot {
  ok: boolean;
  pypdfAvailable: boolean;
  windowSensorSupported: boolean;
  defaultLocalUrl: string;
  cloudVisionProviders: { gemini: boolean; groq: boolean; openrouter: boolean };
  limits: {
    maxImages: number;
    maxImageBytes: number;
    maxTotalAttachmentChars: number;
    maxPdfBytes: number;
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

export interface ChatStreamHandlers {
  onMeta?: (meta: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming }) => void;
  onSentence?: (
    text: string,
    index: number,
    visual?: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming },
    ttsText?: string
  ) => void;
  onToolStatus?: (ev: ToolExecutionEvent) => void;
  onToolApprovalRequired?: (approval: PendingToolApproval) => void;
}

export class BackendService {
  private static chatStreamCtrl: AbortController | null = null;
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
      const timeoutId = setTimeout(() => controller.abort(), 2000);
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

    return JSON.stringify({
      message,
      sessionId,
      personaId: personaId || 'amadeus_kurisu',
      lang: (lang || 'pt').slice(0, 2).toLowerCase(),
      canonicalVoice: Boolean(canonicalVoice),
      enableSubtext: Boolean(enableSubtext),
      enableReasoning: Boolean(enableReasoning),
      systemEvent: systemEvent || null,
      apiKey: apiKey || null,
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
      ...(visionOpts?.silentNoComment ? { silentNoComment: true } : {}),
      ...(visionOpts?.activeWindowTitle ? { activeWindowTitle: visionOpts.activeWindowTitle } : {}),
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
    const ctrl = new AbortController();
    this.chatStreamCtrl = ctrl;

    const spoken: string[] = [];
    const streamedToolEvents: ToolExecutionEvent[] = [];
    const streamedApprovals: PendingToolApproval[] = [];
    let lastMeta: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming } | null = null;
    let finalResponse: BackendChatResponse | null = null;
    let streamError: string | undefined;
    let timedOut = false;
    let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
    let idleTimer: number | null = null;
    const IDLE_TIMEOUT_MS = 60000;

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
      if (ev.event === 'meta') {
        lastMeta = { emotion: ev.emotion, pose: ev.pose ?? undefined, camera: ev.camera ?? undefined };
        handlers.onMeta?.(lastMeta);
      } else if (ev.event === 'sentence') {
        spoken.push(ev.text);
        const visual: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming } | undefined = ev.emotion
          ? { emotion: ev.emotion as Emotion, pose: (ev.pose ?? undefined) as CharacterPose | undefined, camera: (ev.camera ?? undefined) as CameraFraming | undefined }
          : lastMeta ?? undefined;
        if (visual) lastMeta = visual;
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
        if (spoken.length === 0) throw new Error('[Backend] Timeout no stream de chat (45s sem resposta)');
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
      return {
        aborted: backendRes.aborted,
        response: backendRes.response,
        ttsResponse: backendRes.ttsResponse,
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
            : { kind: 'online', model: backendRes.model || 'ChromaDB + SQLite (Python)' },
        isError: Boolean(backendRes.error && !backendRes.response),
        streamError: backendRes.error && backendRes.response ? backendRes.error : undefined,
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
      };
    } catch (err: any) {
      const errMsg = err?.message || String(err);
      const isHttpError = typeof errMsg === 'string' && errMsg.startsWith('[Backend ');
      if (!isHttpError) {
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
   * Pings Qwen-TTS worker (remote or local) via backend proxy
   */
  static async pingQwenWorker(remoteUrl?: string): Promise<QwenWorkerStatus> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/voice/ping`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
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
   * Checks full modular voice engine status
   */
  static async getVoiceStatus(remoteUrl?: string): Promise<VoiceEngineStatus | null> {
    try {
      const q = remoteUrl ? `?remote_url=${encodeURIComponent(remoteUrl)}` : '';
      const res = await fetch(`${BACKEND_URL}/api/voice/status${q}`);
      if (res.ok) {
        return await res.json();
      }
    } catch {
      // ignore
    }
    return null;
  }

  /**
   * Discovers available RVC and engine voice models
   */
  static async getVoiceModels(): Promise<{ rvc_models: string[]; kokoro_voices: string[]; edge_voices: string[] } | null> {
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

  static async extractPdf(file: File, redact = true): Promise<PdfExtractionResult> {
    const params = new URLSearchParams({
      filename: file.name || 'document.pdf',
      redact: redact ? 'true' : 'false',
    });
    const res = await fetch(`${BACKEND_URL}/api/vision/extract-pdf?${params.toString()}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/pdf' },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `PDF extraction failed (HTTP ${res.status})`);
    }
    return (await res.json()) as PdfExtractionResult;
  }

  // --- v0.6.0 Setup, Voice Hub, Local STT & VN Sprite Studio ---

  static async getSetupStatus(force = false): Promise<SetupStatusSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/setup/status${force ? '?force=true' : ''}`);
      if (res.ok) return (await res.json()) as SetupStatusSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async updateWeightsDir(weightsDir: string): Promise<{ status: string; weights_dir: string; free_mb: number }> {
    const res = await fetch(`${BACKEND_URL}/api/setup/storage`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ weights_dir: weightsDir }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao atualizar pasta de modelos (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static getBackupDownloadUrl(): string {
    return `${BACKEND_URL}/api/setup/backup`;
  }

  static async restoreBackup(file: File): Promise<{ status: string; restored: string[] }> {
    const res = await fetch(`${BACKEND_URL}/api/setup/restore`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao restaurar backup (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static async getVoiceHubCatalog(force = false): Promise<VoiceHubCatalogSnapshot | null> {
    try {
      const res = await fetch(`${BACKEND_URL}/api/voice/hub/catalog${force ? '?force=true' : ''}`);
      if (res.ok) return (await res.json()) as VoiceHubCatalogSnapshot;
    } catch {
      // ignore
    }
    return null;
  }

  static async installVoiceHubItem(itemId: string): Promise<{ job_id: string; item_id: string }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/install/${encodeURIComponent(itemId)}`, {
      method: 'POST',
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao iniciar instalacao (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static async cancelVoiceHubJob(jobId: string): Promise<void> {
    await fetch(`${BACKEND_URL}/api/voice/hub/cancel/${encodeURIComponent(jobId)}`, { method: 'POST' }).catch(() => {});
  }

  static async deleteVoiceHubWeights(itemId: string): Promise<void> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/weights/${encodeURIComponent(itemId)}`, {
      method: 'DELETE',
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao remover pesos (HTTP ${res.status})`);
    }
  }

  static subscribeVoiceHubJob(jobId: string, onEvent: (ev: VoiceHubJobEvent) => void): () => void {
    const es = new EventSource(`${BACKEND_URL}/api/voice/hub/jobs/${encodeURIComponent(jobId)}/events`);
    es.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data) as VoiceHubJobEvent;
        onEvent(parsed);
        if (parsed.done) es.close();
      } catch {
        // ignore malformed chunk
      }
    };
    es.onerror = () => {
      es.close();
    };
    return () => es.close();
  }

  static async unloadVram(idleUnloadMinutes?: number): Promise<{
    status: string;
    qwen_unloaded: boolean;
    rvc_unloaded: boolean;
    stt_unloaded: boolean;
    idle_unload_minutes: number;
  }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/hub/unload-vram`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(
        idleUnloadMinutes !== undefined ? { idle_unload_minutes: idleUnloadMinutes } : {}
      ),
    });
    if (!res.ok) {
      throw new Error(`Falha ao liberar VRAM (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static async transcribeLocalAudio(
    audioBlob: Blob,
    lang: string,
    signal?: AbortSignal
  ): Promise<{ text: string; language: string; latency_ms: number; backend: string }> {
    const res = await fetch(`${BACKEND_URL}/api/voice/transcribe?lang=${encodeURIComponent(lang)}`, {
      method: 'POST',
      headers: { 'Content-Type': audioBlob.type || 'audio/webm' },
      body: audioBlob,
      signal,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Local STT HTTP ${res.status}`);
    }
    return await res.json();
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
    const res = await fetch(`${BACKEND_URL}/api/sprites/import/steam`, { method: 'POST' });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao iniciar extracao Steam (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static async importSpritesFromPath(path: string): Promise<{ job_id: string; source: string }> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/import/path`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao importar caminho (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static async importSpritesFromUpload(file: File): Promise<{ job_id: string; bytes: number; filename: string }> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/import/upload`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': file.name || 'sprites.zip',
      },
      body: file,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha no upload de sprites (HTTP ${res.status})`);
    }
    return await res.json();
  }

  static subscribeSpriteJob(jobId: string, onEvent: (ev: SpriteJobEvent) => void): () => void {
    const es = new EventSource(`${BACKEND_URL}/api/sprites/jobs/${encodeURIComponent(jobId)}/events`);
    es.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data) as SpriteJobEvent;
        onEvent(parsed);
        if (parsed.done) es.close();
      } catch {
        // ignore
      }
    };
    es.onerror = () => {
      es.close();
    };
    return () => es.close();
  }

  static async setActiveSpritePack(packId: string): Promise<SpritesStatusSnapshot> {
    const res = await fetch(`${BACKEND_URL}/api/sprites/packs/active`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pack_id: packId }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data?.detail || `Falha ao trocar pack (HTTP ${res.status})`);
    }
    return (await res.json()) as SpritesStatusSnapshot;
  }

  static getSpriteTemplateUrl(): string {
    return `${BACKEND_URL}/api/sprites/template`;
  }
}

export interface SetupDoctorCheck {
  id: string;
  status: 'ok' | 'warn' | 'error';
  detail: string;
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
    data_dir: { path: string; free_mb: number | null; total_mb: number | null; writable: boolean };
    weights_dir: { path: string; free_mb: number | null; total_mb: number | null; writable: boolean };
    sprites_dir: string;
    runtime_dir: string;
  };
  uv_available: boolean;
  weights: Record<string, boolean>;
  recommended_voice_tier: 'qwen3_local' | 'rvc_local' | 'kokoro_onnx' | 'edge_cloud';
  doctor: SetupDoctorCheck[];
  desktop_mode: boolean;
  server_llm_provider: string;
  sprites: SpritesStatusSnapshot;
}

export interface VoiceHubItem {
  id: string;
  tier: string;
  name: string;
  size_mb: number;
  installed: boolean;
  recommended: boolean;
  requires_nvidia_gpu: boolean;
  min_vram_mb: number;
  gpu_compatible: boolean;
}

export interface VoiceHubCatalogSnapshot {
  items: VoiceHubItem[];
  recommended_voice_tier: string;
  gpu: SetupStatusSnapshot['gpu'];
  weights_dir: SetupStatusSnapshot['storage']['weights_dir'];
  colab_url: string;
  vram: {
    qwen_running: boolean;
    rvc_running: boolean;
    stt_loaded: boolean;
    idle_unload_minutes: number;
  };
}

export interface VoiceHubJobEvent {
  job_id: string;
  item_id: string;
  stage: string;
  percent: number;
  downloaded_mb: number;
  total_mb: number;
  eta_s: number | null;
  message: string;
  done: boolean;
  cancelled?: boolean;
  error?: string | null;
  catalog?: VoiceHubCatalogSnapshot;
}

export interface SpritePackSummary {
  id: string;
  name: string;
  author?: string;
  kind: 'canonical' | 'builtin' | 'custom';
  count: number;
  expected?: number;
  ready?: boolean;
  manifest?: import('./spriteCatalog').CustomSpriteManifest;
}

export interface SpritesStatusSnapshot {
  count: number;
  expected: number;
  ready: boolean;
  active_pack_id: string;
  active_manifest?: import('./spriteCatalog').CustomSpriteManifest | null;
  revision: number;
  packs: SpritePackSummary[];
  steam_detected_path?: string | null;
  sprites_dir?: string;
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
  result?: { pack_id: string; imported: number; revision: number; kind: string } | null;
  status?: SpritesStatusSnapshot;
}
