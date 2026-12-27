/**
 * Decoupled loopback WebSocket client for full-duplex voice (/api/voice/ws).
 * Keeps MicCaptureController lean and provides transparent fallback to HTTP/SSE when offline.
 */

import { normalizeEmotionClockEvents } from './audioClockSync.ts';
import type { EmotionClockEvent } from './types.ts';

export const WS_MAX_BINARY_CHUNK_BYTES = 32 * 1024;
const DEFAULT_TURN_CHECK_TIMEOUT_MS = 260;
const RECONNECT_DELAYS_MS = [1000, 2000, 5000] as const;

export interface VoiceDuplexSessionConfig {
  sessionId?: string;
  personaId?: string;
  lang?: string;
  sttEngine?: string;
  smartTurnEnabled?: boolean;
  canonicalVoice?: boolean;
  mediaPlaying?: boolean;
  wakeWordEnabled?: boolean;
  wakeWordPhrases?: string;
  wakeWordWindowSec?: number;
}

export interface VoiceWakeStatus {
  available: boolean;
  active: boolean;
  backend: 'sherpa_kws' | 'fallback_text' | string;
  activePhrases: string[];
}

export interface VoiceWakeTriggeredEvent {
  keyword: string;
  rawPhrase: string;
  backend: string;
  windowSec: number;
  mediaCalibrated: boolean;
  ts?: number;
}

export interface VoiceTurnDecision {
  turnSeq: number;
  complete: boolean;
  probability: number;
  backend: string;
  latencyMs?: number;
  threshold: number;
  mediaCalibrated: boolean;
  recommendedHoldMs: number;
}

export interface VoiceBackchannelEvent {
  turnSeq: number;
  action: 'nod' | 'anticipate';
  intensity: number;
  durationMs: number;
}

export interface VoiceSttFinalEvent {
  turnSeq: number;
  text: string;
  latencyMs?: number;
  engine?: string;
  backend?: string;
  discardedReason?: string | null;
}

export interface VoiceChatStreamHandlers {
  onTurnStart?: (turnId: string, sessionId?: string) => void;
  onMeta?: (meta: {
    emotion: string;
    pose?: string;
    camera?: string;
    turnId?: string;
    sentenceIdx?: number;
    audioClockMs?: number;
    emotionEvents?: EmotionClockEvent[];
  }) => void;
  onThinking?: (chunk: string) => void;
  onThinkingReset?: () => void;
  onSentence?: (
    text: string,
    index: number,
    visual?: {
      emotion: string;
      pose?: string;
      camera?: string;
      turnId?: string;
      sentenceIdx?: number;
      audioClockMs?: number;
      emotionEvents?: EmotionClockEvent[];
    },
    ttsText?: string
  ) => void;
  onToolStatus?: (ev: Record<string, unknown>) => void;
  onToolApprovalRequired?: (approval: Record<string, unknown>) => void;
  onDone?: (response: Record<string, unknown>) => void;
  onError?: (message: string) => void;
}

export interface VoiceBargeInPayload {
  turnSeq?: number;
  turnId?: string;
  sessionId?: string;
  playedText: string;
  emotion?: string;
  personaId?: string;
}

export type WebSocketFactory = (url: string) => WebSocket;

export function resolveVoiceWsUrl(backendHttpUrl: string): string {
  const trimmed = (backendHttpUrl || 'http://127.0.0.1:8000').trim().replace(/\/+$/, '');
  const wsBase = trimmed.startsWith('https://')
    ? `wss://${trimmed.slice('https://'.length)}`
    : trimmed.startsWith('http://')
      ? `ws://${trimmed.slice('http://'.length)}`
      : trimmed.startsWith('ws://') || trimmed.startsWith('wss://')
        ? trimmed
        : `ws://${trimmed}`;
  return wsBase.endsWith('/api/voice/ws') ? wsBase : `${wsBase}/api/voice/ws`;
}

export function float32ToPcm16Bytes(frame: Float32Array): Uint8Array {
  const out = new Int16Array(frame.length);
  for (let i = 0; i < frame.length; i++) {
    const clamped = Math.max(-1, Math.min(1, frame[i]));
    out[i] = Math.round(clamped * 32767);
  }
  return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
}

interface PendingTurnCheck {
  turnSeq: number;
  resolve: (decision: VoiceTurnDecision | null) => void;
  timer: ReturnType<typeof setTimeout>;
}

interface PendingCommit {
  turnSeq: number;
  sttOnly: boolean;
  resolveStt: (ev: VoiceSttFinalEvent | null) => void;
  sttResolved: boolean;
  handlers?: VoiceChatStreamHandlers;
  resolveStream?: (ok: boolean) => void;
  streamResolved: boolean;
}

export class VoiceDuplexClient {
  private readonly wsUrl: string;
  private readonly wsFactory: WebSocketFactory;
  private ws: WebSocket | null = null;
  private wantConnected = false;
  private reconnectAttempt = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private lastConfig: VoiceDuplexSessionConfig | null = null;

  /** Monotonic guard: late events from obsolete turnSeq values are ignored. */
  private latestTurnSeq = 0;
  /** Tracks the turnSeq whose vad.speech + pre-roll seed succeeded on the current live socket. */
  private seededTurnSeq = 0;
  private pendingTurnCheck: PendingTurnCheck | null = null;
  private pendingCommit: PendingCommit | null = null;

  private onBackchannelCb: ((ev: VoiceBackchannelEvent) => void) | null = null;
  private onPartialCb: ((text: string, turnSeq: number) => void) | null = null;
  private onConnectionCb: ((connected: boolean) => void) | null = null;
  private onWakeTriggeredCb: ((ev: VoiceWakeTriggeredEvent) => void) | null = null;
  private wakeStatus: VoiceWakeStatus = {
    available: false,
    active: false,
    backend: 'fallback_text',
    activePhrases: [],
  };
  private wakeStandbyActive = false;
  private wantWakeStandby = false;

  constructor(
    backendHttpUrl = 'http://127.0.0.1:8000',
    wsFactory?: WebSocketFactory
  ) {
    this.wsUrl = resolveVoiceWsUrl(backendHttpUrl);
    this.wsFactory = wsFactory ?? ((url) => new WebSocket(url));
  }

  getUrl(): string {
    return this.wsUrl;
  }

  isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === 1;
  }

  isTurnSeeded(turnSeq: number): boolean {
    return this.isConnected() && turnSeq > 0 && this.seededTurnSeq === turnSeq;
  }

  setBackchannelListener(cb: ((ev: VoiceBackchannelEvent) => void) | null): void {
    this.onBackchannelCb = cb;
  }

  setPartialTranscriptListener(cb: ((text: string, turnSeq: number) => void) | null): void {
    this.onPartialCb = cb;
  }

  setConnectionListener(cb: ((connected: boolean) => void) | null): void {
    this.onConnectionCb = cb;
  }

  setWakeTriggeredListener(cb: ((ev: VoiceWakeTriggeredEvent) => void) | null): void {
    this.onWakeTriggeredCb = cb;
  }

  getWakeStatus(): VoiceWakeStatus {
    return this.wakeStatus;
  }

  isLocalKwsActive(): boolean {
    return this.isConnected() && this.wakeStatus.active && this.wakeStatus.backend === 'sherpa_kws';
  }

  setWakeStandby(active: boolean): boolean {
    this.wantWakeStandby = active;
    if (!this.isConnected()) {
      this.wakeStandbyActive = false;
      return false;
    }
    if (active && !this.isLocalKwsActive()) {
      this.wakeStandbyActive = false;
      return false;
    }
    if (this.wakeStandbyActive === active) {
      return true;
    }
    const sent = this.sendJson({ type: 'wake.standby', active });
    if (sent) {
      this.wakeStandbyActive = active;
    }
    return sent;
  }

  sendWakeStandbyFrame(frame: Float32Array | Int16Array | Uint8Array): boolean {
    if (!this.isLocalKwsActive()) return false;
    if (!this.wakeStandbyActive && !this.setWakeStandby(true)) {
      return false;
    }
    return this.sendAudioFrame(frame);
  }

  connect(): void {
    this.wantConnected = true;
    if (this.ws && (this.ws.readyState === 0 || this.ws.readyState === 1)) {
      return;
    }
    this.clearReconnectTimer();
    try {
      const sock = this.wsFactory(this.wsUrl);
      sock.binaryType = 'arraybuffer';
      this.ws = sock;

      sock.onopen = () => {
        if (this.ws !== sock) return;
        this.reconnectAttempt = 0;
        this.onConnectionCb?.(true);
        if (this.lastConfig) {
          this.sendJson({ type: 'session.config', ...this.lastConfig });
        }
      };

      sock.onmessage = (event: MessageEvent) => {
        if (this.ws !== sock) return;
        if (typeof event.data === 'string') {
          this.handleTextFrame(event.data);
        }
      };

      sock.onerror = () => {
        // onclose always follows and handles cleanup + fallback
      };

      sock.onclose = () => {
        if (this.ws !== sock) return;
        this.ws = null;
        this.seededTurnSeq = 0;
        this.wakeStandbyActive = false;
        this.wakeStatus = { available: false, active: false, backend: 'fallback_text', activePhrases: [] };
        this.failPendingOperations('Voice WebSocket disconnected');
        this.onConnectionCb?.(false);
        if (this.wantConnected) {
          this.scheduleReconnect();
        }
      };
    } catch {
      this.ws = null;
      this.onConnectionCb?.(false);
      if (this.wantConnected) {
        this.scheduleReconnect();
      }
    }
  }

  disconnect(): void {
    this.wantConnected = false;
    this.clearReconnectTimer();
    const sock = this.ws;
    this.ws = null;
    this.seededTurnSeq = 0;
    this.wakeStandbyActive = false;
    this.wantWakeStandby = false;
    this.wakeStatus = { available: false, active: false, backend: 'fallback_text', activePhrases: [] };
    this.failPendingOperations('Voice WebSocket closed');
    if (sock) {
      try {
        sock.onopen = null;
        sock.onmessage = null;
        sock.onerror = null;
        sock.onclose = null;
        sock.close(1000, 'client_disconnect');
      } catch {
        // ignore
      }
    }
    this.onConnectionCb?.(false);
  }

  updateSessionConfig(config: VoiceDuplexSessionConfig): void {
    this.lastConfig = { ...(this.lastConfig || {}), ...config };
    if (this.isConnected()) {
      this.sendJson({ type: 'session.config', ...this.lastConfig });
    }
  }

  sendVadSpeech(turnSeq: number, initialChunks?: readonly Int16Array[]): boolean {
    if (turnSeq > this.latestTurnSeq) {
      this.latestTurnSeq = turnSeq;
    }
    this.seededTurnSeq = 0;
    this.wakeStandbyActive = false;
    this.wantWakeStandby = false;
    this.cancelPendingTurnCheck();
    if (!this.sendJson({ type: 'vad.speech', turnSeq })) {
      return false;
    }
    if (initialChunks && initialChunks.length > 0) {
      let totalSamples = 0;
      for (const chunk of initialChunks) totalSamples += chunk.length;
      if (totalSamples > 0) {
        const merged = new Int16Array(totalSamples);
        let offset = 0;
        for (const chunk of initialChunks) {
          merged.set(chunk, offset);
          offset += chunk.length;
        }
        if (!this.sendAudioFrame(merged)) {
          this.seededTurnSeq = 0;
          return false;
        }
      }
    }
    this.seededTurnSeq = turnSeq;
    return true;
  }

  sendAudioFrame(frame: Float32Array | Int16Array | Uint8Array): boolean {
    if (!this.isConnected() || !this.ws) {
      this.seededTurnSeq = 0;
      return false;
    }
    let bytes: Uint8Array;
    if (frame instanceof Float32Array) {
      bytes = float32ToPcm16Bytes(frame);
    } else if (frame instanceof Int16Array) {
      bytes = new Uint8Array(frame.buffer, frame.byteOffset, frame.byteLength);
    } else {
      bytes = frame;
    }
    if (bytes.byteLength === 0) return true;
    try {
      for (let offset = 0; offset < bytes.byteLength; offset += WS_MAX_BINARY_CHUNK_BYTES) {
        const slice = bytes.subarray(offset, Math.min(bytes.byteLength, offset + WS_MAX_BINARY_CHUNK_BYTES));
        this.ws.send(slice);
      }
      return true;
    } catch {
      this.seededTurnSeq = 0;
      return false;
    }
  }

  sendVadSilence(
    turnSeq: number,
    silenceMs: number,
    voicedMs: number,
    timeoutMs = DEFAULT_TURN_CHECK_TIMEOUT_MS
  ): Promise<VoiceTurnDecision | null> {
    if (!this.isConnected()) {
      return Promise.resolve(null);
    }
    this.cancelPendingTurnCheck();
    return new Promise<VoiceTurnDecision | null>((resolve) => {
      const timer = setTimeout(() => {
        if (this.pendingTurnCheck?.turnSeq === turnSeq) {
          this.pendingTurnCheck = null;
          resolve(null);
        }
      }, timeoutMs);
      this.pendingTurnCheck = { turnSeq, resolve, timer };
      const sent = this.sendJson({
        type: 'vad.silence',
        turnSeq,
        silenceMs: Math.round(silenceMs),
        voicedMs: Math.round(voicedMs),
      });
      if (!sent) {
        this.cancelPendingTurnCheck();
      }
    });
  }

  /**
   * Commits the buffered utterance on the server.
   * When `sttOnly=false` and `chatRequest` is provided, the server runs STT + stream_chat in one
   * round-trip and this client owns the turn exclusively (no duplicate HTTP POST).
   */
  commitTurn(
    turnSeq: number,
    opts: {
      sttOnly?: boolean;
      lang?: string;
      sttEngine?: string;
      chatRequest?: Record<string, unknown>;
      handlers?: VoiceChatStreamHandlers;
    }
  ): { sttPromise: Promise<VoiceSttFinalEvent | null>; streamPromise: Promise<boolean> } {
    if (!this.isConnected()) {
      return { sttPromise: Promise.resolve(null), streamPromise: Promise.resolve(false) };
    }
    if (turnSeq > this.latestTurnSeq) {
      this.latestTurnSeq = turnSeq;
    }
    this.cancelPendingTurnCheck();
    this.clearPendingCommit(false);

    const sttOnly = Boolean(opts.sttOnly || !opts.chatRequest);
    let resolveStt!: (ev: VoiceSttFinalEvent | null) => void;
    let resolveStream!: (ok: boolean) => void;
    const sttPromise = new Promise<VoiceSttFinalEvent | null>((r) => {
      resolveStt = r;
    });
    const streamPromise = new Promise<boolean>((r) => {
      resolveStream = r;
    });

    this.pendingCommit = {
      turnSeq,
      sttOnly,
      resolveStt,
      sttResolved: false,
      handlers: opts.handlers,
      resolveStream,
      streamResolved: sttOnly,
    };
    if (sttOnly) {
      resolveStream(true);
    }

    const sent = this.sendJson({
      type: 'turn.commit',
      turnSeq,
      sttOnly,
      lang: opts.lang,
      sttEngine: opts.sttEngine,
      ...(opts.chatRequest ? { chatRequest: opts.chatRequest } : {}),
    });
    if (!sent) {
      this.clearPendingCommit(false);
    }
    return { sttPromise, streamPromise };
  }

  sendBargeIn(payload: VoiceBargeInPayload): boolean {
    const seq = payload.turnSeq ?? this.latestTurnSeq;
    this.latestTurnSeq = Math.max(this.latestTurnSeq, seq) + 1;
    this.seededTurnSeq = 0;
    this.wakeStandbyActive = false;
    this.wantWakeStandby = false;
    this.cancelPendingTurnCheck();
    this.clearPendingCommit(false);
    return this.sendJson({
      type: 'barge_in',
      turnSeq: seq,
      turnId: payload.turnId,
      sessionId: payload.sessionId,
      playedText: payload.playedText,
      emotion: payload.emotion,
      personaId: payload.personaId,
    });
  }

  sendTurnCancel(turnSeq?: number): boolean {
    const seq = turnSeq ?? this.latestTurnSeq;
    this.latestTurnSeq = Math.max(this.latestTurnSeq, seq) + 1;
    this.seededTurnSeq = 0;
    this.wakeStandbyActive = false;
    this.wantWakeStandby = false;
    this.cancelPendingTurnCheck();
    this.clearPendingCommit(false);
    return this.sendJson({ type: 'turn.cancel', turnSeq: seq });
  }

  private sendJson(payload: Record<string, unknown>): boolean {
    if (!this.isConnected() || !this.ws) return false;
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  private handleTextFrame(raw: string): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw);
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    const mtype = String(msg.type || '');
    const msgSeq = typeof msg.turnSeq === 'number' ? msg.turnSeq : null;
    // Ignore late events from obsolete turnSeq values
    if (msgSeq !== null && msgSeq < this.latestTurnSeq) {
      return;
    }

    if (mtype === 'session.configured') {
      const ww = msg.wakeWord && typeof msg.wakeWord === 'object' ? (msg.wakeWord as Record<string, unknown>) : null;
      if (ww) {
        this.wakeStatus = {
          available: Boolean(ww.available),
          active: Boolean(ww.active),
          backend: typeof ww.backend === 'string' ? ww.backend : 'fallback_text',
          activePhrases: Array.isArray(ww.activePhrases) ? ww.activePhrases.map(String) : [],
        };
        if (typeof ww.standby === 'boolean') {
          this.wakeStandbyActive = ww.standby;
        } else if (!this.wakeStatus.active) {
          this.wakeStandbyActive = false;
        }
        // Re-assert desired wake standby immediately after initial config or WS reconnect
        if (this.wantWakeStandby && this.isLocalKwsActive() && !this.wakeStandbyActive) {
          this.setWakeStandby(true);
        }
      }
      return;
    }

    if (mtype === 'wake.standby.ack') {
      this.wakeStandbyActive = Boolean(msg.active);
      return;
    }

    if (mtype === 'wake.triggered') {
      this.wakeStandbyActive = false;
      this.wantWakeStandby = false;
      this.onWakeTriggeredCb?.({
        keyword: String(msg.keyword || ''),
        rawPhrase: String(msg.rawPhrase || msg.keyword || ''),
        backend: String(msg.backend || 'sherpa_kws'),
        windowSec: typeof msg.windowSec === 'number' ? msg.windowSec : 15,
        mediaCalibrated: Boolean(msg.mediaCalibrated),
        ts: typeof msg.ts === 'number' ? msg.ts : undefined,
      });
      return;
    }

    if (mtype === 'turn.decision') {
      const dec: VoiceTurnDecision = {
        turnSeq: msgSeq ?? this.latestTurnSeq,
        complete: Boolean(msg.complete),
        probability: typeof msg.probability === 'number' ? msg.probability : 0.5,
        backend: String(msg.backend || 'unknown'),
        latencyMs: typeof msg.latencyMs === 'number' ? msg.latencyMs : undefined,
        threshold: typeof msg.threshold === 'number' ? msg.threshold : 0.5,
        mediaCalibrated: Boolean(msg.mediaCalibrated),
        recommendedHoldMs: typeof msg.recommendedHoldMs === 'number' ? msg.recommendedHoldMs : 600,
      };
      if (this.pendingTurnCheck && this.pendingTurnCheck.turnSeq === dec.turnSeq) {
        const pending = this.pendingTurnCheck;
        this.pendingTurnCheck = null;
        clearTimeout(pending.timer);
        pending.resolve(dec);
      }
      return;
    }

    if (mtype === 'avatar.backchannel') {
      const action = msg.action === 'nod' ? 'nod' : msg.action === 'anticipate' ? 'anticipate' : null;
      if (action) {
        this.onBackchannelCb?.({
          turnSeq: msgSeq ?? this.latestTurnSeq,
          action,
          intensity: typeof msg.intensity === 'number' ? msg.intensity : 0.75,
          durationMs: typeof msg.durationMs === 'number' ? msg.durationMs : action === 'nod' ? 420 : 150,
        });
      }
      return;
    }

    if (mtype === 'stt.partial') {
      const text = typeof msg.text === 'string' ? msg.text : '';
      if (text) {
        this.onPartialCb?.(text, msgSeq ?? this.latestTurnSeq);
      }
      return;
    }

    if (mtype === 'stt.final') {
      const ev: VoiceSttFinalEvent = {
        turnSeq: msgSeq ?? this.latestTurnSeq,
        text: typeof msg.text === 'string' ? msg.text : '',
        latencyMs: typeof msg.latencyMs === 'number' ? msg.latencyMs : undefined,
        engine: typeof msg.engine === 'string' ? msg.engine : undefined,
        backend: typeof msg.backend === 'string' ? msg.backend : undefined,
        discardedReason: typeof msg.discardedReason === 'string' ? msg.discardedReason : null,
      };
      if (this.pendingCommit && this.pendingCommit.turnSeq === ev.turnSeq && !this.pendingCommit.sttResolved) {
        this.pendingCommit.sttResolved = true;
        this.pendingCommit.resolveStt(ev);
        if (this.pendingCommit.sttOnly || !ev.text.trim()) {
          if (!this.pendingCommit.streamResolved) {
            this.pendingCommit.streamResolved = true;
            this.pendingCommit.resolveStream?.(false);
          }
          this.pendingCommit = null;
        }
      }
      return;
    }

    if (mtype === 'chat.event') {
      const pc = this.pendingCommit;
      if (!pc || (msgSeq !== null && msgSeq !== pc.turnSeq)) return;
      const ev = (msg.event && typeof msg.event === 'object' ? msg.event : null) as Record<string, unknown> | null;
      if (!ev) return;
      const evName = String(ev.event || '');
      const h = pc.handlers;
      if (evName === 'turn') {
        if (typeof ev.turnId === 'string' && ev.turnId) {
          h?.onTurnStart?.(ev.turnId, typeof ev.sessionId === 'string' ? ev.sessionId : undefined);
        }
      } else if (evName === 'meta') {
        const turnId =
          typeof ev.turnId === 'string'
            ? ev.turnId
            : typeof msg.turnId === 'string'
              ? msg.turnId
              : undefined;
        const sentenceIdx =
          typeof ev.sentenceIdx === 'number'
            ? ev.sentenceIdx
            : typeof msg.sentenceIdx === 'number'
              ? msg.sentenceIdx
              : -1;
        const audioClockMs =
          typeof ev.audioClockMs === 'number'
            ? ev.audioClockMs
            : typeof msg.audioClockMs === 'number'
              ? msg.audioClockMs
              : 0;
        const emotionEvents = normalizeEmotionClockEvents(ev.emotionEvents ?? msg.emotionEvents);
        h?.onMeta?.({
          emotion: String(ev.emotion || 'neutral'),
          pose: typeof ev.pose === 'string' ? ev.pose : undefined,
          camera: typeof ev.camera === 'string' ? ev.camera : undefined,
          turnId,
          sentenceIdx,
          audioClockMs,
          emotionEvents,
        });
      } else if (evName === 'thinking') {
        if (typeof ev.text === 'string' && ev.text) h?.onThinking?.(ev.text);
      } else if (evName === 'thinking_reset') {
        h?.onThinkingReset?.();
      } else if (evName === 'sentence') {
        const turnId =
          typeof ev.turnId === 'string'
            ? ev.turnId
            : typeof msg.turnId === 'string'
              ? msg.turnId
              : undefined;
        const sentIndex = typeof ev.index === 'number' ? ev.index : 0;
        const sentenceIdx =
          typeof ev.sentenceIdx === 'number'
            ? ev.sentenceIdx
            : typeof msg.sentenceIdx === 'number'
              ? msg.sentenceIdx
              : sentIndex;
        const audioClockMs =
          typeof ev.audioClockMs === 'number'
            ? ev.audioClockMs
            : typeof msg.audioClockMs === 'number'
              ? msg.audioClockMs
              : 0;
        const emotionEvents = normalizeEmotionClockEvents(ev.emotionEvents ?? msg.emotionEvents);
        const visual =
          typeof ev.emotion === 'string' || emotionEvents
            ? {
                emotion: typeof ev.emotion === 'string' ? ev.emotion : String(emotionEvents?.[0]?.emotion || 'neutral'),
                pose: typeof ev.pose === 'string' ? ev.pose : emotionEvents?.[0]?.pose,
                camera: typeof ev.camera === 'string' ? ev.camera : emotionEvents?.[0]?.camera,
                turnId,
                sentenceIdx,
                audioClockMs,
                emotionEvents,
              }
            : undefined;
        h?.onSentence?.(
          String(ev.text || ''),
          sentIndex,
          visual,
          typeof ev.ttsText === 'string' ? ev.ttsText : undefined
        );
      } else if (evName === 'tool_status') {
        h?.onToolStatus?.(ev);
      } else if (evName === 'tool_approval_required' && ev.approval && typeof ev.approval === 'object') {
        h?.onToolApprovalRequired?.(ev.approval as Record<string, unknown>);
      } else if (evName === 'error') {
        h?.onError?.(typeof ev.message === 'string' ? ev.message : 'Voice stream error');
      } else if (evName === 'done') {
        h?.onDone?.((ev.response && typeof ev.response === 'object' ? ev.response : {}) as Record<string, unknown>);
        if (!pc.streamResolved) {
          pc.streamResolved = true;
          pc.resolveStream?.(true);
        }
        this.pendingCommit = null;
      }
      return;
    }

    if (mtype === 'error') {
      const pc = this.pendingCommit;
      if (pc && (msgSeq === null || msgSeq === pc.turnSeq)) {
        const errMsg = typeof msg.message === 'string' ? msg.message : 'Voice duplex error';
        if (!pc.sttResolved) {
          pc.sttResolved = true;
          pc.resolveStt(null);
        } else {
          pc.handlers?.onError?.(errMsg);
        }
        if (!pc.streamResolved) {
          pc.streamResolved = true;
          pc.resolveStream?.(false);
        }
        this.pendingCommit = null;
      }
    }
  }

  private cancelPendingTurnCheck(): void {
    if (!this.pendingTurnCheck) return;
    const pending = this.pendingTurnCheck;
    this.pendingTurnCheck = null;
    clearTimeout(pending.timer);
    pending.resolve(null);
  }

  private clearPendingCommit(streamOk: boolean): void {
    if (!this.pendingCommit) return;
    const pc = this.pendingCommit;
    this.pendingCommit = null;
    if (!pc.sttResolved) {
      pc.sttResolved = true;
      pc.resolveStt(null);
    }
    if (!pc.streamResolved) {
      pc.streamResolved = true;
      pc.resolveStream?.(streamOk);
    }
  }

  private failPendingOperations(reason: string): void {
    this.cancelPendingTurnCheck();
    if (this.pendingCommit) {
      const pc = this.pendingCommit;
      this.pendingCommit = null;
      if (!pc.sttResolved) {
        pc.sttResolved = true;
        pc.resolveStt(null);
      } else if (!pc.streamResolved) {
        pc.handlers?.onError?.(reason);
      }
      if (!pc.streamResolved) {
        pc.streamResolved = true;
        pc.resolveStream?.(false);
      }
    }
  }

  private scheduleReconnect(): void {
    this.clearReconnectTimer();
    const delay = RECONNECT_DELAYS_MS[Math.min(this.reconnectAttempt, RECONNECT_DELAYS_MS.length - 1)];
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.wantConnected) {
        this.connect();
      }
    }, delay);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }
}
