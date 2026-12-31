import { BACKEND_URL } from '../backendService';
import type { OpenAniPosePacket } from './openAniRetargeter';

const TARGET_SAMPLE_RATE = 24000;
const CHUNK_SAMPLES_24K = 3840; // 160 ms @ 24 kHz (aligns with 100-200 ms lookahead)

function downsampleTo24k(input: Float32Array, sampleRate: number): Float32Array {
  if (sampleRate === TARGET_SAMPLE_RATE || sampleRate <= 0) {
    return input;
  }
  const ratio = sampleRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio;
    const lo = Math.floor(srcIdx);
    const hi = Math.min(input.length - 1, lo + 1);
    const frac = srcIdx - lo;
    out[i] = input[lo] * (1 - frac) + input[hi] * frac;
  }
  return out;
}

function float32ToPcm16Base64(samples: Float32Array): string {
  const bytes = new Uint8Array(samples.length * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(i * 2, clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767), true);
  }
  let binary = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    binary += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(binary);
}

export interface OpenAniMotionStatus {
  installed: boolean;
  running: boolean;
  mode: string;
  recommended_device: string;
  locked_device: string | null;
  active_provider?: string;
  face_only?: boolean;
  arkit_order?: 'apple' | 'alphabetical';
}

/**
 * Lightweight loopback WebSocket client for /api/avatars/vrm/motion/ws (MotionBroker).
 * Silently degrades if neither wav2arkit_cpu nor OpenANI-1 is active; cancels immediately on bargeInNonce.
 */
export class OpenAniMotionClient {
  private ws: WebSocket | null = null;
  private disposed = false;
  private turnSeq = 0;
  private activeTurnId = 't0';
  private pendingChunks: Float32Array[] = [];
  private pendingSamples = 0;
  private pendingStartClockMs = 0;
  private reconnectTimer: number | null = null;
  private enabled = false;
  private serverActive = false;
  private readonly onPosePacket: (packet: OpenAniPosePacket) => void;
  private readonly onStatus?: (status: OpenAniMotionStatus) => void;
  private readonly onStreamUnavailable?: () => void;

  constructor(
    onPosePacket: (packet: OpenAniPosePacket) => void,
    onStatus?: (status: OpenAniMotionStatus) => void,
    onStreamUnavailable?: () => void,
  ) {
    this.onPosePacket = onPosePacket;
    this.onStatus = onStatus;
    this.onStreamUnavailable = onStreamUnavailable;
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    if (!enabled) {
      this.disconnect();
      return;
    }
    if (!this.disposed && !this.ws) {
      this.connect();
    }
  }

  isReady(): boolean {
    return this.enabled && this.serverActive && this.ws?.readyState === WebSocket.OPEN;
  }

  private buildWsUrl(): string {
    const base = BACKEND_URL.replace(/^http/i, 'ws').replace(/\/+$/, '');
    return `${base}/api/avatars/vrm/motion/ws`;
  }

  private connect(): void {
    if (this.disposed || !this.enabled || typeof WebSocket === 'undefined') return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    try {
      const ws = new WebSocket(this.buildWsUrl());
      this.ws = ws;

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data || '{}'));
          if (msg.type === 'status') {
            const st = msg as OpenAniMotionStatus;
            const active =
              Boolean(st.installed) &&
              st.mode !== 'off' &&
              st.recommended_device !== 'disabled' &&
              st.active_provider !== 'none';
            this.serverActive = active;
            this.onStatus?.(st);
            if (!active) {
              this.onStreamUnavailable?.();
            }
          } else if (msg.type === 'pose_frames') {
            this.onPosePacket(msg as OpenAniPosePacket);
          } else if (msg.type === 'error') {
            this.onStreamUnavailable?.();
          }
        } catch {
          // ignore malformed frames
        }
      };

      ws.onclose = () => {
        if (this.ws === ws) this.ws = null;
        this.onStreamUnavailable?.();
        if (!this.disposed && this.enabled && this.serverActive) {
          this.scheduleReconnect();
        }
      };

      ws.onerror = () => {
        this.onStreamUnavailable?.();
        // silent degradation to callable-lipsync / 6-layer procedural engine
      };
    } catch {
      this.ws = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.disposed || !this.enabled) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 3000);
  }

  private disconnect(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.pendingChunks = [];
    this.pendingSamples = 0;
    this.serverActive = false;
    if (this.ws) {
      try {
        this.ws.close();
      } catch {}
      this.ws = null;
    }
  }

  pushScheduledPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void {
    if (!this.isReady() || pcm.length === 0) return;
    if (typeof document !== 'undefined' && document.hidden) return;

    const pcm24 = downsampleTo24k(pcm, sampleRate);
    const startMs = Math.round(startTimeSec * 1000);
    if (this.pendingSamples === 0) {
      this.pendingStartClockMs = startMs;
    }
    this.pendingChunks.push(pcm24);
    this.pendingSamples += pcm24.length;

    if (this.pendingSamples >= CHUNK_SAMPLES_24K) {
      this.flushPending('SPEAKING');
    }
  }

  /** Flushes any trailing short PCM tail (< 160 ms) at the end of a spoken utterance. */
  flushTail(): void {
    if (this.pendingSamples > 0) {
      this.flushPending('TAIL');
    }
  }

  private flushPending(turnState: 'SPEAKING' | 'TAIL'): void {
    if (!this.isReady() || this.pendingSamples === 0) {
      this.pendingChunks = [];
      this.pendingSamples = 0;
      return;
    }
    const merged = new Float32Array(this.pendingSamples);
    let offset = 0;
    for (let i = 0; i < this.pendingChunks.length; i++) {
      merged.set(this.pendingChunks[i], offset);
      offset += this.pendingChunks[i].length;
    }
    this.pendingChunks = [];
    this.pendingSamples = 0;

    try {
      this.ws!.send(
        JSON.stringify({
          type: 'audio_window',
          turn_id: this.activeTurnId,
          audio_clock_ms: this.pendingStartClockMs,
          turn_state: turnState,
          pcm24k_b64: float32ToPcm16Base64(merged),
          garment_profile_id: 'labcoat_default',
        }),
      );
    } catch {
      // silent fallback
    }
  }

  cancel(bargeInNonce = 0): void {
    this.pendingChunks = [];
    this.pendingSamples = 0;
    this.turnSeq += 1;
    this.activeTurnId = `t${this.turnSeq}`;
    if (this.isReady()) {
      try {
        this.ws!.send(
          JSON.stringify({
            type: 'cancel',
            turn_id: this.activeTurnId,
            barge_in_nonce: bargeInNonce,
          }),
        );
      } catch {}
    }
  }

  dispose(): void {
    this.disposed = true;
    this.disconnect();
  }
}
