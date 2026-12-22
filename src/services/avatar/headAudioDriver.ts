import { mapHeadAudioVisemesToFrame } from './speechToFaceFilters.ts';
import {
  createZeroVisemes,
  type SpeechToFaceCapabilities,
  type SpeechToFaceDriver,
  type SpeechToFaceDriverStatus,
  type SpeechToFaceFrame,
} from './types.ts';

const HEAD_AUDIO_WORKLET_URL = '/lipsync/headworklet.min.mjs';
const HEAD_AUDIO_MODEL_URL = '/lipsync/model-en-mixed.bin';

interface HeadAudioNodeLike extends AudioWorkletNode {
  onvalue: ((key: string, value: number) => void) | null;
  loadModel(url: string, reset?: boolean): Promise<void>;
  update(dtMs: number): void;
  start(): void;
  stop(): void;
}

/**
 * MIT-licensed AudioWorklet MFCC SpeechToFaceDriver powered by `@met4citizen/headaudio`.
 * Connects as a read-only tap on `masterGain` (zero impact on audio output or TTFA),
 * stays idle/detached when disabled (e.g. Floating Companion or other A/B driver selected),
 * and zeroes mouth weights cleanly on `reset()`, playback end, and `barge_in`.
 */
export class HeadAudioSpeechDriver implements SpeechToFaceDriver {
  readonly id = 'headaudio';
  readonly priority = 80;
  readonly capabilities: SpeechToFaceCapabilities = {
    mouth3Stage: true,
    visemes5: true,
    arkit52: true,
  };

  private status: SpeechToFaceDriverStatus = 'idle';
  private enabled = false;
  private audioCtx: AudioContext | null = null;
  private sourceNode: AudioNode | null = null;
  private workletNode: HeadAudioNodeLike | null = null;
  private connected = false;
  private initPromise: Promise<void> | null = null;
  private lastSampleTimeSec = 0;
  private visemeValues: Record<string, number> = {};

  getStatus(): SpeechToFaceDriverStatus {
    return this.status;
  }

  isActive(): boolean {
    return this.enabled && this.status === 'ready' && this.connected;
  }

  setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    if (!enabled) {
      this.detachTap();
      this.clearWeights();
      return;
    }
    if (this.audioCtx && this.sourceNode) {
      if (this.workletNode && this.status === 'ready') {
        this.attachTap();
      } else if (this.status === 'idle') {
        void this.ensureInitialized();
      }
    }
  }

  attachAudioGraph(ctx: AudioContext, sourceNode: AudioNode): void {
    const contextChanged = this.audioCtx !== ctx;
    if (contextChanged) {
      this.disposeWorklet();
      this.audioCtx = ctx;
      this.sourceNode = sourceNode;
      if (this.status === 'ready' || this.status === 'loading') {
        this.status = 'idle';
      }
    } else {
      this.sourceNode = sourceNode;
    }

    if (this.enabled) {
      if (this.workletNode && this.status === 'ready') {
        this.attachTap();
      } else if (this.status === 'idle') {
        void this.ensureInitialized();
      }
    }
  }

  pushPcm(_pcm: Float32Array, _sampleRate: number, _startTimeSec: number): void {
    // HeadAudio analyzes the live Web Audio graph via AudioWorklet tap.
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    if (!this.isActive() || !this.workletNode) return null;

    const dtSec =
      this.lastSampleTimeSec > 0
        ? Math.min(0.05, Math.max(0.001, audioTimeSec - this.lastSampleTimeSec))
        : 1 / 60;
    this.lastSampleTimeSec = audioTimeSec;

    try {
      this.workletNode.update(dtSec * 1000);
    } catch {
      return null;
    }

    return mapHeadAudioVisemesToFrame(this.visemeValues, audioTimeSec);
  }

  reset(): void {
    this.clearWeights();
    this.lastSampleTimeSec = 0;
    if (this.workletNode) {
      try {
        this.workletNode.port.postMessage({ event: 'reset' });
      } catch {}
    }
  }

  dispose(): void {
    this.enabled = false;
    this.disposeWorklet();
    this.audioCtx = null;
    this.sourceNode = null;
    this.status = 'idle';
  }

  private clearWeights(): void {
    this.visemeValues = {};
  }

  private attachTap(): void {
    if (this.connected || !this.sourceNode || !this.workletNode) return;
    try {
      this.sourceNode.connect(this.workletNode);
      this.workletNode.start();
      this.connected = true;
    } catch {
      this.connected = false;
    }
  }

  private detachTap(): void {
    if (!this.workletNode) return;
    try {
      this.workletNode.stop();
    } catch {}
    if (this.connected && this.sourceNode) {
      try {
        this.sourceNode.disconnect(this.workletNode);
      } catch {}
    }
    this.connected = false;
  }

  private disposeWorklet(): void {
    this.detachTap();
    this.clearWeights();
    if (this.workletNode) {
      this.workletNode.onvalue = null;
      this.workletNode = null;
    }
    this.initPromise = null;
  }

  private async ensureInitialized(): Promise<void> {
    if (this.initPromise || !this.audioCtx || !this.sourceNode) return;
    if (typeof window === 'undefined' || !this.audioCtx.audioWorklet) {
      this.status = 'unavailable';
      return;
    }

    const ctx = this.audioCtx;
    this.status = 'loading';
    this.initPromise = (async () => {
      try {
        await ctx.audioWorklet.addModule(HEAD_AUDIO_WORKLET_URL);
        const mod = await import('@met4citizen/headaudio/dist/headaudio.min.mjs');
        if (this.audioCtx !== ctx) return;

        const node = new mod.HeadAudio(ctx, {
          visemeMinMs: 65,
          visemeRampMs: 75,
          parameterData: {
            vadMode: 1,
            vadGateActiveDb: -42,
            vadGateInactiveDb: -52,
          },
        });
        await node.loadModel(HEAD_AUDIO_MODEL_URL, true);
        if (this.audioCtx !== ctx) return;

        node.onvalue = (key: string, value: number) => {
          if (!this.enabled) {
            this.visemeValues[key] = 0;
            return;
          }
          this.visemeValues[key] = Number.isFinite(value) ? value : 0;
        };

        this.workletNode = node;
        this.status = 'ready';
        if (this.enabled) {
          this.attachTap();
        } else {
          node.stop();
        }
      } catch (err) {
        console.warn('[HeadAudio] Unavailable, falling back:', err);
        this.status = 'unavailable';
        this.disposeWorklet();
      } finally {
        this.initPromise = null;
      }
    })();

    await this.initPromise;
  }
}

export function createSilentHeadAudioFrame(timeSec: number): SpeechToFaceFrame {
  return {
    timeSec,
    mouth: 'closed',
    amplitude: 0,
    visemes: createZeroVisemes(),
    source: 'silent',
  };
}
