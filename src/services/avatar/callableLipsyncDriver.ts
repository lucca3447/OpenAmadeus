import type {
  SpeechToFaceCapabilities,
  SpeechToFaceDriver,
  SpeechToFaceDriverStatus,
  SpeechToFaceFrame,
} from './types.ts';

interface WorkerResponse {
  type: 'ready' | 'unavailable' | 'frames';
  seq?: number;
  frames?: SpeechToFaceFrame[];
  reason?: string;
}

/** Time-indexed queue of 25 fps SpeechToFaceFrames aligned to Web Audio ctx.currentTime. */
export class SpeechFrameTimelineBuffer {
  private frames: SpeechToFaceFrame[] = [];
  private readIdx = 0;

  clear(): void {
    this.frames = [];
    this.readIdx = 0;
  }

  append(batch: SpeechToFaceFrame[]): void {
    if (batch.length === 0) return;
    for (let i = 0; i < batch.length; i++) {
      this.frames.push(batch[i]);
    }
    if (this.readIdx > 128 && this.readIdx > this.frames.length / 2) {
      this.frames = this.frames.slice(this.readIdx);
      this.readIdx = 0;
    }
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    if (this.readIdx >= this.frames.length) return null;

    while (
      this.readIdx + 1 < this.frames.length &&
      this.frames[this.readIdx + 1].timeSec <= audioTimeSec
    ) {
      this.readIdx += 1;
    }

    const cur = this.frames[this.readIdx];
    if (audioTimeSec < cur.timeSec - 0.08) return null;
    if (audioTimeSec > cur.timeSec + 0.22) return null;
    return cur;
  }
}

/**
 * Isolated Apache-2.0 neural ARKit-52 SpeechToFaceDriver (`callable-lipsync` tiny, Web Worker WASM).
 * Weights are downloaded on demand via Model Hub (SHA-256 verified, 0 MB in base bundle).
 * Only boots its worker when installed AND enabled for A/B testing; output is strictly filtered
 * to mouth/jaw/lower-face channels so Layers 1 & 2 remain untouched.
 */
export class CallableLipsyncSpeechDriver implements SpeechToFaceDriver {
  readonly id = 'callable-lipsync';
  readonly priority = 90;
  readonly capabilities: SpeechToFaceCapabilities = {
    mouth3Stage: true,
    visemes5: true,
    arkit52: true,
  };

  private worker: Worker | null = null;
  private status: SpeechToFaceDriverStatus = 'unavailable';
  private modelAvailable = false;
  private modelBaseUrl = '';
  private enabled = false;
  private suspended = false;
  private seq = 0;
  private readonly timeline = new SpeechFrameTimelineBuffer();

  getStatus(): SpeechToFaceDriverStatus {
    return this.status;
  }

  isActive(): boolean {
    return !this.suspended && this.enabled && this.modelAvailable && this.status === 'ready';
  }

  /** Temporarily pauses callable-lipsync while MotionBroker delivers active ARKit-52 frames. */
  setSuspended(suspended: boolean): void {
    if (this.suspended === suspended) return;
    this.suspended = suspended;
    if (suspended) {
      this.timeline.clear();
    }
  }

  setModelAvailability(available: boolean, modelBaseUrl?: string): void {
    const prevAvail = this.modelAvailable;
    this.modelAvailable = available;
    if (modelBaseUrl) this.modelBaseUrl = modelBaseUrl;

    if (!available) {
      this.disposeWorker();
      this.status = 'unavailable';
      this.timeline.clear();
      return;
    }

    if (!prevAvail || this.status === 'unavailable') {
      this.status = 'idle';
    }
    if (this.enabled) {
      this.ensureWorker();
    }
  }

  setEnabled(enabled: boolean): void {
    if (this.enabled === enabled) return;
    this.enabled = enabled;
    if (!enabled) {
      this.timeline.clear();
      return;
    }
    if (this.modelAvailable && !this.worker && this.status !== 'unavailable') {
      this.ensureWorker();
    }
  }

  pushPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void {
    if (this.suspended || !this.enabled || !this.modelAvailable || pcm.length === 0) return;
    if (!this.worker && this.status === 'idle') {
      this.ensureWorker();
    }
    if (!this.worker || this.status === 'unavailable') return;
    const copy = new Float32Array(pcm);
    this.worker.postMessage(
      {
        type: 'chunk',
        seq: this.seq,
        pcm: copy,
        sampleRate,
        startTimeSec,
      },
      [copy.buffer],
    );
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    if (!this.isActive()) return null;
    return this.timeline.sampleAt(audioTimeSec);
  }

  reset(): void {
    this.seq += 1;
    this.timeline.clear();
    if (this.worker && this.status === 'ready') {
      this.worker.postMessage({ type: 'reset', seq: this.seq });
    }
  }

  dispose(): void {
    this.enabled = false;
    this.disposeWorker();
    this.timeline.clear();
    this.status = this.modelAvailable ? 'idle' : 'unavailable';
  }

  private ensureWorker(): void {
    if (!this.modelAvailable || !this.modelBaseUrl) return;
    if (this.worker || this.status === 'loading' || this.status === 'ready') return;
    if (typeof window === 'undefined' || typeof Worker === 'undefined') {
      this.status = 'unavailable';
      return;
    }

    try {
      this.status = 'loading';
      const worker = new Worker(new URL('./callableLipsyncWorker.ts', import.meta.url), {
        type: 'module',
      });
      worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
        const msg = ev.data;
        if (!msg) return;
        if (msg.type === 'ready') {
          this.status = 'ready';
        } else if (msg.type === 'unavailable') {
          console.warn('[callable-lipsync] Worker unavailable:', msg.reason || 'unknown');
          this.status = 'unavailable';
          this.disposeWorker();
        } else if (msg.type === 'frames' && msg.seq === this.seq && Array.isArray(msg.frames)) {
          this.timeline.append(msg.frames);
        }
      };
      worker.onerror = () => {
        this.status = 'unavailable';
        this.disposeWorker();
      };
      this.worker = worker;
      worker.postMessage({ type: 'init', modelBaseUrl: this.modelBaseUrl });
    } catch {
      this.status = 'unavailable';
      this.disposeWorker();
    }
  }

  private disposeWorker(): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {}
      this.worker = null;
    }
  }
}
