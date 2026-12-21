import type { Profile, WLipSyncAudioNode } from 'wlipsync';
import { mapWLipSyncWeightsToFrame } from './speechToFaceFilters.ts';
import type {
  SpeechToFaceCapabilities,
  SpeechToFaceDriver,
  SpeechToFaceDriverStatus,
  SpeechToFaceFrame,
} from './types.ts';

/**
 * Compact MIT-licensed 5-vowel MFCC calibration profile (centroids derived from mrxz/wLipSync example/profile.json,
 * covering both higher/female and lower/male vocal formants for A, I, U, E, O + S).
 */
export const DEFAULT_WLIPSYNC_PROFILE: Profile = {
  mfccNum: 12,
  mfccDataCount: 1,
  melFilterBankChannels: 30,
  targetSampleRate: 16000,
  sampleCount: 1024,
  useStandardization: false,
  compareMethod: 2,
  mfccs: [
    { name: 'A', mfccCalibrationDataList: [{ array: [99.9212, -2.7488, -64.2261, -25.5114, 6.2187, 15.4052, -30.1653, 2.4612, -9.2835, -3.16, -12.1566, -24.6383] }] },
    { name: 'I', mfccCalibrationDataList: [{ array: [15.961, 48.9678, 57.2607, -33.453, -17.0702, -11.7196, -40.6868, -13.4179, -4.6688, -10.6858, 8.202, -1.497] }] },
    { name: 'U', mfccCalibrationDataList: [{ array: [100.334, 38.8112, 25.6361, 21.0892, -15.1056, -38.5801, -38.0416, -0.9866, -3.0276, -2.7307, -5.2676, 4.7965] }] },
    { name: 'E', mfccCalibrationDataList: [{ array: [57.8196, 9.2717, 49.3739, 6.8588, -54.2075, -16.2394, -25.8405, 5.3648, -8.2224, -3.4121, 11.0597, -0.9176] }] },
    { name: 'O', mfccCalibrationDataList: [{ array: [106.2373, 54.7659, 1.3538, -30.5475, -34.7418, -16.6385, -13.1674, -0.9607, -0.888, -8.0177, -2.2622, -7.8048] }] },
    { name: 'S', mfccCalibrationDataList: [{ array: [-95.2015, 13.4549, -11.7541, 4.7496, 4.6088, -3.1931, 7.1357, -9.9038, 9.9296, -2.9113, 3.6773, 2.1545] }] },
    { name: 'A', mfccCalibrationDataList: [{ array: [1.0497, -72.6441, -21.4064, -38.9139, 43.9788, -15.4534, -42.1358, 25.128, -16.8588, -15.3783, -3.9771, -3.1969] }] },
    { name: 'I', mfccCalibrationDataList: [{ array: [-34.3169, 13.7044, 46.032, -80.1154, -2.9985, -19.9092, -19.2569, -1.972, -4.0477, -7.3083, -23.5779, 18.058] }] },
    { name: 'U', mfccCalibrationDataList: [{ array: [34.9788, -14.9323, 18.2673, -37.7592, -1.3693, -40.8073, -20.7522, -5.2869, -7.7873, 4.8737, -32.2633, 7.4528] }] },
    { name: 'U', mfccCalibrationDataList: [{ array: [54.2512, -12.8969, 30.8644, -11.6895, -23.3675, -33.9964, -17.3892, -9.9703, -12.0077, -9.7944, -23.1751, -9.2384] }] },
    { name: 'E', mfccCalibrationDataList: [{ array: [8.416, -36.9924, 45.6506, -46.2784, -12.3023, -1.2601, 3.7951, 1.1042, -25.6071, -21.9206, -15.8082, -16.6444] }] },
    { name: 'O', mfccCalibrationDataList: [{ array: [55.1195, -17.6483, -26.3924, -72.7518, -1.1607, 1.8228, -34.5757, 20.5869, -12.7448, -9.7387, 11.2514, -4.4804] }] },
  ],
};

/**
 * MIT-licensed WASM AudioWorklet MFCC 5-viseme fallback driver powered directly by `wlipsync@1.3.1`.
 * Connects as a read-only tap on `masterGain` only when enabled, enforces viseme sum <= 1.0,
 * and zeroes weights cleanly on `reset()`, end of playback, and `barge_in`.
 */
export class WLipSyncSpeechDriver implements SpeechToFaceDriver {
  readonly id = 'wlipsync';
  readonly priority = 60;
  readonly capabilities: SpeechToFaceCapabilities = {
    mouth3Stage: true,
    visemes5: true,
    arkit52: false,
  };

  private status: SpeechToFaceDriverStatus = 'idle';
  private enabled = false;
  private audioCtx: AudioContext | null = null;
  private sourceNode: AudioNode | null = null;
  private lipSyncNode: WLipSyncAudioNode | null = null;
  private connected = false;
  private initPromise: Promise<void> | null = null;
  private silenceUntilSec = 0;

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
      this.zeroNodeWeights();
      return;
    }
    if (this.audioCtx && this.sourceNode) {
      if (this.lipSyncNode && this.status === 'ready') {
        this.attachTap();
      } else if (this.status === 'idle') {
        void this.ensureInitialized();
      }
    }
  }

  attachAudioGraph(ctx: AudioContext, sourceNode: AudioNode): void {
    const contextChanged = this.audioCtx !== ctx;
    if (contextChanged) {
      this.disposeNode();
      this.audioCtx = ctx;
      this.sourceNode = sourceNode;
      if (this.status === 'ready' || this.status === 'loading') {
        this.status = 'idle';
      }
    } else {
      this.sourceNode = sourceNode;
    }

    if (this.enabled) {
      if (this.lipSyncNode && this.status === 'ready') {
        this.attachTap();
      } else if (this.status === 'idle') {
        void this.ensureInitialized();
      }
    }
  }

  pushPcm(_pcm: Float32Array, _sampleRate: number, _startTimeSec: number): void {
    // wLipSync analyzes the live Web Audio graph via AudioWorklet tap.
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    if (!this.isActive() || !this.lipSyncNode) return null;
    if (audioTimeSec < this.silenceUntilSec) {
      return mapWLipSyncWeightsToFrame({}, 0, audioTimeSec);
    }
    return mapWLipSyncWeightsToFrame(this.lipSyncNode.weights, this.lipSyncNode.volume, audioTimeSec);
  }

  reset(): void {
    this.zeroNodeWeights();
    // Brief mute window prevents residual AudioWorklet spring velocity from leaking across barge-in
    this.silenceUntilSec = (this.audioCtx?.currentTime ?? 0) + 0.04;
  }

  dispose(): void {
    this.enabled = false;
    this.disposeNode();
    this.audioCtx = null;
    this.sourceNode = null;
    this.status = 'idle';
  }

  private zeroNodeWeights(): void {
    if (!this.lipSyncNode) return;
    const w = this.lipSyncNode.weights;
    for (const k of Object.keys(w)) {
      w[k] = 0;
    }
    this.lipSyncNode.volume = 0;
  }

  private attachTap(): void {
    if (this.connected || !this.sourceNode || !this.lipSyncNode) return;
    try {
      this.sourceNode.connect(this.lipSyncNode);
      this.connected = true;
    } catch {
      this.connected = false;
    }
  }

  private detachTap(): void {
    if (this.connected && this.sourceNode && this.lipSyncNode) {
      try {
        this.sourceNode.disconnect(this.lipSyncNode);
      } catch {}
    }
    this.connected = false;
  }

  private disposeNode(): void {
    this.detachTap();
    this.zeroNodeWeights();
    this.lipSyncNode = null;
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
        const { createWLipSyncNode } = await import('wlipsync');
        if (this.audioCtx !== ctx) return;
        const node = await createWLipSyncNode(ctx, DEFAULT_WLIPSYNC_PROFILE);
        if (this.audioCtx !== ctx) return;

        node.minVolume = -2.4;
        node.maxVolume = -0.35;
        node.smoothness = 0.06;
        this.lipSyncNode = node;
        this.status = 'ready';
        if (this.enabled) {
          this.attachTap();
        }
      } catch (err) {
        console.warn('[wLipSync] Unavailable, falling back:', err);
        this.status = 'unavailable';
        this.disposeNode();
      } finally {
        this.initPromise = null;
      }
    })();

    await this.initPromise;
  }
}
