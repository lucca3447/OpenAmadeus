import type { MouthState } from '../../types/amadeus';
import type { AvatarRendererKind } from '../../types/avatar';
import { CallableLipsyncSpeechDriver } from '../avatar/callableLipsyncDriver';
import { HeadAudioSpeechDriver } from '../avatar/headAudioDriver';
import {
  FormantSpeechDriver,
  LipSync2dSpeechDriver,
  SpeechToFaceRegistry,
} from '../avatar/speechToFaceDriver';
import type {
  SpeechToFaceDriver,
  SpeechToFaceDriverInfo,
  SpeechToFaceDriverPreference,
  SpeechToFaceFrame,
} from '../avatar/types';
import { WLipSyncSpeechDriver } from '../avatar/wLipSyncDriver';
import { BACKEND_URL } from '../backendService';
import type { LipSyncCallback } from './types';

export type SpeechFrameCallback = (frame: SpeechToFaceFrame | null) => void;
export type PcmScheduleCallback = (pcm: Float32Array, sampleRate: number, startTimeSec: number) => void;
export type StreamResetCallback = () => void;

export interface AudioGraphNodes {
  ctx: AudioContext;
  analyser: AnalyserNode;
  makeUpGain: GainNode;
  compressor: DynamicsCompressorNode;
  masterGain: GainNode;
}

/**
 * Shared Web Audio graph, active PCM buffer sources, playback speaking flag, and FFT formant lip-sync engine.
 */
export class SpeechAudioEngine {
  private audioCtx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private makeUpGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private safetyLimiter: DynamicsCompressorNode | null = null;
  private masterGain: GainNode | null = null;
  private duckGain: GainNode | null = null;
  private duckRestoreTimer: number | null = null;

  readonly activeSources: Set<AudioBufferSourceNode> = new Set();
  isSpeakingAudio = false;

  private lipSyncListeners: Set<LipSyncCallback> = new Set();
  private speechFrameListeners: Set<SpeechFrameCallback> = new Set();
  private pcmScheduleListeners: Set<PcmScheduleCallback> = new Set();
  private streamResetListeners: Set<StreamResetCallback> = new Set();
  private lipSyncAnimFrame: number | null = null;
  private lipSyncTimer: number | null = null;
  private lipSyncVisibilityCleanup: (() => void) | null = null;
  private simulatedLipSyncTimeout: number | null = null;
  private lastLipMouth: MouthState = 'closed';
  private lastLipAmpBucket = -1;
  private latestSpeechFrame: SpeechToFaceFrame | null = null;
  private readonly headAudioDriver = new HeadAudioSpeechDriver();
  private readonly wLipSyncDriver = new WLipSyncSpeechDriver();
  private readonly callableLipsyncDriver = new CallableLipsyncSpeechDriver();
  private readonly lipsync2d = new LipSync2dSpeechDriver();
  private readonly formantFallback = new FormantSpeechDriver();
  private readonly speechToFaceRegistry = new SpeechToFaceRegistry();

  constructor() {
    this.speechToFaceRegistry.register(this.callableLipsyncDriver);
    this.speechToFaceRegistry.register(this.headAudioDriver);
    this.speechToFaceRegistry.register(this.wLipSyncDriver);
    this.speechToFaceRegistry.register(this.lipsync2d);
  }

  registerSpeechToFaceDriver(driver: SpeechToFaceDriver): void {
    this.speechToFaceRegistry.register(driver);
  }

  unregisterSpeechToFaceDriver(driverId: string): void {
    this.speechToFaceRegistry.unregister(driverId);
  }

  setSpeechDriverPreference(preference: SpeechToFaceDriverPreference): void {
    this.speechToFaceRegistry.setPreference(preference);
  }

  getSpeechDriverPreference(): SpeechToFaceDriverPreference {
    return this.speechToFaceRegistry.getPreference();
  }

  setActiveAvatarRenderer(renderer: AvatarRendererKind): void {
    this.speechToFaceRegistry.setRendererMode(renderer);
  }

  getSpeechDriverInfos(): SpeechToFaceDriverInfo[] {
    return this.speechToFaceRegistry.getDriverInfos();
  }

  setCallableLipsyncAvailable(available: boolean): void {
    this.callableLipsyncDriver.setModelAvailability(
      available,
      `${BACKEND_URL}/api/assets/models/callable-lipsync`,
    );
  }

  setCallableLipsyncSuspended(suspended: boolean): void {
    this.callableLipsyncDriver.setSuspended(suspended);
  }

  getLatestSpeechFrame(): SpeechToFaceFrame | null {
    return this.latestSpeechFrame;
  }

  addSpeechFrameListener(cb: SpeechFrameCallback): () => void {
    this.speechFrameListeners.add(cb);
    return () => {
      this.speechFrameListeners.delete(cb);
    };
  }

  addPcmScheduleListener(cb: PcmScheduleCallback): () => void {
    this.pcmScheduleListeners.add(cb);
    return () => {
      this.pcmScheduleListeners.delete(cb);
    };
  }

  hasPcmScheduleListeners(): boolean {
    return this.pcmScheduleListeners.size > 0;
  }

  addStreamResetListener(cb: StreamResetCallback): () => void {
    this.streamResetListeners.add(cb);
    return () => {
      this.streamResetListeners.delete(cb);
    };
  }

  private emitSpeechFrame(frame: SpeechToFaceFrame | null): void {
    this.latestSpeechFrame = frame;
    if (this.speechFrameListeners.size === 0) return;
    this.speechFrameListeners.forEach((cb) => {
      try {
        cb(frame);
      } catch {}
    });
  }

  setLipSync2dAvailable(available: boolean): void {
    this.lipsync2d.setModelAvailability(available, `${BACKEND_URL}/api/assets/models/lipsync-2d.onnx`);
  }

  pushLipSyncPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void {
    this.speechToFaceRegistry.pushPcm(pcm, sampleRate, startTimeSec);
    if (this.pcmScheduleListeners.size > 0) {
      this.pcmScheduleListeners.forEach((cb) => {
        try {
          cb(pcm, sampleRate, startTimeSec);
        } catch {}
      });
    }
  }

  resetLipSyncStream(): void {
    this.speechToFaceRegistry.reset();
    this.formantFallback.reset();
    this.emitSpeechFrame(null);
    if (this.streamResetListeners.size > 0) {
      this.streamResetListeners.forEach((cb) => {
        try {
          cb();
        } catch {}
      });
    }
  }

  /**
   * Ensures Web Audio API context and processing chain (makeUpGain -> compressor -> masterGain -> analyser -> destination)
   */
  ensureAudioContext(): AudioGraphNodes {
    if (!this.audioCtx) {
      const AudioCtxClass = window.AudioContext || (window as any).webkitAudioContext;
      this.audioCtx = new AudioCtxClass();

      // Make-up gain (1.65x / +4.3 dB) to elevate quieter speech segments (RMS ~0.035) before compression
      this.makeUpGain = this.audioCtx.createGain();
      this.makeUpGain.gain.value = 1.65;

      // Dynamics compressor calibrated to the character's empirical dynamic range (RMS 0.033 to 0.215)
      this.compressor = this.audioCtx.createDynamicsCompressor();
      this.compressor.threshold.setValueAtTime(-20, this.audioCtx.currentTime);
      this.compressor.knee.setValueAtTime(14, this.audioCtx.currentTime);
      this.compressor.ratio.setValueAtTime(3.5, this.audioCtx.currentTime);
      this.compressor.attack.setValueAtTime(0.003, this.audioCtx.currentTime);
      this.compressor.release.setValueAtTime(0.25, this.audioCtx.currentTime);

      // Brickwall ear-protection limiter (-2 dBFS ceiling) against unexpected neural TTS blasts
      this.safetyLimiter = this.audioCtx.createDynamicsCompressor();
      this.safetyLimiter.threshold.setValueAtTime(-2, this.audioCtx.currentTime);
      this.safetyLimiter.knee.setValueAtTime(0, this.audioCtx.currentTime);
      this.safetyLimiter.ratio.setValueAtTime(20, this.audioCtx.currentTime);
      this.safetyLimiter.attack.setValueAtTime(0.001, this.audioCtx.currentTime);
      this.safetyLimiter.release.setValueAtTime(0.05, this.audioCtx.currentTime);

      this.masterGain = this.audioCtx.createGain();
      this.masterGain.gain.value = 1.0;

      // Dedicated ducking gain (-12 dB / 250-350 ms) for brief backchannels without clobbering master volume
      this.duckGain = this.audioCtx.createGain();
      this.duckGain.gain.value = 1.0;

      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.65;

      // Audio Graph routing
      this.makeUpGain.connect(this.compressor);
      this.compressor.connect(this.safetyLimiter);
      this.safetyLimiter.connect(this.masterGain);
      this.masterGain.connect(this.duckGain);
      this.duckGain.connect(this.analyser);
      this.analyser.connect(this.audioCtx.destination);

      // Attach read-only AudioWorklet taps (only activated when VRM mode & selected driver enable them)
      this.speechToFaceRegistry.attachAudioGraph(this.audioCtx, this.masterGain);
    }
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume().catch(() => {});
    }
    return {
      ctx: this.audioCtx,
      analyser: this.analyser!,
      makeUpGain: this.makeUpGain!,
      compressor: this.compressor!,
      masterGain: this.masterGain!,
    };
  }

  /**
   * Ensures the AudioContext is created and awaits resume() with a short timeout so
   * background/Companion/Global PTT capture does not stay stuck in a suspended state.
   */
  getCurrentTime(): number {
    return this.audioCtx?.currentTime ?? 0;
  }

  /** Soft-ducks TTS playback by -12 dB (0.25 linear) for 250-350 ms on brief backchannel onset. */
  softDuck(holdMs = 300): void {
    if (!this.audioCtx || !this.duckGain) return;
    const now = this.audioCtx.currentTime;
    try {
      this.duckGain.gain.cancelScheduledValues(now);
      this.duckGain.gain.setTargetAtTime(0.25, now, 0.015);
    } catch {}
    if (this.duckRestoreTimer !== null) {
      window.clearTimeout(this.duckRestoreTimer);
    }
    this.duckRestoreTimer = window.setTimeout(() => {
      this.duckRestoreTimer = null;
      this.restoreDuck();
    }, Math.max(250, Math.min(350, holdMs)));
  }

  restoreDuck(): void {
    if (this.duckRestoreTimer !== null) {
      window.clearTimeout(this.duckRestoreTimer);
      this.duckRestoreTimer = null;
    }
    if (!this.audioCtx || !this.duckGain) return;
    const now = this.audioCtx.currentTime;
    try {
      this.duckGain.gain.cancelScheduledValues(now);
      this.duckGain.gain.setTargetAtTime(1.0, now, 0.045);
    } catch {}
  }

  async ensureAudioContextResumed(timeoutMs = 600): Promise<AudioGraphNodes> {
    const nodes = this.ensureAudioContext();
    if (nodes.ctx.state === 'suspended') {
      await Promise.race([
        nodes.ctx.resume().catch(() => {}),
        new Promise<void>((resolve) => {
          window.setTimeout(resolve, timeoutMs);
        }),
      ]);
    }
    return nodes;
  }

  getAnalyser(): AnalyserNode | null {
    return this.analyser;
  }

  isAcousticPlaybackActive(): boolean {
    return this.isSpeakingAudio && this.analyser !== null;
  }

  addLipSyncListener(cb: LipSyncCallback): () => void {
    this.lipSyncListeners.add(cb);
    return () => {
      this.lipSyncListeners.delete(cb);
    };
  }

  notifyLipSync(isOpen: boolean, amplitude: number, mouthState?: MouthState): void {
    const resolvedMouth: MouthState = mouthState ?? (!isOpen ? 'closed' : amplitude > 0.45 ? 'open' : 'half');
    if (!isOpen && resolvedMouth === 'closed' && !this.isSpeakingAudio) {
      this.latestSpeechFrame = null;
    }
    const quantizedAmp = isOpen ? Math.round(Math.min(1, amplitude) * 10) / 10 : 0;
    const ampBucket = Math.round(quantizedAmp * 10);
    if (resolvedMouth === this.lastLipMouth && ampBucket === this.lastLipAmpBucket) {
      return;
    }
    this.lastLipMouth = resolvedMouth;
    this.lastLipAmpBucket = ampBucket;
    this.lipSyncListeners.forEach((cb) => {
      try {
        cb(isOpen, quantizedAmp, resolvedMouth);
      } catch {}
    });
  }

  /**
   * Monitors real acoustic audio formants (F1/F2 vowel bands) via FFT and drives 3-stage lip-sync mouth frames
   */
  startLipSyncMonitoring(): void {
    if (this.lipSyncAnimFrame !== null || this.lipSyncTimer !== null) return;

    const dataArray = new Uint8Array(this.analyser?.frequencyBinCount || 256);

    const stopLoop = () => {
      if (this.lipSyncAnimFrame !== null) {
        cancelAnimationFrame(this.lipSyncAnimFrame);
        this.lipSyncAnimFrame = null;
      }
      if (this.lipSyncTimer !== null) {
        clearTimeout(this.lipSyncTimer);
        this.lipSyncTimer = null;
      }
      if (this.lipSyncVisibilityCleanup) {
        this.lipSyncVisibilityCleanup();
        this.lipSyncVisibilityCleanup = null;
      }
    };

    const scheduleNext = () => {
      // Chromium suspends rAF on hidden BrowserWindows (Companion Mode hides mainWindow)
      if (typeof document !== 'undefined' && document.hidden) {
        this.lipSyncTimer = window.setTimeout(checkFrame, 33);
      } else {
        this.lipSyncAnimFrame = requestAnimationFrame(checkFrame);
      }
    };

    const checkFrame = () => {
      this.lipSyncAnimFrame = null;
      this.lipSyncTimer = null;

      if (!this.isSpeakingAudio) {
        this.speechToFaceRegistry.reset();
        this.formantFallback.reset();
        this.emitSpeechFrame(null);
        this.notifyLipSync(false, 0, 'closed');
        stopLoop();
        return;
      }

      const nowSec = this.audioCtx?.currentTime ?? 0;
      if (this.audioCtx) {
        const driverFrame = this.speechToFaceRegistry.sampleAt(nowSec);
        if (driverFrame) {
          this.emitSpeechFrame(driverFrame);
          this.notifyLipSync(driverFrame.mouth !== 'closed', driverFrame.amplitude, driverFrame.mouth);
          scheduleNext();
          return;
        }
      }

      if (this.analyser) {
        this.analyser.getByteFrequencyData(dataArray);
        const sr = this.audioCtx?.sampleRate || 24000;
        const formantFrame = this.formantFallback.updateFromFftBins(dataArray, sr, nowSec);
        this.emitSpeechFrame(formantFrame);
        this.notifyLipSync(formantFrame.mouth !== 'closed', formantFrame.amplitude, formantFrame.mouth);
      }

      scheduleNext();
    };

    if (typeof document !== 'undefined') {
      const onVisibilityChange = () => {
        if (!this.isSpeakingAudio) return;
        if (document.hidden && this.lipSyncAnimFrame !== null) {
          cancelAnimationFrame(this.lipSyncAnimFrame);
          this.lipSyncAnimFrame = null;
          this.lipSyncTimer = window.setTimeout(checkFrame, 33);
        } else if (!document.hidden && this.lipSyncTimer !== null) {
          clearTimeout(this.lipSyncTimer);
          this.lipSyncTimer = null;
          this.lipSyncAnimFrame = requestAnimationFrame(checkFrame);
        }
      };
      document.addEventListener('visibilitychange', onVisibilityChange);
      this.lipSyncVisibilityCleanup = () => {
        document.removeEventListener('visibilitychange', onVisibilityChange);
      };
    }

    scheduleNext();
  }

  scheduleSimulatedLipClose(delayMs: number): void {
    this.clearSimulatedLipSyncTimeout();
    this.simulatedLipSyncTimeout = window.setTimeout(() => {
      this.simulatedLipSyncTimeout = null;
      this.notifyLipSync(false, 0, 'closed');
    }, delayMs);
  }

  clearSimulatedLipSyncTimeout(): void {
    if (this.simulatedLipSyncTimeout !== null) {
      clearTimeout(this.simulatedLipSyncTimeout);
      this.simulatedLipSyncTimeout = null;
    }
  }

  stopActiveSources(): void {
    for (const source of this.activeSources) {
      try {
        source.stop();
        source.disconnect();
      } catch {}
    }
    this.activeSources.clear();
    this.speechToFaceRegistry.reset();
    this.formantFallback.reset();
    this.emitSpeechFrame(null);
  }

  waitUntilAudioTime(target: number, signal: AbortSignal): Promise<void> {
    const { ctx } = this.ensureAudioContext();
    const ms = Math.max(0, (target - ctx.currentTime) * 1000);
    if (ms === 0 || signal.aborted) return Promise.resolve();
    return new Promise<void>((resolve) => {
      const id = window.setTimeout(resolve, ms);
      signal.addEventListener(
        'abort',
        () => {
          clearTimeout(id);
          resolve();
        },
        { once: true }
      );
    });
  }
}
