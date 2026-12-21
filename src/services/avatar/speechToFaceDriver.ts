import type { MouthState } from '../../types/amadeus';
import { LipSync2dDriver } from '../speech/lipsync2dDriver.ts';
import { classifyFormantMouth } from '../speechDsp.ts';
import { clampVisemeSum } from './padToArkitBlender.ts';
import {
  clamp01,
  createZeroVisemes,
  type SpeechToFaceCapabilities,
  type SpeechToFaceDriver,
  type SpeechToFaceDriverStatus,
  type SpeechToFaceFrame,
  type VrmVisemeMap,
} from './types.ts';

/** Projects a 3-stage VN MouthState + amplitude into clamped 5-viseme + jawOpen weights. */
export function projectMouthStateToVisemes(mouth: MouthState, amplitude: number): VrmVisemeMap {
  const amp = clamp01(amplitude);
  if (mouth === 'closed' || amp <= 0.02) {
    return createZeroVisemes();
  }
  if (mouth === 'open') {
    return clampVisemeSum({
      aa: clamp01(amp * 0.78),
      oh: clamp01(amp * 0.22),
      ee: 0,
      ih: 0,
      ou: 0,
    });
  }
  return clampVisemeSum({
    aa: clamp01(amp * 0.28),
    ih: clamp01(amp * 0.34),
    ee: clamp01(amp * 0.22),
    ou: clamp01(amp * 0.16),
    oh: 0,
  });
}

/** Creates a SpeechToFaceFrame from externally driven mouth state (e.g., Floating Companion IPC). */
export function createExternalMouthSpeechFrame(
  mouth: MouthState,
  amplitude: number,
  timeSec: number,
): SpeechToFaceFrame {
  const safeAmp = mouth === 'closed' ? 0 : clamp01(amplitude);
  const visemes = projectMouthStateToVisemes(mouth, safeAmp);
  return {
    timeSec,
    mouth,
    amplitude: safeAmp,
    visemes,
    arkit: safeAmp > 0 ? { jawOpen: clamp01(safeAmp * 0.85) } : undefined,
    source: safeAmp > 0 ? 'external' : 'silent',
  };
}

/**
 * Classifies Web Audio FFT bins into a clamped SpeechToFaceFrame (5 VRM visemes + 3-stage mouth).
 * Reuses `classifyFormantMouth` from speechDsp.ts so 2D/2.5D lip-sync stays 100% consistent.
 */
export function classifyFormantSpeechFrame(
  bins: Uint8Array,
  sampleRate: number,
  audioTimeSec: number,
): SpeechToFaceFrame {
  const { mouth, amplitude } = classifyFormantMouth(bins, sampleRate);
  if (mouth === 'closed' || amplitude <= 0.02 || bins.length === 0) {
    return {
      timeSec: audioTimeSec,
      mouth: 'closed',
      amplitude: 0,
      visemes: createZeroVisemes(),
      source: 'silent',
    };
  }

  const n = bins.length;
  const binHz = sampleRate / (n * 2);
  const bandMean = (loHz: number, hiHz: number): number => {
    const i0 = Math.max(1, Math.floor(loHz / binHz));
    const i1 = Math.min(n - 1, Math.ceil(hiHz / binHz));
    if (i1 < i0) return 0;
    let sum = 0;
    for (let i = i0; i <= i1; i++) sum += bins[i];
    return sum / (i1 - i0 + 1) / 255;
  };

  const f1Low = bandMean(250, 500);
  const f1High = bandMean(600, 950);
  const f2Low = bandMean(800, 1400);
  const f2High = bandMean(1600, 2600);

  const rawVisemes: VrmVisemeMap = {
    aa: f1High * 1.15,
    oh: f1High * 0.55 + f2Low * 0.65,
    ou: f1Low * 0.85 + f2Low * 0.45,
    ee: f1Low * 0.35 + f2High * 0.95,
    ih: f1Low * 0.5 + f2High * 0.75,
  };

  // Normalize spectral distribution by speech amplitude and enforce sum <= 1.0
  const rawSum = rawVisemes.aa + rawVisemes.ih + rawVisemes.ou + rawVisemes.ee + rawVisemes.oh;
  const visemes =
    rawSum > 1e-4
      ? clampVisemeSum({
          aa: (rawVisemes.aa / rawSum) * amplitude,
          ih: (rawVisemes.ih / rawSum) * amplitude,
          ou: (rawVisemes.ou / rawSum) * amplitude,
          ee: (rawVisemes.ee / rawSum) * amplitude,
          oh: (rawVisemes.oh / rawSum) * amplitude,
        })
      : projectMouthStateToVisemes(mouth, amplitude);

  return {
    timeSec: audioTimeSec,
    mouth,
    amplitude: clamp01(amplitude),
    visemes,
    arkit: { jawOpen: clamp01(mouth === 'open' ? amplitude * 0.85 : amplitude * 0.48) },
    source: 'formant',
  };
}

/**
 * Adapter wrapping the existing 50 Hz ONNX CPU `LipSync2dDriver` (Apache-2.0)
 * into the pluggable `SpeechToFaceDriver` contract.
 */
export class LipSync2dSpeechDriver implements SpeechToFaceDriver {
  readonly id = 'lipsync-2d';
  readonly priority = 50;
  readonly capabilities: SpeechToFaceCapabilities = {
    mouth3Stage: true,
    visemes5: true,
    arkit52: false,
  };

  private readonly inner: LipSync2dDriver;

  constructor(inner?: LipSync2dDriver) {
    this.inner = inner ?? new LipSync2dDriver();
  }

  setModelAvailability(available: boolean, modelUrl?: string): void {
    this.inner.setModelAvailability(available, modelUrl);
  }

  getStatus(): SpeechToFaceDriverStatus {
    return this.inner.getStatus();
  }

  isActive(): boolean {
    return this.inner.isActive();
  }

  pushPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void {
    this.inner.pushPcm(pcm, sampleRate, startTimeSec);
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    const frame = this.inner.sampleAt(audioTimeSec);
    if (!frame) return null;
    const visemes = projectMouthStateToVisemes(frame.mouth, frame.amplitude);
    return {
      timeSec: frame.timeSec,
      mouth: frame.mouth,
      amplitude: clamp01(frame.amplitude),
      visemes,
      arkit: frame.mouth === 'closed' ? undefined : { jawOpen: clamp01(frame.amplitude * 0.85) },
      source: 'lipsync2d',
    };
  }

  reset(): void {
    this.inner.reset();
  }
}

/**
 * Pure CPU fallback SpeechToFaceDriver powered by AnalyserNode FFT F1/F2 formants.
 * Zero extra downloads, 0 GB VRAM, always available.
 */
export class FormantSpeechDriver implements SpeechToFaceDriver {
  readonly id = 'formant-fft';
  readonly priority = 10;
  readonly capabilities: SpeechToFaceCapabilities = {
    mouth3Stage: true,
    visemes5: true,
    arkit52: false,
  };

  private latestFrame: SpeechToFaceFrame | null = null;

  getStatus(): SpeechToFaceDriverStatus {
    return 'ready';
  }

  isActive(): boolean {
    return true;
  }

  pushPcm(_pcm: Float32Array, _sampleRate: number, _startTimeSec: number): void {
    // Formant fallback samples live FFT bins on demand via updateFromFftBins.
  }

  updateFromFftBins(bins: Uint8Array, sampleRate: number, audioTimeSec: number): SpeechToFaceFrame {
    const frame = classifyFormantSpeechFrame(bins, sampleRate, audioTimeSec);
    this.latestFrame = frame;
    return frame;
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    if (!this.latestFrame) return null;
    if (Math.abs(audioTimeSec - this.latestFrame.timeSec) > 0.25) return null;
    return this.latestFrame;
  }

  reset(): void {
    this.latestFrame = null;
  }
}

/**
 * Pluggable priority registry for SpeechToFaceDrivers.
 * Wave 2 drivers (`callable-lipsync` priority 100, `three-vrm-lip-sync` priority 70)
 * plug in cleanly without changing SpeechAudioEngine or AvatarBehaviorEngine callers.
 */
export class SpeechToFaceRegistry {
  private drivers: SpeechToFaceDriver[] = [];

  register(driver: SpeechToFaceDriver): void {
    this.drivers = this.drivers.filter((d) => d.id !== driver.id);
    this.drivers.push(driver);
    this.drivers.sort((a, b) => b.priority - a.priority);
  }

  unregister(driverId: string): void {
    const target = this.drivers.find((d) => d.id === driverId);
    target?.dispose?.();
    this.drivers = this.drivers.filter((d) => d.id !== driverId);
  }

  getDrivers(): readonly SpeechToFaceDriver[] {
    return this.drivers;
  }

  pushPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void {
    if (pcm.length === 0 || !Number.isFinite(sampleRate) || sampleRate <= 0) return;
    for (let i = 0; i < this.drivers.length; i++) {
      const driver = this.drivers[i];
      if (driver.getStatus() !== 'unavailable') {
        driver.pushPcm(pcm, sampleRate, startTimeSec);
      }
    }
  }

  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null {
    for (let i = 0; i < this.drivers.length; i++) {
      const driver = this.drivers[i];
      if (!driver.isActive()) continue;
      const frame = driver.sampleAt(audioTimeSec);
      if (frame) {
        return {
          ...frame,
          amplitude: clamp01(frame.amplitude),
          visemes: clampVisemeSum(frame.visemes, 1.0),
        };
      }
    }
    return null;
  }

  reset(): void {
    for (let i = 0; i < this.drivers.length; i++) {
      this.drivers[i].reset();
    }
  }
}
