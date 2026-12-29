export interface VrmTelemetryMemory {
  geometries: number;
  textures: number;
}

export type VrmMotionEngineKind = 'vrma_state_machine' | 'procedural_6l' | 'openani_experimental';

export interface VrmTelemetrySnapshot {
  enabled: boolean;
  fps: number;
  jankFrames: number;
  totalFrames: number;
  jankRatio: number;
  memory: VrmTelemetryMemory;
  pelvisDriftCm: number;
  maxPelvisDriftCm: number;
  eyelidLoad: number;
  peakEyelidLoad: number;
  mandibleLoad: number;
  peakMandibleLoad: number;
  audioContextDeltaMs: number | null;
  maxAbsAudioContextDeltaMs: number;
  springSubstepsLastFrame: number;
  metaVersion: '0' | '1' | null;
  hasArkit: boolean;
  hukeEnabled: boolean;
  motionEngine: VrmMotionEngineKind;
  activeVrmaState: string | null;
  activeVrmaClipId: string | null;
}

export interface VrmTelemetryHandle {
  getSnapshot(): VrmTelemetrySnapshot;
  reset(): void;
}

declare global {
  interface Window {
    __AMADEUS_VRM_DEBUG_ENABLED__?: boolean;
    __AMADEUS_VRM_TELEMETRY__?: VrmTelemetryHandle;
  }
}

export function isVrmTelemetryEnabled(): boolean {
  try {
    if (typeof window !== 'undefined') {
      if (window.__AMADEUS_VRM_DEBUG_ENABLED__ === true) return true;
      if (typeof window.location?.search === 'string' && window.location.search.includes('vrmTelemetry=1')) {
        return true;
      }
    }
    const metaEnv = (import.meta as unknown as { env?: { DEV?: boolean } })?.env;
    return Boolean(metaEnv?.DEV);
  } catch {
    return false;
  }
}

/**
 * Lightweight, zero-allocation-per-frame telemetry collector for T3/T4 hardware gate automation.
 * Tracks rolling FPS, jank frames (>25 ms when targeting 60 FPS), renderer.info.memory,
 * horizontal pelvis drift (cm), peak eyelid/mandible loads, and AudioContext clock delta (ms).
 */
export class VrmTelemetryCollector {
  private readonly enabled: boolean;
  private fps = 0;
  private jankFrames = 0;
  private totalFrames = 0;
  private geometries = 0;
  private textures = 0;
  private pelvisDriftCm = 0;
  private maxPelvisDriftCm = 0;
  private eyelidLoad = 0;
  private peakEyelidLoad = 0;
  private mandibleLoad = 0;
  private peakMandibleLoad = 0;
  private audioContextDeltaMs: number | null = null;
  private maxAbsAudioContextDeltaMs = 0;
  private springSubstepsLastFrame = 0;
  private metaVersion: '0' | '1' | null = null;
  private hasArkit = false;
  private hukeEnabled = false;
  private motionEngine: VrmMotionEngineKind = 'procedural_6l';
  private activeVrmaState: string | null = null;
  private activeVrmaClipId: string | null = null;

  constructor(enabled: boolean) {
    this.enabled = enabled;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  reset(): void {
    this.fps = 0;
    this.jankFrames = 0;
    this.totalFrames = 0;
    this.pelvisDriftCm = 0;
    this.maxPelvisDriftCm = 0;
    this.eyelidLoad = 0;
    this.peakEyelidLoad = 0;
    this.mandibleLoad = 0;
    this.peakMandibleLoad = 0;
    this.audioContextDeltaMs = null;
    this.maxAbsAudioContextDeltaMs = 0;
    this.springSubstepsLastFrame = 0;
  }

  setModelMeta(metaVersion: '0' | '1' | null, hasArkit: boolean, hukeEnabled: boolean): void {
    this.metaVersion = metaVersion;
    this.hasArkit = hasArkit;
    this.hukeEnabled = hukeEnabled;
  }

  recordFrame(params: {
    rawFrameMs: number;
    targetFps: number;
    geometries: number;
    textures: number;
    pelvisDriftCm: number;
    eyelidLoad: number;
    mandibleLoad: number;
    audioContextDeltaMs: number | null;
    springSubsteps: number;
    hukeEnabled: boolean;
    motionEngine?: VrmMotionEngineKind;
    activeVrmaState?: string | null;
    activeVrmaClipId?: string | null;
  }): void {
    if (!this.enabled) return;

    this.totalFrames += 1;
    if (params.rawFrameMs > 0.1 && Number.isFinite(params.rawFrameMs)) {
      const instantFps = Math.min(240, 1000 / params.rawFrameMs);
      this.fps = this.fps <= 0 ? instantFps : this.fps * 0.9 + instantFps * 0.1;
      if (params.targetFps >= 55 && params.rawFrameMs > 25) {
        this.jankFrames += 1;
      }
    }

    this.geometries = params.geometries;
    this.textures = params.textures;

    const drift = Number.isFinite(params.pelvisDriftCm) ? Math.max(0, params.pelvisDriftCm) : 0;
    this.pelvisDriftCm = drift;
    if (drift > this.maxPelvisDriftCm) this.maxPelvisDriftCm = drift;

    const eye = Number.isFinite(params.eyelidLoad) ? Math.max(0, params.eyelidLoad) : 0;
    this.eyelidLoad = eye;
    if (eye > this.peakEyelidLoad) this.peakEyelidLoad = eye;

    const jaw = Number.isFinite(params.mandibleLoad) ? Math.max(0, params.mandibleLoad) : 0;
    this.mandibleLoad = jaw;
    if (jaw > this.peakMandibleLoad) this.peakMandibleLoad = jaw;

    if (params.audioContextDeltaMs !== null && Number.isFinite(params.audioContextDeltaMs)) {
      this.audioContextDeltaMs = params.audioContextDeltaMs;
      const absDelta = Math.abs(params.audioContextDeltaMs);
      if (absDelta > this.maxAbsAudioContextDeltaMs) {
        this.maxAbsAudioContextDeltaMs = absDelta;
      }
    } else {
      this.audioContextDeltaMs = null;
    }

    this.springSubstepsLastFrame = params.springSubsteps;
    this.hukeEnabled = params.hukeEnabled;
    if (params.motionEngine) this.motionEngine = params.motionEngine;
    if (params.activeVrmaState !== undefined) this.activeVrmaState = params.activeVrmaState;
    if (params.activeVrmaClipId !== undefined) this.activeVrmaClipId = params.activeVrmaClipId;
  }

  getSnapshot(): VrmTelemetrySnapshot {
    return {
      enabled: this.enabled,
      fps: Math.round(this.fps * 10) / 10,
      jankFrames: this.jankFrames,
      totalFrames: this.totalFrames,
      jankRatio: this.totalFrames > 0 ? this.jankFrames / this.totalFrames : 0,
      memory: {
        geometries: this.geometries,
        textures: this.textures,
      },
      pelvisDriftCm: Math.round(this.pelvisDriftCm * 1000) / 1000,
      maxPelvisDriftCm: Math.round(this.maxPelvisDriftCm * 1000) / 1000,
      eyelidLoad: Math.round(this.eyelidLoad * 1000) / 1000,
      peakEyelidLoad: Math.round(this.peakEyelidLoad * 1000) / 1000,
      mandibleLoad: Math.round(this.mandibleLoad * 1000) / 1000,
      peakMandibleLoad: Math.round(this.peakMandibleLoad * 1000) / 1000,
      audioContextDeltaMs:
        this.audioContextDeltaMs !== null ? Math.round(this.audioContextDeltaMs * 100) / 100 : null,
      maxAbsAudioContextDeltaMs: Math.round(this.maxAbsAudioContextDeltaMs * 100) / 100,
      springSubstepsLastFrame: this.springSubstepsLastFrame,
      metaVersion: this.metaVersion,
      hasArkit: this.hasArkit,
      hukeEnabled: this.hukeEnabled,
      motionEngine: this.motionEngine,
      activeVrmaState: this.activeVrmaState,
      activeVrmaClipId: this.activeVrmaClipId,
    };
  }

  attachToWindow(): () => void {
    if (!this.enabled || typeof window === 'undefined') return () => {};
    const handle: VrmTelemetryHandle = {
      getSnapshot: () => this.getSnapshot(),
      reset: () => this.reset(),
    };
    window.__AMADEUS_VRM_TELEMETRY__ = handle;
    return () => {
      if (window.__AMADEUS_VRM_TELEMETRY__ === handle) {
        delete window.__AMADEUS_VRM_TELEMETRY__;
      }
    };
  }
}
