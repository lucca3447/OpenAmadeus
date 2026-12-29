import type { Emotion } from '../../types/amadeus';
import { normalizeEmotion } from '../spriteCatalog.ts';
import { SecondOrderDynamics } from './secondOrderDynamics.ts';
import {
  clamp01,
  clampRange,
  type BehaviorEyesState,
  type BehaviorGazeState,
  type ExternalGazeTarget,
  type GazeAversionReason,
} from './types.ts';

export const SACCADE_MAX_DEG_SPEAKING = 27.5;
export const SACCADE_MAX_DEG_LISTENING = 22.7;
export const SACCADE_MAX_DEG_IDLE = 18.0;
export const VOR_THRESHOLD_DEG = 12.0;

/** Main-sequence saccade duration: 25 ms + 2.4 ms/deg. */
export function computeSaccadeDurationSec(amplitudeDeg: number): number {
  return (25 + 2.4 * Math.max(0, amplitudeDeg)) / 1000;
}

/** Deterministic Mulberry32 PRNG so 60 FPS behavioral tests are 100% reproducible. */
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface EyesAliveInput {
  emotion: Emotion;
  arousal: number;
  tsundereActive: boolean;
  isSpeaking: boolean;
  isListening: boolean;
  isThinking: boolean;
  isToolRunning: boolean;
  isVisionChecking: boolean;
  pointerX: number;
  pointerY: number;
  gazeTarget?: ExternalGazeTarget | null;
}

export interface EyesAliveOutput {
  gaze: BehaviorGazeState;
  eyes: BehaviorEyesState;
  /** Head follow contribution driven by wide gaze shifts (VOR coupling). */
  headGazeYawDeg: number;
  headGazePitchDeg: number;
}

/**
 * Layer 2: Ocular Physiology Controller.
 * Implements ballistic saccades, micro-fixations, lid saccades, head-eye VOR coupling,
 * Poisson blinks (8-21/min rest, 10.5-32.5/min speaking), and conversational gaze aversion.
 */
export class EyesAliveController {
  private rng: () => number;
  private timeSec = 0;

  // World-space desired gaze & ballistic saccade state
  private currentWorldYaw = 0;
  private currentWorldPitch = 0;
  private saccadeStartYaw = 0;
  private saccadeStartPitch = 0;
  private saccadeTargetYaw = 0;
  private saccadeTargetPitch = 0;
  private saccadeElapsed = 0;
  private saccadeDuration = 0;
  private isSaccading = false;
  private nextSaccadeTimer = 1.1;

  // Head catch-up angles for VOR counter-rotation on wide shifts (> 12 deg), driven by Layer 2 dynamics
  private headYawDeg = 0;
  private headPitchDeg = 0;
  private readonly headYawDyn = new SecondOrderDynamics(2.2, 0.88, 0);
  private readonly headPitchDyn = new SecondOrderDynamics(2.2, 0.88, 0);

  // Poisson blink state
  private nextBlinkTimer = 2.6;
  private blinkPhase: 'open' | 'closing' | 'opening' | 'double_gap' = 'open';
  private blinkProgress = 0;
  private pendingDoubleBlink = false;
  private blinkCount = 0;

  // Smoothed Canal B gaze target so 1-2 Hz telemetry never jumps between frames
  private smoothExtGazeX = 0;
  private smoothExtGazeY = 0;

  // Persistent aversion direction + Andrist temporal eye-contact gaze aversion (3-5 s)
  private lastAversionReason: GazeAversionReason = 'none';
  private aversionYawSign = 1;
  private eyeContactSec = 0;
  private nextAndristAversionSec = 3.8;
  private andristGlanceRemainingSec = 0;

  constructor(seed = 1048596) {
    this.rng = createSeededRng(seed);
    this.nextAndristAversionSec = 3.0 + this.rng() * 2.0;
  }

  reset(seed = 1048596): void {
    this.rng = createSeededRng(seed);
    this.timeSec = 0;
    this.currentWorldYaw = 0;
    this.currentWorldPitch = 0;
    this.saccadeStartYaw = 0;
    this.saccadeStartPitch = 0;
    this.saccadeTargetYaw = 0;
    this.saccadeTargetPitch = 0;
    this.saccadeElapsed = 0;
    this.saccadeDuration = 0;
    this.isSaccading = false;
    this.nextSaccadeTimer = 1.1;
    this.headYawDeg = 0;
    this.headPitchDeg = 0;
    this.headYawDyn.reset(0);
    this.headPitchDyn.reset(0);
    this.nextBlinkTimer = 2.6;
    this.blinkPhase = 'open';
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;
    this.blinkCount = 0;
    this.lastAversionReason = 'none';
    this.aversionYawSign = 1;
    this.smoothExtGazeX = 0;
    this.smoothExtGazeY = 0;
    this.eyeContactSec = 0;
    this.nextAndristAversionSec = 3.0 + this.rng() * 2.0;
    this.andristGlanceRemainingSec = 0;
  }

  /** Cancels any in-progress spontaneous blink immediately (used on wink onset). */
  resetBlink(nextIntervalSec?: number): void {
    this.blinkPhase = 'open';
    this.blinkProgress = 0;
    this.pendingDoubleBlink = false;
    if (nextIntervalSec !== undefined && Number.isFinite(nextIntervalSec)) {
      this.nextBlinkTimer = clampRange(nextIntervalSec, 0.7, 9.5);
    }
  }

  getBlinkCount(): number {
    return this.blinkCount;
  }

  private samplePoissonIntervalSec(ratePerMin: number): number {
    const lambdaPerSec = Math.max(1e-3, ratePerMin / 60);
    const u = Math.max(1e-4, 1 - this.rng());
    return clampRange(-Math.log(u) / lambdaPerSec, 0.7, 9.5);
  }

  private triggerSaccade(targetYaw: number, targetPitch: number, maxDeg: number): void {
    const clampedYaw = clampRange(targetYaw, -maxDeg, maxDeg);
    const clampedPitch = clampRange(targetPitch, -maxDeg * 0.65, maxDeg * 0.65);
    const dist = Math.hypot(clampedYaw - this.currentWorldYaw, clampedPitch - this.currentWorldPitch);
    if (dist < 0.35) return;

    this.saccadeStartYaw = this.currentWorldYaw;
    this.saccadeStartPitch = this.currentWorldPitch;
    this.saccadeTargetYaw = clampedYaw;
    this.saccadeTargetPitch = clampedPitch;
    this.saccadeElapsed = 0;
    this.saccadeDuration = computeSaccadeDurationSec(dist);
    this.isSaccading = true;
  }

  step(input: EyesAliveInput, rawDtSec: number): EyesAliveOutput {
    const dt = clampRange(rawDtSec, 0, 0.05);
    this.timeSec += dt;

    const canonical = normalizeEmotion(input.emotion);
    const maxDeg = input.isSpeaking
      ? SACCADE_MAX_DEG_SPEAKING
      : input.isListening
        ? SACCADE_MAX_DEG_LISTENING
        : SACCADE_MAX_DEG_IDLE;

    // Smooth any active Canal B external gaze target inside 60 FPS loop (zero allocation, zero jump)
    const ext = input.gazeTarget;
    const extConf = ext && Number.isFinite(ext.confidence) ? clamp01(ext.confidence) : 0;
    if (extConf > 0.05 && ext) {
      const gazeAlpha = 1 - Math.exp(-dt * 5.0);
      this.smoothExtGazeX += (clampRange(ext.x, -1, 1) - this.smoothExtGazeX) * gazeAlpha;
      this.smoothExtGazeY += (clampRange(ext.y, -1, 1) - this.smoothExtGazeY) * gazeAlpha;
    }

    // 1. Determine conversational & Andrist temporal (3-5 s) gaze aversion reason
    let aversionReason: GazeAversionReason = 'none';
    if (input.isVisionChecking) {
      aversionReason = 'vision_check';
    } else if (input.isThinking) {
      aversionReason = 'thinking';
    } else if (input.isToolRunning) {
      aversionReason = 'tool_running';
    } else if (input.tsundereActive || canonical === 'blushing') {
      aversionReason = 'tsundere';
    } else if (this.andristGlanceRemainingSec > 0) {
      this.andristGlanceRemainingSec = Math.max(0, this.andristGlanceRemainingSec - dt);
      if (this.andristGlanceRemainingSec > 0) {
        aversionReason = 'idle_glance';
      } else {
        this.eyeContactSec = 0;
        this.nextAndristAversionSec = 3.0 + this.rng() * 2.0;
      }
    } else {
      this.eyeContactSec += dt;
      if (this.eyeContactSec >= this.nextAndristAversionSec) {
        aversionReason = 'idle_glance';
        this.andristGlanceRemainingSec = 0.65 + this.rng() * 0.45;
        this.eyeContactSec = 0;
      }
    }

    if (aversionReason !== 'none' && aversionReason !== 'idle_glance') {
      this.eyeContactSec = 0;
      this.andristGlanceRemainingSec = 0;
    }

    if (aversionReason !== this.lastAversionReason) {
      if (aversionReason !== 'none') {
        this.aversionYawSign =
          aversionReason === 'idle_glance' && extConf > 0.5 && Math.abs(this.smoothExtGazeX) > 0.15
            ? Math.sign(this.smoothExtGazeX)
            : this.rng() < 0.5
              ? -1
              : 1;
      }
      this.lastAversionReason = aversionReason;
      this.nextSaccadeTimer = 0; // React promptly to conversational cue shifts
    }

    // 2. Schedule next ballistic saccade
    this.nextSaccadeTimer -= dt;
    if (this.nextSaccadingReady(this.nextSaccadeTimer)) {
      const baseX = extConf > 0.05 ? this.smoothExtGazeX * extConf + input.pointerX * (1 - extConf) : input.pointerX;
      const baseY = extConf > 0.05 ? this.smoothExtGazeY * extConf + input.pointerY * (1 - extConf) : input.pointerY;
      const ptrYaw = clampRange(baseX, -1, 1) * (maxDeg * 0.55);
      const ptrPitch = clampRange(-baseY, -1, 1) * (maxDeg * 0.35);

      let desiredYaw = ptrYaw;
      let desiredPitch = ptrPitch;

      if (aversionReason === 'thinking') {
        desiredYaw = this.aversionYawSign * (13 + this.rng() * 7);
        desiredPitch = 7 + this.rng() * 5;
        this.nextSaccadeTimer = 1.4 + this.rng() * 1.6;
      } else if (aversionReason === 'tool_running') {
        desiredYaw = this.aversionYawSign * (11 + this.rng() * 6);
        desiredPitch = -5 - this.rng() * 4;
        this.nextSaccadeTimer = 1.2 + this.rng() * 1.4;
      } else if (aversionReason === 'tsundere') {
        desiredYaw = this.aversionYawSign * (14 + this.rng() * 6);
        desiredPitch = -2 + this.rng() * 4;
        this.nextSaccadeTimer = 1.0 + this.rng() * 1.3;
      } else if (aversionReason === 'vision_check') {
        desiredYaw = this.aversionYawSign * (16 + this.rng() * 5);
        desiredPitch = -4 + this.rng() * 3;
        this.nextSaccadeTimer = 1.1 + this.rng() * 1.1;
      } else if (aversionReason === 'idle_glance') {
        // Andrist natural gaze break (subtle brief glance away before returning to eye contact)
        desiredYaw = ptrYaw + this.aversionYawSign * (8.5 + this.rng() * 5.0);
        desiredPitch = ptrPitch + (this.rng() * 2 - 1) * 4.0;
        this.nextSaccadeTimer = Math.max(0.55, this.andristGlanceRemainingSec);
      } else {
        // Conversational eye contact with subtle saccadic exploration
        const jitterSpan = input.isSpeaking ? 7.5 : input.isListening ? 4.5 : 10.5;
        desiredYaw = ptrYaw + (this.rng() * 2 - 1) * jitterSpan;
        desiredPitch = ptrPitch + (this.rng() * 2 - 1) * (jitterSpan * 0.45);
        this.nextSaccadeTimer = input.isSpeaking
          ? 0.75 + this.rng() * 1.45
          : 1.2 + this.rng() * 2.2;
      }

      this.triggerSaccade(desiredYaw, desiredPitch, maxDeg);
    }

    // 3. Advance ballistic saccade with ease-out cubic profile
    if (this.isSaccading) {
      this.saccadeElapsed += dt;
      const t = this.saccadeDuration > 1e-4 ? clamp01(this.saccadeElapsed / this.saccadeDuration) : 1;
      const eased = 1 - Math.pow(1 - t, 3);
      this.currentWorldYaw = this.saccadeStartYaw + (this.saccadeTargetYaw - this.saccadeStartYaw) * eased;
      this.currentWorldPitch =
        this.saccadeStartPitch + (this.saccadeTargetPitch - this.saccadeStartPitch) * eased;
      if (t >= 1) {
        this.isSaccading = false;
      }
    }

    // 4. Micro-fixations (fine physiological tremor + slow drift)
    const microYaw = Math.sin(this.timeSec * 3.1) * 0.35 + Math.sin(this.timeSec * 7.3) * 0.18;
    const microPitch = Math.cos(this.timeSec * 2.7) * 0.25 + Math.sin(this.timeSec * 6.1) * 0.12;
    const worldYaw = clampRange(this.currentWorldYaw + microYaw, -maxDeg, maxDeg);
    const worldPitch = clampRange(this.currentWorldPitch + microPitch, -maxDeg * 0.65, maxDeg * 0.65);

    // 5. Head-Eye VOR Coupling via Layer 2 SecondOrderDynamics (FPS-invariant)
    const gazeMag = Math.hypot(worldYaw, worldPitch);
    const targetHeadYaw =
      gazeMag > VOR_THRESHOLD_DEG ? (worldYaw - Math.sign(worldYaw) * 6) * 0.65 : worldYaw * 0.22;
    const targetHeadPitch =
      gazeMag > VOR_THRESHOLD_DEG ? worldPitch * 0.55 : worldPitch * 0.18;

    this.headYawDeg = this.headYawDyn.step(dt, targetHeadYaw);
    this.headPitchDeg = this.headPitchDyn.step(dt, targetHeadPitch);

    // Eye-in-head angle = world gaze minus head angle (VOR counter-rotation)
    const eyeYawDeg = clampRange(worldYaw - this.headYawDeg, -maxDeg, maxDeg);
    const eyePitchDeg = clampRange(worldPitch - this.headPitchDeg, -maxDeg * 0.65, maxDeg * 0.65);

    // 6. Poisson Blinking proportional to Arousal (17.5-23.0/min in conversational arousal; higher when speaking)
    const arousal01 = clamp01((input.arousal + 1) * 0.5);
    const blinkRatePerMin = input.isSpeaking
      ? 18.0 + arousal01 * 9.0
      : 15.0 + arousal01 * 8.0;

    const isWinking = canonical === 'wink';
    if (isWinking) {
      this.resetBlink(this.samplePoissonIntervalSec(blinkRatePerMin));
    }

    let blinkScalar = 0;
    if (this.blinkPhase === 'open') {
      this.nextBlinkTimer -= dt;
      if (this.nextBlinkTimer <= 0) {
        if (canonical !== 'eyes_closed' && !isWinking) {
          this.blinkPhase = 'closing';
          this.blinkProgress = 0;
          this.pendingDoubleBlink = this.rng() < 0.2;
          this.blinkCount += 1;
        }
        this.nextBlinkTimer = this.samplePoissonIntervalSec(blinkRatePerMin);
      }
    } else if (this.blinkPhase === 'closing') {
      this.blinkProgress += dt / 0.065;
      blinkScalar = clamp01(this.blinkProgress);
      if (this.blinkProgress >= 1) {
        this.blinkPhase = 'opening';
        this.blinkProgress = 0;
      }
    } else if (this.blinkPhase === 'opening') {
      this.blinkProgress += dt / 0.095;
      blinkScalar = clamp01(1 - this.blinkProgress);
      if (this.blinkProgress >= 1) {
        if (this.pendingDoubleBlink) {
          this.pendingDoubleBlink = false;
          this.blinkPhase = 'double_gap';
          this.blinkProgress = 0;
        } else {
          this.blinkPhase = 'open';
          this.blinkProgress = 0;
        }
      }
    } else if (this.blinkPhase === 'double_gap') {
      this.blinkProgress += dt / 0.09;
      if (this.blinkProgress >= 1) {
        this.blinkPhase = 'closing';
        this.blinkProgress = 0;
        this.blinkCount += 1;
      }
    }

    const lidSaccade = clampRange(-eyePitchDeg / 22.0, -0.35, 0.35);
    const lidDroop = clampRange(-eyePitchDeg / 26.0, 0, 0.28);
    const blinkLeft = canonical === 'eyes_closed' ? 1 : isWinking ? 0 : blinkScalar;
    const blinkRight = canonical === 'eyes_closed' ? 1 : isWinking ? 0.95 : blinkScalar;

    return {
      gaze: {
        yawDeg: eyeYawDeg,
        pitchDeg: eyePitchDeg,
        normX: clampRange(eyeYawDeg / maxDeg, -1, 1),
        normY: clampRange(eyePitchDeg / (maxDeg * 0.65), -1, 1),
        isSaccading: this.isSaccading,
        isAverted: aversionReason !== 'none',
        aversionReason,
      },
      eyes: {
        blinkLeft,
        blinkRight,
        isBlinking: !isWinking && blinkScalar > 0.5,
        lidSaccade,
        lidDroop,
        isWinking,
      },
      headGazeYawDeg: this.headYawDeg,
      headGazePitchDeg: this.headPitchDeg,
    };
  }

  private nextSaccadingReady(timer: number): boolean {
    return timer <= 0 && !this.isSaccading;
  }
}
