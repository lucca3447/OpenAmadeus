import type { CharacterPose, Emotion } from '../../types/amadeus';
import { normalizeEmotion } from '../spriteCatalog.ts';
import { SecondOrderDynamics } from './secondOrderDynamics.ts';
import {
  clamp01,
  clampRange,
  type ArkitBlendshapeName,
  type AvatarActivityState,
  type BackchannelAction,
  type BackchannelSignal,
  type BehaviorPostureState,
  type NichijouIdleAction,
  type TouchRapportTier,
  type TouchReaction,
  type TouchZone,
} from './types.ts';

const NICHIJOU_ACTIONS: readonly NichijouIdleAction[] = [
  'subtle_sigh',
  'head_tilt_curious',
  'hair_tuck_sway',
  'stretch_breathe',
  'glance_notes',
];

const BARGE_IN_DURATION_SEC = 0.45;
const NICHIJOU_IDLE_THRESHOLD_SEC = 12.0;
const TOUCH_COOLDOWN_SEC = 1.8;
const TOUCH_REACTION_DURATION_SEC = 1.4;
const BACKCHANNEL_NOD_DEFAULT_SEC = 0.42;
const BACKCHANNEL_NOD_MIN_SEC = 0.26;
const BACKCHANNEL_NOD_MAX_SEC = 0.65;
const BACKCHANNEL_ANTICIPATE_DEFAULT_SEC = 0.15;
const BACKCHANNEL_ANTICIPATE_MIN_SEC = 0.12;
const BACKCHANNEL_ANTICIPATE_MAX_SEC = 0.20;

/** Smooth 1D Simplex-style gradient noise in [-1, 1] with quintic interpolation (zero deps). */
export function gradientNoise1D(x: number, seed = 0): number {
  const xi = Math.floor(x);
  const xf = x - xi;
  const hashGrad = (n: number): number => {
    let h = Math.imul(n ^ seed, 374761393);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    h ^= h >>> 16;
    return (h & 1) === 0 ? 1 : -1;
  };
  const g0 = hashGrad(xi) * xf;
  const g1 = hashGrad(xi + 1) * (xf - 1);
  // Perlin/Simplex quintic fade 6t^5 - 15t^4 + 10t^3
  const u = xf * xf * xf * (xf * (xf * 6 - 15) + 10);
  // Scale by 2 so peak amplitude reaches ~[-1, 1]
  return clampRange((g0 + (g1 - g0) * u) * 2.0, -1, 1);
}

export function resolveTouchRapportTier(rapport: number, tsundereActive: boolean): TouchRapportTier {
  const r = clamp01(rapport);
  if (r < 0.3) return 'guarded';
  if (r <= 0.65 || tsundereActive) return 'tsundere';
  return 'warm';
}

interface ActiveTouchState {
  zone: TouchZone;
  tier: TouchRapportTier;
  elapsedSec: number;
  baseHeadYaw: number;
  baseHeadPitch: number;
  baseHeadRoll: number;
  baseDeltas: Partial<Record<ArkitBlendshapeName, number>>;
}

interface ActiveBackchannelState {
  action: BackchannelAction;
  elapsedSec: number;
  durationSec: number;
  intensity: number;
}

export interface PostureDirectorInput {
  emotion: Emotion;
  pose?: CharacterPose;
  arousal: number;
  rapport: number;
  tsundereActive: boolean;
  isSpeaking: boolean;
  isListening: boolean;
  isProcessing: boolean;
  isThinking: boolean;
  isToolRunning: boolean;
  voiceAmp: number;
  bargeInNonce?: number;
  backchannel?: BackchannelSignal | null;
}

export interface PostureDirectorOutput {
  state: AvatarActivityState;
  posture: BehaviorPostureState;
  headOffsetYawDeg: number;
  headOffsetPitchDeg: number;
  headOffsetRollDeg: number;
  touchReaction: TouchReaction | null;
  backchannelDeltas: Partial<Record<ArkitBlendshapeName, number>> | null;
}

/**
 * Layer 4: Posture, Breathing, Simplex micro-motion, Activity FSM, Nichijou idle routines,
 * and Rapport-scaled tactile reactions (inspired by Gatebox Kurisu & Amadeus-L).
 */
export class PostureAndIdleDirector {
  private timeSec = 0;
  private breathPhase = 0;
  private idleDurationSec = 0;
  private nichijouAction: NichijouIdleAction | null = null;
  private nichijouRemainingSec = 0;
  private nichijouCooldownSec = 0;
  private nichijouIndex = 0;

  private wasSpeaking = false;
  private lastBargeInNonce: number | undefined = undefined;
  private bargeInRemainingSec = 0;

  private activeTouch: ActiveTouchState | null = null;
  private touchCooldownRemainingSec = 0;
  private lastBackchannelNonce: number | undefined = undefined;
  private activeBackchannel: ActiveBackchannelState | null = null;
  private readonly noiseSeed: number;

  // Layer 2: Second-Order Dynamics for FPS-invariant posture/head settling
  private readonly spinePitchDyn = new SecondOrderDynamics(2.6, 0.9, 0);
  private readonly spineYawDyn = new SecondOrderDynamics(2.4, 0.9, 0);
  private readonly shoulderRollDyn = new SecondOrderDynamics(2.4, 0.9, 0);
  private readonly headYawDyn = new SecondOrderDynamics(2.8, 0.88, 0);
  private readonly headPitchDyn = new SecondOrderDynamics(3.0, 0.88, 0);
  private readonly headRollDyn = new SecondOrderDynamics(2.6, 0.9, 0);

  constructor(seed = 1048596) {
    this.noiseSeed = seed | 0;
  }

  reset(): void {
    this.timeSec = 0;
    this.breathPhase = 0;
    this.idleDurationSec = 0;
    this.nichijouAction = null;
    this.nichijouRemainingSec = 0;
    this.nichijouCooldownSec = 0;
    this.nichijouIndex = 0;
    this.wasSpeaking = false;
    this.lastBargeInNonce = undefined;
    this.bargeInRemainingSec = 0;
    this.activeTouch = null;
    this.touchCooldownRemainingSec = 0;
    this.lastBackchannelNonce = undefined;
    this.activeBackchannel = null;
    this.spinePitchDyn.reset(0);
    this.spineYawDyn.reset(0);
    this.shoulderRollDyn.reset(0);
    this.headYawDyn.reset(0);
    this.headPitchDyn.reset(0);
    this.headRollDyn.reset(0);
  }

  /**
   * Triggers a Rapport-scaled tactile reaction on a hit zone (2.5D/VRM/Live2D).
   * Returns false if suppressed by anti-spam cooldown.
   */
  triggerTouch(zone: TouchZone, rapport: number, tsundereActive: boolean): boolean {
    if (this.touchCooldownRemainingSec > 0) return false;

    const tier = resolveTouchRapportTier(rapport, tsundereActive);
    let baseHeadYaw = 0;
    let baseHeadPitch = 0;
    let baseHeadRoll = 0;
    let baseDeltas: Partial<Record<ArkitBlendshapeName, number>> = {};

    if (tier === 'guarded') {
      baseHeadYaw = zone === 'cheek' || zone === 'face' ? -9 : -5;
      baseHeadPitch = 4;
      baseHeadRoll = -4;
      baseDeltas = {
        browDownLeft: 0.52,
        browDownRight: 0.52,
        eyeSquintLeft: 0.34,
        eyeSquintRight: 0.34,
        mouthFrownLeft: 0.3,
        mouthFrownRight: 0.3,
      };
    } else if (tier === 'tsundere') {
      baseHeadYaw = zone === 'head' || zone === 'hair' ? 6 : -7;
      baseHeadPitch = zone === 'head' || zone === 'hair' ? -5 : 2;
      baseHeadRoll = 5;
      baseDeltas = {
        browInnerUp: 0.36,
        cheekSquintLeft: 0.35,
        cheekSquintRight: 0.35,
        mouthPucker: 0.28,
        mouthPressLeft: 0.22,
        mouthPressRight: 0.22,
      };
    } else {
      // warm tier (high rapport)
      baseHeadYaw = zone === 'cheek' ? 4 : 2;
      baseHeadPitch = zone === 'head' || zone === 'hair' ? -6 : -2;
      baseHeadRoll = zone === 'head' || zone === 'cheek' ? 7 : 4;
      baseDeltas = {
        mouthSmileLeft: 0.48,
        mouthSmileRight: 0.48,
        cheekSquintLeft: 0.38,
        cheekSquintRight: 0.38,
        eyeBlinkLeft: zone === 'head' || zone === 'hair' ? 0.55 : 0.2,
        eyeBlinkRight: zone === 'head' || zone === 'hair' ? 0.55 : 0.2,
      };
    }

    if (zone === 'hand' || zone === 'shoulder' || zone === 'body') {
      baseHeadYaw *= 0.65;
      baseHeadRoll *= 0.7;
    }

    this.activeTouch = {
      zone,
      tier,
      elapsedSec: 0,
      baseHeadYaw,
      baseHeadPitch,
      baseHeadRoll,
      baseDeltas,
    };
    this.touchCooldownRemainingSec = TOUCH_COOLDOWN_SEC;
    this.nichijouAction = null;
    this.nichijouRemainingSec = 0;
    return true;
  }

  step(input: PostureDirectorInput, rawDtSec: number): PostureDirectorOutput {
    const dt = clampRange(rawDtSec, 0, 0.05);
    this.timeSec += dt;

    // 1. Barge-in detection: explicit nonce bump OR abrupt speaking -> listening transition
    const nonceTriggered =
      input.bargeInNonce !== undefined &&
      this.lastBargeInNonce !== undefined &&
      input.bargeInNonce !== this.lastBargeInNonce;
    if (input.bargeInNonce !== undefined) {
      this.lastBargeInNonce = input.bargeInNonce;
    }
    const abruptTransition = this.wasSpeaking && !input.isSpeaking && input.isListening;
    if (nonceTriggered || abruptTransition) {
      this.bargeInRemainingSec = BARGE_IN_DURATION_SEC;
      this.activeBackchannel = null;
    }
    this.wasSpeaking = input.isSpeaking;

    if (this.bargeInRemainingSec > 0) {
      this.bargeInRemainingSec = Math.max(0, this.bargeInRemainingSec - dt);
    }

    // 1b. Visual backchannel cue detection (nod when complete=false; anticipate 120-180ms when complete=true)
    const bc = input.backchannel;
    if (bc && bc.nonce !== this.lastBackchannelNonce) {
      this.lastBackchannelNonce = bc.nonce;
      if (this.bargeInRemainingSec <= 0) {
        const intensity = clampRange(bc.intensity ?? 0.75, 0.2, 1.0);
        const rawSec = typeof bc.durationMs === 'number' && Number.isFinite(bc.durationMs) ? bc.durationMs / 1000 : NaN;
        const durationSec =
          bc.action === 'anticipate'
            ? clampRange(
                Number.isFinite(rawSec) ? rawSec : BACKCHANNEL_ANTICIPATE_DEFAULT_SEC,
                BACKCHANNEL_ANTICIPATE_MIN_SEC,
                BACKCHANNEL_ANTICIPATE_MAX_SEC,
              )
            : clampRange(
                Number.isFinite(rawSec) ? rawSec : BACKCHANNEL_NOD_DEFAULT_SEC,
                BACKCHANNEL_NOD_MIN_SEC,
                BACKCHANNEL_NOD_MAX_SEC,
              );
        this.activeBackchannel = {
          action: bc.action,
          elapsedSec: 0,
          durationSec,
          intensity,
        };
      }
    }

    // 2. Activity FSM
    let state: AvatarActivityState = 'idle';
    if (this.bargeInRemainingSec > 0) {
      state = 'barge_in';
    } else if (input.isSpeaking) {
      state = 'speaking';
    } else if (input.isThinking || input.isProcessing || input.isToolRunning) {
      state = 'thinking';
    } else if (input.isListening) {
      state = 'listening';
    }

    // 3. Layer 1: ALMA continuous-phase breathing (zero phase jumps; Kurisu A=+0.22 -> 0.315 Hz = 18.9 BPM)
    const canonical = normalizeEmotion(input.emotion);
    const isAgitated =
      canonical === 'blushing' ||
      canonical === 'annoyed' ||
      canonical === 'stern' ||
      canonical === 'worried' ||
      canonical === 'surprised' ||
      canonical === 'holding_back_tears';

    const arousalBoost = clampRange(input.arousal, -1, 1) * (0.04 / 0.22);
    const baseBreathHz = clampRange((isAgitated ? 0.345 : 0.275) + arousalBoost, 0.18, 0.48);
    const breathHz =
      state === 'speaking'
        ? Math.max(baseBreathHz, 0.40 + clamp01(input.voiceAmp) * 0.10)
        : state === 'barge_in'
          ? Math.max(baseBreathHz, 0.44)
          : baseBreathHz;
    const breathBpm = breathHz * 60;

    this.breathPhase = (this.breathPhase + dt * breathHz * Math.PI * 2) % (Math.PI * 2);
    const breath = Math.sin(this.breathPhase);

    // 4. Deterministic Simplex-style micro-motion for shoulders, spine, neck, and hair
    const nShoulder = gradientNoise1D(this.timeSec * 0.23, this.noiseSeed + 11);
    const nSpinePitch = gradientNoise1D(this.timeSec * 0.19 + 17.3, this.noiseSeed + 29);
    const nSpineYaw = gradientNoise1D(this.timeSec * 0.16 + 41.7, this.noiseSeed + 53);
    const nHair = gradientNoise1D(this.timeSec * 0.34 + 7.1, this.noiseSeed + 97);

    let shoulderRollDeg = nShoulder * 1.8 + breath * 0.45;
    let spinePitchDeg = nSpinePitch * 1.4 + breath * 0.85;
    let spineYawDeg = nSpineYaw * 2.1;
    let headOffsetYawDeg = nSpineYaw * 1.4;
    let headOffsetPitchDeg = breath * 0.7;
    let headOffsetRollDeg = nShoulder * 1.2;

    // State posture accents
    if (state === 'listening') {
      spinePitchDeg += 1.6;
      headOffsetRollDeg += 2.2;
    } else if (state === 'thinking') {
      spinePitchDeg -= 0.9;
      headOffsetPitchDeg -= 2.0;
      headOffsetRollDeg -= 2.8;
    } else if (state === 'speaking') {
      headOffsetPitchDeg += clamp01(input.voiceAmp) * 2.4;
    } else if (state === 'barge_in') {
      const k = this.bargeInRemainingSec / BARGE_IN_DURATION_SEC;
      spinePitchDeg -= 2.8 * k;
      headOffsetPitchDeg += 4.2 * k;
    }

    // 5. Nichijou idle routines (only during sustained idle; cancels immediately on activity)
    if (state === 'idle' && !this.activeTouch) {
      this.idleDurationSec += dt;
      if (this.nichijouAction) {
        this.nichijouRemainingSec -= dt;
        if (this.nichijouRemainingSec <= 0) {
          this.nichijouAction = null;
          this.nichijouCooldownSec = 6.5;
        }
      } else if (this.idleDurationSec >= NICHIJOU_IDLE_THRESHOLD_SEC) {
        if (this.nichijouCooldownSec > 0) {
          this.nichijouCooldownSec = Math.max(0, this.nichijouCooldownSec - dt);
        } else {
          this.nichijouAction = NICHIJOU_ACTIONS[this.nichijouIndex % NICHIJOU_ACTIONS.length];
          this.nichijouIndex += 1;
          this.nichijouRemainingSec = 2.6;
        }
      }
    } else {
      this.idleDurationSec = 0;
      this.nichijouAction = null;
      this.nichijouRemainingSec = 0;
    }

    if (this.nichijouAction === 'head_tilt_curious') {
      headOffsetRollDeg += 5.5;
    } else if (this.nichijouAction === 'subtle_sigh') {
      spinePitchDeg += 2.0;
      headOffsetPitchDeg -= 2.5;
    } else if (this.nichijouAction === 'hair_tuck_sway') {
      headOffsetYawDeg += 4.0;
      headOffsetRollDeg -= 3.5;
    } else if (this.nichijouAction === 'stretch_breathe') {
      spinePitchDeg -= 2.2;
      shoulderRollDeg += 2.2;
    } else if (this.nichijouAction === 'glance_notes') {
      headOffsetYawDeg -= 5.0;
      headOffsetPitchDeg -= 3.0;
    }

    // 6. Active tactile reaction decay envelope & cooldown
    if (this.touchCooldownRemainingSec > 0) {
      this.touchCooldownRemainingSec = Math.max(0, this.touchCooldownRemainingSec - dt);
    }

    let touchReaction: TouchReaction | null = null;
    if (this.activeTouch) {
      this.activeTouch.elapsedSec += dt;
      if (this.activeTouch.elapsedSec >= TOUCH_REACTION_DURATION_SEC) {
        this.activeTouch = null;
      } else {
        const norm = this.activeTouch.elapsedSec / TOUCH_REACTION_DURATION_SEC;
        // Fast attack (0..0.15), smooth ease-out decay (0.15..1)
        const env = norm < 0.15 ? norm / 0.15 : Math.pow(1 - (norm - 0.15) / 0.85, 1.6);
        const scaledDeltas: Partial<Record<ArkitBlendshapeName, number>> = {};
        for (const [k, v] of Object.entries(this.activeTouch.baseDeltas)) {
          if (typeof v === 'number') {
            scaledDeltas[k as ArkitBlendshapeName] = clamp01(v * env);
          }
        }
        touchReaction = {
          zone: this.activeTouch.zone,
          tier: this.activeTouch.tier,
          intensity: clamp01(env),
          headYawDeg: this.activeTouch.baseHeadYaw * env,
          headPitchDeg: this.activeTouch.baseHeadPitch * env,
          headRollDeg: this.activeTouch.baseHeadRoll * env,
          blendshapeDeltas: scaledDeltas,
        };
        headOffsetYawDeg += touchReaction.headYawDeg;
        headOffsetPitchDeg += touchReaction.headPitchDeg;
        headOffsetRollDeg += touchReaction.headRollDeg;
      }
    }

    // 6b. Voice-duplex visual backchannels (nod / 120-180ms anticipate pre-articulation)
    let backchannelDeltas: Partial<Record<ArkitBlendshapeName, number>> | null = null;
    let activeBackchannelAction: BackchannelAction | null = null;
    if (this.activeBackchannel) {
      this.activeBackchannel.elapsedSec += dt;
      const t = this.activeBackchannel.elapsedSec / this.activeBackchannel.durationSec;
      if (t >= 1.0 || state === 'barge_in') {
        this.activeBackchannel = null;
      } else {
        const env = Math.sin(clamp01(t) * Math.PI);
        const k = env * this.activeBackchannel.intensity;
        activeBackchannelAction = this.activeBackchannel.action;
        if (this.activeBackchannel.action === 'nod') {
          headOffsetPitchDeg += 4.8 * k;
          spinePitchDeg += 0.9 * k;
        } else {
          // Light pre-articulation breath lift (~120-180ms) before first TTS audio frame
          headOffsetPitchDeg -= 1.8 * k;
          spinePitchDeg -= 0.7 * k;
          backchannelDeltas = {
            jawOpen: clamp01(0.14 * k),
            mouthFunnel: clamp01(0.08 * k),
            browInnerUp: clamp01(0.14 * k),
          };
        }
      }
    }

    // 7. Pose suggestion (never overrides explicit non-default pose tag)
    let suggestedPose: CharacterPose = input.pose ?? 'default';
    if (suggestedPose === 'default') {
      if (state === 'thinking' || canonical === 'stern' || canonical === 'annoyed') {
        suggestedPose = 'crossed_arms';
      }
    }

    const hairSway = clampRange(
      nHair * (0.55 + clamp01(input.voiceAmp) * 0.35) +
        (this.nichijouAction === 'hair_tuck_sway' ? 0.35 : 0),
      -1,
      1,
    );

    const smoothShoulderRoll = this.shoulderRollDyn.step(dt, shoulderRollDeg);
    const smoothSpinePitch = this.spinePitchDyn.step(dt, spinePitchDeg);
    const smoothSpineYaw = this.spineYawDyn.step(dt, spineYawDeg);
    const smoothHeadYaw = this.headYawDyn.step(dt, headOffsetYawDeg);
    const smoothHeadPitch = this.headPitchDyn.step(dt, headOffsetPitchDeg);
    const smoothHeadRoll = this.headRollDyn.step(dt, headOffsetRollDeg);

    return {
      state,
      posture: {
        breath,
        breathHz,
        breathBpm,
        shoulderRollDeg: smoothShoulderRoll,
        spinePitchDeg: smoothSpinePitch,
        spineYawDeg: smoothSpineYaw,
        hairSway,
        suggestedPose,
        idleAction: this.nichijouAction,
        backchannelAction: activeBackchannelAction,
      },
      headOffsetYawDeg: smoothHeadYaw,
      headOffsetPitchDeg: smoothHeadPitch,
      headOffsetRollDeg: smoothHeadRoll,
      touchReaction,
      backchannelDeltas,
    };
  }
}
