import * as THREE from 'three';
import type { CharacterPose } from '../../types/amadeus';
import type { QuatXYZW } from './openAniRetargeter.ts';
import {
  LIVING_BODY_DYNAMICS_PRESETS,
  SecondOrderDynamics,
  SecondOrderVec3,
} from './secondOrderDynamics.ts';
import {
  clamp01,
  clampRange,
  type AvatarActivityState,
  type BackchannelSignal,
  type BehaviorAffectSignal,
  type BehaviorHeadState,
  type SpeechToFaceFrame,
} from './types.ts';
import type { ArmSide } from './vrmArmIk.ts';
import { projectOutsideTorsoCapsule, type VrmAutoRigMetrics } from './vrmAutoRigMetrics.ts';
import {
  buildStanceTargetSpec,
  createEvaluatedBodyStance,
  createStanceTargetSpec,
  evaluateBodyStanceFromSpec,
  PROCEDURAL_VRM_BONE_NAMES,
  type BodyStanceId,
  type EvaluatedBodyStance,
  type HandShapeId,
  type StanceTargetSpec,
} from './vrmBodyStances.ts';
import {
  getVrmAxisSign,
  type BoneEulerTuple,
  type ProceduralVrmBoneName,
  type VrmMetaSpecVersion,
} from './vrmPoseHelper.ts';
import type { Vec3Like } from './vrmRaycastZones.ts';

export type MotionProfileLevel = 'low' | 'medium' | 'high';

export type BeatGestureArchetype =
  | 'open_present'
  | 'pinch_point'
  | 'soft_arc'
  | 'gentle_point_accent';

export interface NeuralBodyOverlayInput {
  faceOnly: boolean;
  blendWeight: number;
  boneQuaternions?: Partial<Record<ProceduralVrmBoneName, QuatXYZW>>;
  /** Optional future neural IK hand targets routed through the torso capsule + SecondOrderVec3. */
  handTargetHints?: { left?: Vec3Like | null; right?: Vec3Like | null };
}

export interface LivingBodyStepInput {
  metrics: VrmAutoRigMetrics;
  metaVersion?: VrmMetaSpecVersion | string | null;
  activityState: AvatarActivityState;
  pose?: CharacterPose;
  affect?: BehaviorAffectSignal | null;
  breathSignal?: number;
  voiceAmp?: number;
  speechFrame?: SpeechToFaceFrame | null;
  headTargetDeg?: BehaviorHeadState;
  spinePitchDeg?: number;
  spineYawDeg?: number;
  backchannel?: BackchannelSignal | null;
  /** Optional user mic amplitude during listening for pause-triggered backchannel micro-nods. */
  userVoiceAmp?: number;
  motionProfile?: MotionProfileLevel;
  bargeInNonce?: number;
  neuralOverlay?: NeuralBodyOverlayInput | null;
}

export interface LivingBodyFrame {
  stance: EvaluatedBodyStance;
  activeStanceId: BodyStanceId;
  stanceMirrored: boolean;
  beatActive: boolean;
  beatDominantSide: ArmSide;
  beatArchetype: BeatGestureArchetype | null;
  beatEnvelope: number;
  pauseDurationSec: number;
  isPausedRelaxing: boolean;
  backchannelNodActive: boolean;
  headDelta: BoneEulerTuple;
  neckDelta: BoneEulerTuple;
  thinkingGazeOffset: { normX: number; normY: number };
  clavicleCouplingSmoothed: number;
}

const DEG2RAD = Math.PI / 180;
const STANCE_HOLD_MIN_SEC = 10.0;
const STANCE_HOLD_MAX_SEC = 22.0;
const STATE_DEBOUNCE_SEC = 0.65;
const MIN_SWITCH_COOLDOWN_SEC = 1.4;
const URGENT_DEBOUNCE_SEC = 0.2;
const PAUSE_RELAX_SEC = 0.3;
const BEAT_MIN_DURATION_SEC = 0.6;
const BEAT_MAX_DURATION_SEC = 1.2;
const BEAT_MIN_COOLDOWN_SEC = 0.55;
const BEAT_MAX_COOLDOWN_SEC = 1.15;

const PROFILE_AMPLITUDE_SCALE: Record<MotionProfileLevel, number> = {
  low: 0.65,
  medium: 1.0,
  high: 1.25,
};

const PROFILE_DWELL_SCALE: Record<MotionProfileLevel, number> = {
  low: 1.2,
  medium: 1.0,
  high: 0.85,
};

const ASYMMETRIC_STANCES = new Set<BodyStanceId>([
  'relaxed_left_weight',
  'relaxed_right_weight',
  'hand_on_hip',
  'thinking_chin',
]);

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(1e-5, edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function copyVec3(dst: Vec3Like, src: Vec3Like): void {
  dst.x = src.x;
  dst.y = src.y;
  dst.z = src.z;
}

function copyEuler(dst: BoneEulerTuple, src: BoneEulerTuple): void {
  dst.x = src.x;
  dst.y = src.y;
  dst.z = src.z;
}

interface PoolSelection {
  readonly key: string;
  readonly pool: readonly BodyStanceId[];
  readonly urgent: boolean;
}

const POOL_CROSSED: PoolSelection = { key: 'pose_crossed', pool: ['crossed_arms'], urgent: true };
const POOL_BARGE_IN: PoolSelection = { key: 'barge_in', pool: ['attentive_lean'], urgent: true };
const POOL_THINKING: PoolSelection = { key: 'thinking', pool: ['thinking_chin', 'crossed_arms', 'hand_on_hip'], urgent: false };
const POOL_LISTENING: PoolSelection = {
  key: 'listening',
  pool: ['attentive_lean', 'hands_clasped_front', 'relaxed_left_weight', 'relaxed_right_weight'],
  urgent: false,
};
const POOL_SPEAKING: PoolSelection = {
  key: 'speaking',
  pool: ['energetic_open', 'attentive_lean', 'hands_clasped_front', 'relaxed_left_weight'],
  urgent: false,
};
const POOL_IDLE_GUARDED: PoolSelection = {
  key: 'idle_guarded',
  pool: ['hand_on_hip', 'crossed_arms', 'relaxed_right_weight', 'relaxed_left_weight'],
  urgent: false,
};
const POOL_IDLE_UPBEAT: PoolSelection = {
  key: 'idle_upbeat',
  pool: ['energetic_open', 'hand_on_hip', 'relaxed_left_weight', 'relaxed_right_weight'],
  urgent: false,
};
const POOL_IDLE_CALM: PoolSelection = {
  key: 'idle_calm',
  pool: ['relaxed_left_weight', 'relaxed_right_weight', 'hands_clasped_front', 'hand_on_hip'],
  urgent: false,
};

function resolvePool(
  pose: CharacterPose,
  activityState: AvatarActivityState,
  affect: BehaviorAffectSignal | null | undefined,
): PoolSelection {
  if (pose === 'crossed_arms') return POOL_CROSSED;
  if (activityState === 'barge_in') return POOL_BARGE_IN;
  if (activityState === 'thinking') return POOL_THINKING;
  if (activityState === 'listening') return POOL_LISTENING;
  if (activityState === 'speaking') return POOL_SPEAKING;
  if (affect?.tsundereActive || (affect && affect.dominance > 0.35)) return POOL_IDLE_GUARDED;
  if (affect && affect.pleasure > 0.35 && affect.arousal > 0.15) return POOL_IDLE_UPBEAT;
  return POOL_IDLE_CALM;
}

// Module-scoped scratch objects for zero-GC neural overlay slerp.
const _qOverlayA = new THREE.Quaternion();
const _qOverlayB = new THREE.Quaternion();
const _neuralHintScratch: Vec3Like = { x: 0, y: 0, z: 0 };

/**
 * Living 3D Body Engine (0 GB neural VRAM, pure TypeScript):
 * - Organic macro-stance switching (10-22 s, ALMA PAD + L/R auto-mirror + rigid debounce)
 * - Prosody-driven asymmetric beat gestures (onset detection, 0.6-1.2 s impulse, >300 ms pause relax)
 * - Listening backchannel micro-nods & thinking gaze drift
 * - Staggered SecondOrderDynamics chain (head -> neck -> clavicle -> armIK -> torso -> wrists)
 * - POST-dynamics elliptical anti-clipping (overshoot never penetrates torso/coat or head)
 * - Clean extension point for non-faceOnly MotionBroker neural body streaming
 */
export class VrmLivingBodyEngine {
  private rng: () => number;
  private warmStarted = false;
  private timeSec = 0;

  // Macro-stance FSM state
  private activePoolKey = 'idle_calm';
  private activeStanceId: BodyStanceId = 'relaxed_left_weight';
  private activeMirrored = false;
  private dwellSec = 0;
  private targetHoldSec = 14.0;
  private timeSinceLastSwitchSec = 10.0;
  private pendingPoolKey: string | null = null;
  private pendingHoldSec = 0;

  // Prosody-driven beat gesture state
  private fastEnv = 0;
  private slowEnv = 0;
  private pauseDurationSec = 0;
  private beatRelaxGain = 1;
  private beatActive = false;
  private beatElapsedSec = 0;
  private beatDurationSec = 0.85;
  private beatCooldownSec = 0;
  private timeSinceLastBeatSec = 2.0;
  private beatCount = 0;
  private beatDominantSide: ArmSide = 'right';
  private beatArchetype: BeatGestureArchetype | null = null;

  // Listening backchannel micro-nod state
  private lastBackchannelNonce = -1;
  private lastBargeInNonce = 0;
  private nodActive = false;
  private nodElapsedSec = 0;
  private nodDurationSec = 0.42;
  private nodCooldownSec = 0;
  private prevUserAmp = 0;
  private listeningSilentSec = 0;
  private nextListenNodSec = 4.5;
  private thinkingSign = 1;
  private wasThinking = false;

  // Dev-only visual calibration override state (never active unless debug methods are called)
  private debugStanceId: BodyStanceId | null = null;
  private debugMirrored: boolean | null = null;
  private debugHoldBeat = false;

  // Staggered hierarchical SecondOrderDynamics chain
  private readonly headDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.head.f,
    LIVING_BODY_DYNAMICS_PRESETS.head.z,
    LIVING_BODY_DYNAMICS_PRESETS.head.r,
  );
  private readonly neckDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.neck.f,
    LIVING_BODY_DYNAMICS_PRESETS.neck.z,
    LIVING_BODY_DYNAMICS_PRESETS.neck.r,
  );
  private readonly hipsDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.torso.f,
    LIVING_BODY_DYNAMICS_PRESETS.torso.z,
    LIVING_BODY_DYNAMICS_PRESETS.torso.r,
  );
  private readonly spineDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.torso.f,
    LIVING_BODY_DYNAMICS_PRESETS.torso.z,
    LIVING_BODY_DYNAMICS_PRESETS.torso.r,
  );
  private readonly chestDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.torso.f,
    LIVING_BODY_DYNAMICS_PRESETS.torso.z,
    LIVING_BODY_DYNAMICS_PRESETS.torso.r,
  );
  private readonly leftHandDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.f,
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.z,
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.r,
  );
  private readonly rightHandDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.f,
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.z,
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.r,
  );
  private readonly leftPoleDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.f,
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.z,
    0,
  );
  private readonly rightPoleDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.f,
    LIVING_BODY_DYNAMICS_PRESETS.armTarget.z,
    0,
  );
  private readonly leftWristDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.wrist.f,
    LIVING_BODY_DYNAMICS_PRESETS.wrist.z,
    LIVING_BODY_DYNAMICS_PRESETS.wrist.r,
  );
  private readonly rightWristDyn = new SecondOrderVec3(
    LIVING_BODY_DYNAMICS_PRESETS.wrist.f,
    LIVING_BODY_DYNAMICS_PRESETS.wrist.z,
    LIVING_BODY_DYNAMICS_PRESETS.wrist.r,
  );
  private readonly clavicleCouplingDyn = new SecondOrderDynamics(
    LIVING_BODY_DYNAMICS_PRESETS.clavicle.f,
    LIVING_BODY_DYNAMICS_PRESETS.clavicle.z,
    LIVING_BODY_DYNAMICS_PRESETS.clavicle.r,
    0.25,
  );
  private readonly thinkingGazeXDyn = new SecondOrderDynamics(1.8, 0.95, 0, 0);
  private readonly thinkingGazeYDyn = new SecondOrderDynamics(1.8, 0.95, 0, 0);

  // Pre-allocated zero-GC buffers
  private readonly rawSpec: StanceTargetSpec = createStanceTargetSpec();
  private readonly smoothedSpec: StanceTargetSpec = createStanceTargetSpec();
  private readonly specOpts = { mirrored: false, breathSignal: 0, voiceAmp: 0, timeSec: 0 };
  private readonly evalOpts: { metaVersion: VrmMetaSpecVersion | string; mirrored: boolean } = {
    metaVersion: '1',
    mirrored: false,
  };
  private readonly headDegTarget: Vec3Like = { x: 0, y: 0, z: 0 };
  private readonly neckDegTarget: Vec3Like = { x: 0, y: 0, z: 0 };
  private readonly headDegSmoothed: Vec3Like = { x: 0, y: 0, z: 0 };
  private readonly neckDegSmoothed: Vec3Like = { x: 0, y: 0, z: 0 };

  private readonly output: LivingBodyFrame = {
    stance: createEvaluatedBodyStance(),
    activeStanceId: 'relaxed_left_weight',
    stanceMirrored: false,
    beatActive: false,
    beatDominantSide: 'right',
    beatArchetype: null,
    beatEnvelope: 0,
    pauseDurationSec: 0,
    isPausedRelaxing: false,
    backchannelNodActive: false,
    headDelta: { x: 0, y: 0, z: 0 },
    neckDelta: { x: 0, y: 0, z: 0 },
    thinkingGazeOffset: { normX: 0, normY: 0 },
    clavicleCouplingSmoothed: 0.25,
  };

  constructor(seed = 1048596) {
    this.rng = createSeededRng(seed);
    this.targetHoldSec = this.sampleHoldDuration('medium');
  }

  private sampleHoldDuration(profile: MotionProfileLevel): number {
    const base = STANCE_HOLD_MIN_SEC + this.rng() * (STANCE_HOLD_MAX_SEC - STANCE_HOLD_MIN_SEC);
    return clampRange(base * PROFILE_DWELL_SCALE[profile], 8.5, 26.0);
  }

  private applyPickedFromPool(
    pool: readonly BodyStanceId[],
    avoidStance: BodyStanceId,
    avoidMirrored: boolean,
  ): void {
    let eligible = 0;
    if (pool.length > 1) {
      for (let i = 0; i < pool.length; i++) {
        if (pool[i] !== avoidStance) eligible += 1;
      }
    }
    let chosen: BodyStanceId = pool[0];
    if (eligible > 0) {
      let targetIdx = Math.floor(this.rng() * eligible) % eligible;
      for (let i = 0; i < pool.length; i++) {
        if (pool[i] === avoidStance) continue;
        if (targetIdx === 0) {
          chosen = pool[i];
          break;
        }
        targetIdx -= 1;
      }
    } else if (pool.length > 1) {
      chosen = pool[Math.floor(this.rng() * pool.length) % pool.length];
    }
    let mirrored = false;
    if (ASYMMETRIC_STANCES.has(chosen)) {
      mirrored = this.rng() < 0.35;
      if (chosen === avoidStance && mirrored === avoidMirrored) {
        mirrored = !avoidMirrored;
      }
    }
    this.activeStanceId = chosen;
    this.activeMirrored = mirrored;
  }

  reset(seed = 1048596): void {
    this.rng = createSeededRng(seed);
    this.warmStarted = false;
    this.timeSec = 0;
    this.activePoolKey = 'idle_calm';
    this.activeStanceId = 'relaxed_left_weight';
    this.activeMirrored = false;
    this.dwellSec = 0;
    this.targetHoldSec = this.sampleHoldDuration('medium');
    this.timeSinceLastSwitchSec = 10.0;
    this.pendingPoolKey = null;
    this.pendingHoldSec = 0;
    this.fastEnv = 0;
    this.slowEnv = 0;
    this.pauseDurationSec = 0;
    this.beatRelaxGain = 1;
    this.beatActive = false;
    this.beatElapsedSec = 0;
    this.beatDurationSec = 0.85;
    this.beatCooldownSec = 0;
    this.timeSinceLastBeatSec = 2.0;
    this.beatCount = 0;
    this.beatDominantSide = 'right';
    this.beatArchetype = null;
    this.lastBackchannelNonce = -1;
    this.lastBargeInNonce = 0;
    this.nodActive = false;
    this.nodElapsedSec = 0;
    this.nodCooldownSec = 0;
    this.prevUserAmp = 0;
    this.listeningSilentSec = 0;
    this.nextListenNodSec = 4.5;
    this.thinkingSign = 1;
    this.wasThinking = false;
    this.debugStanceId = null;
    this.debugMirrored = null;
    this.debugHoldBeat = false;
    this.headDyn.reset();
    this.neckDyn.reset();
    this.hipsDyn.reset();
    this.spineDyn.reset();
    this.chestDyn.reset();
    this.leftHandDyn.reset();
    this.rightHandDyn.reset();
    this.leftPoleDyn.reset();
    this.rightPoleDyn.reset();
    this.leftWristDyn.reset();
    this.rightWristDyn.reset();
    this.clavicleCouplingDyn.reset(0.25);
    this.thinkingGazeXDyn.reset(0);
    this.thinkingGazeYDyn.reset(0);
  }

  /**
   * Warm-starts every SecondOrderVec3 integrator directly on the initial stance derived from
   * `metrics`, preventing any (0,0,0) leap or SpringBone whiplash on VRM load/swap.
   */
  snapToMetrics(
    metrics: VrmAutoRigMetrics,
    options: {
      metaVersion?: VrmMetaSpecVersion | string | null;
      pose?: CharacterPose;
      activityState?: AvatarActivityState;
      affect?: BehaviorAffectSignal | null;
    } = {},
  ): LivingBodyFrame {
    const pose = options.pose ?? 'default';
    const activityState = options.activityState ?? 'idle';
    const resolved = resolvePool(pose, activityState, options.affect);
    this.activePoolKey = resolved.key;
    this.activeStanceId = resolved.pool[0];
    this.activeMirrored = false;
    this.dwellSec = 0;
    this.timeSinceLastSwitchSec = 10.0;
    this.pendingPoolKey = null;
    this.pendingHoldSec = 0;

    this.specOpts.mirrored = this.activeMirrored;
    this.specOpts.breathSignal = 0;
    this.specOpts.voiceAmp = 0;
    this.specOpts.timeSec = 0;
    const spec = buildStanceTargetSpec(this.activeStanceId, metrics, this.specOpts, this.rawSpec);

    this.hipsDyn.reset(spec.hipsEuler);
    this.spineDyn.reset(spec.spineEuler);
    this.chestDyn.reset(spec.chestEuler);
    this.leftHandDyn.reset(spec.leftHandTarget);
    this.rightHandDyn.reset(spec.rightHandTarget);
    this.leftPoleDyn.reset(spec.leftPoleDir);
    this.rightPoleDyn.reset(spec.rightPoleDir);
    this.leftWristDyn.reset(spec.leftWristEuler);
    this.rightWristDyn.reset(spec.rightWristEuler);
    this.headDyn.reset({ x: 0, y: 0, z: 0 });
    this.neckDyn.reset({ x: 0, y: 0, z: 0 });
    this.clavicleCouplingDyn.reset(spec.clavicleCoupling);
    this.thinkingGazeXDyn.reset(0);
    this.thinkingGazeYDyn.reset(0);

    copyEuler(this.smoothedSpec.hipsEuler, spec.hipsEuler);
    copyEuler(this.smoothedSpec.spineEuler, spec.spineEuler);
    copyEuler(this.smoothedSpec.chestEuler, spec.chestEuler);
    copyVec3(this.smoothedSpec.leftHandTarget, spec.leftHandTarget);
    copyVec3(this.smoothedSpec.rightHandTarget, spec.rightHandTarget);
    copyVec3(this.smoothedSpec.leftPoleDir, spec.leftPoleDir);
    copyVec3(this.smoothedSpec.rightPoleDir, spec.rightPoleDir);
    copyEuler(this.smoothedSpec.leftWristEuler, spec.leftWristEuler);
    copyEuler(this.smoothedSpec.rightWristEuler, spec.rightWristEuler);
    this.smoothedSpec.stanceId = spec.stanceId;
    this.smoothedSpec.leftHandShape = spec.leftHandShape;
    this.smoothedSpec.rightHandShape = spec.rightHandShape;
    this.smoothedSpec.clearance = spec.clearance;
    this.smoothedSpec.clavicleCoupling = spec.clavicleCoupling;

    this.evalOpts.metaVersion = options.metaVersion ?? '1';
    this.evalOpts.mirrored = this.activeMirrored;
    evaluateBodyStanceFromSpec(this.smoothedSpec, metrics, this.evalOpts, this.output.stance);

    this.output.activeStanceId = this.activeStanceId;
    this.output.stanceMirrored = this.activeMirrored;
    this.output.beatActive = false;
    this.output.beatArchetype = null;
    this.output.beatEnvelope = 0;
    this.output.pauseDurationSec = 0;
    this.output.isPausedRelaxing = false;
    this.output.backchannelNodActive = false;
    this.output.headDelta.x = 0;
    this.output.headDelta.y = 0;
    this.output.headDelta.z = 0;
    this.output.neckDelta.x = 0;
    this.output.neckDelta.y = 0;
    this.output.neckDelta.z = 0;
    this.output.thinkingGazeOffset.normX = 0;
    this.output.thinkingGazeOffset.normY = 0;
    this.output.clavicleCouplingSmoothed = spec.clavicleCoupling;
    this.warmStarted = true;
    return this.output;
  }

  /** Forces a macro-stance (or clears override with `null`) for dev visual calibration. */
  setDebugStance(
    stanceId: BodyStanceId | null,
    options?: { mirrored?: boolean; snap?: boolean },
    metrics?: VrmAutoRigMetrics,
    metaVersion?: VrmMetaSpecVersion | string | null,
  ): void {
    this.debugHoldBeat = false;
    if (stanceId === null) {
      this.debugStanceId = null;
      this.debugMirrored = null;
      return;
    }
    this.debugStanceId = stanceId;
    this.debugMirrored = Boolean(options?.mirrored);
    this.activeStanceId = stanceId;
    this.activeMirrored = this.debugMirrored;
    this.beatActive = false;
    this.beatArchetype = null;
    if (options?.snap !== false && metrics) {
      this.specOpts.mirrored = this.activeMirrored;
      this.specOpts.breathSignal = 0;
      this.specOpts.voiceAmp = 0;
      this.specOpts.timeSec = this.timeSec;
      const spec = buildStanceTargetSpec(stanceId, metrics, this.specOpts, this.rawSpec);
      this.hipsDyn.reset(spec.hipsEuler);
      this.spineDyn.reset(spec.spineEuler);
      this.chestDyn.reset(spec.chestEuler);
      this.leftHandDyn.reset(spec.leftHandTarget);
      this.rightHandDyn.reset(spec.rightHandTarget);
      this.leftPoleDyn.reset(spec.leftPoleDir);
      this.rightPoleDyn.reset(spec.rightPoleDir);
      this.leftWristDyn.reset(spec.leftWristEuler);
      this.rightWristDyn.reset(spec.rightWristEuler);
      this.clavicleCouplingDyn.reset(spec.clavicleCoupling);
      copyEuler(this.smoothedSpec.hipsEuler, spec.hipsEuler);
      copyEuler(this.smoothedSpec.spineEuler, spec.spineEuler);
      copyEuler(this.smoothedSpec.chestEuler, spec.chestEuler);
      copyVec3(this.smoothedSpec.leftHandTarget, spec.leftHandTarget);
      copyVec3(this.smoothedSpec.rightHandTarget, spec.rightHandTarget);
      copyVec3(this.smoothedSpec.leftPoleDir, spec.leftPoleDir);
      copyVec3(this.smoothedSpec.rightPoleDir, spec.rightPoleDir);
      copyEuler(this.smoothedSpec.leftWristEuler, spec.leftWristEuler);
      copyEuler(this.smoothedSpec.rightWristEuler, spec.rightWristEuler);
      this.smoothedSpec.stanceId = spec.stanceId;
      this.smoothedSpec.leftHandShape = spec.leftHandShape;
      this.smoothedSpec.rightHandShape = spec.rightHandShape;
      this.smoothedSpec.clearance = spec.clearance;
      this.smoothedSpec.clavicleCoupling = spec.clavicleCoupling;
      this.evalOpts.metaVersion = metaVersion ?? '1';
      this.evalOpts.mirrored = this.activeMirrored;
      evaluateBodyStanceFromSpec(this.smoothedSpec, metrics, this.evalOpts, this.output.stance);
      this.output.activeStanceId = this.activeStanceId;
      this.output.stanceMirrored = this.activeMirrored;
      this.warmStarted = true;
    }
  }

  /** Holds a speaking beat gesture at its apex for dev visual calibration. */
  triggerDebugBeat(archetype: BeatGestureArchetype = 'open_present', dominantSide: ArmSide = 'right'): void {
    this.beatActive = true;
    this.beatElapsedSec = 0.28;
    this.beatDurationSec = 0.9;
    this.beatRelaxGain = 1;
    this.beatArchetype = archetype;
    this.beatDominantSide = dominantSide;
    this.debugHoldBeat = true;
  }

  hasDebugOverride(): boolean {
    return this.debugStanceId !== null || this.debugHoldBeat;
  }

  getLastFrame(): LivingBodyFrame {
    return this.output;
  }

  private triggerBeat(affect: BehaviorAffectSignal | null | undefined, amp: number): void {
    this.beatActive = true;
    this.beatElapsedSec = 0;
    this.beatDurationSec =
      BEAT_MIN_DURATION_SEC + this.rng() * (BEAT_MAX_DURATION_SEC - BEAT_MIN_DURATION_SEC);
    this.beatCooldownSec =
      BEAT_MIN_COOLDOWN_SEC + this.rng() * (BEAT_MAX_COOLDOWN_SEC - BEAT_MIN_COOLDOWN_SEC);
    this.timeSinceLastBeatSec = 0;
    this.beatCount += 1;

    // Occasional natural hand-dominance switch (never alternates robotically every syllable).
    if (this.beatCount > 1 && this.beatCount % 3 === 0) {
      this.beatDominantSide = this.beatDominantSide === 'right' ? 'left' : 'right';
    }

    const arousal = affect?.arousal ?? 0;
    if (amp > 0.65 || arousal > 0.35) {
      this.beatArchetype = this.rng() < 0.45 ? 'gentle_point_accent' : 'open_present';
    } else if (this.rng() < 0.4) {
      this.beatArchetype = 'pinch_point';
    } else {
      this.beatArchetype = this.rng() < 0.5 ? 'soft_arc' : 'open_present';
    }
  }

  step(input: LivingBodyStepInput, rawDtSec: number): LivingBodyFrame {
    const dt = clampRange(Number.isFinite(rawDtSec) ? rawDtSec : 1 / 60, 0, 0.05);
    const metaVersion = input.metaVersion ?? '1';
    const profile: MotionProfileLevel = input.motionProfile ?? 'medium';
    const ampScale = PROFILE_AMPLITUDE_SCALE[profile];
    const pose: CharacterPose = input.pose ?? 'default';

    if (!this.warmStarted) {
      this.snapToMetrics(input.metrics, {
        metaVersion,
        pose,
        activityState: input.activityState,
        affect: input.affect,
      });
    }

    this.timeSec += dt;
    this.dwellSec += dt;
    this.timeSinceLastSwitchSec += dt;
    this.timeSinceLastBeatSec += dt;
    if (this.beatCooldownSec > 0) this.beatCooldownSec = Math.max(0, this.beatCooldownSec - dt);
    if (this.nodCooldownSec > 0) this.nodCooldownSec = Math.max(0, this.nodCooldownSec - dt);

    // 1. Macro-stance organic switching (10-22 s, ALMA PAD, L/R mirror, rigid debounce)
    const desired = resolvePool(pose, input.activityState, input.affect);
    const isBargeIn = Boolean(input.bargeInNonce && input.bargeInNonce !== this.lastBargeInNonce);
    if (isBargeIn) {
      this.lastBargeInNonce = input.bargeInNonce!;
    }

    if (this.debugStanceId !== null) {
      this.activeStanceId = this.debugStanceId;
      this.activeMirrored = this.debugMirrored ?? false;
      this.pendingPoolKey = null;
      this.pendingHoldSec = 0;
    } else if (desired.key !== this.activePoolKey) {
      if (this.pendingPoolKey !== desired.key) {
        this.pendingPoolKey = desired.key;
        this.pendingHoldSec = dt;
      } else {
        this.pendingHoldSec += dt;
      }
      const reqDebounce = desired.urgent || isBargeIn ? URGENT_DEBOUNCE_SEC : STATE_DEBOUNCE_SEC;
      const cooldownOk =
        desired.urgent || isBargeIn || this.timeSinceLastSwitchSec >= MIN_SWITCH_COOLDOWN_SEC;
      if (this.pendingHoldSec >= reqDebounce && cooldownOk) {
        this.applyPickedFromPool(desired.pool, this.activeStanceId, this.activeMirrored);
        this.activePoolKey = desired.key;
        this.dwellSec = 0;
        this.timeSinceLastSwitchSec = 0;
        this.pendingPoolKey = null;
        this.pendingHoldSec = 0;
        this.targetHoldSec = this.sampleHoldDuration(profile);
      }
    } else {
      this.pendingPoolKey = null;
      this.pendingHoldSec = 0;
      if (desired.pool.length > 1 && this.dwellSec >= this.targetHoldSec) {
        this.applyPickedFromPool(desired.pool, this.activeStanceId, this.activeMirrored);
        this.dwellSec = 0;
        this.timeSinceLastSwitchSec = 0;
        this.targetHoldSec = this.sampleHoldDuration(profile);
      }
    }

    // 2. Prosody-driven asymmetric beat gestures (zero continuous sine wave)
    const isSpeaking = input.activityState === 'speaking';
    const rawSpeechAmp = input.speechFrame
      ? clamp01(input.speechFrame.amplitude)
      : clamp01(input.voiceAmp ?? 0);
    const vowelBoost =
      isSpeaking && input.speechFrame
        ? clamp01((input.speechFrame.visemes.aa + input.speechFrame.visemes.oh) * 0.14)
        : 0;
    const energy = isSpeaking ? clamp01(rawSpeechAmp + vowelBoost) : 0;

    const fastAlpha = 1 - Math.exp(-dt / 0.045);
    const slowAlpha = 1 - Math.exp(-dt / 0.28);
    this.fastEnv += (energy - this.fastEnv) * fastAlpha;
    this.slowEnv += (energy - this.slowEnv) * slowAlpha;
    const onset = this.fastEnv - this.slowEnv;

    if (!isSpeaking || rawSpeechAmp < 0.08) {
      this.pauseDurationSec += dt;
    } else if (rawSpeechAmp >= 0.12) {
      this.pauseDurationSec = 0;
    }

    const isPausedRelaxing = !isSpeaking || this.pauseDurationSec > PAUSE_RELAX_SEC;
    if (isPausedRelaxing) {
      this.beatRelaxGain *= Math.exp(-dt * 8.0);
      if (this.beatRelaxGain < 0.02) {
        this.beatRelaxGain = 0;
        if (this.beatActive) {
          this.beatActive = false;
          this.beatArchetype = null;
        }
      }
    } else {
      this.beatRelaxGain += (1 - this.beatRelaxGain) * (1 - Math.exp(-dt * 14.0));
    }

    if (
      isSpeaking &&
      this.pauseDurationSec < 0.1 &&
      !this.beatActive &&
      this.beatCooldownSec <= 0 &&
      ((onset > 0.13 && this.fastEnv > 0.22) ||
        (this.fastEnv > 0.44 && this.timeSinceLastBeatSec >= 1.15))
    ) {
      this.triggerBeat(input.affect, energy);
    }

    let beatEnv = 0;
    if (this.debugHoldBeat && this.beatActive) {
      beatEnv = 0.95 * ampScale;
    } else if (this.beatActive) {
      this.beatElapsedSec += dt;
      const u = this.beatElapsedSec / Math.max(0.2, this.beatDurationSec);
      if (u >= 1.0) {
        this.beatActive = false;
        this.beatArchetype = null;
        beatEnv = 0;
      } else {
        // Asymmetric stroke -> brief hold -> calm return
        const shape =
          u < 0.26
            ? smoothstep(0, 0.26, u)
            : u < 0.48
              ? 1.0
              : 1.0 - smoothstep(0.48, 1.0, u);
        beatEnv = shape * this.beatRelaxGain * ampScale;
      }
    }

    // 3. Listening backchannel micro-nods & thinking gaze drift
    let nodPitchDeg = 0;
    if (
      input.backchannel &&
      input.backchannel.action === 'nod' &&
      input.backchannel.nonce !== this.lastBackchannelNonce
    ) {
      this.lastBackchannelNonce = input.backchannel.nonce;
      if (this.nodCooldownSec <= 0) {
        this.nodActive = true;
        this.nodElapsedSec = 0;
        this.nodDurationSec = clampRange((input.backchannel.durationMs ?? 420) / 1000, 0.26, 0.65);
        this.nodCooldownSec = 1.6;
      }
    } else if (input.activityState === 'listening') {
      const userAmp = clamp01(input.userVoiceAmp ?? 0);
      const fellFromSpeech = this.prevUserAmp > 0.15 && userAmp < 0.06;
      this.prevUserAmp = userAmp;
      this.listeningSilentSec += dt;
      if ((fellFromSpeech || this.listeningSilentSec >= this.nextListenNodSec) && this.nodCooldownSec <= 0) {
        this.nodActive = true;
        this.nodElapsedSec = 0;
        this.nodDurationSec = 0.42;
        this.nodCooldownSec = 2.2;
        this.listeningSilentSec = 0;
        this.nextListenNodSec = 3.8 + this.rng() * 2.4;
      }
    } else {
      this.prevUserAmp = 0;
      this.listeningSilentSec = 0;
    }

    if (this.nodActive) {
      this.nodElapsedSec += dt;
      const u = this.nodElapsedSec / Math.max(0.2, this.nodDurationSec);
      if (u >= 1.0 || input.activityState === 'barge_in') {
        this.nodActive = false;
      } else {
        nodPitchDeg = Math.sin(u * Math.PI) * 4.5 * ampScale;
      }
    }

    const isThinking = input.activityState === 'thinking';
    if (isThinking && !this.wasThinking) {
      this.thinkingSign = this.rng() < 0.5 ? 1 : -1;
    }
    this.wasThinking = isThinking;
    const thinkGX = this.thinkingGazeXDyn.step(dt, isThinking ? 0.22 * this.thinkingSign : 0);
    const thinkGY = this.thinkingGazeYDyn.step(dt, isThinking ? 0.15 : 0);

    // 4. Build desired target spec from active macro-stance + beat impulses (zero-GC reuse)
    const metrics = input.metrics;
    this.specOpts.mirrored = this.activeMirrored;
    this.specOpts.breathSignal = input.breathSignal ?? 0;
    this.specOpts.voiceAmp = 0; // Zero continuous sine oscillation; prosody beats drive speaking arms.
    this.specOpts.timeSec = this.timeSec;
    const baseSpec = buildStanceTargetSpec(this.activeStanceId, metrics, this.specOpts, this.rawSpec);

    const sw = metrics.shoulderWidth;
    const spinePitchRad = (input.spinePitchDeg ?? 0) * DEG2RAD;
    const spineYawRad = (input.spineYawDeg ?? 0) * DEG2RAD;
    baseSpec.spineEuler.x += spinePitchRad * 0.6;
    baseSpec.spineEuler.y += spineYawRad * 0.6;

    if (beatEnv > 0.005 && this.beatArchetype) {
      const domSign = this.beatDominantSide === 'left' ? 1 : -1;
      const domTarget =
        this.beatDominantSide === 'left' ? baseSpec.leftHandTarget : baseSpec.rightHandTarget;
      const supTarget =
        this.beatDominantSide === 'left' ? baseSpec.rightHandTarget : baseSpec.leftHandTarget;
      const domWrist =
        this.beatDominantSide === 'left' ? baseSpec.leftWristEuler : baseSpec.rightWristEuler;

      const th = metrics.torsoHeight;
      let dOut = sw * 0.12;
      let dUp = th * 0.11;
      let dFwd = sw * 0.22;
      let domShape: HandShapeId = 'explanatory';

      switch (this.beatArchetype) {
        case 'open_present':
          dOut = sw * 0.14;
          dUp = th * 0.11;
          dFwd = sw * 0.26;
          domShape = 'explanatory';
          domWrist.x -= 0.18 * beatEnv;
          break;
        case 'pinch_point':
          dOut = sw * 0.04;
          dUp = th * 0.15;
          dFwd = sw * 0.28;
          domShape = 'pinch_emphasis';
          domWrist.z -= domSign * 0.12 * beatEnv;
          break;
        case 'soft_arc':
          dOut = sw * 0.10;
          dUp = th * 0.09;
          dFwd = sw * 0.22;
          domShape = 'relaxed_open';
          break;
        case 'gentle_point_accent':
          dOut = sw * 0.08;
          dUp = th * 0.16;
          dFwd = sw * 0.30;
          domShape = 'soft_point';
          domWrist.x -= 0.14 * beatEnv;
          break;
      }

      // Dominant hand executes full impulse; support hand counterbalances gently (~25%).
      domTarget.x += domSign * dOut * beatEnv;
      domTarget.y += dUp * beatEnv;
      domTarget.z += dFwd * beatEnv;

      supTarget.x -= domSign * dOut * 0.22 * beatEnv;
      supTarget.y -= 0.015 * beatEnv;
      supTarget.z += dFwd * 0.25 * beatEnv;

      baseSpec.chestEuler.y += domSign * 0.036 * beatEnv;

      if (this.beatDominantSide === 'left') {
        baseSpec.leftHandShape = domShape;
        baseSpec.rightHandShape = 'relaxed_open';
      } else {
        baseSpec.rightHandShape = domShape;
        baseSpec.leftHandShape = 'relaxed_open';
      }
    }

    // Optional non-faceOnly neural IK target hints (routed through torso capsule + SecondOrderVec3)
    const overlay = input.neuralOverlay;
    if (overlay && !overlay.faceOnly && overlay.blendWeight > 0.005 && overlay.handTargetHints) {
      const ow = clamp01(overlay.blendWeight);
      if (overlay.handTargetHints.left) {
        projectOutsideTorsoCapsule(overlay.handTargetHints.left, metrics, baseSpec.clearance, _neuralHintScratch);
        baseSpec.leftHandTarget.x += (_neuralHintScratch.x - baseSpec.leftHandTarget.x) * ow;
        baseSpec.leftHandTarget.y += (_neuralHintScratch.y - baseSpec.leftHandTarget.y) * ow;
        baseSpec.leftHandTarget.z += (_neuralHintScratch.z - baseSpec.leftHandTarget.z) * ow;
      }
      if (overlay.handTargetHints.right) {
        projectOutsideTorsoCapsule(overlay.handTargetHints.right, metrics, baseSpec.clearance, _neuralHintScratch);
        baseSpec.rightHandTarget.x += (_neuralHintScratch.x - baseSpec.rightHandTarget.x) * ow;
        baseSpec.rightHandTarget.y += (_neuralHintScratch.y - baseSpec.rightHandTarget.y) * ow;
        baseSpec.rightHandTarget.z += (_neuralHintScratch.z - baseSpec.rightHandTarget.z) * ow;
      }
    }

    // 5. Hierarchical SecondOrderDynamics chain (head -> neck -> clavicle -> armIK -> torso -> wrists)
    const headIn = input.headTargetDeg;
    this.headDegTarget.x = (headIn?.pitchDeg ?? 0) + nodPitchDeg;
    this.headDegTarget.y = headIn?.yawDeg ?? 0;
    this.headDegTarget.z = headIn?.rollDeg ?? 0;
    this.neckDegTarget.x = (headIn?.pitchDeg ?? 0) * 0.32 + nodPitchDeg * 0.28;
    this.neckDegTarget.y = (headIn?.yawDeg ?? 0) * 0.32;
    this.neckDegTarget.z = (headIn?.rollDeg ?? 0) * 0.32;

    this.headDyn.step(dt, this.headDegTarget, this.headDegSmoothed);
    this.neckDyn.step(dt, this.neckDegTarget, this.neckDegSmoothed);
    this.hipsDyn.step(dt, baseSpec.hipsEuler, this.smoothedSpec.hipsEuler);
    this.spineDyn.step(dt, baseSpec.spineEuler, this.smoothedSpec.spineEuler);
    this.chestDyn.step(dt, baseSpec.chestEuler, this.smoothedSpec.chestEuler);
    this.leftHandDyn.step(dt, baseSpec.leftHandTarget, this.smoothedSpec.leftHandTarget);
    this.rightHandDyn.step(dt, baseSpec.rightHandTarget, this.smoothedSpec.rightHandTarget);
    this.leftPoleDyn.step(dt, baseSpec.leftPoleDir, this.smoothedSpec.leftPoleDir);
    this.rightPoleDyn.step(dt, baseSpec.rightPoleDir, this.smoothedSpec.rightPoleDir);
    this.leftWristDyn.step(dt, baseSpec.leftWristEuler, this.smoothedSpec.leftWristEuler);
    this.rightWristDyn.step(dt, baseSpec.rightWristEuler, this.smoothedSpec.rightWristEuler);

    const clavCoupling = this.clavicleCouplingDyn.step(dt, baseSpec.clavicleCoupling);
    this.smoothedSpec.stanceId = baseSpec.stanceId;
    this.smoothedSpec.leftHandShape = baseSpec.leftHandShape;
    this.smoothedSpec.rightHandShape = baseSpec.rightHandShape;
    this.smoothedSpec.clearance = baseSpec.clearance;
    this.smoothedSpec.clavicleCoupling = clavCoupling;

    // 6. POST-dynamics IK + elliptical capsule anti-clipping (overshoot never clips torso/coat!)
    this.evalOpts.metaVersion = metaVersion;
    this.evalOpts.mirrored = this.activeMirrored;
    evaluateBodyStanceFromSpec(this.smoothedSpec, metrics, this.evalOpts, this.output.stance);

    // Optional non-faceOnly neural bone quaternion blend (e.g. opt-in OpenANI-1)
    if (overlay && !overlay.faceOnly && overlay.blendWeight > 0.005 && overlay.boneQuaternions) {
      const ow = clamp01(overlay.blendWeight);
      const bq = this.output.stance.boneQuaternions;
      for (let i = 0; i < PROCEDURAL_VRM_BONE_NAMES.length; i++) {
        const name = PROCEDURAL_VRM_BONE_NAMES[i];
        const src = overlay.boneQuaternions[name];
        if (!src) continue;
        const dst = bq[name];
        _qOverlayA.set(dst[0], dst[1], dst[2], dst[3]);
        _qOverlayB.set(src[0], src[1], src[2], src[3]);
        _qOverlayA.slerp(_qOverlayB, ow).normalize();
        dst[0] = _qOverlayA.x;
        dst[1] = _qOverlayA.y;
        dst[2] = _qOverlayA.z;
        dst[3] = _qOverlayA.w;
      }
    }

    const xz = getVrmAxisSign(metaVersion);
    this.output.headDelta.x = this.headDegSmoothed.x * DEG2RAD * xz;
    this.output.headDelta.y = this.headDegSmoothed.y * DEG2RAD;
    this.output.headDelta.z = this.headDegSmoothed.z * DEG2RAD * xz;
    this.output.neckDelta.x = this.neckDegSmoothed.x * DEG2RAD * xz;
    this.output.neckDelta.y = this.neckDegSmoothed.y * DEG2RAD;
    this.output.neckDelta.z = this.neckDegSmoothed.z * DEG2RAD * xz;
    this.output.activeStanceId = this.activeStanceId;
    this.output.stanceMirrored = this.activeMirrored;
    this.output.beatActive = this.beatActive;
    this.output.beatDominantSide = this.beatDominantSide;
    this.output.beatArchetype = this.beatArchetype;
    this.output.beatEnvelope = beatEnv;
    this.output.pauseDurationSec = this.pauseDurationSec;
    this.output.isPausedRelaxing = isPausedRelaxing;
    this.output.backchannelNodActive = this.nodActive;
    this.output.thinkingGazeOffset.normX = thinkGX;
    this.output.thinkingGazeOffset.normY = thinkGY;
    this.output.clavicleCouplingSmoothed = clavCoupling;
    return this.output;
  }
}
