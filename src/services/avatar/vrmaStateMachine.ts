import type { CharacterPose, Emotion } from '../../types/amadeus';
import { normalizeEmotion } from '../spriteCatalog.ts';
import {
  clampRange,
  type AvatarActivityState,
  type BehaviorAffectSignal,
} from './types.ts';

export type VrmaSemanticState =
  | 'idle'
  | 'listening'
  | 'thinking'
  | 'speaking'
  | 'happy'
  | 'tsundere'
  | 'crossed_arms';

export type VrmaPlaybackMode = 'vrma' | 'pinned_vrma' | 'procedural_fallback';

export type VrmaBodyRegion = 'lowerBody' | 'torso' | 'leftArm' | 'rightArm' | 'hands' | 'oneShot';

export interface VrmaRegionWeights {
  lowerBody: number;
  torso: number;
  leftArm: number;
  rightArm: number;
  hands: number;
}

export const VRMA_ONESHOT_EVENT = 'amadeus:vrma-oneshot';

export interface VrmaOneShotEventDetail {
  clipId: string;
  durationSec?: number;
}

export const ZERO_VRMA_REGION_WEIGHTS: VrmaRegionWeights = {
  lowerBody: 0,
  torso: 0,
  leftArm: 0,
  rightArm: 0,
  hands: 0,
};

const LOWER_BODY_REGION_WEIGHTS: VrmaRegionWeights = {
  lowerBody: 1,
  torso: 0,
  leftArm: 0,
  rightArm: 0,
  hands: 0,
};

const FULL_BODY_REGION_WEIGHTS: VrmaRegionWeights = {
  lowerBody: 1,
  torso: 1,
  leftArm: 1,
  rightArm: 1,
  hands: 1,
};

const LOWER_BODY_CLIP_RE = /lower[_ -]?body|legs|footwork|hip[_ -]?sway|stand[_ -]?base/i;
const HAND_BONE_RE = /Hand$|Thumb|Index|Middle|Ring|Little/;
const LEFT_ARM_BONE_RE = /^left(?:Shoulder|UpperArm|LowerArm)$/;
const RIGHT_ARM_BONE_RE = /^right(?:Shoulder|UpperArm|LowerArm)$/;
const TORSO_BONE_RE = /^(?:spine|chest|upperChest|neck|head)$/;

/** Maps a VRM humanoid bone name to its maskable region. */
export function classifyVrmBoneRegion(boneName: string): keyof VrmaRegionWeights {
  if (HAND_BONE_RE.test(boneName)) return 'hands';
  if (LEFT_ARM_BONE_RE.test(boneName)) return 'leftArm';
  if (RIGHT_ARM_BONE_RE.test(boneName)) return 'rightArm';
  if (TORSO_BONE_RE.test(boneName)) return 'torso';
  return 'lowerBody';
}

/** Deterministic per-bone `.vrma` blend weight in [0, 1]. */
export function computeVrmaBoneBlendWeight(
  boneName: string,
  regionWeights: VrmaRegionWeights,
): number {
  return clampRange(regionWeights[classifyVrmBoneRegion(boneName)], 0, 1);
}

/** Infers regional mask from clip display name (full-body by default for backwards compatibility). */
export function inferVrmaRegionMask(displayName: string, isOneShot = false): VrmaBodyRegion[] {
  const clean = (displayName || '').trim();
  if (LOWER_BODY_CLIP_RE.test(clean)) return ['lowerBody'];
  if (isOneShot || ONESHOT_POSE_RE.test(clean)) return ['oneShot'];
  return ['lowerBody', 'torso', 'leftArm', 'rightArm', 'hands'];
}

/** Converts a regional mask list and optional one-shot envelope into numeric bone region weights. */
export function resolveRegionWeights(
  mask: readonly VrmaBodyRegion[],
  oneShotEnvelope = 1,
): VrmaRegionWeights {
  const e = clampRange(oneShotEnvelope, 0, 1);
  if (mask.length === 0 || e <= 0) return ZERO_VRMA_REGION_WEIGHTS;
  if (e >= 0.9999) {
    if (mask.length === 1 && mask[0] === 'lowerBody') return LOWER_BODY_REGION_WEIGHTS;
    if (
      mask.length >= 5 &&
      mask.includes('lowerBody') &&
      mask.includes('torso') &&
      mask.includes('leftArm') &&
      mask.includes('rightArm') &&
      mask.includes('hands')
    ) {
      return FULL_BODY_REGION_WEIGHTS;
    }
  }
  if (mask.includes('oneShot')) {
    return {
      lowerBody: 0.35 * e,
      torso: 0.7 * e,
      leftArm: 1.0 * e,
      rightArm: 1.0 * e,
      hands: 1.0 * e,
    };
  }
  return {
    lowerBody: mask.includes('lowerBody') ? e : 0,
    torso: mask.includes('torso') ? e : 0,
    leftArm: mask.includes('leftArm') ? e : 0,
    rightArm: mask.includes('rightArm') ? e : 0,
    hands: mask.includes('hands') ? e : 0,
  };
}

export interface VrmaClipDescriptor {
  id: string;
  displayName: string;
  url: string;
  /** Optional explicit state tag (used when user/Studio assigns a slot explicitly). */
  tag?: VrmaSemanticState | null;
  /** Optional regional mask (`lowerBody`, `torso`, `leftArm`, `rightArm`, `hands`, `oneShot`). */
  mask?: readonly VrmaBodyRegion[] | null;
}

export interface VrmaStateMachineInput {
  activityState: AvatarActivityState;
  pose: CharacterPose;
  emotion: Emotion;
  affect?: BehaviorAffectSignal | null;
  /** When set, honors the user's manually selected clip instead of automatic state routing. */
  pinnedClipId?: string | null;
  /** When false (and no pinnedClipId), disables automatic .vrma selection and stays in procedural_fallback. */
  autoEnabled?: boolean;
}

export interface VrmaStateMachineStep {
  mode: VrmaPlaybackMode;
  desiredState: VrmaSemanticState;
  resolvedState: VrmaSemanticState;
  clip: VrmaClipDescriptor | null;
  crossfadeSec: number;
  changed: boolean;
  regionWeights: VrmaRegionWeights;
  oneShotActive: boolean;
}

export interface VrmaStateMachineOptions {
  crossfadeSec?: number;
  idleRotateMinSec?: number;
  idleRotateMaxSec?: number;
  emotionDebounceSec?: number;
  seed?: number;
}

export const VRMA_DEFAULT_CROSSFADE_SEC = 0.45;
const VRMA_MIN_CROSSFADE_SEC = 0.40;
const VRMA_MAX_CROSSFADE_SEC = 0.50;

const CROSSED_ARMS_RE = /cross(?:ed)?[_ -]?arms|fold(?:ed)?[_ -]?arms|bracos[_ -]?cruzados|arm[_ -]?cross/i;
const SPEAKING_RE = /speak(?:ing)?|talk(?:ing)?|chat|fala(?:ndo)?|gesture[_ -]?talk|explain/i;
const THINKING_RE = /think(?:ing)?|ponder|reflect|pensat|chin|hmm|calculat/i;
const LISTENING_RE = /listen(?:ing)?|attentive|nod(?:ding)?|escuta|ouvin/i;
const TSUNDERE_RE = /tsundere|annoyed|angry|pout|hmph|shy|blush|irritad|stern|disdain/i;
const HAPPY_RE = /happy|joy|cheer|smile|laugh|feliz|sorri|delight/i;
const IDLE_RE = /idle|stand(?:ing)?|breathe|breathing|wait(?:ing)?|relax(?:ed)?|sway|weight[_ -]?shift|neutral|loop|standby|repouso/i;
const ONESHOT_POSE_RE = /peace|wave|bow|spin|jump|greet(?:ing)?|clap|shoot|salute|point|sit|dance|stretch|yawn|showfullbody|modelpose|squat/i;

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Classifies a `.vrma` clip into a semantic state slot using either an explicit tag
 * or filename/display_name conventions. Pure one-shot emotes (wave/peace/spin) return `null`
 * so they never hijack the idle loop unless explicitly pinned by the user.
 */
export function classifyVrmaClipSlot(
  displayName: string,
  explicitTag?: VrmaSemanticState | null,
): VrmaSemanticState | null {
  if (explicitTag) return explicitTag;
  const clean = (displayName || '').trim();
  if (!clean) return null;

  if (ONESHOT_POSE_RE.test(clean)) return null;
  if (CROSSED_ARMS_RE.test(clean)) return 'crossed_arms';
  if (SPEAKING_RE.test(clean)) return 'speaking';
  if (THINKING_RE.test(clean)) return 'thinking';
  if (LISTENING_RE.test(clean)) return 'listening';
  if (TSUNDERE_RE.test(clean)) return 'tsundere';
  if (HAPPY_RE.test(clean)) return 'happy';
  if (IDLE_RE.test(clean)) return 'idle';
  return null;
}

/**
 * Maps BODY POSTURE (`pose`), conversation activity (`activityState`), and emotion/PAD
 * into the desired semantic state for `.vrma` playback.
 */
export function resolveDesiredVrmaState(input: VrmaStateMachineInput): VrmaSemanticState {
  if (input.pose === 'crossed_arms') {
    return 'crossed_arms';
  }
  if (input.activityState === 'speaking') {
    return 'speaking';
  }
  if (input.activityState === 'thinking') {
    return 'thinking';
  }
  if (input.activityState === 'listening') {
    return 'listening';
  }

  const canonical = normalizeEmotion(input.emotion);
  if (
    input.affect?.tsundereActive ||
    canonical === 'annoyed' ||
    canonical === 'stern' ||
    canonical === 'disdain' ||
    canonical === 'blushing'
  ) {
    return 'tsundere';
  }
  if (
    input.emotion === 'smile' ||
    canonical === 'happy' ||
    canonical === 'wink' ||
    (input.affect && input.affect.pleasure >= 0.42)
  ) {
    return 'happy';
  }
  return 'idle';
}

const DEBOUNCED_EMOTION_STATES = new Set<VrmaSemanticState>(['happy', 'tsundere']);

/**
 * Pure, WebGL-free `.vrma` State Machine (Etapa 4.5B):
 * - Drives `idle` pool (2–3+ loops rotating weight/arm posture without consecutive repeats),
 *   `listening`, `thinking`, `speaking`, `happy`, `tsundere`, and `crossed_arms`
 * - Enforces 0.40–0.50 s crossfade duration (`0.45 s` default)
 * - Uses hierarchical fallback: states without a dedicated clip inherit the `idle` pool
 *   (keeping additive ALMA breathing, gaze, and FacialArbitrator alive without style jarring),
 *   falling back cleanly to procedural 6-layer motion when 0 `.vrma` clips are available
 *   or when `crossed_arms` has no dedicated clip
 * - Respects manual user-pinned clips (`pinnedClipId`)
 */
export class VrmaStateMachine {
  private readonly crossfadeSec: number;
  private readonly idleRotateMinSec: number;
  private readonly idleRotateMaxSec: number;
  private readonly emotionDebounceSec: number;
  private rng: () => number;

  private clipsById = new Map<string, VrmaClipDescriptor>();
  private clipMasks = new Map<string, readonly VrmaBodyRegion[]>();
  private pools: Record<VrmaSemanticState, VrmaClipDescriptor[]> = {
    idle: [],
    listening: [],
    thinking: [],
    speaking: [],
    happy: [],
    tsundere: [],
    crossed_arms: [],
  };

  private committedDesiredState: VrmaSemanticState = 'idle';
  private pendingState: VrmaSemanticState | null = null;
  private pendingElapsedSec = 0;

  private activeMode: VrmaPlaybackMode = 'procedural_fallback';
  private activeResolvedState: VrmaSemanticState = 'idle';
  private activeClipId: string | null = null;
  private poolElapsedSec = 0;
  private nextPoolRotateSec = 11.0;
  private activeOneShot: {
    clipId: string;
    elapsedSec: number;
    durationSec: number;
    mask: readonly VrmaBodyRegion[];
  } | null = null;

  constructor(options: VrmaStateMachineOptions = {}) {
    this.crossfadeSec = clampRange(
      options.crossfadeSec ?? VRMA_DEFAULT_CROSSFADE_SEC,
      VRMA_MIN_CROSSFADE_SEC,
      VRMA_MAX_CROSSFADE_SEC,
    );
    this.idleRotateMinSec = Math.max(3.0, options.idleRotateMinSec ?? 9.0);
    this.idleRotateMaxSec = Math.max(this.idleRotateMinSec + 1.0, options.idleRotateMaxSec ?? 15.0);
    this.emotionDebounceSec = clampRange(options.emotionDebounceSec ?? 0.28, 0, 1.0);
    this.rng = createSeededRng(options.seed ?? 1048596);
    this.nextPoolRotateSec = this.sampleRotateDuration();
  }

  private sampleRotateDuration(): number {
    return this.idleRotateMinSec + this.rng() * (this.idleRotateMaxSec - this.idleRotateMinSec);
  }

  setClips(clips: readonly VrmaClipDescriptor[]): void {
    this.clipsById.clear();
    this.clipMasks.clear();
    const nextPools: Record<VrmaSemanticState, VrmaClipDescriptor[]> = {
      idle: [],
      listening: [],
      thinking: [],
      speaking: [],
      happy: [],
      tsundere: [],
      crossed_arms: [],
    };
    for (let i = 0; i < clips.length; i++) {
      const clip = clips[i];
      if (!clip || !clip.id) continue;
      this.clipsById.set(clip.id, clip);
      this.clipMasks.set(clip.id, clip.mask ?? inferVrmaRegionMask(clip.displayName, false));
      const slot = classifyVrmaClipSlot(clip.displayName, clip.tag);
      if (slot) {
        nextPools[slot].push(clip);
      }
    }
    this.pools = nextPools;

    if (this.activeClipId && !this.clipsById.has(this.activeClipId)) {
      this.activeClipId = null;
    }
  }

  getPoolCounts(): Record<VrmaSemanticState, number> {
    return {
      idle: this.pools.idle.length,
      listening: this.pools.listening.length,
      thinking: this.pools.thinking.length,
      speaking: this.pools.speaking.length,
      happy: this.pools.happy.length,
      tsundere: this.pools.tsundere.length,
      crossed_arms: this.pools.crossed_arms.length,
    };
  }

  hasAnyAutomaticClips(): boolean {
    return (
      this.pools.idle.length > 0 ||
      this.pools.listening.length > 0 ||
      this.pools.thinking.length > 0 ||
      this.pools.speaking.length > 0 ||
      this.pools.happy.length > 0 ||
      this.pools.tsundere.length > 0 ||
      this.pools.crossed_arms.length > 0
    );
  }

  reset(seed = 1048596): void {
    this.rng = createSeededRng(seed);
    this.committedDesiredState = 'idle';
    this.pendingState = null;
    this.pendingElapsedSec = 0;
    this.activeMode = 'procedural_fallback';
    this.activeResolvedState = 'idle';
    this.activeClipId = null;
    this.poolElapsedSec = 0;
    this.nextPoolRotateSec = this.sampleRotateDuration();
    this.activeOneShot = null;
  }

  /** Triggers a masked one-shot `.vrma` (e.g. wave/bow) that crossfades in and releases cleanly back to IK. */
  triggerOneShot(
    clipId: string,
    durationSec: number,
    mask?: readonly VrmaBodyRegion[],
  ): boolean {
    const clip = this.clipsById.get(clipId);
    if (!clip || !Number.isFinite(durationSec) || durationSec <= 0.1) return false;
    this.activeOneShot = {
      clipId,
      elapsedSec: 0,
      durationSec,
      mask: mask && mask.length > 0 ? mask : (clip.mask ?? inferVrmaRegionMask(clip.displayName, true)),
    };
    return true;
  }

  clearOneShot(): void {
    this.activeOneShot = null;
  }

  private pickFromPool(pool: readonly VrmaClipDescriptor[], avoidId: string | null): VrmaClipDescriptor | null {
    if (pool.length === 0) return null;
    if (pool.length === 1) return pool[0];
    let eligible = 0;
    if (avoidId) {
      for (let i = 0; i < pool.length; i++) {
        if (pool[i].id !== avoidId) eligible += 1;
      }
    }
    if (eligible > 0 && avoidId) {
      let targetIdx = Math.floor(this.rng() * eligible) % eligible;
      for (let i = 0; i < pool.length; i++) {
        if (pool[i].id === avoidId) continue;
        if (targetIdx === 0) return pool[i];
        targetIdx -= 1;
      }
    }
    return pool[Math.floor(this.rng() * pool.length) % pool.length];
  }

  step(input: VrmaStateMachineInput, rawDtSec: number): VrmaStateMachineStep {
    const dt = clampRange(Number.isFinite(rawDtSec) ? rawDtSec : 1 / 60, 0, 0.25);
    const rawDesired = resolveDesiredVrmaState(input);

    // 1. Manual pinned clip takes precedence over automatic state routing
    if (input.pinnedClipId) {
      const pinned = this.clipsById.get(input.pinnedClipId) ?? null;
      if (pinned) {
        const changed = this.activeMode !== 'pinned_vrma' || this.activeClipId !== pinned.id;
        this.activeMode = 'pinned_vrma';
        this.activeResolvedState = rawDesired;
        this.activeClipId = pinned.id;
        this.committedDesiredState = rawDesired;
        this.pendingState = null;
        this.pendingElapsedSec = 0;
        const mask = this.clipMasks.get(pinned.id) ?? inferVrmaRegionMask(pinned.displayName, false);
        const weights = mask.includes('oneShot')
          ? FULL_BODY_REGION_WEIGHTS
          : resolveRegionWeights(mask, 1);
        return {
          mode: 'pinned_vrma',
          desiredState: rawDesired,
          resolvedState: rawDesired,
          clip: pinned,
          crossfadeSec: this.crossfadeSec,
          changed,
          regionWeights: weights,
          oneShotActive: false,
        };
      }
    }

    // 1a. Active masked one-shot overlay (e.g. wave/bow) takes arms smoothly & releases back to IK
    if (this.activeOneShot) {
      const os = this.activeOneShot;
      const clip = this.clipsById.get(os.clipId) ?? null;
      os.elapsedSec += dt;
      if (!clip || os.elapsedSec >= os.durationSec) {
        this.activeOneShot = null;
      } else {
        const fade = Math.min(this.crossfadeSec, os.durationSec * 0.25);
        const envIn = fade > 1e-4 ? clampRange(os.elapsedSec / fade, 0, 1) : 1;
        const envOut = fade > 1e-4 ? clampRange((os.durationSec - os.elapsedSec) / fade, 0, 1) : 1;
        const env = Math.min(envIn, envOut);
        const changed = this.activeMode !== 'vrma' || this.activeClipId !== clip.id;
        this.activeMode = 'vrma';
        this.activeResolvedState = rawDesired;
        this.activeClipId = clip.id;
        return {
          mode: 'vrma',
          desiredState: rawDesired,
          resolvedState: rawDesired,
          clip,
          crossfadeSec: this.crossfadeSec,
          changed,
          regionWeights: resolveRegionWeights(os.mask, env),
          oneShotActive: true,
        };
      }
    }

    // 1b. If automatic state machine is disabled (user selected Procedural Idle) and nothing is pinned
    if (input.autoEnabled === false) {
      const changed = this.activeMode !== 'procedural_fallback' || this.activeClipId !== null;
      this.activeMode = 'procedural_fallback';
      this.activeResolvedState = rawDesired;
      this.activeClipId = null;
      this.committedDesiredState = rawDesired;
      this.pendingState = null;
      this.pendingElapsedSec = 0;
      return {
        mode: 'procedural_fallback',
        desiredState: rawDesired,
        resolvedState: rawDesired,
        clip: null,
        crossfadeSec: this.crossfadeSec,
        changed,
        regionWeights: ZERO_VRMA_REGION_WEIGHTS,
        oneShotActive: false,
      };
    }

    // 2. Debounce transient emotional shifts (happy/tsundere); commit activity/posture/idle shifts immediately
    if (rawDesired !== this.committedDesiredState) {
      if (!DEBOUNCED_EMOTION_STATES.has(rawDesired) || input.activityState === 'barge_in' || this.emotionDebounceSec <= 0) {
        this.committedDesiredState = rawDesired;
        this.pendingState = null;
        this.pendingElapsedSec = 0;
      } else {
        if (this.pendingState !== rawDesired) {
          this.pendingState = rawDesired;
          this.pendingElapsedSec = dt;
        } else {
          this.pendingElapsedSec += dt;
        }
        if (this.pendingElapsedSec >= this.emotionDebounceSec) {
          this.committedDesiredState = rawDesired;
          this.pendingState = null;
          this.pendingElapsedSec = 0;
        }
      }
    } else {
      this.pendingState = null;
      this.pendingElapsedSec = 0;
    }

    const desiredState = this.committedDesiredState;

    // 3. Resolve target pool with hierarchical fallback
    let resolvedState: VrmaSemanticState = desiredState;
    let pool = this.pools[desiredState];

    if (pool.length === 0) {
      if (desiredState === 'crossed_arms') {
        // Explicit BODY POSTURE = crossed_arms without dedicated .vrma -> smooth procedural fallback
        const changed = this.activeMode !== 'procedural_fallback' || this.activeClipId !== null;
        this.activeMode = 'procedural_fallback';
        this.activeResolvedState = 'crossed_arms';
        this.activeClipId = null;
        this.poolElapsedSec = 0;
        return {
          mode: 'procedural_fallback',
          desiredState,
          resolvedState: 'crossed_arms',
          clip: null,
          crossfadeSec: this.crossfadeSec,
          changed,
          regionWeights: ZERO_VRMA_REGION_WEIGHTS,
          oneShotActive: false,
        };
      }
      if (this.pools.idle.length > 0) {
        // Inherit idle .vrma pool to avoid jarring mocap <-> procedural style seams mid-conversation
        resolvedState = 'idle';
        pool = this.pools.idle;
      } else {
        const changed = this.activeMode !== 'procedural_fallback' || this.activeClipId !== null;
        this.activeMode = 'procedural_fallback';
        this.activeResolvedState = desiredState;
        this.activeClipId = null;
        this.poolElapsedSec = 0;
        return {
          mode: 'procedural_fallback',
          desiredState,
          resolvedState: desiredState,
          clip: null,
          crossfadeSec: this.crossfadeSec,
          changed,
          regionWeights: ZERO_VRMA_REGION_WEIGHTS,
          oneShotActive: false,
        };
      }
    }

    // 4. Select or rotate clip inside the resolved pool
    const currentInPool =
      this.activeMode === 'vrma' &&
      this.activeResolvedState === resolvedState &&
      this.activeClipId !== null &&
      pool.some((c) => c.id === this.activeClipId);

    let nextClip: VrmaClipDescriptor | null = null;
    if (!currentInPool) {
      nextClip = this.pickFromPool(pool, this.activeClipId);
      this.poolElapsedSec = 0;
      this.nextPoolRotateSec = this.sampleRotateDuration();
    } else {
      this.poolElapsedSec += dt;
      if (pool.length > 1 && this.poolElapsedSec >= this.nextPoolRotateSec) {
        nextClip = this.pickFromPool(pool, this.activeClipId);
        this.poolElapsedSec = 0;
        this.nextPoolRotateSec = this.sampleRotateDuration();
      } else {
        nextClip = this.clipsById.get(this.activeClipId!) ?? pool[0];
      }
    }

    const nextId = nextClip?.id ?? null;
    const changed =
      this.activeMode !== 'vrma' ||
      this.activeClipId !== nextId ||
      this.activeResolvedState !== resolvedState;

    this.activeMode = 'vrma';
    this.activeResolvedState = resolvedState;
    this.activeClipId = nextId;

    const clipMask = nextClip ? (this.clipMasks.get(nextClip.id) ?? inferVrmaRegionMask(nextClip.displayName, false)) : [];

    return {
      mode: 'vrma',
      desiredState,
      resolvedState,
      clip: nextClip,
      crossfadeSec: this.crossfadeSec,
      changed,
      regionWeights: resolveRegionWeights(clipMask, 1),
      oneShotActive: false,
    };
  }
}
