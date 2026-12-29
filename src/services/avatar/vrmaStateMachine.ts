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

export interface VrmaClipDescriptor {
  id: string;
  displayName: string;
  url: string;
  /** Optional explicit state tag (used when user/Studio assigns a slot explicitly). */
  tag?: VrmaSemanticState | null;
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
  }

  private pickFromPool(pool: readonly VrmaClipDescriptor[], avoidId: string | null): VrmaClipDescriptor | null {
    if (pool.length === 0) return null;
    if (pool.length === 1) return pool[0];
    const candidates = avoidId ? pool.filter((c) => c.id !== avoidId) : pool;
    const list = candidates.length > 0 ? candidates : pool;
    const idx = Math.floor(this.rng() * list.length) % list.length;
    return list[idx];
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
        return {
          mode: 'pinned_vrma',
          desiredState: rawDesired,
          resolvedState: rawDesired,
          clip: pinned,
          crossfadeSec: this.crossfadeSec,
          changed,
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

    return {
      mode: 'vrma',
      desiredState,
      resolvedState,
      clip: nextClip,
      crossfadeSec: this.crossfadeSec,
      changed,
    };
  }
}
