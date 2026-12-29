import type { CanonicalEmotion, Emotion } from '../../types/amadeus';
import { normalizeEmotion } from '../spriteCatalog.ts';
import { SecondOrderDynamics } from './secondOrderDynamics.ts';
import { filterSpeechArkitBlendshapes } from './speechToFaceFilters.ts';
import {
  ARKIT_52_NAMES,
  clamp01,
  clampRange,
  createZeroArkitBlendshapes,
  createZeroVisemes,
  type ArkitBlendshapeMap,
  type ArkitBlendshapeName,
  type BehaviorAffectSignal,
  type SpeechToFaceFrame,
  type VrmVisemeMap,
} from './types.ts';

/**
 * 24x4 PAD+Rapport Mood Floor matrix (adapted in AGPL-3.0 spirit from Animama's PAD->ARKit mapping).
 * Columns: [pleasure (-1..1), arousal (-1..1), dominance (-1..1), rapportCentered (-0.5..0.5)].
 */
export const PAD_ARKIT_MATRIX: ReadonlyArray<
  readonly [ArkitBlendshapeName, number, number, number, number]
> = [
  ['mouthSmileLeft', 0.42, 0.06, 0.04, 0.22],
  ['mouthSmileRight', 0.42, 0.06, 0.04, 0.22],
  ['cheekSquintLeft', 0.18, 0.05, 0.0, 0.10],
  ['cheekSquintRight', 0.18, 0.05, 0.0, 0.10],
  ['mouthFrownLeft', -0.4, -0.05, -0.08, -0.1],
  ['mouthFrownRight', -0.4, -0.05, -0.08, -0.1],
  ['browInnerUp', -0.26, 0.14, -0.24, 0.05],
  ['browDownLeft', -0.22, 0.2, 0.26, -0.14],
  ['browDownRight', -0.22, 0.2, 0.26, -0.14],
  ['browOuterUpLeft', 0.14, 0.24, -0.06, 0.08],
  ['browOuterUpRight', 0.14, 0.24, -0.06, 0.08],
  ['eyeWideLeft', 0.05, 0.34, -0.06, 0.0],
  ['eyeWideRight', 0.05, 0.34, -0.06, 0.0],
  ['eyeSquintLeft', -0.10, 0.08, 0.14, 0.04],
  ['eyeSquintRight', -0.10, 0.08, 0.14, 0.04],
  ['noseSneerLeft', -0.24, 0.16, 0.18, -0.12],
  ['noseSneerRight', -0.24, 0.16, 0.18, -0.12],
  ['mouthPressLeft', -0.14, 0.12, 0.18, -0.06],
  ['mouthPressRight', -0.14, 0.12, 0.18, -0.06],
  ['mouthPucker', -0.05, 0.1, 0.08, 0.06],
  ['mouthDimpleLeft', 0.18, 0.04, 0.14, 0.12],
  ['mouthDimpleRight', 0.18, 0.04, 0.14, 0.12],
  ['mouthShrugUpper', -0.16, 0.08, 0.12, -0.08],
  ['jawOpen', 0.04, 0.16, -0.04, 0.0],
] as const;

type EmotionPeakMap = Partial<Record<ArkitBlendshapeName, number>>;

/**
 * Dedicated GENTLE SMILE (`emotion === 'smile'`) profile:
 * Warm light smile with alert, open eyes (prevents sleepy half-closed eyelids on ARKit-52 rigs
 * without altering `normalizeEmotion('smile') === 'happy'` for 2D/2.5D/Live2D sprites).
 */
const GENTLE_SMILE_PEAKS: EmotionPeakMap = {
  mouthSmileLeft: 0.38,
  mouthSmileRight: 0.38,
  cheekSquintLeft: 0.10,
  cheekSquintRight: 0.10,
  mouthDimpleLeft: 0.14,
  mouthDimpleRight: 0.14,
  browOuterUpLeft: 0.10,
  browOuterUpRight: 0.10,
};

/** Reactive peak deltas for all 14 canonical OpenAmadeus emotions. */
const CANONICAL_EMOTION_PEAKS: Record<CanonicalEmotion, EmotionPeakMap> = {
  neutral: {},
  happy: {
    mouthSmileLeft: 0.62,
    mouthSmileRight: 0.62,
    cheekSquintLeft: 0.28,
    cheekSquintRight: 0.28,
    browOuterUpLeft: 0.18,
    browOuterUpRight: 0.18,
  },
  wink: {
    eyeBlinkRight: 0.95,
    cheekSquintRight: 0.45,
    mouthSmileLeft: 0.52,
    mouthSmileRight: 0.62,
    browOuterUpLeft: 0.24,
  },
  annoyed: {
    browDownLeft: 0.68,
    browDownRight: 0.68,
    eyeSquintLeft: 0.34,
    eyeSquintRight: 0.34,
    noseSneerLeft: 0.28,
    noseSneerRight: 0.28,
    mouthFrownLeft: 0.32,
    mouthFrownRight: 0.32,
    mouthPressLeft: 0.36,
    mouthPressRight: 0.36,
  },
  worried: {
    browInnerUp: 0.64,
    browDownLeft: 0.18,
    browDownRight: 0.18,
    eyeWideLeft: 0.24,
    eyeWideRight: 0.24,
    mouthFrownLeft: 0.38,
    mouthFrownRight: 0.38,
    mouthStretchLeft: 0.2,
    mouthStretchRight: 0.2,
  },
  sad: {
    browInnerUp: 0.72,
    mouthFrownLeft: 0.58,
    mouthFrownRight: 0.58,
    mouthShrugLower: 0.28,
    eyeSquintLeft: 0.16,
    eyeSquintRight: 0.16,
  },
  stern: {
    browDownLeft: 0.58,
    browDownRight: 0.58,
    eyeSquintLeft: 0.28,
    eyeSquintRight: 0.28,
    mouthPressLeft: 0.48,
    mouthPressRight: 0.48,
    mouthRollLower: 0.18,
  },
  blushing: {
    browInnerUp: 0.34,
    cheekSquintLeft: 0.32,
    cheekSquintRight: 0.32,
    mouthPucker: 0.24,
    mouthPressLeft: 0.22,
    mouthPressRight: 0.22,
    mouthSmileLeft: 0.18,
    mouthSmileRight: 0.18,
  },
  thinking: {
    browDownLeft: 0.32,
    browOuterUpRight: 0.34,
    eyeSquintLeft: 0.22,
    mouthPressLeft: 0.26,
    mouthPressRight: 0.18,
    mouthLeft: 0.18,
  },
  eyes_closed: {
    eyeBlinkLeft: 1.0,
    eyeBlinkRight: 1.0,
    mouthSmileLeft: 0.12,
    mouthSmileRight: 0.12,
  },
  surprised: {
    browInnerUp: 0.75,
    browOuterUpLeft: 0.7,
    browOuterUpRight: 0.7,
    eyeWideLeft: 0.78,
    eyeWideRight: 0.78,
    jawOpen: 0.42,
  },
  holding_back_tears: {
    browInnerUp: 0.82,
    eyeSquintLeft: 0.48,
    eyeSquintRight: 0.48,
    mouthFrownLeft: 0.52,
    mouthFrownRight: 0.52,
    mouthPressLeft: 0.38,
    mouthPressRight: 0.38,
    mouthShrugLower: 0.42,
  },
  disdain: {
    browDownLeft: 0.36,
    browOuterUpRight: 0.28,
    eyeSquintLeft: 0.44,
    eyeSquintRight: 0.44,
    noseSneerLeft: 0.42,
    noseSneerRight: 0.18,
    mouthDimpleRight: 0.36,
    mouthFrownLeft: 0.24,
  },
  analytical: {
    browDownLeft: 0.26,
    browDownRight: 0.18,
    eyeSquintLeft: 0.24,
    eyeSquintRight: 0.24,
    mouthPressLeft: 0.22,
    mouthPressRight: 0.22,
  },
};

/** Clamps VRM 5-viseme weights so their sum never exceeds `maxSum` (default 1.0). */
export function clampVisemeSum(visemes: VrmVisemeMap, maxSum = 1.0): VrmVisemeMap {
  const aa = clamp01(visemes.aa);
  const ih = clamp01(visemes.ih);
  const ou = clamp01(visemes.ou);
  const ee = clamp01(visemes.ee);
  const oh = clamp01(visemes.oh);
  const total = aa + ih + ou + ee + oh;
  if (total <= maxSum || total <= 1e-6) {
    return { aa, ih, ou, ee, oh };
  }
  const scale = maxSum / total;
  return {
    aa: aa * scale,
    ih: ih * scale,
    ou: ou * scale,
    ee: ee * scale,
    oh: oh * scale,
  };
}

/** Emotional mouth channels attenuated via soft ducking (1 - 0.65 * speech_activity) during active speech. */
export const EMOTIONAL_MOUTH_ARKIT_KEYS: readonly ArkitBlendshapeName[] = [
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthPucker',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthShrugUpper',
  'mouthShrugLower',
  'mouthRollUpper',
  'mouthRollLower',
];

/**
 * Enforces mandibular exclusivity and emotional mouth soft ducking:
 * - Soft-ducks emotional ARKit mouth channels by `1 - 0.65 * speech_activity` before speech articulation merges
 * - Never stacks emotional `jawOpen` on top of speech `jawOpen` or `aa`/`oh` visemes
 * - Clamps viseme sum <= 1.0 and caps `aa`/`oh` alongside speech `jawOpen`
 */
export function enforceMandibularExclusivity(
  blendshapes: ArkitBlendshapeMap,
  speechFrame: SpeechToFaceFrame | null | undefined,
): { blendshapes: ArkitBlendshapeMap; visemes: VrmVisemeMap } {
  const out = { ...blendshapes };
  if (!speechFrame || speechFrame.source === 'silent') {
    return { blendshapes: out, visemes: createZeroVisemes() };
  }

  const visemes = clampVisemeSum(speechFrame.visemes, 1.0);
  const filteredSpeechArkit = filterSpeechArkitBlendshapes(speechFrame.arkit);
  const speechArkitJaw = filteredSpeechArkit?.jawOpen;
  const visemeJawProxy = Math.max(visemes.aa, visemes.oh * 0.85, visemes.ee * 0.45, visemes.ih * 0.35);
  const visemeTotal = visemes.aa + visemes.ih + visemes.ou + visemes.ee + visemes.oh;
  const speechActivity = clamp01(
    Math.max(speechFrame.amplitude, visemeTotal, typeof speechArkitJaw === 'number' ? speechArkitJaw : 0),
  );

  // Soft-duck emotional mouth channels before merging lower-face speech articulation
  if (speechActivity > 0.01) {
    const emoMouthScale = 1 - 0.65 * speechActivity;
    for (let i = 0; i < EMOTIONAL_MOUTH_ARKIT_KEYS.length; i++) {
      const key = EMOTIONAL_MOUTH_ARKIT_KEYS[i];
      out[key] = clamp01(out[key] * emoMouthScale);
    }
  }

  // Merge non-jaw lower-face ARKit channels from speech driver additively with clamp
  if (filteredSpeechArkit) {
    for (const [k, v] of Object.entries(filteredSpeechArkit)) {
      if (k === 'jawOpen' || typeof v !== 'number') continue;
      const key = k as ArkitBlendshapeName;
      out[key] = clamp01((out[key] ?? 0) + v);
    }
  }

  const hasSpeechJaw =
    (typeof speechArkitJaw === 'number' && speechArkitJaw > 0.01) || visemeJawProxy > 0.01;

  if (hasSpeechJaw) {
    // Exclusivity: replace (do not add) emotional jawOpen with speech jaw
    const speechJaw = typeof speechArkitJaw === 'number' ? clamp01(speechArkitJaw) : clamp01(visemeJawProxy);
    out.jawOpen = speechJaw;
    // Prevent simultaneous ARKit jawOpen + VRM aa/oh double-opening on hybrid rigs
    const maxOpenViseme = Math.max(0, 1.0 - speechJaw * 0.5);
    const openSum = visemes.aa + visemes.oh;
    if (openSum > maxOpenViseme && openSum > 1e-6) {
      const s = maxOpenViseme / openSum;
      visemes.aa *= s;
      visemes.oh *= s;
    }
  }

  return { blendshapes: out, visemes: clampVisemeSum(visemes, 1.0) };
}

/**
 * Layer 1 + Layer 2: Continuous Affect -> ARKit-52 blender.
 * Combines 24x4 PAD+Rapport Mood Floor with intensity-scaled reactive emotion peaks,
 * smoothed by pole-clamped Second-Order Dynamics for FPS-invariant transitions.
 */
export class PadToArkitBlender {
  private readonly dynamics: SecondOrderDynamics[] = ARKIT_52_NAMES.map(
    () => new SecondOrderDynamics(3.2, 0.95, 0),
  );

  reset(): void {
    for (let i = 0; i < this.dynamics.length; i++) {
      this.dynamics[i].reset(0);
    }
  }

  step(
    affect: BehaviorAffectSignal | null | undefined,
    emotion: Emotion,
    emotionIntensity: number,
    extraDeltas: Partial<Record<ArkitBlendshapeName, number>> | null,
    dtSec: number,
  ): ArkitBlendshapeMap {
    const dt = clampRange(dtSec, 0, 0.05);
    const target = createZeroArkitBlendshapes();

    // 1. Mood Floor from (Pleasure, Arousal, Dominance, Rapport)
    if (affect) {
      const p = clampRange(affect.pleasure, -1, 1);
      const a = clampRange(affect.arousal, -1, 1);
      const d = clampRange(affect.dominance, -1, 1);
      const rCentered = clampRange(affect.rapport, 0, 1) - 0.5;

      for (let i = 0; i < PAD_ARKIT_MATRIX.length; i++) {
        const [name, wp, wa, wd, wr] = PAD_ARKIT_MATRIX[i];
        const raw = p * wp + a * wa + d * wd + rCentered * wr;
        if (raw > 0) {
          target[name] = clamp01(target[name] + raw);
        }
      }

      if (affect.tsundereActive) {
        target.browDownLeft = clamp01(target.browDownLeft + 0.16);
        target.browDownRight = clamp01(target.browDownRight + 0.16);
        target.mouthPucker = clamp01(target.mouthPucker + 0.14);
        target.cheekSquintLeft = clamp01(target.cheekSquintLeft + 0.14);
        target.cheekSquintRight = clamp01(target.cheekSquintRight + 0.14);
      }
    }

    // 2. Reactive Emotion Peaks (scaled by intensity; dedicated gentle profile for 'smile')
    const isGentleSmile = emotion === 'smile';
    const canonical = normalizeEmotion(emotion);
    const peaks = isGentleSmile ? GENTLE_SMILE_PEAKS : CANONICAL_EMOTION_PEAKS[canonical];
    const intensity = clamp01(emotionIntensity);
    for (const [k, delta] of Object.entries(peaks)) {
      if (typeof delta !== 'number') continue;
      const key = k as ArkitBlendshapeName;
      target[key] = clamp01(target[key] + delta * intensity);
    }

    // Keep eyelids alert and non-sleepy during GENTLE SMILE even under high PAD rapport/dominance
    if (isGentleSmile) {
      target.cheekSquintLeft = Math.min(target.cheekSquintLeft, 0.18);
      target.cheekSquintRight = Math.min(target.cheekSquintRight, 0.18);
      target.eyeSquintLeft = Math.min(target.eyeSquintLeft, 0.08);
      target.eyeSquintRight = Math.min(target.eyeSquintRight, 0.08);
    }

    // 3. Optional extra additive deltas (e.g., Layer 4 touch reaction)
    if (extraDeltas) {
      for (const [k, delta] of Object.entries(extraDeltas)) {
        if (typeof delta !== 'number') continue;
        const key = k as ArkitBlendshapeName;
        target[key] = clamp01(target[key] + delta);
      }
    }

    // 4. Layer 2: Pole-clamped Second-Order Dynamics (FPS-invariant settling across 30/60/120 FPS)
    const next = createZeroArkitBlendshapes();
    for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
      const key = ARKIT_52_NAMES[i];
      next[key] = clamp01(this.dynamics[i].step(dt, target[key]));
    }

    return next;
  }
}
