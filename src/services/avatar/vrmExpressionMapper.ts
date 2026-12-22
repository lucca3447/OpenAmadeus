import { clampVisemeSum } from './padToArkitBlender.ts';
import {
  ARKIT_52_NAMES,
  clamp01,
  VRM_VISEME_NAMES,
  type ArkitBlendshapeName,
  type BehaviorFrame,
} from './types.ts';

export const VRM_EMOTION_PRESETS = ['happy', 'angry', 'sad', 'relaxed', 'surprised', 'neutral'] as const;
export type VrmEmotionPreset = (typeof VRM_EMOTION_PRESETS)[number];

/**
 * Conservative caps for VRoid/standard 5-preset VRM models (non-ARKit):
 * Full-weight VRoid presets bake wide-open mouths (`happy` -> `^▽^`, `angry` -> open snarl,
 * `surprised` -> permanent `O`) and force eyes shut, which makes the mouth appear frozen open.
 */
export const VRM_PRESET_CAPS: Record<Exclude<VrmEmotionPreset, 'neutral'>, number> = {
  happy: 0.30,
  angry: 0.26,
  sad: 0.34,
  surprised: 0.24,
  relaxed: 0.26,
};

export interface VrmExpressionCapability {
  hasArkit: boolean;
  hasSplitBlink: boolean;
  hasCombinedBlink: boolean;
  hasVisemes: boolean;
  arkitKeyMap: Partial<Record<ArkitBlendshapeName, string>>;
  availableLowerMap: Map<string, string>;
}

const ARKIT_LOWER_TO_CANONICAL = new Map<string, ArkitBlendshapeName>(
  ARKIT_52_NAMES.map((name) => [name.toLowerCase(), name]),
);

const ARKIT_BLINK_KEYS = new Set<ArkitBlendshapeName>(['eyeBlinkLeft', 'eyeBlinkRight']);
const ARKIT_LOOK_KEYS = new Set<ArkitBlendshapeName>([
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
]);

/**
 * Inspects a VRM's available expression names (normalized across VRM 0.x and VRM 1.0 by @pixiv/three-vrm)
 * to determine whether ARKit-52 Perfect Sync or standard 5-viseme/preset projection should be used.
 */
export function detectVrmExpressionCapability(
  availableNames: Iterable<string>,
): VrmExpressionCapability {
  const availableLowerMap = new Map<string, string>();
  const arkitKeyMap: Partial<Record<ArkitBlendshapeName, string>> = {};
  let arkitCount = 0;

  for (const raw of availableNames) {
    if (!raw) continue;
    const lower = raw.toLowerCase();
    if (!availableLowerMap.has(lower)) {
      availableLowerMap.set(lower, raw);
    }
    const canonical = ARKIT_LOWER_TO_CANONICAL.get(lower);
    if (canonical && !arkitKeyMap[canonical]) {
      arkitKeyMap[canonical] = raw;
      arkitCount += 1;
    }
  }

  const hasSplitBlink =
    availableLowerMap.has('blinkleft') && availableLowerMap.has('blinkright');
  const hasCombinedBlink = availableLowerMap.has('blink');
  const hasVisemes = VRM_VISEME_NAMES.some((v) => availableLowerMap.has(v));

  return {
    hasArkit: arkitCount >= 12,
    hasSplitBlink,
    hasCombinedBlink,
    hasVisemes,
    arkitKeyMap,
    availableLowerMap,
  };
}

/**
 * Maps a deterministic 60 FPS `BehaviorFrame` into VRM expression weights compatible with
 * both VRM 0.x (5 visemes + 5 presets) and VRM 1.0 (ARKit-52 Perfect Sync + standard presets).
 * Enforces viseme sum <= 1.0, mandibular exclusivity (never sums jawOpen with aa/oh),
 * and calibrated VRoid preset caps so mouths never lock open after speech.
 */
export function resolveVrmExpressionWeights(
  frame: BehaviorFrame,
  capability: VrmExpressionCapability,
): Record<string, number> {
  const weights: Record<string, number> = {};
  const setIfPresent = (lowerKey: string, value: number) => {
    const actual = capability.availableLowerMap.get(lowerKey);
    if (actual) {
      weights[actual] = clamp01(value);
    }
  };

  // Explicitly zero standard emotion presets first so nothing lingers across transitions
  setIfPresent('happy', 0);
  setIfPresent('angry', 0);
  setIfPresent('sad', 0);
  setIfPresent('surprised', 0);
  setIfPresent('relaxed', 0);

  // 1. Clamped 5 VRM visemes (sum <= 1.0); guaranteed 0 when not speaking
  const clampedVisemes = clampVisemeSum(frame.visemes, 1.0);
  const visemeJawSum = clampedVisemes.aa + clampedVisemes.oh;
  const totalViseme =
    clampedVisemes.aa +
    clampedVisemes.ih +
    clampedVisemes.ou +
    clampedVisemes.ee +
    clampedVisemes.oh;

  for (let i = 0; i < VRM_VISEME_NAMES.length; i++) {
    const v = VRM_VISEME_NAMES[i];
    setIfPresent(v, clampedVisemes[v]);
  }

  // 2. Blinks (split preferred, combined fallback)
  if (capability.hasSplitBlink) {
    setIfPresent('blinkleft', frame.eyes.blinkLeft);
    setIfPresent('blinkright', frame.eyes.blinkRight);
  } else if (capability.hasCombinedBlink) {
    setIfPresent('blink', Math.max(frame.eyes.blinkLeft, frame.eyes.blinkRight));
  }

  // 3. LookAt expression channels (fallback when VRM lookAt uses expressions)
  const gx = frame.gaze.normX;
  const gy = frame.gaze.normY;
  setIfPresent('lookright', gx > 0 ? gx : 0);
  setIfPresent('lookleft', gx < 0 ? -gx : 0);
  setIfPresent('lookup', gy > 0 ? gy : 0);
  setIfPresent('lookdown', gy < 0 ? -gy : 0);

  // 4. ARKit-52 Perfect Sync vs Standard VRM Emotion Presets
  const b = frame.blendshapes;
  if (capability.hasArkit) {
    for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
      const name = ARKIT_52_NAMES[i];
      const modelKey = capability.arkitKeyMap[name];
      if (!modelKey) continue;
      if (ARKIT_BLINK_KEYS.has(name) && (capability.hasSplitBlink || capability.hasCombinedBlink)) {
        continue;
      }
      if (ARKIT_LOOK_KEYS.has(name)) {
        continue;
      }
      if (name === 'jawOpen' && capability.hasVisemes && visemeJawSum > 0.04) {
        weights[modelKey] = 0;
        continue;
      }
      weights[modelKey] = clamp01(b[name]);
    }
    return weights;
  }

  // Standard VRM 0.x / VRoid preset projection: winner-take-all + conservative caps
  const smile = (b.mouthSmileLeft + b.mouthSmileRight) * 0.5;
  const cheek = (b.cheekSquintLeft + b.cheekSquintRight) * 0.5;
  const browDown = (b.browDownLeft + b.browDownRight) * 0.5;
  const frown = (b.mouthFrownLeft + b.mouthFrownRight) * 0.5;
  const sneer = (b.noseSneerLeft + b.noseSneerRight) * 0.5;
  const eyeWide = (b.eyeWideLeft + b.eyeWideRight) * 0.5;
  const browOuterUp = (b.browOuterUpLeft + b.browOuterUpRight) * 0.5;

  const candidates: Array<{ key: Exclude<VrmEmotionPreset, 'neutral'>; score: number }> = [
    { key: 'happy', score: clamp01(smile * 0.75 + cheek * 0.25) },
    { key: 'angry', score: clamp01(browDown * 0.72 + sneer * 0.3 + frown * 0.2) },
    { key: 'sad', score: clamp01(b.browInnerUp * 0.65 + frown * 0.55 - smile * 0.35) },
    { key: 'surprised', score: clamp01(eyeWide * 0.68 + browOuterUp * 0.4 + b.browInnerUp * 0.15) },
    { key: 'relaxed', score: clamp01(Math.max(0, smile * 0.38 - browDown * 0.45 - eyeWide * 0.45)) },
  ];

  // Pick single dominant preset so multiple VRoid presets never stack and force the mouth open
  let best = candidates[0];
  for (let i = 1; i < candidates.length; i++) {
    if (candidates[i].score > best.score) best = candidates[i];
  }

  if (best.score > 0.08) {
    // Attenuate mouth-deforming VRoid presets further while actively speaking so visemes stay crisp
    const speechScale = totalViseme > 0.04 ? 0.35 : 1.0;
    const capped = Math.min(VRM_PRESET_CAPS[best.key], best.score * VRM_PRESET_CAPS[best.key]);
    setIfPresent(best.key, capped * speechScale);
  }

  // If the model has jawOpen without 5 visemes, drive jawOpen cleanly
  if (!capability.hasVisemes && capability.arkitKeyMap.jawOpen) {
    weights[capability.arkitKeyMap.jawOpen] = clamp01(b.jawOpen);
  }

  return weights;
}
