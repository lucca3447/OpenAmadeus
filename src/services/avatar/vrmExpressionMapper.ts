import { arbitrateVrmExpressionWeights } from './facialArbitrator.ts';
import {
  ARKIT_52_NAMES,
  VRM_VISEME_NAMES,
  type ArkitBlendshapeName,
  type BehaviorFrame,
} from './types.ts';

export {
  arbitrateVrmExpressionWeights,
  DEFAULT_ARKIT_SAFETY_CAPS,
  type ArkitSafetyCaps,
  type FacialArbitrationMetrics,
  type FacialArbitrationOptions,
  type FacialArbitrationResult,
} from './facialArbitrator.ts';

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
  relaxed: 0.18,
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
 * Delegates to Layer 5 `arbitrateVrmExpressionWeights` (T4 facial arbitration).
 */
export function resolveVrmExpressionWeights(
  frame: BehaviorFrame,
  capability: VrmExpressionCapability,
  options?: import('./facialArbitrator.ts').FacialArbitrationOptions,
): Record<string, number> {
  return arbitrateVrmExpressionWeights(frame, capability, options).weights;
}
