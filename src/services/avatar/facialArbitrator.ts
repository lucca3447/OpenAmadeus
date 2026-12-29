import { clampVisemeSum, EMOTIONAL_MOUTH_ARKIT_KEYS } from './padToArkitBlender.ts';
import {
  ARKIT_52_NAMES,
  clamp01,
  clampRange,
  VRM_VISEME_NAMES,
  type ArkitBlendshapeName,
  type BehaviorFrame,
} from './types.ts';
import {
  VRM_PRESET_CAPS,
  type VrmEmotionPreset,
  type VrmExpressionCapability,
} from './vrmExpressionMapper.ts';

export interface FacialArbitrationMetrics {
  eyelidLoadLeft: number;
  eyelidLoadRight: number;
  maxEyelidLoad: number;
  mandibleLoad: number;
  emoMouthScale: number;
  speechActivity: number;
}

export interface FacialArbitrationResult {
  weights: Record<string, number>;
  metrics: FacialArbitrationMetrics;
}

export type ArkitSafetyCaps = Partial<Record<ArkitBlendshapeName, number>>;

export interface FacialArbitrationOptions {
  /** Optional per-channel ARKit-52 safety cap overrides (merged over DEFAULT_ARKIT_SAFETY_CAPS). */
  arkitCaps?: ArkitSafetyCaps;
}

/**
 * Default per-channel ARKit-52 safety ceilings (Etapa 4.5D):
 * Prevents extreme mesh distortion at 1.0 on BYOM models converted via Blender/HANA_Tool
 * while preserving `eyeBlinkLeft/Right = 1.0` for full eye closure.
 */
export const DEFAULT_ARKIT_SAFETY_CAPS: Readonly<Record<ArkitBlendshapeName, number>> = {
  // Eyes: full blink closure preserved; squint capped to avoid sleepy/clipped lids
  eyeBlinkLeft: 1.0,
  eyeBlinkRight: 1.0,
  eyeLookDownLeft: 1.0,
  eyeLookDownRight: 1.0,
  eyeLookInLeft: 1.0,
  eyeLookInRight: 1.0,
  eyeLookOutLeft: 1.0,
  eyeLookOutRight: 1.0,
  eyeLookUpLeft: 1.0,
  eyeLookUpRight: 1.0,
  eyeSquintLeft: 0.42,
  eyeSquintRight: 0.42,
  eyeWideLeft: 0.78,
  eyeWideRight: 0.78,
  // Brows
  browDownLeft: 0.70,
  browDownRight: 0.70,
  browInnerUp: 0.75,
  browOuterUpLeft: 0.65,
  browOuterUpRight: 0.65,
  // Cheeks & nose
  cheekPuff: 0.50,
  cheekSquintLeft: 0.42,
  cheekSquintRight: 0.42,
  noseSneerLeft: 0.45,
  noseSneerRight: 0.45,
  // Jaw
  jawOpen: 0.85,
  jawForward: 0.45,
  jawLeft: 0.45,
  jawRight: 0.45,
  // Mouth
  mouthClose: 0.70,
  mouthDimpleLeft: 0.60,
  mouthDimpleRight: 0.60,
  mouthFrownLeft: 0.55,
  mouthFrownRight: 0.55,
  mouthFunnel: 0.65,
  mouthLeft: 0.55,
  mouthRight: 0.55,
  mouthLowerDownLeft: 0.60,
  mouthLowerDownRight: 0.60,
  mouthPressLeft: 0.60,
  mouthPressRight: 0.60,
  mouthPucker: 0.65,
  mouthRollLower: 0.55,
  mouthRollUpper: 0.55,
  mouthShrugLower: 0.60,
  mouthShrugUpper: 0.60,
  mouthSmileLeft: 0.72,
  mouthSmileRight: 0.72,
  mouthStretchLeft: 0.55,
  mouthStretchRight: 0.55,
  mouthUpperUpLeft: 0.60,
  mouthUpperUpRight: 0.60,
  tongueOut: 0.60,
};

function resolveArkitCap(name: ArkitBlendshapeName, overrides?: ArkitSafetyCaps): number {
  const custom = overrides?.[name];
  if (typeof custom === 'number' && Number.isFinite(custom)) {
    return clamp01(custom);
  }
  return DEFAULT_ARKIT_SAFETY_CAPS[name];
}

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
const EMOTIONAL_MOUTH_SET = new Set<ArkitBlendshapeName>(EMOTIONAL_MOUTH_ARKIT_KEYS);

const PRESET_MANDIBLE_FACTOR: Record<Exclude<VrmEmotionPreset, 'neutral'>, number> = {
  surprised: 0.55,
  happy: 0.35,
  angry: 0.30,
  sad: 0.15,
  relaxed: 0.10,
};

const PRESET_EYELID_FACTOR: Record<Exclude<VrmEmotionPreset, 'neutral'>, number> = {
  happy: 0.35,
  relaxed: 0.35,
  angry: 0.12,
  sad: 0.15,
  surprised: 0.0,
};

/**
 * Layer 5: Deterministic T4 Facial Arbitrator for both VRM 0.x and VRM 1.0 (ARKit-52).
 *
 * Guarantees:
 * - Gaze-coupled upper-eyelid droop (`lidDroop`) merged without exceeding 1.00
 * - Software `overrideBlink='blend'` emulation: blinks close the eye cleanly while attenuating
 *   conflicting squint/eye-closing emotion weights so effective eyelid load stays <= 1.00
 * - Emotional mouth soft ducking (`emo_mouth_scale = 1 - 0.65 * speech_activity`) across both
 *   ARKit-52 channels and VRM 0.x presets
 * - Strict mandibular exclusivity and ceiling <= 1.00 across `jawOpen`, `aa`/`oh`, and presets
 */
export function arbitrateVrmExpressionWeights(
  frame: BehaviorFrame,
  capability: VrmExpressionCapability,
  options?: FacialArbitrationOptions,
): FacialArbitrationResult {
  const arkitCaps = options?.arkitCaps;
  const weights: Record<string, number> = {};
  const setIfPresent = (lowerKey: string, value: number) => {
    const actual = capability.availableLowerMap.get(lowerKey);
    if (actual) {
      weights[actual] = clamp01(value);
    }
  };

  // Zero standard presets first so nothing lingers across transitions
  setIfPresent('happy', 0);
  setIfPresent('angry', 0);
  setIfPresent('sad', 0);
  setIfPresent('surprised', 0);
  setIfPresent('relaxed', 0);

  // 1. Clamped 5 VRM visemes (sum <= 1.0)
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

  const speechActivity = clamp01(Math.max(totalViseme, frame.voiceAmp, visemeJawSum));
  const emoMouthScale = 1 - 0.65 * speechActivity;

  // 2. Eyelid arbitration: blink + gaze-coupled droop (effectiveBlink <= 1.00)
  const lidDroop = clampRange(
    frame.eyes.lidDroop !== undefined ? frame.eyes.lidDroop : Math.max(0, frame.eyes.lidSaccade),
    0,
    0.25,
  );
  const rawBlinkL = clamp01(frame.eyes.blinkLeft);
  const rawBlinkR = clamp01(frame.eyes.blinkRight);
  const effectiveBlinkL = clamp01(rawBlinkL + lidDroop * (1 - rawBlinkL));
  const effectiveBlinkR = clamp01(rawBlinkR + lidDroop * (1 - rawBlinkR));
  const maxEffectiveBlink = Math.max(effectiveBlinkL, effectiveBlinkR);

  if (capability.hasSplitBlink) {
    setIfPresent('blinkleft', effectiveBlinkL);
    setIfPresent('blinkright', effectiveBlinkR);
  } else if (capability.hasCombinedBlink) {
    setIfPresent('blink', maxEffectiveBlink);
  }

  // 3. LookAt expression channels (fallback when VRM lookAt uses expressions)
  const gx = frame.gaze.normX;
  const gy = frame.gaze.normY;
  setIfPresent('lookright', gx > 0 ? gx : 0);
  setIfPresent('lookleft', gx < 0 ? -gx : 0);
  setIfPresent('lookup', gy > 0 ? gy : 0);
  setIfPresent('lookdown', gy < 0 ? -gy : 0);

  // 4. ARKit-52 Perfect Sync path (VRM 1.0 / ARKit rigs)
  const b = frame.blendshapes;
  if (capability.hasArkit) {
    // Software overrideBlink='blend': scale down eye-closing squints while blinking so eyelid load <= 1.00
    const leftAvail = Math.max(0, 1.0 - effectiveBlinkL);
    const rightAvail = Math.max(0, 1.0 - effectiveBlinkR);
    const rawEyeSquintL = Math.min(clamp01(b.eyeSquintLeft), resolveArkitCap('eyeSquintLeft', arkitCaps));
    const rawCheekSquintL = Math.min(clamp01(b.cheekSquintLeft), resolveArkitCap('cheekSquintLeft', arkitCaps));
    const rawEyeSquintR = Math.min(clamp01(b.eyeSquintRight), resolveArkitCap('eyeSquintRight', arkitCaps));
    const rawCheekSquintR = Math.min(clamp01(b.cheekSquintRight), resolveArkitCap('cheekSquintRight', arkitCaps));

    const squintLoadL = rawEyeSquintL * 0.35 + rawCheekSquintL * 0.25;
    const squintScaleL = squintLoadL > leftAvail && squintLoadL > 1e-6 ? leftAvail / squintLoadL : 1.0;
    const squintLoadR = rawEyeSquintR * 0.35 + rawCheekSquintR * 0.25;
    const squintScaleR = squintLoadR > rightAvail && squintLoadR > 1e-6 ? rightAvail / squintLoadR : 1.0;

    let appliedJawOpen = 0;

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
      const channelCap = resolveArkitCap(name, arkitCaps);
      if (name === 'jawOpen') {
        if (capability.hasVisemes && visemeJawSum > 0.04) {
          weights[modelKey] = 0;
          appliedJawOpen = 0;
        } else {
          appliedJawOpen = Math.min(clamp01(b.jawOpen), channelCap);
          weights[modelKey] = appliedJawOpen;
        }
        continue;
      }

      let val = Math.min(clamp01(b[name]), channelCap);
      if (name === 'eyeSquintLeft' || name === 'cheekSquintLeft') {
        val *= squintScaleL;
      } else if (name === 'eyeSquintRight' || name === 'cheekSquintRight') {
        val *= squintScaleR;
      } else if (name === 'eyeBlinkLeft') {
        val = Math.min(effectiveBlinkL, channelCap);
      } else if (name === 'eyeBlinkRight') {
        val = Math.min(effectiveBlinkR, channelCap);
      } else if (EMOTIONAL_MOUTH_SET.has(name) && speechActivity > 0.01) {
        // Enforce soft ducking ceiling (1 - 0.65 * speech_activity) without double-attenuating pre-ducked frames
        val = Math.min(val, channelCap * emoMouthScale);
      }

      weights[modelKey] = clamp01(val);
    }

    const eyelidLoadLeft = clamp01(effectiveBlinkL + squintLoadL * squintScaleL);
    const eyelidLoadRight = clamp01(effectiveBlinkR + squintLoadR * squintScaleR);
    const mandibleLoad = clamp01(Math.max(visemeJawSum, appliedJawOpen));

    return {
      weights,
      metrics: {
        eyelidLoadLeft,
        eyelidLoadRight,
        maxEyelidLoad: Math.max(eyelidLoadLeft, eyelidLoadRight),
        mandibleLoad,
        emoMouthScale,
        speechActivity,
      },
    };
  }

  // 5. Standard VRM 0.x / VRoid preset projection: winner-take-all + calibrated caps + T4 ceilings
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

  let best = candidates[0];
  for (let i = 1; i < candidates.length; i++) {
    if (candidates[i].score > best.score) best = candidates[i];
  }

  let appliedPresetWeight = 0;
  let presetEyeFactor = 0;
  let presetMandibleFactor = 0;

  if (best.score > 0.08) {
    presetEyeFactor = PRESET_EYELID_FACTOR[best.key];
    presetMandibleFactor = PRESET_MANDIBLE_FACTOR[best.key];

    const baseCapped = Math.min(VRM_PRESET_CAPS[best.key], best.score * VRM_PRESET_CAPS[best.key]);
    // Soft ducking during speech + software overrideBlink='blend' attenuation
    const blinkBlend = presetEyeFactor > 0 ? 1 - maxEffectiveBlink * 0.65 : 1.0;
    let candidateWeight = baseCapped * emoMouthScale * blinkBlend;

    // Hard ceiling <= 1.00 on effective eyelid load
    if (presetEyeFactor > 0) {
      const maxWeightForEyes = Math.max(0, (1.0 - maxEffectiveBlink) / presetEyeFactor);
      candidateWeight = Math.min(candidateWeight, maxWeightForEyes);
    }

    // Hard ceiling <= 1.00 on effective mandible load (e.g. Surprised 0.9 + 'oh' 0.80)
    if (presetMandibleFactor > 0) {
      const maxWeightForJaw = Math.max(0, (1.0 - visemeJawSum) / presetMandibleFactor);
      candidateWeight = Math.min(candidateWeight, maxWeightForJaw);
    }

    appliedPresetWeight = clamp01(candidateWeight);
    setIfPresent(best.key, appliedPresetWeight);
  }

  let fallbackJaw = 0;
  if (!capability.hasVisemes && capability.arkitKeyMap.jawOpen) {
    fallbackJaw = clamp01(b.jawOpen);
    weights[capability.arkitKeyMap.jawOpen] = fallbackJaw;
  }

  const presetEyeLoad = appliedPresetWeight * presetEyeFactor;
  const eyelidLoadLeft = clamp01(effectiveBlinkL + presetEyeLoad);
  const eyelidLoadRight = clamp01(effectiveBlinkR + presetEyeLoad);
  const mandibleLoad = clamp01(
    capability.hasVisemes
      ? visemeJawSum + appliedPresetWeight * presetMandibleFactor
      : Math.max(fallbackJaw, appliedPresetWeight * presetMandibleFactor),
  );

  return {
    weights,
    metrics: {
      eyelidLoadLeft,
      eyelidLoadRight,
      maxEyelidLoad: Math.max(eyelidLoadLeft, eyelidLoadRight),
      mandibleLoad,
      emoMouthScale,
      speechActivity,
    },
  };
}
