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
): FacialArbitrationResult {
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
    const rawEyeSquintL = clamp01(b.eyeSquintLeft);
    const rawCheekSquintL = clamp01(b.cheekSquintLeft);
    const rawEyeSquintR = clamp01(b.eyeSquintRight);
    const rawCheekSquintR = clamp01(b.cheekSquintRight);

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
      if (name === 'jawOpen') {
        if (capability.hasVisemes && visemeJawSum > 0.04) {
          weights[modelKey] = 0;
          appliedJawOpen = 0;
        } else {
          appliedJawOpen = clamp01(b.jawOpen);
          weights[modelKey] = appliedJawOpen;
        }
        continue;
      }

      let val = clamp01(b[name]);
      if (name === 'eyeSquintLeft' || name === 'cheekSquintLeft') {
        val *= squintScaleL;
      } else if (name === 'eyeSquintRight' || name === 'cheekSquintRight') {
        val *= squintScaleR;
      } else if (name === 'eyeBlinkLeft') {
        val = effectiveBlinkL;
      } else if (name === 'eyeBlinkRight') {
        val = effectiveBlinkR;
      } else if (EMOTIONAL_MOUTH_SET.has(name) && speechActivity > 0.01) {
        // Ensure emotional mouth channels respect soft ducking even if a raw frame bypassed blender
        val = Math.min(val, val * emoMouthScale + (1 - emoMouthScale) * 0.35);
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
