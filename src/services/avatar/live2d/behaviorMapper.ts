import type { CharacterPose, Emotion } from '../../../types/amadeus';
import { clampVisemeSum } from '../padToArkitBlender.ts';
import { clamp01, clampRange, type BehaviorFrame, type TouchZone } from '../types.ts';

export interface Live2DBehaviorMappingOptions {
  /** Extra cheek blush boost from Rapport / tsundere state (0..1). */
  tsundereActive?: boolean;
  /** Optional model LipSync group parameter IDs from .model3.json (default: ['ParamMouthOpenY']). */
  lipSyncParamIds?: readonly string[];
  /** Optional model EyeBlink group parameter IDs from .model3.json (default: ['ParamEyeLOpen', 'ParamEyeROpen']). */
  eyeBlinkParamIds?: readonly string[];
}

/**
 * Projects a deterministic 60 FPS `BehaviorFrame` (AvatarBehaviorEngine + SpeechToFaceRegistry)
 * onto standard Live2D Cubism 4/5 parameters (compatible with Linaqruf/kurisu-04, kurisu-08, and community models).
 *
 * Enforces:
 * - Viseme sum <= 1.0 & mandibular exclusivity (never double-opens mouth from visemes + jawOpen).
 * - Smooth ranges matching Cubism standard parameter bounds (`ParamAngleX` -30..30, `ParamEyeLOpen` 0..1, etc.).
 */
export function mapBehaviorFrameToCubismParams(
  frame: BehaviorFrame,
  options: Live2DBehaviorMappingOptions = {},
): Record<string, number> {
  const b = frame.blendshapes;
  const clampedVisemes = clampVisemeSum(frame.visemes, 1.0);
  const visemeOpen =
    clampedVisemes.aa * 0.95 +
    clampedVisemes.oh * 0.78 +
    clampedVisemes.ee * 0.45 +
    clampedVisemes.ih * 0.36 +
    clampedVisemes.ou * 0.48;

  // Mandibular exclusivity: when active visemes drive the mouth, use visemeOpen; otherwise use ARKit jawOpen
  const jawFallback = clamp01(b.jawOpen);
  const rawMouthOpen = visemeOpen > 0.04 ? visemeOpen : Math.max(jawFallback, frame.voiceAmp * 0.65);
  const mouthOpenY = clamp01(rawMouthOpen);

  // Mouth form: -1 (frown/pucker/ou) .. 0 (neutral) .. +1 (smile/ee/ih)
  const smile = clamp01((b.mouthSmileLeft + b.mouthSmileRight) * 0.5);
  const frown = clamp01((b.mouthFrownLeft + b.mouthFrownRight) * 0.5);
  const pucker = clamp01(Math.max(b.mouthPucker, b.mouthFunnel * 0.75, clampedVisemes.ou * 0.7, clampedVisemes.oh * 0.45));
  const spread = clamp01(Math.max(clampedVisemes.ee * 0.65, clampedVisemes.ih * 0.55));
  const mouthForm = clampRange(smile * 0.9 + spread * 0.45 - frown * 0.85 - pucker * 0.65, -1, 1);

  // Eyes: 1 = open, 0 = closed (inverted from ARKit eyeBlink)
  const eyeLOpen = clamp01(1 - clamp01(Math.max(frame.eyes.blinkLeft, b.eyeBlinkLeft)));
  const eyeROpen = clamp01(1 - clamp01(Math.max(frame.eyes.blinkRight, b.eyeBlinkRight)));
  const eyeLSmile = clamp01(Math.max(b.cheekSquintLeft * 0.7, smile * 0.55));
  const eyeRSmile = clamp01(Math.max(b.cheekSquintRight * 0.7, smile * 0.55));

  // Eyebrows
  const browLY = clampRange(b.browInnerUp * 0.7 + b.browOuterUpLeft * 0.6 - b.browDownLeft * 0.95, -1, 1);
  const browRY = clampRange(b.browInnerUp * 0.7 + b.browOuterUpRight * 0.6 - b.browDownRight * 0.95, -1, 1);
  const browLAngle = clampRange(b.browInnerUp * 0.5 - b.browDownLeft * 0.8, -1, 1);
  const browRAngle = clampRange(b.browInnerUp * 0.5 - b.browDownRight * 0.8, -1, 1);

  // Head & Body angles (Cubism standard degrees: AngleX/Y/Z in [-30, 30], BodyAngle in [-10, 10])
  const angleX = clampRange(frame.head.yawDeg * 1.35, -30, 30);
  const angleY = clampRange(frame.head.pitchDeg * 1.35, -30, 30);
  const angleZ = clampRange(frame.head.rollDeg * 1.35, -30, 30);
  const bodyAngleX = clampRange(frame.posture.spineYawDeg * 1.2 + frame.head.yawDeg * 0.22, -10, 10);
  const bodyAngleY = clampRange(frame.posture.spinePitchDeg * 1.15, -10, 10);
  const bodyAngleZ = clampRange(frame.posture.shoulderRollDeg * 1.25 + frame.posture.hairSway * 2.4, -10, 10);

  // Cheek blush from tsundere / touch reaction / happy squint
  const touchBlush =
    frame.touchReaction && (frame.touchReaction.zone === 'cheek' || frame.touchReaction.zone === 'head' || frame.touchReaction.zone === 'hair')
      ? frame.touchReaction.intensity * (frame.touchReaction.tier === 'guarded' ? 0.25 : 0.75)
      : 0;
  const cheek = clamp01(
    Math.max(
      touchBlush,
      options.tsundereActive ? 0.55 : 0,
      b.cheekPuff * 0.35 + (b.cheekSquintLeft + b.cheekSquintRight) * 0.2,
    ),
  );

  const params: Record<string, number> = {
    ParamAngleX: angleX,
    ParamAngleY: angleY,
    ParamAngleZ: angleZ,
    ParamBodyAngleX: bodyAngleX,
    ParamBodyAngleY: bodyAngleY,
    ParamBodyAngleZ: bodyAngleZ,
    ParamEyeLOpen: eyeLOpen,
    ParamEyeROpen: eyeROpen,
    ParamEyeLSmile: eyeLSmile,
    ParamEyeRSmile: eyeRSmile,
    ParamEyeBallX: clampRange(frame.gaze.normX, -1, 1),
    ParamEyeBallY: clampRange(frame.gaze.normY, -1, 1),
    ParamBrowLY: browLY,
    ParamBrowRY: browRY,
    ParamBrowLAngle: browLAngle,
    ParamBrowRAngle: browRAngle,
    ParamBrowLForm: browLAngle,
    ParamBrowRForm: browRAngle,
    ParamMouthOpenY: mouthOpenY,
    ParamMouthForm: mouthForm,
    ParamCheek: cheek,
    ParamBreath: clamp01(frame.posture.breath),
  };

  // Honor custom LipSync group parameter IDs declared in .model3.json if present
  if (options.lipSyncParamIds) {
    for (let i = 0; i < options.lipSyncParamIds.length; i++) {
      const id = options.lipSyncParamIds[i];
      if (id && !(id in params)) {
        params[id] = mouthOpenY;
      }
    }
  }
  if (options.eyeBlinkParamIds) {
    const avgOpen = (eyeLOpen + eyeROpen) * 0.5;
    for (let i = 0; i < options.eyeBlinkParamIds.length; i++) {
      const id = options.eyeBlinkParamIds[i];
      if (id && !(id in params)) {
        params[id] = avgOpen;
      }
    }
  }

  return params;
}

const EMOTION_EXPR_KEYWORDS: Record<Emotion, readonly string[]> = {
  neutral: ['neutral', 'default', 'normal', 'idle'],
  happy: ['happy', 'smile', 'pleased', 'joy', 'giggle', 'laugh'],
  smile: ['smile', 'happy', 'pleased', 'giggle', 'joy'],
  wink: ['wink', 'playful', 'smug', 'happy'],
  sad: ['sad', 'down', 'cry', 'sorrow', 'melancholy', 'lonely'],
  holding_back_tears: ['cry', 'tear', 'sad', 'sorrow', 'worried'],
  annoyed: ['annoyed', 'irritated', 'pout', 'angry', 'tsun'],
  stern: ['stern', 'serious', 'angry', 'glare', 'frown'],
  serious: ['serious', 'stern', 'focused', 'thinking'],
  disdain: ['disdain', 'glare', 'annoyed', 'smug', 'frown'],
  blushing: ['blush', 'flustered', 'shy', 'embarrassed', 'tere'],
  flustered: ['flustered', 'blush', 'shy', 'embarrassed', 'tere'],
  tsundere: ['flustered', 'blush', 'pout', 'annoyed', 'tsun'],
  surprised: ['surprised', 'shock', 'wow', 'startled', 'ready'],
  thinking: ['thinking', 'think', 'curious', 'ponder', 'hmm', 'serious'],
  analytical: ['analytical', 'thinking', 'serious', 'focused'],
  puzzled: ['puzzled', 'curious', 'thinking', 'confused'],
  smug: ['smug', 'confident', 'wink', 'pleased', 'grin'],
  worried: ['worried', 'anxious', 'nervous', 'troubled', 'sad'],
  desperate: ['desperate', 'worried', 'cry', 'shock', 'sad'],
  eyes_closed: ['close', 'sleep', 'sigh', 'relaxed', 'calm'],
  look_side: ['side', 'shy', 'flustered', 'avert', 'glance'],
};

/**
 * Fuzzy-matches an OpenAmadeus `Emotion` to the best available `.exp3.json` expression name in the loaded model.
 * Returns `null` when neutral or no expression matches cleanly.
 */
export function resolveLive2DExpressionForEmotion(
  emotion: Emotion,
  availableExpressions: readonly string[],
): string | null {
  if (!availableExpressions.length || emotion === 'neutral') return null;
  const keywords = EMOTION_EXPR_KEYWORDS[emotion] ?? [];
  for (let k = 0; k < keywords.length; k++) {
    const kw = keywords[k];
    for (let i = 0; i < availableExpressions.length; i++) {
      const name = availableExpressions[i];
      if (name.toLowerCase().includes(kw)) {
        return name;
      }
    }
  }
  return null;
}

/**
 * Picks a motion group name from `.model3.json` for a TouchZone tap or Idle/Pose trigger.
 */
export function resolveLive2DMotionGroup(
  trigger: { kind: 'touch'; zone: TouchZone } | { kind: 'idle' } | { kind: 'pose'; pose: CharacterPose },
  availableGroups: readonly string[],
): string | null {
  if (!availableGroups.length) return null;
  const lowerMap = new Map(availableGroups.map((g) => [g.toLowerCase(), g]));

  const pickFirst = (candidates: readonly string[]): string | null => {
    for (let i = 0; i < candidates.length; i++) {
      const exact = lowerMap.get(candidates[i]);
      if (exact) return exact;
    }
    for (let i = 0; i < candidates.length; i++) {
      const needle = candidates[i];
      for (let j = 0; j < availableGroups.length; j++) {
        if (availableGroups[j].toLowerCase().includes(needle)) {
          return availableGroups[j];
        }
      }
    }
    return null;
  };

  if (trigger.kind === 'idle') {
    return pickFirst(['idle', 'wait', 'breath']);
  }
  if (trigger.kind === 'pose') {
    return trigger.pose === 'crossed_arms' ? pickFirst(['crossed', 'arm', 'pose', 'tapbody']) : null;
  }
  switch (trigger.zone) {
    case 'head':
    case 'hair':
      return pickFirst(['taphead', 'head', 'flickhead', 'tap']);
    case 'face':
    case 'cheek':
      return pickFirst(['tapface', 'face', 'cheek', 'taphead', 'tap']);
    case 'hand':
      return pickFirst(['taphand', 'hand', 'tapbody', 'tap']);
    default:
      return pickFirst(['tapbody', 'body', 'flick', 'tap']);
  }
}
