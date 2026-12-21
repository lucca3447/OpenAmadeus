import type { CharacterPose, Emotion } from '../../../types/amadeus';
import { clampVisemeSum } from '../padToArkitBlender.ts';
import {
  clamp01,
  clampRange,
  type BehaviorFrame,
  type NichijouIdleAction,
  type TouchRapportTier,
  type TouchZone,
} from '../types.ts';

export interface Live2DBehaviorMappingOptions {
  /** Extra cheek blush boost from Rapport / tsundere state (0..1). */
  tsundereActive?: boolean;
  /** Optional model LipSync group parameter IDs from .model3.json (default: ['ParamMouthOpenY']). */
  lipSyncParamIds?: readonly string[];
  /** Optional model EyeBlink group parameter IDs from .model3.json (default: ['ParamEyeLOpen', 'ParamEyeROpen']). */
  eyeBlinkParamIds?: readonly string[];
  /** Optional parameter IDs exposed by the loaded `.moc3` (enables direct vowel/mouth mapping when present). */
  availableParamIds?: ReadonlySet<string> | readonly string[];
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

  // Extra vowel & mouth parameters exposed by `.moc3` / `.vtube.json` (e.g. Kurisu-08-Undertone)
  if (options.availableParamIds) {
    const hasParam =
      options.availableParamIds instanceof Set
        ? (id: string) => (options.availableParamIds as ReadonlySet<string>).has(id)
        : (id: string) => (options.availableParamIds as readonly string[]).includes(id);

    const visemeSum = clamp01(
      clampedVisemes.aa + clampedVisemes.ih + clampedVisemes.ou + clampedVisemes.ee + clampedVisemes.oh,
    );
    const speechActivity = clamp01(Math.max(visemeSum, mouthOpenY));
    const roundVal = clamp01(
      Math.max(b.mouthPucker, b.mouthFunnel * 0.85, clampedVisemes.ou * 0.85, clampedVisemes.oh * 0.6),
    );
    const tongueVal = clamp01(b.tongueOut);

    // Calibrated to VTube Studio / Kurisu-08-Undertone ranges (ParamA..O: 0..0.63, ParamSilence: 0.37..1.0)
    if (hasParam('ParamA')) params.ParamA = clamp01(clampedVisemes.aa * 0.63);
    if (hasParam('ParamI')) params.ParamI = clamp01(clampedVisemes.ih * 0.63);
    if (hasParam('ParamU')) params.ParamU = clamp01(clampedVisemes.ou * 0.63);
    if (hasParam('ParamE')) params.ParamE = clamp01(clampedVisemes.ee * 0.63);
    if (hasParam('ParamO')) params.ParamO = clamp01(clampedVisemes.oh * 0.63);
    if (hasParam('ParamSilence')) params.ParamSilence = clampRange(1 - speechActivity * 0.63, 0.37, 1);
    if (hasParam('ParamRound')) params.ParamRound = roundVal;
    if (hasParam('ParamTongue')) params.ParamTongue = tongueVal;
    if (hasParam('ParamTongueOut')) params.ParamTongueOut = tongueVal;
  }

  return params;
}

function normalizeToken(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '');
}

const BLUSH_TIER_TOKENS = new Set(['blushclear', 'blushsoft', 'blushwarm']);

function isTieredBlushOverlay(name: string): boolean {
  return BLUSH_TIER_TOKENS.has(normalizeToken(name));
}

const EMOTION_EXPR_KEYWORDS: Record<Emotion, readonly string[]> = {
  neutral: ['neutral', 'default', 'normal', 'idle'],
  happy: ['pleased', 'happy', 'smile', 'laugh', 'joy', 'giggle'],
  smile: ['pleased', 'smile', 'happy', 'laugh', 'joy'],
  wink: ['wink', 'smirk', 'playful', 'pleased', 'happy'],
  sad: ['sad', 'concern', 'down', 'cry', 'sorrow', 'melancholy', 'lonely'],
  holding_back_tears: ['cry', 'tear', 'concern', 'sad', 'sorrow', 'worried'],
  annoyed: ['pout', 'annoyed', 'irritated', 'enough', 'angry', 'tsun'],
  stern: ['enough', 'stern', 'serious', 'angry', 'glare', 'frown'],
  serious: ['serious', 'listening', 'stern', 'skeptical', 'focused'],
  disdain: ['really', 'disdain', 'skeptical', 'glare', 'enough', 'annoyed', 'frown'],
  blushing: ['flustered', 'shy', 'embarrassed', 'tere', 'blush'],
  flustered: ['flustered', 'shy', 'embarrassed', 'tere', 'blush'],
  tsundere: ['pout', 'flustered', 'annoyed', 'tsun', 'blush'],
  surprised: ['surprise', 'surprised', 'shock', 'wow', 'startled'],
  thinking: ['thinking', 'think', 'skeptical', 'curious', 'ponder', 'listening'],
  analytical: ['analytical', 'listening', 'skeptical', 'thinking', 'serious', 'focused'],
  puzzled: ['puzzled', 'really', 'skeptical', 'curious', 'thinking', 'confused'],
  smug: ['smirk', 'smug', 'confident', 'wink', 'pleased', 'grin'],
  worried: ['concern', 'worried', 'anxious', 'nervous', 'troubled', 'sad'],
  desperate: ['desperate', 'concern', 'worried', 'cry', 'surprise', 'sad'],
  eyes_closed: ['quiet relief', 'relief', 'close', 'sleep', 'sigh', 'relaxed', 'calm'],
  look_side: ['side', 'flustered', 'shy', 'avert', 'glance'],
};

/**
 * Matches an OpenAmadeus `Emotion` to the best base `.exp3.json` expression in the loaded model.
 * Excludes tiered blush overlay expressions (`Blush Clear/Soft/Warm`) so they stack independently.
 */
export function resolveLive2DExpressionForEmotion(
  emotion: Emotion,
  availableExpressions: readonly string[],
  context?: { isListening?: boolean },
): string | null {
  if (!availableExpressions.length) return null;
  const facial = availableExpressions.filter((name) => !isTieredBlushOverlay(name));
  const pool = facial.length > 0 ? facial : availableExpressions;

  if (emotion === 'neutral') {
    if (context?.isListening) {
      const listening = pool.find((name) => normalizeToken(name) === 'listening');
      if (listening) return listening;
    }
    return null;
  }

  const keywords = EMOTION_EXPR_KEYWORDS[emotion] ?? [];
  for (let k = 0; k < keywords.length; k++) {
    const kw = keywords[k];
    const kwNorm = normalizeToken(kw);
    for (let i = 0; i < pool.length; i++) {
      const name = pool[i];
      if (normalizeToken(name) === kwNorm || name.toLowerCase().includes(kw)) {
        return name;
      }
    }
  }
  return null;
}

/**
 * Resolves an independent tiered blush overlay (`Blush Clear` / `Blush Soft` / `Blush Warm`)
 * stacked over the active facial expression based on `tsundereActive`, `rapport`, and `emotion`.
 * Returns `null` on models that do not expose tiered blush overlays.
 */
export function resolveLive2DBlushExpression(
  input: { tsundereActive?: boolean; rapport?: number; emotion?: Emotion },
  availableExpressions: readonly string[],
): string | null {
  if (!availableExpressions.length) return null;
  let clearName: string | null = null;
  let softName: string | null = null;
  let warmName: string | null = null;

  for (let i = 0; i < availableExpressions.length; i++) {
    const name = availableExpressions[i];
    const norm = normalizeToken(name);
    if (norm === 'blushclear') clearName = name;
    else if (norm === 'blushsoft') softName = name;
    else if (norm === 'blushwarm') warmName = name;
  }

  // Only engage the independent blush layer on models with explicit tiered blush overlays
  if (!softName && !warmName) return null;

  const rapport = clamp01(input.rapport ?? 0.5);
  const tsundere = Boolean(input.tsundereActive);
  const emotion = input.emotion ?? 'neutral';
  const isHostile = emotion === 'stern' || emotion === 'disdain' || emotion === 'annoyed';

  const isWarm =
    emotion === 'blushing' ||
    emotion === 'flustered' ||
    (tsundere && (rapport >= 0.55 || emotion === 'tsundere' || emotion === 'look_side')) ||
    (rapport >= 0.8 && (emotion === 'happy' || emotion === 'smile' || emotion === 'wink'));

  if (isWarm) return warmName ?? softName;

  const isSoft =
    tsundere ||
    emotion === 'tsundere' ||
    emotion === 'look_side' ||
    (rapport >= 0.65 && !isHostile);

  if (isSoft) return softName ?? warmName;

  return clearName;
}

export type Live2DCanonicalPosture = 'Consider' | 'Lean' | 'Aside' | 'Settle';
export type Live2DCanonicalGesture = 'hello' | 'nod' | 'tilt' | 'shake';
export type Live2DCanonicalReaction =
  | 'startle'
  | 'wink'
  | 'giggle'
  | 'shy'
  | 'sigh'
  | 'Brighten'
  | 'Flustered'
  | 'Pleased'
  | "I'm listening"
  | 'Really?'
  | 'Enough.'
  | 'There you are';

export type Live2DMotionTrigger =
  | { kind: 'idle' }
  | { kind: 'pose'; pose: CharacterPose }
  | { kind: 'posture'; posture: Live2DCanonicalPosture }
  | { kind: 'gesture'; gesture: Live2DCanonicalGesture }
  | { kind: 'reaction'; reaction: Live2DCanonicalReaction }
  | { kind: 'emotion'; emotion: Emotion }
  | {
      kind: 'activity';
      activity: 'greeting' | 'listening' | 'thinking' | 'barge_in' | 'idle_action';
      idleAction?: NichijouIdleAction | null;
    }
  | { kind: 'touch'; zone: TouchZone; tier?: TouchRapportTier };

export interface Live2DMotionTarget {
  group: string;
  index?: number;
}

const REACTION_CANDIDATES: Record<Live2DCanonicalReaction, readonly string[]> = {
  startle: ['startle', 'shock', 'surprise'],
  wink: ['wink', 'playful'],
  giggle: ['giggle', 'laugh', 'happy'],
  shy: ['shy', 'flustered'],
  sigh: ['sigh', 'relief'],
  Brighten: ['brighten', 'pleased', 'happy'],
  Flustered: ['flustered', 'shy'],
  Pleased: ['pleased', 'brighten', 'smile'],
  "I'm listening": ['listening', 'imlistening', 'lean'],
  'Really?': ['really', 'skeptical', 'tilt'],
  'Enough.': ['enough', 'shake', 'angry'],
  'There you are': ['there', 'thereyouare', 'hello'],
};

/**
 * Resolves a trigger into a concrete `.model3.json` motion `{ group, index? }`.
 * Searches both top-level groups and named entries inside multi-entry groups (e.g. `Posture[0..3]`),
 * with generic substring fallback for community Live2D models.
 */
export function resolveLive2DMotionTarget(
  trigger: Live2DMotionTrigger,
  availableGroups: readonly string[],
  motionEntries?: Record<string, readonly string[]>,
): Live2DMotionTarget | null {
  if (!availableGroups.length) return null;

  const groupNormMap = new Map<string, string>();
  for (let i = 0; i < availableGroups.length; i++) {
    groupNormMap.set(normalizeToken(availableGroups[i]), availableGroups[i]);
  }

  const entryNormMap = new Map<string, Live2DMotionTarget>();
  if (motionEntries) {
    for (let g = 0; g < availableGroups.length; g++) {
      const group = availableGroups[g];
      const names = motionEntries[group];
      if (!Array.isArray(names)) continue;
      for (let idx = 0; idx < names.length; idx++) {
        const norm = normalizeToken(names[idx]);
        if (norm && !entryNormMap.has(norm)) {
          entryNormMap.set(norm, { group, index: idx });
        }
      }
    }
  }

  const pickFirst = (candidates: readonly string[]): Live2DMotionTarget | null => {
    // 1. Exact group match (case/punctuation-insensitive)
    for (let i = 0; i < candidates.length; i++) {
      const norm = normalizeToken(candidates[i]);
      const exactGroup = groupNormMap.get(norm);
      if (exactGroup) return { group: exactGroup };
      const exactEntry = entryNormMap.get(norm);
      if (exactEntry) return exactEntry;
    }
    // 2. Substring fallback across groups and named entries
    for (let i = 0; i < candidates.length; i++) {
      const needle = normalizeToken(candidates[i]);
      if (!needle) continue;
      for (let j = 0; j < availableGroups.length; j++) {
        if (normalizeToken(availableGroups[j]).includes(needle)) {
          return { group: availableGroups[j] };
        }
      }
      for (const [entryNorm, target] of entryNormMap.entries()) {
        if (entryNorm.includes(needle)) {
          return target;
        }
      }
    }
    return null;
  };

  if (trigger.kind === 'idle') {
    return pickFirst(['breathe', 'idle', 'wait', 'breath']);
  }

  if (trigger.kind === 'posture') {
    const p = trigger.posture;
    if (p === 'Consider') return pickFirst(['consider', 'think', 'posture']);
    if (p === 'Lean') return pickFirst(['lean', 'listening', 'posture']);
    if (p === 'Aside') return pickFirst(['aside', 'turn', 'posture']);
    return pickFirst(['settle', 'idle', 'posture']);
  }

  if (trigger.kind === 'gesture') {
    return pickFirst([trigger.gesture]);
  }

  if (trigger.kind === 'reaction') {
    return pickFirst(REACTION_CANDIDATES[trigger.reaction]);
  }

  if (trigger.kind === 'pose') {
    if (trigger.pose === 'crossed_arms') {
      return pickFirst(['consider', 'crossed', 'arm', 'pose', 'tapbody']);
    }
    if (trigger.pose === 'backview') {
      return pickFirst(['aside', 'back', 'turn']);
    }
    return pickFirst(['settle']);
  }

  if (trigger.kind === 'emotion') {
    switch (trigger.emotion) {
      case 'surprised':
        return pickFirst(['startle', 'oh', 'notice']);
      case 'wink':
        return pickFirst(['wink']);
      case 'happy':
        return pickFirst(['pleased', 'brighten', 'giggle']);
      case 'smile':
        return pickFirst(['brighten', 'pleased']);
      case 'blushing':
      case 'flustered':
        return pickFirst(['flustered', 'shy']);
      case 'tsundere':
        return pickFirst(['shy', 'flustered']);
      case 'disdain':
      case 'puzzled':
        return pickFirst(['really', 'tilt']);
      case 'stern':
        return pickFirst(['enough', 'shake']);
      case 'annoyed':
        return pickFirst(['shake', 'enough']);
      case 'eyes_closed':
      case 'sad':
      case 'worried':
      case 'holding_back_tears':
        return pickFirst(['sigh']);
      case 'thinking':
      case 'analytical':
        return pickFirst(['consider', 'tilt']);
      default:
        return null;
    }
  }

  if (trigger.kind === 'activity') {
    if (trigger.activity === 'greeting') return pickFirst(['there', 'hello', 'brighten']);
    if (trigger.activity === 'listening') return pickFirst(['lean', 'listening', 'nod']);
    if (trigger.activity === 'thinking') return pickFirst(['consider', 'tilt']);
    if (trigger.activity === 'barge_in') return pickFirst(['startle', 'notice']);
    switch (trigger.idleAction) {
      case 'subtle_sigh':
        return pickFirst(['sigh']);
      case 'head_tilt_curious':
        return pickFirst(['tilt']);
      case 'hair_tuck_sway':
        return pickFirst(['aside', 'shy']);
      case 'stretch_breathe':
        return pickFirst(['settle', 'breathe']);
      case 'glance_notes':
        return pickFirst(['consider']);
      default:
        return null;
    }
  }

  // Touch trigger: rapport-aware canonical reactions when tier is supplied, with classic Tap* fallback
  const tier = trigger.tier;
  switch (trigger.zone) {
    case 'head':
    case 'hair':
      if (tier === 'warm') return pickFirst(['pleased', 'giggle', 'taphead', 'head', 'flickhead', 'tap']);
      if (tier === 'tsundere') return pickFirst(['flustered', 'shy', 'taphead', 'head', 'flickhead', 'tap']);
      if (tier === 'guarded') return pickFirst(['startle', 'enough', 'taphead', 'head', 'flickhead', 'tap']);
      return pickFirst(['taphead', 'head', 'flickhead', 'flustered', 'tap']);
    case 'face':
    case 'cheek':
      if (tier === 'warm') return pickFirst(['brighten', 'giggle', 'tapface', 'face', 'cheek', 'taphead', 'tap']);
      if (tier === 'tsundere') return pickFirst(['flustered', 'shy', 'tapface', 'face', 'cheek', 'taphead', 'tap']);
      if (tier === 'guarded') return pickFirst(['really', 'shake', 'tapface', 'face', 'cheek', 'taphead', 'tap']);
      return pickFirst(['tapface', 'face', 'cheek', 'flustered', 'taphead', 'tap']);
    case 'hand':
      if (tier === 'warm') return pickFirst(['hello', 'pleased', 'taphand', 'hand', 'tapbody', 'tap']);
      if (tier === 'tsundere') return pickFirst(['shy', 'flustered', 'taphand', 'hand', 'tapbody', 'tap']);
      if (tier === 'guarded') return pickFirst(['startle', 'shake', 'taphand', 'hand', 'tapbody', 'tap']);
      return pickFirst(['taphand', 'hand', 'hello', 'tapbody', 'tap']);
    default:
      if (tier === 'warm') return pickFirst(['nod', 'brighten', 'tapbody', 'body', 'flick', 'tap']);
      if (tier === 'tsundere') return pickFirst(['really', 'aside', 'tapbody', 'body', 'flick', 'tap']);
      if (tier === 'guarded') return pickFirst(['enough', 'startle', 'tapbody', 'body', 'flick', 'tap']);
      return pickFirst(['tapbody', 'body', 'flick', 'nod', 'tap']);
  }
}

/** Backwards-compatible wrapper returning only the resolved motion group name. */
export function resolveLive2DMotionGroup(
  trigger: Live2DMotionTrigger,
  availableGroups: readonly string[],
  motionEntries?: Record<string, readonly string[]>,
): string | null {
  return resolveLive2DMotionTarget(trigger, availableGroups, motionEntries)?.group ?? null;
}
