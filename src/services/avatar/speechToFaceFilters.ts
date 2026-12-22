import type { MouthState } from '../../types/amadeus';
import { clampVisemeSum } from './padToArkitBlender.ts';
import {
  clamp01,
  createZeroVisemes,
  type ArkitBlendshapeName,
  type SpeechToFaceFrame,
  type VrmVisemeMap,
} from './types.ts';

/**
 * Strict ARKit-52 allowlist for Speech-to-Face drivers (mouth, lips, jaw, lower-face articulation only).
 * Excludes all ocular (`eye*`), brow (`brow*`), affective upper/mid-face (`cheekSquint*`, `noseSneer*`),
 * affective mouth corners (`mouthSmile*`, `mouthFrown*`), and head-pose channels owned by Layers 1 & 2.
 */
export const SPEECH_ARKIT_LOWER_FACE_ALLOWLIST: ReadonlySet<ArkitBlendshapeName> = new Set<ArkitBlendshapeName>([
  'jawOpen',
  'jawForward',
  'jawLeft',
  'jawRight',
  'mouthClose',
  'mouthFunnel',
  'mouthPucker',
  'mouthLeft',
  'mouthRight',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'cheekPuff',
  'tongueOut',
]);

/** Filters any raw ARKit weight map so only allowlisted lower-face/lip/jaw channels survive (clamped 0..1). */
export function filterSpeechArkitBlendshapes(
  raw: Readonly<Record<string, number>> | null | undefined,
): Partial<Record<ArkitBlendshapeName, number>> | undefined {
  if (!raw) return undefined;
  const out: Partial<Record<ArkitBlendshapeName, number>> = {};
  let count = 0;
  for (const [key, val] of Object.entries(raw)) {
    if (typeof val !== 'number' || !Number.isFinite(val)) continue;
    const arkitKey = key as ArkitBlendshapeName;
    if (!SPEECH_ARKIT_LOWER_FACE_ALLOWLIST.has(arkitKey)) continue;
    const clamped = clamp01(val);
    if (clamped > 1e-4) {
      out[arkitKey] = clamped;
      count += 1;
    }
  }
  return count > 0 ? out : undefined;
}

/** Projects lower-face ARKit articulation weights into clamped 5 VRM visemes (sum <= 1.0) for VRM 0.x compatibility. */
export function deriveVisemesFromArkitMouth(
  arkit: Partial<Record<ArkitBlendshapeName, number>> | undefined,
): VrmVisemeMap {
  if (!arkit) return createZeroVisemes();
  const jaw = clamp01(arkit.jawOpen ?? 0);
  const funnel = clamp01(arkit.mouthFunnel ?? 0);
  const pucker = clamp01(arkit.mouthPucker ?? 0);
  const stretch = clamp01(((arkit.mouthStretchLeft ?? 0) + (arkit.mouthStretchRight ?? 0)) * 0.5);
  const upperUp = clamp01(((arkit.mouthUpperUpLeft ?? 0) + (arkit.mouthUpperUpRight ?? 0)) * 0.5);
  const lowerDown = clamp01(((arkit.mouthLowerDownLeft ?? 0) + (arkit.mouthLowerDownRight ?? 0)) * 0.5);
  const close = clamp01(arkit.mouthClose ?? 0);
  const openness = clamp01(jaw * (1 - close * 0.7));

  return clampVisemeSum(
    {
      aa: clamp01(openness * (0.85 - pucker * 0.45) + lowerDown * 0.2),
      oh: clamp01(funnel * 0.72 + openness * pucker * 0.55),
      ou: clamp01(pucker * 0.82 + funnel * 0.25),
      ee: clamp01(stretch * 0.78 + upperUp * 0.22 + openness * 0.15),
      ih: clamp01(stretch * 0.45 + upperUp * 0.35 + openness * 0.22),
    },
    1.0,
  );
}

/** Derives VN 3-stage MouthState + normalized amplitude from clamped 5 visemes and optional jawOpen. */
export function deriveMouthStateFromVisemes(
  visemes: VrmVisemeMap,
  jawOpen = 0,
): { mouth: MouthState; amplitude: number } {
  const total = visemes.aa + visemes.ih + visemes.ou + visemes.ee + visemes.oh;
  const openEnergy = Math.max(jawOpen, visemes.aa + visemes.oh * 0.85, total * 0.85);
  const amp = clamp01(openEnergy);
  if (amp <= 0.04) return { mouth: 'closed', amplitude: 0 };
  if (amp >= 0.46) return { mouth: 'open', amplitude: amp };
  return { mouth: 'half', amplitude: amp };
}

/**
 * Maps @met4citizen/headaudio's 15 Oculus visemes (`viseme_*`) into:
 * - clamped 5 VRM visemes (sum <= 1.0)
 * - lower-face ARKit-52 mouth/jaw channels (ARKit-52 VRM 1.0 & Live2D ready)
 * - 3-stage VN mouth + amplitude
 */
export function mapHeadAudioVisemesToFrame(
  oculus: Readonly<Record<string, number>>,
  timeSec: number,
): SpeechToFaceFrame {
  const v = (k: string): number => clamp01(oculus[k] ?? 0);

  const aa = v('viseme_aa');
  const E = v('viseme_E');
  const I = v('viseme_I');
  const O = v('viseme_O');
  const U = v('viseme_U');
  const PP = v('viseme_PP');
  const SS = v('viseme_SS');
  const TH = v('viseme_TH');
  const DD = v('viseme_DD');
  const FF = v('viseme_FF');
  const kk = v('viseme_kk');
  const nn = v('viseme_nn');
  const RR = v('viseme_RR');
  const CH = v('viseme_CH');

  const visemes = clampVisemeSum(
    {
      aa: aa + kk * 0.35 + nn * 0.22 + DD * 0.2,
      ee: E + SS * 0.25 + TH * 0.22,
      ih: I + SS * 0.35 + DD * 0.28 + nn * 0.25 + TH * 0.18,
      oh: O + RR * 0.32 + CH * 0.2,
      ou: U + CH * 0.42 + RR * 0.28 + FF * 0.12,
    },
    1.0,
  );

  const jawOpen = clamp01(
    aa * 0.88 +
      O * 0.68 +
      E * 0.52 +
      I * 0.34 +
      U * 0.28 +
      kk * 0.32 +
      DD * 0.24 +
      TH * 0.24 +
      nn * 0.2 +
      RR * 0.22 -
      PP * 0.65 -
      FF * 0.3,
  );
  const mouthClose = clamp01(PP * 0.85 + FF * 0.25);
  const mouthPress = clamp01(PP * 0.72 + FF * 0.35);
  const mouthFunnel = clamp01(O * 0.72 + CH * 0.55 + RR * 0.35);
  const mouthPucker = clamp01(U * 0.82 + O * 0.32 + RR * 0.28 + CH * 0.25);
  const mouthStretch = clamp01(I * 0.62 + E * 0.48 + SS * 0.38);
  const mouthLowerDown = clamp01(aa * 0.48 + E * 0.34 + DD * 0.24 + TH * 0.2);
  const mouthUpperUp = clamp01(I * 0.28 + SS * 0.24 + FF * 0.32);
  const mouthRollLower = clamp01(FF * 0.68 + PP * 0.25);
  const tongueOut = clamp01(TH * 0.45);

  const arkit = filterSpeechArkitBlendshapes({
    jawOpen,
    mouthClose,
    mouthPressLeft: mouthPress,
    mouthPressRight: mouthPress,
    mouthFunnel,
    mouthPucker,
    mouthStretchLeft: mouthStretch,
    mouthStretchRight: mouthStretch,
    mouthLowerDownLeft: mouthLowerDown,
    mouthLowerDownRight: mouthLowerDown,
    mouthUpperUpLeft: mouthUpperUp,
    mouthUpperUpRight: mouthUpperUp,
    mouthRollLower,
    tongueOut,
  });

  const { mouth, amplitude } = deriveMouthStateFromVisemes(visemes, jawOpen);
  if (mouth === 'closed' && !arkit) {
    return {
      timeSec,
      mouth: 'closed',
      amplitude: 0,
      visemes: createZeroVisemes(),
      source: 'silent',
    };
  }

  return {
    timeSec,
    mouth,
    amplitude,
    visemes,
    arkit,
    source: amplitude > 0.02 || mouthClose > 0.15 ? 'headaudio' : 'silent',
  };
}

/**
 * Maps `wlipsync` MFCC phoneme weights (`A/I/U/E/O` or lowercase) + volume into a clamped
 * 5-viseme SpeechToFaceFrame (sum <= 1.0) with lower-face jawOpen.
 */
export function mapWLipSyncWeightsToFrame(
  weights: Readonly<Record<string, number>>,
  volume: number,
  timeSec: number,
): SpeechToFaceFrame {
  const vol = clamp01(volume);
  if (vol <= 0.02) {
    return {
      timeSec,
      mouth: 'closed',
      amplitude: 0,
      visemes: createZeroVisemes(),
      source: 'silent',
    };
  }

  const read = (upper: string, lower: string): number =>
    clamp01(Math.max(weights[upper] ?? 0, weights[lower] ?? 0));

  const rawAa = read('A', 'aa');
  const rawIh = read('I', 'ih');
  const rawOu = read('U', 'ou');
  const rawEe = read('E', 'ee');
  const rawOh = read('O', 'oh');

  // Scale vowel distribution by normalized volume envelope and enforce sum <= 1.0
  const gain = Math.min(1.0, vol * 1.35);
  const visemes = clampVisemeSum(
    {
      aa: rawAa * gain,
      ih: rawIh * gain,
      ou: rawOu * gain,
      ee: rawEe * gain,
      oh: rawOh * gain,
    },
    1.0,
  );

  const jawOpen = clamp01(
    Math.max(visemes.aa * 0.9, visemes.oh * 0.75, visemes.ee * 0.5, visemes.ih * 0.35, visemes.ou * 0.3),
  );
  const { mouth, amplitude } = deriveMouthStateFromVisemes(visemes, jawOpen);

  if (mouth === 'closed') {
    return {
      timeSec,
      mouth: 'closed',
      amplitude: 0,
      visemes: createZeroVisemes(),
      source: 'silent',
    };
  }

  return {
    timeSec,
    mouth,
    amplitude,
    visemes,
    arkit: filterSpeechArkitBlendshapes({
      jawOpen,
      mouthFunnel: clamp01(visemes.oh * 0.7),
      mouthPucker: clamp01(visemes.ou * 0.78),
      mouthStretchLeft: clamp01(visemes.ee * 0.5 + visemes.ih * 0.45),
      mouthStretchRight: clamp01(visemes.ee * 0.5 + visemes.ih * 0.45),
    }),
    source: 'wlipsync',
  };
}
