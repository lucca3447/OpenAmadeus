import { clamp01, clampRange } from './types.ts';

export interface HukeUniformState {
  grainStrength: number;
  faceGrainAttenuation: number;
  desaturate: number;
  rimAmberRgb: [number, number, number];
  rimCyanRgb: [number, number, number];
  rimStrength: number;
  hologramEnabled: number;
  glitchIntensity: number;
  outlineColorHex: number;
}

export interface HukeRuntimeInput {
  personaId?: string | null;
  isThinking?: boolean;
  isGlitching?: boolean;
  voiceAmp?: number;
  timeSec: number;
}

const FACE_MATERIAL_RE = /face|skin|eye|iris|lash|brow|mouth|lip|cheek|tongue|teeth|sclera|highlight|kao|hada/i;

/** Returns true strictly for the canonical Amadeus Kurisu persona (enables holographic micro-glitch). */
export function isAmadeusPersona(personaId?: string | null): boolean {
  return (personaId || '').trim().toLowerCase() === 'amadeus_kurisu';
}

/** Identifies facial/skin/eye materials so paper/concrete shadow grain is attenuated on the face. */
export function isFaceMaterialName(materialName?: string | null): boolean {
  return FACE_MATERIAL_RE.test((materialName || '').trim());
}

/**
 * Computes a thin distance-compensated inverted-hull outline width factor for MToonMaterial.
 * Keeps contours razor-fine in close-ups while remaining legible in full-body framing.
 */
export function resolveHukeOutlineWidth(cameraDistance: number): number {
  const safeDist = clampRange(cameraDistance, 0.5, 4.0);
  return clampRange(0.0014 + safeDist * 0.00045, 0.0015, 0.0028);
}

/**
 * Computes per-frame Huke NPR uniform values:
 * - Subtle desaturated Steins;Gate palette + amber/cyan dual rim light
 * - Shadow grain attenuated on face materials
 * - Holographic micro-glitch strictly gated to `amadeus_kurisu`
 */
export function computeHukeUniformState(input: HukeRuntimeInput): HukeUniformState {
  const amadeus = isAmadeusPersona(input.personaId);
  const voiceAmp = clamp01(input.voiceAmp ?? 0);

  let glitchIntensity = 0;
  if (amadeus) {
    // Periodic subtle hologram scanline shimmer + bursts during memoryPulse/barge-in or deep <think>
    const pulseWave = Math.sin(input.timeSec * 3.1) * Math.sin(input.timeSec * 7.7);
    const microSpike = pulseWave > 0.86 ? (pulseWave - 0.86) * 1.4 : 0;
    const baseShimmer = 0.06 + microSpike + voiceAmp * 0.05;
    glitchIntensity = clamp01(
      input.isGlitching
        ? Math.max(0.72, baseShimmer)
        : input.isThinking
          ? Math.max(0.24, baseShimmer)
          : baseShimmer,
    );
  }

  return {
    grainStrength: 0.085,
    faceGrainAttenuation: 0.22,
    desaturate: 0.16,
    rimAmberRgb: [0.98, 0.56, 0.22], // #fa8f38 warm Steins;Gate amber
    rimCyanRgb: [0.22, 0.74, 0.97], // #38bdf8 Amadeus cyan rim accent
    rimStrength: 0.34 + voiceAmp * 0.12,
    hologramEnabled: amadeus ? 1 : 0,
    glitchIntensity,
    outlineColorHex: 0x1b1416,
  };
}
