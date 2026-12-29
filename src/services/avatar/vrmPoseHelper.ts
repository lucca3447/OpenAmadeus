import type { CharacterPose } from '../../types/amadeus';
import { clampRange, type AvatarActivityState, type BehaviorHeadState } from './types.ts';

export type VrmMetaSpecVersion = '0' | '1';
export type VrmaLoopMode = 'loop' | 'once';

export interface BoneEulerTuple {
  x: number;
  y: number;
  z: number;
}

export type ProceduralVrmBoneName =
  | 'spine'
  | 'chest'
  | 'leftShoulder'
  | 'rightShoulder'
  | 'leftUpperArm'
  | 'rightUpperArm'
  | 'leftLowerArm'
  | 'rightLowerArm'
  | 'leftHand'
  | 'rightHand'
  | 'leftThumbMetacarpal'
  | 'leftThumbProximal'
  | 'leftThumbDistal'
  | 'leftIndexProximal'
  | 'leftIndexIntermediate'
  | 'leftIndexDistal'
  | 'leftMiddleProximal'
  | 'leftMiddleIntermediate'
  | 'leftMiddleDistal'
  | 'leftRingProximal'
  | 'leftRingIntermediate'
  | 'leftRingDistal'
  | 'leftLittleProximal'
  | 'leftLittleIntermediate'
  | 'leftLittleDistal'
  | 'rightThumbMetacarpal'
  | 'rightThumbProximal'
  | 'rightThumbDistal'
  | 'rightIndexProximal'
  | 'rightIndexIntermediate'
  | 'rightIndexDistal'
  | 'rightMiddleProximal'
  | 'rightMiddleIntermediate'
  | 'rightMiddleDistal'
  | 'rightRingProximal'
  | 'rightRingIntermediate'
  | 'rightRingDistal'
  | 'rightLittleProximal'
  | 'rightLittleIntermediate'
  | 'rightLittleDistal';

export type VrmIdlePoseBones = Record<ProceduralVrmBoneName, BoneEulerTuple>;

const LOOP_NAME_RE = /idle|stand|breathe|breathing|wait|loop|talk|walk|run|sway/i;
const ONCE_NAME_RE = /pose|wave|bow|peace|spin|jump|greet|clap|cheer|nod|shoot|salute|point|sit|emote|gesture/i;

/**
 * In @pixiv/three-vrm v3, VRMUtils.rotateVRM0(vrm) rotates the scene root by PI on Y,
 * leaving VRM 0.x normalized humanoid bones facing local -Z (matching three-vrm-animation's
 * `i % 2 === 0` sign flip on qx and qz). VRM 1.0 normalized bones face local +Z.
 */
export function getVrmAxisSign(metaVersion?: string | null): 1 | -1 {
  return metaVersion === '0' ? -1 : 1;
}

/**
 * Converts a canonical VRM 1.0 Euler rotation (+X char left, +Y up, +Z forward)
 * into the target VRM version's normalized humanoid bone space.
 */
export function toVrmBoneEuler(
  rx: number,
  ry: number,
  rz: number,
  metaVersion?: string | null,
): BoneEulerTuple {
  const xz = getVrmAxisSign(metaVersion);
  return {
    x: rx * xz,
    y: ry,
    z: rz * xz,
  };
}

/**
 * Computes a natural procedural standing pose (out of stiff A-pose) with:
 * - Upper arms lowered with ~13-14 deg coat clearance (preventing lab-coat clipping)
 * - Natural elbow flexion, relaxed wrists, and realistic cascaded finger curl
 * - Subtle posture asymmetry and activity-state variations (`idle`, `listening`, `thinking`, `speaking`)
 * Verified to produce identical world bone orientations on both VRM 0.x and VRM 1.0.
 */
export function computeIdleHumanoidPose(
  metaVersion: string | null | undefined,
  pose: CharacterPose,
  breathSignal = 0,
  activityState: AvatarActivityState = 'idle',
  timeSec = 0,
  voiceAmp = 0,
): VrmIdlePoseBones {
  const b = clampRange(breathSignal, -1, 1);
  const amp = clampRange(voiceAmp, 0, 1);
  const slowSway = Math.sin(timeSec * 0.72) * 0.5 + Math.sin(timeSec * 0.31) * 0.5;
  const e = (rx: number, ry: number, rz: number) => toVrmBoneEuler(rx, ry, rz, metaVersion);

  // Subtle state-specific posture shifts (interpolated via slerp in VrmAvatarStage)
  let spinePitch = 0.015 + b * 0.012;
  let spineRoll = 0.022 + slowSway * 0.008; // subtle contrapposto asymmetry
  let chestYaw = -0.032 + slowSway * 0.012;
  let lUpperZ = -1.32 + b * 0.016; // ~75.6 deg down -> ~14.4 deg coat clearance
  let rUpperZ = 1.35 - b * 0.016;  // ~77.3 deg down -> ~12.7 deg coat clearance (non-mirrored)
  let lUpperY = -0.06;
  let rUpperY = 0.08;
  let lLowerY = -0.30;
  let rLowerY = 0.25;
  let fingerCurlScale = 1.0;

  if (activityState === 'listening') {
    spinePitch = 0.042 + b * 0.012;
    chestYaw = -0.018;
    lUpperZ = -1.30 + b * 0.015;
    rUpperZ = 1.32 - b * 0.015;
    lLowerY = -0.34;
    rLowerY = 0.30;
  } else if (activityState === 'thinking') {
    spinePitch = 0.028 + b * 0.01;
    spineRoll = -0.026;
    chestYaw = 0.042;
    lUpperZ = -1.33;
    rUpperZ = 1.24;
    rUpperY = 0.16;
    lLowerY = -0.26;
    rLowerY = 0.48; // contemplative slightly raised right forearm
    fingerCurlScale = 1.12;
  } else if (activityState === 'speaking') {
    const gesture = Math.sin(timeSec * 2.6) * amp;
    spinePitch = 0.022 + amp * 0.018 + b * 0.012;
    chestYaw = -0.02 + gesture * 0.028;
    lUpperZ = -1.27 + gesture * 0.045;
    rUpperZ = 1.28 - gesture * 0.045;
    lLowerY = -0.38 - amp * 0.10;
    rLowerY = 0.34 + amp * 0.12;
    fingerCurlScale = 0.86;
  }

  // Optional crossed_arms override kept safely forward of torso/coat
  if (pose === 'crossed_arms') {
    lUpperZ = -0.96 + b * 0.018;
    rUpperZ = 0.96 - b * 0.018;
    lUpperY = -0.34;
    rUpperY = 0.34;
    lLowerY = -0.82;
    rLowerY = 0.82;
  }

  // Natural cascaded finger curl (index loosest -> little tightest) so hands never splay flat
  const f = (rad: number) => rad * fingerCurlScale;
  const fingerBones = {
    leftThumbMetacarpal: e(0.08, -0.18, -0.10),
    leftThumbProximal: e(0.04, -0.14, f(-0.16)),
    leftThumbDistal: e(0, -0.06, f(-0.18)),
    leftIndexProximal: e(0, 0, f(-0.22)),
    leftIndexIntermediate: e(0, 0, f(-0.28)),
    leftIndexDistal: e(0, 0, f(-0.18)),
    leftMiddleProximal: e(0, 0, f(-0.28)),
    leftMiddleIntermediate: e(0, 0, f(-0.36)),
    leftMiddleDistal: e(0, 0, f(-0.22)),
    leftRingProximal: e(0, 0, f(-0.34)),
    leftRingIntermediate: e(0, 0, f(-0.42)),
    leftRingDistal: e(0, 0, f(-0.26)),
    leftLittleProximal: e(0, 0, f(-0.40)),
    leftLittleIntermediate: e(0, 0, f(-0.48)),
    leftLittleDistal: e(0, 0, f(-0.30)),

    rightThumbMetacarpal: e(0.08, 0.18, 0.10),
    rightThumbProximal: e(0.04, 0.14, f(0.16)),
    rightThumbDistal: e(0, 0.06, f(0.18)),
    rightIndexProximal: e(0, 0, f(0.22)),
    rightIndexIntermediate: e(0, 0, f(0.28)),
    rightIndexDistal: e(0, 0, f(0.18)),
    rightMiddleProximal: e(0, 0, f(0.28)),
    rightMiddleIntermediate: e(0, 0, f(0.36)),
    rightMiddleDistal: e(0, 0, f(0.22)),
    rightRingProximal: e(0, 0, f(0.34)),
    rightRingIntermediate: e(0, 0, f(0.42)),
    rightRingDistal: e(0, 0, f(0.26)),
    rightLittleProximal: e(0, 0, f(0.40)),
    rightLittleIntermediate: e(0, 0, f(0.48)),
    rightLittleDistal: e(0, 0, f(0.30)),
  };

  return {
    spine: e(spinePitch, 0, spineRoll),
    chest: e(0.01 + b * 0.01, chestYaw, -spineRoll * 0.5),
    leftShoulder: e(0, -0.02, -0.02 + b * 0.016),
    rightShoulder: e(0, 0.02, 0.035 - b * 0.016),
    leftUpperArm: e(pose === 'crossed_arms' ? -0.18 : -0.05, lUpperY, lUpperZ),
    rightUpperArm: e(pose === 'crossed_arms' ? -0.18 : -0.04, rUpperY, rUpperZ),
    leftLowerArm: e(0, lLowerY, pose === 'crossed_arms' ? 0.08 : -0.04),
    rightLowerArm: e(0, rLowerY, pose === 'crossed_arms' ? -0.08 : 0.05),
    leftHand: e(0.04, -0.08, -0.10),
    rightHand: e(0.04, 0.08, 0.10),
    ...fingerBones,
  };
}

/**
 * Soft minimum upper-arm abduction guard for `.vrma` clips:
 * prevents arms from dropping closer than `minClearanceRad` (~12.6 deg default) to vertical,
 * avoiding sleeve/hand clipping into wide coats or torsos while leaving raised/waving motions intact.
 */
export function guardVrmaUpperArmZ(
  zRad: number,
  side: 'left' | 'right',
  metaVersion?: string | null,
  minClearanceRad = 0.22,
): number {
  const maxDown = Math.max(0.5, Math.PI * 0.5 - clampRange(minClearanceRad, 0.05, 0.5));
  const xz = getVrmAxisSign(metaVersion);
  // In VRM 1.0 (xz=+1): left lowers toward -Z, right lowers toward +Z.
  // In VRM 0.x (xz=-1): left lowers toward +Z, right lowers toward -Z.
  const lowersNegative = (side === 'left' && xz === 1) || (side === 'right' && xz === -1);
  if (lowersNegative) {
    return zRad < -maxDown ? -maxDown : zRad;
  }
  return zRad > maxDown ? maxDown : zRad;
}

/**
 * Converts AvatarBehaviorEngine head angles (deg) into a sign-corrected Euler delta (rad)
 * for either VRM 0.x or VRM 1.0 normalized bones.
 */
export function computeAdditiveHeadDelta(
  metaVersion: string | null | undefined,
  head: BehaviorHeadState,
  scale = 1.0,
): BoneEulerTuple {
  const deg2rad = Math.PI / 180;
  return toVrmBoneEuler(
    head.pitchDeg * deg2rad * scale,
    head.yawDeg * deg2rad * scale,
    head.rollDeg * deg2rad * scale,
    metaVersion,
  );
}

export interface AdditiveBreathingDeltas {
  spine: BoneEulerTuple;
  chest: BoneEulerTuple;
  leftShoulder: BoneEulerTuple;
  rightShoulder: BoneEulerTuple;
}

/**
 * Computes Layer 1 additive ALMA breathing bone deltas (sign-corrected for VRM 0.x & 1.0)
 * designed to layer cleanly via quaternion multiplication even while a `.vrma` clip is active.
 */
export function computeAdditiveBreathingDeltas(
  metaVersion: string | null | undefined,
  breathSignal: number,
  hasActiveVrma = false,
): AdditiveBreathingDeltas {
  const b = clampRange(breathSignal, -1, 1);
  const scale = hasActiveVrma ? 0.75 : 1.0;
  return {
    spine: toVrmBoneEuler(b * 0.011 * scale, 0, 0, metaVersion),
    chest: toVrmBoneEuler(b * 0.014 * scale, 0, 0, metaVersion),
    leftShoulder: toVrmBoneEuler(0, 0, b * 0.016 * scale, metaVersion),
    rightShoulder: toVrmBoneEuler(0, 0, -b * 0.016 * scale, metaVersion),
  };
}

/**
 * Infers whether a user-imported `.vrma` clip should loop continuously or play once and hold.
 * Static poses (duration <= 0.2s) and gesture/emote names default to `'once'` so they don't loop awkwardly.
 */
export function inferVrmaLoopMode(displayName: string, clipDurationSec: number): VrmaLoopMode {
  if (!Number.isFinite(clipDurationSec) || clipDurationSec <= 0.2) {
    return 'once';
  }
  const clean = (displayName || '').trim();
  if (ONCE_NAME_RE.test(clean) && !LOOP_NAME_RE.test(clean)) {
    return 'once';
  }
  if (LOOP_NAME_RE.test(clean)) {
    return 'loop';
  }
  return clipDurationSec < 2.5 ? 'once' : 'loop';
}
