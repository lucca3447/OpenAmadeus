import * as THREE from 'three';
import type { QuatXYZW } from './openAniRetargeter.ts';
import { clampRange } from './types.ts';
import {
  createArmIkResult,
  solveTwoBoneArmIk,
  toVrmBoneQuaternion,
  type ArmIkInput,
  type ArmSide,
} from './vrmArmIk.ts';
import {
  isOutsideBodyCapsules,
  projectOutsideTorsoCapsule,
  type VrmAutoRigMetrics,
} from './vrmAutoRigMetrics.ts';
import {
  toVrmBoneEuler,
  type BoneEulerTuple,
  type ProceduralVrmBoneName,
  type VrmMetaSpecVersion,
} from './vrmPoseHelper.ts';
import type { Vec3Like } from './vrmRaycastZones.ts';

export const BODY_STANCE_IDS = [
  'relaxed_left_weight',
  'relaxed_right_weight',
  'hand_on_hip',
  'hands_clasped_front',
  'attentive_lean',
  'thinking_chin',
  'crossed_arms',
  'energetic_open',
] as const;

export type BodyStanceId = (typeof BODY_STANCE_IDS)[number];

export const HAND_SHAPE_IDS = [
  'relaxed_open',
  'explanatory',
  'pinch_emphasis',
  'semi_closed',
  'soft_point',
  'rest',
  'fist_soft',
] as const;

export type HandShapeId = (typeof HAND_SHAPE_IDS)[number];

/** Anatomical wrist comfort bounds (rad) in canonical VRM 1.0 local hand Euler space. */
export const WRIST_ANATOMICAL_LIMITS = {
  minX: -0.65,
  maxX: 0.75,
  minY: -0.38,
  maxY: 0.38,
  minZ: -0.55,
  maxZ: 0.55,
} as const;

export interface StanceTargetSpec {
  stanceId: BodyStanceId;
  hipsEuler: BoneEulerTuple;
  spineEuler: BoneEulerTuple;
  chestEuler: BoneEulerTuple;
  leftHandTarget: Vec3Like;
  rightHandTarget: Vec3Like;
  leftPoleDir: Vec3Like;
  rightPoleDir: Vec3Like;
  leftWristEuler: BoneEulerTuple;
  rightWristEuler: BoneEulerTuple;
  leftHandShape: HandShapeId;
  rightHandShape: HandShapeId;
  clearance: number;
  clavicleCoupling: number;
}

export interface EvaluateBodyStanceOptions {
  metaVersion?: VrmMetaSpecVersion | string | null;
  mirrored?: boolean;
  breathSignal?: number;
  voiceAmp?: number;
  timeSec?: number;
}

export interface EvaluatedBodyStance {
  stanceId: BodyStanceId;
  mirrored: boolean;
  leftHandTarget: Vec3Like;
  rightHandTarget: Vec3Like;
  leftElbowPos: Vec3Like;
  rightElbowPos: Vec3Like;
  leftWristPos: Vec3Like;
  rightWristPos: Vec3Like;
  leftHandShape: HandShapeId;
  rightHandShape: HandShapeId;
  /** Clamped canonical VRM 1.0 wrist Euler angles (exposed for comfort verification). */
  leftWristEuler: BoneEulerTuple;
  rightWristEuler: BoneEulerTuple;
  boneQuaternions: Record<ProceduralVrmBoneName, QuatXYZW>;
}

const LEFT_FINGER_SUFFIXES = [
  'ThumbMetacarpal',
  'ThumbProximal',
  'ThumbDistal',
  'IndexProximal',
  'IndexIntermediate',
  'IndexDistal',
  'MiddleProximal',
  'MiddleIntermediate',
  'MiddleDistal',
  'RingProximal',
  'RingIntermediate',
  'RingDistal',
  'LittleProximal',
  'LittleIntermediate',
  'LittleDistal',
] as const;

export type FingerBoneSuffix = (typeof LEFT_FINGER_SUFFIXES)[number];
export type LeftFingerBoneName = `left${FingerBoneSuffix}`;
export type RightFingerBoneName = `right${FingerBoneSuffix}`;
export type SideFingerBoneName = LeftFingerBoneName | RightFingerBoneName;

type FingerCurlProfile = {
  thumbMeta: [number, number, number];
  thumbProx: [number, number];
  thumbDist: number;
  index: [number, number, number];
  middle: [number, number, number];
  ring: [number, number, number];
  little: [number, number, number];
};

// Positive magnitudes; converted via `-s * rad` so left closes toward -Y and right mirrors +Z.
const HAND_SHAPE_PROFILES: Record<HandShapeId, FingerCurlProfile> = {
  rest: {
    thumbMeta: [0.06, -0.14, 0.08],
    thumbProx: [-0.10, 0.10],
    thumbDist: 0.10,
    index: [0.14, 0.16, 0.08],
    middle: [0.18, 0.20, 0.10],
    ring: [0.22, 0.24, 0.12],
    little: [0.26, 0.28, 0.14],
  },
  relaxed_open: {
    thumbMeta: [0.04, -0.10, 0.05],
    thumbProx: [-0.06, 0.06],
    thumbDist: 0.05,
    index: [0.06, 0.07, 0.04],
    middle: [0.09, 0.11, 0.05],
    ring: [0.13, 0.15, 0.07],
    little: [0.17, 0.19, 0.09],
  },
  explanatory: {
    thumbMeta: [0.02, -0.06, 0.02],
    thumbProx: [-0.02, 0.04],
    thumbDist: 0.03,
    index: [0.03, 0.04, 0.02],
    middle: [0.06, 0.07, 0.04],
    ring: [0.10, 0.12, 0.06],
    little: [0.14, 0.16, 0.08],
  },
  pinch_emphasis: {
    thumbMeta: [0.14, -0.26, 0.28],
    thumbProx: [-0.18, 0.34],
    thumbDist: 0.28,
    index: [0.46, 0.42, 0.28],
    middle: [0.24, 0.26, 0.14],
    ring: [0.30, 0.34, 0.18],
    little: [0.38, 0.40, 0.22],
  },
  semi_closed: {
    thumbMeta: [0.08, -0.18, 0.16],
    thumbProx: [-0.12, 0.18],
    thumbDist: 0.16,
    index: [0.32, 0.36, 0.18],
    middle: [0.38, 0.42, 0.21],
    ring: [0.44, 0.48, 0.24],
    little: [0.50, 0.54, 0.28],
  },
  soft_point: {
    thumbMeta: [0.10, -0.22, 0.20],
    thumbProx: [-0.14, 0.22],
    thumbDist: 0.18,
    index: [0.03, 0.04, 0.02],
    middle: [0.48, 0.56, 0.28],
    ring: [0.56, 0.64, 0.32],
    little: [0.62, 0.70, 0.36],
  },
  fist_soft: {
    thumbMeta: [0.12, -0.26, 0.30],
    thumbProx: [-0.18, 0.36],
    thumbDist: 0.30,
    index: [0.78, 0.86, 0.42],
    middle: [0.84, 0.90, 0.44],
    ring: [0.90, 0.94, 0.46],
    little: [0.94, 0.96, 0.48],
  },
};

// Module-scoped scratch objects for zero-GC stance evaluation.
const _eScratch = new THREE.Euler();
const _qHips = new THREE.Quaternion();
const _qSpine = new THREE.Quaternion();
const _qChest = new THREE.Quaternion();
const _qSpineWorld = new THREE.Quaternion();
const _qChestWorld = new THREE.Quaternion();
const _qTmp = new THREE.Quaternion();
const _vTmp = new THREE.Vector3();
const _leftTargetOut: Vec3Like = { x: 0, y: 0, z: 0 };
const _rightTargetOut: Vec3Like = { x: 0, y: 0, z: 0 };
const _leftIkScratch = createArmIkResult();
const _rightIkScratch = createArmIkResult();

function eulerToQuat(e: BoneEulerTuple, target: THREE.Quaternion): THREE.Quaternion {
  _eScratch.set(e.x, e.y, e.z, 'XYZ');
  return target.setFromEuler(_eScratch).normalize();
}

/** Clamps wrist Euler rotations into comfortable anatomical limits (prevents twisted wrists). */
export function clampAnatomicalWristEuler(e: BoneEulerTuple): BoneEulerTuple {
  return {
    x: clampRange(e.x, WRIST_ANATOMICAL_LIMITS.minX, WRIST_ANATOMICAL_LIMITS.maxX),
    y: clampRange(e.y, WRIST_ANATOMICAL_LIMITS.minY, WRIST_ANATOMICAL_LIMITS.maxY),
    z: clampRange(e.z, WRIST_ANATOMICAL_LIMITS.minZ, WRIST_ANATOMICAL_LIMITS.maxZ),
  };
}

/** Mirrors a canonical VRM 1.0 vector across the YZ symmetry plane (`+X` left <-> `-X` right). */
export function mirrorCanonicalVec3(v: Vec3Like): Vec3Like {
  return { x: -v.x, y: v.y, z: v.z };
}

/** Mirrors a canonical VRM 1.0 XYZ Euler rotation across the YZ symmetry plane. */
export function mirrorCanonicalEuler(e: BoneEulerTuple): BoneEulerTuple {
  return { x: e.x, y: -e.y, z: -e.z };
}

/** Exact L/R auto-mirror for any macro-stance target specification. */
export function mirrorStanceTargetSpec(spec: StanceTargetSpec): StanceTargetSpec {
  return {
    stanceId: spec.stanceId,
    hipsEuler: mirrorCanonicalEuler(spec.hipsEuler),
    spineEuler: mirrorCanonicalEuler(spec.spineEuler),
    chestEuler: mirrorCanonicalEuler(spec.chestEuler),
    leftHandTarget: mirrorCanonicalVec3(spec.rightHandTarget),
    rightHandTarget: mirrorCanonicalVec3(spec.leftHandTarget),
    leftPoleDir: mirrorCanonicalVec3(spec.rightPoleDir),
    rightPoleDir: mirrorCanonicalVec3(spec.leftPoleDir),
    leftWristEuler: mirrorCanonicalEuler(spec.rightWristEuler),
    rightWristEuler: mirrorCanonicalEuler(spec.leftWristEuler),
    leftHandShape: spec.rightHandShape,
    rightHandShape: spec.leftHandShape,
    clearance: spec.clearance,
    clavicleCoupling: spec.clavicleCoupling,
  };
}

/** Computes cascaded procedural Euler rotations for all 15 finger bones of one hand. */
export function computeHandShapeEulers(
  shape: HandShapeId,
  side: ArmSide,
  metaVersion?: VrmMetaSpecVersion | string | null,
  curlScale = 1.0,
): Record<SideFingerBoneName, BoneEulerTuple> {
  const s = side === 'left' ? 1 : -1;
  const k = clampRange(curlScale, 0, 1.25);
  const p = HAND_SHAPE_PROFILES[shape];
  const e = (rx: number, ry: number, rz: number) => toVrmBoneEuler(rx, ry, rz, metaVersion);
  const out = {} as Record<SideFingerBoneName, BoneEulerTuple>;

  const set = (suffix: FingerBoneSuffix, val: BoneEulerTuple) => {
    out[`${side}${suffix}` as SideFingerBoneName] = val;
  };

  set('ThumbMetacarpal', e(p.thumbMeta[0] * k, s * p.thumbMeta[1] * k, -s * p.thumbMeta[2] * k));
  set('ThumbProximal', e(0.03 * k, s * p.thumbProx[0] * k, -s * p.thumbProx[1] * k));
  set('ThumbDistal', e(0, -s * 0.04 * k, -s * p.thumbDist * k));

  set('IndexProximal', e(0, 0, -s * p.index[0] * k));
  set('IndexIntermediate', e(0, 0, -s * p.index[1] * k));
  set('IndexDistal', e(0, 0, -s * p.index[2] * k));

  set('MiddleProximal', e(0, 0, -s * p.middle[0] * k));
  set('MiddleIntermediate', e(0, 0, -s * p.middle[1] * k));
  set('MiddleDistal', e(0, 0, -s * p.middle[2] * k));

  set('RingProximal', e(0, 0, -s * p.ring[0] * k));
  set('RingIntermediate', e(0, 0, -s * p.ring[1] * k));
  set('RingDistal', e(0, 0, -s * p.ring[2] * k));

  set('LittleProximal', e(0, 0, -s * p.little[0] * k));
  set('LittleIntermediate', e(0, 0, -s * p.little[1] * k));
  set('LittleDistal', e(0, 0, -s * p.little[2] * k));

  return out;
}

/** Computes unit normalized-bone quaternions for all 15 finger bones of one hand. */
export function computeHandShapeQuaternions(
  shape: HandShapeId,
  side: ArmSide,
  metaVersion?: VrmMetaSpecVersion | string | null,
  curlScale = 1.0,
): Record<SideFingerBoneName, QuatXYZW> {
  const eulers = computeHandShapeEulers(shape, side, metaVersion, curlScale);
  const out = {} as Record<SideFingerBoneName, QuatXYZW>;
  const keys = Object.keys(eulers) as SideFingerBoneName[];
  for (let i = 0; i < keys.length; i++) {
    const key = keys[i];
    const t = eulers[key];
    _eScratch.set(t.x, t.y, t.z, 'XYZ');
    _qTmp.setFromEuler(_eScratch).normalize();
    out[key] = [_qTmp.x, _qTmp.y, _qTmp.z, _qTmp.w];
  }
  return out;
}

/** Pre-allocates a reusable `StanceTargetSpec` container for zero-GC 60 FPS evaluation. */
export function createStanceTargetSpec(): StanceTargetSpec {
  return {
    stanceId: 'relaxed_left_weight',
    hipsEuler: { x: 0, y: 0, z: 0 },
    spineEuler: { x: 0, y: 0, z: 0 },
    chestEuler: { x: 0, y: 0, z: 0 },
    leftHandTarget: { x: 0, y: 0, z: 0 },
    rightHandTarget: { x: 0, y: 0, z: 0 },
    leftPoleDir: { x: 0.72, y: -0.45, z: -0.52 },
    rightPoleDir: { x: -0.72, y: -0.45, z: -0.52 },
    leftWristEuler: { x: 0, y: 0, z: 0 },
    rightWristEuler: { x: 0, y: 0, z: 0 },
    leftHandShape: 'rest',
    rightHandShape: 'rest',
    clearance: 0.02,
    clavicleCoupling: 0.25,
  };
}

/** Mirrors a `StanceTargetSpec` across YZ in-place (zero allocations). */
export function mirrorStanceTargetSpecInPlace(spec: StanceTargetSpec): StanceTargetSpec {
  spec.hipsEuler.y = -spec.hipsEuler.y;
  spec.hipsEuler.z = -spec.hipsEuler.z;
  spec.spineEuler.y = -spec.spineEuler.y;
  spec.spineEuler.z = -spec.spineEuler.z;
  spec.chestEuler.y = -spec.chestEuler.y;
  spec.chestEuler.z = -spec.chestEuler.z;

  const lx = spec.leftHandTarget.x;
  const ly = spec.leftHandTarget.y;
  const lz = spec.leftHandTarget.z;
  spec.leftHandTarget.x = -spec.rightHandTarget.x;
  spec.leftHandTarget.y = spec.rightHandTarget.y;
  spec.leftHandTarget.z = spec.rightHandTarget.z;
  spec.rightHandTarget.x = -lx;
  spec.rightHandTarget.y = ly;
  spec.rightHandTarget.z = lz;

  const lpx = spec.leftPoleDir.x;
  const lpy = spec.leftPoleDir.y;
  const lpz = spec.leftPoleDir.z;
  spec.leftPoleDir.x = -spec.rightPoleDir.x;
  spec.leftPoleDir.y = spec.rightPoleDir.y;
  spec.leftPoleDir.z = spec.rightPoleDir.z;
  spec.rightPoleDir.x = -lpx;
  spec.rightPoleDir.y = lpy;
  spec.rightPoleDir.z = lpz;

  const lwx = spec.leftWristEuler.x;
  const lwy = spec.leftWristEuler.y;
  const lwz = spec.leftWristEuler.z;
  spec.leftWristEuler.x = spec.rightWristEuler.x;
  spec.leftWristEuler.y = -spec.rightWristEuler.y;
  spec.leftWristEuler.z = -spec.rightWristEuler.z;
  spec.rightWristEuler.x = lwx;
  spec.rightWristEuler.y = -lwy;
  spec.rightWristEuler.z = -lwz;

  const lShape = spec.leftHandShape;
  spec.leftHandShape = spec.rightHandShape;
  spec.rightHandShape = lShape;
  return spec;
}

function setVec3(v: Vec3Like, x: number, y: number, z: number): void {
  v.x = x;
  v.y = y;
  v.z = z;
}

function setEuler3(e: BoneEulerTuple, x: number, y: number, z: number): void {
  e.x = x;
  e.y = y;
  e.z = z;
}

function fillRelaxedLeftSpec(spec: StanceTargetSpec, metrics: VrmAutoRigMetrics, breath: number): void {
  const sw = metrics.shoulderWidth;
  const rx = metrics.torsoCapsule.radiusX;
  const frontZ = metrics.torsoCapsule.centerZ + metrics.torsoCapsule.radiusZ;
  const hipY = metrics.hipsPos.y;
  const th = metrics.torsoHeight;
  const clr = metrics.defaultClearance;

  spec.stanceId = 'relaxed_left_weight';
  setEuler3(spec.hipsEuler, 0, 0.042, -0.044);
  setEuler3(spec.spineEuler, 0.018 + breath * 0.012, 0, 0.048);
  setEuler3(spec.chestEuler, 0.010 + breath * 0.010, -0.052, -0.022);
  // Keep relaxed hands tucked close to hip/coat silhouette (avoid wide A-pose flare).
  const sideX = Math.max(rx * 1.03, sw * 0.72);
  setVec3(
    spec.leftHandTarget,
    sideX + 0.010,
    hipY - th * 0.08 + breath * 0.008,
    frontZ * 0.28 + 0.022,
  );
  setVec3(
    spec.rightHandTarget,
    -sideX,
    hipY - th * 0.04 + breath * 0.006,
    frontZ * 0.42 + 0.036,
  );
  setVec3(spec.leftPoleDir, 0.32, -0.88, -0.34);
  setVec3(spec.rightPoleDir, -0.32, -0.88, -0.34);
  setEuler3(spec.leftWristEuler, 0.22, -0.06, -0.08);
  setEuler3(spec.rightWristEuler, 0.20, 0.06, 0.08);
  spec.leftHandShape = 'rest';
  spec.rightHandShape = 'rest';
  spec.clearance = clr;
  spec.clavicleCoupling = 0.20;
}

/** Builds relative AutoRigMetrics-driven hand targets, poles, wrists, and torso orientation (zero-GC with `out`). */
export function buildStanceTargetSpec(
  stanceId: BodyStanceId,
  metrics: VrmAutoRigMetrics,
  options: { mirrored?: boolean; breathSignal?: number; voiceAmp?: number; timeSec?: number } = {},
  out?: StanceTargetSpec,
): StanceTargetSpec {
  const b = clampRange(options.breathSignal ?? 0, -1, 1);
  const amp = clampRange(options.voiceAmp ?? 0, 0, 1);
  const timeSec = Number.isFinite(options.timeSec ?? 0) ? (options.timeSec ?? 0) : 0;
  const sw = metrics.shoulderWidth;
  const rx = metrics.torsoCapsule.radiusX;
  const frontZ = metrics.torsoCapsule.centerZ + metrics.torsoCapsule.radiusZ;
  const hipY = metrics.hipsPos.y;
  const chestY = metrics.chestPos.y;
  const neckY = metrics.neckPos.y;
  const th = metrics.torsoHeight;
  const clr = metrics.defaultClearance;

  const spec = out ?? createStanceTargetSpec();

  switch (stanceId) {
    case 'relaxed_left_weight':
      fillRelaxedLeftSpec(spec, metrics, b);
      break;

    case 'relaxed_right_weight':
      fillRelaxedLeftSpec(spec, metrics, b);
      mirrorStanceTargetSpecInPlace(spec);
      spec.stanceId = 'relaxed_right_weight';
      break;

    case 'hand_on_hip':
      spec.stanceId = 'hand_on_hip';
      setEuler3(spec.hipsEuler, 0, -0.038, 0.036);
      setEuler3(spec.spineEuler, 0.014 + b * 0.010, 0, -0.038);
      setEuler3(spec.chestEuler, 0.012 + b * 0.010, 0.040, 0.018);
      setVec3(
        spec.leftHandTarget,
        Math.max(rx * 1.03, sw * 0.72) + 0.008,
        hipY - th * 0.06 + b * 0.006,
        frontZ * 0.28 + 0.022,
      );
      setVec3(
        spec.rightHandTarget,
        -(rx + clr * 0.65),
        hipY + th * 0.14,
        metrics.torsoCapsule.centerZ + 0.022,
      );
      setVec3(spec.leftPoleDir, 0.32, -0.88, -0.34);
      setVec3(spec.rightPoleDir, -0.78, -0.42, -0.46);
      setEuler3(spec.leftWristEuler, 0.22, -0.06, -0.08);
      setEuler3(spec.rightWristEuler, 0.22, 0.18, 0.32);
      spec.leftHandShape = 'rest';
      spec.rightHandShape = 'semi_closed';
      spec.clearance = clr;
      spec.clavicleCoupling = 0.24;
      break;

    case 'hands_clasped_front':
      spec.stanceId = 'hands_clasped_front';
      setEuler3(spec.hipsEuler, 0, 0.014, -0.012);
      setEuler3(spec.spineEuler, 0.022 + b * 0.010, 0, 0.012);
      setEuler3(spec.chestEuler, 0.014 + b * 0.010, -0.014, -0.006);
      setVec3(spec.leftHandTarget, 0.028, hipY + th * 0.16 + b * 0.006, frontZ + clr + 0.038);
      setVec3(spec.rightHandTarget, -0.028, hipY + th * 0.18 + b * 0.006, frontZ + clr + 0.052);
      setVec3(spec.leftPoleDir, 0.40, -0.84, -0.36);
      setVec3(spec.rightPoleDir, -0.40, -0.84, -0.36);
      setEuler3(spec.leftWristEuler, 0.26, -0.14, -0.22);
      setEuler3(spec.rightWristEuler, 0.26, 0.14, 0.22);
      spec.leftHandShape = 'semi_closed';
      spec.rightHandShape = 'semi_closed';
      spec.clearance = clr;
      spec.clavicleCoupling = 0.22;
      break;

    case 'attentive_lean':
      spec.stanceId = 'attentive_lean';
      setEuler3(spec.hipsEuler, 0.022, 0.016, -0.012);
      setEuler3(spec.spineEuler, 0.062 + b * 0.012, 0, 0.014);
      setEuler3(spec.chestEuler, 0.036 + b * 0.010, -0.020, -0.008);
      // Warm attentive listening silhouette: hands gently angled inward at waist (distinct from energetic_open).
      setVec3(
        spec.leftHandTarget,
        Math.max(rx * 0.62, sw * 0.46),
        hipY + th * 0.19 + b * 0.008,
        frontZ + clr + 0.048,
      );
      setVec3(
        spec.rightHandTarget,
        -Math.max(rx * 0.56, sw * 0.42),
        hipY + th * 0.23 + b * 0.008,
        frontZ + clr + 0.058,
      );
      setVec3(spec.leftPoleDir, 0.38, -0.86, -0.34);
      setVec3(spec.rightPoleDir, -0.38, -0.86, -0.34);
      setEuler3(spec.leftWristEuler, 0.34, -0.10, -0.10);
      setEuler3(spec.rightWristEuler, 0.34, 0.10, 0.10);
      spec.leftHandShape = 'relaxed_open';
      spec.rightHandShape = 'relaxed_open';
      spec.clearance = clr;
      spec.clavicleCoupling = 0.22;
      break;

    case 'thinking_chin': {
      const headFrontZ = metrics.headCapsule.centerZ + metrics.headCapsule.radiusZ;
      spec.stanceId = 'thinking_chin';
      setEuler3(spec.hipsEuler, 0, -0.028, 0.022);
      setEuler3(spec.spineEuler, 0.030 + b * 0.010, 0, -0.026);
      setEuler3(spec.chestEuler, 0.020 + b * 0.010, 0.040, 0.014);
      // Left hand supports raised right elbow; right hand tucks softly right under jaw (palm up/in).
      setVec3(
        spec.leftHandTarget,
        -(sw * 0.42),
        chestY + th * 0.05,
        frontZ + clr + 0.036,
      );
      setVec3(
        spec.rightHandTarget,
        -0.020,
        neckY - 0.006,
        Math.max(frontZ + clr * 0.4, headFrontZ - 0.012),
      );
      setVec3(spec.leftPoleDir, 0.40, -0.84, -0.36);
      setVec3(spec.rightPoleDir, -0.26, -0.90, 0.34);
      setEuler3(spec.leftWristEuler, 0.22, -0.10, -0.14);
      setEuler3(spec.rightWristEuler, 0.48, 0.12, 0.28);
      spec.leftHandShape = 'relaxed_open';
      spec.rightHandShape = 'fist_soft';
      spec.clearance = clr;
      spec.clavicleCoupling = 0.25;
      break;
    }

    case 'crossed_arms':
      spec.stanceId = 'crossed_arms';
      setEuler3(spec.hipsEuler, 0, 0.024, -0.018);
      setEuler3(spec.spineEuler, 0.022 + b * 0.010, 0, 0.022);
      setEuler3(spec.chestEuler, 0.012 + b * 0.010, -0.028, -0.010);
      // Horizontal stacked forearms across lower sternum with tucked soft-fist hands (no wide "X").
      setVec3(spec.leftHandTarget, -(rx * 0.42), chestY - th * 0.01 + b * 0.006, frontZ + clr + 0.048);
      setVec3(spec.rightHandTarget, rx * 0.42, chestY + th * 0.04 + b * 0.006, frontZ + clr + 0.088);
      setVec3(spec.leftPoleDir, 0.46, -0.84, -0.28);
      setVec3(spec.rightPoleDir, -0.46, -0.84, -0.28);
      setEuler3(spec.leftWristEuler, 0.28, -0.18, -0.46);
      setEuler3(spec.rightWristEuler, 0.28, 0.18, 0.46);
      spec.leftHandShape = 'fist_soft';
      spec.rightHandShape = 'fist_soft';
      spec.clearance = clr + 0.006;
      spec.clavicleCoupling = 0.24;
      break;

    case 'energetic_open': {
      const gesture = Math.sin(timeSec * 2.6) * amp;
      spec.stanceId = 'energetic_open';
      setEuler3(spec.hipsEuler, 0, gesture * 0.020, -0.012);
      setEuler3(spec.spineEuler, 0.028 + amp * 0.020 + b * 0.012, 0, 0.014);
      setEuler3(spec.chestEuler, 0.016 + b * 0.010, gesture * 0.032, -0.008);
      // Asymmetric open presenting pose (palms rotated open/up, never double thumbs-up or T-pose).
      setVec3(
        spec.leftHandTarget,
        Math.max(rx * 0.96, sw * 0.78),
        chestY - th * 0.08 + gesture * 0.024,
        frontZ + clr + 0.072 + amp * 0.020,
      );
      setVec3(
        spec.rightHandTarget,
        -Math.max(rx * 1.18, sw * 0.96),
        chestY + th * 0.05 - gesture * 0.028,
        frontZ + clr + 0.092 + amp * 0.025,
      );
      setVec3(spec.leftPoleDir, 0.38, -0.86, -0.34);
      setVec3(spec.rightPoleDir, -0.40, -0.86, -0.32);
      setEuler3(spec.leftWristEuler, -0.42, -0.10, -0.06);
      setEuler3(spec.rightWristEuler, -0.62, 0.14, 0.08);
      spec.leftHandShape = 'relaxed_open';
      spec.rightHandShape = amp > 0.35 ? 'soft_point' : 'explanatory';
      spec.clearance = clr;
      spec.clavicleCoupling = 0.24;
      break;
    }
  }

  return options.mirrored ? mirrorStanceTargetSpecInPlace(spec) : spec;
}

const _armIkPoleScratch: Vec3Like = { x: 0, y: 0, z: 0 };
const _armIkInputScratch: ArmIkInput = {
  side: 'left',
  claviclePos: { x: 0, y: 0, z: 0 },
  upperArmPos: { x: 0, y: 0, z: 0 },
  targetPos: { x: 0, y: 0, z: 0 },
  upperArmLen: 0.26,
  lowerArmLen: 0.23,
  poleDir: _armIkPoleScratch,
  parentWorldQuat: [0, 0, 0, 1],
  clavicleCoupling: 0.25,
  metaVersion: '1',
};

function solveArmWithElbowGuard(
  side: ArmSide,
  claviclePos: Vec3Like,
  upperArmPos: Vec3Like,
  handTarget: Vec3Like,
  poleDir: Vec3Like,
  metrics: VrmAutoRigMetrics,
  parentWorldQuat: QuatXYZW,
  clavicleCoupling: number,
  clearance: number,
  metaVersion: VrmMetaSpecVersion | string | null | undefined,
  ikOut: ReturnType<typeof createArmIkResult>,
): void {
  const s = side === 'left' ? 1 : -1;
  const elbowClearance = Math.max(0.005, clearance * 0.5);
  projectOutsideTorsoCapsule(handTarget, metrics, clearance, handTarget);

  _armIkPoleScratch.x = poleDir.x;
  _armIkPoleScratch.y = poleDir.y;
  _armIkPoleScratch.z = poleDir.z;
  _armIkInputScratch.side = side;
  _armIkInputScratch.claviclePos = claviclePos;
  _armIkInputScratch.upperArmPos = upperArmPos;
  _armIkInputScratch.targetPos = handTarget;
  _armIkInputScratch.upperArmLen = metrics.upperArmLen;
  _armIkInputScratch.lowerArmLen = metrics.lowerArmLen;
  _armIkInputScratch.parentWorldQuat = parentWorldQuat;
  _armIkInputScratch.clavicleCoupling = clavicleCoupling;
  _armIkInputScratch.metaVersion = metaVersion;

  for (let attempt = 0; attempt < 4; attempt++) {
    solveTwoBoneArmIk(_armIkInputScratch, ikOut);
    if (isOutsideBodyCapsules(ikOut.elbowPos, metrics, elbowClearance, 1e-4)) {
      break;
    }
    // Bias elbows outward and slightly down/back so they never hike up into the armpits.
    _armIkPoleScratch.x += s * 0.45;
    _armIkPoleScratch.y -= 0.08;
    _armIkPoleScratch.z -= 0.12;
    if (attempt >= 1) {
      handTarget.x += s * 0.018;
      handTarget.z += 0.025;
      projectOutsideTorsoCapsule(handTarget, metrics, clearance, handTarget);
    }
  }
}

/** Fixed order of all 41 procedural normalized bones (avoids Object.keys allocations in rAF). */
export const PROCEDURAL_VRM_BONE_NAMES: readonly ProceduralVrmBoneName[] = [
  'hips',
  'spine',
  'chest',
  'leftShoulder',
  'rightShoulder',
  'leftUpperArm',
  'rightUpperArm',
  'leftLowerArm',
  'rightLowerArm',
  'leftHand',
  'rightHand',
  'leftThumbMetacarpal',
  'leftThumbProximal',
  'leftThumbDistal',
  'leftIndexProximal',
  'leftIndexIntermediate',
  'leftIndexDistal',
  'leftMiddleProximal',
  'leftMiddleIntermediate',
  'leftMiddleDistal',
  'leftRingProximal',
  'leftRingIntermediate',
  'leftRingDistal',
  'leftLittleProximal',
  'leftLittleIntermediate',
  'leftLittleDistal',
  'rightThumbMetacarpal',
  'rightThumbProximal',
  'rightThumbDistal',
  'rightIndexProximal',
  'rightIndexIntermediate',
  'rightIndexDistal',
  'rightMiddleProximal',
  'rightMiddleIntermediate',
  'rightMiddleDistal',
  'rightRingProximal',
  'rightRingIntermediate',
  'rightRingDistal',
  'rightLittleProximal',
  'rightLittleIntermediate',
  'rightLittleDistal',
] as const;

export function createEvaluatedBodyStance(): EvaluatedBodyStance {
  const boneQuaternions = {} as Record<ProceduralVrmBoneName, QuatXYZW>;
  for (let i = 0; i < PROCEDURAL_VRM_BONE_NAMES.length; i++) {
    boneQuaternions[PROCEDURAL_VRM_BONE_NAMES[i]] = [0, 0, 0, 1];
  }
  return {
    stanceId: 'relaxed_left_weight',
    mirrored: false,
    leftHandTarget: { x: 0, y: 0, z: 0 },
    rightHandTarget: { x: 0, y: 0, z: 0 },
    leftElbowPos: { x: 0, y: 0, z: 0 },
    rightElbowPos: { x: 0, y: 0, z: 0 },
    leftWristPos: { x: 0, y: 0, z: 0 },
    rightWristPos: { x: 0, y: 0, z: 0 },
    leftHandShape: 'rest',
    rightHandShape: 'rest',
    leftWristEuler: { x: 0, y: 0, z: 0 },
    rightWristEuler: { x: 0, y: 0, z: 0 },
    boneQuaternions,
  };
}

function writeEulerQuatInPlace(
  rx: number,
  ry: number,
  rz: number,
  metaVersion: VrmMetaSpecVersion | string | null | undefined,
  out: QuatXYZW,
): void {
  const xz = metaVersion === '0' ? -1 : 1;
  _eScratch.set(rx * xz, ry, rz * xz, 'XYZ');
  _qTmp.setFromEuler(_eScratch).normalize();
  out[0] = _qTmp.x;
  out[1] = _qTmp.y;
  out[2] = _qTmp.z;
  out[3] = _qTmp.w;
}

function writeFingerShapeQuaternionsInPlace(
  shape: HandShapeId,
  side: ArmSide,
  metaVersion: VrmMetaSpecVersion | string | null | undefined,
  targetBoneQuats: Record<ProceduralVrmBoneName, QuatXYZW>,
  curlScale = 1.0,
): void {
  const s = side === 'left' ? 1 : -1;
  const k = clampRange(curlScale, 0, 1.25);
  const p = HAND_SHAPE_PROFILES[shape];
  const prefix = side;
  const set = (suffix: FingerBoneSuffix, rx: number, ry: number, rz: number) => {
    writeEulerQuatInPlace(rx, ry, rz, metaVersion, targetBoneQuats[`${prefix}${suffix}` as ProceduralVrmBoneName]);
  };

  set('ThumbMetacarpal', p.thumbMeta[0] * k, s * p.thumbMeta[1] * k, -s * p.thumbMeta[2] * k);
  set('ThumbProximal', 0.03 * k, s * p.thumbProx[0] * k, -s * p.thumbProx[1] * k);
  set('ThumbDistal', 0, -s * 0.04 * k, -s * p.thumbDist * k);

  set('IndexProximal', 0, 0, -s * p.index[0] * k);
  set('IndexIntermediate', 0, 0, -s * p.index[1] * k);
  set('IndexDistal', 0, 0, -s * p.index[2] * k);

  set('MiddleProximal', 0, 0, -s * p.middle[0] * k);
  set('MiddleIntermediate', 0, 0, -s * p.middle[1] * k);
  set('MiddleDistal', 0, 0, -s * p.middle[2] * k);

  set('RingProximal', 0, 0, -s * p.ring[0] * k);
  set('RingIntermediate', 0, 0, -s * p.ring[1] * k);
  set('RingDistal', 0, 0, -s * p.ring[2] * k);

  set('LittleProximal', 0, 0, -s * p.little[0] * k);
  set('LittleIntermediate', 0, 0, -s * p.little[1] * k);
  set('LittleDistal', 0, 0, -s * p.little[2] * k);
}

function copyQuat(dst: QuatXYZW, src: QuatXYZW): void {
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
  dst[3] = src[3];
}

function writeClampedWristInPlace(src: BoneEulerTuple, dst: BoneEulerTuple): void {
  dst.x = clampRange(src.x, WRIST_ANATOMICAL_LIMITS.minX, WRIST_ANATOMICAL_LIMITS.maxX);
  dst.y = clampRange(src.y, WRIST_ANATOMICAL_LIMITS.minY, WRIST_ANATOMICAL_LIMITS.maxY);
  dst.z = clampRange(src.z, WRIST_ANATOMICAL_LIMITS.minZ, WRIST_ANATOMICAL_LIMITS.maxZ);
}

const _lClavPivot: Vec3Like = { x: 0, y: 0, z: 0 };
const _rClavPivot: Vec3Like = { x: 0, y: 0, z: 0 };
const _lUpperPivot: Vec3Like = { x: 0, y: 0, z: 0 };
const _rUpperPivot: Vec3Like = { x: 0, y: 0, z: 0 };
const _parentQuatScratch: QuatXYZW = [0, 0, 0, 1];
const _tmpQuatScratch: QuatXYZW = [0, 0, 0, 1];

function transformPivotByTorsoInPlace(
  pos: Vec3Like,
  hipsPos: Vec3Like,
  chestWorldQuat: THREE.Quaternion,
  out: Vec3Like,
): void {
  _vTmp.set(pos.x - hipsPos.x, pos.y - hipsPos.y, pos.z - hipsPos.z).applyQuaternion(chestWorldQuat);
  out.x = hipsPos.x + _vTmp.x;
  out.y = hipsPos.y + _vTmp.y;
  out.z = hipsPos.z + _vTmp.z;
}

/**
 * Zero-GC evaluator accepting a pre-filtered/smoothed `StanceTargetSpec` (e.g. post-SecondOrderVec3).
 * Always projects hands and guards elbows against torso/head capsules AFTER dynamics.
 */
export function evaluateBodyStanceFromSpec(
  spec: StanceTargetSpec,
  metrics: VrmAutoRigMetrics,
  options: { metaVersion?: VrmMetaSpecVersion | string | null; mirrored?: boolean; fingerCurlScale?: number } = {},
  out?: EvaluatedBodyStance,
): EvaluatedBodyStance {
  const res = out ?? createEvaluatedBodyStance();
  const metaVersion = options.metaVersion ?? '1';
  const curlScale = options.fingerCurlScale ?? 1.0;

  eulerToQuat(spec.hipsEuler, _qHips);
  eulerToQuat(spec.spineEuler, _qSpine);
  eulerToQuat(spec.chestEuler, _qChest);
  _qSpineWorld.multiplyQuaternions(_qHips, _qSpine).normalize();
  _qChestWorld.multiplyQuaternions(_qSpineWorld, _qChest).normalize();
  _parentQuatScratch[0] = _qChestWorld.x;
  _parentQuatScratch[1] = _qChestWorld.y;
  _parentQuatScratch[2] = _qChestWorld.z;
  _parentQuatScratch[3] = _qChestWorld.w;

  transformPivotByTorsoInPlace(metrics.leftShoulderPos, metrics.hipsPos, _qChestWorld, _lClavPivot);
  transformPivotByTorsoInPlace(metrics.rightShoulderPos, metrics.hipsPos, _qChestWorld, _rClavPivot);
  transformPivotByTorsoInPlace(metrics.leftUpperArmPos, metrics.hipsPos, _qChestWorld, _lUpperPivot);
  transformPivotByTorsoInPlace(metrics.rightUpperArmPos, metrics.hipsPos, _qChestWorld, _rUpperPivot);

  _leftTargetOut.x = spec.leftHandTarget.x;
  _leftTargetOut.y = spec.leftHandTarget.y;
  _leftTargetOut.z = spec.leftHandTarget.z;
  _rightTargetOut.x = spec.rightHandTarget.x;
  _rightTargetOut.y = spec.rightHandTarget.y;
  _rightTargetOut.z = spec.rightHandTarget.z;

  solveArmWithElbowGuard(
    'left',
    _lClavPivot,
    _lUpperPivot,
    _leftTargetOut,
    spec.leftPoleDir,
    metrics,
    _parentQuatScratch,
    spec.clavicleCoupling,
    spec.clearance,
    metaVersion,
    _leftIkScratch,
  );
  solveArmWithElbowGuard(
    'right',
    _rClavPivot,
    _rUpperPivot,
    _rightTargetOut,
    spec.rightPoleDir,
    metrics,
    _parentQuatScratch,
    spec.clavicleCoupling,
    spec.clearance,
    metaVersion,
    _rightIkScratch,
  );

  writeClampedWristInPlace(spec.leftWristEuler, res.leftWristEuler);
  writeClampedWristInPlace(spec.rightWristEuler, res.rightWristEuler);

  const bq = res.boneQuaternions;
  _tmpQuatScratch[0] = _qHips.x;
  _tmpQuatScratch[1] = _qHips.y;
  _tmpQuatScratch[2] = _qHips.z;
  _tmpQuatScratch[3] = _qHips.w;
  toVrmBoneQuaternion(_tmpQuatScratch, metaVersion, bq.hips);

  _tmpQuatScratch[0] = _qSpine.x;
  _tmpQuatScratch[1] = _qSpine.y;
  _tmpQuatScratch[2] = _qSpine.z;
  _tmpQuatScratch[3] = _qSpine.w;
  toVrmBoneQuaternion(_tmpQuatScratch, metaVersion, bq.spine);

  _tmpQuatScratch[0] = _qChest.x;
  _tmpQuatScratch[1] = _qChest.y;
  _tmpQuatScratch[2] = _qChest.z;
  _tmpQuatScratch[3] = _qChest.w;
  toVrmBoneQuaternion(_tmpQuatScratch, metaVersion, bq.chest);

  copyQuat(bq.leftShoulder, _leftIkScratch.clavicleQuat);
  copyQuat(bq.rightShoulder, _rightIkScratch.clavicleQuat);
  copyQuat(bq.leftUpperArm, _leftIkScratch.upperArmQuat);
  copyQuat(bq.rightUpperArm, _rightIkScratch.upperArmQuat);
  copyQuat(bq.leftLowerArm, _leftIkScratch.lowerArmQuat);
  copyQuat(bq.rightLowerArm, _rightIkScratch.lowerArmQuat);

  writeEulerQuatInPlace(res.leftWristEuler.x, res.leftWristEuler.y, res.leftWristEuler.z, metaVersion, bq.leftHand);
  writeEulerQuatInPlace(res.rightWristEuler.x, res.rightWristEuler.y, res.rightWristEuler.z, metaVersion, bq.rightHand);

  writeFingerShapeQuaternionsInPlace(spec.leftHandShape, 'left', metaVersion, bq, curlScale);
  writeFingerShapeQuaternionsInPlace(spec.rightHandShape, 'right', metaVersion, bq, curlScale);

  res.stanceId = spec.stanceId;
  res.mirrored = Boolean(options.mirrored);
  res.leftHandTarget.x = _leftTargetOut.x;
  res.leftHandTarget.y = _leftTargetOut.y;
  res.leftHandTarget.z = _leftTargetOut.z;
  res.rightHandTarget.x = _rightTargetOut.x;
  res.rightHandTarget.y = _rightTargetOut.y;
  res.rightHandTarget.z = _rightTargetOut.z;
  res.leftElbowPos.x = _leftIkScratch.elbowPos.x;
  res.leftElbowPos.y = _leftIkScratch.elbowPos.y;
  res.leftElbowPos.z = _leftIkScratch.elbowPos.z;
  res.rightElbowPos.x = _rightIkScratch.elbowPos.x;
  res.rightElbowPos.y = _rightIkScratch.elbowPos.y;
  res.rightElbowPos.z = _rightIkScratch.elbowPos.z;
  res.leftWristPos.x = _leftIkScratch.wristPos.x;
  res.leftWristPos.y = _leftIkScratch.wristPos.y;
  res.leftWristPos.z = _leftIkScratch.wristPos.z;
  res.rightWristPos.x = _rightIkScratch.wristPos.x;
  res.rightWristPos.y = _rightIkScratch.wristPos.y;
  res.rightWristPos.z = _rightIkScratch.wristPos.z;
  res.leftHandShape = spec.leftHandShape;
  res.rightHandShape = spec.rightHandShape;
  return res;
}

/**
 * Evaluates a full AutoRigMetrics-relative macro-stance (torso + clavicle/arm IK + safe wrists +
 * cascaded finger shapes), protected by the torso/head elliptical anti-clipping capsules.
 */
export function evaluateBodyStance(
  stanceId: BodyStanceId,
  metrics: VrmAutoRigMetrics,
  options: EvaluateBodyStanceOptions = {},
  out?: EvaluatedBodyStance,
): EvaluatedBodyStance {
  const spec = buildStanceTargetSpec(stanceId, metrics, options);
  return evaluateBodyStanceFromSpec(
    spec,
    metrics,
    { metaVersion: options.metaVersion ?? '1', mirrored: Boolean(options.mirrored) },
    out,
  );
}
