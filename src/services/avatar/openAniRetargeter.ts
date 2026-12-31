import {
  ARKIT_52_NAMES,
  clamp01,
  clampRange,
  type ArkitBlendshapeMap,
  type ArkitBlendshapeName,
} from './types.ts';
import { getVrmAxisSign, type VrmMetaSpecVersion } from './vrmPoseHelper.ts';

export type QuatXYZW = [number, number, number, number];
export type Vec3 = [number, number, number];

/**
 * Exact 52-channel Apple ARKit index order emitted by openani-1-face.safetensors.
 * NOTE: OpenAmadeus's ARKIT_52_NAMES is alphabetical; NEVER map by positional index!
 */
export const OPENANI_ARKIT_52_ORDER: readonly ArkitBlendshapeName[] = [
  'eyeBlinkLeft',
  'eyeLookDownLeft',
  'eyeLookInLeft',
  'eyeLookOutLeft',
  'eyeLookUpLeft',
  'eyeSquintLeft',
  'eyeWideLeft',
  'eyeBlinkRight',
  'eyeLookDownRight',
  'eyeLookInRight',
  'eyeLookOutRight',
  'eyeLookUpRight',
  'eyeSquintRight',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawRight',
  'jawOpen',
  'mouthClose',
  'mouthFunnel',
  'mouthPucker',
  'mouthLeft',
  'mouthRight',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'noseSneerLeft',
  'noseSneerRight',
  'tongueOut',
] as const;

/** OpenANI-1 61-joint parent hierarchy (matches openani_vendor/features.py PARENTS). */
export const OPENANI_PARENTS: readonly number[] = [
  -1, 0, 1, 2, 3, 4, 5, 6, 7, 5, 9, 10, 11, 12, 13, 14, 12, 16, 17, 12, 19, 20, 21, 12, 23, 24, 25,
  12, 27, 28, 29, 5, 31, 32, 33, 34, 35, 36, 34, 38, 39, 34, 41, 42, 43, 34, 45, 46, 47, 34, 49, 50,
  51, 0, 53, 54, 55, 0, 57, 58, 59,
] as const;

export type OpenAniVrmBoneName =
  | 'spine'
  | 'chest'
  | 'upperChest'
  | 'neck'
  | 'head'
  | 'leftShoulder'
  | 'leftUpperArm'
  | 'leftLowerArm'
  | 'leftHand'
  | 'rightShoulder'
  | 'rightUpperArm'
  | 'rightLowerArm'
  | 'rightHand';

interface DrivenBoneSpec {
  name: OpenAniVrmBoneName;
  boneIndex: number;
  parentBone: OpenAniVrmBoneName | null;
}

/**
 * Driven upper-body VRM humanoid bones in parent-first order.
 * Hips & legs remain grounded/stabilized separately (matching upstream rig.py).
 */
const DRIVEN_BONES: readonly DrivenBoneSpec[] = [
  { name: 'spine', boneIndex: 2, parentBone: null },
  { name: 'chest', boneIndex: 5, parentBone: 'spine' },
  { name: 'neck', boneIndex: 6, parentBone: 'chest' },
  { name: 'head', boneIndex: 8, parentBone: 'neck' },
  { name: 'leftShoulder', boneIndex: 9, parentBone: 'chest' },
  { name: 'leftUpperArm', boneIndex: 10, parentBone: 'leftShoulder' },
  { name: 'leftLowerArm', boneIndex: 11, parentBone: 'leftUpperArm' },
  { name: 'leftHand', boneIndex: 12, parentBone: 'leftLowerArm' },
  { name: 'rightShoulder', boneIndex: 31, parentBone: 'chest' },
  { name: 'rightUpperArm', boneIndex: 32, parentBone: 'rightShoulder' },
  { name: 'rightLowerArm', boneIndex: 33, parentBone: 'rightUpperArm' },
  { name: 'rightHand', boneIndex: 34, parentBone: 'rightLowerArm' },
];

/** Hard horizontal pelvis drift ceiling: 1.8 cm (strictly < 2.0 cm T3 gate). */
export const MAX_PELVIS_DRIFT_M = 0.018;
/** Maximum allowed residual heading yaw in degrees (azimuth-locked camera). */
export const MAX_HEADING_YAW_DEG = 12.0;
/** Vertical hip bounce clamp around auto-grounded Y = 0 (meters). */
export const MAX_VERTICAL_BOUNCE_M = 0.035;

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

export type ArkitChannelOrder = 'apple' | 'alphabetical';

export interface OpenAniPoseFrame {
  clockMs: number;
  joints61: QuatXYZW[];
  rootPos: Vec3;
  rootYaw: number;
  arkit52: number[];
  faceOnly: boolean;
  arkitOrder: ArkitChannelOrder;
}

export interface OpenAniPosePacket {
  provider?: string;
  face_only?: boolean;
  arkit_order?: ArkitChannelOrder;
  turn_id?: string;
  start_clock_ms: number;
  fps?: number;
  joints_61?: number[][][];
  root_pos?: number[][];
  root_yaw?: number[];
  arkit_52?: number[][];
}

export interface OpenAniRetargetSample {
  active: boolean;
  /** True when the active packet carries ARKit-52 facial channels only (body remains on Layers 1/2/VRMA). */
  faceOnly: boolean;
  /** Weight in [0, 1] for smooth 250 ms entry/exit crossfade with procedural layers. */
  blendWeight: number;
  boneQuaternions: Partial<Record<OpenAniVrmBoneName, QuatXYZW>>;
  /** Stabilized local hip offset [dx, dy, dz] in meters (auto-grounded at Y=0). */
  hipsOffset: Vec3;
  /** Residual horizontal pelvis drift in cm (guaranteed < 2.0 cm). */
  pelvisDriftCm: number;
  /** Clamped residual pelvis heading in degrees (guaranteed within ±12 deg). */
  headingDeg: number;
  /** Named ARKit-52 map (ready to feed into FacialArbitrator). */
  arkit52: Partial<ArkitBlendshapeMap>;
  /** Frame timestamp in seconds for AudioContext sync telemetry. */
  frameTimeSec: number;
}

export function quatNormalize(q: QuatXYZW): QuatXYZW {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!Number.isFinite(len) || len < 1e-8) return [0, 0, 0, 1];
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

export function quatMultiply(a: QuatXYZW, b: QuatXYZW): QuatXYZW {
  const [ax, ay, az, aw] = a;
  const [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function quatConjugate(q: QuatXYZW): QuatXYZW {
  return [-q[0], -q[1], -q[2], q[3]];
}

export function quatFromAxisY(rad: number): QuatXYZW {
  const half = rad * 0.5;
  return [0, Math.sin(half), 0, Math.cos(half)];
}

export function quatSlerp(a: QuatXYZW, b: QuatXYZW, t: number): QuatXYZW {
  let bx = b[0];
  let by = b[1];
  let bz = b[2];
  let bw = b[3];
  let dot = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }
  if (dot > 0.9995) {
    return quatNormalize([
      a[0] + (bx - a[0]) * t,
      a[1] + (by - a[1]) * t,
      a[2] + (bz - a[2]) * t,
      a[3] + (bw - a[3]) * t,
    ]);
  }
  const theta = Math.acos(clampRange(dot, -1, 1));
  const sinTheta = Math.sin(theta);
  const wA = Math.sin((1 - t) * theta) / sinTheta;
  const wB = Math.sin(t * theta) / sinTheta;
  return quatNormalize([
    a[0] * wA + bx * wB,
    a[1] * wA + by * wB,
    a[2] * wA + bz * wB,
    a[3] * wA + bw * wB,
  ]);
}

/**
 * Converts a canonical VRM 1.0 normalized bone quaternion (+X char left, +Y up, +Z forward)
 * to VRM 0.x or VRM 1.0 normalized bone space.
 *
 * Derivation (verified against upstream rig.py & vrmPoseHelper.ts):
 * - OpenANI-1 rig.py applies `UPRIGHT * mirrored(world[b]) * UPRIGHT_INV`.
 *   Since `mirrored(x, y, z, w) = (x, -y, -z, w)` and conjugation by `UPRIGHT = Rx(180°)`
 *   also maps `(x, y, z, w) -> (x, -y, -z, w)`, the two flips cancel cleanly, yielding
 *   a canonical right-handed VRM 1.0 T-pose quaternion `(qx, qy, qz, qw)`.
 * - For VRM 0.x (`metaVersion === '0'`), `VRMUtils.rotateVRM0` leaves normalized bones
 *   rotated 180° around Y, so conjugating by `Ry(180°)` maps `(qx, qy, qz, qw) -> (-qx, +qy, -qz, qw)`,
 *   matching `getVrmAxisSign('0') === -1` in `vrmPoseHelper.ts`.
 */
export function convertCanonicalQuatToVrm(
  q: QuatXYZW,
  metaVersion: VrmMetaSpecVersion = '1',
): QuatXYZW {
  const xz = getVrmAxisSign(metaVersion);
  return quatNormalize([q[0] * xz, q[1], q[2] * xz, q[3]]);
}

/** Maps a 52-float ARKit vector (Apple enum or alphabetical wav2arkit order) onto OpenAmadeus's named map. */
export function mapOpenAniArkit52(
  values: readonly number[] | undefined,
  order: ArkitChannelOrder = 'apple',
): Partial<ArkitBlendshapeMap> {
  const out: Partial<ArkitBlendshapeMap> = {};
  if (!values || values.length === 0) return out;
  const channelOrder = order === 'alphabetical' ? ARKIT_52_NAMES : OPENANI_ARKIT_52_ORDER;
  const limit = Math.min(values.length, channelOrder.length);
  for (let i = 0; i < limit; i++) {
    const v = values[i];
    if (Number.isFinite(v)) {
      out[channelOrder[i]] = clamp01(v);
    }
  }
  return out;
}

/**
 * Pure, WebGL-free OpenANI-1 retargeter & physical stabilizer:
 * - Temporal ring-buffer indexed by AudioContext clock (ms) with slerp/lerp interpolation
 * - Elastic pelvis-lock guaranteeing residual horizontal drift < 2.0 cm over unbounded duration
 * - Heading-clamp (±12 deg) aligned with VrmAvatarStage azimuth lock
 * - Auto-grounding at Y = 0
 * - Named ARKit-52 mapping ready for Layer 5 FacialArbitrator
 */
export class OpenAniRetargeter {
  private frames: OpenAniPoseFrame[] = [];
  private blendWeight = 0;
  private originRoot: Vec3 | null = null;
  private lockedX = 0;
  private lockedZ = 0;
  private lockedYawRad = 0;
  private lastRawX = 0;
  private lastRawZ = 0;
  private lastRawYawRad = 0;
  private hasLastRaw = false;

  reset(hard = false): void {
    this.frames = [];
    if (hard) {
      this.blendWeight = 0;
      this.originRoot = null;
      this.lockedX = 0;
      this.lockedZ = 0;
      this.lockedYawRad = 0;
      this.hasLastRaw = false;
    }
  }

  getBufferedFrameCount(): number {
    return this.frames.length;
  }

  pushPacket(packet: OpenAniPosePacket): void {
    const fps = packet.fps && packet.fps > 0 ? packet.fps : 30;
    const stepMs = 1000 / fps;
    const startMs = Number.isFinite(packet.start_clock_ms) ? packet.start_clock_ms : 0;
    const hasJoints = Array.isArray(packet.joints_61) && packet.joints_61.length > 0;
    const hasArkit = Array.isArray(packet.arkit_52) && packet.arkit_52.length > 0;
    const faceOnly = Boolean(packet.face_only) || (!hasJoints && hasArkit);
    const count = hasJoints && !faceOnly ? packet.joints_61!.length : hasArkit ? packet.arkit_52!.length : 0;
    if (count === 0) return;

    const arkitOrder: ArkitChannelOrder =
      packet.arkit_order === 'alphabetical' ? 'alphabetical' : 'apple';

    // Rewind overlapping future uncommitted frames when a refined window arrives
    const rewindFromMs = startMs - 2;
    let keepLen = this.frames.length;
    while (keepLen > 0 && this.frames[keepLen - 1].clockMs >= rewindFromMs) {
      keepLen -= 1;
    }
    if (keepLen < this.frames.length) {
      this.frames.length = keepLen;
    }

    for (let i = 0; i < count; i++) {
      const arkit52 = Array.isArray(packet.arkit_52?.[i]) ? packet.arkit_52![i] : [];
      if (faceOnly) {
        if (arkit52.length === 0) continue;
        this.frames.push({
          clockMs: startMs + i * stepMs,
          joints61: [],
          rootPos: [0, 0, 0],
          rootYaw: 0,
          arkit52,
          faceOnly: true,
          arkitOrder,
        });
        continue;
      }

      const rawJoints = packet.joints_61![i];
      if (!Array.isArray(rawJoints) || rawJoints.length < 35) continue;
      const joints61: QuatXYZW[] = new Array(rawJoints.length);
      for (let j = 0; j < rawJoints.length; j++) {
        const q = rawJoints[j];
        joints61[j] =
          Array.isArray(q) && q.length >= 4
            ? quatNormalize([Number(q[0]) || 0, Number(q[1]) || 0, Number(q[2]) || 0, Number(q[3]) || 1])
            : [0, 0, 0, 1];
      }
      const rp = packet.root_pos?.[i];
      const rootPos: Vec3 =
        Array.isArray(rp) && rp.length >= 3
          ? [Number(rp[0]) || 0, Number(rp[1]) || 0, Number(rp[2]) || 0]
          : [0, 0, 0];
      const rootYaw = Number(packet.root_yaw?.[i] ?? 0) || 0;

      this.frames.push({
        clockMs: startMs + i * stepMs,
        joints61,
        rootPos,
        rootYaw,
        arkit52,
        faceOnly: false,
        arkitOrder,
      });
    }

    // Keep ring-buffer bounded (~10 s @ 30 FPS)
    if (this.frames.length > 320) {
      this.frames.splice(0, this.frames.length - 320);
    }
  }

  /**
   * Samples & retargets the buffered motion at `audioClockMs` for the target VRM version.
   * Advances elastic pelvis-lock & heading-clamp with `dtSec`.
   */
  sample(
    audioClockMs: number,
    dtSec: number,
    metaVersion: VrmMetaSpecVersion = '1',
  ): OpenAniRetargetSample {
    const dt = clampRange(Number.isFinite(dtSec) ? dtSec : 1 / 60, 0.001, 0.05);

    // Prune stale frames more than 500 ms behind playback clock
    while (this.frames.length > 2 && this.frames[1].clockMs < audioClockMs - 500) {
      this.frames.shift();
    }

    const pair = this.findBracketingFrames(audioClockMs);
    if (!pair) {
      // Smooth 250 ms fade-out back to procedural idle
      this.blendWeight = Math.max(0, this.blendWeight - dt / 0.25);
      // Elastic return to origin while inactive
      const decay = Math.exp(-dt * 8.0);
      this.lockedX *= decay;
      this.lockedZ *= decay;
      this.lockedYawRad *= decay;
      return {
        active: false,
        faceOnly: false,
        blendWeight: this.blendWeight,
        boneQuaternions: {},
        hipsOffset: [this.lockedX, 0, this.lockedZ],
        pelvisDriftCm: Math.hypot(this.lockedX, this.lockedZ) * 100,
        headingDeg: this.lockedYawRad * RAD2DEG,
        arkit52: {},
        frameTimeSec: audioClockMs / 1000,
      };
    }

    // Smooth 250 ms fade-in
    this.blendWeight = Math.min(1, this.blendWeight + dt / 0.25);

    const { a, b, alpha } = pair;
    if (a.faceOnly || b.faceOnly || a.joints61.length === 0 || b.joints61.length === 0) {
      const decay = Math.exp(-dt * 8.0);
      this.lockedX *= decay;
      this.lockedZ *= decay;
      this.lockedYawRad *= decay;
      const arkitLen = Math.min(a.arkit52.length, b.arkit52.length, ARKIT_52_NAMES.length);
      const interpArkit: number[] = new Array(arkitLen);
      for (let i = 0; i < arkitLen; i++) {
        interpArkit[i] = a.arkit52[i] + (b.arkit52[i] - a.arkit52[i]) * alpha;
      }
      return {
        active: true,
        faceOnly: true,
        blendWeight: this.blendWeight,
        boneQuaternions: {},
        hipsOffset: [0, 0, 0],
        pelvisDriftCm: 0,
        headingDeg: 0,
        arkit52: mapOpenAniArkit52(interpArkit, a.arkitOrder),
        frameTimeSec: (a.clockMs + (b.clockMs - a.clockMs) * alpha) / 1000,
      };
    }
    const rawPos: Vec3 = [
      a.rootPos[0] + (b.rootPos[0] - a.rootPos[0]) * alpha,
      a.rootPos[1] + (b.rootPos[1] - a.rootPos[1]) * alpha,
      a.rootPos[2] + (b.rootPos[2] - a.rootPos[2]) * alpha,
    ];
    const rawYaw = a.rootYaw + (b.rootYaw - a.rootYaw) * alpha;

    // 1. Elastic pelvis-lock (< 2.0 cm) + heading-clamp (±12 deg) + auto-grounding (Y=0)
    if (!this.originRoot) {
      this.originRoot = [...rawPos];
    }
    const deltaX = this.hasLastRaw ? rawPos[0] - this.lastRawX : 0;
    const deltaZ = this.hasLastRaw ? rawPos[2] - this.lastRawZ : 0;
    const deltaYaw = this.hasLastRaw ? rawYaw - this.lastRawYawRad : 0;
    this.lastRawX = rawPos[0];
    this.lastRawZ = rawPos[2];
    this.lastRawYawRad = rawYaw;
    this.hasLastRaw = true;

    // Integrate subtle local motion delta, damped strongly back toward (0, 0)
    const springDecay = Math.exp(-dt * 6.5);
    this.lockedX = (this.lockedX + deltaX * 0.25) * springDecay;
    this.lockedZ = (this.lockedZ + deltaZ * 0.25) * springDecay;

    const radial = Math.hypot(this.lockedX, this.lockedZ);
    if (radial > MAX_PELVIS_DRIFT_M) {
      const scale = MAX_PELVIS_DRIFT_M / radial;
      this.lockedX *= scale;
      this.lockedZ *= scale;
    }

    const maxYawRad = MAX_HEADING_YAW_DEG * DEG2RAD;
    this.lockedYawRad = clampRange(
      (this.lockedYawRad + deltaYaw * 0.35) * Math.exp(-dt * 5.0),
      -maxYawRad,
      maxYawRad,
    );

    const bounceY = clampRange(rawPos[1] - this.originRoot[1], -MAX_VERTICAL_BOUNCE_M, MAX_VERTICAL_BOUNCE_M);
    const pelvisDriftCm = Math.hypot(this.lockedX, this.lockedZ) * 100;

    // 2. Interpolate 61 local quaternions & compute forward kinematics in canonical VRM 1.0 space
    const numJoints = Math.min(a.joints61.length, b.joints61.length, OPENANI_PARENTS.length);
    const world: QuatXYZW[] = new Array(numJoints);
    for (let j = 0; j < numJoints; j++) {
      const local = alpha > 1e-4 ? quatSlerp(a.joints61[j], b.joints61[j], alpha) : a.joints61[j];
      const parent = OPENANI_PARENTS[j];
      world[j] = parent < 0 ? local : quatNormalize(quatMultiply(world[parent], local));
    }

    // Strip unbounded root Y-heading drift, keeping only clamped residual heading
    const yawCancel = quatFromAxisY(-rawYaw + this.lockedYawRad);
    const worldVrm1: Partial<Record<OpenAniVrmBoneName, QuatXYZW>> = {};
    const boneQuaternions: Partial<Record<OpenAniVrmBoneName, QuatXYZW>> = {};

    for (let i = 0; i < DRIVEN_BONES.length; i++) {
      const spec = DRIVEN_BONES[i];
      if (spec.boneIndex >= numJoints) continue;
      const wCanon = quatNormalize(quatMultiply(yawCancel, world[spec.boneIndex]));
      worldVrm1[spec.name] = wCanon;

      const parentWorld = spec.parentBone ? worldVrm1[spec.parentBone] : undefined;
      const localCanon = parentWorld
        ? quatNormalize(quatMultiply(quatConjugate(parentWorld), wCanon))
        : wCanon;

      boneQuaternions[spec.name] = convertCanonicalQuatToVrm(localCanon, metaVersion);
    }

    // 3. Interpolate 52 ARKit blendshapes and map by canonical name
    const arkitLen = Math.min(a.arkit52.length, b.arkit52.length, OPENANI_ARKIT_52_ORDER.length);
    const interpArkit: number[] = new Array(arkitLen);
    for (let i = 0; i < arkitLen; i++) {
      interpArkit[i] = a.arkit52[i] + (b.arkit52[i] - a.arkit52[i]) * alpha;
    }

    return {
      active: true,
      faceOnly: false,
      blendWeight: this.blendWeight,
      boneQuaternions,
      hipsOffset: [this.lockedX, bounceY, this.lockedZ],
      pelvisDriftCm,
      headingDeg: this.lockedYawRad * RAD2DEG,
      arkit52: mapOpenAniArkit52(interpArkit, a.arkitOrder),
      frameTimeSec: (a.clockMs + (b.clockMs - a.clockMs) * alpha) / 1000,
    };
  }

  private findBracketingFrames(
    clockMs: number,
  ): { a: OpenAniPoseFrame; b: OpenAniPoseFrame; alpha: number } | null {
    const n = this.frames.length;
    if (n === 0) return null;
    // Allow small 120 ms lead/lag tolerance so lookahead packets start smoothly
    if (clockMs < this.frames[0].clockMs - 120 || clockMs > this.frames[n - 1].clockMs + 160) {
      return null;
    }
    if (clockMs <= this.frames[0].clockMs) {
      return { a: this.frames[0], b: this.frames[0], alpha: 0 };
    }
    if (clockMs >= this.frames[n - 1].clockMs) {
      return { a: this.frames[n - 1], b: this.frames[n - 1], alpha: 0 };
    }
    for (let i = 0; i < n - 1; i++) {
      const f0 = this.frames[i];
      const f1 = this.frames[i + 1];
      if (clockMs >= f0.clockMs && clockMs <= f1.clockMs) {
        const span = Math.max(1e-3, f1.clockMs - f0.clockMs);
        return { a: f0, b: f1, alpha: clamp01((clockMs - f0.clockMs) / span) };
      }
    }
    return null;
  }
}

/** Ensures all 52 ARKit names are covered identically between OpenANI-1 and OpenAmadeus. */
export function verifyArkit52NameBijection(): boolean {
  if (OPENANI_ARKIT_52_ORDER.length !== ARKIT_52_NAMES.length) return false;
  const setA = new Set<string>(OPENANI_ARKIT_52_ORDER);
  if (setA.size !== 52) return false;
  return ARKIT_52_NAMES.every((name) => setA.has(name));
}
