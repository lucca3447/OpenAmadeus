import * as THREE from 'three';
import type { QuatXYZW } from './openAniRetargeter.ts';
import { clampRange } from './types.ts';
import { getVrmAxisSign, type VrmMetaSpecVersion } from './vrmPoseHelper.ts';
import type { Vec3Like } from './vrmRaycastZones.ts';

export type ArmSide = 'left' | 'right';

export interface ArmIkInput {
  side: ArmSide;
  claviclePos: Vec3Like;
  upperArmPos: Vec3Like;
  targetPos: Vec3Like;
  upperArmLen: number;
  lowerArmLen: number;
  poleDir?: Vec3Like;
  parentWorldQuat?: QuatXYZW;
  /** Proportional clavicle coupling in [0, 0.4]; 0.25 gives ~20-30% lift/protraction. */
  clavicleCoupling?: number;
  /** Soft max reach ceiling as a fraction of `upperArmLen + lowerArmLen` (default 0.97). */
  maxReachRatio?: number;
  metaVersion?: VrmMetaSpecVersion | string | null;
}

export interface ArmIkResult {
  clavicleQuat: QuatXYZW;
  upperArmQuat: QuatXYZW;
  lowerArmQuat: QuatXYZW;
  effectiveUpperArmPos: Vec3Like;
  elbowPos: Vec3Like;
  wristPos: Vec3Like;
  elbowFlexionRad: number;
  clavicleElevationRad: number;
  clavicleProtractionRad: number;
  effectiveReachRatio: number;
  wasClamped: boolean;
}

// Module-scoped scratch objects for zero-GC 60 FPS solves when callers reuse `out`.
const _qParent = new THREE.Quaternion();
const _qParentInv = new THREE.Quaternion();
const _qClavLocal = new THREE.Quaternion();
const _qShoulderWorld = new THREE.Quaternion();
const _qClavDeltaWorld = new THREE.Quaternion();
const _qUpperWorld = new THREE.Quaternion();
const _qUpperLocal = new THREE.Quaternion();
const _euler = new THREE.Euler();
const _basis = new THREE.Matrix4();
const _vOffset = new THREE.Vector3();
const _colX = new THREE.Vector3();
const _colY = new THREE.Vector3();
const _colZ = new THREE.Vector3();

/** Allocates a reusable result container for zero-GC per-frame IK calls. */
export function createArmIkResult(): ArmIkResult {
  return {
    clavicleQuat: [0, 0, 0, 1],
    upperArmQuat: [0, 0, 0, 1],
    lowerArmQuat: [0, 0, 0, 1],
    effectiveUpperArmPos: { x: 0, y: 0, z: 0 },
    elbowPos: { x: 0, y: 0, z: 0 },
    wristPos: { x: 0, y: 0, z: 0 },
    elbowFlexionRad: 0,
    clavicleElevationRad: 0,
    clavicleProtractionRad: 0,
    effectiveReachRatio: 0,
    wasClamped: false,
  };
}

/**
 * Converts a canonical VRM 1.0 normalized bone quaternion into VRM 0.x or 1.0 bone space.
 * VRM 0.x conjugates by Ry(PI), flipping qx and qz to match `VRMUtils.rotateVRM0`.
 */
export function toVrmBoneQuaternion(
  q: QuatXYZW,
  metaVersion?: VrmMetaSpecVersion | string | null,
  out?: QuatXYZW,
): QuatXYZW {
  const res = out ?? [0, 0, 0, 1];
  const xz = getVrmAxisSign(metaVersion);
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!Number.isFinite(len) || len < 1e-8) {
    res[0] = 0;
    res[1] = 0;
    res[2] = 0;
    res[3] = 1;
    return res;
  }
  const inv = 1 / len;
  res[0] = q[0] * xz * inv;
  res[1] = q[1] * inv;
  res[2] = q[2] * xz * inv;
  res[3] = q[3] * inv;
  return res;
}

function writeThreeQuatAsVrm(
  q: THREE.Quaternion,
  metaVersion: VrmMetaSpecVersion | string | null | undefined,
  out: QuatXYZW,
): void {
  const xz = getVrmAxisSign(metaVersion);
  const len = Math.hypot(q.x, q.y, q.z, q.w);
  if (!Number.isFinite(len) || len < 1e-8) {
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    out[3] = 1;
    return;
  }
  const inv = 1 / len;
  out[0] = q.x * xz * inv;
  out[1] = q.y * inv;
  out[2] = q.z * xz * inv;
  out[3] = q.w * inv;
}

function orthogonalizeUnit(
  px: number,
  py: number,
  pz: number,
  tx: number,
  ty: number,
  tz: number,
  out: Vec3Like,
): number {
  const dot = px * tx + py * ty + pz * tz;
  const rx = px - tx * dot;
  const ry = py - ty * dot;
  const rz = pz - tz * dot;
  const len = Math.hypot(rx, ry, rz);
  if (len > 1e-8) {
    const inv = 1 / len;
    out.x = rx * inv;
    out.y = ry * inv;
    out.z = rz * inv;
  }
  return len;
}

const _poleScratch: Vec3Like = { x: 0, y: 0, z: -1 };

/**
 * Analytical 2-Bone Arm IK (`shoulder -> upperArm -> lowerArm -> hand`) with proportional
 * clavicle coupling, tanh soft reach clamp (~97%), and singularity-safe pole vector.
 * Zero allocations when `out` is provided (< 0.05 ms / arm).
 */
export function solveTwoBoneArmIk(input: ArmIkInput, out?: ArmIkResult): ArmIkResult {
  const res = out ?? createArmIkResult();
  const s = input.side === 'left' ? 1 : -1;
  const L1 = Math.max(1e-3, Number.isFinite(input.upperArmLen) ? input.upperArmLen : 0.26);
  const L2 = Math.max(1e-3, Number.isFinite(input.lowerArmLen) ? input.lowerArmLen : 0.23);
  const reach = L1 + L2;

  const cx = Number.isFinite(input.claviclePos.x) ? input.claviclePos.x : 0;
  const cy = Number.isFinite(input.claviclePos.y) ? input.claviclePos.y : 0;
  const cz = Number.isFinite(input.claviclePos.z) ? input.claviclePos.z : 0;
  const ux = Number.isFinite(input.upperArmPos.x) ? input.upperArmPos.x : cx + s * 0.12;
  const uy = Number.isFinite(input.upperArmPos.y) ? input.upperArmPos.y : cy;
  const uz = Number.isFinite(input.upperArmPos.z) ? input.upperArmPos.z : cz;
  const gx = Number.isFinite(input.targetPos.x) ? input.targetPos.x : ux;
  const gy = Number.isFinite(input.targetPos.y) ? input.targetPos.y : uy - reach * 0.6;
  const gz = Number.isFinite(input.targetPos.z) ? input.targetPos.z : uz + 0.1;

  // Parent chest world orientation in canonical VRM 1.0 space.
  const pq = input.parentWorldQuat;
  if (pq && Number.isFinite(pq[0]) && Number.isFinite(pq[1]) && Number.isFinite(pq[2]) && Number.isFinite(pq[3])) {
    _qParent.set(pq[0], pq[1], pq[2], pq[3]);
    if (_qParent.lengthSq() < 1e-8) _qParent.identity();
    else _qParent.normalize();
  } else {
    _qParent.identity();
  }
  _qParentInv.copy(_qParent).invert();

  // 1. Proportional clavicle coupling (~20-30% elevation & protraction when hand lifts/reaches).
  const couplingScale = clampRange(input.clavicleCoupling ?? 0.25, 0, 0.4) / 0.25;
  const liftRatio = clampRange((gy - uy) / reach, -0.35, 1.0);
  const forwardRatio = clampRange((gz - uz) / reach, -0.25, 1.0);
  const acrossRatio = clampRange((-s * (gx - ux)) / reach, 0, 1.0);
  const elevRad = clampRange(liftRatio * 0.48 * couplingScale, -0.06, 0.34);
  const protractRad = clampRange((forwardRatio * 0.34 + acrossRatio * 0.22) * couplingScale, -0.10, 0.26);

  _euler.set(0, -s * protractRad, s * elevRad, 'YXZ');
  _qClavLocal.setFromEuler(_euler).normalize();
  _qShoulderWorld.multiplyQuaternions(_qParent, _qClavLocal).normalize();

  // Pivot upperArm ball-joint around claviclePos using parent-aligned clavicle delta.
  _qClavDeltaWorld.multiplyQuaternions(_qShoulderWorld, _qParentInv);
  _vOffset.set(ux - cx, uy - cy, uz - cz).applyQuaternion(_qClavDeltaWorld);
  const ex = cx + _vOffset.x;
  const ey = cy + _vOffset.y;
  const ez = cz + _vOffset.z;

  // 2. Soft reach clamp (1:1 up to 90%, tanh saturation approaching ~97%).
  const dx = gx - ex;
  const dy = gy - ey;
  const dz = gz - ez;
  const rawDist = Math.hypot(dx, dy, dz);
  const maxReachRatio = clampRange(input.maxReachRatio ?? 0.97, 0.85, 0.995);
  const maxReach = reach * maxReachRatio;
  const softStart = reach * Math.min(0.90, maxReachRatio - 0.04);
  const minReach = Math.max(Math.abs(L1 - L2) + 0.02, reach * 0.14);

  let tx: number;
  let ty: number;
  let tz: number;
  let d: number;
  let wasClamped = false;

  if (rawDist < 1e-6) {
    const fLen = Math.hypot(s * 0.2, -0.95, 0.25);
    tx = (s * 0.2) / fLen;
    ty = -0.95 / fLen;
    tz = 0.25 / fLen;
    d = minReach;
    wasClamped = true;
  } else {
    const invRaw = 1 / rawDist;
    tx = dx * invRaw;
    ty = dy * invRaw;
    tz = dz * invRaw;
    if (rawDist > softStart) {
      const span = Math.max(1e-4, maxReach - softStart);
      d = softStart + span * Math.tanh((rawDist - softStart) / span);
      wasClamped = true;
    } else if (rawDist < minReach) {
      d = minReach;
      wasClamped = true;
    } else {
      d = rawDist;
    }
  }

  // 3. Law of cosines (triangle L1, L2, d).
  const cosAlpha = clampRange((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
  const alpha = Math.acos(cosAlpha);
  const sinAlpha = Math.sin(alpha);
  const cosInterior = clampRange((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1);
  const beta = Math.PI - Math.acos(cosInterior);

  // 4. Stable pole vector with deterministic collinearity fallback (zero elbow flipping).
  const pd = input.poleDir;
  let px = pd && Number.isFinite(pd.x) ? pd.x : s * 0.55;
  let py = pd && Number.isFinite(pd.y) ? pd.y : -0.45;
  let pz = pd && Number.isFinite(pd.z) ? pd.z : -0.70;
  const pLen = Math.hypot(px, py, pz);
  if (pLen < 1e-6) {
    px = s * 0.55;
    py = -0.45;
    pz = -0.70;
    const dLen = Math.hypot(px, py, pz);
    px /= dLen;
    py /= dLen;
    pz /= dLen;
  } else {
    px /= pLen;
    py /= pLen;
    pz /= pLen;
  }

  let perpLen = orthogonalizeUnit(px, py, pz, tx, ty, tz, _poleScratch);
  if (perpLen < 1e-4) {
    perpLen = orthogonalizeUnit(0, 0, -1, tx, ty, tz, _poleScratch);
  }
  if (perpLen < 1e-4) {
    perpLen = orthogonalizeUnit(s, 0, 0, tx, ty, tz, _poleScratch);
  }
  if (perpLen < 1e-4) {
    orthogonalizeUnit(0, -1, 0, tx, ty, tz, _poleScratch);
  }

  // 5. Exact upper/forearm directions & right-handed orthonormal basis.
  const udx = tx * cosAlpha + _poleScratch.x * sinAlpha;
  const udy = ty * cosAlpha + _poleScratch.y * sinAlpha;
  const udz = tz * cosAlpha + _poleScratch.z * sinAlpha;
  const bdx = tx * sinAlpha - _poleScratch.x * cosAlpha;
  const bdy = ty * sinAlpha - _poleScratch.y * cosAlpha;
  const bdz = tz * sinAlpha - _poleScratch.z * cosAlpha;

  _colX.set(s * udx, s * udy, s * udz).normalize();
  _colZ.set(bdx, bdy, bdz).normalize();
  _colY.crossVectors(_colZ, _colX).normalize();
  // Re-orthogonalize Z for tight numerical accuracy.
  _colZ.crossVectors(_colX, _colY).normalize();

  _basis.makeBasis(_colX, _colY, _colZ);
  _qUpperWorld.setFromRotationMatrix(_basis).normalize();
  _qUpperLocal.copy(_qShoulderWorld).invert().multiply(_qUpperWorld).normalize();

  // Exact 1-DOF anatomical elbow hinge around (0, -s, 0) bending forearm toward +Z.
  const halfBeta = beta * 0.5;
  const lowerCanonSin = Math.sin(halfBeta);
  const lowerCanonCos = Math.cos(halfBeta);
  const xz = getVrmAxisSign(input.metaVersion);

  // 6. Write dual-version-normalized quaternions and world landmarks into `res`.
  writeThreeQuatAsVrm(_qClavLocal, input.metaVersion, res.clavicleQuat);
  writeThreeQuatAsVrm(_qUpperLocal, input.metaVersion, res.upperArmQuat);
  res.lowerArmQuat[0] = 0;
  res.lowerArmQuat[1] = -s * lowerCanonSin;
  res.lowerArmQuat[2] = 0 * xz;
  res.lowerArmQuat[3] = lowerCanonCos;

  res.effectiveUpperArmPos.x = ex;
  res.effectiveUpperArmPos.y = ey;
  res.effectiveUpperArmPos.z = ez;
  res.elbowPos.x = ex + udx * L1;
  res.elbowPos.y = ey + udy * L1;
  res.elbowPos.z = ez + udz * L1;
  res.wristPos.x = ex + tx * d;
  res.wristPos.y = ey + ty * d;
  res.wristPos.z = ez + tz * d;
  res.elbowFlexionRad = Number.isFinite(beta) ? beta : 0;
  res.clavicleElevationRad = elevRad;
  res.clavicleProtractionRad = protractRad;
  res.effectiveReachRatio = d / reach;
  res.wasClamped = wasClamped;

  return res;
}
