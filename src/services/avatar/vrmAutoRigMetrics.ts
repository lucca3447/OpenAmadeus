import * as THREE from 'three';
import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import { clampRange } from './types.ts';
import type { Vec3Like } from './vrmRaycastZones.ts';

export interface EllipticalCapsule {
  centerX: number;
  centerZ: number;
  bottomY: number;
  topY: number;
  radiusX: number;
  radiusZ: number;
  capRadiusY: number;
}

export interface VrmAutoRigMetrics {
  shoulderWidth: number;
  upperArmLen: number;
  lowerArmLen: number;
  torsoHeight: number;
  hipHeight: number;
  chestHalfWidth: number;
  chestHalfDepth: number;
  defaultClearance: number;
  hipsPos: Vec3Like;
  spinePos: Vec3Like;
  chestPos: Vec3Like;
  neckPos: Vec3Like;
  headPos: Vec3Like;
  leftShoulderPos: Vec3Like;
  rightShoulderPos: Vec3Like;
  leftUpperArmPos: Vec3Like;
  rightUpperArmPos: Vec3Like;
  torsoCapsule: EllipticalCapsule;
  headCapsule: EllipticalCapsule;
}

export interface AutoRigProfileInput {
  shoulderWidth?: number;
  upperArmLen?: number;
  lowerArmLen?: number;
  torsoHeight?: number;
  hipHeight?: number;
  chestHalfWidth?: number;
  chestHalfDepth?: number;
  chestCenterZ?: number;
  headRadiusX?: number;
  headRadiusZ?: number;
  clavicleOffsetRatio?: number;
  hipsPos?: Vec3Like;
  spinePos?: Vec3Like;
  chestPos?: Vec3Like;
  neckPos?: Vec3Like;
  headPos?: Vec3Like;
  leftShoulderPos?: Vec3Like;
  rightShoulderPos?: Vec3Like;
  leftUpperArmPos?: Vec3Like;
  rightUpperArmPos?: Vec3Like;
}

const SKIP_TORSO_MESH_RE = /hair|bang|ponytail|ahoge|eye|iris|lash|brow|teeth|tooth|tongue|face/i;
const MAX_VERTS_PER_MESH = 4000;
const SURFACE_PUSH_EPS = 1e-4;

// Module-scoped scratch objects to keep measureVrmAutoRigMetrics allocation-light.
const _scratchVecA = new THREE.Vector3();
const _scratchX = new THREE.Vector3();
const _scratchY = new THREE.Vector3(0, 1, 0);
const _scratchZ = new THREE.Vector3();
const _scratchBasis = new THREE.Matrix4();
const _scratchWorldToCanon = new THREE.Matrix4();
const _scratchMeshToCanon = new THREE.Matrix4();

function finiteOr(v: number | undefined, fallback: number): number {
  return v !== undefined && Number.isFinite(v) ? v : fallback;
}

function cloneVec(v: Vec3Like): Vec3Like {
  return { x: v.x, y: v.y, z: v.z };
}

function readHumanoidWorldPos(vrm: VRM, name: VRMHumanBoneName): THREE.Vector3 | null {
  const h = vrm.humanoid;
  if (!h) return null;
  const node = h.getNormalizedBoneNode(name) ?? h.getRawBoneNode(name);
  if (!node) return null;
  const out = new THREE.Vector3();
  node.getWorldPosition(out);
  return out;
}

function worldToCanonicalPoint(world: THREE.Vector3, out: Vec3Like): Vec3Like {
  _scratchVecA.copy(world).applyMatrix4(_scratchWorldToCanon);
  out.x = _scratchVecA.x;
  out.y = _scratchVecA.y;
  out.z = _scratchVecA.z;
  return out;
}

/** Builds deterministic canonical metrics from dimensions/landmarks (fallback & tests). */
export function buildAutoRigMetricsFromProfile(input: AutoRigProfileInput = {}): VrmAutoRigMetrics {
  const shoulderWidth = clampRange(finiteOr(input.shoulderWidth, 0.32), 0.16, 0.68);
  const upperArmLen = clampRange(finiteOr(input.upperArmLen, 0.26), 0.12, 0.50);
  const lowerArmLen = clampRange(finiteOr(input.lowerArmLen, 0.23), 0.12, 0.45);
  const torsoHeight = clampRange(finiteOr(input.torsoHeight, 0.48), 0.24, 0.90);
  const hipHeight = clampRange(finiteOr(input.hipHeight, 0.86), 0.40, 1.40);

  const chestHalfWidth = clampRange(
    finiteOr(input.chestHalfWidth, shoulderWidth * 0.46),
    shoulderWidth * 0.30,
    shoulderWidth * 0.92,
  );
  const chestHalfDepth = clampRange(
    finiteOr(input.chestHalfDepth, shoulderWidth * 0.34),
    0.065,
    shoulderWidth * 0.82,
  );
  const chestCenterZ = clampRange(finiteOr(input.chestCenterZ, 0.01), -0.05, 0.09);

  const clavicleOffsetRatio = clampRange(finiteOr(input.clavicleOffsetRatio, 0.26), 0.12, 0.45);
  const halfShoulder = shoulderWidth * 0.5;
  const shoulderY = hipHeight + torsoHeight * 0.88;

  const hipsPos = input.hipsPos ? cloneVec(input.hipsPos) : { x: 0, y: hipHeight, z: 0 };
  const spinePos = input.spinePos
    ? cloneVec(input.spinePos)
    : { x: 0, y: hipHeight + torsoHeight * 0.28, z: 0 };
  const chestPos = input.chestPos
    ? cloneVec(input.chestPos)
    : { x: 0, y: hipHeight + torsoHeight * 0.62, z: 0 };
  const neckPos = input.neckPos
    ? cloneVec(input.neckPos)
    : { x: 0, y: hipHeight + torsoHeight, z: 0 };
  const headPos = input.headPos
    ? cloneVec(input.headPos)
    : { x: 0, y: neckPos.y + torsoHeight * 0.24, z: 0 };

  const leftShoulderPos = input.leftShoulderPos
    ? cloneVec(input.leftShoulderPos)
    : { x: halfShoulder * clavicleOffsetRatio, y: shoulderY, z: 0 };
  const rightShoulderPos = input.rightShoulderPos
    ? cloneVec(input.rightShoulderPos)
    : { x: -halfShoulder * clavicleOffsetRatio, y: shoulderY, z: 0 };
  const leftUpperArmPos = input.leftUpperArmPos
    ? cloneVec(input.leftUpperArmPos)
    : { x: halfShoulder, y: shoulderY, z: 0 };
  const rightUpperArmPos = input.rightUpperArmPos
    ? cloneVec(input.rightUpperArmPos)
    : { x: -halfShoulder, y: shoulderY, z: 0 };

  const headRadiusX = clampRange(finiteOr(input.headRadiusX, shoulderWidth * 0.30), 0.075, 0.16);
  const headRadiusZ = clampRange(finiteOr(input.headRadiusZ, shoulderWidth * 0.33), 0.085, 0.18);

  const torsoCapsule: EllipticalCapsule = {
    centerX: (hipsPos.x + chestPos.x) * 0.5,
    centerZ: chestCenterZ,
    bottomY: Math.min(hipsPos.y - torsoHeight * 0.06, spinePos.y - 0.05),
    topY: neckPos.y - torsoHeight * 0.04,
    radiusX: chestHalfWidth,
    radiusZ: chestHalfDepth,
    capRadiusY: Math.max(0.05, Math.min(chestHalfWidth, chestHalfDepth) * 0.75),
  };

  const headCapsule: EllipticalCapsule = {
    centerX: headPos.x,
    centerZ: headPos.z + 0.015,
    bottomY: neckPos.y + 0.01,
    topY: headPos.y + 0.13,
    radiusX: headRadiusX,
    radiusZ: headRadiusZ,
    capRadiusY: Math.max(0.06, Math.min(headRadiusX, headRadiusZ) * 0.75),
  };

  const defaultClearance = clampRange(
    Math.max(0.015, (chestHalfWidth - shoulderWidth * 0.38) * 0.18 + 0.015),
    0.015,
    0.028,
  );

  return {
    shoulderWidth,
    upperArmLen,
    lowerArmLen,
    torsoHeight,
    hipHeight,
    chestHalfWidth,
    chestHalfDepth,
    defaultClearance,
    hipsPos,
    spinePos,
    chestPos,
    neckPos,
    headPos,
    leftShoulderPos,
    rightShoulderPos,
    leftUpperArmPos,
    rightUpperArmPos,
    torsoCapsule,
    headCapsule,
  };
}

/**
 * Measures skeleton proportions and torso/coat elliptical bounds once on `.vrm` load (< 5 ms).
 * Strictly reads normalized humanoid bones first so canonical T-pose orientation holds on A-pose rigs.
 */
export function measureVrmAutoRigMetrics(vrm: VRM): VrmAutoRigMetrics {
  vrm.scene.updateMatrixWorld(true);

  const wHips = readHumanoidWorldPos(vrm, 'hips');
  const wSpine = readHumanoidWorldPos(vrm, 'spine');
  const wChest = readHumanoidWorldPos(vrm, 'chest') ?? readHumanoidWorldPos(vrm, 'upperChest');
  const wNeck = readHumanoidWorldPos(vrm, 'neck');
  const wHead = readHumanoidWorldPos(vrm, 'head');
  const wLShoulder = readHumanoidWorldPos(vrm, 'leftShoulder');
  const wRShoulder = readHumanoidWorldPos(vrm, 'rightShoulder');
  const wLUpper = readHumanoidWorldPos(vrm, 'leftUpperArm');
  const wRUpper = readHumanoidWorldPos(vrm, 'rightUpperArm');
  const wLLower = readHumanoidWorldPos(vrm, 'leftLowerArm');
  const wRLower = readHumanoidWorldPos(vrm, 'rightLowerArm');
  const wLHand = readHumanoidWorldPos(vrm, 'leftHand');
  const wRHand = readHumanoidWorldPos(vrm, 'rightHand');
  const wLFoot = readHumanoidWorldPos(vrm, 'leftFoot');
  const wRFoot = readHumanoidWorldPos(vrm, 'rightFoot');

  if (!wHips || !wLUpper || !wRUpper) {
    return buildAutoRigMetricsFromProfile();
  }

  // Canonical character frame: +X left, +Y up, +Z forward (works for VRM 0.0 and 1.0).
  _scratchX.subVectors(wLUpper, wRUpper);
  _scratchX.y = 0;
  if (_scratchX.lengthSq() < 1e-6) {
    _scratchX.set(1, 0, 0);
  } else {
    _scratchX.normalize();
  }
  _scratchY.set(0, 1, 0);
  _scratchZ.crossVectors(_scratchX, _scratchY).normalize();

  const floorY =
    wLFoot && wRFoot
      ? Math.min(wLFoot.y, wRFoot.y) - 0.02
      : wLFoot
        ? wLFoot.y - 0.02
        : wRFoot
          ? wRFoot.y - 0.02
          : 0;

  _scratchBasis.makeBasis(_scratchX, _scratchY, _scratchZ);
  _scratchBasis.setPosition(wHips.x, floorY, wHips.z);
  _scratchWorldToCanon.copy(_scratchBasis).invert();

  const shoulderWidth = clampRange(wLUpper.distanceTo(wRUpper), 0.16, 0.68);
  const lUpperLen = wLLower ? wLUpper.distanceTo(wLLower) : Number.NaN;
  const rUpperLen = wRLower ? wRUpper.distanceTo(wRLower) : Number.NaN;
  const upperArmLen =
    Number.isFinite(lUpperLen) && Number.isFinite(rUpperLen)
      ? (lUpperLen + rUpperLen) * 0.5
      : Number.isFinite(lUpperLen)
        ? lUpperLen
        : Number.isFinite(rUpperLen)
          ? rUpperLen
          : 0.26;

  const lLowerLen = wLLower && wLHand ? wLLower.distanceTo(wLHand) : Number.NaN;
  const rLowerLen = wRLower && wRHand ? wRLower.distanceTo(wRHand) : Number.NaN;
  const lowerArmLen =
    Number.isFinite(lLowerLen) && Number.isFinite(rLowerLen)
      ? (lLowerLen + rLowerLen) * 0.5
      : Number.isFinite(lLowerLen)
        ? lLowerLen
        : Number.isFinite(rLowerLen)
          ? rLowerLen
          : 0.23;

  const hipHeight = clampRange(wHips.y - floorY, 0.40, 1.40);
  const hipsPos = worldToCanonicalPoint(wHips, { x: 0, y: hipHeight, z: 0 });
  const spinePos = wSpine
    ? worldToCanonicalPoint(wSpine, { x: 0, y: 0, z: 0 })
    : { x: 0, y: hipHeight + 0.14, z: 0 };
  const chestPos = wChest
    ? worldToCanonicalPoint(wChest, { x: 0, y: 0, z: 0 })
    : { x: 0, y: hipHeight + 0.30, z: 0 };
  const leftUpperArmPos = worldToCanonicalPoint(wLUpper, { x: 0, y: 0, z: 0 });
  const rightUpperArmPos = worldToCanonicalPoint(wRUpper, { x: 0, y: 0, z: 0 });
  const shoulderY = (leftUpperArmPos.y + rightUpperArmPos.y) * 0.5;
  const neckPos = wNeck
    ? worldToCanonicalPoint(wNeck, { x: 0, y: 0, z: 0 })
    : { x: 0, y: shoulderY + 0.055, z: 0 };
  const torsoHeight = clampRange(neckPos.y - hipsPos.y, 0.24, 0.90);
  const headPos = wHead
    ? worldToCanonicalPoint(wHead, { x: 0, y: 0, z: 0 })
    : { x: 0, y: neckPos.y + torsoHeight * 0.24, z: 0 };

  const leftShoulderPos = wLShoulder
    ? worldToCanonicalPoint(wLShoulder, { x: 0, y: 0, z: 0 })
    : { x: shoulderWidth * 0.13, y: shoulderY, z: 0 };
  const rightShoulderPos = wRShoulder
    ? worldToCanonicalPoint(wRShoulder, { x: 0, y: 0, z: 0 })
    : { x: -shoulderWidth * 0.13, y: shoulderY, z: 0 };

  // Estimate torso/coat envelope from vertices around chest/spine, excluding T-pose sleeves & hair.
  const minY = hipsPos.y - 0.04;
  const maxY = neckPos.y - 0.03;
  const sleeveBandY = shoulderY - 0.045;
  const maxAbsXUpper = shoulderWidth * 0.50;
  const maxAbsXLower = shoulderWidth * 0.78;
  const minZBound = -shoulderWidth * 0.65;
  const maxZBound = shoulderWidth * 0.85;

  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;
  let matched = 0;

  vrm.scene.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    if (SKIP_TORSO_MESH_RE.test(mesh.name || '')) return;
    const pos = mesh.geometry.getAttribute('position');
    if (!pos || pos.count === 0) return;

    _scratchMeshToCanon.multiplyMatrices(_scratchWorldToCanon, mesh.matrixWorld);
    const e = _scratchMeshToCanon.elements;
    const stride = Math.max(1, Math.floor(pos.count / MAX_VERTS_PER_MESH));

    for (let i = 0; i < pos.count; i += stride) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const cx = e[0] * vx + e[4] * vy + e[8] * vz + e[12];
      const cy = e[1] * vx + e[5] * vy + e[9] * vz + e[13];
      const cz = e[2] * vx + e[6] * vy + e[10] * vz + e[14];

      if (cy < minY || cy > maxY) continue;
      if (cz < minZBound || cz > maxZBound) continue;
      const absX = cx < 0 ? -cx : cx;
      const latLimit = cy >= sleeveBandY ? maxAbsXUpper : maxAbsXLower;
      if (absX > latLimit) continue;

      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cz < minZ) minZ = cz;
      if (cz > maxZ) maxZ = cz;
      matched += 1;
    }
  });

  const chestHalfWidth =
    matched >= 6
      ? clampRange((maxX - minX) * 0.5, shoulderWidth * 0.34, shoulderWidth * 0.88)
      : shoulderWidth * 0.46;
  const chestHalfDepth =
    matched >= 6
      ? clampRange((maxZ - minZ) * 0.5, 0.075, shoulderWidth * 0.80)
      : shoulderWidth * 0.34;
  const chestCenterZ = matched >= 6 ? clampRange((maxZ + minZ) * 0.5, -0.04, 0.08) : 0.01;

  return buildAutoRigMetricsFromProfile({
    shoulderWidth,
    upperArmLen,
    lowerArmLen,
    torsoHeight,
    hipHeight,
    chestHalfWidth,
    chestHalfDepth,
    chestCenterZ,
    hipsPos,
    spinePos,
    chestPos,
    neckPos,
    headPos,
    leftShoulderPos,
    rightShoulderPos,
    leftUpperArmPos,
    rightUpperArmPos,
  });
}

/**
 * Signed elliptical-capsule normalized distance (`< 0` inside, `0` surface, `> 0` outside).
 * Pure scalar math (zero allocations).
 */
export function ellipticalCapsuleSignedMetric(
  point: Vec3Like,
  capsule: EllipticalCapsule,
  clearance = 0,
): number {
  const clr = clearance > 0 ? clearance : 0;
  const cy = clampRange(point.y, capsule.bottomY, capsule.topY);
  const a = Math.max(1e-4, capsule.radiusX + clr);
  const b = Math.max(1e-4, capsule.capRadiusY + clr);
  const c = Math.max(1e-4, capsule.radiusZ + clr);
  const u = (point.x - capsule.centerX) / a;
  const v = (point.y - cy) / b;
  const w = (point.z - capsule.centerZ) / c;
  return Math.sqrt(u * u + v * v + w * w) - 1;
}

/** Returns true when `point` lies outside both torso and head capsules with `clearance`. */
export function isOutsideBodyCapsules(
  point: Vec3Like,
  metrics: VrmAutoRigMetrics,
  clearance = 0,
  eps = 1e-5,
): boolean {
  return (
    ellipticalCapsuleSignedMetric(point, metrics.torsoCapsule, clearance) >= -eps &&
    ellipticalCapsuleSignedMetric(point, metrics.headCapsule, clearance) >= -eps
  );
}

function projectSingleCapsule(target: Vec3Like, capsule: EllipticalCapsule, clr: number): boolean {
  const cy = clampRange(target.y, capsule.bottomY, capsule.topY);
  const a = Math.max(1e-4, capsule.radiusX + clr);
  const b = Math.max(1e-4, capsule.capRadiusY + clr);
  const c = Math.max(1e-4, capsule.radiusZ + clr);
  const u = (target.x - capsule.centerX) / a;
  const v = (target.y - cy) / b;
  const w = (target.z - capsule.centerZ) / c;
  const qSq = u * u + v * v + w * w;
  if (qSq >= 1) return false;

  if (qSq < 1e-10) {
    // Deterministic front (+Z) push at the exact capsule spine so no L/R jump occurs.
    target.x = capsule.centerX;
    target.y = cy;
    target.z = capsule.centerZ + c * (1 + SURFACE_PUSH_EPS);
    return true;
  }

  const invQ = (1 + SURFACE_PUSH_EPS) / Math.sqrt(qSq);
  target.x = capsule.centerX + u * a * invQ;
  target.y = cy + v * b * invQ;
  target.z = capsule.centerZ + w * c * invQ;
  return true;
}

/**
 * Smoothly projects a hand/elbow target outside the torso and head elliptical capsules.
 * Zero-GC when `out` is provided; continuous across `x = 0` and at the capsule boundary.
 */
export function projectOutsideTorsoCapsule(
  point: Vec3Like,
  metrics: VrmAutoRigMetrics,
  clearance = metrics.defaultClearance,
  out?: Vec3Like,
): Vec3Like {
  const res = out ?? { x: 0, y: 0, z: 0 };
  res.x = Number.isFinite(point.x) ? point.x : 0;
  res.y = Number.isFinite(point.y) ? point.y : 0;
  res.z = Number.isFinite(point.z) ? point.z : 0;
  const clr = Number.isFinite(clearance) && clearance > 0 ? clearance : 0;

  for (let pass = 0; pass < 2; pass++) {
    const movedTorso = projectSingleCapsule(res, metrics.torsoCapsule, clr);
    const movedHead = projectSingleCapsule(res, metrics.headCapsule, clr);
    if (!movedTorso && !movedHead) break;
  }
  return res;
}
