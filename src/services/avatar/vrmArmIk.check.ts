import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import * as THREE from 'three';
import { createArmIkResult, solveTwoBoneArmIk, type ArmSide } from './vrmArmIk.ts';
import type { QuatXYZW } from './openAniRetargeter.ts';

function assertUnitFiniteQuat(q: QuatXYZW, label: string): void {
  for (let i = 0; i < 4; i++) {
    assert.ok(Number.isFinite(q[i]), `${label}: non-finite component ${q[i]}`);
  }
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  assert.ok(Math.abs(len - 1) < 1e-5, `${label}: expected unit quat, got |q|=${len}`);
}

interface ArmChain {
  scene: THREE.Group;
  clavicle: THREE.Group;
  upperArm: THREE.Group;
  lowerArm: THREE.Group;
  hand: THREE.Group;
}

function buildArmChain(
  side: ArmSide,
  metaVersion: '0' | '1',
  clavX: number,
  upperOffsetX: number,
  L1: number,
  L2: number,
  shoulderY: number,
): ArmChain {
  const s = side === 'left' ? 1 : -1;
  const xz = metaVersion === '0' ? -1 : 1;
  const scene = new THREE.Group();
  if (metaVersion === '0') {
    scene.rotation.y = Math.PI;
  }
  const clavicle = new THREE.Group();
  clavicle.position.set(s * clavX * xz, shoulderY, 0);
  const upperArm = new THREE.Group();
  upperArm.position.set(s * upperOffsetX * xz, 0, 0);
  const lowerArm = new THREE.Group();
  lowerArm.position.set(s * L1 * xz, 0, 0);
  const hand = new THREE.Group();
  hand.position.set(s * L2 * xz, 0, 0);

  clavicle.add(upperArm);
  upperArm.add(lowerArm);
  lowerArm.add(hand);
  scene.add(clavicle);
  scene.updateMatrixWorld(true);
  return { scene, clavicle, upperArm, lowerArm, hand };
}

const L1 = 0.26;
const L2 = 0.23;
const reach = L1 + L2;
const clavX = 0.045;
const upperOffsetX = 0.12;
const shoulderY = 1.28;

// 1. FK wrist precision (< 1 mm) and exact VRM 0.0 vs VRM 1.0 world-space parity
const reachableTargets: Array<[string, { x: number; y: number; z: number }]> = [
  ['neutral_front', { x: 0.22, y: 0.94, z: 0.16 }],
  ['raised_chin', { x: 0.08, y: 1.44, z: 0.24 }],
  ['crossed_chest', { x: -0.10, y: 1.15, z: 0.28 }],
  ['wide_open', { x: 0.42, y: 1.18, z: 0.22 }],
  ['low_hip', { x: 0.24, y: 0.88, z: 0.04 }],
];

const vElbow0 = new THREE.Vector3();
const vElbow1 = new THREE.Vector3();
const vWrist0 = new THREE.Vector3();
const vWrist1 = new THREE.Vector3();

for (const side of ['left', 'right'] as const) {
  const s = side === 'left' ? 1 : -1;
  const clavPos = { x: s * clavX, y: shoulderY, z: 0 };
  const upperPos = { x: s * (clavX + upperOffsetX), y: shoulderY, z: 0 };

  for (const [name, rawTarget] of reachableTargets) {
    const target = { x: s * rawTarget.x, y: rawTarget.y, z: rawTarget.z };
    const r1 = solveTwoBoneArmIk({
      side,
      claviclePos: clavPos,
      upperArmPos: upperPos,
      targetPos: target,
      upperArmLen: L1,
      lowerArmLen: L2,
      metaVersion: '1',
    });
    const r0 = solveTwoBoneArmIk({
      side,
      claviclePos: clavPos,
      upperArmPos: upperPos,
      targetPos: target,
      upperArmLen: L1,
      lowerArmLen: L2,
      metaVersion: '0',
    });

    assertUnitFiniteQuat(r1.clavicleQuat, `${side}:${name}:v1:clav`);
    assertUnitFiniteQuat(r1.upperArmQuat, `${side}:${name}:v1:upper`);
    assertUnitFiniteQuat(r1.lowerArmQuat, `${side}:${name}:v1:lower`);
    assertUnitFiniteQuat(r0.clavicleQuat, `${side}:${name}:v0:clav`);
    assertUnitFiniteQuat(r0.upperArmQuat, `${side}:${name}:v0:upper`);
    assertUnitFiniteQuat(r0.lowerArmQuat, `${side}:${name}:v0:lower`);

    const c1 = buildArmChain(side, '1', clavX, upperOffsetX, L1, L2, shoulderY);
    c1.clavicle.quaternion.set(...r1.clavicleQuat);
    c1.upperArm.quaternion.set(...r1.upperArmQuat);
    c1.lowerArm.quaternion.set(...r1.lowerArmQuat);
    c1.scene.updateMatrixWorld(true);
    c1.lowerArm.getWorldPosition(vElbow1);
    c1.hand.getWorldPosition(vWrist1);

    const c0 = buildArmChain(side, '0', clavX, upperOffsetX, L1, L2, shoulderY);
    c0.clavicle.quaternion.set(...r0.clavicleQuat);
    c0.upperArm.quaternion.set(...r0.upperArmQuat);
    c0.lowerArm.quaternion.set(...r0.lowerArmQuat);
    c0.scene.updateMatrixWorld(true);
    c0.lowerArm.getWorldPosition(vElbow0);
    c0.hand.getWorldPosition(vWrist0);

    // Check internal wrist matches FK world position (< 0.5 mm)
    assert.ok(
      Math.hypot(vWrist1.x - r1.wristPos.x, vWrist1.y - r1.wristPos.y, vWrist1.z - r1.wristPos.z) < 0.0005,
      `${side}:${name}: VRM 1.0 FK mismatch`,
    );
    // Check target precision when within unclamped reach (< 1 mm)
    if (!r1.wasClamped) {
      const targetErr = Math.hypot(vWrist1.x - target.x, vWrist1.y - target.y, vWrist1.z - target.z);
      assert.ok(targetErr < 0.001, `${side}:${name}: wrist error ${(targetErr * 1000).toFixed(3)} mm`);
    }
    // Check exact VRM 0.0 vs VRM 1.0 world-space parity (< 0.1 mm)
    assert.ok(vElbow0.distanceTo(vElbow1) < 1e-4, `${side}:${name}: VRM 0.0/1.0 elbow mismatch`);
    assert.ok(vWrist0.distanceTo(vWrist1) < 1e-4, `${side}:${name}: VRM 0.0/1.0 wrist mismatch`);
  }
}

// 2. Degenerate targets (zero NaN, valid unit quaternions)
const degClav = { x: clavX, y: shoulderY, z: 0 };
const degUpper = { x: clavX + upperOffsetX, y: shoulderY, z: 0 };
const degenerateCases = [
  { name: 'at_shoulder', target: degUpper, pole: { x: 0.55, y: -0.45, z: -0.7 } },
  { name: 'collinear_pole', target: { x: degUpper.x + 0.55 * 0.3, y: shoulderY - 0.45 * 0.3, z: -0.7 * 0.3 }, pole: { x: 0.55, y: -0.45, z: -0.7 } },
  { name: 'zero_pole', target: { x: 0.15, y: 1.0, z: 0.25 }, pole: { x: 0, y: 0, z: 0 } },
];
for (const tc of degenerateCases) {
  const res = solveTwoBoneArmIk({
    side: 'left',
    claviclePos: degClav,
    upperArmPos: degUpper,
    targetPos: tc.target,
    upperArmLen: L1,
    lowerArmLen: L2,
    poleDir: tc.pole,
  });
  assertUnitFiniteQuat(res.clavicleQuat, `deg:${tc.name}:clav`);
  assertUnitFiniteQuat(res.upperArmQuat, `deg:${tc.name}:upper`);
  assertUnitFiniteQuat(res.lowerArmQuat, `deg:${tc.name}:lower`);
  assert.ok(Number.isFinite(res.elbowPos.x) && Number.isFinite(res.elbowPos.y) && Number.isFinite(res.elbowPos.z));
  assert.ok(Number.isFinite(res.wristPos.x) && Number.isFinite(res.wristPos.y) && Number.isFinite(res.wristPos.z));
}

// 3. Pole vector stability across continuous 60-step sweep (zero elbow flipping)
let prevElbow: { x: number; y: number; z: number } | null = null;
for (let i = 0; i < 60; i++) {
  const t = i / 59;
  const target = {
    x: -0.10 + t * 0.48,
    y: 0.94 + Math.sin(t * Math.PI) * 0.38,
    z: 0.24 + Math.cos(t * Math.PI * 2) * 0.04,
  };
  const res = solveTwoBoneArmIk({
    side: 'left',
    claviclePos: degClav,
    upperArmPos: degUpper,
    targetPos: target,
    upperArmLen: L1,
    lowerArmLen: L2,
  });
  if (prevElbow) {
    const jump = Math.hypot(
      res.elbowPos.x - prevElbow.x,
      res.elbowPos.y - prevElbow.y,
      res.elbowPos.z - prevElbow.z,
    );
    assert.ok(jump < 0.04, `Elbow flip detected at step ${i}: jump=${jump.toFixed(4)} m`);
  }
  prevElbow = { ...res.elbowPos };
}

// 4. Soft reach clamp at ~97% (smooth, monotonic, non-singular)
const ratios = [1.05, 1.5, 3.0];
let prevDist = 0;
for (const mult of ratios) {
  const res = solveTwoBoneArmIk({
    side: 'left',
    claviclePos: degClav,
    upperArmPos: degUpper,
    targetPos: { x: degUpper.x + reach * mult, y: shoulderY, z: 0.1 },
    upperArmLen: L1,
    lowerArmLen: L2,
  });
  const achieved = Math.hypot(
    res.wristPos.x - res.effectiveUpperArmPos.x,
    res.wristPos.y - res.effectiveUpperArmPos.y,
    res.wristPos.z - res.effectiveUpperArmPos.z,
  );
  assert.equal(res.wasClamped, true);
  assert.ok(achieved <= reach * 0.97 + 1e-5, `Exceeded 97% clamp: ${achieved / reach}`);
  assert.ok(achieved >= prevDist - 1e-6, 'Reach clamp must be monotonic');
  assert.ok(res.elbowFlexionRad > 0.25, `Elbow hyper-extended: flexion=${res.elbowFlexionRad}`);
  prevDist = achieved;
}

// 5. Proportional clavicle coupling (~20-30% lift/protraction)
const lowRes = solveTwoBoneArmIk({
  side: 'left',
  claviclePos: degClav,
  upperArmPos: degUpper,
  targetPos: { x: 0.22, y: 0.90, z: 0.05 },
  upperArmLen: L1,
  lowerArmLen: L2,
  clavicleCoupling: 0.25,
});
const highFwdRes = solveTwoBoneArmIk({
  side: 'left',
  claviclePos: degClav,
  upperArmPos: degUpper,
  targetPos: { x: 0.16, y: 1.55, z: 0.28 },
  upperArmLen: L1,
  lowerArmLen: L2,
  clavicleCoupling: 0.25,
});
const zeroCoupling = solveTwoBoneArmIk({
  side: 'left',
  claviclePos: degClav,
  upperArmPos: degUpper,
  targetPos: { x: 0.16, y: 1.55, z: 0.28 },
  upperArmLen: L1,
  lowerArmLen: L2,
  clavicleCoupling: 0,
});
assert.ok(highFwdRes.clavicleElevationRad > lowRes.clavicleElevationRad + 0.10);
assert.ok(highFwdRes.clavicleProtractionRad > lowRes.clavicleProtractionRad + 0.05);
assert.equal(zeroCoupling.clavicleElevationRad, 0);
assert.equal(zeroCoupling.clavicleProtractionRad, 0);

// 6. Zero-GC reuse & performance (< 0.05 ms / arm)
const scratchOut = createArmIkResult();
const t0 = performance.now();
for (let i = 0; i < 1000; i++) {
  const ret = solveTwoBoneArmIk(
    {
      side: i % 2 === 0 ? 'left' : 'right',
      claviclePos: { x: i % 2 === 0 ? clavX : -clavX, y: shoulderY, z: 0 },
      upperArmPos: { x: i % 2 === 0 ? clavX + upperOffsetX : -(clavX + upperOffsetX), y: shoulderY, z: 0 },
      targetPos: { x: (i % 2 === 0 ? 1 : -1) * 0.18, y: 1.08 + (i % 10) * 0.02, z: 0.22 },
      upperArmLen: L1,
      lowerArmLen: L2,
    },
    scratchOut,
  );
  assert.equal(ret, scratchOut);
}
const elapsedPerArmMs = (performance.now() - t0) / 1000;
assert.ok(elapsedPerArmMs < 0.05, `IK budget exceeded: ${elapsedPerArmMs.toFixed(4)} ms/arm`);

console.log(`vrmArmIk.check.ts OK (${elapsedPerArmMs.toFixed(4)} ms/arm)`);
