import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import * as THREE from 'three';
import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import {
  ellipticalCapsuleSignedMetric,
  isOutsideBodyCapsules,
  measureVrmAutoRigMetrics,
  projectOutsideTorsoCapsule,
} from './vrmAutoRigMetrics.ts';

interface SyntheticRigConfig {
  metaVersion: '0' | '1';
  shoulderWidth: number;
  upperArmLen: number;
  lowerArmLen: number;
  torsoHeight: number;
  hipHeight: number;
  torsoWidth: number;
  torsoDepth: number;
  includeDistractors?: boolean;
}

function buildSyntheticVrm(cfg: SyntheticRigConfig): VRM {
  const scene = new THREE.Group();
  const sSign = cfg.metaVersion === '0' ? -1 : 1;
  if (cfg.metaVersion === '0') {
    scene.rotation.y = Math.PI;
  }

  const bones = new Map<VRMHumanBoneName, THREE.Object3D>();
  const addBone = (name: VRMHumanBoneName, parent: THREE.Object3D, x: number, y: number, z: number) => {
    const node = new THREE.Group();
    node.name = `Normalized_${name}`;
    node.position.set(x * sSign, y, z * sSign);
    parent.add(node);
    bones.set(name, node);
    return node;
  };

  const hips = addBone('hips', scene, 0, cfg.hipHeight, 0);
  const spine = addBone('spine', hips, 0, cfg.torsoHeight * 0.28, 0);
  const chest = addBone('chest', spine, 0, cfg.torsoHeight * 0.34, 0);
  const neck = addBone('neck', chest, 0, cfg.torsoHeight * 0.38, 0);
  addBone('head', neck, 0, cfg.torsoHeight * 0.24, 0);

  const halfS = cfg.shoulderWidth * 0.5;
  const shoulderLocalY = cfg.torsoHeight * 0.26;
  const clavX = halfS * 0.26;

  const lSh = addBone('leftShoulder', chest, clavX, shoulderLocalY, 0);
  const lUp = addBone('leftUpperArm', lSh, halfS - clavX, 0, 0);
  const lLo = addBone('leftLowerArm', lUp, cfg.upperArmLen, 0, 0);
  addBone('leftHand', lLo, cfg.lowerArmLen, 0, 0);

  const rSh = addBone('rightShoulder', chest, -clavX, shoulderLocalY, 0);
  const rUp = addBone('rightUpperArm', rSh, -(halfS - clavX), 0, 0);
  const rLo = addBone('rightLowerArm', rUp, -cfg.upperArmLen, 0, 0);
  addBone('rightHand', rLo, -cfg.lowerArmLen, 0, 0);

  addBone('leftFoot', scene, 0.08, 0.02, 0);
  addBone('rightFoot', scene, -0.08, 0.02, 0);

  // Main torso/coat mesh (dense enough to verify adaptive stride perf < 5 ms).
  const torsoMesh = new THREE.Mesh(
    new THREE.BoxGeometry(cfg.torsoWidth, cfg.torsoHeight * 0.92, cfg.torsoDepth, 16, 16, 12),
    new THREE.MeshBasicMaterial(),
  );
  torsoMesh.name = cfg.includeDistractors ? 'LabCoat_Body' : 'Body_Torso';
  torsoMesh.position.set(0, cfg.hipHeight + cfg.torsoHeight * 0.44, 0.01 * sSign);
  scene.add(torsoMesh);

  if (cfg.includeDistractors) {
    // Outstretched T-pose sleeves that must NOT inflate chestHalfWidth.
    const sleeve = new THREE.Mesh(
      new THREE.BoxGeometry(cfg.upperArmLen * 1.8, 0.10, 0.10, 4, 4, 4),
      new THREE.MeshBasicMaterial(),
    );
    sleeve.name = 'LabCoat_Sleeves';
    sleeve.position.set(
      (halfS + cfg.upperArmLen * 0.7) * sSign,
      cfg.hipHeight + cfg.torsoHeight * 0.88,
      0,
    );
    scene.add(sleeve);

    // Long back hair mesh that must NOT inflate chestHalfDepth.
    const hair = new THREE.Mesh(
      new THREE.BoxGeometry(0.32, 0.75, 0.45, 4, 4, 4),
      new THREE.MeshBasicMaterial(),
    );
    hair.name = 'Hair_Back_Long';
    hair.position.set(0, cfg.hipHeight + cfg.torsoHeight * 0.5, -0.35 * sSign);
    scene.add(hair);
  }

  scene.updateMatrixWorld(true);

  return {
    scene,
    meta: { metaVersion: cfg.metaVersion },
    humanoid: {
      getNormalizedBoneNode: (name: VRMHumanBoneName) => bones.get(name) ?? null,
      getRawBoneNode: (name: VRMHumanBoneName) => bones.get(name) ?? null,
    },
  } as unknown as VRM;
}

// 1. Measure extreme slim vs. broad-shouldered bulky lab-coat profiles (both VRM 1.0 and VRM 0.0)
const slimCfg: SyntheticRigConfig = {
  metaVersion: '1',
  shoulderWidth: 0.26,
  upperArmLen: 0.23,
  lowerArmLen: 0.21,
  torsoHeight: 0.44,
  hipHeight: 0.78,
  torsoWidth: 0.22,
  torsoDepth: 0.18,
};

const bulkyCfg: SyntheticRigConfig = {
  metaVersion: '0',
  shoulderWidth: 0.42,
  upperArmLen: 0.30,
  lowerArmLen: 0.27,
  torsoHeight: 0.56,
  hipHeight: 0.94,
  torsoWidth: 0.50,
  torsoDepth: 0.38,
  includeDistractors: true,
};

const slimVrm = buildSyntheticVrm(slimCfg);
const bulkyVrm = buildSyntheticVrm(bulkyCfg);

const t0 = performance.now();
const slim = measureVrmAutoRigMetrics(slimVrm);
const bulky = measureVrmAutoRigMetrics(bulkyVrm);
const measureMs = (performance.now() - t0) * 0.5;

assert.ok(measureMs < 5.0, `Expected < 5 ms average auto-rig measure, got ${measureMs.toFixed(2)} ms`);

// Verify scalar dimensions extracted accurately on both VRM 1.0 & VRM 0.0
assert.ok(Math.abs(slim.shoulderWidth - 0.26) < 1e-3);
assert.ok(Math.abs(slim.upperArmLen - 0.23) < 1e-3);
assert.ok(Math.abs(slim.lowerArmLen - 0.21) < 1e-3);
assert.ok(Math.abs(slim.torsoHeight - 0.44) < 1e-3);
assert.ok(Math.abs(slim.hipHeight - 0.78) < 1e-3);

assert.ok(Math.abs(bulky.shoulderWidth - 0.42) < 1e-3);
assert.ok(Math.abs(bulky.upperArmLen - 0.30) < 1e-3);
assert.ok(Math.abs(bulky.lowerArmLen - 0.27) < 1e-3);
assert.ok(Math.abs(bulky.torsoHeight - 0.56) < 1e-3);
assert.ok(Math.abs(bulky.hipHeight - 0.94) < 1e-3);

// Bulky coat envelope must be strictly wider & deeper than slim torso, without sleeve/hair inflation
assert.ok(bulky.chestHalfWidth > slim.chestHalfWidth + 0.10);
assert.ok(bulky.chestHalfDepth > slim.chestHalfDepth + 0.08);
assert.ok(bulky.chestHalfWidth < 0.34, `Sleeve distractor inflated chestHalfWidth to ${bulky.chestHalfWidth}`);
assert.ok(bulky.chestHalfDepth < 0.26, `Hair distractor inflated chestHalfDepth to ${bulky.chestHalfDepth}`);

// Verify VRM 0.0 vs VRM 1.0 parity on identical dimensions
const slimVrm0 = measureVrmAutoRigMetrics(buildSyntheticVrm({ ...slimCfg, metaVersion: '0' }));
assert.ok(Math.abs(slimVrm0.chestHalfWidth - slim.chestHalfWidth) < 1e-4);
assert.ok(Math.abs(slimVrm0.chestHalfDepth - slim.chestHalfDepth) < 1e-4);
assert.ok(Math.abs(slimVrm0.leftUpperArmPos.x - slim.leftUpperArmPos.x) < 1e-4);
assert.ok(Math.abs(slimVrm0.rightUpperArmPos.x - slim.rightUpperArmPos.x) < 1e-4);

// 2. Anti-clipping projection on crossed_arms, thinking & speaking interior points
for (const [label, m] of [
  ['slim', slim],
  ['bulky', bulky],
] as const) {
  const clr = m.defaultClearance;
  const interiorCases = [
    // crossed_arms cutting directly through chest
    { name: 'crossed_arms_L', p: { x: -m.chestHalfWidth * 0.35, y: m.chestPos.y, z: m.torsoCapsule.centerZ + 0.02 } },
    { name: 'crossed_arms_R', p: { x: m.chestHalfWidth * 0.35, y: m.chestPos.y - 0.03, z: m.torsoCapsule.centerZ + 0.01 } },
    // thinking hand pushing inside chin/head capsule
    { name: 'thinking_chin', p: { x: -0.02, y: m.headPos.y - 0.03, z: m.headCapsule.centerZ + 0.04 } },
    // speaking hand swinging inward into sternum
    { name: 'speaking_inward', p: { x: 0.0, y: m.chestPos.y + 0.04, z: m.torsoCapsule.centerZ + 0.03 } },
    // exact degenerate centerline
    { name: 'centerline', p: { x: 0, y: m.chestPos.y, z: m.torsoCapsule.centerZ } },
  ];

  for (const tc of interiorCases) {
    const out = { x: 0, y: 0, z: 0 };
    const returned = projectOutsideTorsoCapsule(tc.p, m, clr, out);
    assert.equal(returned, out, 'Must reuse caller-supplied `out` object (zero-GC)');
    assert.ok(Number.isFinite(out.x) && Number.isFinite(out.y) && Number.isFinite(out.z));
    assert.ok(
      isOutsideBodyCapsules(out, m, clr, 1e-4),
      `${label}:${tc.name} penetrated capsule (torso=${ellipticalCapsuleSignedMetric(out, m.torsoCapsule, clr)}, head=${ellipticalCapsuleSignedMetric(out, m.headCapsule, clr)})`,
    );
  }

  // Exterior point remains unchanged
  const far = { x: m.shoulderWidth + 0.25, y: m.chestPos.y, z: m.torsoCapsule.centerZ + 0.35 };
  const farOut = projectOutsideTorsoCapsule(far, m, clr);
  assert.ok(Math.abs(farOut.x - far.x) < 1e-6);
  assert.ok(Math.abs(farOut.y - far.y) < 1e-6);
  assert.ok(Math.abs(farOut.z - far.z) < 1e-6);

  // 3a. Deep front sweep crossing x = 0: strict monotonicity (zero L/R flip) and bounded radial step
  let prev: { x: number; y: number; z: number } | null = null;
  for (let i = 0; i <= 40; i++) {
    const x = 0.08 - i * 0.004;
    const p = projectOutsideTorsoCapsule(
      { x, y: m.chestPos.y, z: m.torsoCapsule.centerZ + 0.03 },
      m,
      clr,
    );
    assert.ok(isOutsideBodyCapsules(p, m, clr, 1e-4));
    assert.ok(p.z > m.torsoCapsule.centerZ, 'Front projection must stay in front (+Z)');
    if (prev) {
      assert.ok(p.x <= prev.x + 1e-6, `L/R flip detected on ${label} deep sweep`);
      const step = Math.hypot(p.x - prev.x, p.y - prev.y, p.z - prev.z);
      assert.ok(step < 0.035, `Discontinuity detected on ${label} deep sweep: step=${step.toFixed(4)} m`);
    }
    prev = p;
  }

  // 3b. Mid-interior sweep crossing x = 0: tight continuity bound
  let prevMid: { x: number; y: number; z: number } | null = null;
  const midZ = m.torsoCapsule.centerZ + m.torsoCapsule.radiusZ * 0.45;
  for (let i = 0; i <= 20; i++) {
    const x = 0.08 - i * 0.008;
    const p = projectOutsideTorsoCapsule({ x, y: m.chestPos.y, z: midZ }, m, clr);
    assert.ok(isOutsideBodyCapsules(p, m, clr, 1e-4));
    assert.ok(p.z > m.torsoCapsule.centerZ, 'Mid front projection must stay in front (+Z)');
    if (prevMid) {
      const step = Math.hypot(p.x - prevMid.x, p.y - prevMid.y, p.z - prevMid.z);
      assert.ok(step < 0.025, `Discontinuity detected on ${label} mid sweep: step=${step.toFixed(4)} m`);
    }
    prevMid = p;
  }
}

console.log(`vrmAutoRigMetrics.check.ts OK (avg measure ${measureMs.toFixed(2)} ms)`);
