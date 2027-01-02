import assert from 'node:assert/strict';
import { buildAutoRigMetricsFromProfile, isOutsideBodyCapsules } from './vrmAutoRigMetrics.ts';
import type { QuatXYZW } from './openAniRetargeter.ts';
import {
  BODY_STANCE_IDS,
  buildStanceTargetSpec,
  computeHandShapeEulers,
  computeHandShapeQuaternions,
  evaluateBodyStance,
  HAND_SHAPE_IDS,
  mirrorStanceTargetSpec,
  WRIST_ANATOMICAL_LIMITS,
} from './vrmBodyStances.ts';

function assertUnitFiniteQuat(q: QuatXYZW, label: string): void {
  for (let i = 0; i < 4; i++) {
    assert.ok(Number.isFinite(q[i]), `${label}: non-finite component`);
  }
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  assert.ok(Math.abs(len - 1) < 1e-5, `${label}: expected unit quat, got ${len}`);
}

const slim = buildAutoRigMetricsFromProfile({
  shoulderWidth: 0.26,
  upperArmLen: 0.23,
  lowerArmLen: 0.21,
  torsoHeight: 0.44,
  hipHeight: 0.78,
  chestHalfWidth: 0.115,
  chestHalfDepth: 0.09,
});

const bulky = buildAutoRigMetricsFromProfile({
  shoulderWidth: 0.42,
  upperArmLen: 0.30,
  lowerArmLen: 0.27,
  torsoHeight: 0.56,
  hipHeight: 0.94,
  chestHalfWidth: 0.25,
  chestHalfDepth: 0.19,
});

// 1. All 8 macro-stances across slim & bulky profiles and VRM 0.0 & 1.0
for (const [profileName, metrics] of [
  ['slim', slim],
  ['bulky', bulky],
] as const) {
  for (const metaVersion of ['0', '1'] as const) {
    for (const stanceId of BODY_STANCE_IDS) {
      const ev = evaluateBodyStance(stanceId, metrics, {
        metaVersion,
        voiceAmp: stanceId === 'energetic_open' ? 0.9 : 0,
        timeSec: 0.6,
        breathSignal: 0.3,
      });

      const boneKeys = Object.keys(ev.boneQuaternions) as Array<keyof typeof ev.boneQuaternions>;
      assert.equal(boneKeys.length, 41, 'Must emit all 41 ProceduralVrmBoneName quaternions');
      for (const k of boneKeys) {
        assertUnitFiniteQuat(ev.boneQuaternions[k], `${profileName}:v${metaVersion}:${stanceId}:${k}`);
      }

      // Hands and elbows must stay strictly outside torso and head capsules
      const clr = 0.0;
      assert.ok(
        isOutsideBodyCapsules(ev.leftWristPos, metrics, clr, 1e-4),
        `${profileName}:${stanceId}: leftWrist penetrated body capsule`,
      );
      assert.ok(
        isOutsideBodyCapsules(ev.rightWristPos, metrics, clr, 1e-4),
        `${profileName}:${stanceId}: rightWrist penetrated body capsule`,
      );
      assert.ok(
        isOutsideBodyCapsules(ev.leftElbowPos, metrics, clr, 1e-4),
        `${profileName}:${stanceId}: leftElbow penetrated body capsule`,
      );
      assert.ok(
        isOutsideBodyCapsules(ev.rightElbowPos, metrics, clr, 1e-4),
        `${profileName}:${stanceId}: rightElbow penetrated body capsule`,
      );

      // Anatomical wrist comfort limits (especially thinking_chin, crossed_arms, hands_clasped_front)
      for (const [side, w] of [
        ['left', ev.leftWristEuler],
        ['right', ev.rightWristEuler],
      ] as const) {
        assert.ok(w.x >= WRIST_ANATOMICAL_LIMITS.minX - 1e-6 && w.x <= WRIST_ANATOMICAL_LIMITS.maxX + 1e-6, `${stanceId}:${side}: wrist X out of range`);
        assert.ok(w.y >= WRIST_ANATOMICAL_LIMITS.minY - 1e-6 && w.y <= WRIST_ANATOMICAL_LIMITS.maxY + 1e-6, `${stanceId}:${side}: wrist Y out of range`);
        assert.ok(w.z >= WRIST_ANATOMICAL_LIMITS.minZ - 1e-6 && w.z <= WRIST_ANATOMICAL_LIMITS.maxZ + 1e-6, `${stanceId}:${side}: wrist Z out of range`);
      }
    }
  }
}

// 2. Auto-mirroring L/R
for (const stanceId of ['hand_on_hip', 'thinking_chin', 'relaxed_left_weight'] as const) {
  const spec = buildStanceTargetSpec(stanceId, bulky);
  const doubleMirrored = mirrorStanceTargetSpec(mirrorStanceTargetSpec(spec));
  assert.ok(Math.abs(doubleMirrored.leftHandTarget.x - spec.leftHandTarget.x) < 1e-6);
  assert.ok(Math.abs(doubleMirrored.leftHandTarget.y - spec.leftHandTarget.y) < 1e-6);
  assert.ok(Math.abs(doubleMirrored.leftHandTarget.z - spec.leftHandTarget.z) < 1e-6);
  assert.ok(Math.abs(doubleMirrored.hipsEuler.y - spec.hipsEuler.y) < 1e-6);

  const orig = evaluateBodyStance(stanceId, bulky, { metaVersion: '1' });
  const mir = evaluateBodyStance(stanceId, bulky, { metaVersion: '1', mirrored: true });
  assert.ok(Math.abs(mir.leftHandTarget.x + orig.rightHandTarget.x) < 1e-5);
  assert.ok(Math.abs(mir.leftHandTarget.y - orig.rightHandTarget.y) < 1e-5);
  assert.ok(Math.abs(mir.leftHandTarget.z - orig.rightHandTarget.z) < 1e-5);
  assert.equal(mir.leftHandShape, orig.rightHandShape);
  assert.equal(mir.rightHandShape, orig.leftHandShape);
}

// relaxed_left_weight mirrored must match relaxed_right_weight exactly
const rLeftMir = evaluateBodyStance('relaxed_left_weight', slim, { metaVersion: '1', mirrored: true });
const rRight = evaluateBodyStance('relaxed_right_weight', slim, { metaVersion: '1' });
assert.ok(Math.abs(rLeftMir.leftWristPos.x - rRight.leftWristPos.x) < 1e-5);
assert.ok(Math.abs(rLeftMir.leftWristPos.y - rRight.leftWristPos.y) < 1e-5);
assert.ok(Math.abs(rLeftMir.rightWristPos.x - rRight.rightWristPos.x) < 1e-5);
assert.ok(Math.abs(rLeftMir.boneQuaternions.hips[1] - rRight.boneQuaternions.hips[1]) < 1e-5);

// 3. All 7 procedural hand shapes: validity, VRM 0.0/1.0 flip, L/R mirror, cascaded curl
for (const shape of HAND_SHAPE_IDS) {
  const l1 = computeHandShapeEulers(shape, 'left', '1');
  const l0 = computeHandShapeEulers(shape, 'left', '0');
  const r1 = computeHandShapeEulers(shape, 'right', '1');

  assert.equal(l0.leftIndexProximal.z, -l1.leftIndexProximal.z, `${shape}: VRM 0.0/1.0 Z flip`);
  assert.equal(r1.rightIndexProximal.z, -l1.leftIndexProximal.z, `${shape}: L/R Z mirror`);

  const qL = computeHandShapeQuaternions(shape, 'left', '1');
  const qR = computeHandShapeQuaternions(shape, 'right', '0');
  for (const k of Object.keys(qL) as Array<keyof typeof qL>) {
    assertUnitFiniteQuat(qL[k], `${shape}:L:${k}`);
  }
  for (const k of Object.keys(qR) as Array<keyof typeof qR>) {
    assertUnitFiniteQuat(qR[k], `${shape}:R:${k}`);
  }

  // Soft cascaded curvature checks
  const idxCurl = Math.abs(l1.leftIndexProximal.z) + Math.abs(l1.leftIndexIntermediate.z) + Math.abs(l1.leftIndexDistal.z);
  const midCurl = Math.abs(l1.leftMiddleProximal.z) + Math.abs(l1.leftMiddleIntermediate.z) + Math.abs(l1.leftMiddleDistal.z);
  const rngCurl = Math.abs(l1.leftRingProximal.z) + Math.abs(l1.leftRingIntermediate.z) + Math.abs(l1.leftRingDistal.z);
  const litCurl = Math.abs(l1.leftLittleProximal.z) + Math.abs(l1.leftLittleIntermediate.z) + Math.abs(l1.leftLittleDistal.z);

  if (shape === 'rest' || shape === 'relaxed_open' || shape === 'semi_closed') {
    assert.ok(idxCurl < midCurl && midCurl < rngCurl && rngCurl < litCurl, `${shape}: expected cascade index < middle < ring < little`);
  }
  if (shape === 'rest') {
    assert.ok(litCurl <= 0.75, 'rest hand must remain soft (no claw hand)');
  }
  if (shape === 'soft_point') {
    assert.ok(idxCurl < 0.15 && litCurl > 1.2, 'soft_point must keep index extended while curling outer fingers');
  }
  if (shape === 'pinch_emphasis') {
    assert.ok(idxCurl > 0.9 && Math.abs(l1.leftThumbDistal.z) > 0.2, 'pinch_emphasis must curl index and thumb');
  }
}

console.log('vrmBodyStances.check.ts OK');
