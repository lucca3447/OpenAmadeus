import assert from 'node:assert/strict';
import {
  MAX_HEADING_YAW_DEG,
  MAX_PELVIS_DRIFT_M,
  OPENANI_ARKIT_52_ORDER,
  OpenAniRetargeter,
  convertCanonicalQuatToVrm,
  mapOpenAniArkit52,
  verifyArkit52NameBijection,
  type OpenAniPosePacket,
  type QuatXYZW,
} from './openAniRetargeter.ts';
import { arbitrateVrmExpressionWeights } from './facialArbitrator.ts';
import { createZeroArkitBlendshapes, type BehaviorFrame } from './types.ts';
import { VrmTelemetryCollector } from './vrmTelemetry.ts';
import type { VrmExpressionCapability } from './vrmExpressionMapper.ts';

function identityJoints61(): number[][] {
  return Array.from({ length: 61 }, () => [0, 0, 0, 1]);
}

function axisAngleQuat(ax: number, ay: number, az: number, rad: number): QuatXYZW {
  const s = Math.sin(rad * 0.5);
  return [ax * s, ay * s, az * s, Math.cos(rad * 0.5)];
}

// 1. ARKit-52 bijection & named order check (OpenANI Apple enum order vs OpenAmadeus alphabetical order)
assert.equal(verifyArkit52NameBijection(), true, 'OPENANI_ARKIT_52_ORDER must be a bijection with ARKIT_52_NAMES');
const rawArkit = new Array<number>(52).fill(0);
rawArkit[0] = 0.91; // eyeBlinkLeft in Apple order (NOT browDownLeft!)
rawArkit[17] = 0.77; // jawOpen in Apple order
rawArkit[41] = 0.42; // browDownLeft in Apple order
const mapped = mapOpenAniArkit52(rawArkit);
assert.ok(Math.abs((mapped.eyeBlinkLeft ?? 0) - 0.91) < 1e-6, 'index 0 must map to eyeBlinkLeft');
assert.ok(Math.abs((mapped.jawOpen ?? 0) - 0.77) < 1e-6, 'index 17 must map to jawOpen');
assert.ok(Math.abs((mapped.browDownLeft ?? 0) - 0.42) < 1e-6, 'index 41 must map to browDownLeft');
assert.equal(OPENANI_ARKIT_52_ORDER[0], 'eyeBlinkLeft');

// 2. Axis/handedness sanity for VRM 1.0 vs VRM 0.x normalized bones (pitch X, yaw Y, roll Z)
const pitchUp = axisAngleQuat(1, 0, 0, 0.4);
const yawLeft = axisAngleQuat(0, 1, 0, 0.5);
const rollArmDown = axisAngleQuat(0, 0, 1, -1.2); // canonical VRM 1.0 leftUpperArm lowered

const p1 = convertCanonicalQuatToVrm(pitchUp, '1');
const p0 = convertCanonicalQuatToVrm(pitchUp, '0');
assert.ok(p1[0] > 0 && p0[0] < 0 && Math.abs(p1[0] + p0[0]) < 1e-6, 'VRM 0.x must negate qx relative to VRM 1.0');

const y1 = convertCanonicalQuatToVrm(yawLeft, '1');
const y0 = convertCanonicalQuatToVrm(yawLeft, '0');
assert.ok(y1[1] > 0 && y0[1] > 0 && Math.abs(y1[1] - y0[1]) < 1e-6, 'VRM 0.x and 1.0 must preserve qy sign');

const r1 = convertCanonicalQuatToVrm(rollArmDown, '1');
const r0 = convertCanonicalQuatToVrm(rollArmDown, '0');
assert.ok(r1[2] < 0 && r0[2] > 0 && Math.abs(r1[2] + r0[2]) < 1e-6, 'VRM 0.x must negate qz relative to VRM 1.0');

// 3. Gate T3 mathematical proof: 120 seconds (3,600 frames @ 30 FPS) of continuous 0.50 m synthetic drift
//    + 60 deg yaw drift + vertical foot oscillation -> pelvisDriftCm MUST remain strictly < 2.0 cm!
const retargeter = new OpenAniRetargeter();
const telemetry = new VrmTelemetryCollector(true);
const FPS = 30;
const TOTAL_SECONDS = 120;
const TOTAL_FRAMES = TOTAL_SECONDS * FPS; // 3,600 frames
const WINDOW = 12; // 0.4 s windows matching OpenANI-1

let maxDriftCm = 0;
let maxAbsHeadingDeg = 0;
let maxAbsY = 0;

for (let w = 0; w < TOTAL_FRAMES; w += WINDOW) {
  const joints: number[][][] = [];
  const rootPos: number[][] = [];
  const rootYaw: number[] = [];
  const arkit: number[][] = [];

  for (let i = 0; i < WINDOW; i++) {
    const f = w + i;
    const t = f / TOTAL_FRAMES; // 0 -> 1 over 120 s
    const j = identityJoints61();
    // Apply realistic arm & head motion to exercise forward kinematics
    j[10] = axisAngleQuat(0, 0, 1, -1.1 + 0.2 * Math.sin(f * 0.1));
    j[32] = axisAngleQuat(0, 0, 1, 1.1 - 0.2 * Math.sin(f * 0.1));
    joints.push(j);

    // Aggressive synthetic drift: 0.50 m X + 0.35 m Z + 0.15 m vertical bounce + 60 deg yaw drift
    rootPos.push([
      0.5 * t + 0.04 * Math.sin(f * 0.17),
      0.15 * Math.sin(f * 0.23),
      0.35 * t + 0.03 * Math.cos(f * 0.13),
    ]);
    rootYaw.push(((60 * Math.PI) / 180) * t + 0.25 * Math.sin(f * 0.09));
    const face = new Array<number>(52).fill(0);
    face[17] = 0.65; // jawOpen
    arkit.push(face);
  }

  const pkt: OpenAniPosePacket = {
    turn_id: 'drift_120s',
    start_clock_ms: (w / FPS) * 1000,
    fps: FPS,
    joints_61: joints,
    root_pos: rootPos,
    root_yaw: rootYaw,
    arkit_52: arkit,
  };
  retargeter.pushPacket(pkt);

  for (let i = 0; i < WINDOW; i++) {
    const clockMs = ((w + i) / FPS) * 1000;
    const sample = retargeter.sample(clockMs, 1 / FPS, '1');
    assert.equal(sample.active, true);
    if (sample.pelvisDriftCm > maxDriftCm) maxDriftCm = sample.pelvisDriftCm;
    if (Math.abs(sample.headingDeg) > maxAbsHeadingDeg) maxAbsHeadingDeg = Math.abs(sample.headingDeg);
    if (Math.abs(sample.hipsOffset[1]) > maxAbsY) maxAbsY = Math.abs(sample.hipsOffset[1]);

    telemetry.recordFrame({
      rawFrameMs: 16.6,
      targetFps: 60,
      geometries: 10,
      textures: 5,
      pelvisDriftCm: sample.pelvisDriftCm,
      eyelidLoad: 0.5,
      mandibleLoad: 0.6,
      audioContextDeltaMs: 0,
      springSubsteps: 1,
      hukeEnabled: false,
    });
  }
}

assert.ok(
  maxDriftCm < 2.0,
  `Pelvis drift over 120 s exceeded 2.0 cm T3 gate: got ${maxDriftCm.toFixed(3)} cm`,
);
assert.ok(
  maxDriftCm <= MAX_PELVIS_DRIFT_M * 100 + 1e-4,
  `Pelvis drift must stay within hard clamp (${MAX_PELVIS_DRIFT_M * 100} cm)`,
);
assert.ok(
  maxAbsHeadingDeg <= MAX_HEADING_YAW_DEG + 1e-4,
  `Heading drift exceeded ±${MAX_HEADING_YAW_DEG} deg clamp: got ${maxAbsHeadingDeg.toFixed(2)} deg`,
);
assert.ok(maxAbsY <= 0.036, `Auto-grounding Y bounce exceeded clamp: got ${maxAbsY.toFixed(4)} m`);
assert.ok(
  telemetry.getSnapshot().maxPelvisDriftCm < 2.0,
  'VrmTelemetryCollector maxPelvisDriftCm must mirror stabilized < 2 cm drift',
);

// 4. Verify OpenANI-1 ARKit-52 routed through FacialArbitrator preserves T4 ceilings (<= 1.00)
const capArkit: VrmExpressionCapability = {
  hasArkit: true,
  hasVisemes: true,
  hasSplitBlink: true,
  hasCombinedBlink: false,
  availableLowerMap: new Map([
    ['aa', 'aa'],
    ['ih', 'ih'],
    ['ou', 'ou'],
    ['ee', 'ee'],
    ['oh', 'oh'],
    ['blinkleft', 'blinkLeft'],
    ['blinkright', 'blinkRight'],
    ['happy', 'happy'],
    ['surprised', 'surprised'],
  ]),
  arkitKeyMap: {
    jawOpen: 'jawOpen',
    eyeSquintLeft: 'eyeSquintLeft',
    eyeSquintRight: 'eyeSquintRight',
    mouthSmileLeft: 'mouthSmileLeft',
    mouthSmileRight: 'mouthSmileRight',
  },
};
const frame: BehaviorFrame = {
  state: 'speaking',
  timeSec: 1.0,
  blendshapes: {
    ...createZeroArkitBlendshapes(),
    jawOpen: 0.95,
    eyeSquintLeft: 0.9,
    eyeSquintRight: 0.9,
  },
  visemes: { aa: 0.8, ih: 0, ou: 0, ee: 0, oh: 0 },
  mouthState: 'open',
  voiceAmp: 0.8,
  eyes: {
    blinkLeft: 0.9,
    blinkRight: 0.9,
    isBlinking: true,
    lidSaccade: 0,
    lidDroop: 0,
    isWinking: false,
  },
  gaze: {
    yawDeg: 0,
    pitchDeg: 0,
    normX: 0,
    normY: 0,
    isSaccading: false,
    isAverted: false,
    aversionReason: 'none',
  },
  head: { pitchDeg: 0, yawDeg: 0, rollDeg: 0 },
  posture: {
    breath: 0,
    breathHz: 0.315,
    shoulderRollDeg: 0,
    spinePitchDeg: 0,
    spineYawDeg: 0,
    hairSway: 0,
    suggestedPose: 'default',
    idleAction: null,
  },
  touchReaction: null,
};
const arb = arbitrateVrmExpressionWeights(frame, capArkit);
assert.ok(arb.metrics.maxEyelidLoad <= 1.0 + 1e-6, 'T4 eyelid load ceiling violated');
assert.ok(arb.metrics.mandibleLoad <= 1.0 + 1e-6, 'T4 mandible load ceiling violated');

// 5. Reset on bargeInNonce clears buffer cleanly
retargeter.reset(true);
assert.equal(retargeter.getBufferedFrameCount(), 0);
const afterReset = retargeter.sample(0, 1 / 60, '1');
assert.equal(afterReset.active, false);
assert.equal(afterReset.pelvisDriftCm, 0);

// 6. faceOnly mode (wav2arkit_cpu): no joints_61, alphabetical ARKit-52 order, body untouched, T4 <= 1.00
const faceOnlyFrames: number[][] = [];
for (let i = 0; i < 6; i++) {
  const vec = new Array<number>(52).fill(0);
  vec[0] = 0.45;  // browDownLeft in alphabetical order
  vec[24] = 0.88; // jawOpen in alphabetical order
  vec[18] = 0.92; // eyeSquintLeft in alphabetical order
  vec[19] = 0.92; // eyeSquintRight in alphabetical order
  faceOnlyFrames.push(vec);
}
retargeter.pushPacket({
  provider: 'wav2arkit_cpu',
  face_only: true,
  arkit_order: 'alphabetical',
  turn_id: 'face_only_turn',
  start_clock_ms: 1000,
  fps: 30,
  arkit_52: faceOnlyFrames,
});
assert.equal(retargeter.getBufferedFrameCount(), 6, 'faceOnly packet without joints_61 must be buffered');
const faceSample = retargeter.sample(1050, 1 / 30, '1');
assert.equal(faceSample.active, true);
assert.equal(faceSample.faceOnly, true);
assert.equal(Object.keys(faceSample.boneQuaternions).length, 0, 'faceOnly must leave body bones untouched');
assert.equal(faceSample.pelvisDriftCm, 0, 'faceOnly must report 0 cm pelvis drift');
assert.ok(Math.abs((faceSample.arkit52.browDownLeft ?? 0) - 0.45) < 1e-5, 'alphabetical index 0 -> browDownLeft');
assert.ok(Math.abs((faceSample.arkit52.jawOpen ?? 0) - 0.88) < 1e-5, 'alphabetical index 24 -> jawOpen');

// Route faceOnly ARKit-52 through FacialArbitrator and verify T4 ceilings <= 1.00
const faceOnlyBehaviorFrame: BehaviorFrame = {
  ...frame,
  blendshapes: {
    ...createZeroArkitBlendshapes(),
    ...faceSample.arkit52,
  },
};
const arbFaceOnly = arbitrateVrmExpressionWeights(faceOnlyBehaviorFrame, capArkit);
assert.ok(arbFaceOnly.metrics.maxEyelidLoad <= 1.0 + 1e-6, 'T4 eyelid load ceiling violated in faceOnly');
assert.ok(arbFaceOnly.metrics.mandibleLoad <= 1.0 + 1e-6, 'T4 mandible load ceiling violated in faceOnly');

console.log(
  `openAniRetargeter.check.ts: ALL PASS (120s maxPelvisDrift=${maxDriftCm.toFixed(3)}cm < 2.0cm, maxHeading=${maxAbsHeadingDeg.toFixed(2)}deg, faceOnly+T4 OK)`,
);
