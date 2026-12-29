import assert from 'node:assert/strict';
import { AvatarBehaviorEngine } from './avatarBehaviorEngine.ts';
import {
  detectVrmExpressionCapability,
  resolveVrmExpressionWeights,
  VRM_PRESET_CAPS,
} from './vrmExpressionMapper.ts';
import {
  computeHukeUniformState,
  isAmadeusPersona,
  isFaceMaterialName,
  resolveHukeOutlineWidth,
} from './vrmHukeConfig.ts';
import {
  computeIdleHumanoidPose,
  getVrmAxisSign,
  guardVrmaUpperArmZ,
  inferVrmaLoopMode,
  isNonHumanoidVrmaTrackName,
} from './vrmPoseHelper.ts';
import {
  classifyVrmTouchZone,
  computeVrmCameraFraming,
  computeVrmTargetFps,
  type VrmBoneLandmarks,
} from './vrmRaycastZones.ts';
import { ARKIT_52_NAMES, createZeroVisemes, type BehaviorInput } from './types.ts';

const engine = new AvatarBehaviorEngine({ seed: 42 });

// 1. VRM Expression Mapper: VRM 1.0 ARKit-52 + mandibular exclusivity
const arkitCap = detectVrmExpressionCapability([
  ...ARKIT_52_NAMES,
  'aa',
  'ih',
  'ou',
  'ee',
  'oh',
  'blinkLeft',
  'blinkRight',
]);
assert.equal(arkitCap.hasArkit, true);
assert.equal(arkitCap.hasSplitBlink, true);

const speakingInput: BehaviorInput = {
  emotion: 'happy',
  isSpeaking: true,
  isListening: false,
  isProcessing: false,
  affect: { pleasure: 0.7, arousal: 0.3, dominance: 0.2, rapport: 0.8, tsundereActive: false },
  speechFrame: {
    timeSec: 1.0,
    mouth: 'open',
    amplitude: 0.85,
    visemes: { aa: 0.75, oh: 0.45, ih: 0.1, ee: 0, ou: 0 },
    arkit: { jawOpen: 0.8 },
    source: 'formant',
  },
};

const speakingFrame = engine.step(speakingInput, 1 / 60);
const arkitWeights = resolveVrmExpressionWeights(speakingFrame, arkitCap);
const visemeSum =
  (arkitWeights.aa ?? 0) +
  (arkitWeights.ih ?? 0) +
  (arkitWeights.ou ?? 0) +
  (arkitWeights.ee ?? 0) +
  (arkitWeights.oh ?? 0);
assert.ok(visemeSum <= 1.0001, `Viseme sum must be <= 1.0, got ${visemeSum}`);
assert.equal(
  arkitWeights.jawOpen,
  0,
  'Mandibular exclusivity: jawOpen must be 0 when aa/oh visemes are active',
);

// 2. VRM Expression Mapper: VRM 0.x 5-viseme + standard presets fallback (no ARKit)
const vrm0Cap = detectVrmExpressionCapability([
  'aa',
  'ih',
  'ou',
  'ee',
  'oh',
  'blink',
  'happy',
  'angry',
  'sad',
  'relaxed',
  'surprised',
]);
assert.equal(vrm0Cap.hasArkit, false);
assert.equal(vrm0Cap.hasSplitBlink, false);
assert.equal(vrm0Cap.hasCombinedBlink, true);

// Step several frames in happy mood so smile builds up
let quietFrame = speakingFrame;
for (let i = 0; i < 30; i++) {
  quietFrame = engine.step(
    {
      emotion: 'happy',
      isSpeaking: false,
      isListening: false,
      isProcessing: false,
      affect: { pleasure: 0.85, arousal: 0.2, dominance: 0.1, rapport: 0.9, tsundereActive: false },
      speechFrame: null,
    },
    1 / 60,
  );
}
const vrm0Weights = resolveVrmExpressionWeights(quietFrame, vrm0Cap);
assert.ok(
  (vrm0Weights.happy ?? 0) > 0.15 && (vrm0Weights.happy ?? 0) <= VRM_PRESET_CAPS.happy + 1e-6,
  `Expected calibrated happy preset in (0.15, ${VRM_PRESET_CAPS.happy}], got ${vrm0Weights.happy}`,
);
assert.equal(vrm0Weights.relaxed, 0, 'Winner-take-all must zero non-dominant presets');
assert.equal(vrm0Weights.aa, 0);
assert.ok(vrm0Weights.blink !== undefined, 'Combined blink must be populated for VRM 0.x');

// 2b. VRM 0.x vs VRM 1.0 arm/finger pose symmetry, activity variation, VRMA arm guard & loop inference
assert.equal(getVrmAxisSign('0'), -1);
assert.equal(getVrmAxisSign('1'), 1);
const idleVrm0 = computeIdleHumanoidPose('0', 'default', 0, 'idle', 0, 0);
const idleVrm1 = computeIdleHumanoidPose('1', 'default', 0, 'idle', 0, 0);
assert.equal(idleVrm0.leftUpperArm.z, -idleVrm1.leftUpperArm.z, 'VRM 0.x arm Z must negate VRM 1.0');
assert.equal(idleVrm0.leftLowerArm.y, idleVrm1.leftLowerArm.y, 'Arm Y bend forward keeps same sign');
// Upper arms lowered (~75-77 deg) while keeping safe ~12-15 deg coat clearance (< pi/2 - 0.2)
assert.ok(idleVrm1.leftUpperArm.z <= -1.28 && idleVrm1.leftUpperArm.z >= -1.40);
assert.ok(idleVrm0.leftUpperArm.z >= 1.28 && idleVrm0.leftUpperArm.z <= 1.40);
// Subtle asymmetry (left & right arms not 100% mirrored) & relaxed elbows/wrists/fingers (no soldier/claw)
assert.notEqual(Math.abs(idleVrm1.leftUpperArm.z), Math.abs(idleVrm1.rightUpperArm.z));
assert.ok(Math.abs(idleVrm1.leftLowerArm.y) >= 0.36 && Math.abs(idleVrm1.rightLowerArm.y) >= 0.34, 'Elbows must have relaxed flexion');
assert.ok(Math.abs(idleVrm1.leftHand.x) >= 0.15 && Math.abs(idleVrm1.rightHand.x) >= 0.15, 'Wrists must have natural pronation');
// Natural finger curl: opposite Z signs on VRM 0.x vs VRM 1.0, cascaded index < little, no claw over-flexion
assert.equal(idleVrm0.leftIndexProximal.z, -idleVrm1.leftIndexProximal.z);
assert.ok(Math.abs(idleVrm1.leftLittleIntermediate.z) > Math.abs(idleVrm1.leftIndexIntermediate.z));
assert.ok(
  Math.abs(idleVrm1.leftLittleProximal.z) + Math.abs(idleVrm1.leftLittleIntermediate.z) + Math.abs(idleVrm1.leftLittleDistal.z) <= 0.75,
  'Relaxed little finger total curl must stay soft (no claw hand)',
);
// Non-humanoid VRMA track filter strips expressions/lookAt while keeping humanoid body bones
assert.equal(isNonHumanoidVrmaTrackName('VRMExpression_happy.weight'), true);
assert.equal(isNonHumanoidVrmaTrackName('Face.morphTargetInfluences'), true);
assert.equal(isNonHumanoidVrmaTrackName('Normalized_leftUpperArm.quaternion'), false);
// Activity state variation (thinking raises right forearm slightly vs idle)
const thinkingPose = computeIdleHumanoidPose('1', 'default', 0, 'thinking', 1.0, 0);
assert.ok(thinkingPose.rightLowerArm.y > idleVrm1.rightLowerArm.y + 0.15);
// VRMA upper-arm abduction guard clamps inward clipping but leaves raised arms intact
assert.ok(guardVrmaUpperArmZ(-1.55, 'left', '1') > -1.40);
assert.equal(guardVrmaUpperArmZ(-0.5, 'left', '1'), -0.5);
assert.ok(guardVrmaUpperArmZ(1.55, 'left', '0') < 1.40);
assert.equal(guardVrmaUpperArmZ(0.4, 'left', '0'), 0.4);
assert.equal(inferVrmaLoopMode('VRMA_03_PeacePose.vrma', 0.1), 'once');
assert.equal(inferVrmaLoopMode('wave_greeting.vrma', 2.4), 'once');
assert.equal(inferVrmaLoopMode('standing_idle_loop.vrma', 4.0), 'loop');

// 3. Raycast 7 TouchZones classification
const landmarks: VrmBoneLandmarks = {
  head: { x: 0, y: 1.48, z: 0 },
  neck: { x: 0, y: 1.36, z: 0 },
  upperChest: { x: 0, y: 1.24, z: 0 },
  hips: { x: 0, y: 0.88, z: 0 },
  leftShoulder: { x: -0.17, y: 1.32, z: 0 },
  rightShoulder: { x: 0.17, y: 1.32, z: 0 },
  leftHand: { x: -0.32, y: 0.85, z: 0.05 },
  rightHand: { x: 0.32, y: 0.85, z: 0.05 },
};

assert.equal(classifyVrmTouchZone({ x: 0, y: 1.62, z: 0.02 }, 'Body', landmarks), 'hair');
assert.equal(classifyVrmTouchZone({ x: 0, y: 1.56, z: 0.06 }, 'Body', landmarks), 'head');
assert.equal(classifyVrmTouchZone({ x: 0.01, y: 1.48, z: 0.08 }, 'Body', landmarks), 'face');
assert.equal(classifyVrmTouchZone({ x: 0.05, y: 1.46, z: 0.07 }, 'Body', landmarks), 'cheek');
assert.equal(classifyVrmTouchZone({ x: 0.18, y: 1.31, z: 0.02 }, 'Body', landmarks), 'shoulder');
assert.equal(classifyVrmTouchZone({ x: 0, y: 1.05, z: 0.08 }, 'Body', landmarks), 'body');
assert.equal(classifyVrmTouchZone({ x: 0.31, y: 0.84, z: 0.04 }, 'Body', landmarks), 'hand');
assert.equal(classifyVrmTouchZone({ x: 0, y: 1.0, z: 0 }, 'Hair_Back_01', landmarks), 'hair');

// 4. Camera framing & FPS throttle policy
const closeup = computeVrmCameraFraming('closeup', landmarks);
const medium = computeVrmCameraFraming('medium', landmarks);
const full = computeVrmCameraFraming('full', landmarks);
assert.ok(closeup.distance < medium.distance && medium.distance < full.distance);

assert.equal(
  computeVrmTargetFps({
    isHidden: true,
    isSpeaking: true,
    isListening: false,
    isProcessing: false,
    isPointerActive: true,
    hasTouchReaction: false,
    idleSec: 0,
  }),
  0,
);
assert.equal(
  computeVrmTargetFps({
    isHidden: false,
    isSpeaking: false,
    isListening: false,
    isProcessing: false,
    isPointerActive: false,
    hasTouchReaction: false,
    idleSec: 6.5,
  }),
  24,
);
assert.equal(
  computeVrmTargetFps({
    isHidden: false,
    isSpeaking: true,
    isListening: false,
    isProcessing: false,
    isPointerActive: false,
    hasTouchReaction: false,
    idleSec: 12,
  }),
  60,
);

// 5. Huke NPR Shader config: face attenuation, outline distance scaling, amadeus_kurisu glitch gate
assert.equal(isFaceMaterialName('F00_000_00_Face_00_SKIN'), true);
assert.equal(isFaceMaterialName('EyeIris_L'), true);
assert.equal(isFaceMaterialName('LabCoat_Cloth'), false);
assert.equal(isAmadeusPersona('amadeus_kurisu'), true);
assert.equal(isAmadeusPersona('custom_oc'), false);

const closeOutline = resolveHukeOutlineWidth(0.75);
const farOutline = resolveHukeOutlineWidth(2.3);
assert.ok(closeOutline < farOutline && closeOutline >= 0.0014 && farOutline <= 0.0028);

const amadeusState = computeHukeUniformState({
  personaId: 'amadeus_kurisu',
  isGlitching: true,
  voiceAmp: 0.4,
  timeSec: 1.5,
});
assert.equal(amadeusState.hologramEnabled, 1);
assert.ok(amadeusState.glitchIntensity >= 0.7);

const otherPersonaState = computeHukeUniformState({
  personaId: 'mayuri_custom',
  isGlitching: true,
  isThinking: true,
  voiceAmp: 0.9,
  timeSec: 1.5,
});
assert.equal(otherPersonaState.hologramEnabled, 0);
assert.equal(otherPersonaState.glitchIntensity, 0);

// Sanity: zero visemes produces zero viseme weights
const zeroVis = createZeroVisemes();
assert.equal(zeroVis.aa + zeroVis.ih + zeroVis.ou + zeroVis.ee + zeroVis.oh, 0);

console.log('vrmHelpers.check.ts: all checks passed');
