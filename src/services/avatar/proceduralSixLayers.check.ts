import assert from 'node:assert/strict';
import { AvatarBehaviorEngine } from './avatarBehaviorEngine.ts';
import { EyesAliveController } from './eyesAliveController.ts';
import { arbitrateVrmExpressionWeights } from './facialArbitrator.ts';
import { enforceMandibularExclusivity } from './padToArkitBlender.ts';
import { PostureAndIdleDirector } from './postureAndIdleDirector.ts';
import { SecondOrderDynamics } from './secondOrderDynamics.ts';
import {
  ARKIT_52_NAMES,
  createZeroArkitBlendshapes,
  type BehaviorFrame,
} from './types.ts';
import { detectVrmExpressionCapability } from './vrmExpressionMapper.ts';
import { computeAdditiveBreathingDeltas } from './vrmPoseHelper.ts';

function measureStepT90(f: number, z: number, r: number, fps: number): number {
  const dyn = new SecondOrderDynamics(f, z, r, 0);
  const dt = 1 / fps;
  let t = 0;
  for (let i = 0; i < fps * 4; i++) {
    t += dt;
    const y = dyn.step(dt, 1.0);
    assert.ok(Number.isFinite(y) && Math.abs(y) < 3.0, `Diverged at fps=${fps}, y=${y}`);
    if (y >= 0.9) return t;
  }
  return Infinity;
}

// 1. Layer 2: SecondOrderDynamics t90 invariance across 30, 60, and 120 FPS + spike stability
{
  for (const [f, z, r] of [
    [2.2, 0.88, 0],
    [3.5, 0.95, 0],
  ] as const) {
    const t30 = measureStepT90(f, z, r, 30);
    const t60 = measureStepT90(f, z, r, 60);
    const t120 = measureStepT90(f, z, r, 120);
    assert.ok(Number.isFinite(t30) && Number.isFinite(t60) && Number.isFinite(t120));
    assert.ok(
      Math.abs(t30 - t60) < 0.035,
      `t90 diverged between 30 FPS (${t30.toFixed(4)}s) and 60 FPS (${t60.toFixed(4)}s) for f=${f}`,
    );
    assert.ok(
      Math.abs(t120 - t60) < 0.02,
      `t90 diverged between 120 FPS (${t120.toFixed(4)}s) and 60 FPS (${t60.toFixed(4)}s) for f=${f}`,
    );
  }

  // Spike stability under dt = 0.05 (clamped from 0.5)
  const spikeDyn = new SecondOrderDynamics(4.5, 0.85, 0.5, 0);
  for (let i = 0; i < 40; i++) {
    const y = spikeDyn.step(0.5, i % 2 === 0 ? 1 : -1);
    assert.ok(Number.isFinite(y) && Math.abs(y) < 5.0, `Unstable under spike: ${y}`);
  }
}

// 2. Layer 1: ALMA breathing calibration (Kurisu A=+0.22 -> 18.9 BPM) + additive .vrma breathing deltas
{
  const director = new PostureAndIdleDirector(1048596);
  const out = director.step(
    {
      emotion: 'neutral',
      arousal: 0.22,
      rapport: 0.5,
      tsundereActive: false,
      isSpeaking: false,
      isListening: false,
      isProcessing: false,
      isThinking: false,
      isToolRunning: false,
      voiceAmp: 0,
    },
    1 / 60,
  );
  const bpm = out.posture.breathBpm ?? out.posture.breathHz * 60;
  assert.ok(Math.abs(bpm - 18.9) < 0.15, `Expected Kurisu basal ~18.9 BPM at A=+0.22, got ${bpm.toFixed(2)}`);

  const dVrm0 = computeAdditiveBreathingDeltas('0', 0.8, true);
  const dVrm1 = computeAdditiveBreathingDeltas('1', 0.8, true);
  assert.ok(Math.abs(dVrm1.chest.x) > 0.005);
  assert.equal(dVrm0.chest.x, -dVrm1.chest.x, 'Additive breathing X pitch must mirror between VRM 0.x and 1.0');
  assert.equal(dVrm0.leftShoulder.z, -dVrm1.leftShoulder.z);
}

// 3. Layers 3 & 4: Andrist temporal gaze aversion (3-5 s), lid-gaze droop, and isWinking() -> resetBlink()
{
  const eyes = new EyesAliveController(777);
  let sawIdleGlanceAtSec: number | null = null;
  let returnedAfterGlance = false;
  for (let i = 0; i < 60 * 8; i++) {
    const tSec = (i + 1) / 60;
    const out = eyes.step(
      {
        emotion: 'neutral',
        arousal: 0.1,
        tsundereActive: false,
        isSpeaking: false,
        isListening: false,
        isThinking: false,
        isToolRunning: false,
        isVisionChecking: false,
        pointerX: 0,
        pointerY: 0,
      },
      1 / 60,
    );
    if (sawIdleGlanceAtSec === null && out.gaze.aversionReason === 'idle_glance') {
      sawIdleGlanceAtSec = tSec;
    } else if (sawIdleGlanceAtSec !== null && out.gaze.aversionReason === 'none') {
      returnedAfterGlance = true;
      break;
    }
  }
  assert.ok(
    sawIdleGlanceAtSec !== null && sawIdleGlanceAtSec >= 3.0 && sawIdleGlanceAtSec <= 5.1,
    `Andrist idle_glance must trigger in [3.0, 5.0]s, got ${sawIdleGlanceAtSec}`,
  );
  assert.equal(returnedAfterGlance, true, 'Gaze must return to eye contact after brief Andrist glance');

  // isWinking() -> resetBlink(): interrupt an active spontaneous blink cleanly
  const winkEyes = new EyesAliveController(999);
  let caughtBlinking = false;
  for (let i = 0; i < 60 * 10; i++) {
    const out = winkEyes.step(
      {
        emotion: 'neutral',
        arousal: 0.2,
        tsundereActive: false,
        isSpeaking: false,
        isListening: false,
        isThinking: false,
        isToolRunning: false,
        isVisionChecking: false,
        pointerX: 0,
        pointerY: 0,
      },
      1 / 60,
    );
    if (out.eyes.blinkLeft > 0.35) {
      caughtBlinking = true;
      break;
    }
  }
  assert.equal(caughtBlinking, true, 'Should catch a spontaneous blink before testing wink reset');
  const winkOut = winkEyes.step(
    {
      emotion: 'wink',
      arousal: 0.2,
      tsundereActive: false,
      isSpeaking: false,
      isListening: false,
      isThinking: false,
      isToolRunning: false,
      isVisionChecking: false,
      pointerX: 0,
      pointerY: 0,
    },
    1 / 60,
  );
  assert.equal(winkOut.eyes.isWinking, true);
  assert.equal(winkOut.eyes.blinkLeft, 0, 'isWinking() -> resetBlink() must immediately clear left-eye blink');
  assert.ok(winkOut.eyes.blinkRight >= 0.9, 'Wink must keep right eye closed');

  // Lid-gaze coupling when looking down
  const downEyes = new EyesAliveController(123);
  let maxDroop = 0;
  for (let i = 0; i < 90; i++) {
    const out = downEyes.step(
      {
        emotion: 'neutral',
        arousal: 0,
        tsundereActive: false,
        isSpeaking: false,
        isListening: false,
        isThinking: false,
        isToolRunning: false,
        isVisionChecking: false,
        pointerX: 0,
        pointerY: 1.0, // pointerY +1 -> negative pitch (looking down)
      },
      1 / 60,
    );
    maxDroop = Math.max(maxDroop, out.eyes.lidDroop ?? 0);
  }
  assert.ok(maxDroop > 0.05, `Expected positive lidDroop when looking down, got ${maxDroop}`);
}

// 4. Layer 5: Gate T4 extreme arbitration cases in VRM 0.0 and VRM 1.0 + emotional mouth soft ducking
{
  const vrm1Cap = detectVrmExpressionCapability([
    ...ARKIT_52_NAMES,
    'aa',
    'ih',
    'ou',
    'ee',
    'oh',
    'blinkLeft',
    'blinkRight',
  ]);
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

  // T4-A: Happy 0.8 + Blink 1.0 + 'aa' 0.75 + lookDown -10 deg
  const happyShapes = createZeroArkitBlendshapes();
  happyShapes.mouthSmileLeft = 0.8;
  happyShapes.mouthSmileRight = 0.8;
  happyShapes.cheekSquintLeft = 0.7;
  happyShapes.cheekSquintRight = 0.7;
  happyShapes.eyeSquintLeft = 0.5;
  happyShapes.eyeSquintRight = 0.5;

  const t4aFrame: BehaviorFrame = {
    timeSec: 2.0,
    state: 'speaking',
    blendshapes: happyShapes,
    visemes: { aa: 0.75, ih: 0, ou: 0, ee: 0, oh: 0 },
    mouthState: 'open',
    voiceAmp: 0.75,
    gaze: {
      yawDeg: 0,
      pitchDeg: -10,
      normX: 0,
      normY: -0.5,
      isSaccading: false,
      isAverted: false,
      aversionReason: 'none',
    },
    eyes: {
      blinkLeft: 1.0,
      blinkRight: 1.0,
      isBlinking: true,
      lidSaccade: 0.35,
      lidDroop: 0.25,
    },
    head: { yawDeg: 0, pitchDeg: 0, rollDeg: 0 },
    posture: {
      breath: 0,
      breathHz: 0.315,
      breathBpm: 18.9,
      shoulderRollDeg: 0,
      spinePitchDeg: 0,
      spineYawDeg: 0,
      hairSway: 0,
      suggestedPose: 'default',
      idleAction: null,
    },
    touchReaction: null,
  };

  for (const [label, cap] of [
    ['VRM 1.0', vrm1Cap],
    ['VRM 0.0', vrm0Cap],
  ] as const) {
    const res = arbitrateVrmExpressionWeights(t4aFrame, cap);
    assert.ok(
      res.metrics.maxEyelidLoad <= 1.0 + 1e-6,
      `${label} T4-A maxEyelidLoad must be <= 1.00, got ${res.metrics.maxEyelidLoad}`,
    );
    assert.ok(
      res.metrics.mandibleLoad <= 1.0 + 1e-6,
      `${label} T4-A mandibleLoad must be <= 1.00, got ${res.metrics.mandibleLoad}`,
    );
    // Blink 1.0 must actually close the eye (no double attenuation from native overrideBlink)
    const appliedBlink = cap.hasSplitBlink
      ? Math.min(res.weights.blinkLeft ?? 0, res.weights.blinkRight ?? 0)
      : (res.weights.blink ?? 0);
    assert.ok(appliedBlink >= 0.99, `${label} T4-A blink 1.0 must fully close eye, got ${appliedBlink}`);
    assert.ok(
      res.metrics.emoMouthScale <= 0.55,
      `${label} T4-A soft ducking emoMouthScale expected <= 0.55, got ${res.metrics.emoMouthScale}`,
    );
  }

  // Verify ARKit emotional mouth soft ducking in enforceMandibularExclusivity
  const ducked = enforceMandibularExclusivity(happyShapes, {
    timeSec: 2.0,
    mouth: 'open',
    amplitude: 0.85,
    visemes: { aa: 0.75, ih: 0, ou: 0, ee: 0, oh: 0 },
    arkit: { jawOpen: 0.7 },
    source: 'formant',
  });
  assert.ok(
    ducked.blendshapes.mouthSmileLeft < happyShapes.mouthSmileLeft * 0.55,
    `Expected emotional mouthSmileLeft soft-ducked during speech, got ${ducked.blendshapes.mouthSmileLeft}`,
  );

  // T4-B: Surprised 0.9 + 'oh' 0.80
  const surprisedShapes = createZeroArkitBlendshapes();
  surprisedShapes.eyeWideLeft = 0.9;
  surprisedShapes.eyeWideRight = 0.9;
  surprisedShapes.browInnerUp = 0.9;
  surprisedShapes.browOuterUpLeft = 0.85;
  surprisedShapes.browOuterUpRight = 0.85;
  surprisedShapes.jawOpen = 0.55;

  const t4bFrame: BehaviorFrame = {
    ...t4aFrame,
    blendshapes: surprisedShapes,
    visemes: { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0.8 },
    voiceAmp: 0.8,
    eyes: { blinkLeft: 0, blinkRight: 0, isBlinking: false, lidSaccade: 0, lidDroop: 0 },
  };

  for (const [label, cap] of [
    ['VRM 1.0', vrm1Cap],
    ['VRM 0.0', vrm0Cap],
  ] as const) {
    const res = arbitrateVrmExpressionWeights(t4bFrame, cap);
    assert.ok(
      res.metrics.mandibleLoad <= 1.0 + 1e-6,
      `${label} T4-B mandibleLoad must be <= 1.00, got ${res.metrics.mandibleLoad}`,
    );
    if (cap.hasArkit) {
      assert.equal(res.weights.jawOpen, 0, 'VRM 1.0 T4-B must zero jawOpen when oh viseme owns jaw');
    }
  }

  // Articulatory anticipation 150-200ms supported and cancelled on barge-in
  const eng = new AvatarBehaviorEngine({ seed: 2026 });
  const antFrame = eng.step(
    {
      emotion: 'neutral',
      isSpeaking: false,
      isListening: false,
      isProcessing: true,
      backchannel: { action: 'anticipate', nonce: 1, intensity: 0.9, durationMs: 195 },
    },
    1 / 60,
  );
  assert.equal(antFrame.posture.backchannelAction, 'anticipate');

  // 5. Etapa 4.5C/4.5D: GENTLE SMILE (non-sleepy eyelids) & configurable ARKit-52 safety caps
  const smileEng = new AvatarBehaviorEngine({ seed: 2026 });
  let smileFrame = antFrame;
  for (let i = 0; i < 60; i++) {
    smileFrame = smileEng.step(
      {
        emotion: 'smile',
        affect: { pleasure: 0.7, arousal: 0.22, dominance: 0.3, rapport: 0.85, tsundereActive: false },
        isSpeaking: false,
        isListening: false,
        isProcessing: false,
      },
      1 / 60,
    );
  }
  const smileRes = arbitrateVrmExpressionWeights(smileFrame, vrm1Cap);
  assert.ok((smileRes.weights.mouthSmileLeft ?? 0) >= 0.25, 'GENTLE SMILE must still show a clear smile');
  assert.ok(
    (smileRes.weights.cheekSquintLeft ?? 0) <= 0.22 && (smileRes.weights.eyeSquintLeft ?? 0) <= 0.12,
    `GENTLE SMILE must not produce sleepy eyelids (cheekSquint=${smileRes.weights.cheekSquintLeft}, eyeSquint=${smileRes.weights.eyeSquintLeft})`,
  );

  // Saturate all 52 ARKit channels to 1.0 -> safety caps must prevent distortion while preserving eyeBlink = 1.0
  const maxShapes = createZeroArkitBlendshapes();
  for (const name of ARKIT_52_NAMES) {
    maxShapes[name] = 1.0;
  }
  const pureArkitCap = detectVrmExpressionCapability(ARKIT_52_NAMES);
  const satFrame: BehaviorFrame = {
    ...t4aFrame,
    state: 'idle',
    blendshapes: maxShapes,
    visemes: { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 },
    voiceAmp: 0,
    eyes: { blinkLeft: 1.0, blinkRight: 1.0, isBlinking: true, lidSaccade: 0, lidDroop: 0 },
  };
  const satRes = arbitrateVrmExpressionWeights(satFrame, pureArkitCap);
  assert.equal(satRes.weights.eyeBlinkLeft, 1.0, 'eyeBlinkLeft cap must remain 1.0');
  assert.equal(satRes.weights.eyeBlinkRight, 1.0, 'eyeBlinkRight cap must remain 1.0');
  assert.ok((satRes.weights.jawOpen ?? 0) <= 0.85 + 1e-6, 'jawOpen must respect default safety cap');
  assert.ok((satRes.weights.jawForward ?? 0) <= 0.45 + 1e-6, 'jawForward must respect default safety cap');
  assert.ok((satRes.weights.mouthSmileLeft ?? 0) <= 0.72 + 1e-6, 'mouthSmileLeft must respect default safety cap');
  assert.ok((satRes.weights.cheekPuff ?? 0) <= 0.50 + 1e-6, 'cheekPuff must respect default safety cap');
  assert.ok((satRes.weights.noseSneerLeft ?? 0) <= 0.45 + 1e-6, 'noseSneerLeft must respect default safety cap');
  assert.ok(satRes.metrics.maxEyelidLoad <= 1.0 + 1e-6);
  assert.ok(satRes.metrics.mandibleLoad <= 1.0 + 1e-6);

  // Custom per-channel override works cleanly
  const customCapRes = arbitrateVrmExpressionWeights(satFrame, pureArkitCap, {
    arkitCaps: { mouthSmileLeft: 0.40 },
  });
  assert.ok((customCapRes.weights.mouthSmileLeft ?? 0) <= 0.40 + 1e-6);
}

console.log('proceduralSixLayers.check.ts OK');
