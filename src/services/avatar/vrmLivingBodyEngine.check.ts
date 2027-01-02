import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import type { VRM } from '@pixiv/three-vrm';
import { AvatarBehaviorEngine } from './avatarBehaviorEngine.ts';
import {
  LIVING_BODY_DYNAMICS_PRESETS,
  SecondOrderDynamics,
  SecondOrderVec3,
} from './secondOrderDynamics.ts';
import { SpringBoneStabilizer, SPRING_MAX_SUBSTEPS, SPRING_TARGET_STEP_SEC } from './springBoneStabilizer.ts';
import type { QuatXYZW } from './openAniRetargeter.ts';
import { arbitrateVrmExpressionWeights, detectVrmExpressionCapability } from './vrmExpressionMapper.ts';
import { buildAutoRigMetricsFromProfile, isOutsideBodyCapsules } from './vrmAutoRigMetrics.ts';
import { PROCEDURAL_VRM_BONE_NAMES } from './vrmBodyStances.ts';
import { VrmLivingBodyEngine, type MotionProfileLevel } from './vrmLivingBodyEngine.ts';
import { ARKIT_52_NAMES, createZeroVisemes } from './types.ts';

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

// 1. Warm-start snapToMetrics prevents (0,0,0) leap or stale slim coords on avatar swap
{
  const engine = new VrmLivingBodyEngine(42);
  const fSlim = engine.snapToMetrics(slim, { metaVersion: '1', activityState: 'idle' });
  const slimWristX = fSlim.stance.leftWristPos.x;
  const fBulky = engine.snapToMetrics(bulky, { metaVersion: '1', activityState: 'idle' });
  assert.ok(
    fBulky.stance.leftWristPos.x > slimWristX + 0.08,
    'Bulky swap must warm-start immediately to bulky proportions without lag',
  );
  assert.equal(fBulky.beatActive, false);
  for (const name of PROCEDURAL_VRM_BONE_NAMES) {
    assertUnitFiniteQuat(fBulky.stance.boneQuaternions[name], `snap:${name}`);
  }
}

// 2. Prosody-driven beat gestures: silent flat rest, onset trigger, asymmetry, debounce, >300ms pause relax
{
  const engine = new VrmLivingBodyEngine(1048596);
  engine.snapToMetrics(bulky, { metaVersion: '1', activityState: 'idle' });

  // Silent frames -> zero beat triggers and zero sinusoidal drift
  const restStart = { ...engine.step({ metrics: bulky, activityState: 'idle', voiceAmp: 0 }, 1 / 60).stance.rightWristPos };
  let sawBeatIdle = false;
  for (let i = 0; i < 60; i++) {
    const f = engine.step({ metrics: bulky, activityState: 'idle', voiceAmp: 0 }, 1 / 60);
    if (f.beatActive) sawBeatIdle = true;
    const drift = Math.hypot(
      f.stance.rightWristPos.x - restStart.x,
      f.stance.rightWristPos.y - restStart.y,
      f.stance.rightWristPos.z - restStart.z,
    );
    assert.ok(drift < 0.008, `Silent idle must stay calm (drift=${drift.toFixed(4)} m)`);
  }
  assert.equal(sawBeatIdle, false);

  // Switch to speaking & settle into speaking base
  for (let i = 0; i < 90; i++) {
    engine.step(
      {
        metrics: bulky,
        activityState: 'speaking',
        speechFrame: { timeSec: i / 60, mouth: 'closed', amplitude: 0.04, visemes: createZeroVisemes(), source: 'formant' },
      },
      1 / 60,
    );
  }
  const baseFrame = engine.step(
    {
      metrics: bulky,
      activityState: 'speaking',
      speechFrame: { timeSec: 1.5, mouth: 'closed', amplitude: 0.04, visemes: createZeroVisemes(), source: 'formant' },
    },
    1 / 60,
  );
  const baseLeft = { ...baseFrame.stance.leftWristPos };
  const baseRight = { ...baseFrame.stance.rightWristPos };

  // Syllabic onset spike -> triggers asymmetric beat impulse
  let triggered = false;
  let domMaxDisp = 0;
  let supMaxDisp = 0;
  let beatSide: 'left' | 'right' = 'right';
  for (let i = 0; i < 50; i++) {
    const amp = i < 18 ? 0.78 : 0.32;
    const f = engine.step(
      {
        metrics: bulky,
        activityState: 'speaking',
        speechFrame: {
          timeSec: 1.6 + i / 60,
          mouth: 'open',
          amplitude: amp,
          visemes: { aa: 0.55, ih: 0.1, ou: 0, ee: 0, oh: 0.25 },
          source: 'formant',
        },
      },
      1 / 60,
    );
    if (f.beatActive && !triggered) {
      triggered = true;
      beatSide = f.beatDominantSide;
    }
    const lDisp = Math.hypot(
      f.stance.leftWristPos.x - baseLeft.x,
      f.stance.leftWristPos.y - baseLeft.y,
      f.stance.leftWristPos.z - baseLeft.z,
    );
    const rDisp = Math.hypot(
      f.stance.rightWristPos.x - baseRight.x,
      f.stance.rightWristPos.y - baseRight.y,
      f.stance.rightWristPos.z - baseRight.z,
    );
    const domD = beatSide === 'left' ? lDisp : rDisp;
    const supD = beatSide === 'left' ? rDisp : lDisp;
    if (domD > domMaxDisp) domMaxDisp = domD;
    if (supD > supMaxDisp) supMaxDisp = supD;

    // Post-dynamics anti-clipping invariant on EVERY frame
    assert.ok(isOutsideBodyCapsules(f.stance.leftWristPos, bulky, 0, 1e-4), `Beat frame ${i}: leftWrist clipped`);
    assert.ok(isOutsideBodyCapsules(f.stance.rightWristPos, bulky, 0, 1e-4), `Beat frame ${i}: rightWrist clipped`);
    assert.ok(isOutsideBodyCapsules(f.stance.leftElbowPos, bulky, 0, 1e-4), `Beat frame ${i}: leftElbow clipped`);
    assert.ok(isOutsideBodyCapsules(f.stance.rightElbowPos, bulky, 0, 1e-4), `Beat frame ${i}: rightElbow clipped`);
  }
  assert.equal(triggered, true, 'Syllabic energy onset must trigger a beat gesture');
  assert.ok(domMaxDisp > 0.04, `Dominant hand must animate noticeably (got ${domMaxDisp.toFixed(4)} m)`);
  assert.ok(domMaxDisp > supMaxDisp * 1.4, `Beat must be asymmetric (dom=${domMaxDisp.toFixed(3)}, sup=${supMaxDisp.toFixed(3)})`);

  // Speech pause > 300 ms -> isPausedRelaxing=true & envelope decays toward 0
  let relaxedFrame = baseFrame;
  for (let i = 0; i < 40; i++) {
    relaxedFrame = engine.step(
      {
        metrics: bulky,
        activityState: 'speaking',
        speechFrame: { timeSec: 3.0 + i / 60, mouth: 'closed', amplitude: 0.01, visemes: createZeroVisemes(), source: 'formant' },
      },
      1 / 60,
    );
  }
  assert.equal(relaxedFrame.isPausedRelaxing, true);
  assert.ok(relaxedFrame.pauseDurationSec > 0.3);
  assert.ok(relaxedFrame.beatEnvelope < 0.08, `Expected relaxed beatEnvelope, got ${relaxedFrame.beatEnvelope}`);
}

// 3. Macro-stance switching (10-22 s organic rotation) + rigid debounce against flicker
{
  const engine = new VrmLivingBodyEngine(2027);
  engine.snapToMetrics(slim, { metaVersion: '1', activityState: 'idle' });
  const transitions: Array<{ t: number; id: string; mir: boolean }> = [];
  let prevKey = '';
  for (let i = 0; i < 48 * 20; i++) {
    const t = (i + 1) * 0.05;
    const f = engine.step({ metrics: slim, activityState: 'idle' }, 0.05);
    const key = `${f.activeStanceId}:${f.stanceMirrored}`;
    if (key !== prevKey) {
      transitions.push({ t, id: f.activeStanceId, mir: f.stanceMirrored });
      prevKey = key;
    }
    assert.ok(isOutsideBodyCapsules(f.stance.leftWristPos, slim, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f.stance.rightWristPos, slim, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f.stance.leftElbowPos, slim, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f.stance.rightElbowPos, slim, 0, 1e-4));
  }
  assert.ok(transitions.length >= 3, `Expected >= 3 idle stances over 48 s, got ${transitions.length}`);
  for (let i = 2; i < transitions.length; i++) {
    const dt = transitions[i].t - transitions[i - 1].t;
    assert.ok(dt >= 9.5, `Stance dwell too short (${dt.toFixed(2)} s)`);
  }

  // Flicker debounce: alternating idle <-> listening every 0.15 s must NOT change stance
  const startStance = transitions[transitions.length - 1].id;
  for (let i = 0; i < 30; i++) {
    const state = Math.floor(i / 3) % 2 === 0 ? 'listening' : 'idle';
    const f = engine.step({ metrics: slim, activityState: state }, 0.05);
    assert.equal(f.activeStanceId, startStance, 'Rigid debounce must reject rapid state flicker');
  }

  // Explicit pose crossed_arms switches cleanly after urgent debounce
  let crossed = false;
  for (let i = 0; i < 12; i++) {
    const f = engine.step({ metrics: slim, activityState: 'idle', pose: 'crossed_arms' }, 0.05);
    if (f.activeStanceId === 'crossed_arms') crossed = true;
  }
  assert.equal(crossed, true);
}

// 4. Hierarchical SecondOrderDynamics propagation speed (head > armTarget > torso > wrist)
{
  const head = new SecondOrderDynamics(LIVING_BODY_DYNAMICS_PRESETS.head.f, LIVING_BODY_DYNAMICS_PRESETS.head.z, LIVING_BODY_DYNAMICS_PRESETS.head.r, 0);
  const arm = new SecondOrderDynamics(LIVING_BODY_DYNAMICS_PRESETS.armTarget.f, LIVING_BODY_DYNAMICS_PRESETS.armTarget.z, LIVING_BODY_DYNAMICS_PRESETS.armTarget.r, 0);
  const torso = new SecondOrderDynamics(LIVING_BODY_DYNAMICS_PRESETS.torso.f, LIVING_BODY_DYNAMICS_PRESETS.torso.z, LIVING_BODY_DYNAMICS_PRESETS.torso.r, 0);
  const wrist = new SecondOrderDynamics(LIVING_BODY_DYNAMICS_PRESETS.wrist.f, LIVING_BODY_DYNAMICS_PRESETS.wrist.z, LIVING_BODY_DYNAMICS_PRESETS.wrist.r, 0);

  let h90 = -1;
  let a90 = -1;
  let t90 = -1;
  let w90 = -1;
  let vh3 = 0;
  let va3 = 0;
  let vt3 = 0;
  let vw3 = 0;
  for (let i = 1; i <= 120; i++) {
    const vh = head.step(1 / 60, 1);
    const va = arm.step(1 / 60, 1);
    const vt = torso.step(1 / 60, 1);
    const vw = wrist.step(1 / 60, 1);
    if (i === 3) {
      vh3 = vh;
      va3 = va;
      vt3 = vt;
      vw3 = vw;
    }
    if (h90 < 0 && vh >= 0.9) h90 = i;
    if (a90 < 0 && va >= 0.9) a90 = i;
    if (t90 < 0 && vt >= 0.9) t90 = i;
    if (w90 < 0 && vw >= 0.9) w90 = i;
  }
  assert.ok(h90 > 0 && h90 < a90 && a90 < t90 && t90 <= w90, `Expected head(${h90}) < arm(${a90}) < torso(${t90}) <= wrist(${w90})`);
  assert.ok(vw3 < vt3 && vt3 < va3 && va3 < vh3, `Expected onset lag wrist(${vw3.toFixed(3)}) < torso(${vt3.toFixed(3)}) < arm(${va3.toFixed(3)}) < head(${vh3.toFixed(3)})`);
}

// 5. Alt-Tab dt spike resilience (5 s, 50 s, NaN) + backchannel nod + thinking gaze + faceOnly & VRM 0/1 parity
{
  const e1 = new VrmLivingBodyEngine(777);
  const e0 = new VrmLivingBodyEngine(777);
  e1.snapToMetrics(bulky, { metaVersion: '1', activityState: 'idle' });
  e0.snapToMetrics(bulky, { metaVersion: '0', activityState: 'idle' });

  for (const rawDt of [5.0, 50.0, Number.NaN, -1.0]) {
    const f1 = e1.step({ metrics: bulky, metaVersion: '1', activityState: 'speaking', voiceAmp: 0.9 }, rawDt);
    for (const name of PROCEDURAL_VRM_BONE_NAMES) {
      assertUnitFiniteQuat(f1.stance.boneQuaternions[name], `dt=${rawDt}:${name}`);
    }
    assert.ok(isOutsideBodyCapsules(f1.stance.leftWristPos, bulky, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f1.stance.rightWristPos, bulky, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f1.stance.leftElbowPos, bulky, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f1.stance.rightElbowPos, bulky, 0, 1e-4));
  }

  // faceOnly overlay must NEVER mutate body bones
  const baseBody = e1.step({ metrics: bulky, metaVersion: '1', activityState: 'idle' }, 1 / 60);
  const baseHipCopy = [...baseBody.stance.boneQuaternions.hips];
  const baseArmCopy = [...baseBody.stance.boneQuaternions.rightUpperArm];
  const faceOnlyRes = e1.step(
    {
      metrics: bulky,
      metaVersion: '1',
      activityState: 'idle',
      neuralOverlay: {
        faceOnly: true,
        blendWeight: 1.0,
        boneQuaternions: { rightUpperArm: [0.7, 0, 0, 0.7] },
      },
    },
    0,
  );
  assert.deepEqual(faceOnlyRes.stance.boneQuaternions.hips, baseHipCopy);
  assert.deepEqual(faceOnlyRes.stance.boneQuaternions.rightUpperArm, baseArmCopy);

  // VRM 0.0 vs 1.0 parity (qx, qz negated; qy, qw equal)
  e1.snapToMetrics(slim, { metaVersion: '1', activityState: 'listening' });
  e0.snapToMetrics(slim, { metaVersion: '0', activityState: 'listening' });
  const r1 = e1.step({ metrics: slim, metaVersion: '1', activityState: 'listening', backchannel: { action: 'nod', nonce: 1 } }, 0.05);
  const r0 = e0.step({ metrics: slim, metaVersion: '0', activityState: 'listening', backchannel: { action: 'nod', nonce: 1 } }, 0.05);
  assert.equal(r1.backchannelNodActive, true);
  assert.ok(r1.headDelta.x > 0 && r0.headDelta.x < 0, 'Listening nod must flip pitch X sign between VRM 1.0 and 0.0');

  // Thinking gaze drift turns non-zero during thinking and settles back on idle
  let thinkGaze = 0;
  for (let i = 0; i < 40; i++) {
    const f = e1.step({ metrics: slim, metaVersion: '1', activityState: 'thinking' }, 0.05);
    thinkGaze = Math.hypot(f.thinkingGazeOffset.normX, f.thinkingGazeOffset.normY);
  }
  assert.ok(thinkGaze > 0.12, `Expected non-zero thinking gaze drift, got ${thinkGaze}`);
  for (let i = 0; i < 60; i++) {
    thinkGaze = Math.hypot(
      e1.step({ metrics: slim, metaVersion: '1', activityState: 'idle' }, 0.05).thinkingGazeOffset.normX,
      0,
    );
  }
  assert.ok(thinkGaze < 0.02, `Expected thinking gaze drift to decay on idle, got ${thinkGaze}`);
}

// 6. Real mic listening pause (userVoiceAmp) -> backchannel micro-nod
{
  const engine = new VrmLivingBodyEngine(909);
  engine.snapToMetrics(slim, { metaVersion: '1', activityState: 'listening' });
  for (let i = 0; i < 12; i++) {
    engine.step({ metrics: slim, activityState: 'listening', userVoiceAmp: 0.55 }, 1 / 60);
  }
  const afterPause = engine.step(
    { metrics: slim, activityState: 'listening', userVoiceAmp: 0.02 },
    1 / 60,
  );
  assert.equal(afterPause.backchannelNodActive, true, 'User speech pause must trigger backchannel nod');
  const pitchFollow = engine.step(
    { metrics: slim, activityState: 'listening', userVoiceAmp: 0.01 },
    0.05,
  );
  assert.ok(pitchFollow.headDelta.x > 0, 'Listening micro-nod must pitch head gently forward');
}

// 7. Gate T3: Repeated Alt-Tab dt shocks (5.0 s x 10) across VrmLivingBodyEngine + SecondOrderVec3 + SpringBoneStabilizer
{
  const engine = new VrmLivingBodyEngine(314);
  engine.snapToMetrics(bulky, { metaVersion: '1', activityState: 'speaking' });
  const vecDyn = new SecondOrderVec3(2.4, 0.86, 0.2, { x: 0, y: 1, z: 0 });
  const stabilizer = new SpringBoneStabilizer();
  let springResets = 0;
  const mockVrm = {
    humanoid: { update: () => {} },
    lookAt: { update: () => {} },
    expressionManager: { update: () => {} },
    nodeConstraintManager: { update: () => {} },
    springBoneManager: {
      joints: new Set(),
      update: () => {},
      reset: () => {
        springResets += 1;
      },
    },
    materials: [],
  } as unknown as VRM;
  stabilizer.captureBaselines(mockVrm);

  for (let i = 0; i < 10; i++) {
    const f = engine.step(
      {
        metrics: bulky,
        metaVersion: '1',
        activityState: i % 2 === 0 ? 'speaking' : 'thinking',
        voiceAmp: i % 2 === 0 ? 0.85 : 0,
      },
      5.0,
    );
    const v = vecDyn.step(5.0, { x: i * 0.2, y: 1.2, z: -0.1 });
    assert.ok(Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z));
    for (const name of PROCEDURAL_VRM_BONE_NAMES) {
      assertUnitFiniteQuat(f.stance.boneQuaternions[name], `shock${i}:${name}`);
    }
    assert.ok(isOutsideBodyCapsules(f.stance.leftWristPos, bulky, 0, 1e-4));
    assert.ok(isOutsideBodyCapsules(f.stance.rightWristPos, bulky, 0, 1e-4));
    const plan = stabilizer.stepVrmFrame(mockVrm, 5.0, i * 5.0, 0.3);
    assert.ok(plan.steps >= 1 && plan.steps <= SPRING_MAX_SUBSTEPS);
    assert.ok(plan.subDt <= SPRING_TARGET_STEP_SEC + 1e-6);
    stabilizer.handleVisibilityResume(mockVrm);
  }
  assert.equal(springResets, 10);
}

// 8. MotionProfile (low/medium/high) scales beat amplitude + stance cadence while keeping FacialArbitrator <= 1.00
{
  const measureProfile = (profile: MotionProfileLevel) => {
    const engine = new VrmLivingBodyEngine(2027);
    engine.snapToMetrics(bulky, { metaVersion: '1', activityState: 'speaking' });
    let baseX = 0;
    let baseY = 0;
    let baseZ = 0;
    for (let i = 0; i < 40; i++) {
      const f = engine.step({ metrics: bulky, activityState: 'speaking', motionProfile: profile, voiceAmp: 0.03 }, 1 / 60);
      baseX = f.stance.rightWristPos.x;
      baseY = f.stance.rightWristPos.y;
      baseZ = f.stance.rightWristPos.z;
    }
    let peakDisp = 0;
    for (let i = 0; i < 55; i++) {
      const amp = i < 20 ? 0.85 : 0.35;
      const f = engine.step(
        {
          metrics: bulky,
          activityState: 'speaking',
          motionProfile: profile,
          speechFrame: {
            timeSec: 1 + i / 60,
            mouth: 'open',
            amplitude: amp,
            visemes: { aa: 0.6, ih: 0.1, ou: 0, ee: 0, oh: 0.25 },
            source: 'formant',
          },
        },
        1 / 60,
      );
      const disp = Math.hypot(
        f.stance.rightWristPos.x - baseX,
        f.stance.rightWristPos.y - baseY,
        f.stance.rightWristPos.z - baseZ,
      );
      if (disp > peakDisp) peakDisp = disp;
    }

    const idleEngine = new VrmLivingBodyEngine(2027);
    idleEngine.snapToMetrics(slim, { metaVersion: '1', activityState: 'idle' });
    let changes = 0;
    let prev = '';
    for (let i = 0; i < 60 * 20; i++) {
      const f = idleEngine.step({ metrics: slim, activityState: 'idle', motionProfile: profile }, 0.05);
      const key = `${f.activeStanceId}:${f.stanceMirrored}`;
      if (key !== prev) {
        if (prev) changes += 1;
        prev = key;
      }
    }
    return { peakDisp, changes };
  };

  const low = measureProfile('low');
  const med = measureProfile('medium');
  const high = measureProfile('high');
  assert.ok(
    low.peakDisp < med.peakDisp && med.peakDisp < high.peakDisp,
    `Expected peak beat low(${low.peakDisp.toFixed(3)}) < med(${med.peakDisp.toFixed(3)}) < high(${high.peakDisp.toFixed(3)})`,
  );
  assert.ok(high.changes >= med.changes && med.changes >= low.changes);

  // Verify FacialArbitrator stays strictly <= 1.00 under peak expressive speaking
  const behavior = new AvatarBehaviorEngine({ seed: 42 });
  const bf = behavior.step(
    {
      emotion: 'happy',
      isSpeaking: true,
      isListening: false,
      isProcessing: false,
      affect: { pleasure: 0.9, arousal: 0.8, dominance: 0.4, rapport: 0.9, tsundereActive: false },
      speechFrame: {
        timeSec: 1.0,
        mouth: 'open',
        amplitude: 0.95,
        visemes: { aa: 0.9, ih: 0.1, ou: 0.1, ee: 0.1, oh: 0.5 },
        arkit: { jawOpen: 0.9, mouthSmileLeft: 1.0, mouthSmileRight: 1.0 },
        source: 'formant',
      },
    },
    1 / 60,
  );
  const cap = detectVrmExpressionCapability([...ARKIT_52_NAMES, 'aa', 'ih', 'ou', 'ee', 'oh', 'blinkLeft', 'blinkRight']);
  const arb = arbitrateVrmExpressionWeights(bf, cap);
  assert.ok(arb.metrics.maxEyelidLoad <= 1.0 + 1e-6);
  assert.ok(arb.metrics.mandibleLoad <= 1.0 + 1e-6);
}

// 9. Gate T1: Zero-GC buffer reuse & 60 FPS CPU budget (< 0.5 ms/frame across 1,200 active frames)
{
  const engine = new VrmLivingBodyEngine(12345);
  const f0 = engine.snapToMetrics(bulky, { metaVersion: '1', activityState: 'speaking' });
  const stanceRef = f0.stance;
  const input = {
    metrics: bulky,
    metaVersion: '1' as const,
    activityState: 'speaking' as const,
    breathSignal: 0.2,
    speechFrame: {
      timeSec: 0,
      mouth: 'open' as const,
      amplitude: 0.5,
      visemes: { aa: 0.4, ih: 0.1, ou: 0, ee: 0, oh: 0.2 },
      source: 'formant' as const,
    },
    headTargetDeg: { yawDeg: 4, pitchDeg: -2, rollDeg: 1 },
    motionProfile: 'medium' as const,
  };
  const t0 = performance.now();
  for (let i = 0; i < 1200; i++) {
    input.speechFrame.timeSec = i / 60;
    input.speechFrame.amplitude = i % 60 < 20 ? 0.8 : 0.05;
    input.breathSignal = Math.sin(i * 0.04);
    const f = engine.step(input, 1 / 60);
    assert.equal(f, f0, 'Must reuse LivingBodyFrame container (zero-GC)');
    assert.equal(f.stance, stanceRef, 'Must reuse EvaluatedBodyStance container (zero-GC)');
  }
  const avgMs = (performance.now() - t0) / 1200;
  assert.ok(avgMs < 0.5, `LivingBodyEngine 60 FPS budget exceeded: ${avgMs.toFixed(4)} ms/frame`);
  console.log(`vrmLivingBodyEngine.check.ts OK (${avgMs.toFixed(4)} ms/frame)`);
}
