import assert from 'node:assert/strict';
import {
  classifyVrmBoneRegion,
  classifyVrmaClipSlot,
  computeVrmaBoneBlendWeight,
  inferVrmaRegionMask,
  resolveDesiredVrmaState,
  VRMA_DEFAULT_CROSSFADE_SEC,
  VrmaStateMachine,
  type VrmaClipDescriptor,
} from './vrmaStateMachine.ts';

// 1. Slot classification by filename & explicit tag
assert.equal(classifyVrmaClipSlot('idle_weight_shift_01.vrma'), 'idle');
assert.equal(classifyVrmaClipSlot('standing_breathe_loop.vrma'), 'idle');
assert.equal(classifyVrmaClipSlot('listening_nod.vrma'), 'listening');
assert.equal(classifyVrmaClipSlot('thinking_ponder.vrma'), 'thinking');
assert.equal(classifyVrmaClipSlot('speaking_gesture.vrma'), 'speaking');
assert.equal(classifyVrmaClipSlot('happy_smile_loop.vrma'), 'happy');
assert.equal(classifyVrmaClipSlot('tsundere_pout.vrma'), 'tsundere');
assert.equal(classifyVrmaClipSlot('crossed_arms_stand.vrma'), 'crossed_arms');
assert.equal(classifyVrmaClipSlot('VRMA_03_PeacePose.vrma'), null, 'One-shot pose must not hijack idle pool');
assert.equal(classifyVrmaClipSlot('Idle_Stretch.vrma'), null, 'Stretch one-shot must not hijack idle pool');
assert.equal(classifyVrmaClipSlot('Standing_Greeting.vrma'), null, 'Greeting one-shot must not hijack idle pool');
assert.equal(classifyVrmaClipSlot('custom_clip.vrma', 'speaking'), 'speaking', 'Explicit tag takes precedence');

// 2. Desired state resolution (BODY POSTURE + activity + emotion/PAD)
assert.equal(
  resolveDesiredVrmaState({ activityState: 'speaking', pose: 'crossed_arms', emotion: 'happy' }),
  'crossed_arms',
  'Explicit BODY POSTURE crossed_arms must take priority',
);
assert.equal(
  resolveDesiredVrmaState({ activityState: 'speaking', pose: 'default', emotion: 'neutral' }),
  'speaking',
);
assert.equal(
  resolveDesiredVrmaState({ activityState: 'thinking', pose: 'default', emotion: 'neutral' }),
  'thinking',
);
assert.equal(
  resolveDesiredVrmaState({ activityState: 'listening', pose: 'default', emotion: 'neutral' }),
  'listening',
);
assert.equal(
  resolveDesiredVrmaState({
    activityState: 'idle',
    pose: 'default',
    emotion: 'neutral',
    affect: { pleasure: 0, arousal: 0.2, dominance: 0.2, rapport: 0.5, tsundereActive: true },
  }),
  'tsundere',
);
assert.equal(
  resolveDesiredVrmaState({ activityState: 'idle', pose: 'default', emotion: 'smile' }),
  'happy',
);

// 3. Zero clips loaded -> transparent procedural fallback
{
  const sm = new VrmaStateMachine({ seed: 42 });
  sm.setClips([]);
  const step = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 1 / 60);
  assert.equal(step.mode, 'procedural_fallback');
  assert.equal(step.clip, null);
  assert.ok(step.crossfadeSec >= 0.4 && step.crossfadeSec <= 0.5);
  assert.equal(step.crossfadeSec, VRMA_DEFAULT_CROSSFADE_SEC);
}

// 4. Idle pool rotation (3 loops) without consecutive repeats + hierarchical fallback
{
  const clips: VrmaClipDescriptor[] = [
    { id: 'idle_1', displayName: 'idle_weight_left.vrma', url: '/a' },
    { id: 'idle_2', displayName: 'idle_weight_right.vrma', url: '/b' },
    { id: 'idle_3', displayName: 'idle_arms_relaxed.vrma', url: '/c' },
    { id: 'speak_1', displayName: 'speaking_gentle.vrma', url: '/d' },
  ];
  const sm = new VrmaStateMachine({
    seed: 1048596,
    idleRotateMinSec: 5.0,
    idleRotateMaxSec: 6.0,
  });
  sm.setClips(clips);

  const counts = sm.getPoolCounts();
  assert.equal(counts.idle, 3);
  assert.equal(counts.speaking, 1);
  assert.equal(counts.listening, 0);

  const seenOrder: string[] = [];
  let prevId: string | null = null;
  for (let i = 0; i < 180; i++) {
    const out = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.2);
    assert.equal(out.mode, 'vrma');
    assert.equal(out.resolvedState, 'idle');
    assert.ok(out.clip !== null);
    if (out.clip.id !== prevId) {
      if (prevId !== null) {
        assert.notEqual(out.clip.id, prevId, 'Idle pool must not repeat the exact same clip consecutively');
      }
      seenOrder.push(out.clip.id);
      prevId = out.clip.id;
    }
  }
  assert.ok(seenOrder.length >= 4, `Expected multiple idle pool rotations over 36s, got ${seenOrder.length}`);
  assert.ok(new Set(seenOrder).size >= 2, 'Idle pool must alternate across multiple clips');

  // Hierarchical fallback: listening (no dedicated clip) inherits idle .vrma pool
  const listenStep = sm.step({ activityState: 'listening', pose: 'default', emotion: 'neutral' }, 0.05);
  assert.equal(listenStep.mode, 'vrma');
  assert.equal(listenStep.desiredState, 'listening');
  assert.equal(listenStep.resolvedState, 'idle');
  assert.ok(listenStep.clip && listenStep.clip.id.startsWith('idle_'));

  // Active speaking transitions immediately to dedicated speaking clip with 0.45s crossfade
  const speakStep = sm.step({ activityState: 'speaking', pose: 'default', emotion: 'neutral' }, 0.05);
  assert.equal(speakStep.mode, 'vrma');
  assert.equal(speakStep.resolvedState, 'speaking');
  assert.equal(speakStep.clip?.id, 'speak_1');
  assert.equal(speakStep.changed, true);
  assert.equal(speakStep.crossfadeSec, 0.45);

  // Explicit crossed_arms without dedicated .vrma falls back cleanly to procedural_fallback
  const crossedStep = sm.step({ activityState: 'idle', pose: 'crossed_arms', emotion: 'stern' }, 0.05);
  assert.equal(crossedStep.mode, 'procedural_fallback');
  assert.equal(crossedStep.resolvedState, 'crossed_arms');
  assert.equal(crossedStep.clip, null);
  assert.equal(crossedStep.changed, true);

  // Returning to idle restores .vrma cleanly
  const backIdle = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.05);
  assert.equal(backIdle.mode, 'vrma');
  assert.equal(backIdle.resolvedState, 'idle');
  assert.ok(backIdle.clip !== null);
}

// 5. Manual pinnedClipId override takes precedence even for one-shot poses
{
  const clips: VrmaClipDescriptor[] = [
    { id: 'idle_1', displayName: 'idle_stand.vrma', url: '/a' },
    { id: 'peace_1', displayName: 'VRMA_03_PeacePose.vrma', url: '/p' },
  ];
  const sm = new VrmaStateMachine();
  sm.setClips(clips);
  const pinned = sm.step(
    { activityState: 'speaking', pose: 'default', emotion: 'neutral', pinnedClipId: 'peace_1' },
    0.05,
  );
  assert.equal(pinned.mode, 'pinned_vrma');
  assert.equal(pinned.clip?.id, 'peace_1');

  // autoEnabled: false (user chose Procedural Idle) must never play unselected .vrma clips
  const procOnly = sm.step(
    { activityState: 'idle', pose: 'default', emotion: 'neutral', pinnedClipId: null, autoEnabled: false },
    0.05,
  );
  assert.equal(procOnly.mode, 'procedural_fallback');
  assert.equal(procOnly.clip, null);
}

// 6. Masked .vrma layers (lowerBody loop preserves IK arms/torso; oneShot takes & releases arms smoothly)
{
  assert.equal(classifyVrmBoneRegion('hips'), 'lowerBody');
  assert.equal(classifyVrmBoneRegion('leftUpperLeg'), 'lowerBody');
  assert.equal(classifyVrmBoneRegion('chest'), 'torso');
  assert.equal(classifyVrmBoneRegion('leftUpperArm'), 'leftArm');
  assert.equal(classifyVrmBoneRegion('rightLowerArm'), 'rightArm');
  assert.equal(classifyVrmBoneRegion('leftIndexIntermediate'), 'hands');

  assert.deepEqual(inferVrmaRegionMask('idle_lower_body_loop.vrma'), ['lowerBody']);
  assert.deepEqual(inferVrmaRegionMask('wave_greeting.vrma', true), ['oneShot']);

  const clips: VrmaClipDescriptor[] = [
    { id: 'lb_1', displayName: 'idle_lower_body_sway.vrma', url: '/lb' },
    { id: 'wave_1', displayName: 'wave_greeting.vrma', url: '/w' },
  ];
  const sm = new VrmaStateMachine({ crossfadeSec: 0.4 });
  sm.setClips(clips);

  const lbStep = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.05);
  assert.equal(lbStep.mode, 'vrma');
  assert.equal(lbStep.regionWeights.lowerBody, 1);
  assert.equal(lbStep.regionWeights.torso, 0);
  assert.equal(lbStep.regionWeights.leftArm, 0);
  assert.equal(lbStep.regionWeights.rightArm, 0);
  assert.equal(lbStep.regionWeights.hands, 0);
  assert.equal(computeVrmaBoneBlendWeight('rightUpperArm', lbStep.regionWeights), 0);
  assert.equal(computeVrmaBoneBlendWeight('hips', lbStep.regionWeights), 1);

  assert.equal(sm.triggerOneShot('wave_1', 1.6), true);
  const startOs = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.1);
  assert.equal(startOs.oneShotActive, true);
  assert.equal(startOs.clip?.id, 'wave_1');
  assert.ok(startOs.regionWeights.rightArm > 0 && startOs.regionWeights.rightArm < 1, 'One-shot must ramp in smoothly');

  let midOs = startOs;
  for (let i = 0; i < 7; i++) {
    midOs = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.1);
  }
  assert.equal(midOs.oneShotActive, true);
  assert.equal(midOs.regionWeights.rightArm, 1);
  assert.equal(midOs.regionWeights.leftArm, 1);

  let tailOs = midOs;
  for (let i = 0; i < 6; i++) {
    tailOs = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.1);
  }
  assert.equal(tailOs.oneShotActive, true);
  assert.ok(tailOs.regionWeights.rightArm > 0 && tailOs.regionWeights.rightArm < 1, 'One-shot must ramp out smoothly');

  let afterOs = tailOs;
  for (let i = 0; i < 3; i++) {
    afterOs = sm.step({ activityState: 'idle', pose: 'default', emotion: 'neutral' }, 0.1);
  }
  assert.equal(afterOs.oneShotActive, false);
  assert.equal(afterOs.clip?.id, 'lb_1');
  assert.equal(afterOs.regionWeights.rightArm, 0, 'After one-shot ends, arms must return cleanly to IK');
}

console.log('vrmaStateMachine.check.ts OK');
