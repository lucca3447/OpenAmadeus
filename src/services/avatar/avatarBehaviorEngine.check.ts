import assert from 'node:assert/strict';
import { AvatarBehaviorEngine } from './avatarBehaviorEngine.ts';
import {
  computeSaccadeDurationSec,
  EyesAliveController,
  SACCADE_MAX_DEG_LISTENING,
  SACCADE_MAX_DEG_SPEAKING,
} from './eyesAliveController.ts';
import {
  clampVisemeSum,
  enforceMandibularExclusivity,
  PAD_ARKIT_MATRIX,
  PadToArkitBlender,
} from './padToArkitBlender.ts';
import {
  gradientNoise1D,
  PostureAndIdleDirector,
  resolveTouchRapportTier,
} from './postureAndIdleDirector.ts';
import {
  classifyFormantSpeechFrame,
  createExternalMouthSpeechFrame,
  FormantSpeechDriver,
  LipSync2dSpeechDriver,
  SpeechToFaceRegistry,
} from './speechToFaceDriver.ts';
import {
  ARKIT_52_NAMES,
  createZeroArkitBlendshapes,
  type BehaviorInput,
  type SpeechToFaceDriver,
  type SpeechToFaceFrame,
  type TouchZone,
} from './types.ts';

// 1. Layer 1: PadToArkitBlender 24x4 matrix, emotion peaks, viseme clamp <= 1.0, mandibular exclusivity
assert.equal(ARKIT_52_NAMES.length, 52);
assert.equal(PAD_ARKIT_MATRIX.length, 24);

const blender = new PadToArkitBlender();
let happyFloor = createZeroArkitBlendshapes();
for (let i = 0; i < 60; i++) {
  happyFloor = blender.step(
    { pleasure: 0.9, arousal: 0.3, dominance: 0.1, rapport: 0.9, tsundereActive: false },
    'neutral',
    1.0,
    null,
    1 / 60,
  );
}
assert.ok(happyFloor.mouthSmileLeft > 0.35 && happyFloor.mouthSmileRight > 0.35);
assert.ok(happyFloor.cheekSquintLeft > 0.2);

blender.reset();
let surprisedPeak = createZeroArkitBlendshapes();
for (let i = 0; i < 45; i++) {
  surprisedPeak = blender.step(null, 'surprised', 1.0, null, 1 / 60);
}
assert.ok(surprisedPeak.eyeWideLeft > 0.6 && surprisedPeak.jawOpen > 0.3);

// Mandibular exclusivity: speech jawOpen replaces emotional jawOpen (never stacks) and viseme sum <= 1.0
const speechFrameOver: SpeechToFaceFrame = {
  timeSec: 1.0,
  mouth: 'open',
  amplitude: 0.9,
  visemes: { aa: 0.8, oh: 0.7, ee: 0.4, ih: 0.2, ou: 0.2 },
  arkit: { jawOpen: 0.68, mouthFunnel: 0.3 },
  source: 'callable_lipsync',
};
const merged = enforceMandibularExclusivity(surprisedPeak, speechFrameOver);
assert.ok(Math.abs(merged.blendshapes.jawOpen - 0.68) < 1e-6);
const visemeTotal =
  merged.visemes.aa + merged.visemes.ih + merged.visemes.ou + merged.visemes.ee + merged.visemes.oh;
assert.ok(visemeTotal <= 1.0 + 1e-6);
assert.ok(merged.visemes.aa + merged.visemes.oh <= 1.0 - 0.68 * 0.5 + 1e-6);

const clampedVis = clampVisemeSum({ aa: 0.9, ih: 0.5, ou: 0.5, ee: 0.5, oh: 0.5 }, 1.0);
const clampedSum = clampedVis.aa + clampedVis.ih + clampedVis.ou + clampedVis.ee + clampedVis.oh;
assert.ok(Math.abs(clampedSum - 1.0) < 1e-6);

// 2. Layer 2: EyesAliveController saccade formula, limits, VOR, Poisson blinks, and gaze aversion
assert.ok(Math.abs(computeSaccadeDurationSec(0) - 0.025) < 1e-6);
assert.ok(Math.abs(computeSaccadeDurationSec(20) - 0.073) < 1e-6);

const eyes = new EyesAliveController(42);
let maxSpeakYaw = 0;
for (let i = 0; i < 60 * 30; i++) {
  const out = eyes.step(
    {
      emotion: 'neutral',
      arousal: 0.4,
      tsundereActive: false,
      isSpeaking: true,
      isListening: false,
      isThinking: false,
      isToolRunning: false,
      isVisionChecking: false,
      pointerX: 1,
      pointerY: 0,
    },
    1 / 60,
  );
  maxSpeakYaw = Math.max(maxSpeakYaw, Math.abs(out.gaze.yawDeg));
}
assert.ok(maxSpeakYaw <= SACCADE_MAX_DEG_SPEAKING + 1e-6);

const eyesListen = new EyesAliveController(42);
let maxListenYaw = 0;
for (let i = 0; i < 60 * 20; i++) {
  const out = eyesListen.step(
    {
      emotion: 'neutral',
      arousal: 0,
      tsundereActive: false,
      isSpeaking: false,
      isListening: true,
      isThinking: false,
      isToolRunning: false,
      isVisionChecking: false,
      pointerX: 1,
      pointerY: 0,
    },
    1 / 60,
  );
  maxListenYaw = Math.max(maxListenYaw, Math.abs(out.gaze.yawDeg));
}
assert.ok(maxListenYaw <= SACCADE_MAX_DEG_LISTENING + 1e-6);

// Conversational gaze aversion & VOR head follow on wide shift
const eyesAvert = new EyesAliveController(77);
let thinkOut = eyesAvert.step(
  {
    emotion: 'thinking',
    arousal: 0,
    tsundereActive: false,
    isSpeaking: false,
    isListening: false,
    isThinking: true,
    isToolRunning: false,
    isVisionChecking: false,
    pointerX: 0,
    pointerY: 0,
  },
  1 / 60,
);
for (let i = 0; i < 90; i++) {
  thinkOut = eyesAvert.step(
    {
      emotion: 'thinking',
      arousal: 0,
      tsundereActive: false,
      isSpeaking: false,
      isListening: false,
      isThinking: true,
      isToolRunning: false,
      isVisionChecking: false,
      pointerX: 0,
      pointerY: 0,
    },
    1 / 60,
  );
}
assert.equal(thinkOut.gaze.isAverted, true);
assert.equal(thinkOut.gaze.aversionReason, 'thinking');
assert.ok(Math.abs(thinkOut.headGazeYawDeg) > 1.5, 'VOR head follow should engage on wide gaze aversion');

// Poisson blinking: speaking blinks more frequently than quiet rest over 120s
const restEyes = new EyesAliveController(1234);
const speakEyes = new EyesAliveController(1234);
for (let i = 0; i < 60 * 120; i++) {
  restEyes.step(
    {
      emotion: 'neutral',
      arousal: -0.5,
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
  speakEyes.step(
    {
      emotion: 'neutral',
      arousal: 0.5,
      tsundereActive: false,
      isSpeaking: true,
      isListening: false,
      isThinking: false,
      isToolRunning: false,
      isVisionChecking: false,
      pointerX: 0,
      pointerY: 0,
    },
    1 / 60,
  );
}
assert.ok(restEyes.getBlinkCount() >= 10 && restEyes.getBlinkCount() <= 55);
assert.ok(speakEyes.getBlinkCount() > restEyes.getBlinkCount());

// 3. Layer 3: Pluggable SpeechToFaceRegistry, explicit pushPcm(pcm, sampleRate, startTimeSec), fallback
const registry = new SpeechToFaceRegistry();
const pushedCalls: Array<{ len: number; sr: number; start: number }> = [];
let mockHighActive = true;
const mockHighDriver: SpeechToFaceDriver = {
  id: 'mock-callable-lipsync',
  priority: 100,
  capabilities: { mouth3Stage: true, visemes5: true, arkit52: true },
  getStatus: () => (mockHighActive ? 'ready' : 'unavailable'),
  isActive: () => mockHighActive,
  pushPcm: (pcm, sampleRate, startTimeSec) => {
    pushedCalls.push({ len: pcm.length, sr: sampleRate, start: startTimeSec });
  },
  sampleAt: (t) => ({
    timeSec: t,
    mouth: 'open',
    amplitude: 0.82,
    visemes: { aa: 0.9, oh: 0.6, ih: 0, ee: 0, ou: 0 },
    arkit: { jawOpen: 0.72, mouthFunnel: 0.2 },
    source: 'callable_lipsync',
  }),
  reset: () => {},
};
const lipsync2dAdapter = new LipSync2dSpeechDriver();
const formantDriver = new FormantSpeechDriver();
registry.register(lipsync2dAdapter);
registry.register(formantDriver);
registry.register(mockHighDriver);

const dummyPcm = new Float32Array(480);
registry.pushPcm(dummyPcm, 24000, 1.25);
assert.equal(pushedCalls.length, 1);
assert.deepEqual(pushedCalls[0], { len: 480, sr: 24000, start: 1.25 });

const highSample = registry.sampleAt(1.3);
assert.ok(highSample !== null);
assert.equal(highSample.source, 'callable_lipsync');
const highVisSum =
  highSample.visemes.aa +
  highSample.visemes.ih +
  highSample.visemes.ou +
  highSample.visemes.ee +
  highSample.visemes.oh;
assert.ok(highVisSum <= 1.0 + 1e-6);

// Fallback when high-priority driver becomes unavailable
mockHighActive = false;
const vowelBins = new Uint8Array(256);
for (let i = 10; i < 30; i++) vowelBins[i] = 190; // strong F1/F2 vowel energy
const fFrame = formantDriver.updateFromFftBins(vowelBins, 24000, 1.32);
assert.equal(fFrame.source, 'formant');
const fallbackSample = registry.sampleAt(1.35);
assert.ok(fallbackSample !== null);
assert.equal(fallbackSample.source, 'formant');
assert.ok(fallbackSample.mouth !== 'closed');

const silentBins = new Uint8Array(256);
assert.equal(classifyFormantSpeechFrame(silentBins, 24000, 2.0).source, 'silent');

// 4. Layer 4: PostureAndIdleDirector — breathing, Simplex noise, barge_in (auto + nonce), Nichijou, Rapport touch
assert.ok(Math.abs(gradientNoise1D(1.23) - gradientNoise1D(1.24)) < 0.05);
assert.equal(resolveTouchRapportTier(0.15, false), 'guarded');
assert.equal(resolveTouchRapportTier(0.5, false), 'tsundere');
assert.equal(resolveTouchRapportTier(0.85, false), 'warm');
assert.equal(resolveTouchRapportTier(0.85, true), 'tsundere');

const director = new PostureAndIdleDirector(99);
// Automatic barge_in on abrupt speaking -> listening transition
director.step(
  {
    emotion: 'neutral',
    arousal: 0.1,
    rapport: 0.5,
    tsundereActive: false,
    isSpeaking: true,
    isListening: false,
    isProcessing: false,
    isThinking: false,
    isToolRunning: false,
    voiceAmp: 0.6,
  },
  1 / 60,
);
const bargeAuto = director.step(
  {
    emotion: 'neutral',
    arousal: 0.1,
    rapport: 0.5,
    tsundereActive: false,
    isSpeaking: false,
    isListening: true,
    isProcessing: false,
    isThinking: false,
    isToolRunning: false,
    voiceAmp: 0,
  },
  1 / 60,
);
assert.equal(bargeAuto.state, 'barge_in');

// Explicit bargeInNonce trigger
director.reset();
director.step(
  {
    emotion: 'neutral',
    arousal: 0,
    rapport: 0.5,
    tsundereActive: false,
    isSpeaking: false,
    isListening: false,
    isProcessing: false,
    isThinking: false,
    isToolRunning: false,
    voiceAmp: 0,
    bargeInNonce: 1,
  },
  1 / 60,
);
const bargeNonce = director.step(
  {
    emotion: 'neutral',
    arousal: 0,
    rapport: 0.5,
    tsundereActive: false,
    isSpeaking: false,
    isListening: false,
    isProcessing: false,
    isThinking: false,
    isToolRunning: false,
    voiceAmp: 0,
    bargeInNonce: 2,
  },
  1 / 60,
);
assert.equal(bargeNonce.state, 'barge_in');

// Nichijou activates after > 12s idle and cancels immediately on activity
director.reset();
let idleOut = director.step(
  {
    emotion: 'neutral',
    arousal: 0,
    rapport: 0.5,
    tsundereActive: false,
    isSpeaking: false,
    isListening: false,
    isProcessing: false,
    isThinking: false,
    isToolRunning: false,
    voiceAmp: 0,
  },
  0.05,
);
for (let i = 0; i < 260; i++) {
  idleOut = director.step(
    {
      emotion: 'neutral',
      arousal: 0,
      rapport: 0.5,
      tsundereActive: false,
      isSpeaking: false,
      isListening: false,
      isProcessing: false,
      isThinking: false,
      isToolRunning: false,
      voiceAmp: 0,
    },
    0.05,
  );
}
assert.ok(idleOut.posture.idleAction !== null, 'Nichijou should activate after 12s idle');
const cancelledIdle = director.step(
  {
    emotion: 'neutral',
    arousal: 0,
    rapport: 0.5,
    tsundereActive: false,
    isSpeaking: false,
    isListening: true,
    isProcessing: false,
    isThinking: false,
    isToolRunning: false,
    voiceAmp: 0,
  },
  0.016,
);
assert.equal(cancelledIdle.posture.idleAction, null);

// All 7 TouchZones + cooldown anti-spam
const allZones: TouchZone[] = ['head', 'hair', 'face', 'cheek', 'shoulder', 'body', 'hand'];
for (const zone of allZones) {
  director.reset();
  assert.equal(director.triggerTouch(zone, 0.85, false), true);
  assert.equal(director.triggerTouch(zone, 0.85, false), false, 'Cooldown must suppress immediate repeat');
  const tOut = director.step(
    {
      emotion: 'neutral',
      arousal: 0,
      rapport: 0.85,
      tsundereActive: false,
      isSpeaking: false,
      isListening: false,
      isProcessing: false,
      isThinking: false,
      isToolRunning: false,
      voiceAmp: 0,
    },
    0.05,
  );
  assert.ok(tOut.touchReaction !== null);
  assert.equal(tOut.touchReaction.zone, zone);
  assert.equal(tOut.touchReaction.tier, 'warm');
}

// 5. Integrated AvatarBehaviorEngine: determinism, dt <= 0.05s clamp, 600-frame 60 FPS stability
const engineA = new AvatarBehaviorEngine({ seed: 2026 });
const engineB = new AvatarBehaviorEngine({ seed: 2026 });

const baseInput: BehaviorInput = {
  affect: { pleasure: 0.4, arousal: 0.25, dominance: 0.1, rapport: 0.6, tsundereActive: false },
  emotion: 'happy',
  isSpeaking: true,
  isListening: false,
  isProcessing: false,
  speechFrame: createExternalMouthSpeechFrame('open', 0.75, 0.1),
};

const resumeA = engineA.step(baseInput, 15.0); // simulates document.hidden resume
const resumeB = engineB.step(baseInput, 15.0);
assert.ok(Math.abs(resumeA.timeSec - 0.05) < 1e-6);
assert.deepEqual(resumeA, resumeB);

for (let frameIdx = 0; frameIdx < 600; frameIdx++) {
  const phase = frameIdx % 200;
  const f = engineA.step(
    {
      affect: {
        pleasure: Math.sin(frameIdx * 0.02) * 0.7,
        arousal: Math.cos(frameIdx * 0.015) * 0.5,
        dominance: 0.1,
        rapport: 0.65,
        tsundereActive: phase >= 120 && phase < 150,
      },
      emotion: phase < 60 ? 'speaking'.length > 0 ? 'happy' : 'neutral' : phase < 120 ? 'thinking' : 'blushing',
      isSpeaking: phase < 60,
      isListening: phase >= 150,
      isProcessing: phase >= 60 && phase < 120,
      isThinking: phase >= 60 && phase < 100,
      isToolRunning: phase >= 100 && phase < 120,
      isVisionChecking: phase >= 180,
      speechFrame: phase < 60 ? createExternalMouthSpeechFrame('open', 0.8, frameIdx / 60) : null,
      pointerX: Math.sin(frameIdx * 0.03),
      pointerY: Math.cos(frameIdx * 0.02) * 0.5,
    },
    1 / 60,
  );
  for (const key of ARKIT_52_NAMES) {
    const val = f.blendshapes[key];
    assert.ok(Number.isFinite(val) && val >= 0 && val <= 1, `Invalid blendshape ${key}=${val}`);
  }
  const vSum = f.visemes.aa + f.visemes.ih + f.visemes.ou + f.visemes.ee + f.visemes.oh;
  assert.ok(Number.isFinite(vSum) && vSum <= 1.0 + 1e-6, `Viseme sum exceeded 1.0: ${vSum}`);
  assert.ok(Number.isFinite(f.head.yawDeg) && Number.isFinite(f.head.pitchDeg) && Number.isFinite(f.head.rollDeg));
}

// 6. Canal B 1-2 Hz ExternalGazeTarget blending at 60 FPS (600 frames CPU budget & determinism)
{
  const gazeEngine = new AvatarBehaviorEngine({ seed: 2026085 });
  const t0 = performance.now();
  let lastNormX = 0;
  for (let i = 0; i < 600; i++) {
    const ext = { x: i < 300 ? 0.85 : -0.85, y: 0.25, confidence: 0.9 };
    const f = gazeEngine.step(
      {
        emotion: 'neutral',
        isSpeaking: false,
        isListening: true,
        isProcessing: false,
        pointerX: 0,
        pointerY: 0,
        gazeTarget: ext,
      },
      1 / 60,
    );
    assert.ok(Number.isFinite(f.gaze.normX) && Math.abs(f.gaze.normX) <= 1.0001);
    assert.ok(Number.isFinite(f.gaze.normY) && Math.abs(f.gaze.normY) <= 1.0001);
    lastNormX = f.gaze.normX;
  }
  const elapsedMs = performance.now() - t0;
  assert.ok(elapsedMs < 150, `600 frames at 60 FPS exceeded CPU budget: ${elapsedMs.toFixed(2)} ms`);
  assert.ok(lastNormX < 0, `Expected gaze to follow negative x target, got ${lastNormX}`);
}

// 7. Voice-duplex 60 FPS visual backchannels: nod (complete=false) & anticipate (120-180ms pre-articulation)
{
  const baseEngine = new AvatarBehaviorEngine({ seed: 2026090 });
  const bcEngine = new AvatarBehaviorEngine({ seed: 2026090 });

  let maxNodPitchDelta = 0;
  for (let i = 0; i < 30; i++) {
    const baseFrame = baseEngine.step(
      { emotion: 'neutral', isSpeaking: false, isListening: true, isProcessing: false },
      1 / 60,
    );
    const bcFrame = bcEngine.step(
      {
        emotion: 'neutral',
        isSpeaking: false,
        isListening: true,
        isProcessing: false,
        backchannel: { action: 'nod', nonce: 1, intensity: 0.85, durationMs: 420 },
      },
      1 / 60,
    );
    maxNodPitchDelta = Math.max(maxNodPitchDelta, bcFrame.head.pitchDeg - baseFrame.head.pitchDeg);
  }
  assert.ok(maxNodPitchDelta > 2.0, `Expected positive pitch nod deflection, got ${maxNodPitchDelta}`);

  // Anticipate (clamped 120-180ms) opens jaw lightly before speech starts, then decays cleanly
  let maxAnticipateJaw = 0;
  let sawAnticipateActive = false;
  for (let i = 0; i < 15; i++) {
    const f = bcEngine.step(
      {
        emotion: 'neutral',
        isSpeaking: false,
        isListening: false,
        isProcessing: true,
        backchannel: { action: 'anticipate', nonce: 2, intensity: 0.9, durationMs: 150 },
      },
      1 / 60,
    );
    if (f.posture.backchannelAction === 'anticipate') sawAnticipateActive = true;
    maxAnticipateJaw = Math.max(maxAnticipateJaw, f.blendshapes.jawOpen);
  }
  assert.ok(sawAnticipateActive, 'Expected anticipate backchannel to be active');
  assert.ok(maxAnticipateJaw > 0.03, `Expected light pre-articulation jawOpen, got ${maxAnticipateJaw}`);

  // After ~180ms + decay, anticipate completes automatically
  const afterFrame = bcEngine.step(
    {
      emotion: 'neutral',
      isSpeaking: false,
      isListening: false,
      isProcessing: true,
      backchannel: { action: 'anticipate', nonce: 2, intensity: 0.9, durationMs: 150 },
    },
    1 / 60,
  );
  assert.equal(afterFrame.posture.backchannelAction, null);
}

console.log('avatarBehaviorEngine.check.ts OK');
