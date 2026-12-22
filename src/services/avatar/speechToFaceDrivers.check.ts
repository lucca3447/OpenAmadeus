import assert from 'node:assert/strict';
import { enforceMandibularExclusivity } from './padToArkitBlender.ts';
import { SpeechToFaceRegistry } from './speechToFaceDriver.ts';
import {
  deriveVisemesFromArkitMouth,
  filterSpeechArkitBlendshapes,
  mapHeadAudioVisemesToFrame,
  mapWLipSyncWeightsToFrame,
  SPEECH_ARKIT_LOWER_FACE_ALLOWLIST,
} from './speechToFaceFilters.ts';
import {
  createZeroArkitBlendshapes,
  createZeroVisemes,
  type SpeechToFaceCapabilities,
  type SpeechToFaceDriver,
  type SpeechToFaceDriverStatus,
  type SpeechToFaceFrame,
} from './types.ts';

class StubDriver implements SpeechToFaceDriver {
  readonly id: string;
  readonly priority: number;
  readonly capabilities: SpeechToFaceCapabilities;
  status: SpeechToFaceDriverStatus;
  enabled = false;
  resetCount = 0;
  private readonly frame: SpeechToFaceFrame;

  constructor(
    id: string,
    priority: number,
    source: SpeechToFaceFrame['source'],
    status: SpeechToFaceDriverStatus = 'ready',
    arkit?: SpeechToFaceFrame['arkit'],
  ) {
    this.id = id;
    this.priority = priority;
    this.status = status;
    this.capabilities = { mouth3Stage: true, visemes5: true, arkit52: id !== 'wlipsync' };
    this.frame = {
      timeSec: 1.0,
      mouth: 'open',
      amplitude: 0.72,
      visemes: { aa: 0.7, ih: 0.2, ou: 0.2, ee: 0.2, oh: 0.2 }, // intentionally > 1.0 to verify registry clamp
      arkit,
      source,
    };
  }

  getStatus(): SpeechToFaceDriverStatus {
    return this.status;
  }

  isActive(): boolean {
    return (this.id === 'lipsync-2d' || this.enabled) && this.status === 'ready';
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
  }

  pushPcm(): void {}

  sampleAt(): SpeechToFaceFrame | null {
    return this.isActive() ? this.frame : null;
  }

  reset(): void {
    this.resetCount += 1;
  }
}

// 1. Strict ARKit lower-face filter (callable-lipsync / any ARKit driver must never touch eyes/brows/affect)
{
  const raw: Record<string, number> = {
    jawOpen: 0.82,
    mouthFunnel: 0.45,
    mouthPucker: 0.3,
    eyeBlinkLeft: 0.95,
    eyeBlinkRight: 0.92,
    eyeLookUpLeft: 0.7,
    eyeLookOutRight: 0.6,
    browInnerUp: 0.85,
    browDownLeft: 0.5,
    cheekSquintLeft: 0.4,
    noseSneerRight: 0.35,
    mouthSmileLeft: 0.9,
    mouthFrownRight: 0.6,
    headYaw: 12,
  };
  const filtered = filterSpeechArkitBlendshapes(raw);
  assert.ok(filtered, 'expected filtered lower-face channels');
  assert.equal(filtered.jawOpen, 0.82);
  assert.equal(filtered.mouthFunnel, 0.45);
  assert.equal(filtered.mouthPucker, 0.3);
  for (const key of Object.keys(filtered)) {
    assert.ok(
      SPEECH_ARKIT_LOWER_FACE_ALLOWLIST.has(key as any),
      `disallowed ARKit channel leaked: ${key}`,
    );
  }
  assert.equal('eyeBlinkLeft' in filtered, false);
  assert.equal('eyeLookUpLeft' in filtered, false);
  assert.equal('browInnerUp' in filtered, false);
  assert.equal('mouthSmileLeft' in filtered, false);
  assert.equal('headYaw' in filtered, false);

  // Also verify enforceMandibularExclusivity defensively strips non-lower-face channels
  const base = createZeroArkitBlendshapes();
  base.eyeBlinkLeft = 0.25;
  base.browInnerUp = 0.4;
  base.jawOpen = 0.5;
  const merged = enforceMandibularExclusivity(base, {
    timeSec: 1.0,
    mouth: 'open',
    amplitude: 0.8,
    visemes: deriveVisemesFromArkitMouth(filtered),
    arkit: raw as any,
    source: 'callable_lipsync',
  });
  assert.equal(merged.blendshapes.eyeBlinkLeft, 0.25, 'Layer 2 blink must remain untouched');
  assert.equal(merged.blendshapes.browInnerUp, 0.4, 'Layer 1 brow must remain untouched');
  assert.equal(merged.blendshapes.jawOpen, 0.82, 'speech jaw replaces emotional jaw (no double-open)');
}

// 2. HeadAudio Oculus viseme mapping -> ARKit mouth/jaw + clamped 5 visemes (sum <= 1.0)
{
  const openFrame = mapHeadAudioVisemesToFrame(
    { viseme_aa: 0.9, viseme_O: 0.7, viseme_E: 0.4, viseme_U: 0.3 },
    2.5,
  );
  assert.equal(openFrame.source, 'headaudio');
  assert.equal(openFrame.mouth, 'open');
  const sum =
    openFrame.visemes.aa +
    openFrame.visemes.ih +
    openFrame.visemes.ou +
    openFrame.visemes.ee +
    openFrame.visemes.oh;
  assert.ok(sum <= 1.0001, `HeadAudio viseme sum exceeded 1.0: ${sum}`);
  assert.ok((openFrame.arkit?.jawOpen ?? 0) > 0.5, 'HeadAudio open vowel should drive jawOpen');
  assert.ok((openFrame.arkit?.mouthFunnel ?? 0) > 0.3, 'HeadAudio O should drive mouthFunnel');

  const plosiveFrame = mapHeadAudioVisemesToFrame({ viseme_PP: 0.95 }, 2.6);
  assert.ok((plosiveFrame.arkit?.mouthClose ?? 0) > 0.7, 'HeadAudio PP should drive mouthClose');
  assert.equal(plosiveFrame.arkit?.jawOpen ?? 0, 0, 'HeadAudio PP should keep jaw closed');

  const silentFrame = mapHeadAudioVisemesToFrame({ viseme_sil: 1.0 }, 2.7);
  assert.equal(silentFrame.source, 'silent');
  assert.equal(silentFrame.mouth, 'closed');
  assert.deepEqual(silentFrame.visemes, createZeroVisemes());
}

// 3. wLipSync 5-viseme mapping + clamp sum <= 1.0 + silence zeroing
{
  const wFrame = mapWLipSyncWeightsToFrame({ A: 0.9, I: 0.8, U: 0.7, E: 0.6, O: 0.5 }, 0.9, 3.0);
  assert.equal(wFrame.source, 'wlipsync');
  const sum =
    wFrame.visemes.aa + wFrame.visemes.ih + wFrame.visemes.ou + wFrame.visemes.ee + wFrame.visemes.oh;
  assert.ok(sum <= 1.0001, `wLipSync viseme sum exceeded 1.0: ${sum}`);
  assert.ok(wFrame.visemes.aa > wFrame.visemes.oh, 'wLipSync preserves dominant vowel ratio');

  const silent = mapWLipSyncWeightsToFrame({ A: 0.9 }, 0.0, 3.1);
  assert.equal(silent.source, 'silent');
  assert.equal(silent.mouth, 'closed');
  assert.equal(silent.amplitude, 0);
}

// 4. Registry routing: 2D/2.5D preserves lipsync-2d, VRM auto uses HeadAudio -> wLipSync -> Formant,
//    A/B overrides isolate selected driver & keep unselected AudioWorklets detached/idle.
{
  const reg = new SpeechToFaceRegistry();
  const callable = new StubDriver('callable-lipsync', 90, 'callable_lipsync', 'ready', {
    jawOpen: 0.7,
    eyeBlinkLeft: 0.99,
  } as any);
  const head = new StubDriver('headaudio', 80, 'headaudio', 'ready');
  const wlip = new StubDriver('wlipsync', 60, 'wlipsync', 'ready');
  const d2 = new StubDriver('lipsync-2d', 50, 'lipsync2d', 'ready');

  reg.register(callable);
  reg.register(head);
  reg.register(wlip);
  reg.register(d2);

  // Default renderer is sprite_25d: lipsync-2d active, VRM AudioWorklets + callable disabled
  assert.equal(head.enabled, false);
  assert.equal(wlip.enabled, false);
  assert.equal(callable.enabled, false);
  const f25d = reg.sampleAt(1.0);
  assert.equal(f25d?.source, 'lipsync2d');
  const f25dSum =
    (f25d?.visemes.aa ?? 0) +
    (f25d?.visemes.ih ?? 0) +
    (f25d?.visemes.ou ?? 0) +
    (f25d?.visemes.ee ?? 0) +
    (f25d?.visemes.oh ?? 0);
  assert.ok(f25dSum <= 1.0001, 'Registry must clamp viseme sum <= 1.0');

  // Switch to VRM Auto with callable-lipsync installed (ready): callable-lipsync is #1 and AudioWorklets stay detached
  reg.setRendererMode('vrm_3d');
  assert.equal(callable.enabled, true);
  assert.equal(head.enabled, false);
  assert.equal(wlip.enabled, false);
  const autoCallableFrame = reg.sampleAt(1.0);
  assert.equal(autoCallableFrame?.source, 'callable_lipsync');
  assert.equal(autoCallableFrame?.arkit?.jawOpen, 0.7);
  assert.equal('eyeBlinkLeft' in (autoCallableFrame?.arkit ?? {}), false);

  // When callable-lipsync is not installed (unavailable), VRM Auto falls back to HeadAudio with wLipSync idle
  callable.status = 'unavailable';
  reg.setRendererMode('sprite_25d');
  reg.setRendererMode('vrm_3d');
  assert.equal(head.enabled, true);
  assert.equal(wlip.enabled, false);
  assert.equal(reg.sampleAt(1.0)?.source, 'headaudio');

  // If HeadAudio also becomes unavailable in VRM Auto, wLipSync activates automatically as fallback
  head.status = 'unavailable';
  const fallbackFrame = reg.sampleAt(1.0);
  assert.equal(wlip.enabled, true);
  assert.equal(fallbackFrame?.source, 'wlipsync');

  // Explicit override to callable-lipsync isolates it and filters leaked eyeBlinkLeft
  callable.status = 'ready';
  head.status = 'ready';
  reg.setPreference('callable_lipsync');
  assert.equal(callable.enabled, true);
  assert.equal(head.enabled, false);
  assert.equal(wlip.enabled, false);
  const callableFrame = reg.sampleAt(1.0);
  assert.equal(callableFrame?.source, 'callable_lipsync');
  assert.equal(callableFrame?.arkit?.jawOpen, 0.7);
  assert.equal('eyeBlinkLeft' in (callableFrame?.arkit ?? {}), false);

  // Explicit override to Formant disables all worklets/workers and returns null so audioEngine uses Formant
  reg.setPreference('formant');
  assert.equal(head.enabled, false);
  assert.equal(wlip.enabled, false);
  assert.equal(callable.enabled, false);
  assert.equal(reg.sampleAt(1.0), null);

  // Live2D renderer shares the same Speech-to-Face pipeline as VRM (callable-lipsync -> HeadAudio -> wLipSync -> Formant)
  reg.setPreference('auto');
  callable.status = 'ready';
  head.status = 'ready';
  reg.setRendererMode('live2d');
  assert.equal(callable.enabled, true);
  assert.equal(head.enabled, false);
  assert.equal(reg.sampleAt(1.0)?.source, 'callable_lipsync');

  // Reset propagates to every registered driver
  reg.reset();
  assert.equal(head.resetCount, 1);
  assert.equal(wlip.resetCount, 1);
  assert.equal(callable.resetCount, 1);
  assert.equal(d2.resetCount, 1);
}

console.log('[speechToFaceDrivers.check] All Wave 3 SpeechToFace driver/filter/fallback checks passed.');
