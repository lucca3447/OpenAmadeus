import { EyesAliveController } from './eyesAliveController.ts';
import { enforceMandibularExclusivity, PadToArkitBlender } from './padToArkitBlender.ts';
import { PostureAndIdleDirector } from './postureAndIdleDirector.ts';
import {
  clamp01,
  clampRange,
  createZeroVisemes,
  type ArkitBlendshapeName,
  type BehaviorAffectSignal,
  type BehaviorFrame,
  type BehaviorInput,
  type TouchZone,
} from './types.ts';

export interface AvatarBehaviorEngineOptions {
  seed?: number;
}

/**
 * Unified 4-layer deterministic 60 FPS AvatarBehaviorEngine (0 GB neural VRAM, renderer-agnostic).
 * Designed for imperative consumption inside `requestAnimationFrame` without React `setState` churn.
 */
export class AvatarBehaviorEngine {
  private readonly affectBlender = new PadToArkitBlender();
  private readonly eyesController: EyesAliveController;
  private readonly postureDirector: PostureAndIdleDirector;
  private timeSec = 0;
  private lastAffect: BehaviorAffectSignal | null = null;

  constructor(options: AvatarBehaviorEngineOptions = {}) {
    const seed = options.seed ?? 1048596;
    this.eyesController = new EyesAliveController(seed);
    this.postureDirector = new PostureAndIdleDirector(seed);
  }

  reset(seed = 1048596): void {
    this.timeSec = 0;
    this.lastAffect = null;
    this.affectBlender.reset();
    this.eyesController.reset(seed);
    this.postureDirector.reset();
  }

  triggerTouch(zone: TouchZone, affect?: BehaviorAffectSignal | null): boolean {
    const src = affect ?? this.lastAffect;
    const rapport = src?.rapport ?? 0.5;
    const tsundere = Boolean(src?.tsundereActive);
    return this.postureDirector.triggerTouch(zone, rapport, tsundere);
  }

  getBlinkCount(): number {
    return this.eyesController.getBlinkCount();
  }

  /**
   * Advances all 4 behavioral layers by `rawDtSec` (clamped <= 0.05s for clean resume after document.hidden).
   */
  step(input: BehaviorInput, rawDtSec: number): BehaviorFrame {
    const dt = clampRange(rawDtSec, 0, 0.05);
    this.timeSec += dt;
    this.lastAffect = input.affect ?? null;

    const arousal = clampRange(input.affect?.arousal ?? 0, -1, 1);
    const rapport = clamp01(input.affect?.rapport ?? 0.5);
    const tsundereActive = Boolean(input.affect?.tsundereActive);

    const activeSpeech = input.isSpeaking ? (input.speechFrame ?? null) : null;
    const voiceAmp = activeSpeech ? clamp01(activeSpeech.amplitude) : 0;
    const mouthState = activeSpeech ? activeSpeech.mouth : 'closed';

    // Layer 4: Posture, breathing, Simplex micro-motion, FSM, Nichijou, and touch reaction
    const postureOut = this.postureDirector.step(
      {
        emotion: input.emotion,
        pose: input.pose,
        arousal,
        rapport,
        tsundereActive,
        isSpeaking: input.isSpeaking,
        isListening: input.isListening,
        isProcessing: input.isProcessing,
        isThinking: Boolean(input.isThinking),
        isToolRunning: Boolean(input.isToolRunning),
        voiceAmp,
        bargeInNonce: input.bargeInNonce,
        backchannel: input.backchannel ?? null,
      },
      dt,
    );

    // Layer 1: Continuous PAD+Rapport Mood Floor + Reactive Emotion Peaks (+ touch & backchannel deltas)
    let extraDeltas: Partial<Record<ArkitBlendshapeName, number>> | null =
      postureOut.touchReaction?.blendshapeDeltas ?? null;
    if (postureOut.backchannelDeltas) {
      if (!extraDeltas) {
        extraDeltas = postureOut.backchannelDeltas;
      } else {
        const merged: Partial<Record<ArkitBlendshapeName, number>> = { ...extraDeltas };
        for (const [k, v] of Object.entries(postureOut.backchannelDeltas)) {
          if (typeof v !== 'number') continue;
          const key = k as ArkitBlendshapeName;
          merged[key] = clamp01((merged[key] ?? 0) + v);
        }
        extraDeltas = merged;
      }
    }
    const rawBlendshapes = this.affectBlender.step(
      input.affect,
      input.emotion,
      input.emotionIntensity ?? 1.0,
      extraDeltas,
      dt,
    );

    // Layer 2: Ocular physiology (ballistic saccades, VOR, Poisson blinks, gaze aversion)
    const eyesOut = this.eyesController.step(
      {
        emotion: input.emotion,
        arousal,
        tsundereActive,
        isSpeaking: input.isSpeaking,
        isListening: input.isListening,
        isThinking: Boolean(input.isThinking),
        isToolRunning: Boolean(input.isToolRunning),
        isVisionChecking: Boolean(input.isVisionChecking),
        pointerX: input.pointerX ?? 0,
        pointerY: input.pointerY ?? 0,
        gazeTarget: input.gazeTarget ?? null,
      },
      dt,
    );

    // Layer 1 + Layer 3 merge with mandibular exclusivity (jawOpen vs aa/oh) and viseme sum <= 1.0
    const { blendshapes, visemes } = enforceMandibularExclusivity(
      rawBlendshapes,
      activeSpeech,
    );

    // Merge Layer 2 ocular channels (blinks + gaze look blendshapes + lid saccade)
    blendshapes.eyeBlinkLeft = clamp01(Math.max(blendshapes.eyeBlinkLeft, eyesOut.eyes.blinkLeft));
    blendshapes.eyeBlinkRight = clamp01(Math.max(blendshapes.eyeBlinkRight, eyesOut.eyes.blinkRight));

    const gx = eyesOut.gaze.normX;
    const gy = eyesOut.gaze.normY;
    blendshapes.eyeLookOutLeft = clamp01(gx < 0 ? -gx : 0);
    blendshapes.eyeLookInRight = clamp01(gx < 0 ? -gx : 0);
    blendshapes.eyeLookInLeft = clamp01(gx > 0 ? gx : 0);
    blendshapes.eyeLookOutRight = clamp01(gx > 0 ? gx : 0);
    blendshapes.eyeLookUpLeft = clamp01(gy > 0 ? gy : 0);
    blendshapes.eyeLookUpRight = clamp01(gy > 0 ? gy : 0);
    blendshapes.eyeLookDownLeft = clamp01(gy < 0 ? -gy : 0);
    blendshapes.eyeLookDownRight = clamp01(gy < 0 ? -gy : 0);

    // Combine head orientation from Layer 2 (VOR follow) + Layer 4 (breathing/Simplex/Nichijou/touch)
    const head = {
      yawDeg: clampRange(eyesOut.headGazeYawDeg + postureOut.headOffsetYawDeg, -32, 32),
      pitchDeg: clampRange(eyesOut.headGazePitchDeg + postureOut.headOffsetPitchDeg, -22, 22),
      rollDeg: clampRange(postureOut.headOffsetRollDeg, -18, 18),
    };

    return {
      timeSec: this.timeSec,
      state: postureOut.state,
      blendshapes,
      visemes: activeSpeech ? visemes : createZeroVisemes(),
      mouthState,
      voiceAmp,
      gaze: eyesOut.gaze,
      eyes: eyesOut.eyes,
      head,
      posture: postureOut.posture,
      touchReaction: postureOut.touchReaction,
    };
  }
}
