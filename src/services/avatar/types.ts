import type { AffectState, CharacterPose, Emotion, MouthState } from '../../types/amadeus';

/** Canonical 52 Apple ARKit facial blendshape names (VRM 1.0 Perfect Sync & Live2D mapping target). */
export const ARKIT_52_NAMES = [
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawOpen',
  'jawRight',
  'mouthClose',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthLeft',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthPucker',
  'mouthRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'noseSneerLeft',
  'noseSneerRight',
  'tongueOut',
] as const;

export type ArkitBlendshapeName = (typeof ARKIT_52_NAMES)[number];
export type ArkitBlendshapeMap = Record<ArkitBlendshapeName, number>;

export const VRM_VISEME_NAMES = ['aa', 'ih', 'ou', 'ee', 'oh'] as const;
export type VrmVisemeName = (typeof VRM_VISEME_NAMES)[number];
export type VrmVisemeMap = Record<VrmVisemeName, number>;

export type SpeechToFaceDriverStatus = 'idle' | 'loading' | 'ready' | 'unavailable';
export type SpeechToFaceDriverPreference =
  | 'auto'
  | 'headaudio'
  | 'wlipsync'
  | 'callable_lipsync'
  | 'formant';
export type SpeechToFaceSource =
  | 'callable_lipsync'
  | 'headaudio'
  | 'wlipsync'
  | 'lipsync2d'
  | 'formant'
  | 'external'
  | 'silent';

export interface SpeechToFaceDriverInfo {
  id: string;
  status: SpeechToFaceDriverStatus;
  active: boolean;
  capabilities: SpeechToFaceCapabilities;
}

export interface SpeechToFaceCapabilities {
  mouth3Stage: boolean;
  visemes5: boolean;
  arkit52: boolean;
}

export interface SpeechToFaceFrame {
  timeSec: number;
  mouth: MouthState;
  amplitude: number;
  visemes: VrmVisemeMap;
  arkit?: Partial<Record<ArkitBlendshapeName, number>>;
  source: SpeechToFaceSource;
}

/**
 * Pluggable CPU/WASM Speech-to-Face contract.
 * `pushPcm` always receives explicit `sampleRate` and `startTimeSec` (AudioContext clock)
 * so drivers like `callable-lipsync` can manage their own streaming window without coupling.
 */
export interface SpeechToFaceDriver {
  readonly id: string;
  readonly priority: number;
  readonly capabilities: SpeechToFaceCapabilities;
  getStatus(): SpeechToFaceDriverStatus;
  isActive(): boolean;
  pushPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void;
  sampleAt(audioTimeSec: number): SpeechToFaceFrame | null;
  reset(): void;
  attachAudioGraph?(ctx: AudioContext, sourceNode: AudioNode): void;
  setEnabled?(enabled: boolean): void;
  dispose?(): void;
}

export type AvatarActivityState = 'idle' | 'listening' | 'thinking' | 'speaking' | 'barge_in';

export type GazeAversionReason =
  | 'none'
  | 'thinking'
  | 'tool_running'
  | 'tsundere'
  | 'vision_check'
  | 'idle_glance';

export type TouchZone = 'head' | 'hair' | 'face' | 'cheek' | 'shoulder' | 'body' | 'hand';

export type TouchRapportTier = 'guarded' | 'tsundere' | 'warm';

export type BackchannelAction = 'nod' | 'anticipate';

export interface BackchannelSignal {
  action: BackchannelAction;
  nonce: number;
  /** Optional intensity in [0, 1], default 0.75. */
  intensity?: number;
  /** Optional duration in ms (nod clamped 260..650ms; anticipate clamped 120..180ms). */
  durationMs?: number;
}

export type NichijouIdleAction =
  | 'subtle_sigh'
  | 'head_tilt_curious'
  | 'hair_tuck_sway'
  | 'stretch_breathe'
  | 'glance_notes';

export interface TouchReaction {
  zone: TouchZone;
  tier: TouchRapportTier;
  intensity: number; // 0..1 remaining envelope
  headYawDeg: number;
  headPitchDeg: number;
  headRollDeg: number;
  blendshapeDeltas: Partial<Record<ArkitBlendshapeName, number>>;
}

export type BehaviorAffectSignal = Pick<
  AffectState,
  'pleasure' | 'arousal' | 'dominance' | 'rapport' | 'tsundereActive'
>;

export interface ExternalGazeTarget {
  /** Normalized horizontal target in [-1, 1] from Canal B symbolic camera telemetry. */
  x: number;
  /** Normalized vertical target in [-1, 1] from Canal B symbolic camera telemetry. */
  y: number;
  /** Confidence in [0, 1]; 0 means absent/inactive and falls back to pointerX/pointerY. */
  confidence: number;
}

export interface BehaviorInput {
  affect?: BehaviorAffectSignal | null;
  emotion: Emotion;
  emotionIntensity?: number;
  pose?: CharacterPose;
  isSpeaking: boolean;
  isListening: boolean;
  isProcessing: boolean;
  isThinking?: boolean;
  isToolRunning?: boolean;
  isVisionChecking?: boolean;
  /** Optional monotonic counter bumped whenever the user interrupts active speech. */
  bargeInNonce?: number;
  /** Normalized pointer / user-focus target in [-1, 1]. */
  pointerX?: number;
  pointerY?: number;
  /** Optional 1-2 Hz Canal B symbolic gaze target (read from mutable ref inside rAF, zero React state churn). */
  gazeTarget?: ExternalGazeTarget | null;
  /** Optional voice-duplex visual backchannel cue (read from mutable ref inside rAF, zero React state churn). */
  backchannel?: BackchannelSignal | null;
  /** Optional pre-sampled SpeechToFaceFrame from SpeechAudioEngine / SpeechToFaceRegistry. */
  speechFrame?: SpeechToFaceFrame | null;
  memoryPulse?: number;
}

export interface BehaviorGazeState {
  yawDeg: number;
  pitchDeg: number;
  normX: number;
  normY: number;
  isSaccading: boolean;
  isAverted: boolean;
  aversionReason: GazeAversionReason;
}

export interface BehaviorEyesState {
  blinkLeft: number;
  blinkRight: number;
  isBlinking: boolean;
  lidSaccade: number;
  /** Optional gaze-coupled upper-eyelid droop when looking down (0..0.28). */
  lidDroop?: number;
  /** Optional flag indicating deliberate wink state (suppresses spontaneous blinks). */
  isWinking?: boolean;
}

export interface BehaviorHeadState {
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
}

export interface BehaviorPostureState {
  breath: number;
  breathHz: number;
  /** Optional respiratory rate in breaths per minute (ALMA calibration: 18.9 BPM at A=+0.22). */
  breathBpm?: number;
  shoulderRollDeg: number;
  spinePitchDeg: number;
  spineYawDeg: number;
  hairSway: number;
  suggestedPose: CharacterPose;
  idleAction: NichijouIdleAction | null;
  backchannelAction?: BackchannelAction | null;
}

/** Deterministic 60 FPS output frame consumed imperatively by any renderer inside requestAnimationFrame. */
export interface BehaviorFrame {
  timeSec: number;
  state: AvatarActivityState;
  blendshapes: ArkitBlendshapeMap;
  visemes: VrmVisemeMap;
  mouthState: MouthState;
  voiceAmp: number;
  gaze: BehaviorGazeState;
  eyes: BehaviorEyesState;
  head: BehaviorHeadState;
  posture: BehaviorPostureState;
  touchReaction: TouchReaction | null;
}

export function createZeroArkitBlendshapes(): ArkitBlendshapeMap {
  const map = {} as ArkitBlendshapeMap;
  for (let i = 0; i < ARKIT_52_NAMES.length; i++) {
    map[ARKIT_52_NAMES[i]] = 0;
  }
  return map;
}

export function createZeroVisemes(): VrmVisemeMap {
  return { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
}

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

export function clampRange(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return value < min ? min : value > max ? max : value;
}
