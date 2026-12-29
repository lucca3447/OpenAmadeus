import type { MutableRefObject } from 'react';
import type { AffectState, CameraFraming, CameraMode, CharacterPose, Emotion, MouthState } from './amadeus';
import type { BackchannelSignal, BehaviorAffectSignal, ExternalGazeTarget } from '../services/avatar/types';
import type { Live2DStatusSnapshot } from '../services/backendService';

export type AvatarRendererKind = 'sprite_2d' | 'sprite_25d' | 'vrm_3d' | 'live2d';
export type AvatarStageVariant = 'workbench' | 'floating';

export interface AvatarStageProps {
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  cameraMode?: CameraMode;
  onChangeCameraMode?: (mode: CameraMode) => void;
  onOpenSpritesSetup?: () => void;
  spriteRevision?: number;
  vrmRevision?: number;
  live2dRevision?: number;
  onLive2DUpdated?: (status: Live2DStatusSnapshot) => void;
  personaId?: string;
  personaName?: string;
  isSpeaking: boolean;
  isListening?: boolean;
  isProcessing?: boolean;
  /** Optional continuous PAD + Rapport state for behavioral engines (v0.8.0+). */
  affectState?: AffectState | BehaviorAffectSignal | null;
  /** Optional flag indicating silent <think> deep reasoning is currently streaming. */
  isThinking?: boolean;
  /** Optional flag indicating an MCP tool execution is currently running. */
  isToolRunning?: boolean;
  /** Optional flag indicating Vision Co-Pilot is actively inspecting the screen/camera. */
  isVisionChecking?: boolean;
  /** Optional mutable ref carrying 1-2 Hz Canal B symbolic gaze target (zero React setState churn). */
  cameraGazeRef?: MutableRefObject<ExternalGazeTarget | null>;
  /** Optional mutable ref carrying voice-duplex visual backchannel cues (nod / anticipate, zero React churn). */
  backchannelRef?: MutableRefObject<BackchannelSignal | null>;
  /** Optional monotonic counter bumped when user interrupts active speech (barge-in). */
  bargeInNonce?: number;
  /** Optional externally driven mouth state (used by Floating Companion IPC snapshots). */
  mouthState?: MouthState;
  memoryPulse?: number;
  scanlines?: boolean;
  /** Optional override for VRM Huke NPR shader/lighting (defaults to ON for amadeus_kurisu, neutral otherwise). */
  vrmHukeStyle?: boolean;
  /** Opt-in experimental OpenANI-1 neural motion (off by default in v0.9.5; primary engine is .vrma + Procedural 6L). */
  experimentalNeuralMotion?: boolean;
  /** Presentation mode: full framed workbench stage vs transparent floating overlay. */
  variant?: AvatarStageVariant;
  /** Invoked when the active sprite element loads, fails, or unmounts (used by alpha hit-testing). */
  onSpriteImageChange?: (img: HTMLImageElement | null, url: string, hitTarget?: HTMLElement | null) => void;
  /** Registers an imperative 3D/Raycaster hit-tester for Floating Companion click-through (zero gl.readPixels). */
  onHitTestRegister?: (tester: ((clientX: number, clientY: number) => boolean) | null) => void;
  className?: string;
  lang?: string;
}
