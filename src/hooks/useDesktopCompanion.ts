import { useCallback, useEffect, useRef, useState } from 'react';
import { SpeechService } from '../services/speechService';
import { getSpriteRuntimeConfig } from '../services/spriteCatalog';
import type {
  AffectState,
  AppLanguage,
  CameraFraming,
  CameraMode,
  CharacterPose,
  Emotion,
  MouthState,
} from '../types/amadeus';
import type { AvatarRendererKind } from '../types/avatar';
import type { DesktopCompanionAction, DesktopCompanionState } from '../types/desktop';

interface UseDesktopCompanionParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  personaId?: string;
  personaName: string;
  emotion: Emotion;
  pose: CharacterPose;
  camera?: CameraFraming;
  cameraMode: CameraMode;
  spriteRevision: number;
  vrmRevision?: number;
  live2dRevision?: number;
  avatarRenderer?: AvatarRendererKind;
  affectState?: AffectState | null;
  isSpeaking: boolean;
  isListening: boolean;
  isTranscribing?: boolean;
  isProcessing: boolean;
  subtitle: string;
  interimTranscript: string;
  micError?: string | null;
  uiLang: AppLanguage;
  showEmotionHud: boolean;
  screenActive?: boolean;
  visionPaused?: boolean;
  proactiveMode?: 'off' | 'silent' | 'voice';
  proactiveChecking?: boolean;
  isGamePaused?: boolean;
  nowPlaying?: string | null;
  pomodoro?: { phase: string; clock: string; isPaused: boolean } | null;
  onAcceptCall: () => void;
  onToggleMic: () => void;
  onStopSpeaking: () => void;
  onSendMessage: (text: string) => void;
  onReactScreen?: () => void;
  onCycleProactive?: () => void;
}

export function useDesktopCompanion({
  callState,
  personaId = 'amadeus_kurisu',
  personaName,
  emotion,
  pose,
  camera,
  cameraMode,
  spriteRevision,
  vrmRevision = 1,
  live2dRevision = 1,
  avatarRenderer = 'sprite_25d',
  affectState = null,
  isSpeaking,
  isListening,
  isTranscribing = false,
  isProcessing,
  subtitle,
  interimTranscript,
  micError = null,
  uiLang,
  showEmotionHud,
  screenActive = false,
  visionPaused = false,
  proactiveMode = 'off',
  proactiveChecking = false,
  isGamePaused = false,
  nowPlaying = null,
  pomodoro = null,
  onAcceptCall,
  onToggleMic,
  onStopSpeaking,
  onSendMessage,
  onReactScreen,
  onCycleProactive,
}: UseDesktopCompanionParams) {
  const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
  const [isCompanionMode, setIsCompanionMode] = useState(false);
  const [mouthState, setMouthState] = useState<MouthState>('closed');

  const actionsRef = useRef({
    callState,
    onAcceptCall,
    onToggleMic,
    onStopSpeaking,
    onSendMessage,
    onReactScreen,
    onCycleProactive,
  });
  actionsRef.current = {
    callState,
    onAcceptCall,
    onToggleMic,
    onStopSpeaking,
    onSendMessage,
    onReactScreen,
    onCycleProactive,
  };

  useEffect(() => {
    if (!bridge) return;
    let active = true;
    const unsubscribe = bridge.onCompanionModeChanged((next) => {
      if (active) setIsCompanionMode(Boolean(next));
    });
    void bridge.getCompanionMode().then((initial) => {
      if (active) setIsCompanionMode(Boolean(initial));
    });
    return () => {
      active = false;
      unsubscribe();
    };
  }, [bridge]);

  const buildSnapshot = (): DesktopCompanionState => ({
    callState,
    personaId,
    personaName,
    emotion,
    pose,
    camera,
    cameraMode,
    mouthState,
    isSpeaking,
    isListening,
    isTranscribing,
    isProcessing,
    subtitle,
    interimTranscript,
    micError,
    uiLang,
    showEmotionHud,
    screenActive,
    visionPaused,
    proactiveMode,
    proactiveChecking,
    isGamePaused,
    nowPlaying,
    pomodoro,
    spriteConfig: getSpriteRuntimeConfig(),
    avatarRenderer,
    vrmRevision,
    live2dRevision,
    affectState: affectState
      ? {
          pleasure: affectState.pleasure,
          arousal: affectState.arousal,
          dominance: affectState.dominance,
          rapport: affectState.rapport,
          stageLabel: affectState.stageLabel,
          tsundereActive: affectState.tsundereActive,
        }
      : null,
  });
  const buildSnapshotRef = useRef(buildSnapshot);
  buildSnapshotRef.current = buildSnapshot;

  useEffect(() => {
    if (!bridge) return;
    return bridge.onCompanionAction((action: DesktopCompanionAction) => {
      const current = actionsRef.current;
      switch (action.type) {
        case 'request-state':
          bridge.sendCompanionState(buildSnapshotRef.current());
          break;
        case 'accept-call':
          if (current.callState !== 'connected') current.onAcceptCall();
          break;
        case 'toggle-mic':
          if (current.callState !== 'connected') current.onAcceptCall();
          current.onToggleMic();
          break;
        case 'stop-speaking':
          current.onStopSpeaking();
          break;
        case 'send-message':
          if (action.text.trim()) {
            if (current.callState !== 'connected') current.onAcceptCall();
            current.onSendMessage(action.text.trim());
          }
          break;
        case 'react-screen':
          current.onReactScreen?.();
          break;
        case 'cycle-proactive':
          current.onCycleProactive?.();
          break;
        default:
          break;
      }
    });
  }, [bridge]);

  // Subscribe to acoustic lip-sync ONLY while Companion Mode is visible and speaking
  useEffect(() => {
    if (!bridge || !isCompanionMode || !isSpeaking) {
      setMouthState('closed');
      return;
    }

    let lastMouth: MouthState = 'closed';
    const unsubscribe = SpeechService.addLipSyncListener((isOpen, amplitude, formantMouth) => {
      const next: MouthState = formantMouth
        ? formantMouth
        : !isOpen
          ? 'closed'
          : amplitude > 0.45
            ? 'open'
            : 'half';
      if (next !== lastMouth) {
        lastMouth = next;
        setMouthState(next);
      }
    });

    return () => {
      unsubscribe();
      setMouthState('closed');
    };
  }, [bridge, isCompanionMode, isSpeaking]);

  // Push compact visual snapshot to Companion window whenever active state changes
  useEffect(() => {
    if (!bridge || !isCompanionMode) return;
    bridge.sendCompanionState(buildSnapshotRef.current());
  }, [
    bridge,
    isCompanionMode,
    callState,
    personaId,
    personaName,
    emotion,
    pose,
    camera,
    cameraMode,
    spriteRevision,
    vrmRevision,
    live2dRevision,
    avatarRenderer,
    affectState,
    mouthState,
    isSpeaking,
    isListening,
    isTranscribing,
    isProcessing,
    subtitle,
    interimTranscript,
    micError,
    uiLang,
    showEmotionHud,
    screenActive,
    visionPaused,
    proactiveMode,
    proactiveChecking,
    isGamePaused,
    nowPlaying,
    pomodoro,
  ]);

  const handleToggleCompanionMode = useCallback(() => {
    if (!bridge) return;
    void bridge.toggleCompanionMode();
  }, [bridge]);

  return {
    isDesktop: Boolean(bridge),
    isCompanionMode,
    handleToggleCompanionMode,
  };
}
