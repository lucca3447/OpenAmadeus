import { useEffect, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from 'react';
import {
  AffectState,
  AppLanguage,
  CallSession,
  CameraFraming,
  CharacterPose,
  ChatMessage,
  Emotion,
  LLMFallbackSettings,
} from '../types/amadeus';
import { BackendHealth, BackendService } from '../services/backendService';
import { SessionCache } from '../services/sessionCache';
import { preloadEmotionSprites } from '../services/spriteCatalog';
import { computeFrameDelta, hasSignificantChange } from '../services/vision/frameDiff';
import type {
  FrameSource,
  VisionCloudProvider,
  VisionImagePayload,
  VisionRequestConfigPayload,
  VisionSettings,
} from '../services/vision/types';

const newCoPilotMsgId = () => `vp_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
const ONE_HOUR_MS = 60 * 60 * 1000;
const TYPING_QUIET_MS = 12_000;

interface UseVisionCoPilotParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  sessionId: string;
  personaId: string;
  sessionIdRef: MutableRefObject<string>;
  activeTurnIdRef: MutableRefObject<number>;
  mountedRef: MutableRefObject<boolean>;
  history: ChatMessage[];
  backendHealth: BackendHealth | null;
  apiKey: string;
  currentModel: string;
  llmSettings: LLMFallbackSettings;
  langOpts: { lang: AppLanguage; canonicalVoice: boolean };
  isProcessing: boolean;
  isSpeaking: boolean;
  isListening: boolean;
  visionSettings: VisionSettings;
  effectiveCloudProvider: VisionCloudProvider | null;
  screenActive: boolean;
  cameraActive: boolean;
  isPaused: boolean;
  frameSource: FrameSource;
  buildVisionRequestConfig: () => VisionRequestConfigPayload;
  setCurrentSubtitle: Dispatch<SetStateAction<string>>;
  setCurrentEmotion: Dispatch<SetStateAction<Emotion>>;
  setCurrentPose: Dispatch<SetStateAction<CharacterPose>>;
  setCurrentCamera: Dispatch<SetStateAction<CameraFraming | undefined>>;
  setAffectState: Dispatch<SetStateAction<AffectState | null>>;
  setHistory: Dispatch<SetStateAction<ChatMessage[]>>;
  setSessions: Dispatch<SetStateAction<CallSession[]>>;
  speak: (text: string, emotion?: string, ttsResponse?: string) => void;
}

export function useVisionCoPilot({
  callState,
  sessionId,
  personaId,
  sessionIdRef,
  activeTurnIdRef,
  mountedRef,
  history,
  backendHealth,
  apiKey,
  currentModel,
  llmSettings,
  langOpts,
  isProcessing,
  isSpeaking,
  isListening,
  visionSettings,
  effectiveCloudProvider,
  screenActive,
  cameraActive,
  isPaused,
  frameSource,
  buildVisionRequestConfig,
  setCurrentSubtitle,
  setCurrentEmotion,
  setCurrentPose,
  setCurrentCamera,
  setAffectState,
  setHistory,
  setSessions,
  speak,
}: UseVisionCoPilotParams): { proactivePausedReason: string | null } {
  const [proactivePausedReason, setProactivePausedReason] = useState<string | null>(null);
  const lastTypingAtRef = useRef<number>(0);
  const lastSpokeAtRef = useRef<number>(0);
  const lastCommentedWindowRef = useRef<string | null>(null);
  const checkTimestampsRef = useRef<number[]>([]);
  const prevLumaRef = useRef<{ screen: Float32Array | null; camera: Float32Array | null }>({
    screen: null,
    camera: null,
  });
  const inFlightRef = useRef<boolean>(false);

  const latestRef = useRef({
    personaId,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    visionSettings,
    isProcessing,
    isSpeaking,
    isListening,
    screenActive,
    cameraActive,
    isPaused,
    effectiveCloudProvider,
    buildVisionRequestConfig,
    speak,
  });
  latestRef.current = {
    personaId,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    visionSettings,
    isProcessing,
    isSpeaking,
    isListening,
    screenActive,
    cameraActive,
    isPaused,
    effectiveCloudProvider,
    buildVisionRequestConfig,
    speak,
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) {
        lastTypingAtRef.current = Date.now();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const hasWatchableFeed = screenActive || (visionSettings.proactiveIncludeCamera && cameraActive);
  const hasConsent =
    !effectiveCloudProvider || Boolean(visionSettings.cloudConsentProviders?.[effectiveCloudProvider]);
  const isEnabled =
    callState === 'connected' &&
    Boolean(backendHealth) &&
    visionSettings.proactiveMode !== 'off' &&
    !isPaused &&
    hasWatchableFeed &&
    hasConsent;

  useEffect(() => {
    if (!isEnabled) {
      setProactivePausedReason(null);
      if (!screenActive) prevLumaRef.current.screen = null;
      if (!cameraActive) prevLumaRef.current.camera = null;
      return;
    }

    const intervalMs = Math.max(15, visionSettings.proactiveIntervalSec) * 1000;
    const effectSessionId = sessionId;

    const timerId = window.setInterval(async () => {
      if (inFlightRef.current || !mountedRef.current || sessionIdRef.current !== effectSessionId) {
        return;
      }
      const snap = latestRef.current;
      if (
        snap.isProcessing ||
        snap.isSpeaking ||
        snap.isListening ||
        snap.isPaused ||
        !snap.backendHealth ||
        snap.visionSettings.proactiveMode === 'off'
      ) {
        return;
      }

      const now = Date.now();
      if (now - lastTypingAtRef.current < TYPING_QUIET_MS) return;
      if (now - lastSpokeAtRef.current < snap.visionSettings.proactiveCooldownSec * 1000) return;

      // Rolling 1-hour quota guardrail
      checkTimestampsRef.current = checkTimestampsRef.current.filter((ts) => now - ts < ONE_HOUR_MS);
      if (checkTimestampsRef.current.length >= snap.visionSettings.proactiveMaxPerHour) {
        setProactivePausedReason(
          snap.langOpts.lang === 'en'
            ? 'Hourly Co-Pilot limit reached'
            : snap.langOpts.lang === 'ja'
              ? '1時間の上限に到達しました'
              : 'Limite horário do Co-Pilot atingido'
        );
        return;
      }

      const turnSnap = activeTurnIdRef.current;
      inFlightRef.current = true;
      try {
        // Privacy check: auto-pause if active OS window matches sensitive denylist
        const win = await BackendService.getActiveWindow();
        if (win?.isSensitive) {
          setProactivePausedReason(
            snap.langOpts.lang === 'en'
              ? 'Privacy pause (sensitive window)'
              : snap.langOpts.lang === 'ja'
                ? 'プライバシー保護で一時停止中'
                : 'Pausa de privacidade (janela sensível)'
          );
          return;
        }
        setProactivePausedReason(null);

        const nextScreenLuma = snap.screenActive ? frameSource.captureLumaGrid('screen') : null;
        const nextCamLuma =
          snap.visionSettings.proactiveIncludeCamera && snap.cameraActive
            ? frameSource.captureLumaGrid('camera')
            : null;

        const sameWindowAsLastComment = Boolean(
          win?.title && lastCommentedWindowRef.current && win.title === lastCommentedWindowRef.current
        );
        const screenDelta = nextScreenLuma !== null ? computeFrameDelta(prevLumaRef.current.screen, nextScreenLuma) : 0;
        const screenChanged =
          nextScreenLuma !== null &&
          (sameWindowAsLastComment ? screenDelta >= 0.085 : hasSignificantChange(screenDelta, 'screen'));
        const camChanged =
          nextCamLuma !== null &&
          hasSignificantChange(computeFrameDelta(prevLumaRef.current.camera, nextCamLuma), 'camera');

        if (!screenChanged && !camChanged) {
          return;
        }

        const images: VisionImagePayload[] = [];
        if (screenChanged) {
          // Always use eco 768px (1 tile) for background co-pilot checks to protect free-tier tokens
          const frame = await frameSource.captureFrame('screen', 'eco', 768);
          if (frame) {
            images.push({ data: frame.dataUrl, mimeType: frame.mimeType, source: 'screen' });
          }
        }
        if (camChanged) {
          const frame = await frameSource.captureFrame('camera', 'eco', 384);
          if (frame) {
            images.push({ data: frame.dataUrl, mimeType: frame.mimeType, source: 'camera' });
          }
        }
        if (images.length === 0) return;

        checkTimestampsRef.current.push(Date.now());
        if (nextScreenLuma) prevLumaRef.current.screen = nextScreenLuma;
        if (nextCamLuma) prevLumaRef.current.camera = nextCamLuma;

        const result = await BackendService.queryTurn({
          message: '[PROACTIVE_VISION]',
          sessionId: effectSessionId,
          personaId: snap.personaId,
          apiKey: snap.apiKey,
          history: snap.history,
          selectedModel: snap.currentModel,
          ...snap.llmSettings,
          ...snap.langOpts,
          systemEvent: 'vision_proactive',
          vision: {
            images,
            visionConfig: snap.buildVisionRequestConfig(),
            silentNoComment: true,
            activeWindowTitle: win?.title || undefined,
          },
        });

        if (
          !mountedRef.current ||
          sessionIdRef.current !== effectSessionId ||
          activeTurnIdRef.current !== turnSnap
        ) {
          return;
        }

        if (result.noComment || result.isError || !result.response || result.response === '[NO_COMMENT]') {
          return;
        }

        lastSpokeAtRef.current = Date.now();
        lastCommentedWindowRef.current = win?.title || null;
        const finalPose = result.pose || 'default';
        preloadEmotionSprites(result.emotion, finalPose, result.camera);
        setCurrentSubtitle(result.response);
        setCurrentEmotion(result.emotion);
        setCurrentPose(finalPose);
        setCurrentCamera(result.camera);
        if (result.affectState) setAffectState(result.affectState);

        const coPilotMsg: ChatMessage = {
          id: newCoPilotMsgId(),
          sender: 'amadeus',
          content: result.response,
          timestamp: Date.now(),
          emotion: result.emotion,
          pose: finalPose,
          camera: result.camera,
          ttsResponse: result.ttsResponse,
        };
        setHistory((prev) => {
          if (sessionIdRef.current !== effectSessionId) return prev;
          const updated = [...prev, coPilotMsg];
          SessionCache.saveActiveSession(effectSessionId, updated);
          return updated;
        });
        setSessions(SessionCache.getSessionLogs());

        if (latestRef.current.visionSettings.proactiveMode === 'voice') {
          latestRef.current.speak(result.response, result.emotion, result.ttsResponse);
        }
      } catch (err) {
        console.warn('[OpenAmadeus] Proactive vision tick skipped:', err);
      } finally {
        inFlightRef.current = false;
      }
    }, intervalMs);

    return () => {
      window.clearInterval(timerId);
    };
  }, [
    isEnabled,
    sessionId,
    screenActive,
    cameraActive,
    visionSettings.proactiveIntervalSec,
    activeTurnIdRef,
    frameSource,
    mountedRef,
    sessionIdRef,
    setAffectState,
    setCurrentCamera,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentSubtitle,
    setHistory,
    setSessions,
  ]);

  return { proactivePausedReason };
}
