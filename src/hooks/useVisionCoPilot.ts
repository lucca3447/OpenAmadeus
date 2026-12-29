import { useCallback, useEffect, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from 'react';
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
import { SpeechService } from '../services/speechService';
import { preloadEmotionSprites } from '../services/spriteCatalog';
import {
  computeFrameDelta,
  hasProactiveScreenChange,
  hasSignificantChange,
  isScreenActivelyScrolling,
} from '../services/vision/frameDiff';
import {
  resolveCoPilotBrowserCapture,
  type CameraCaptureOwner,
  type ScreenCaptureOwner,
} from '../services/vision/captureOwnership';
import type {
  FrameSource,
  VisionCloudProvider,
  VisionImagePayload,
  VisionRequestConfigPayload,
  VisionSettings,
} from '../services/vision/types';

const newCoPilotMsgId = () => `vp_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
const ONE_HOUR_MS = 60 * 60 * 1000;
const TYPING_QUIET_MS = 10_000;
const INITIAL_CHECK_DELAY_MS = 3_000;

export interface ProactiveCoPilotStatus {
  state: 'off' | 'watching' | 'checking' | 'paused' | 'error';
  detail: string | null;
}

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
  isTranscribing: boolean;
  interimTranscript: string;
  visionSettings: VisionSettings;
  effectiveCloudProvider: VisionCloudProvider | null;
  screenActive: boolean;
  cameraActive: boolean;
  screenOwner?: ScreenCaptureOwner;
  cameraOwner?: CameraCaptureOwner;
  isPaused: boolean;
  frameSource: FrameSource;
  buildVisionRequestConfig: () => VisionRequestConfigPayload;
  onFrameSent?: () => void;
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
  isTranscribing,
  interimTranscript,
  visionSettings,
  effectiveCloudProvider,
  screenActive,
  cameraActive,
  screenOwner = 'browser_fallback',
  cameraOwner = 'browser_fallback',
  isPaused,
  frameSource,
  buildVisionRequestConfig,
  onFrameSent,
  setCurrentSubtitle,
  setCurrentEmotion,
  setCurrentPose,
  setCurrentCamera,
  setAffectState,
  setHistory,
  setSessions,
  speak,
}: UseVisionCoPilotParams): {
  proactivePausedReason: string | null;
  proactiveStatus: ProactiveCoPilotStatus;
  triggerManualProactiveCheck: () => void;
} {
  const [proactiveStatus, setProactiveStatus] = useState<ProactiveCoPilotStatus>({
    state: 'off',
    detail: null,
  });
  const lastTypingAtRef = useRef<number>(0);
  const lastSpokeAtRef = useRef<number>(0);
  const lastCommentedWindowRef = useRef<string | null>(null);
  const checkTimestampsRef = useRef<number[]>([]);
  // Baseline of the last frame actually evaluated by the LLM (static screen = 0 API calls)
  const lastEvaluatedLumaRef = useRef<{ screen: Float32Array | null; camera: Float32Array | null }>({
    screen: null,
    camera: null,
  });
  // Previous local sample used to detect active fast scrolling and wait 1 tick until the user stops on a post
  const lastSampleLumaRef = useRef<Float32Array | null>(null);
  const scrollDeferredOnceRef = useRef<boolean>(false);
  const inFlightRef = useRef<boolean>(false);

  const browserCapture = resolveCoPilotBrowserCapture({
    screenActive,
    cameraActive,
    screenOwner,
    cameraOwner,
    proactiveIncludeCamera: visionSettings.proactiveIncludeCamera,
  });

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
    isTranscribing,
    interimTranscript,
    screenActive,
    cameraActive,
    screenOwner,
    cameraOwner,
    captureBrowserScreen: browserCapture.captureBrowserScreen,
    captureBrowserCamera: browserCapture.captureBrowserCamera,
    isPaused,
    effectiveCloudProvider,
    buildVisionRequestConfig,
    onFrameSent,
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
    isTranscribing,
    interimTranscript,
    screenActive,
    cameraActive,
    screenOwner,
    cameraOwner,
    captureBrowserScreen: browserCapture.captureBrowserScreen,
    captureBrowserCamera: browserCapture.captureBrowserCamera,
    isPaused,
    effectiveCloudProvider,
    buildVisionRequestConfig,
    onFrameSent,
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

  // Sync cooldown & screen baseline after normal user turns so Co-Pilot won't double-comment on the same post right away.
  const lastMsg = history.length > 0 ? history[history.length - 1] : null;
  useEffect(() => {
    if (!lastMsg || lastMsg.sender !== 'amadeus' || lastMsg.id.startsWith('vp_')) return;
    lastSpokeAtRef.current = Date.now();
    if (latestRef.current.captureBrowserScreen) {
      const cur = frameSource.captureLumaGrid('screen');
      if (cur) {
        lastEvaluatedLumaRef.current.screen = cur;
        lastSampleLumaRef.current = cur;
      }
    }
  }, [lastMsg?.id, frameSource]);

  const hasWatchableFeed = browserCapture.hasBrowserFeed;
  const hasConsent =
    !effectiveCloudProvider || Boolean(visionSettings.cloudConsentProviders?.[effectiveCloudProvider]);
  const isEnabled =
    callState === 'connected' &&
    Boolean(backendHealth) &&
    visionSettings.proactiveMode !== 'off' &&
    !isPaused &&
    hasWatchableFeed &&
    hasConsent;

  const runCheck = useCallback(
    async (effectSessionId: string, forceManual = false) => {
      if (inFlightRef.current || !mountedRef.current || sessionIdRef.current !== effectSessionId) {
        return;
      }
      const snap = latestRef.current;
      const userActivelyTalking =
        SpeechService.isUserSpeaking() || snap.isTranscribing || Boolean(snap.interimTranscript.trim());

      if (
        snap.isProcessing ||
        snap.isSpeaking ||
        (!forceManual && userActivelyTalking) ||
        snap.isPaused ||
        !snap.backendHealth ||
        (!forceManual && snap.visionSettings.proactiveMode === 'off')
      ) {
        return;
      }

      const now = Date.now();
      if (!forceManual) {
        if (now - lastTypingAtRef.current < TYPING_QUIET_MS) return;
        if (now - lastSpokeAtRef.current < snap.visionSettings.proactiveCooldownSec * 1000) return;

        // Rolling 1-hour quota guardrail
        checkTimestampsRef.current = checkTimestampsRef.current.filter((ts) => now - ts < ONE_HOUR_MS);
        if (checkTimestampsRef.current.length >= snap.visionSettings.proactiveMaxPerHour) {
          setProactiveStatus({
            state: 'paused',
            detail:
              snap.langOpts.lang === 'en'
                ? 'Hourly Co-Pilot limit reached'
                : snap.langOpts.lang === 'ja'
                  ? '1時間の上限に到達しました'
                  : snap.langOpts.lang === 'zh'
                    ? '已达到每小时协同上限'
                    : 'Limite horário do Co-Pilot atingido',
          });
          return;
        }
      }

      const turnSnap = activeTurnIdRef.current;
      inFlightRef.current = true;
      try {
        // Privacy check: always auto-pause if active OS window matches sensitive denylist
        const win = await BackendService.getActiveWindow();
        if (win?.isSensitive) {
          setProactiveStatus({
            state: 'paused',
            detail:
              snap.langOpts.lang === 'en'
                ? 'Privacy pause (sensitive window)'
                : snap.langOpts.lang === 'ja'
                  ? 'プライバシー保護で一時停止中'
                  : snap.langOpts.lang === 'zh'
                    ? '隐私保护已暂停（敏感窗口）'
                    : 'Pausa de privacidade (janela sensível)',
          });
          return;
        }

        const style = snap.visionSettings.proactiveStyle || 'companion';
        // Single-owner invariant: never read browser <video>/MediaStream when sidecar owns the channel
        const nextScreenLuma = snap.captureBrowserScreen ? frameSource.captureLumaGrid('screen') : null;
        const nextCamLuma = snap.captureBrowserCamera ? frameSource.captureLumaGrid('camera') : null;
        const canManualBrowserCam = snap.cameraActive && snap.cameraOwner === 'browser_fallback';
        const nativeSymbolicActive = snap.screenActive && snap.screenOwner === 'sidecar_native';

        let screenChanged = forceManual && snap.captureBrowserScreen;
        let camChanged = forceManual && canManualBrowserCam && !snap.screenActive;

        if (!forceManual) {
          const sameWindowAsLastComment = Boolean(
            win?.title && lastCommentedWindowRef.current && win.title === lastCommentedWindowRef.current
          );
          screenChanged =
            nextScreenLuma !== null &&
            hasProactiveScreenChange(
              lastEvaluatedLumaRef.current.screen,
              nextScreenLuma,
              style,
              sameWindowAsLastComment
            );
          camChanged =
            nextCamLuma !== null &&
            hasSignificantChange(computeFrameDelta(lastEvaluatedLumaRef.current.camera, nextCamLuma), 'camera');

          if (!screenChanged && !camChanged) {
            if (nextScreenLuma) lastSampleLumaRef.current = nextScreenLuma;
            scrollDeferredOnceRef.current = false;
            setProactiveStatus({ state: 'watching', detail: null });
            return;
          }

          // In companion mode, wait 1 short tick if the user is mid-scroll so we capture the settled post instead of motion blur.
          if (
            style === 'companion' &&
            screenChanged &&
            nextScreenLuma &&
            lastEvaluatedLumaRef.current.screen !== null &&
            !scrollDeferredOnceRef.current &&
            isScreenActivelyScrolling(lastSampleLumaRef.current, nextScreenLuma)
          ) {
            lastSampleLumaRef.current = nextScreenLuma;
            scrollDeferredOnceRef.current = true;
            setProactiveStatus({ state: 'watching', detail: null });
            return;
          }
        }

        scrollDeferredOnceRef.current = false;
        if (nextScreenLuma) lastSampleLumaRef.current = nextScreenLuma;

        const images: VisionImagePayload[] = [];
        if (screenChanged) {
          // Companion mode respects qualityPreset (balanced 1024px) so Reddit posts/comments stay readable; focus stays eco 768px.
          const screenPreset = style === 'companion' ? snap.visionSettings.qualityPreset : 'eco';
          const overrideW = style === 'companion' ? undefined : 768;
          const frame = await frameSource.captureFrame('screen', screenPreset, overrideW);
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
        if (images.length === 0 && !(forceManual && nativeSymbolicActive)) return;

        setProactiveStatus({ state: 'checking', detail: null });
        snap.onFrameSent?.();
        if (!forceManual) {
          checkTimestampsRef.current.push(Date.now());
        }
        if (nextScreenLuma) lastEvaluatedLumaRef.current.screen = nextScreenLuma;
        if (nextCamLuma) lastEvaluatedLumaRef.current.camera = nextCamLuma;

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
            forceVisualRefresh: forceManual,
            silentNoComment: !forceManual,
            proactiveStyle: style,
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

        if (result.isError) {
          const shortErr = (result.response || 'Vision error').slice(0, 72);
          console.warn('[OpenAmadeus] Proactive vision error:', result.response);
          setProactiveStatus({ state: 'error', detail: shortErr });
          return;
        }

        if (
          result.noComment ||
          result.proactiveState === 'SILENCE' ||
          result.proactiveState === 'STANDBY' ||
          !result.response ||
          result.response === '[NO_COMMENT]'
        ) {
          setProactiveStatus({ state: 'watching', detail: null });
          return;
        }

        lastSpokeAtRef.current = Date.now();
        lastCommentedWindowRef.current = win?.title || null;
        setProactiveStatus({ state: 'watching', detail: null });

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

        const shouldSpeak =
          latestRef.current.visionSettings.proactiveMode === 'voice' ||
          (forceManual && latestRef.current.visionSettings.proactiveMode !== 'silent');
        if (shouldSpeak) {
          latestRef.current.speak(result.response, result.emotion, result.ttsResponse);
        }
      } catch (err) {
        console.warn('[OpenAmadeus] Proactive vision tick skipped:', err);
        setProactiveStatus({
          state: 'error',
          detail: err instanceof Error ? err.message.slice(0, 72) : 'Co-Pilot check failed',
        });
      } finally {
        inFlightRef.current = false;
      }
    },
    [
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
    ]
  );

  useEffect(() => {
    if (!isEnabled) {
      setProactiveStatus({ state: 'off', detail: null });
      if (!screenActive) {
        lastEvaluatedLumaRef.current.screen = null;
        lastSampleLumaRef.current = null;
        scrollDeferredOnceRef.current = false;
      }
      if (!cameraActive) lastEvaluatedLumaRef.current.camera = null;
      return;
    }

    setProactiveStatus({ state: 'watching', detail: null });
    const intervalMs = Math.max(3, visionSettings.proactiveIntervalSec) * 1000;
    const effectSessionId = sessionId;

    // Quick initial check so the user gets immediate feedback after enabling screen share + Co-Pilot.
    const initialTimerId = window.setTimeout(() => {
      void runCheck(effectSessionId, false);
    }, Math.min(INITIAL_CHECK_DELAY_MS, intervalMs));

    const timerId = window.setInterval(() => {
      void runCheck(effectSessionId, false);
    }, intervalMs);

    return () => {
      window.clearTimeout(initialTimerId);
      window.clearInterval(timerId);
    };
  }, [isEnabled, sessionId, screenActive, cameraActive, visionSettings.proactiveIntervalSec, runCheck]);

  const triggerManualProactiveCheck = useCallback(() => {
    if (callState !== 'connected' || !latestRef.current.backendHealth || latestRef.current.isPaused) return;
    if (!latestRef.current.screenActive && !latestRef.current.cameraActive) return;
    void runCheck(sessionIdRef.current, true);
  }, [callState, runCheck, sessionIdRef]);

  const proactivePausedReason =
    proactiveStatus.state === 'paused' || proactiveStatus.state === 'error'
      ? proactiveStatus.detail
      : null;

  return { proactivePausedReason, proactiveStatus, triggerManualProactiveCheck };
}
