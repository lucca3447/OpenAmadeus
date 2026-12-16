import { useEffect, useRef, Dispatch, SetStateAction, MutableRefObject } from 'react';
import {
  AffectState,
  AppLanguage,
  AutonomousEventType,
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

const newIdleMsgId = () => `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

interface UseIdleInitiativeParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  sessionId: string;
  personaId: string;
  sessionIdRef: MutableRefObject<string>;
  activeTurnIdRef: MutableRefObject<number>;
  mountedRef: MutableRefObject<boolean>;
  idleStageRef: MutableRefObject<number>;
  idleTimerRef: MutableRefObject<number | null>;
  history: ChatMessage[];
  backendHealth: BackendHealth | null;
  apiKey: string;
  currentModel: string;
  llmSettings: LLMFallbackSettings;
  langOpts: { lang: AppLanguage; canonicalVoice: boolean };
  isProcessing: boolean;
  isSpeaking: boolean;
  isListening: boolean;
  isTranscribing?: boolean;
  interimTranscript?: string;
  suppressForCoPilot?: boolean;
  setCurrentSubtitle: Dispatch<SetStateAction<string>>;
  setCurrentEmotion: Dispatch<SetStateAction<Emotion>>;
  setCurrentPose: Dispatch<SetStateAction<CharacterPose>>;
  setCurrentCamera: Dispatch<SetStateAction<CameraFraming | undefined>>;
  setAffectState: Dispatch<SetStateAction<AffectState | null>>;
  setHistory: Dispatch<SetStateAction<ChatMessage[]>>;
  setSessions: Dispatch<SetStateAction<CallSession[]>>;
  speak: (text: string, emotion?: string, ttsResponse?: string) => void;
}

export function useIdleInitiative({
  callState,
  sessionId,
  personaId,
  sessionIdRef,
  activeTurnIdRef,
  mountedRef,
  idleStageRef,
  idleTimerRef,
  history,
  backendHealth,
  apiKey,
  currentModel,
  llmSettings,
  langOpts,
  isProcessing,
  isSpeaking,
  isListening,
  isTranscribing = false,
  interimTranscript = '',
  suppressForCoPilot = false,
  setCurrentSubtitle,
  setCurrentEmotion,
  setCurrentPose,
  setCurrentCamera,
  setAffectState,
  setHistory,
  setSessions,
  speak,
}: UseIdleInitiativeParams): void {
  const lastTypingAtRef = useRef<number>(0);

  // Keep latest values in a ref so the timeout never fires with stale mute/lang/model/key settings (#4)
  const latestRef = useRef({
    personaId,
    backendHealth,
    apiKey,
    history,
    currentModel,
    llmSettings,
    langOpts,
    speak,
  });
  latestRef.current = { personaId, backendHealth, apiKey, history, currentModel, llmSettings, langOpts, speak };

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

  const hasUserSpoken = history.some((m) => m.sender === 'user');
  const lastMsgId = history.length > 0 ? history[history.length - 1].id : '';
  const initiativeMode = llmSettings.idleInitiativeMode || 'voice';

  useEffect(() => {
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }

    const userActivelyTalking =
      SpeechService.isUserSpeaking() || isTranscribing || Boolean(interimTranscript.trim());

    if (
      callState !== 'connected' ||
      !backendHealth ||
      initiativeMode === 'off' ||
      suppressForCoPilot ||
      !hasUserSpoken ||
      isProcessing ||
      isSpeaking ||
      userActivelyTalking ||
      idleStageRef.current >= 2
    ) {
      return;
    }

    const nextStage: AutonomousEventType =
      idleStageRef.current === 0 ? 'idle_stage_1' : 'idle_stage_2';
    const delayMs =
      idleStageRef.current === 0
        ? 95_000 + Math.floor(Math.random() * 25_000)
        : 145_000 + Math.floor(Math.random() * 25_000);
    const effectSessionId = sessionId;
    const effectTurnSnap = activeTurnIdRef.current;

    const scheduleIdle = (waitMs: number) => {
      idleTimerRef.current = window.setTimeout(async () => {
        idleTimerRef.current = null;
        if (
          !mountedRef.current ||
          sessionIdRef.current !== effectSessionId ||
          activeTurnIdRef.current !== effectTurnSnap
        ) {
          return;
        }
        const elapsedSinceTyping = Date.now() - lastTypingAtRef.current;
        if (elapsedSinceTyping < delayMs) {
          scheduleIdle(delayMs - elapsedSinceTyping);
          return;
        }
        const snap = latestRef.current;
        const liveMode = snap.llmSettings.idleInitiativeMode || 'voice';
        if (liveMode === 'off' || !snap.backendHealth) return;

        idleStageRef.current += 1;
        try {
          const result = await BackendService.queryTurn({
            message: '[SILENCIO]',
            sessionId: effectSessionId,
            personaId: snap.personaId,
            apiKey: snap.apiKey,
            history: snap.history,
            selectedModel: snap.currentModel,
            ...snap.llmSettings,
            ...snap.langOpts,
            systemEvent: nextStage,
          });
          if (
            !mountedRef.current ||
            sessionIdRef.current !== effectSessionId ||
            activeTurnIdRef.current !== effectTurnSnap
          ) {
            return;
          }
          if (!result.isError && result.response) {
            const finalPose = result.pose || 'crossed_arms';
            preloadEmotionSprites(result.emotion, finalPose, result.camera);
            setCurrentSubtitle(result.response);
            setCurrentEmotion(result.emotion);
            setCurrentPose(finalPose);
            setCurrentCamera(result.camera);
            if (result.affectState) setAffectState(result.affectState);

            const idleMsg: ChatMessage = {
              id: newIdleMsgId(),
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
              const updated = [...prev, idleMsg];
              SessionCache.saveActiveSession(effectSessionId, updated);
              return updated;
            });
            setSessions(SessionCache.getSessionLogs());

            if ((latestRef.current.llmSettings.idleInitiativeMode || 'voice') === 'voice') {
              latestRef.current.speak(result.response, result.emotion, result.ttsResponse);
            }
          }
        } catch (err) {
          console.warn('[OpenAmadeus] Idle initiative skipped:', err);
        }
      }, waitMs);
    };

    scheduleIdle(delayMs);

    return () => {
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
    };
  }, [
    callState,
    backendHealth,
    sessionId,
    initiativeMode,
    hasUserSpoken,
    lastMsgId,
    isProcessing,
    isSpeaking,
    isListening,
    isTranscribing,
    interimTranscript,
    suppressForCoPilot,
  ]);
}
