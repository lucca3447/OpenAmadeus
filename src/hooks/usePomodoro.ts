import { useCallback, useEffect, useRef, useState, type Dispatch, type MutableRefObject, type SetStateAction } from 'react';
import {
  advancePomodoroPhase,
  createPomodoroState,
  formatPomodoroClock,
  startPomodoroFocus,
  type PomodoroPresetId,
  type PomodoroState,
} from '../services/pomodoro';
import { BackendHealth, BackendService } from '../services/backendService';
import { SessionCache } from '../services/sessionCache';
import { preloadEmotionSprites } from '../services/spriteCatalog';
import type {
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

const newPomoMsgId = () => `pomo_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

interface UsePomodoroParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  sessionId: string;
  personaId: string;
  sessionIdRef: MutableRefObject<string>;
  mountedRef: MutableRefObject<boolean>;
  history: ChatMessage[];
  backendHealth: BackendHealth | null;
  apiKey: string;
  currentModel: string;
  llmSettings: LLMFallbackSettings;
  langOpts: { lang: AppLanguage; canonicalVoice: boolean };
  setCurrentSubtitle: Dispatch<SetStateAction<string>>;
  setCurrentEmotion: Dispatch<SetStateAction<Emotion>>;
  setCurrentPose: Dispatch<SetStateAction<CharacterPose>>;
  setCurrentCamera: Dispatch<SetStateAction<CameraFraming | undefined>>;
  setAffectState: Dispatch<SetStateAction<AffectState | null>>;
  setHistory: Dispatch<SetStateAction<ChatMessage[]>>;
  setSessions: Dispatch<SetStateAction<CallSession[]>>;
  speak: (text: string, emotion?: string, ttsResponse?: string) => void;
}

export function usePomodoro({
  callState,
  sessionId,
  personaId,
  sessionIdRef,
  mountedRef,
  history,
  backendHealth,
  apiKey,
  currentModel,
  llmSettings,
  langOpts,
  setCurrentSubtitle,
  setCurrentEmotion,
  setCurrentPose,
  setCurrentCamera,
  setAffectState,
  setHistory,
  setSessions,
  speak,
}: UsePomodoroParams) {
  const [state, setState] = useState<PomodoroState>(() => createPomodoroState('25/5'));

  const latestRef = useRef({
    callState,
    sessionId,
    personaId,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    speak,
  });
  latestRef.current = {
    callState,
    sessionId,
    personaId,
    history,
    backendHealth,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    speak,
  };

  const announceTransition = useCallback(
    async (transition: 'to_break' | 'to_focus') => {
      const snap = latestRef.current;
      if (snap.callState !== 'connected') return;
      const event: AutonomousEventType =
        transition === 'to_break' ? 'pomodoro_break' : 'pomodoro_focus_start';

      const fallbackText =
        transition === 'to_break'
          ? snap.langOpts.lang === 'en'
            ? 'Focus block complete! Step away for a few minutes, stretch, and hydrate.'
            : snap.langOpts.lang === 'ja'
              ? '集中ブロックお疲れさま！少し目を休めて水分補給してね。'
              : 'Bloco de foco concluído! Aproveite a pausa para beber água e descansar os olhos.'
          : snap.langOpts.lang === 'en'
            ? "Break's over — ready for the next focus block?"
            : snap.langOpts.lang === 'ja'
              ? '休憩終了だよ。次の集中ブロックを始めよう。'
              : 'Pausa encerrada — hora de voltar para o próximo bloco de foco.';

      let text = fallbackText;
      let emotion: Emotion = transition === 'to_break' ? 'happy' : 'wink';
      let pose: CharacterPose = 'default';
      let camera: CameraFraming | undefined;
      let ttsResponse: string | undefined;

      if (snap.backendHealth) {
        try {
          const res = await BackendService.queryTurn({
            message: `[${event.toUpperCase()}]`,
            sessionId: snap.sessionId,
            personaId: snap.personaId,
            apiKey: snap.apiKey,
            history: snap.history,
            selectedModel: snap.currentModel,
            ...snap.llmSettings,
            ...snap.langOpts,
            systemEvent: event,
          });
          if (!mountedRef.current || sessionIdRef.current !== snap.sessionId) return;
          if (!res.isError && res.response) {
            text = res.response;
            emotion = res.emotion || emotion;
            pose = res.pose || pose;
            camera = res.camera;
            ttsResponse = res.ttsResponse;
            if (res.affectState) setAffectState(res.affectState);
          }
        } catch {
          // Fall back silently to local message
        }
      }

      if (!mountedRef.current) return;
      preloadEmotionSprites(emotion, pose, camera);
      setCurrentSubtitle(text);
      setCurrentEmotion(emotion);
      setCurrentPose(pose);
      setCurrentCamera(camera);

      const msg: ChatMessage = {
        id: newPomoMsgId(),
        sender: 'amadeus',
        content: text,
        timestamp: Date.now(),
        emotion,
        pose,
        camera,
        ttsResponse,
      };
      setHistory((prev) => {
        if (sessionIdRef.current !== snap.sessionId) return prev;
        const updated = [...prev, msg];
        SessionCache.saveActiveSession(snap.sessionId, updated);
        return updated;
      });
      setSessions(SessionCache.getSessionLogs());
      snap.speak(text, emotion, ttsResponse);
    },
    [
      mountedRef,
      sessionIdRef,
      setAffectState,
      setCurrentCamera,
      setCurrentEmotion,
      setCurrentPose,
      setCurrentSubtitle,
      setHistory,
      setSessions,
    ],
  );

  // 1-second zero-token countdown tick
  useEffect(() => {
    if (state.phase === 'idle' || state.isPaused) return;
    const timer = window.setInterval(() => {
      setState((prev) => {
        if (prev.phase === 'idle' || prev.isPaused) return prev;
        if (prev.remainingSec > 1) {
          return { ...prev, remainingSec: prev.remainingSec - 1 };
        }
        const { next, transition } = advancePomodoroPhase(prev);
        void announceTransition(transition);
        return next;
      });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [state.phase, state.isPaused, announceTransition]);

  const start = useCallback(() => {
    setState((prev) =>
      prev.phase === 'idle' ? startPomodoroFocus(prev) : { ...prev, isPaused: false },
    );
  }, []);

  const togglePause = useCallback(() => {
    setState((prev) =>
      prev.phase === 'idle' ? startPomodoroFocus(prev) : { ...prev, isPaused: !prev.isPaused },
    );
  }, []);

  const skip = useCallback(() => {
    setState((prev) => {
      if (prev.phase === 'idle') return startPomodoroFocus(prev);
      const { next, transition } = advancePomodoroPhase(prev);
      void announceTransition(transition);
      return next;
    });
  }, [announceTransition]);

  const reset = useCallback(() => {
    setState((prev) => createPomodoroState(prev.presetId));
  }, []);

  const selectPreset = useCallback((presetId: PomodoroPresetId) => {
    setState(createPomodoroState(presetId));
  }, []);

  const formattedClock = formatPomodoroClock(state.remainingSec);
  const isActive = state.phase !== 'idle';
  const isFocusActive = state.phase === 'focus' && !state.isPaused;

  return {
    state,
    formattedClock,
    isActive,
    isFocusActive,
    start,
    togglePause,
    skip,
    reset,
    selectPreset,
  };
}
