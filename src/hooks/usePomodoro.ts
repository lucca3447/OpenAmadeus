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
  const [hookState, setHookState] = useState<{
    timer: PomodoroState;
    transitionSeq: number;
    lastTransition: 'to_break' | 'to_focus' | null;
  }>(() => ({
    timer: createPomodoroState('25/5'),
    transitionSeq: 0,
    lastTransition: null,
  }));
  const state = hookState.timer;
  const handledTransitionSeqRef = useRef(0);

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
              : snap.langOpts.lang === 'zh'
                ? '这一轮专注完成了！先离开屏幕几分钟，喝口水活动一下吧。'
                : 'Bloco de foco concluído! Aproveite a pausa para beber água e descansar os olhos.'
          : snap.langOpts.lang === 'en'
            ? "Break's over — ready for the next focus block?"
            : snap.langOpts.lang === 'ja'
              ? '休憩終了だよ。次の集中ブロックを始めよう。'
              : snap.langOpts.lang === 'zh'
                ? '休息结束了，准备好开始下一轮专注了吗？'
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

  // Fire transition announcement once per committed phase change (never inside setState updaters)
  useEffect(() => {
    if (!hookState.lastTransition || hookState.transitionSeq <= handledTransitionSeqRef.current) {
      return;
    }
    handledTransitionSeqRef.current = hookState.transitionSeq;
    void announceTransition(hookState.lastTransition);
  }, [hookState.transitionSeq, hookState.lastTransition, announceTransition]);

  // 1-second zero-token countdown tick
  useEffect(() => {
    if (state.phase === 'idle' || state.isPaused) return;
    const timer = window.setInterval(() => {
      setHookState((prev) => {
        if (prev.timer.phase === 'idle' || prev.timer.isPaused) return prev;
        if (prev.timer.remainingSec > 1) {
          return {
            ...prev,
            timer: { ...prev.timer, remainingSec: prev.timer.remainingSec - 1 },
          };
        }
        const { next, transition } = advancePomodoroPhase(prev.timer);
        return {
          timer: next,
          transitionSeq: prev.transitionSeq + 1,
          lastTransition: transition,
        };
      });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [state.phase, state.isPaused]);

  const start = useCallback(() => {
    setHookState((prev) => ({
      ...prev,
      timer:
        prev.timer.phase === 'idle'
          ? startPomodoroFocus(prev.timer)
          : { ...prev.timer, isPaused: false },
    }));
  }, []);

  const togglePause = useCallback(() => {
    setHookState((prev) => ({
      ...prev,
      timer:
        prev.timer.phase === 'idle'
          ? startPomodoroFocus(prev.timer)
          : { ...prev.timer, isPaused: !prev.timer.isPaused },
    }));
  }, []);

  const skip = useCallback(() => {
    setHookState((prev) => {
      if (prev.timer.phase === 'idle') {
        return { ...prev, timer: startPomodoroFocus(prev.timer) };
      }
      const { next, transition } = advancePomodoroPhase(prev.timer);
      return {
        timer: next,
        transitionSeq: prev.transitionSeq + 1,
        lastTransition: transition,
      };
    });
  }, []);

  const reset = useCallback(() => {
    setHookState((prev) => ({ ...prev, timer: createPomodoroState(prev.timer.presetId) }));
  }, []);

  const selectPreset = useCallback((presetId: PomodoroPresetId) => {
    setHookState((prev) => ({ ...prev, timer: createPomodoroState(presetId) }));
  }, []);

  const formattedClock = formatPomodoroClock(state.remainingSec);
  const isActive = state.phase !== 'idle';
  const isFocusActive = state.phase === 'focus' && !state.isPaused;

  // Event-driven sync of Pomodoro focus/break state into backend WorldStateBuffer Attention Gate (zero polling)
  useEffect(() => {
    if (!backendHealth) return;
    const mappedPhase: 'idle' | 'focus' | 'break' =
      state.phase === 'focus' ? 'focus' : state.phase === 'idle' ? 'idle' : 'break';
    void BackendService.syncAttentionGate({
      pomodoroRunning: isActive && !state.isPaused,
      pomodoroPhase: mappedPhase,
    });
  }, [backendHealth, isActive, state.isPaused, state.phase]);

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
