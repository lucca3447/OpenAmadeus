import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  AffectState,
  CameraFraming,
  CharacterPose,
  ChatMessage,
  Emotion,
  PendingToolApproval,
  PersonaProfile,
  ToolExecutionEvent,
  CallSession,
  MemoryItem,
  SettingsSectionId,
  ClientTurnTelemetry,
} from './types/amadeus';
import { MemoryService } from './services/memoryService';
import { AIService, OFFLINE_MODEL_ID } from './services/aiService';
import { BackendService, BackendHealth } from './services/backendService';
import { SpeechService, type SentenceSpeaker } from './services/speechService';
import { CallHeader } from './components/CallHeader';
import { AmadeusSpriteView } from './components/AmadeusSpriteView';
import { preloadPrimarySprites, preloadEmotionSprites } from './services/spriteCatalog';
import { AudioOscilloscope } from './components/AudioOscilloscope';
import { SubtitleBox } from './components/SubtitleBox';
import { ControlBar } from './components/ControlBar';
import { IncomingCallScreen } from './components/IncomingCallScreen';
import { LabBackground } from './components/LabBackground';
import { AppSidebar } from './components/AppSidebar';
import { ChatFeedStream } from './components/ChatFeedStream';
import { CompanionPanel } from './components/CompanionPanel';
import { PromptBar } from './components/PromptBar';
import { ToolApprovalCard } from './components/ToolApprovalCard';
import { Phone, MicOff, X, Sparkles } from 'lucide-react';
import { normalizeAppLang } from './i18n';
import { usePersistedSettings } from './hooks/usePersistedSettings';
import { useToolApprovals } from './hooks/useToolApprovals';
import { useIdleInitiative } from './hooks/useIdleInitiative';
import { useVoiceInput } from './hooks/useVoiceInput';

const MemoryInspectorModal = React.lazy(() =>
  import('./components/MemoryInspectorModal').then((m) => ({ default: m.MemoryInspectorModal }))
);
const SettingsModal = React.lazy(() =>
  import('./components/SettingsModal').then((m) => ({ default: m.SettingsModal }))
);
const LegalNoticeModal = React.lazy(() =>
  import('./components/LegalNoticeModal').then((m) => ({ default: m.LegalNoticeModal }))
);

const newId = () => `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

export const App: React.FC = () => {
  const [callState, setCallState] = useState<'incoming' | 'connected' | 'disconnected'>('incoming');
  const activeTurnIdRef = useRef(0);
  const mountedRef = useRef(true);
  const lastUserSentRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });
  const leadTransitionTimerRef = useRef<number | null>(null);
  const idleStageRef = useRef<number>(0);
  const idleTimerRef = useRef<number | null>(null);

  const [backendHealth, setBackendHealth] = useState<BackendHealth | null>(null);
  const [persona, setPersona] = useState<PersonaProfile>(() => MemoryService.getPersona('kurisu'));
  const [currentEmotion, setCurrentEmotion] = useState<Emotion>('neutral');
  const [currentPose, setCurrentPose] = useState<CharacterPose>('default');
  const [currentCamera, setCurrentCamera] = useState<CameraFraming | undefined>(undefined);
  const [memoryPulse, setMemoryPulse] = useState<number>(0);
  const [recalledMemoryIds, setRecalledMemoryIds] = useState<string[]>([]);
  const [learnedNotification, setLearnedNotification] = useState<string | null>(null);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const [affectState, setAffectState] = useState<AffectState | null>(null);

  // Read active session ONCE on boot instead of 3 separate localStorage parses
  const bootSessionRef = useRef<{ sessionId: string; messages: ChatMessage[] } | null>(null);
  if (bootSessionRef.current === null) {
    bootSessionRef.current = MemoryService.getActiveSession();
  }
  const [sessionId, setSessionId] = useState<string>(bootSessionRef.current.sessionId);
  const sessionIdRef = useRef<string>(sessionId);
  sessionIdRef.current = sessionId;
  const [history, setHistory] = useState<ChatMessage[]>(bootSessionRef.current.messages);
  const [sessions, setSessions] = useState<CallSession[]>(() => MemoryService.getSessionLogs());
  const [currentSubtitle, setCurrentSubtitle] = useState<string>(() => {
    const msgs = bootSessionRef.current?.messages || [];
    const lastMsg = [...msgs].reverse().find((m) => m.sender === 'amadeus');
    return lastMsg ? lastMsg.content : '';
  });

  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [isSpeaking, setIsSpeaking] = useState<boolean>(false);
  const [ttfaMs, setTtfaMs] = useState<number | null>(null);
  const [lastTurnTelemetry, setLastTurnTelemetry] = useState<ClientTurnTelemetry | null>(null);
  const [turnTelemetryHistory, setTurnTelemetryHistory] = useState<ClientTurnTelemetry[]>([]);

  // Modal states
  const [isMemoryModalOpen, setIsMemoryModalOpen] = useState(false);
  const [isSettingsModalOpen, setIsSettingsModalOpen] = useState(false);
  const [settingsSection, setSettingsSection] = useState<SettingsSectionId>('cortex');
  const [isLegalModalOpen, setIsLegalModalOpen] = useState(false);

  const settings = usePersistedSettings({
    backendHealth,
    affectState,
    setIsSpeaking,
    setTtfaMs,
    setErrorNotice,
  });

  const {
    viewMode,
    isSidebarOpen,
    setIsSidebarOpen,
    apiKey,
    aiStatus,
    setAiStatus,
    llmSettings,
    voiceSettings,
    defaultCamera,
    scanlines,
    showEmotionHud,
    uiLang,
    convLang,
    t,
    canonicalJp,
    langOpts,
    serverLlmProvider,
    hasLlmKey,
    modelOptions,
    modelNotice,
    setModelNotice,
    currentModel,
    setCurrentModel,
    handleSaveLlmSettings,
    handleSelectModel,
    handleSaveDefaultCamera,
    handleSwitchViewMode,
    handleToggleSidebar,
    handleSaveApiKey,
    handleSaveVoiceSettings,
    handleToggleScanlines,
    handleToggleEmotionHud,
    handleToggleStream,
    handleToggleMicMode,
    handleSelectUiLang,
    handleSelectConvLang,
    buildSpeakOptions,
    getConvSpeakFallback,
    speak,
  } = settings;

  const {
    activeToolStatus,
    setActiveToolStatus,
    sessionPendingApprovals,
    setSessionPendingApprovals,
    hydrateCognitiveState,
    handleDismissApproval,
    handleApproveTool,
    handleRejectTool,
  } = useToolApprovals({
    sessionId,
    sessionIdRef,
    mountedRef,
    convLang,
    history,
    setHistory,
    setSessions,
    setAffectState,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    speak,
  });

  // Auto-dismiss real-time learning toast after 5s
  useEffect(() => {
    if (!learnedNotification) return;
    const id = window.setTimeout(() => setLearnedNotification(null), 5000);
    return () => window.clearTimeout(id);
  }, [learnedNotification]);

  // Unified turn/stream/timer reset (replaces 4× duplicated teardown blocks)
  const resetActiveTurn = useCallback((stopMic = false) => {
    activeTurnIdRef.current += 1;
    BackendService.cancelChatStream();
    idleStageRef.current = 0;
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }
    if (leadTransitionTimerRef.current !== null) {
      window.clearTimeout(leadTransitionTimerRef.current);
      leadTransitionTimerRef.current = null;
    }
    SpeechService.stopSpeaking();
    if (stopMic) SpeechService.stopListening(true);
    setIsSpeaking(false);
    setIsProcessing(false);
    setActiveToolStatus(null);
    setErrorNotice(null);
  }, [setActiveToolStatus]);

  const handleOpenSettingsWithSection = useCallback((section: SettingsSectionId = 'cortex') => {
    setSettingsSection(section);
    setIsSettingsModalOpen(true);
  }, []);

  const handleStopSpeaking = useCallback(() => {
    SpeechService.stopSpeaking();
    setIsSpeaking(false);
  }, []);

  const refreshPersonaMemories = useCallback(async (precheckedHealth?: BackendHealth | null) => {
    const health = precheckedHealth !== undefined ? precheckedHealth : await BackendService.checkHealth();
    if (!mountedRef.current) return;
    setBackendHealth(health);
    if (health) {
      const remoteMemories = await BackendService.getMemories();
      if (!mountedRef.current) return;
      if (remoteMemories.length > 0) {
        const localCanonical = new Map(
          MemoryService.getPersona('kurisu').memories.map((m) => [m.id, m.triggerKeywords])
        );
        const hydrated = remoteMemories.map((m) => ({
          ...m,
          triggerKeywords:
            m.triggerKeywords && m.triggerKeywords.length > 0
              ? m.triggerKeywords
              : localCanonical.get(m.id) || [],
        }));
        setPersona((prev) => ({ ...prev, memories: hydrated }));
        return;
      }
    }
    setPersona(MemoryService.getPersona('kurisu'));
  }, []);

  // Boot health check, sprite preload & session sync
  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    preloadPrimarySprites('closeup');
    BackendService.checkHealth().then((health) => {
      if (cancelled || !mountedRef.current) return;
      setBackendHealth(health);
      if (health) {
        const bootSessionId = sessionIdRef.current;
        void refreshPersonaMemories(health);
        let bootLang = 'pt';
        try {
          bootLang = localStorage.getItem('amadeus_ui_lang') || 'pt';
        } catch {}
        void hydrateCognitiveState(normalizeAppLang(bootLang), bootSessionId);
        BackendService.listSessions().then((remoteSessions) => {
          if (cancelled || !mountedRef.current) return;
          if (remoteSessions && remoteSessions.length > 0) {
            const localLogs = MemoryService.getSessionLogs();
            const mergedMap = new Map<string, CallSession>();
            remoteSessions.forEach((s) => mergedMap.set(s.id, s));
            localLogs.forEach((s) => mergedMap.set(s.id, s));
            const merged = Array.from(mergedMap.values()).sort(
              (a, b) => (b.endedAt || b.startedAt || 0) - (a.endedAt || a.startedAt || 0)
            );
            try {
              localStorage.setItem('amadeus_sessions_log', JSON.stringify(merged.slice(0, 30)));
            } catch {}
            setSessions(merged.slice(0, 30));
          }
        });
      }
    });
    return () => {
      cancelled = true;
      mountedRef.current = false;
      activeTurnIdRef.current += 1;
      BackendService.cancelChatStream();
      SpeechService.stopSpeaking();
      SpeechService.stopListening(true);
      if (leadTransitionTimerRef.current !== null) {
        window.clearTimeout(leadTransitionTimerRef.current);
        leadTransitionTimerRef.current = null;
      }
      if (idleTimerRef.current !== null) {
        window.clearTimeout(idleTimerRef.current);
        idleTimerRef.current = null;
      }
    };
  }, [refreshPersonaMemories, hydrateCognitiveState]);

  // Process user input
  const handleSendMessage = async (text: string) => {
    const cleanInput = text.trim();
    if (!cleanInput) return;
    const nowMs = Date.now();
    if (isProcessing && cleanInput === lastUserSentRef.current.text && nowMs - lastUserSentRef.current.at < 1200) {
      return;
    }
    lastUserSentRef.current = { text: cleanInput, at: nowMs };
    const turnId = ++activeTurnIdRef.current;
    const turnSessionId = sessionId;

    if (leadTransitionTimerRef.current !== null) {
      window.clearTimeout(leadTransitionTimerRef.current);
      leadTransitionTimerRef.current = null;
    }
    idleStageRef.current = 0;
    if (idleTimerRef.current !== null) {
      window.clearTimeout(idleTimerRef.current);
      idleTimerRef.current = null;
    }

    const matched = MemoryService.matchMemories(cleanInput, persona);
    SpeechService.stopSpeaking();
    setIsSpeaking(false);
    setLearnedNotification(null);

    const userMessage: ChatMessage = {
      id: newId(),
      sender: 'user',
      content: cleanInput,
      timestamp: nowMs,
    };

    const nextHistory = [...history, userMessage];
    setHistory((prev) => {
      const updated = [...prev, userMessage];
      MemoryService.saveActiveSession(turnSessionId, updated);
      return updated;
    });
    setSessions(MemoryService.getSessionLogs());
    setErrorNotice(null);
    setActiveToolStatus(null);
    setIsProcessing(true);
    const preReaction = AIService.inferListeningReaction(cleanInput);
    setCurrentEmotion(preReaction.emotion);
    setCurrentPose(preReaction.pose);
    if (preReaction.camera) setCurrentCamera(preReaction.camera);

    const turnSttMs = SpeechService.consumeLastSttMs();
    const turnTs = Date.now();
    const speakOpts = buildSpeakOptions();
    const fillerVariant = Math.floor(Math.random() * 3);
    let shouldWarmFillerOnEnd = false;
    const baseSpeakOnEnd = speakOpts.onEnd;
    speakOpts.onEnd = () => {
      baseSpeakOnEnd?.();
      if (shouldWarmFillerOnEnd) {
        shouldWarmFillerOnEnd = false;
        void SpeechService.warmFillerCache(speakOpts, fillerVariant);
      }
    };
    speakOpts.onMetrics = (audioMetrics) => {
      if (activeTurnIdRef.current !== turnId) return;
      setLastTurnTelemetry((prev) =>
        prev && prev.timestamp === turnTs ? { ...prev, audio: audioMetrics } : prev
      );
    };
    const isTurnActive = () =>
      mountedRef.current && activeTurnIdRef.current === turnId && sessionIdRef.current === turnSessionId;
    const speaker: SentenceSpeaker | null =
      voiceSettings.enabled && voiceSettings.autoSpeak ? SpeechService.createSentenceSpeaker(speakOpts) : null;
    const sentAt = performance.now();
    const aiMsgId = newId();
    let streamedAny = false;
    let streamDone = false;
    let streamedToolEvents: ToolExecutionEvent[] = [];
    let streamedApprovals: PendingToolApproval[] = [];
    const mergeApprovals = (
      existing: PendingToolApproval[] | undefined,
      incoming: PendingToolApproval[]
    ): PendingToolApproval[] | undefined => {
      const merged = new Map<string, PendingToolApproval>();
      for (const item of incoming) merged.set(item.id, item);
      for (const prevItem of existing || []) {
        const cur = merged.get(prevItem.id);
        if (!cur || (cur.status === 'pending' && prevItem.status !== 'pending')) {
          merged.set(prevItem.id, prevItem);
        }
      }
      return merged.size > 0 ? Array.from(merged.values()) : undefined;
    };
    let ttfaLogged = false;
    let measuredTtfaMs: number | null = null;
    setLastTurnTelemetry({ timestamp: turnTs, e2eTtfaMs: null, sttMs: turnSttMs, backend: null, audio: { underruns: 0 } });
    let subtitleText = '';
    let accumulatedTtsText = '';
    let fullStreamResponse = '';
    let fullStreamTts = '';
    let currentMeta: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming; recalledIds?: string[] } = {
      emotion: 'neutral',
      pose: 'default',
      camera: 'closeup',
    };

    let fillerTimer: number | null = null;
    let fillerTriggered = false;
    let fillerCancelled = false;
    const fillerCtrl = new AbortController();
    const cancelPendingFiller = () => {
      fillerCancelled = true;
      if (fillerTimer !== null) {
        window.clearTimeout(fillerTimer);
        fillerTimer = null;
      }
      fillerCtrl.abort();
    };
    const scheduleFiller = (delayMs: number) => {
      if (!speaker || !voiceSettings.microFillersEnabled || fillerTriggered || fillerCancelled || streamedAny) return;
      if (fillerTimer !== null) window.clearTimeout(fillerTimer);
      fillerTimer = window.setTimeout(() => {
        fillerTimer = null;
        if (fillerTriggered || fillerCancelled || streamedAny) return;
        fillerTriggered = true;
        SpeechService.fetchCachedFiller(speakOpts, fillerVariant, fillerCtrl.signal)
          .then((res) => {
            if (res && !fillerCancelled && !streamedAny) {
              speaker.enqueueCachedResponse(res);
            }
          })
          .catch(() => {});
      }, delayMs);
    };
    scheduleFiller(1200);

    try {
      const result = await AIService.queryAmadeus(
        text,
        persona,
        matched,
        apiKey,
        nextHistory,
        sessionId,
        currentModel,
        {
          ...llmSettings,
          ...langOpts,
          stream: {
            onToolStatus: (ev) => {
              if (!isTurnActive()) return;
              setActiveToolStatus(ev);
              streamedToolEvents = [...streamedToolEvents, ev];
              scheduleFiller(650);
            },
            onToolApprovalRequired: (appr) => {
              if (!isTurnActive()) return;
              if (!streamedApprovals.some((a) => a.id === appr.id)) {
                streamedApprovals = [...streamedApprovals, appr];
              }
              setSessionPendingApprovals((prev) =>
                prev.some((p) => p.id === appr.id) ? prev : [...prev, appr]
              );
            },
            onMeta: (m) => {
              if (!isTurnActive()) return;
              currentMeta = { ...currentMeta, emotion: m.emotion, pose: m.pose, camera: m.camera };
              speakOpts.emotion = m.emotion;
              preloadEmotionSprites(m.emotion, m.pose || 'default', m.camera);
              setCurrentEmotion(m.emotion);
              if (m.pose) setCurrentPose(m.pose);
              if (m.camera) setCurrentCamera(m.camera);
            },
            onSentence: (sentence, _index, visual, ttsText) => {
              if (!isTurnActive() || (!sentence && !ttsText)) return;
              cancelPendingFiller();
              streamedAny = true;
              if (ttsText) {
                accumulatedTtsText = accumulatedTtsText ? `${accumulatedTtsText} ${ttsText}` : ttsText;
              }
              if (visual?.emotion) {
                preloadEmotionSprites(visual.emotion, visual.pose || currentMeta.pose || 'default', visual.camera || currentMeta.camera);
              }
              const reveal = () => {
                if (!isTurnActive()) return;
                setIsProcessing(false);
                if (visual?.emotion) {
                  currentMeta = {
                    ...currentMeta,
                    emotion: visual.emotion,
                    pose: visual.pose || currentMeta.pose,
                    camera: visual.camera || currentMeta.camera,
                  };
                  setCurrentEmotion(visual.emotion);
                  if (visual.pose) setCurrentPose(visual.pose);
                  if (visual.camera) setCurrentCamera(visual.camera);
                }
                if (sentence) {
                  subtitleText = subtitleText ? `${subtitleText} ${sentence}` : sentence;
                  setCurrentSubtitle(subtitleText);
                }
                if (!ttfaLogged) {
                  ttfaLogged = true;
                  const ms = Math.round(performance.now() - sentAt);
                  measuredTtfaMs = ms;
                  setTtfaMs(ms);
                  setLastTurnTelemetry((prev) =>
                    prev && prev.timestamp === turnTs
                      ? { ...prev, e2eTtfaMs: ms, audio: SpeechService.getLastAudioMetrics() }
                      : prev
                  );
                  console.info(`[OpenAmadeus] ttfa_ms=${ms}`);
                }
                setHistory((prev) => {
                  if (!isTurnActive()) return prev;
                  const existing = prev.find((m) => m.id === aiMsgId);
                  const mergedToolEvents =
                    existing?.toolEvents && existing.toolEvents.length > 0
                      ? existing.toolEvents
                      : (streamedToolEvents.length > 0 ? streamedToolEvents : undefined);
                  const mergedApprovals = mergeApprovals(existing?.pendingApprovals, streamedApprovals);
                  const partialMsg: ChatMessage = {
                    id: aiMsgId,
                    sender: 'amadeus',
                    content: streamDone ? (fullStreamResponse || subtitleText) : subtitleText,
                    timestamp: existing?.timestamp ?? Date.now(),
                    emotion: streamDone && existing ? existing.emotion : currentMeta.emotion,
                    pose: streamDone && existing ? existing.pose : currentMeta.pose,
                    camera: streamDone && existing ? existing.camera : currentMeta.camera,
                    recalledMemories: currentMeta.recalledIds ?? matched.map((m: MemoryItem) => m.id),
                    ttsResponse:
                      streamDone ? (fullStreamTts || accumulatedTtsText || undefined) : (accumulatedTtsText || undefined),
                    toolEvents: mergedToolEvents,
                    pendingApprovals: mergedApprovals,
                  };
                  const nextList = existing
                    ? prev.map((m) => (m.id === aiMsgId ? partialMsg : m))
                    : [...prev, partialMsg];
                  MemoryService.saveActiveSession(turnSessionId, nextList);
                  return nextList;
                });
              };
              if (canonicalJp) {
                if (ttsText) {
                  if (speaker) speaker.enqueue(ttsText, reveal, visual?.emotion);
                  else reveal();
                } else if (accumulatedTtsText) {
                  if (speaker) speaker.enqueue('', reveal, visual?.emotion);
                  else reveal();
                } else {
                  if (speaker) speaker.enqueue(sentence, reveal, visual?.emotion, getConvSpeakFallback());
                  else reveal();
                }
              } else {
                if (speaker) speaker.enqueue(sentence, reveal, visual?.emotion);
                else reveal();
              }
            },
          },
        }
      );

      if (result.aborted || !isTurnActive()) {
        speaker?.cancel();
        return;
      }

      if (!speaker) {
        streamDone = true;
      }
      if (result.toolEvents && result.toolEvents.length > 0) streamedToolEvents = result.toolEvents;
      if (result.pendingApprovals && result.pendingApprovals.length > 0) streamedApprovals = result.pendingApprovals;

      const finalEntry: ClientTurnTelemetry = {
        timestamp: turnTs,
        e2eTtfaMs: measuredTtfaMs ?? Math.round(performance.now() - sentAt),
        sttMs: turnSttMs,
        backend: result.metrics ?? null,
        audio: SpeechService.getLastAudioMetrics(),
      };
      setLastTurnTelemetry(finalEntry);
      setTurnTelemetryHistory((prev) => [...prev.slice(-19), finalEntry]);

      const finalRecalledIds = result.recalledMemories ?? matched.map((m: MemoryItem) => m.id);
      setRecalledMemoryIds(finalRecalledIds);
      if (finalRecalledIds.length > 0) setMemoryPulse((p) => p + 1);
      if (result.affectState) setAffectState(result.affectState);
      if (result.pendingApprovals && result.pendingApprovals.length > 0) {
        setSessionPendingApprovals((prev) => {
          const map = new Map(prev.map((a) => [a.id, a]));
          result.pendingApprovals!.forEach((a) => map.set(a.id, a));
          return Array.from(map.values());
        });
      }

      setAiStatus(result.status);
      if (!streamedAny) setCurrentSubtitle(result.response);
      if (leadTransitionTimerRef.current !== null) {
        window.clearTimeout(leadTransitionTimerRef.current);
        leadTransitionTimerRef.current = null;
      }

      const finalPose = result.pose || 'default';
      currentMeta = { ...currentMeta, recalledIds: finalRecalledIds };
      if (!streamedAny) {
        currentMeta = { emotion: result.emotion, pose: result.pose, camera: result.camera, recalledIds: finalRecalledIds };
        if (result.leadEmotion && (result.leadEmotion !== result.emotion || (result.leadPose && result.leadPose !== finalPose))) {
          const initialPose = result.leadPose || 'default';
          preloadEmotionSprites(result.leadEmotion, initialPose, result.camera);
          preloadEmotionSprites(result.emotion, finalPose, result.camera);
          setCurrentEmotion(result.leadEmotion);
          setCurrentPose(initialPose);
          setCurrentCamera(result.camera);
          leadTransitionTimerRef.current = window.setTimeout(() => {
            leadTransitionTimerRef.current = null;
            if (!isTurnActive()) return;
            setCurrentEmotion(result.emotion);
            setCurrentPose(finalPose);
            setCurrentCamera(result.camera);
          }, 1500);
        } else {
          setCurrentEmotion(result.emotion);
          setCurrentPose(finalPose);
          setCurrentCamera(result.camera);
        }
      }

      if (result.decommissionNotice) setModelNotice(result.decommissionNotice);
      if (
        result.fallbackModel &&
        result.fallbackModel !== currentModel &&
        modelOptions.some((m) => m.id === result.fallbackModel)
      ) {
        setCurrentModel(result.fallbackModel);
        try {
          localStorage.setItem('amadeus_selected_model', result.fallbackModel);
        } catch {}
      }

      if (result.isError) {
        cancelPendingFiller();
        speaker?.cancel();
        setErrorNotice(result.response);
        setCurrentEmotion('worried');
        setCurrentPose('default');
        return;
      }

      if (result.streamError) {
        setErrorNotice(result.streamError);
      }

      if (voiceSettings.microFillersEnabled && streamedAny) {
        if (speaker) shouldWarmFillerOnEnd = true;
        else void SpeechService.warmFillerCache(speakOpts, fillerVariant);
      }

      if (result.learnedMemory) {
        if (result.learnedMemory.id) {
          await refreshPersonaMemories(backendHealth);
          if (!isTurnActive()) return;
        } else {
          MemoryService.addMemory(persona.id, {
            category: 'user',
            title: result.learnedMemory.title,
            triggerKeywords: [result.learnedMemory.title.toLowerCase()],
            content: result.learnedMemory.content,
            emotionalWeight: result.learnedMemory.emotionalWeight || 'Factual',
            source: 'learned',
          });
          setPersona(MemoryService.getPersona(persona.id));
        }
        setLearnedNotification(`${t.appNotices.learnedToastPrefix}: "${result.learnedMemory.title}"`);
      }

      preloadEmotionSprites(result.emotion, result.pose, result.camera);

      if (streamedAny) {
        fullStreamResponse = result.response || subtitleText;
        fullStreamTts = result.ttsResponse || accumulatedTtsText;
        currentMeta = {
          emotion: result.emotion,
          pose: result.pose,
          camera: result.camera,
          recalledIds: finalRecalledIds,
        };
        const finalizeStreamedTurn = () => {
          streamDone = true;
          if (!mountedRef.current || sessionIdRef.current !== turnSessionId) return;
          if (activeTurnIdRef.current === turnId) {
            setCurrentEmotion(result.emotion);
            if (result.pose) setCurrentPose(result.pose);
            if (result.camera) setCurrentCamera(result.camera);
            if (fullStreamResponse) setCurrentSubtitle(fullStreamResponse);
          }
          if (fullStreamResponse) {
            setHistory((prev) => {
              if (!mountedRef.current || sessionIdRef.current !== turnSessionId) return prev;
              const existing = prev.find((m) => m.id === aiMsgId);
              const finalMsg: ChatMessage = {
                id: aiMsgId,
                sender: 'amadeus',
                content: fullStreamResponse,
                timestamp: existing?.timestamp ?? Date.now(),
                emotion: result.emotion,
                pose: result.pose,
                camera: result.camera,
                recalledMemories: finalRecalledIds,
                ttsResponse: fullStreamTts || undefined,
                toolEvents:
                  result.toolEvents && result.toolEvents.length > 0
                    ? result.toolEvents
                    : existing?.toolEvents,
                pendingApprovals: mergeApprovals(existing?.pendingApprovals, streamedApprovals),
              };
              const syncedHistory = existing
                ? prev.map((m) => (m.id === aiMsgId ? finalMsg : m))
                : [...prev, finalMsg];
              MemoryService.saveActiveSession(turnSessionId, syncedHistory);
              return syncedHistory;
            });
          }
          setSessions(MemoryService.getSessionLogs());
        };
        if (speaker) {
          speaker.end(finalizeStreamedTurn);
        } else {
          finalizeStreamedTurn();
        }
      } else {
        speaker?.cancel();
        const aiMessage: ChatMessage = {
          id: aiMsgId,
          sender: 'amadeus',
          content: result.response,
          timestamp: Date.now(),
          emotion: result.emotion,
          pose: result.pose,
          camera: result.camera,
          recalledMemories: finalRecalledIds,
          ttsResponse: result.ttsResponse,
          toolEvents: result.toolEvents && result.toolEvents.length > 0 ? result.toolEvents : undefined,
          pendingApprovals: result.pendingApprovals && result.pendingApprovals.length > 0 ? result.pendingApprovals : undefined,
        };
        setHistory((prev) => {
          if (!isTurnActive()) return prev;
          const updatedHistory = [...prev, aiMessage];
          MemoryService.saveActiveSession(turnSessionId, updatedHistory);
          return updatedHistory;
        });
        setSessions(MemoryService.getSessionLogs());
        speak(
          result.response,
          result.emotion,
          result.ttsResponse,
          false,
          voiceSettings.microFillersEnabled
            ? () => {
                void SpeechService.warmFillerCache(speakOpts, fillerVariant);
              }
            : undefined
        );
      }
    } catch (err: unknown) {
      if (!isTurnActive()) return;
      speaker?.cancel();
      console.error('Failed to query Amadeus:', err);
      const message = t.appNotices.connectionError;
      setCurrentSubtitle(message);
      setErrorNotice(message);
      setCurrentEmotion('worried');
      setCurrentPose('default');
    } finally {
      cancelPendingFiller();
      if (isTurnActive()) {
        setActiveToolStatus(null);
        setIsProcessing(false);
      }
    }
  };

  const {
    isListening,
    setIsListening,
    interimTranscript,
    setInterimTranscript,
    micError,
    setMicError,
    handleToggleMic,
  } = useVoiceInput({
    callState,
    voiceSettings,
    convLang,
    apiKey,
    isProcessing,
    anyModalOpen: isMemoryModalOpen || isSettingsModalOpen || isLegalModalOpen,
    micUnsupportedMsg: t.appNotices.micUnsupported,
    onTranscript: handleSendMessage,
    setCurrentEmotion,
  });

  useIdleInitiative({
    callState,
    sessionId,
    sessionIdRef,
    activeTurnIdRef,
    mountedRef,
    idleStageRef,
    idleTimerRef,
    history,
    persona,
    apiKey,
    currentModel,
    llmSettings,
    langOpts,
    isProcessing,
    isSpeaking,
    isListening,
    setCurrentSubtitle,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setAffectState,
    setHistory,
    setSessions,
    speak,
  });

  const triggerCallGreeting = async (targetSessionId: string, shouldSpeak: boolean) => {
    const turnId = ++activeTurnIdRef.current;
    const isGreetingActive = () =>
      mountedRef.current && activeTurnIdRef.current === turnId && sessionIdRef.current === targetSessionId;

    const localGreet = AIService.queryOfflineAutonomousEvent('call_greeting', [], convLang);
    const initialMsgId = newId();
    const initialMsgs: ChatMessage[] = [
      {
        id: initialMsgId,
        sender: 'amadeus',
        content: localGreet.response,
        timestamp: Date.now(),
        emotion: localGreet.emotion,
        pose: localGreet.pose,
        camera: localGreet.camera,
      },
    ];
    setHistory(initialMsgs);
    setCurrentSubtitle(localGreet.response);
    setCurrentEmotion(localGreet.emotion);
    setCurrentPose(localGreet.pose);
    setCurrentCamera(localGreet.camera);
    MemoryService.saveActiveSession(targetSessionId, initialMsgs, true);
    setSessions(MemoryService.getSessionLogs());

    const canQueryOnline =
      (llmSettings.idleInitiativeMode || 'voice') !== 'off' &&
      hasLlmKey &&
      currentModel !== OFFLINE_MODEL_ID;

    if (!canQueryOnline) {
      if (shouldSpeak && isGreetingActive()) speak(localGreet.response, localGreet.emotion);
      return;
    }

    try {
      const greetStart = performance.now();
      const greetTs = Date.now();
      const result = await AIService.queryAmadeus(
        '[ATENDIMENTO]',
        persona,
        [],
        apiKey,
        [],
        targetSessionId,
        currentModel,
        { ...llmSettings, ...langOpts, systemEvent: 'call_greeting' }
      );
      if (!isGreetingActive()) return;
      if (!result.isError && result.response) {
        const greetMs = Math.round(performance.now() - greetStart);
        const greetEntry: ClientTurnTelemetry = {
          timestamp: greetTs,
          e2eTtfaMs: greetMs,
          sttMs: null,
          backend: result.metrics ?? null,
          audio: SpeechService.getLastAudioMetrics(),
        };
        setTtfaMs(greetMs);
        setLastTurnTelemetry(greetEntry);
        setTurnTelemetryHistory((prev) => [...prev.slice(-19), greetEntry]);
        const liveMsg: ChatMessage = {
          id: initialMsgId,
          sender: 'amadeus',
          content: result.response,
          timestamp: Date.now(),
          emotion: result.emotion,
          pose: result.pose || 'default',
          camera: result.camera,
          ttsResponse: result.ttsResponse,
        };
        setAiStatus(result.status);
        if (result.affectState) setAffectState(result.affectState);
        setHistory((prev) => (prev.length <= 1 ? [liveMsg] : prev));
        setCurrentSubtitle(result.response);
        setCurrentEmotion(result.emotion);
        setCurrentPose(result.pose || 'default');
        setCurrentCamera(result.camera);
        MemoryService.saveActiveSession(targetSessionId, [liveMsg], true);
        setSessions(MemoryService.getSessionLogs());
        if (shouldSpeak) speak(result.response, result.emotion, result.ttsResponse);
        return;
      }
    } catch (e) {
      if (!isGreetingActive()) return;
      console.warn('[OpenAmadeus] Dynamic call greeting fallback:', e);
    }
    if (shouldSpeak && isGreetingActive()) speak(localGreet.response, localGreet.emotion);
  };

  const handleNewSession = (skipArchive: boolean = false) => {
    resetActiveTurn(false);
    if (!skipArchive && history.length > 0) {
      MemoryService.saveActiveSession(sessionId, history, false);
      void BackendService.closeSession(sessionId);
    }
    const newSessionId = MemoryService.archiveAndStartNewSession(history, skipArchive);
    sessionIdRef.current = newSessionId;
    setSessionId(newSessionId);
    if (backendHealth) void hydrateCognitiveState(uiLang, newSessionId);
    void triggerCallGreeting(newSessionId, false);
  };

  const handleSelectSession = async (selectedId: string) => {
    if (selectedId === sessionId) return;
    const expectedFromId = sessionId;
    resetActiveTurn(false);

    if (history.length > 0) {
      MemoryService.saveActiveSession(sessionId, history, false);
      void BackendService.closeSession(sessionId);
    }

    let loaded = MemoryService.loadSession(selectedId);
    if (!loaded || loaded.length === 0) {
      loaded = await BackendService.getSessionMessages(selectedId);
      if (!mountedRef.current || sessionIdRef.current !== expectedFromId) return;
      if (loaded && loaded.length > 0) {
        MemoryService.saveActiveSession(selectedId, loaded, false);
      }
    }

    if (loaded && loaded.length > 0) {
      sessionIdRef.current = selectedId;
      setSessionId(selectedId);
      setHistory(loaded);
      setSessions(MemoryService.getSessionLogs());
      if (backendHealth) void hydrateCognitiveState(uiLang, selectedId);
      const lastAi = [...loaded].reverse().find((m) => m.sender === 'amadeus');
      if (lastAi) {
        setCurrentSubtitle(lastAi.content);
        setCurrentEmotion(lastAi.emotion || 'neutral');
        setCurrentPose(lastAi.pose || 'default');
      }
    }
  };

  const handleDeleteSession = (delId: string) => {
    MemoryService.deleteSession(delId);
    BackendService.deleteSession(delId);
    setSessions(MemoryService.getSessionLogs());
    if (sessionId === delId) {
      handleNewSession(true);
    }
  };

  const handleAcceptCall = () => {
    idleStageRef.current = 0;
    setCallState('connected');
    if (history.length === 0) {
      void triggerCallGreeting(sessionId, true);
    } else {
      const lastMsg = [...history].reverse().find((m) => m.sender === 'amadeus');
      if (lastMsg) {
        setCurrentSubtitle(lastMsg.content);
        setCurrentEmotion(lastMsg.emotion || 'neutral');
        setCurrentPose(
          lastMsg.pose || (lastMsg.emotion === 'thinking' ? 'crossed_arms' : 'default')
        );
      }
    }
  };

  const handleEndCall = () => {
    resetActiveTurn(true);
    setIsListening(false);
    setInterimTranscript('');
    if (history.length > 0) {
      void BackendService.closeSession(sessionId);
    }
    setCallState('disconnected');
  };

  if (callState === 'incoming') {
    return (
      <IncomingCallScreen
        lang={uiLang}
        persona={persona}
        onAccept={handleAcceptCall}
        onDecline={() => setCallState('disconnected')}
        scanlines={scanlines}
      />
    );
  }

  if (callState === 'disconnected') {
    return (
      <div className="relative w-full h-screen flex flex-col items-center justify-center p-6 bg-[#09090b] font-mono text-center select-none">
        <LabBackground scanlines={scanlines} />
        <div className="p-8 border border-amber-900/60 bg-[#0d0c0e]/95 max-w-md w-full space-y-5 shadow-[0_0_35px_rgba(0,0,0,0.9)] z-10">
          <div className="w-12 h-12 rounded-full border border-rose-500/60 bg-rose-950/50 text-rose-400 mx-auto flex items-center justify-center">
            <Phone className="w-6 h-6 rotate-[135deg]" />
          </div>
          <div className="engraved-heading text-rose-400 font-bold text-lg tracking-widest">
            {t.disconnected.title}
          </div>
          <div className="text-xs text-zinc-400 font-sans">{t.disconnected.desc}</div>
          <button
            onClick={() => setCallState('incoming')}
            className="copper-capsule w-full py-3 text-amber-200 font-bold text-xs hover:text-white transition-all flex items-center justify-center gap-2"
          >
            <Phone className="w-4 h-4 text-orange-400" />
            <span className="engraved-serif tracking-widest">{t.disconnected.reconnectBtn}</span>
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="relative w-full h-screen flex flex-col justify-between bg-[#09090b] overflow-hidden select-none font-mono">
      <LabBackground scanlines={scanlines} />

      <CallHeader
        lang={uiLang}
        uiLang={uiLang}
        convLang={convLang}
        viewMode={viewMode}
        onSwitchViewMode={handleSwitchViewMode}
        scanlines={scanlines}
        onToggleScanlines={() => handleToggleScanlines()}
        onToggleSidebar={handleToggleSidebar}
        isCalling={true}
        aiStatus={aiStatus}
        personaName={persona.name}
        onNewCall={() => handleNewSession()}
        backendHealth={backendHealth}
        onOpenLegal={() => setIsLegalModalOpen(true)}
        voiceSettings={voiceSettings}
        llmSettings={llmSettings}
        onOpenSettingsWithSection={handleOpenSettingsWithSection}
        ttfaMs={ttfaMs}
        lastTurnTelemetry={lastTurnTelemetry}
        onChangeUiLang={handleSelectUiLang}
        onChangeConvLang={handleSelectConvLang}
        onToggleCanonicalJp={() =>
          handleSaveVoiceSettings({ ...voiceSettings, canonicalJpVoice: !voiceSettings.canonicalJpVoice })
        }
      />

      {micError && (
        <div className="absolute top-16 left-1/2 -translate-x-1/2 z-50 w-full max-w-2xl px-4">
          <div className="flex items-start gap-2 p-2.5 rounded border border-orange-500/50 bg-[#261505]/95 text-amber-200 text-xs font-sans shadow-lg">
            <MicOff className="w-4 h-4 shrink-0 mt-0.5 text-orange-400" />
            <span className="flex-1">{micError}</span>
            <button onClick={() => setMicError(null)} className="shrink-0 hover:text-white" title="Fechar aviso">
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>
      )}

      {learnedNotification && (
        <div className="absolute top-16 right-6 z-50 px-4 py-2 rounded bg-[#1b152b] border border-purple-500 text-purple-200 text-xs shadow-[0_0_20px_rgba(168,85,247,0.4)] flex items-center gap-2 animate-bounce font-mono">
          <Sparkles className="w-4 h-4 text-purple-400" />
          <span className="font-bold">{learnedNotification}</span>
          <button
            type="button"
            onClick={() => setLearnedNotification(null)}
            className="ml-1 text-purple-300 hover:text-white"
            aria-label="Dismiss"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      <div className="flex-1 flex overflow-hidden relative z-10">
        {viewMode === 'terminal' ? (
          <>
            <AppSidebar
              lang={uiLang}
              isOpen={isSidebarOpen}
              onClose={() => setIsSidebarOpen(false)}
              sessions={sessions}
              activeSessionId={sessionId}
              onSelectSession={handleSelectSession}
              onNewSession={() => handleNewSession()}
              onDeleteSession={handleDeleteSession}
              onOpenMemory={() => setIsMemoryModalOpen(true)}
              onOpenSettings={() => handleOpenSettingsWithSection('cortex')}
              backendHealth={backendHealth}
            />

            <main className="flex-1 flex flex-col justify-between overflow-hidden relative">
              <ChatFeedStream
                lang={uiLang}
                messages={history}
                isProcessing={isProcessing}
                activeToolStatus={activeToolStatus}
                pendingApprovals={sessionPendingApprovals}
                activeSessionId={sessionId}
                showEmotionHud={showEmotionHud}
                onApproveTool={handleApproveTool}
                onRejectTool={handleRejectTool}
                onDismissApproval={handleDismissApproval}
                errorNotice={errorNotice}
                onDismissError={() => setErrorNotice(null)}
                modelNotice={modelNotice}
                onDismissModelNotice={() => setModelNotice(null)}
                onReplayAudio={(text, emotion, ttsResponse) => speak(text, emotion, ttsResponse, true)}
                personaName={persona.name}
              />

              <PromptBar
                lang={uiLang}
                onSendMessage={handleSendMessage}
                isListening={isListening}
                onToggleMic={handleToggleMic}
                micMode={voiceSettings.micMode || 'ptt'}
                onToggleMicMode={handleToggleMicMode}
                interimTranscript={interimTranscript}
                voiceEnabled={voiceSettings.enabled}
                onToggleVoice={() => {
                  const next = !voiceSettings.enabled;
                  if (!next) handleStopSpeaking();
                  handleSaveVoiceSettings({ ...voiceSettings, enabled: next });
                }}
                isSpeaking={isSpeaking}
                onStopSpeaking={handleStopSpeaking}
                streamEnabled={Boolean(voiceSettings.stream)}
                onToggleStream={handleToggleStream}
                isQwen={(voiceSettings.engine || 'qwen3') === 'qwen3'}
                currentModel={currentModel}
                onSelectModel={handleSelectModel}
                modelOptions={modelOptions}
                onEndCall={handleEndCall}
                disabled={isProcessing}
              />
            </main>

            <CompanionPanel
              lang={uiLang}
              emotion={currentEmotion}
              pose={currentPose}
              camera={currentCamera}
              cameraMode={defaultCamera}
              onChangeCameraMode={handleSaveDefaultCamera}
              isProcessing={isProcessing}
              memoryPulse={memoryPulse}
              isSpeaking={isSpeaking}
              isListening={isListening}
              scanlines={scanlines}
              personaName={persona.name}
              affectState={affectState}
              showEmotionHud={showEmotionHud}
              onToggleEmotionHud={() => handleToggleEmotionHud()}
            />
          </>
        ) : (
          <main className="flex-1 flex flex-col justify-between items-center relative overflow-hidden">
            <div className="relative flex-1 w-full min-h-0 overflow-hidden flex items-center justify-center">
              <AmadeusSpriteView
                lang={uiLang}
                emotion={currentEmotion}
                pose={currentPose}
                camera={currentCamera}
                cameraMode={defaultCamera}
                onChangeCameraMode={handleSaveDefaultCamera}
                isListening={isListening}
                isProcessing={isProcessing}
                memoryPulse={memoryPulse}
                isSpeaking={isSpeaking}
                scanlines={scanlines}
                className="h-full w-full"
              />
            </div>

            <div className="w-full bg-gradient-to-t from-[#08090d] via-[#0c0e12]/95 to-transparent px-4 pb-2 z-20 space-y-2">
              <div className="w-full max-w-5xl mx-auto">
                <AudioOscilloscope
                  lang={uiLang}
                  isActive={isSpeaking}
                  isListening={isListening}
                  className="h-12 w-full"
                />
              </div>

              {sessionPendingApprovals.some((a) => a.status === 'pending') && (
                <div className="w-full max-w-5xl mx-auto space-y-2">
                  {sessionPendingApprovals
                    .filter((a) => a.status === 'pending')
                    .map((appr) => (
                      <ToolApprovalCard
                        key={appr.id}
                        approval={appr}
                        onApprove={handleApproveTool}
                        onReject={handleRejectTool}
                        onDismiss={handleDismissApproval}
                        lang={uiLang}
                        compact
                      />
                    ))}
                </div>
              )}

              <SubtitleBox
                lang={uiLang}
                speakerName={persona.name}
                text={currentSubtitle}
                emotion={currentEmotion}
                isProcessing={isProcessing}
                onTopicClick={handleSendMessage}
                showEmotionHud={showEmotionHud}
              />

              <ControlBar
                lang={uiLang}
                onSendMessage={handleSendMessage}
                isListening={isListening}
                onToggleMic={handleToggleMic}
                micMode={voiceSettings.micMode || 'ptt'}
                onToggleMicMode={handleToggleMicMode}
                interimTranscript={interimTranscript}
                voiceEnabled={voiceSettings.enabled}
                onToggleVoice={() => {
                  const next = !voiceSettings.enabled;
                  if (!next) handleStopSpeaking();
                  handleSaveVoiceSettings({ ...voiceSettings, enabled: next });
                }}
                isSpeaking={isSpeaking}
                onStopSpeaking={handleStopSpeaking}
                streamEnabled={Boolean(voiceSettings.stream)}
                onToggleStream={handleToggleStream}
                isQwen={(voiceSettings.engine || 'qwen3') === 'qwen3'}
                onOpenMemory={() => setIsMemoryModalOpen(true)}
                onOpenSettings={() => handleOpenSettingsWithSection('cortex')}
                onEndCall={handleEndCall}
                disabled={isProcessing}
              />
            </div>
          </main>
        )}
      </div>

      <React.Suspense fallback={null}>
        {isMemoryModalOpen && (
          <MemoryInspectorModal
            lang={uiLang}
            isOpen={isMemoryModalOpen}
            onClose={() => setIsMemoryModalOpen(false)}
            persona={persona}
            recalledMemoryIds={recalledMemoryIds}
            onMemoryAdded={refreshPersonaMemories}
          />
        )}

        {isSettingsModalOpen && (
          <SettingsModal
            lang={uiLang}
            uiLang={uiLang}
            onChangeUiLang={handleSelectUiLang}
            isOpen={isSettingsModalOpen}
            onClose={() => setIsSettingsModalOpen(false)}
            initialSection={settingsSection}
            apiKey={apiKey}
            onSaveApiKey={handleSaveApiKey}
            serverLlmProvider={serverLlmProvider}
            voiceSettings={voiceSettings}
            onSaveVoiceSettings={handleSaveVoiceSettings}
            llmSettings={llmSettings}
            onSaveLlmSettings={handleSaveLlmSettings}
            scanlines={scanlines}
            onToggleScanlines={handleToggleScanlines}
            showEmotionHud={showEmotionHud}
            onToggleEmotionHud={(val) => handleToggleEmotionHud(val)}
            defaultCamera={defaultCamera}
            onSaveDefaultCamera={handleSaveDefaultCamera}
            lastTurnTelemetry={lastTurnTelemetry}
            turnTelemetryHistory={turnTelemetryHistory}
            affectState={affectState}
            onAffectReset={setAffectState}
          />
        )}

        {isLegalModalOpen && (
          <LegalNoticeModal
            lang={uiLang}
            isOpen={isLegalModalOpen}
            onClose={() => setIsLegalModalOpen(false)}
          />
        )}
      </React.Suspense>
    </div>
  );
};
