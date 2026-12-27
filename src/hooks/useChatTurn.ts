import React from 'react';
import {
  AffectState,
  AppLanguage,
  AudioTurnMetrics,
  CallSession,
  CameraFraming,
  CharacterPose,
  ChatMessage,
  ClientTurnTelemetry,
  Emotion,
  FillerReason,
  LLMFallbackSettings,
  PendingToolApproval,
  ToolExecutionEvent,
  VoiceSettings,
} from '../types/amadeus';
import { AIResult, AIStatus, ModelOption, inferListeningReaction } from '../services/llmCatalog';
import { resolveToolFillerReason } from '../services/speech/fillerPolicy';
import { BackendHealth, BackendService } from '../services/backendService';
import type { PreparedTurnVision } from './useVision';
import { SessionCache } from '../services/sessionCache';
import {
  type EmotionClockEvent,
  SentenceSpeaker,
  SpeakOptions,
  SpeechService,
  type VoiceChatStreamHandlers,
} from '../services/speechService';
import { createTurnVisualSyncController } from '../services/speech/audioClockSync';
import { preloadEmotionSprites } from '../services/spriteCatalog';

export interface VoiceDuplexTurnSource {
  turnSeq: number;
  sttMs?: number | null;
  awaitResult: (handlers: VoiceChatStreamHandlers) => Promise<AIResult>;
}

const newId = () => `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

interface UseChatTurnParams {
  sessionId: string;
  personaId: string;
  sessionIdRef: React.MutableRefObject<string>;
  activeTurnIdRef: React.MutableRefObject<number>;
  mountedRef: React.MutableRefObject<boolean>;
  lastUserSentRef: React.MutableRefObject<{ text: string; at: number }>;
  leadTransitionTimerRef: React.MutableRefObject<number | null>;
  idleStageRef: React.MutableRefObject<number>;
  idleTimerRef: React.MutableRefObject<number | null>;
  history: ChatMessage[];
  setHistory: React.Dispatch<React.SetStateAction<ChatMessage[]>>;
  setSessions: React.Dispatch<React.SetStateAction<CallSession[]>>;
  apiKey: string;
  currentModel: string;
  setCurrentModel: (model: string) => void;
  modelOptions: ModelOption[];
  llmSettings: LLMFallbackSettings;
  voiceSettings: VoiceSettings;
  canonicalJp: boolean;
  langOpts: { lang: AppLanguage; canonicalVoice: boolean };
  isProcessing: boolean;
  setIsProcessing: React.Dispatch<React.SetStateAction<boolean>>;
  setIsSpeaking: React.Dispatch<React.SetStateAction<boolean>>;
  setLearnedNotification: React.Dispatch<React.SetStateAction<string | null>>;
  setErrorNotice: React.Dispatch<React.SetStateAction<string | null>>;
  setActiveToolStatus: React.Dispatch<React.SetStateAction<ToolExecutionEvent | null>>;
  setSessionPendingApprovals: React.Dispatch<React.SetStateAction<PendingToolApproval[]>>;
  setCurrentEmotion: React.Dispatch<React.SetStateAction<Emotion>>;
  setCurrentPose: React.Dispatch<React.SetStateAction<CharacterPose>>;
  setCurrentCamera: React.Dispatch<React.SetStateAction<CameraFraming | undefined>>;
  setCurrentSubtitle: React.Dispatch<React.SetStateAction<string>>;
  setTtfaMs: React.Dispatch<React.SetStateAction<number | null>>;
  setLastTurnTelemetry: React.Dispatch<React.SetStateAction<ClientTurnTelemetry | null>>;
  setTurnTelemetryHistory: React.Dispatch<React.SetStateAction<ClientTurnTelemetry[]>>;
  setRecalledMemoryIds: React.Dispatch<React.SetStateAction<string[]>>;
  setMemoryPulse: React.Dispatch<React.SetStateAction<number>>;
  setAffectState: React.Dispatch<React.SetStateAction<AffectState | null>>;
  setAiStatus: React.Dispatch<React.SetStateAction<AIStatus>>;
  setModelNotice: (notice: string | null) => void;
  backendHealth: BackendHealth | null;
  setBackendHealth: React.Dispatch<React.SetStateAction<BackendHealth | null>>;
  refreshPersonaMemories: (precheckedHealth?: BackendHealth | null) => Promise<void>;
  buildSpeakOptions: () => SpeakOptions;
  getConvSpeakFallback: () => Partial<SpeakOptions>;
  speak: (
    text: string,
    emotion?: Emotion,
    ttsText?: string,
    useOverride?: boolean,
    onDone?: () => void,
    onMetrics?: (metrics: AudioTurnMetrics) => void
  ) => void;
  learnedToastPrefix: string;
  connectionErrorMsg: string;
  backendOfflineMsg: string;
  hasPendingAttachments?: boolean;
  prepareTurnVisionPayload?: (userText: string) => Promise<PreparedTurnVision>;
  nowPlaying?: string | null;
}

export function useChatTurn(params: UseChatTurnParams) {
  const {
    sessionId,
    personaId,
    sessionIdRef,
    activeTurnIdRef,
    mountedRef,
    lastUserSentRef,
    leadTransitionTimerRef,
    idleStageRef,
    idleTimerRef,
    history,
    setHistory,
    setSessions,
    apiKey,
    currentModel,
    setCurrentModel,
    modelOptions,
    llmSettings,
    voiceSettings,
    canonicalJp,
    langOpts,
    isProcessing,
    setIsProcessing,
    setIsSpeaking,
    setLearnedNotification,
    setErrorNotice,
    setActiveToolStatus,
    setSessionPendingApprovals,
    setCurrentEmotion,
    setCurrentPose,
    setCurrentCamera,
    setCurrentSubtitle,
    setTtfaMs,
    setLastTurnTelemetry,
    setTurnTelemetryHistory,
    setRecalledMemoryIds,
    setMemoryPulse,
    setAffectState,
    setAiStatus,
    setModelNotice,
    backendHealth,
    setBackendHealth,
    refreshPersonaMemories,
    buildSpeakOptions,
    getConvSpeakFallback,
    speak,
    learnedToastPrefix,
    connectionErrorMsg,
    backendOfflineMsg,
    hasPendingAttachments = false,
    prepareTurnVisionPayload,
    nowPlaying = null,
  } = params;

  const handleSendMessage = async (text: string, duplexSource?: VoiceDuplexTurnSource) => {
    const cleanInput = text.trim();
    if (!cleanInput && !hasPendingAttachments) return;
    const nowMs = Date.now();
    if (
      !duplexSource &&
      cleanInput &&
      isProcessing &&
      cleanInput === lastUserSentRef.current.text &&
      nowMs - lastUserSentRef.current.at < 1200
    ) {
      return;
    }

    let preparedVision: PreparedTurnVision = { uiAttachments: [] };
    if (!duplexSource && prepareTurnVisionPayload) {
      preparedVision = await prepareTurnVisionPayload(cleanInput);
      if (preparedVision.blockedByConsent) {
        return;
      }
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

    SpeechService.stopSpeaking();
    setIsSpeaking(false);
    setLearnedNotification(null);

    const displayUserText =
      cleanInput ||
      preparedVision.uiAttachments.map((a) => `[${a.label}]`).join(' ') ||
      '[Visual Input]';

    const userMessage: ChatMessage = {
      id: newId(),
      sender: 'user',
      content: displayUserText,
      timestamp: nowMs,
      attachments: preparedVision.uiAttachments.length > 0 ? preparedVision.uiAttachments : undefined,
    };

    const nextHistory = [...history, userMessage];
    setHistory((prev) => {
      const updated = [...prev, userMessage];
      SessionCache.saveActiveSession(turnSessionId, updated);
      return updated;
    });
    setSessions(SessionCache.getSessionLogs());
    setErrorNotice(null);
    setActiveToolStatus(null);
    setIsProcessing(true);
    const preReaction = inferListeningReaction(cleanInput);
    setCurrentEmotion(preReaction.emotion);
    setCurrentPose(preReaction.pose);
    if (preReaction.camera) setCurrentCamera(preReaction.camera);

    const turnSttMs = duplexSource?.sttMs ?? SpeechService.consumeLastSttMs();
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
    let serverTurnId: string | null = null;
    let bargeInTriggered = false;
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
    let subtitleText = '';
    let accumulatedTtsText = '';
    let accumulatedThinking = '';
    const MAX_CLIENT_THINKING_CHARS = 12000;
    let fullStreamResponse = '';
    let fullStreamTts = '';
    let fullStreamThinking: string | undefined;
    let currentMeta: { emotion: Emotion; pose?: CharacterPose; camera?: CameraFraming; recalledIds?: string[] } = {
      emotion: 'neutral',
      pose: 'default',
      camera: 'closeup',
    };
    const visualSync = createTurnVisualSyncController({
      hasSpeaker: Boolean(speaker),
      applyEmotion: (emotion) => setCurrentEmotion(emotion),
      applyPose: (pose) => setCurrentPose(pose),
      applyCamera: (camera) => setCurrentCamera(camera),
      onPreload: (emotion, pose, camera) => preloadEmotionSprites(emotion, pose || 'default', camera),
    });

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
    const scheduleFiller = (delayMs: number, reason: FillerReason) => {
      if (!speaker || !voiceSettings.microFillersEnabled || fillerTriggered || fillerCancelled || streamedAny) return;
      if (fillerTimer !== null) window.clearTimeout(fillerTimer);
      fillerTimer = window.setTimeout(() => {
        fillerTimer = null;
        if (fillerTriggered || fillerCancelled || streamedAny) return;
        fillerTriggered = true;
        SpeechService.fetchCachedFiller(speakOpts, fillerVariant, fillerCtrl.signal, reason)
          .then((res) => {
            if (res && !fillerCancelled && !streamedAny) {
              speaker.enqueueCachedResponse(res);
            }
          })
          .catch(() => {});
      }, delayMs);
    };

    try {
      const streamCallbacks = {
            onToolStatus: (ev: ToolExecutionEvent) => {
              if (!isTurnActive()) return;
              setActiveToolStatus(ev);
              streamedToolEvents = [...streamedToolEvents, ev];
              const reason = resolveToolFillerReason(ev);
              if (reason) scheduleFiller(650, reason);
            },
            onToolApprovalRequired: (appr: PendingToolApproval) => {
              if (!isTurnActive()) return;
              cancelPendingFiller();
              if (!streamedApprovals.some((a) => a.id === appr.id)) {
                streamedApprovals = [...streamedApprovals, appr];
              }
              setSessionPendingApprovals((prev) =>
                prev.some((p) => p.id === appr.id) ? prev : [...prev, appr]
              );
            },
            onTurnStart: (srvTurnId: string, srvSessionId?: string) => {
              if (!isTurnActive() || bargeInTriggered) return;
              serverTurnId = srvTurnId;
              const effectiveSid = srvSessionId || turnSessionId;
              SpeechService.beginTurnLedger(srvTurnId, effectiveSid);
              SpeechService.setBargeInHandler((snap) => {
                if (snap.turnId !== srvTurnId || bargeInTriggered) return;
                bargeInTriggered = true;
                cancelPendingFiller();
                if (activeTurnIdRef.current === turnId) {
                  activeTurnIdRef.current += 1;
                }
                const truncatedText = snap.playedText;
                setCurrentSubtitle(truncatedText);
                setHistory((prev) => {
                  const existing = prev.find((m) => m.id === aiMsgId);
                  if (!existing) return prev;
                  const nextList = truncatedText
                    ? prev.map((m) => (m.id === aiMsgId ? { ...m, content: truncatedText } : m))
                    : prev.filter((m) => m.id !== aiMsgId);
                  SessionCache.saveActiveSession(effectiveSid, nextList);
                  return nextList;
                });
                const sentWs = duplexSource
                  ? SpeechService.sendVoiceBargeIn({
                      turnSeq: duplexSource.turnSeq,
                      turnId: srvTurnId,
                      sessionId: effectiveSid,
                      playedText: truncatedText,
                      personaId,
                    })
                  : false;
                if (!sentWs) {
                  void BackendService.truncateTurn(effectiveSid, srvTurnId, truncatedText, undefined, personaId);
                }
              });
            },
            onMeta: (m: {
              emotion: Emotion;
              pose?: CharacterPose;
              camera?: CameraFraming;
              turnId?: string;
              sentenceIdx?: number;
              audioClockMs?: number;
              emotionEvents?: EmotionClockEvent[];
            }) => {
              if (!isTurnActive()) return;
              currentMeta = { ...currentMeta, emotion: m.emotion, pose: m.pose, camera: m.camera };
              speakOpts.emotion = m.emotion;
              // Anti-AIRI #3167: when speaker playback is active, defer visual mutation until
              // AudioContext.currentTime hits the sentence onset in reveal().
              visualSync.handleMeta({ emotion: m.emotion, pose: m.pose, camera: m.camera });
            },
            onThinking: (chunk: string) => {
              if (!isTurnActive() || !chunk) return;
              if (accumulatedThinking.length < MAX_CLIENT_THINKING_CHARS) {
                accumulatedThinking += chunk.slice(0, MAX_CLIENT_THINKING_CHARS - accumulatedThinking.length);
              }
              setHistory((prev) => {
                if (!isTurnActive()) return prev;
                const idx = prev.findIndex((m) => m.id === aiMsgId);
                if (idx === -1) return prev;
                const nextThinking = accumulatedThinking.trim() || undefined;
                if (prev[idx].thinking === nextThinking) return prev;
                const nextList = [...prev];
                nextList[idx] = { ...prev[idx], thinking: nextThinking };
                SessionCache.saveActiveSession(turnSessionId, nextList);
                return nextList;
              });
            },
            onThinkingReset: () => {
              if (!isTurnActive()) return;
              accumulatedThinking = '';
              setHistory((prev) => {
                if (!isTurnActive()) return prev;
                const idx = prev.findIndex((m) => m.id === aiMsgId);
                if (idx === -1 || prev[idx].thinking === undefined) return prev;
                const nextList = [...prev];
                nextList[idx] = { ...prev[idx], thinking: undefined };
                SessionCache.saveActiveSession(turnSessionId, nextList);
                return nextList;
              });
            },
            onSentence: (
              sentence: string,
              sentenceIndex: number,
              visual?: {
                emotion: Emotion;
                pose?: CharacterPose;
                camera?: CameraFraming;
                turnId?: string;
                sentenceIdx?: number;
                audioClockMs?: number;
                emotionEvents?: EmotionClockEvent[];
              },
              ttsText?: string
            ) => {
              if (!isTurnActive() || bargeInTriggered || (!sentence && !ttsText)) return;
              cancelPendingFiller();
              streamedAny = true;
              if (ttsText) {
                accumulatedTtsText = accumulatedTtsText ? `${accumulatedTtsText} ${ttsText}` : ttsText;
              }
              if (visual?.emotion) {
                preloadEmotionSprites(visual.emotion, visual.pose || currentMeta.pose || 'default', visual.camera || currentMeta.camera);
              }
              if (visual?.emotionEvents) {
                for (const ev of visual.emotionEvents) {
                  preloadEmotionSprites(ev.emotion, ev.pose || currentMeta.pose || 'default', ev.camera || currentMeta.camera);
                }
              }
              const reveal = () => {
                if (!isTurnActive() || bargeInTriggered) return;
                setIsProcessing(false);
                visualSync.handleSentenceReveal(
                  visual
                    ? { emotion: visual.emotion, pose: visual.pose, camera: visual.camera }
                    : undefined,
                  visual?.emotionEvents
                );
                const synced = visualSync.getMeta();
                currentMeta = {
                  ...currentMeta,
                  emotion: synced.emotion,
                  pose: synced.pose,
                  camera: synced.camera,
                };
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
                      : { timestamp: turnTs, e2eTtfaMs: ms, sttMs: turnSttMs, backend: null, audio: SpeechService.getLastAudioMetrics() }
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
                    recalledMemories: currentMeta.recalledIds ?? [],
                    ttsResponse:
                      streamDone ? (fullStreamTts || accumulatedTtsText || undefined) : (accumulatedTtsText || undefined),
                    thinking: streamDone ? fullStreamThinking : (accumulatedThinking.trim() || undefined),
                    toolEvents: mergedToolEvents,
                    pendingApprovals: mergedApprovals,
                  };
                  const nextList = existing
                    ? prev.map((m) => (m.id === aiMsgId ? partialMsg : m))
                    : [...prev, partialMsg];
                  SessionCache.saveActiveSession(turnSessionId, nextList);
                  return nextList;
                });
              };
              const ledgerMeta =
                serverTurnId && sentence
                  ? { turnId: serverTurnId, index: sentenceIndex, displayedText: sentence }
                  : undefined;
              const clockSpeakOpts: Partial<SpeakOptions> | undefined =
                visual?.emotionEvents && visual.emotionEvents.length > 0
                  ? {
                      emotionEvents: visual.emotionEvents,
                      onEmotionEvent: (ev: EmotionClockEvent) => {
                        if (!isTurnActive() || bargeInTriggered) return;
                        visualSync.handleEmotionClockEvent(ev);
                        const synced = visualSync.getMeta();
                        currentMeta = {
                          ...currentMeta,
                          emotion: synced.emotion,
                          pose: synced.pose,
                          camera: synced.camera,
                        };
                      },
                    }
                  : undefined;
              if (canonicalJp) {
                if (ttsText) {
                  if (speaker) speaker.enqueue(ttsText, reveal, visual?.emotion, clockSpeakOpts, ledgerMeta);
                  else reveal();
                } else if (accumulatedTtsText) {
                  if (speaker) speaker.enqueue('', reveal, visual?.emotion, clockSpeakOpts, ledgerMeta);
                  else reveal();
                } else {
                  const fallbackOpts = clockSpeakOpts
                    ? { ...getConvSpeakFallback(), ...clockSpeakOpts }
                    : getConvSpeakFallback();
                  if (speaker) speaker.enqueue(sentence, reveal, visual?.emotion, fallbackOpts, ledgerMeta);
                  else reveal();
                }
              } else {
                if (speaker) speaker.enqueue(sentence, reveal, visual?.emotion, clockSpeakOpts, ledgerMeta);
                else reveal();
              }
            },
      };

      const result = duplexSource
        ? await duplexSource.awaitResult({
            onTurnStart: streamCallbacks.onTurnStart,
            onMeta: (m) =>
              streamCallbacks.onMeta({
                emotion: (m.emotion || 'neutral') as Emotion,
                pose: m.pose as CharacterPose | undefined,
                camera: m.camera as CameraFraming | undefined,
                turnId: m.turnId,
                sentenceIdx: m.sentenceIdx,
                audioClockMs: m.audioClockMs,
                emotionEvents: m.emotionEvents,
              }),
            onThinking: streamCallbacks.onThinking,
            onThinkingReset: streamCallbacks.onThinkingReset,
            onSentence: (s, idx, vis, tts) =>
              streamCallbacks.onSentence(
                s,
                idx,
                vis
                  ? {
                      emotion: (vis.emotion || 'neutral') as Emotion,
                      pose: vis.pose as CharacterPose | undefined,
                      camera: vis.camera as CameraFraming | undefined,
                      turnId: vis.turnId,
                      sentenceIdx: vis.sentenceIdx,
                      audioClockMs: vis.audioClockMs,
                      emotionEvents: vis.emotionEvents,
                    }
                  : undefined,
                tts
              ),
            onToolStatus: (ev) => streamCallbacks.onToolStatus(ev as unknown as ToolExecutionEvent),
            onToolApprovalRequired: (appr) =>
              streamCallbacks.onToolApprovalRequired(appr as unknown as PendingToolApproval),
          })
        : await BackendService.queryTurn({
            message: cleanInput,
            sessionId,
            personaId,
            apiKey,
            history: nextHistory,
            selectedModel: currentModel,
            ...llmSettings,
            ...langOpts,
            vision: nowPlaying
              ? { ...(preparedVision.visionOpts || {}), nowPlaying }
              : preparedVision.visionOpts,
            offlineMessage: backendOfflineMsg,
            stream: streamCallbacks,
          });

      if (result.aborted || !isTurnActive()) {
        speaker?.cancel();
        return;
      }

      if (result.backendOffline) {
        setBackendHealth(null);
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

      const finalRecalledIds = result.recalledMemories ?? [];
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
      if (leadTransitionTimerRef.current !== null) {
        window.clearTimeout(leadTransitionTimerRef.current);
        leadTransitionTimerRef.current = null;
      }

      if (result.decommissionNotice) setModelNotice(result.decommissionNotice);

      if (result.isError) {
        cancelPendingFiller();
        speaker?.cancel();
        setErrorNotice(result.response);
        setCurrentEmotion('worried');
        setCurrentPose('default');
        return;
      }

      if (!streamedAny) setCurrentSubtitle(result.response);

      const finalPose = result.pose || currentMeta.pose || 'default';
      const finalEmotion = result.emotion || currentMeta.emotion;
      const finalCamera = result.camera || currentMeta.camera;
      currentMeta = { ...currentMeta, recalledIds: finalRecalledIds };
      if (!streamedAny) {
        currentMeta = { emotion: finalEmotion, pose: finalPose, camera: finalCamera, recalledIds: finalRecalledIds };
        if (result.leadEmotion && (result.leadEmotion !== finalEmotion || (result.leadPose && result.leadPose !== finalPose))) {
          const initialPose = result.leadPose || 'default';
          preloadEmotionSprites(result.leadEmotion, initialPose, finalCamera);
          preloadEmotionSprites(finalEmotion, finalPose, finalCamera);
          setCurrentEmotion(result.leadEmotion);
          setCurrentPose(initialPose);
          setCurrentCamera(finalCamera);
          leadTransitionTimerRef.current = window.setTimeout(() => {
            leadTransitionTimerRef.current = null;
            if (!isTurnActive()) return;
            setCurrentEmotion(finalEmotion);
            setCurrentPose(finalPose);
            setCurrentCamera(finalCamera);
          }, 1500);
        } else {
          // Covers non-streamed responses, noComment, and non-fatal stream close after meta without speakable sentences
          const appliedFallback = visualSync.applyFallbackIfUnapplied({
            emotion: finalEmotion,
            pose: finalPose,
            camera: finalCamera,
            isError: result.isError,
            bargeInTriggered,
          });
          if (!appliedFallback) {
            setCurrentEmotion(finalEmotion);
            setCurrentPose(finalPose);
            setCurrentCamera(finalCamera);
          }
        }
      }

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

      if (result.streamError) {
        setErrorNotice(result.streamError);
      }

      if (voiceSettings.microFillersEnabled && streamedAny) {
        if (speaker) shouldWarmFillerOnEnd = true;
        else void SpeechService.warmFillerCache(speakOpts, fillerVariant);
      }

      if (result.learnedMemory) {
        await refreshPersonaMemories(backendHealth);
        if (!isTurnActive()) return;
        setLearnedNotification(`${learnedToastPrefix}: "${result.learnedMemory.title}"`);
      }

      preloadEmotionSprites(result.emotion, result.pose, result.camera);

      if (streamedAny) {
        fullStreamResponse = result.response || subtitleText;
        fullStreamTts = result.ttsResponse || accumulatedTtsText;
        fullStreamThinking = result.thinking?.trim() || undefined;
        currentMeta = {
          emotion: result.emotion,
          pose: result.pose,
          camera: result.camera,
          recalledIds: finalRecalledIds,
        };
        const finalizeStreamedTurn = () => {
          streamDone = true;
          if (serverTurnId) SpeechService.clearTurnLedger(serverTurnId);
          if (!mountedRef.current || sessionIdRef.current !== turnSessionId || bargeInTriggered) return;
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
                thinking: fullStreamThinking,
                toolEvents:
                  result.toolEvents && result.toolEvents.length > 0
                    ? result.toolEvents
                    : existing?.toolEvents,
                pendingApprovals: mergeApprovals(existing?.pendingApprovals, streamedApprovals),
              };
              const syncedHistory = existing
                ? prev.map((m) => (m.id === aiMsgId ? finalMsg : m))
                : [...prev, finalMsg];
              SessionCache.saveActiveSession(turnSessionId, syncedHistory);
              return syncedHistory;
            });
          }
          setSessions(SessionCache.getSessionLogs());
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
          thinking: result.thinking?.trim() || undefined,
          toolEvents: result.toolEvents && result.toolEvents.length > 0 ? result.toolEvents : undefined,
          pendingApprovals: result.pendingApprovals && result.pendingApprovals.length > 0 ? result.pendingApprovals : undefined,
        };
        setHistory((prev) => {
          if (!isTurnActive()) return prev;
          const updatedHistory = [...prev, aiMessage];
          SessionCache.saveActiveSession(turnSessionId, updatedHistory);
          return updatedHistory;
        });
        setSessions(SessionCache.getSessionLogs());
        speak(
          result.response,
          result.emotion,
          result.ttsResponse,
          false,
          voiceSettings.microFillersEnabled
            ? () => {
                void SpeechService.warmFillerCache(speakOpts, fillerVariant);
              }
            : undefined,
          speakOpts.onMetrics
        );
      }
    } catch (err: unknown) {
      if (!isTurnActive()) return;
      speaker?.cancel();
      console.error('Failed to query Amadeus:', err);
      setCurrentSubtitle(connectionErrorMsg);
      setErrorNotice(connectionErrorMsg);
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

  const triggerCallGreeting = async (targetSessionId: string, shouldSpeak: boolean) => {
    const turnId = ++activeTurnIdRef.current;
    const isGreetingActive = () =>
      mountedRef.current && activeTurnIdRef.current === turnId && sessionIdRef.current === targetSessionId;

    setHistory([]);
    setCurrentSubtitle('');
    setCurrentEmotion('neutral');
    setCurrentPose('default');
    setCurrentCamera('closeup');

    if ((llmSettings.idleInitiativeMode || 'voice') === 'off') {
      return;
    }

    try {
      const greetStart = performance.now();
      const greetTs = Date.now();
      const result = await BackendService.queryTurn({
        message: '[ATENDIMENTO]',
        sessionId: targetSessionId,
        personaId,
        apiKey,
        history: [],
        selectedModel: currentModel,
        ...llmSettings,
        ...langOpts,
        systemEvent: 'call_greeting',
        offlineMessage: backendOfflineMsg,
      });
      if (!isGreetingActive()) return;
      if (result.backendOffline) {
        setBackendHealth(null);
        setAiStatus(result.status);
        setErrorNotice(result.response);
        setCurrentSubtitle(result.response);
        setCurrentEmotion('worried');
        setCurrentPose('default');
        return;
      }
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
          id: newId(),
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
        setHistory((prev) => (prev.length === 0 ? [liveMsg] : prev));
        setCurrentSubtitle(result.response);
        setCurrentEmotion(result.emotion);
        setCurrentPose(result.pose || 'default');
        setCurrentCamera(result.camera);
        SessionCache.saveActiveSession(targetSessionId, [liveMsg], true);
        setSessions(SessionCache.getSessionLogs());
        if (shouldSpeak) speak(result.response, result.emotion, result.ttsResponse);
      }
    } catch (e) {
      if (!isGreetingActive()) return;
      console.warn('[OpenAmadeus] Call greeting failed:', e);
    }
  };

  const buildVoiceDuplexChatRequest = (): Record<string, unknown> | null => {
    // Keep WebSocket thin: turns with staged images/files use HTTP /api/chat/stream directly
    if (hasPendingAttachments) return null;
    return BackendService.buildVoiceChatRequestPayload({
      sessionId,
      personaId,
      apiKey,
      history,
      selectedModel: currentModel,
      allowModelFallback: llmSettings.allowModelFallback,
      allowOfflineSimulatorFallback: llmSettings.allowOfflineSimulatorFallback,
      lang: langOpts.lang,
      canonicalVoice: langOpts.canonicalVoice,
      allowAutoOpenMedia: llmSettings.allowAutoOpenMedia,
      enableSubtext: llmSettings.enableSubtext,
      enableReasoning: llmSettings.enableReasoning,
      nowPlaying,
    });
  };

  return { handleSendMessage, triggerCallGreeting, buildVoiceDuplexChatRequest };
}
