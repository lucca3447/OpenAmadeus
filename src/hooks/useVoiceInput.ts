import { useState, useEffect, useRef, useCallback, Dispatch, SetStateAction } from 'react';
import { AppLanguage, CameraFraming, CharacterPose, Emotion, VoiceSettings } from '../types/amadeus';
import type { BackchannelSignal } from '../services/avatar/types';
import type { AIResult, AIStatus } from '../services/llmCatalog';
import { BackendService } from '../services/backendService';
import { SpeechService, type VoiceChatStreamHandlers } from '../services/speechService';
import type { VoiceDuplexTurnSource } from './useChatTurn';
import { getBcp47Lang } from '../i18n';

export const GLOBAL_PTT_ENABLED_KEY = 'amadeus_global_ptt_enabled';
export const GLOBAL_PTT_ACCELERATOR_KEY = 'amadeus_global_ptt_accelerator';
export const DEFAULT_GLOBAL_PTT_ACCELERATOR = 'CommandOrControl+Shift+Space';

interface UseVoiceInputParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  voiceSettings: VoiceSettings;
  convLang: AppLanguage;
  sessionId?: string | null;
  personaId?: string;
  canonicalVoice?: boolean;
  mediaPlaying?: boolean;
  apiKey: string;
  isBackendOnline?: boolean;
  isProcessing: boolean;
  anyModalOpen: boolean;
  micUnsupportedMsg: string;
  onAcceptCall?: () => void;
  onTranscript: (text: string, duplexSource?: VoiceDuplexTurnSource) => void;
  buildVoiceDuplexChatRequest?: () => Record<string, unknown> | null;
  setCurrentEmotion: Dispatch<SetStateAction<Emotion>>;
}

export function useVoiceInput({
  callState,
  voiceSettings,
  convLang,
  sessionId = null,
  personaId = 'amadeus_kurisu',
  canonicalVoice = false,
  mediaPlaying = false,
  apiKey,
  isBackendOnline = false,
  isProcessing,
  anyModalOpen,
  micUnsupportedMsg,
  onAcceptCall,
  onTranscript,
  buildVoiceDuplexChatRequest,
  setCurrentEmotion,
}: UseVoiceInputParams) {
  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [interimTranscript, setInterimTranscript] = useState('');
  const [micError, setMicError] = useState<string | null>(null);

  // Imperative 60 FPS ref consumed inside AvatarBehaviorEngine rAF loop (zero React re-renders)
  const backchannelRef = useRef<BackchannelSignal | null>(null);
  const backchannelNonceRef = useRef(0);

  const sendRef = useRef(onTranscript);
  sendRef.current = onTranscript;
  const acceptCallRef = useRef(onAcceptCall);
  acceptCallRef.current = onAcceptCall;
  const buildChatReqRef = useRef(buildVoiceDuplexChatRequest);
  buildChatReqRef.current = buildVoiceDuplexChatRequest;

  useEffect(() => {
    let fallbackKey = '';
    try {
      fallbackKey = localStorage.getItem('amadeus_groq_stt_key') || '';
    } catch {}
    SpeechService.setMicConfig({
      mode: voiceSettings.micMode || 'ptt',
      micDeviceId: voiceSettings.micDeviceId || '',
      apiKey,
      sttKeyMode: voiceSettings.sttKeyMode || 'unified',
      separateGroqSttKey: voiceSettings.separateGroqSttKey || fallbackKey,
      preferLocalStt: Boolean(voiceSettings.preferLocalStt),
      localSttEngine: voiceSettings.localSttEngine || 'auto',
      allowSttWebSpeechFallback: voiceSettings.allowSttWebSpeechFallback !== false,
      vadSensitivity: voiceSettings.vadSensitivity ?? 1.0,
      smartTurnEnabled: voiceSettings.smartTurnEnabled !== false,
      speakerphoneMode: Boolean(voiceSettings.speakerphoneMode),
      minSpeechMs: voiceSettings.minSpeechMs ?? 350,
      wakeWordEnabled: Boolean(voiceSettings.wakeWordEnabled),
      wakeWordPhrases: voiceSettings.wakeWordPhrases || 'amadeus, kurisu',
      wakeWordWindowSec: voiceSettings.wakeWordWindowSec ?? 15,
      lang: getBcp47Lang(convLang),
    });
  }, [
    convLang,
    voiceSettings.micMode,
    voiceSettings.micDeviceId,
    voiceSettings.sttKeyMode,
    voiceSettings.separateGroqSttKey,
    voiceSettings.preferLocalStt,
    voiceSettings.localSttEngine,
    voiceSettings.allowSttWebSpeechFallback,
    voiceSettings.vadSensitivity,
    voiceSettings.smartTurnEnabled,
    voiceSettings.speakerphoneMode,
    voiceSettings.minSpeechMs,
    voiceSettings.wakeWordEnabled,
    voiceSettings.wakeWordPhrases,
    voiceSettings.wakeWordWindowSec,
    apiKey,
  ]);

  useEffect(() => {
    let cancelled = false;
    BackendService.getVoiceModels().then((models) => {
      if (!cancelled && models && typeof models.local_stt_available === 'boolean') {
        SpeechService.setLocalSttAvailable(models.local_stt_available);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [isBackendOnline]);

  useEffect(() => {
    const duplexEnabled =
      callState === 'connected' &&
      isBackendOnline &&
      voiceSettings.voiceDuplexEnabled !== false;
    const client = SpeechService.getVoiceDuplexClient();
    if (!duplexEnabled) {
      SpeechService.setDuplexBridge(null);
      client.setBackchannelListener(null);
      client.setPartialTranscriptListener(null);
      client.setWakeTriggeredListener(null);
      client.disconnect();
      return;
    }

    client.setBackchannelListener((ev) => {
      backchannelNonceRef.current += 1;
      backchannelRef.current = {
        action: ev.action,
        nonce: backchannelNonceRef.current,
        intensity: ev.intensity,
        durationMs: ev.durationMs,
      };
    });
    client.setPartialTranscriptListener((partial) => {
      if (partial.trim()) setInterimTranscript(partial.trim());
    });
    client.setWakeTriggeredListener((ev) => {
      SpeechService.handleLocalWakeTriggered(ev);
    });
    client.connect();

    SpeechService.setDuplexBridge({
      isActive: () => client.isConnected(),
      isTurnActive: (turnSeq) => client.isTurnSeeded(turnSeq),
      isLocalKwsActive: () => client.isLocalKwsActive(),
      setWakeStandby: (active) => client.setWakeStandby(active),
      sendWakeStandbyFrame: (frame) => client.sendWakeStandbyFrame(frame),
      onVadSpeech: (turnSeq, initialChunks) => client.sendVadSpeech(turnSeq, initialChunks),
      sendAudioFrame: (frame) => client.sendAudioFrame(frame),
      checkTurnEnd: (turnSeq, silenceMs, voicedMs) => client.sendVadSilence(turnSeq, silenceMs, voicedMs, 260),
      cancelTurn: (turnSeq) => {
        client.sendTurnCancel(turnSeq);
      },
      commitUtterance: async (turnSeq, opts) => {
        const chatRequest = opts.wakeWordGated ? null : buildChatReqRef.current?.() ?? null;
        const sttOnly = opts.wakeWordGated || !chatRequest;

        // Buffer early chat.event messages until useChatTurn attaches its stream handlers
        const bufferedCalls: Array<(h: VoiceChatStreamHandlers) => void> = [];
        let attachedHandlers: VoiceChatStreamHandlers | null = null;
        let finalDone: Record<string, unknown> | null = null;
        let streamError: string | null = null;
        let resolveFinal!: (res: AIResult) => void;
        const finalPromise = new Promise<AIResult>((r) => {
          resolveFinal = r;
        });

        const dispatch = (fn: (h: VoiceChatStreamHandlers) => void) => {
          if (attachedHandlers) fn(attachedHandlers);
          else bufferedCalls.push(fn);
        };

        const { sttPromise, streamPromise } = client.commitTurn(turnSeq, {
          sttOnly,
          lang: opts.lang,
          sttEngine: opts.sttEngine,
          chatRequest: chatRequest ?? undefined,
          handlers: sttOnly
            ? undefined
            : {
                onTurnStart: (tid, sid) => dispatch((h) => h.onTurnStart?.(tid, sid)),
                onMeta: (m) => dispatch((h) => h.onMeta?.(m)),
                onThinking: (c) => dispatch((h) => h.onThinking?.(c)),
                onThinkingReset: () => dispatch((h) => h.onThinkingReset?.()),
                onSentence: (s, i, v, t) => dispatch((h) => h.onSentence?.(s, i, v, t)),
                onToolStatus: (ev) => dispatch((h) => h.onToolStatus?.(ev)),
                onToolApprovalRequired: (a) => dispatch((h) => h.onToolApprovalRequired?.(a)),
                onError: (msg) => {
                  streamError = msg;
                  dispatch((h) => h.onError?.(msg));
                },
                onDone: (resp) => {
                  finalDone = resp;
                  dispatch((h) => h.onDone?.(resp));
                },
              },
        });

        void streamPromise.then((ok) => {
          if (finalDone) {
            const r = finalDone as Record<string, any>;
            const modelLabel = String(r.model || r.fallbackModel || 'voice-ws');
            const statusObj: AIStatus = r.isError
              ? { kind: 'error', message: String(r.response || 'Voice stream error') }
              : { kind: 'online', model: modelLabel };
            resolveFinal({
              response: String(r.response || ''),
              thinking: typeof r.thinking === 'string' ? r.thinking : undefined,
              ttsResponse: typeof r.ttsResponse === 'string' ? r.ttsResponse : undefined,
              emotion: (r.emotion || 'neutral') as Emotion,
              pose: r.pose as CharacterPose | undefined,
              camera: r.camera as CameraFraming | undefined,
              leadEmotion: r.leadEmotion as Emotion | undefined,
              leadPose: r.leadPose as CharacterPose | undefined,
              status: statusObj,
              isError: Boolean(r.isError),
              learnedMemory: r.learnedMemory,
              recalledMemories: Array.isArray(r.recalledMemories) ? r.recalledMemories : [],
              affectState: r.affectState,
              toolEvents: Array.isArray(r.toolEvents) ? r.toolEvents : undefined,
              pendingApprovals: Array.isArray(r.pendingApprovals) ? r.pendingApprovals : undefined,
              metrics: r.metrics,
              fallbackModel: r.fallbackModel,
              decommissionNotice: r.decommissionNotice,
            });
          } else {
            resolveFinal({
              response: streamError || '',
              emotion: 'neutral',
              status: streamError
                ? { kind: 'error', message: streamError }
                : { kind: 'online', model: 'voice-ws' },
              recalledMemories: [],
              aborted: !ok && !streamError,
              isError: Boolean(streamError),
            });
          }
        });

        const sttEv = await sttPromise;
        if (!sttEv) {
          return { handled: false };
        }
        const text = (sttEv.text || '').trim();
        if (!text) {
          return { handled: true, latencyMs: sttEv.latencyMs };
        }
        if (sttOnly) {
          return { handled: true, transcript: text, latencyMs: sttEv.latencyMs };
        }

        // Single turn ownership: WS already started stream_chat -> feed directly into useChatTurn
        const duplexSource: VoiceDuplexTurnSource = {
          turnSeq,
          sttMs: typeof sttEv.latencyMs === 'number' ? Math.round(sttEv.latencyMs) : null,
          awaitResult: (handlers) => {
            attachedHandlers = handlers;
            while (bufferedCalls.length > 0) {
              const fn = bufferedCalls.shift();
              fn?.(handlers);
            }
            return finalPromise;
          },
        };
        sendRef.current(text, duplexSource);
        return { handled: true, latencyMs: sttEv.latencyMs };
      },
    });

    return () => {
      SpeechService.setDuplexBridge(null);
      client.setBackchannelListener(null);
      client.setPartialTranscriptListener(null);
      client.setWakeTriggeredListener(null);
      client.disconnect();
    };
  }, [
    callState,
    isBackendOnline,
    voiceSettings.voiceDuplexEnabled,
  ]);

  useEffect(() => {
    const client = SpeechService.getVoiceDuplexClient();
    client.updateSessionConfig({
      sessionId: sessionId || undefined,
      personaId,
      lang: convLang,
      sttEngine: voiceSettings.localSttEngine || 'auto',
      smartTurnEnabled: voiceSettings.smartTurnEnabled !== false,
      canonicalVoice,
      mediaPlaying,
      wakeWordEnabled: Boolean(voiceSettings.wakeWordEnabled),
      wakeWordPhrases: voiceSettings.wakeWordPhrases || 'amadeus, kurisu',
      wakeWordWindowSec: voiceSettings.wakeWordWindowSec ?? 15,
    });
  }, [
    sessionId,
    personaId,
    convLang,
    voiceSettings.localSttEngine,
    voiceSettings.smartTurnEnabled,
    voiceSettings.wakeWordEnabled,
    voiceSettings.wakeWordPhrases,
    voiceSettings.wakeWordWindowSec,
    canonicalVoice,
    mediaPlaying,
  ]);

  useEffect(() => {
    SpeechService.initRecognition(
      (transcript) => {
        setInterimTranscript('');
        if (transcript.trim()) sendRef.current(transcript.trim());
      },
      (listening) => {
        setIsListening(listening);
        if (listening) setMicError(null);
        else setInterimTranscript('');
      },
      (message) => setMicError(message),
      (interim) => setInterimTranscript(interim),
      () => setCurrentEmotion('thinking'),
      (transcribing) => setIsTranscribing(transcribing)
    );
  }, [setCurrentEmotion]);

  // Spacebar Push-to-Talk shortcut when focus is outside inputs and modals
  useEffect(() => {
    if (callState !== 'connected' || anyModalOpen) return;

    const isInteractiveElement = (el: EventTarget | null): boolean => {
      if (!(el instanceof HTMLElement)) return false;
      const tag = el.tagName;
      return (
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        tag === 'BUTTON' ||
        el.isContentEditable
      );
    };

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      if ((voiceSettings.micMode || 'ptt') !== 'ptt' || isProcessing) return;
      if (isInteractiveElement(e.target)) return;
      e.preventDefault();
      SpeechService.startPushToTalk();
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== 'Space') return;
      if ((voiceSettings.micMode || 'ptt') !== 'ptt') return;
      if (isInteractiveElement(e.target)) return;
      e.preventDefault();
      SpeechService.stopPushToTalk();
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [callState, voiceSettings.micMode, isProcessing, anyModalOpen]);

  // Electron OS-wide Global Push-to-Talk shortcut sync + trigger
  useEffect(() => {
    const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
    if (!bridge) return;

    let enabled = true;
    let accelerator = DEFAULT_GLOBAL_PTT_ACCELERATOR;
    try {
      const savedEnabled = localStorage.getItem(GLOBAL_PTT_ENABLED_KEY);
      if (savedEnabled !== null) enabled = savedEnabled !== 'false';
      const savedAccel = (localStorage.getItem(GLOBAL_PTT_ACCELERATOR_KEY) || '').trim();
      if (savedAccel) accelerator = savedAccel;
    } catch {
      // Ignore storage errors
    }

    void bridge.configureGlobalPtt({ enabled, accelerator });
  }, []);

  useEffect(() => {
    const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
    if (!bridge) return;
    return bridge.onGlobalPtt(() => {
      if (callState !== 'connected') {
        if (acceptCallRef.current) {
          acceptCallRef.current();
        } else {
          return;
        }
      }
      if (!SpeechService.isRecognitionSupported()) {
        setMicError(micUnsupportedMsg);
        return;
      }
      SpeechService.toggleListening();
    });
  }, [callState, micUnsupportedMsg]);

  const handleToggleMic = useCallback(() => {
    if (!SpeechService.isRecognitionSupported()) {
      setMicError(micUnsupportedMsg);
      return;
    }
    SpeechService.toggleListening();
  }, [micUnsupportedMsg]);

  return {
    isListening,
    setIsListening,
    isTranscribing,
    interimTranscript,
    setInterimTranscript,
    micError,
    setMicError,
    handleToggleMic,
    backchannelRef,
  };
}
