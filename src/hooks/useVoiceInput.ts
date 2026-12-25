import { useState, useEffect, useRef, useCallback, Dispatch, SetStateAction } from 'react';
import { AppLanguage, Emotion, VoiceSettings } from '../types/amadeus';
import { BackendService } from '../services/backendService';
import { SpeechService } from '../services/speechService';
import { getBcp47Lang } from '../i18n';

export const GLOBAL_PTT_ENABLED_KEY = 'amadeus_global_ptt_enabled';
export const GLOBAL_PTT_ACCELERATOR_KEY = 'amadeus_global_ptt_accelerator';
export const DEFAULT_GLOBAL_PTT_ACCELERATOR = 'CommandOrControl+Shift+Space';

interface UseVoiceInputParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  voiceSettings: VoiceSettings;
  convLang: AppLanguage;
  apiKey: string;
  isBackendOnline?: boolean;
  isProcessing: boolean;
  anyModalOpen: boolean;
  micUnsupportedMsg: string;
  onAcceptCall?: () => void;
  onTranscript: (text: string) => void;
  setCurrentEmotion: Dispatch<SetStateAction<Emotion>>;
}

export function useVoiceInput({
  callState,
  voiceSettings,
  convLang,
  apiKey,
  isBackendOnline = false,
  isProcessing,
  anyModalOpen,
  micUnsupportedMsg,
  onAcceptCall,
  onTranscript,
  setCurrentEmotion,
}: UseVoiceInputParams) {
  const [isListening, setIsListening] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [interimTranscript, setInterimTranscript] = useState('');
  const [micError, setMicError] = useState<string | null>(null);

  const sendRef = useRef(onTranscript);
  sendRef.current = onTranscript;
  const acceptCallRef = useRef(onAcceptCall);
  acceptCallRef.current = onAcceptCall;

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
  };
}
