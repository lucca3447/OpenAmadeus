import type { AudioTurnMetrics, CameraFraming, CharacterPose, Emotion, MouthState } from '../../types/amadeus';

export type SpeechCallback = (text: string) => void;
export type SpeechStateCallback = (isListening: boolean) => void;
export type LipSyncCallback = (isOpen: boolean, amplitude: number, mouthState?: MouthState) => void;

// TypeScript declaration for webkitSpeechRecognition
declare global {
  interface Window {
    webkitSpeechRecognition: any;
    SpeechRecognition: any;
  }
}

/** Shared Web Audio timeline so consecutive sentence streams play back-to-back without a new jitter cushion. */
export interface PcmTimeline {
  next: number;
  primed: boolean;
}

export interface EmotionClockEvent {
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  /** Offset in ms relative to the acoustic start of this sentence on AudioContext. */
  offsetMs: number;
}

export interface SentenceLedgerMeta {
  turnId: string;
  index: number;
  displayedText: string;
}

export interface SentenceSpeaker {
  /** Prefetches /tts in queue order and plays after the previous sentence; onAudible runs when this sentence starts sounding. */
  enqueue(
    text: string,
    onAudible?: () => void,
    emotion?: string,
    overrideOpts?: Partial<SpeakOptions>,
    ledgerMeta?: SentenceLedgerMeta
  ): void;
  /** Plays a pre-fetched/cached Response (such as a micro-filler) onto the shared timeline without interrupting anything. */
  enqueueCachedResponse(res: Response, onAudible?: () => void): void;
  /** No more sentences: resolves options.onEnd (and optional onSettled) after the last audio finishes or aborts. */
  end(onSettled?: () => void): void;
  cancel(): void;
}

export interface SpeakOptions {
  voiceURI?: string | null;
  rate?: number;
  pitch?: number;
  volume?: number;
  lang?: string;
  engine?: 'qwen3' | 'pocket' | 'kokoro' | 'edge_rvc';
  qwenMode?: 'remote' | 'local' | 'auto';
  qwenRemoteUrl?: string;
  pocketRefVoice?: string;
  pocketVoiceConsent?: boolean;
  emotion?: string;
  instruct?: string;
  stream?: boolean;
  useNeural?: boolean;
  neuralVoice?: string;
  useRvc?: boolean;
  rvcModel?: string;
  rvcPitch?: number;
  rvcIndexRate?: number;
  rvcProtect?: number;
  allowTtsFallback?: boolean;
  allowedTtsFallbacks?: string[];
  onStart?: () => void;
  onEnd?: () => void;
  onError?: (errMessage: string) => void;
  onMetrics?: (metrics: AudioTurnMetrics) => void;
  onAudioWindow?: (startSec: number, endSec: number, completed?: boolean) => void;
  emotionEvents?: EmotionClockEvent[];
  onEmotionEvent?: (ev: EmotionClockEvent) => void;
}

export interface MicConfig {
  mode?: 'ptt' | 'hands_free';
  micDeviceId?: string;
  apiKey?: string;
  sttKeyMode?: 'unified' | 'separate';
  separateGroqSttKey?: string;
  preferLocalStt?: boolean;
  localSttEngine?: 'auto' | 'parakeet' | 'moonshine' | 'whisper';
  allowSttWebSpeechFallback?: boolean;
  vadSensitivity?: number;
  smartTurnEnabled?: boolean;
  speakerphoneMode?: boolean;
  minSpeechMs?: number;
  wakeWordEnabled?: boolean;
  wakeWordPhrases?: string;
  wakeWordWindowSec?: number;
  lang?: string;
}
