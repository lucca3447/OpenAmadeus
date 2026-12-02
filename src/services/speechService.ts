import { BackendService, BACKEND_URL } from './backendService';
import type { MicVAD } from '@ricky0123/vad-web';
import { isVoiced } from './vadGate';
import type { AffectState, AudioTurnMetrics, MouthState } from '../types/amadeus';

export type SpeechCallback = (text: string) => void;
export type SpeechStateCallback = (isListening: boolean) => void;
export type LipSyncCallback = (isOpen: boolean, amplitude: number, mouthState?: MouthState) => void;

/**
 * Pure opt-in bounded PAD cadence modulation (default OFF).
 * Never alters Qwen3 instruct or RVC pitch/protect; forces pitchDelta=0 when useRvc is true.
 */
export function applyAffectProsody(
  baseRate: number,
  basePitch: number,
  affectState: Pick<AffectState, 'pleasure' | 'arousal'> | null | undefined,
  opts?: { enabled?: boolean; useRvc?: boolean }
): { rate: number; pitch: number } {
  const safeRate = Number.isFinite(baseRate) ? baseRate : 1.05;
  const safePitch = Number.isFinite(basePitch) ? basePitch : 1.15;
  if (!opts?.enabled || !affectState) {
    return { rate: safeRate, pitch: safePitch };
  }
  const arousal = Number.isFinite(affectState.arousal) ? affectState.arousal : 0;
  const pleasure = Number.isFinite(affectState.pleasure) ? affectState.pleasure : 0;
  const rateDelta = Math.max(-0.05, Math.min(0.05, arousal * 0.05));
  const rate = Math.max(0.88, Math.min(1.16, Number((safeRate + rateDelta).toFixed(3))));
  const pitchDelta = opts.useRvc
    ? 0
    : Math.max(-0.05, Math.min(0.05, pleasure * 0.02 + arousal * 0.03));
  const pitch = Math.max(0.8, Math.min(1.6, Number((safePitch + pitchDelta).toFixed(3))));
  return { rate, pitch };
}

/** Integer-safe signed percentage formatter required by edge-tts (e.g. '+4%', '-3%'). */
export function formatEdgeRatePercent(rate?: number): string {
  if (typeof rate !== 'number' || !Number.isFinite(rate)) return '+4%';
  const pct = Math.max(-25, Math.min(25, Math.round((rate - 1) * 100)));
  return `${pct >= 0 ? '+' : ''}${pct}%`;
}

/** Integer-safe signed Hz formatter required by edge-tts (e.g. '+10Hz', '-2Hz'). */
export function formatEdgePitchHz(pitch?: number): string {
  if (typeof pitch !== 'number' || !Number.isFinite(pitch)) return '+10Hz';
  const hz = Math.max(-25, Math.min(25, Math.round((pitch - 1) * 20)));
  return `${hz >= 0 ? '+' : ''}${hz}Hz`;
}

/**
 * Classifies vowel openness from Web Audio FFT bins using F1/F2 formant band ratios:
 * - F1 low (250-550 Hz): close/mid vowels (I, U, Ê, Ô) and voiced consonants -> 'half' (01)
 * - F1 high (600-950 Hz): open jaw vowels (A, É, Ó) -> 'open' (02)
 * - F2 (950-2500 Hz): vocal tract confirmation to reject low hum or pure high sibilants (>3000 Hz)
 */
export function classifyFormantMouth(
  bins: Uint8Array,
  sampleRate = 24000
): { mouth: MouthState; amplitude: number } {
  const n = bins.length;
  if (!n) return { mouth: 'closed', amplitude: 0 };
  const binHz = sampleRate / (n * 2);
  const bandMean = (loHz: number, hiHz: number): number => {
    const i0 = Math.max(1, Math.floor(loHz / binHz));
    const i1 = Math.min(n - 1, Math.ceil(hiHz / binHz));
    if (i1 < i0) return 0;
    let sum = 0;
    for (let i = i0; i <= i1; i++) sum += bins[i];
    return sum / (i1 - i0 + 1);
  };

  const f1Close = bandMean(250, 550);
  const f1Open = bandMean(600, 950);
  const f2Band = bandMean(950, 2500);
  const vocalAvg = f1Close * 0.35 + f1Open * 0.4 + f2Band * 0.25;
  const amplitude = Math.min(1.0, vocalAvg / 82.0);

  if (amplitude < 0.14) {
    return { mouth: 'closed', amplitude: 0 };
  }
  const openNorm = f1Open / 255.0;
  if (openNorm > 0.26 && f1Open >= f1Close * 0.88) {
    return { mouth: 'open', amplitude };
  }
  return { mouth: 'half', amplitude };
}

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

export interface SentenceSpeaker {
  /** Prefetches /tts in queue order and plays after the previous sentence; onAudible runs when this sentence starts sounding. */
  enqueue(text: string, onAudible?: () => void, emotion?: string, overrideOpts?: Partial<SpeakOptions>): void;
  /** Plays a pre-fetched/cached Response (such as a micro-filler) onto the shared timeline without interrupting anything. */
  enqueueCachedResponse(res: Response, onAudible?: () => void): void;
  /** No more sentences: resolves options.onEnd after the last audio finishes. */
  end(): void;
  cancel(): void;
}

export interface SpeakOptions {
  voiceURI?: string | null;
  rate?: number;
  pitch?: number;
  volume?: number;
  lang?: string;
  engine?: 'qwen3' | 'kokoro' | 'edge_rvc';
  qwenMode?: 'remote' | 'local' | 'auto';
  qwenRemoteUrl?: string;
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
}

/**
 * Normalizes text for natural-sounding speech synthesis in Portuguese:
 * - Inserts natural breathing pauses into stutters (tsundere persona)
 * - Transcribes acronyms and Steins;Gate lore terms into fluent phonetic Portuguese
 * - Removes markdown formatting and internal tags
 */
export function normalizeForSpeech(rawText: string, lang: string = 'pt-BR'): string {
  let text = rawText || '';

  // 1. Remove emotion, remember, ja and pose tags
  text = text.replace(/<!--[\s\S]*?(?:-->|-+>|>+|$)/gi, '');

  // 2. Preserve **bold** text and remove stage directions / single-asterisk actions (*sorri*, *olha para o lado*)
  text = text.replace(/\*\*([^*]+)\*\*/g, '$1');
  text = text.replace(/\*[^*]+\*/g, '');

  // 3. Remove emoticons (:), :-(, :-D, xD, etc.)
  text = text.replace(/[:;]-?[)(DPpOdD]/g, '');

  // 4. Remove robotic narration phrases like "Aqui vai um sorriso para você"
  text = text.replace(/^(?:claro[,. ]+)?aqui vai um sorriso para voc[eê][.,! ]*/i, 'Um sorriso? Se você faz tanta questão... ');
  text = text.replace(/^(?:aqui est[aá] o meu sorriso|aqui vai o meu sorriso)[.,!:]*/i, '');

  // 5. Remove markdown code blocks, bold, italic, quotes
  text = text.replace(/```[\s\S]*?```/g, '');
  text = text.replace(/`.*?`/g, '');
  text = text.replace(/[*_~#]/g, '');
  text = text.replace(/\[(.*?)\]\(.*?\)/g, '$1');
  text = text.replace(/https?:\/\/\S+/gi, '');

  const normLang = (lang || 'pt-BR').toLowerCase();
  if (normLang.startsWith('ja')) {
    text = text.replace(/\bSteins;Gate\b/gi, 'シュタインズ・ゲート');
    text = text.replace(/@channel\b/gi, 'アットちゃんねる');
  } else if (normLang.startsWith('en')) {
    text = text.replace(/@channel\b/gi, 'at channel');
    text = text.replace(/\bSteins;Gate\b/gi, 'Steins Gate');
    text = text.replace(/\bDr\b\.?\s*Pepper\b/gi, 'Doctor Pepper');
  } else {
    // 4. Steins;Gate Lore & Tech Acronym Pronunciations (PT-BR)
    text = text.replace(/\bSERN\b/g, 'Sérn');
    text = text.replace(/\bLHC\b/g, 'éle agá cê');
    text = text.replace(/@channel\b/gi, 'at channel');
    text = text.replace(/\bchanneler\b/gi, 'channeler');
    text = text.replace(/\bIBN\s*5100\b/gi, 'I B N cinco mil e cem');
    text = text.replace(/\bDr\b\.?\s*Pepper\b/gi, 'Doutor Pepper');
    text = text.replace(/\bSteins;Gate\b/gi, 'Steins Gate');
    text = text.replace(/\bViktor\s*Chondria\b/gi, 'Víktor Chôndria');
    text = text.replace(/\bNullpo\b/gi, 'Núlpo');
    text = text.replace(/\bNurupo\b/gi, 'Nurúpo');
    text = text.replace(/\bKurigohan\b/gi, 'Kúrigohan');
    text = text.replace(/\bKamehameha\b/gi, 'Kamehamêha');
    text = text.replace(/\bHououin\s*Kyouma\b/gi, 'Houôin Kyouma');
    text = text.replace(/\bLabMem\b/gi, 'Lab Mem');
    text = text.replace(/\bReading\s*Steiner\b/gi, 'Ríding Stáiner');
  }

  // 5. Clean up multiple punctuation and whitespace
  text = text.replace(/\.{4,}/g, '...');
  text = text.replace(/\s+/g, ' ').trim();

  return text;
}

const WHISPER_HALLUCINATION_RE =
  /^(?:obrigad[oa](?:\s+por\s+assistir)?|legendas?\s+pela\s+comunidade.*|inscreva-se(?:\s+no\s+canal)?|amara\.org.*|subtitles\s+by.*|thank\s+you\s+for\s+watching.*|you|ご視聴ありがとうございました[。.]*|チャンネル登録.*|字幕.*|おやすみなさい[。.]*|\.+|,|\?+|!+|\s*)$/i;

/**
 * Filters silence hallucinations and fixes phonetic PT-BR STT transcriptions for lore/tech terms
 */
export function normalizeTranscriptLore(rawText: string): string {
  const trimmed = (rawText || '').trim();
  if (!trimmed || WHISPER_HALLUCINATION_RE.test(trimmed.replace(/[.!?,]+$/g, '').trim())) {
    return '';
  }

  return trimmed
    .replace(/\b(?:makise\s+)?(?:curisso|kurisso|curisu|crisu)\b/gi, 'Kurisu')
    .replace(/\b(?:ocabe|okabi|ocabi)\b/gi, 'Okabe')
    .replace(/\b(?:estains?\s*gate|steins?\s*gate|stains?\s*gate|steins\s*gueite)\b/gi, 'Steins;Gate')
    .replace(/\b(?:amadeu)\b/gi, 'Amadeus')
    .replace(/\b(?:nulpo|nurupo|nupo)\b/gi, 'Nullpo')
    .replace(/\b(?:v[ií]ctor\s+c[oô]ndria|viktor\s+condria)\b/gi, 'Viktor Chondria')
    .replace(/\b(?:croma\s*d\s*b|chroma\s*d\s*b)\b/gi, 'ChromaDB')
    .replace(/\b(?:iofine|lo\s+fi|lofi)\b/gi, 'lo-fi')
    .replace(/([a-zA-Z0-9_-]+)\s+ponto\s+m\s*d\b/gi, '$1.md')
    .replace(/\b(?:s[oó]\s+vou\s+(?:uma\s+|a\s+)?anota|s[oó]\s+vou\s+(?:uma\s+|a\s+)?nota|salva\s+anota)\b/gi, 'salva a nota')
    .replace(/\s+/g, ' ')
    .trim();
}

const PRE_ROLL_MAX_SAMPLES = 7200; // 450ms @ 16 kHz
const SPEECH_MAX_SAMPLES = 480000; // 30s safety cap @ 16 kHz

/** Encodes mono PCM16 chunks at sampleRate Hz into a standard 44-byte RIFF/WAVE Blob. */
export function encodePcm16Wav(chunks: Int16Array[], totalSamples: number, sampleRate = 16000): Blob {
  const safeSamples = Math.max(0, totalSamples);
  const dataBytes = safeSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM subchunk size
  view.setUint16(20, 1, true); // AudioFormat = PCM
  view.setUint16(22, 1, true); // NumChannels = 1 (mono)
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // ByteRate = sampleRate * 1 * 16/8
  view.setUint16(32, 2, true); // BlockAlign
  view.setUint16(34, 16, true); // BitsPerSample
  writeAscii(36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  let written = 0;
  for (const chunk of chunks) {
    if (written >= safeSamples) break;
    const take = Math.min(chunk.length, safeSamples - written);
    for (let i = 0; i < take; i++) {
      view.setInt16(offset, chunk[i], true);
      offset += 2;
    }
    written += take;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

export class SpeechService {
  private static recognition: any = null;
  private static isListening = false;
  private static micMode: 'ptt' | 'hands_free' = 'ptt';
  private static groqApiKey = '';
  private static sttKeyMode: 'unified' | 'separate' = 'unified';
  private static separateGroqSttKey = '';
  private static allowSttWebSpeechFallback = true;
  private static vadSensitivity = 1.0;
  private static sttLang = 'pt-BR';

  // Microphone Web Audio & MediaRecorder VAD state
  private static micStream: MediaStream | null = null;
  private static micSource: MediaStreamAudioSourceNode | null = null;
  private static micAnalyser: AnalyserNode | null = null;
  private static mediaRecorder: MediaRecorder | null = null;
  private static recordedChunks: Blob[] = [];
  private static vadAnimFrame: number | null = null;
  private static hasVocalActivity = false;
  private static shouldTranscribeOnStop = false;
  private static isHoldingPtt = false;
  private static pendingWebSpeechInterim = '';
  private static lastVoiceTime = 0;
  private static voiceStartTime = 0;
  private static recordCycleStart = 0;
  private static usingGroqRecorder = false;
  // Silero neural VAD (ONNX in public/vad); null prob until loaded or if it fails -> RMS gate
  private static silero: MicVAD | null = null;
  private static sileroLoading = false;
  private static sileroProb: number | null = null;
  private static smartTurnEnabled = true;
  private static preRollChunks: Int16Array[] = [];
  private static preRollSamples = 0;
  private static speechPcmChunks: Int16Array[] = [];
  private static speechPcmSamples = 0;
  private static turnHoldUntil = 0;
  private static turnHoldUsed = false;
  private static turnCheckInFlight = false;
  private static turnCheckSeq = 0;
  private static turnCheckAbortCtrl: AbortController | null = null;
  private static listenEpoch = 0;
  private static groqAbortCtrl: AbortController | null = null;

  // Callbacks stored from initRecognition
  private static onResultCb: SpeechCallback | null = null;
  private static onStateChangeCb: SpeechStateCallback | null = null;
  private static onErrorCb: ((message: string) => void) | null = null;
  private static onInterimCb: ((text: string) => void) | null = null;
  private static onUtteranceEndCb: (() => void) | null = null;

  // Web Audio API singletons for lip-sync, compression, and oscilloscope
  private static audioCtx: AudioContext | null = null;
  private static analyser: AnalyserNode | null = null;
  private static makeUpGain: GainNode | null = null;
  private static compressor: DynamicsCompressorNode | null = null;
  private static masterGain: GainNode | null = null;
  private static activeSources: Set<AudioBufferSourceNode> = new Set();
  private static neuralAudio: HTMLAudioElement | null = null;
  private static audioSourceConnected = false;
  private static isSpeakingAudio = false;
  private static currentAudioUrl: string | null = null;

  // Listeners for acoustic amplitude and lip flap
  private static lipSyncListeners: Set<LipSyncCallback> = new Set();
  private static lipSyncAnimFrame: number | null = null;
  private static simulatedLipSyncTimeout: number | null = null;
  private static activeAbortController: AbortController | null = null;
  private static speakSeq = 0;
  private static lastSttMs: number | null = null;
  private static lastAudioMetrics: AudioTurnMetrics = { underruns: 0 };

  static consumeLastSttMs(): number | null {
    const val = this.lastSttMs;
    this.lastSttMs = null;
    return val;
  }

  static getLastAudioMetrics(): AudioTurnMetrics {
    return { ...this.lastAudioMetrics };
  }

  static isRecognitionSupported(): boolean {
    if (typeof window === 'undefined') return false;
    const hasWebSpeech = Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
    const hasMediaRecorder = typeof navigator?.mediaDevices?.getUserMedia === 'function' && typeof MediaRecorder !== 'undefined';
    return hasWebSpeech || hasMediaRecorder;
  }

  /**
   * Updates microphone mode, Whisper key policy, WebSpeech fallback policy and VAD sensitivity
   */
  static setMicConfig(config: {
    mode?: 'ptt' | 'hands_free';
    apiKey?: string;
    sttKeyMode?: 'unified' | 'separate';
    separateGroqSttKey?: string;
    allowSttWebSpeechFallback?: boolean;
    vadSensitivity?: number;
    smartTurnEnabled?: boolean;
    lang?: string;
  }): void {
    const prevMode = this.micMode;
    if (config.lang) {
      const l = config.lang.toLowerCase();
      this.sttLang = l.startsWith('ja') ? 'ja-JP' : l.startsWith('en') ? 'en-US' : 'pt-BR';
      if (this.recognition) {
        this.recognition.lang = this.sttLang;
      }
    }
    if (config.mode) {
      this.micMode = config.mode;
    }
    if (config.sttKeyMode) {
      this.sttKeyMode = config.sttKeyMode;
    }
    if (config.separateGroqSttKey !== undefined) {
      const sep = config.separateGroqSttKey.trim();
      this.separateGroqSttKey = sep;
      try {
        if (sep) localStorage.setItem('amadeus_groq_stt_key', sep);
        else localStorage.removeItem('amadeus_groq_stt_key');
      } catch {}
    } else if (!this.separateGroqSttKey) {
      try {
        this.separateGroqSttKey = (localStorage.getItem('amadeus_groq_stt_key') || '').trim();
      } catch {}
    }
    if (config.allowSttWebSpeechFallback !== undefined) {
      this.allowSttWebSpeechFallback = config.allowSttWebSpeechFallback;
    }
    if (typeof config.vadSensitivity === 'number' && !Number.isNaN(config.vadSensitivity)) {
      this.vadSensitivity = Math.max(0.5, Math.min(2.0, config.vadSensitivity));
    }
    if (config.smartTurnEnabled !== undefined) {
      this.smartTurnEnabled = Boolean(config.smartTurnEnabled);
    }
    if (config.apiKey !== undefined) {
      const trimmed = config.apiKey.trim();
      this.groqApiKey = trimmed.startsWith('gsk_') ? trimmed : '';
    }
    if (this.isListening && prevMode !== this.micMode) {
      this.stopListening(true);
      this.startListening();
    }
  }

  static getEffectiveGroqKey(): string {
    if (this.sttKeyMode === 'separate') {
      const sep = this.separateGroqSttKey || (() => {
        try {
          return (localStorage.getItem('amadeus_groq_stt_key') || '').trim();
        } catch {
          return '';
        }
      })();
      return sep.startsWith('gsk_') ? sep : '';
    }
    // Unified mode: use main LLM key if it is a Groq key (gsk_...)
    if (this.groqApiKey.startsWith('gsk_')) return this.groqApiKey;
    try {
      const mainKey = (localStorage.getItem('amadeus_gemini_key') || '').trim();
      return mainKey.startsWith('gsk_') ? mainKey : '';
    } catch {
      return '';
    }
  }

  static getMicAnalyser(): AnalyserNode | null {
    return this.micAnalyser;
  }

  /**
   * Initializes Speech Recognition (STT - Microphone)
   */
  static initRecognition(
    onResult: SpeechCallback,
    onStateChange: SpeechStateCallback,
    onError?: (message: string) => void,
    onInterim?: (text: string) => void,
    onUtteranceEnd?: () => void
  ): boolean {
    this.onUtteranceEndCb = onUtteranceEnd || null;
    this.onResultCb = onResult;
    this.onStateChangeCb = onStateChange;
    this.onErrorCb = onError || null;
    this.onInterimCb = onInterim || null;

    const SpeechRec = typeof window !== 'undefined' ? (window.SpeechRecognition || window.webkitSpeechRecognition) : null;
    if (SpeechRec) {
      try {
        this.recognition = new SpeechRec();
        this.recognition.lang = this.sttLang;
        this.recognition.interimResults = true;

        this.recognition.onstart = () => {
          if (!this.isListening) {
            this.isListening = true;
            this.onStateChangeCb?.(true);
          }
        };

        this.recognition.onresult = (event: any) => {
          let interim = '';
          let finalTranscript = '';
          for (let i = event.resultIndex || 0; i < event.results.length; i++) {
            const res = event.results[i];
            if (res.isFinal) {
              finalTranscript += res[0].transcript;
            } else {
              interim += res[0].transcript;
            }
          }

          if (interim.trim()) {
            this.pendingWebSpeechInterim = interim.trim();
            this.onInterimCb?.(this.pendingWebSpeechInterim);
            if (this.micMode === 'hands_free' && this.isSpeakingAudio && this.pendingWebSpeechInterim.length > 2) {
              this.stopSpeaking();
            }
          }

          if (finalTranscript.trim()) {
            this.pendingWebSpeechInterim = '';
            this.onInterimCb?.('');
            const cleaned = normalizeTranscriptLore(finalTranscript);
            if (cleaned) {
              this.onResultCb?.(cleaned);
            }
          }
        };

        this.recognition.onerror = (event: any) => {
          if (event.error === 'no-speech' || event.error === 'aborted') return;
          console.warn('Speech recognition error:', event.error);
          this.stopListening(true);
          const messages: Record<string, string> = {
            'not-allowed': 'Microfone bloqueado. Permita o uso do microfone nas configurações do navegador.',
            'service-not-allowed': 'Reconhecimento nativo indisponível neste navegador. Configure uma chave Groq (gsk_...) ou use Chrome/Edge.',
            'audio-capture': 'Nenhum microfone encontrado. Verifique se ele está conectado.',
            'network': 'O reconhecimento de voz precisa de conexão com a internet.',
          };
          this.onErrorCb?.(messages[event.error] ?? `Erro no microfone: ${event.error}`);
        };

        this.recognition.onend = () => {
          if (this.isListening && !this.usingGroqRecorder && this.micMode === 'hands_free') {
            try {
              this.recognition.start();
              return;
            } catch {}
          }
          if (!this.usingGroqRecorder) {
            this.stopListening(true);
          }
        };
      } catch (e) {
        console.error('Error initializing Web Speech recognition:', e);
      }
    }

    return this.isRecognitionSupported();
  }

  private static async setupMicAnalyser(): Promise<MediaStream | null> {
    if (!navigator.mediaDevices?.getUserMedia) return null;
    try {
      if (!this.micStream || !this.micStream.active) {
        this.micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      }
      const { ctx } = this.ensureAudioContext();
      if (!this.micAnalyser) {
        this.micAnalyser = ctx.createAnalyser();
        this.micAnalyser.fftSize = 256;
        this.micAnalyser.smoothingTimeConstant = 0.5;
      }
      if (this.micSource) {
        try {
          this.micSource.disconnect();
        } catch {}
      }
      // Connect mic stream ONLY to micAnalyser (never to destination, preventing speaker feedback)
      this.micSource = ctx.createMediaStreamSource(this.micStream);
      this.micSource.connect(this.micAnalyser);
      return this.micStream;
    } catch (err: any) {
      if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
        this.onErrorCb?.('Microfone bloqueado. Clique no cadeado da barra de endereços e permita o acesso ao Microfone.');
      }
      return null;
    }
  }

  private static startRecorderCycle(stream: MediaStream): void {
    if (typeof MediaRecorder === 'undefined') return;
    try {
      const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
          ? 'audio/webm'
          : '';
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      this.recordedChunks = [];
      this.hasVocalActivity = false;
      this.shouldTranscribeOnStop = false;
      this.recordCycleStart = Date.now();
      this.resetTurnBuffer();

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) {
          this.recordedChunks.push(e.data);
        }
      };

      recorder.onstop = () => {
        const chunks = this.recordedChunks;
        const shouldSend = this.shouldTranscribeOnStop;
        const durationMs = Date.now() - this.recordCycleStart;
        this.recordedChunks = [];
        this.shouldTranscribeOnStop = false;

        if (shouldSend && chunks.length > 0 && durationMs >= 220) {
          const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
          this.transcribeWithGroq(blob);
        }

        // Restart fallback MediaRecorder only while Silero neural VAD is not loaded
        if (!this.silero && this.isListening && this.usingGroqRecorder && this.micMode === 'hands_free' && this.micStream?.active) {
          this.startRecorderCycle(this.micStream);
        }
      };

      this.mediaRecorder = recorder;
      recorder.start(100);
    } catch (err) {
      console.warn('[SpeechService] MediaRecorder start failed, falling back to Web Speech:', err);
      this.usingGroqRecorder = false;
    }
  }

  private static async transcribeWithGroq(audioBlob: Blob): Promise<void> {
    const key = this.getEffectiveGroqKey();
    if (!key) return;

    this.groqAbortCtrl?.abort();
    const ctrl = new AbortController();
    this.groqAbortCtrl = ctrl;

    this.onUtteranceEndCb?.(); // end of VAD: lets the sprite react before the transcript arrives
    this.onInterimCb?.('Transcrevendo fala (Whisper Turbo)...');
    try {
      const ext = audioBlob.type.includes('wav')
        ? 'wav'
        : audioBlob.type.includes('mp4')
          ? 'm4a'
          : 'webm';
      const whisperLang = this.sttLang.startsWith('ja') ? 'ja' : this.sttLang.startsWith('en') ? 'en' : 'pt';
      const formData = new FormData();
      formData.append('file', audioBlob, `speech.${ext}`);
      formData.append('model', 'whisper-large-v3-turbo');
      formData.append('language', whisperLang);
      formData.append('temperature', '0');

      const tStt0 = performance.now();
      const res = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {
        method: 'POST',
        headers: { Authorization: `Bearer ${key}` },
        body: formData,
        signal: ctrl.signal,
      });

      this.onInterimCb?.('');
      if (ctrl.signal.aborted) return;
      if (!res.ok) {
        if (res.status === 401 || res.status === 403) {
          this.groqApiKey = '';
          try {
            localStorage.removeItem('amadeus_groq_stt_key');
          } catch {}
        }
        throw new Error(`Groq Whisper HTTP ${res.status}`);
      }

      const data = await res.json();
      if (ctrl.signal.aborted) return;
      const cleaned = normalizeTranscriptLore(data?.text || '');
      if (cleaned) {
        this.lastSttMs = Math.round(performance.now() - tStt0);
        this.onResultCb?.(cleaned);
      }
    } catch (err: any) {
      this.onInterimCb?.('');
      if (err?.name === 'AbortError' || ctrl.signal.aborted) return;
      console.warn('[SpeechService] Groq Whisper STT failed:', err);
      this.onErrorCb?.(`Falha na transcrição de voz (${err?.message || 'erro de rede'}).`);
    } finally {
      if (this.groqAbortCtrl === ctrl) {
        this.groqAbortCtrl = null;
      }
    }
  }

  private static resetTurnBuffer(): void {
    this.speechPcmChunks = [];
    this.speechPcmSamples = 0;
    this.turnHoldUntil = 0;
    this.turnHoldUsed = false;
    this.turnCheckInFlight = false;
    this.turnCheckSeq += 1;
    this.turnCheckAbortCtrl?.abort();
    this.turnCheckAbortCtrl = null;
  }

  private static foldAbandonedOnsetToPreRoll(): void {
    if (this.speechPcmSamples > 0) {
      for (const chunk of this.speechPcmChunks) {
        this.preRollChunks.push(chunk);
        this.preRollSamples += chunk.length;
      }
      while (this.preRollSamples > PRE_ROLL_MAX_SAMPLES && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift();
        if (dropped) this.preRollSamples -= dropped.length;
      }
    }
    this.speechPcmChunks = [];
    this.speechPcmSamples = 0;
  }

  private static appendSileroFrame(frame?: Float32Array): void {
    if (!frame || frame.length === 0 || !this.isListening) return;
    const pcm = new Int16Array(frame.length);
    for (let i = 0; i < frame.length; i++) {
      const clamped = Math.max(-1, Math.min(1, frame[i]));
      pcm[i] = Math.round(clamped * 32767);
    }

    if (this.hasVocalActivity || this.voiceStartTime > 0) {
      if (this.speechPcmSamples === 0 && this.preRollSamples > 0) {
        this.speechPcmChunks = this.preRollChunks;
        this.speechPcmSamples = this.preRollSamples;
        this.preRollChunks = [];
        this.preRollSamples = 0;
      }
      this.speechPcmChunks.push(pcm);
      this.speechPcmSamples += pcm.length;
      while (this.speechPcmSamples > SPEECH_MAX_SAMPLES && this.speechPcmChunks.length > 1) {
        const dropped = this.speechPcmChunks.shift();
        if (dropped) this.speechPcmSamples -= dropped.length;
      }
    } else {
      this.preRollChunks.push(pcm);
      this.preRollSamples += pcm.length;
      while (this.preRollSamples > PRE_ROLL_MAX_SAMPLES && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift();
        if (dropped) this.preRollSamples -= dropped.length;
      }
    }
  }

  private static snapshotSileroPcmBuffer(): ArrayBuffer | null {
    if (this.speechPcmSamples < 4800 || this.speechPcmChunks.length === 0) return null;
    const total = Math.min(this.speechPcmSamples, 128000);
    const out = new Int16Array(total);
    let offset = 0;
    let toSkip = Math.max(0, this.speechPcmSamples - total);
    for (const chunk of this.speechPcmChunks) {
      if (toSkip >= chunk.length) {
        toSkip -= chunk.length;
        continue;
      }
      const slice = toSkip > 0 ? chunk.subarray(toSkip) : chunk;
      toSkip = 0;
      const take = Math.min(slice.length, total - offset);
      out.set(slice.subarray(0, take), offset);
      offset += take;
      if (offset >= total) break;
    }
    return out.buffer;
  }

  private static commitHandsFreeUtterance(): void {
    const sileroActive = this.silero !== null;
    const chunks = this.speechPcmChunks;
    const sampleCount = this.speechPcmSamples;

    this.hasVocalActivity = false;
    this.lastVoiceTime = 0;
    this.resetTurnBuffer();

    if (this.usingGroqRecorder && this.micMode === 'hands_free' && sileroActive) {
      if (sampleCount >= 3600) {
        const wavBlob = encodePcm16Wav(chunks, sampleCount, 16000);
        void this.transcribeWithGroq(wavBlob);
      }
      return;
    }

    if (this.usingGroqRecorder && this.micMode === 'hands_free' && this.mediaRecorder?.state === 'recording') {
      this.shouldTranscribeOnStop = true;
      try {
        this.mediaRecorder.stop();
      } catch {}
    } else if (!this.usingGroqRecorder && this.micMode === 'hands_free' && this.pendingWebSpeechInterim) {
      try {
        this.recognition?.stop();
      } catch {}
    }
  }

  private static startVadLoop(): void {
    if (this.vadAnimFrame) cancelAnimationFrame(this.vadAnimFrame);
    const timeData = new Uint8Array(this.micAnalyser?.fftSize || 256);
    this.voiceStartTime = 0;
    this.lastVoiceTime = 0;
    let noiseFloor = 0.012;

    const checkVad = () => {
      if (!this.isListening || !this.micAnalyser) {
        this.vadAnimFrame = null;
        return;
      }

      // Linear time-domain RMS amplitude (immune to logarithmic dB floor inflation from AGC)
      this.micAnalyser.getByteTimeDomainData(timeData);
      let sumSq = 0;
      for (let i = 0; i < timeData.length; i++) {
        const sample = (timeData[i] - 128) / 128;
        sumSq += sample * sample;
      }
      const rms = Math.sqrt(sumSq / timeData.length);

      // Adapt ambient noise floor only when neither the operator nor Kurisu is speaking
      if (rms < noiseFloor) {
        noiseFloor = Math.max(0.004, noiseFloor * 0.90 + rms * 0.10);
      } else if (!this.hasVocalActivity && !this.isSpeakingAudio && rms < noiseFloor * 1.7) {
        noiseFloor = Math.min(0.045, noiseFloor * 0.98 + rms * 0.02);
      }

      // Apply user VAD sensitivity (higher vadSensitivity = lower threshold = easier to trigger)
      const sensScale = 1 / Math.max(0.5, Math.min(2.0, this.vadSensitivity || 1.0));
      const onsetThreshold = Math.max(0.012, (noiseFloor * 2.1 + 0.009) * sensScale);
      const sustainThreshold = Math.max(0.009, (noiseFloor * 1.6 + 0.006) * sensScale);
      const baseThreshold = this.hasVocalActivity ? sustainThreshold : onsetThreshold;
      // Higher threshold while Kurisu is speaking to prevent speaker echo false barge-ins
      const threshold = this.isSpeakingAudio ? Math.max(onsetThreshold * 2.2, 0.065 * sensScale) : baseThreshold;
      const now = Date.now();

      if (isVoiced({ prob: this.sileroProb, rms, rmsThreshold: threshold, sensitivity: this.vadSensitivity, speaking: this.isSpeakingAudio, active: this.hasVocalActivity })) {
        if (!this.voiceStartTime) this.voiceStartTime = now;
        this.lastVoiceTime = now;
        if (this.turnHoldUntil > 0 || this.turnCheckInFlight) {
          this.turnHoldUntil = 0;
          this.turnHoldUsed = false;
          this.turnCheckSeq += 1;
          this.turnCheckInFlight = false;
          this.turnCheckAbortCtrl?.abort();
          this.turnCheckAbortCtrl = null;
        }

        const minHoldMs = this.isSpeakingAudio ? 180 : 65;
        if (now - this.voiceStartTime >= minHoldMs) {
          if (!this.hasVocalActivity) {
            this.hasVocalActivity = true;
            if (this.usingGroqRecorder) {
              this.onInterimCb?.('Captando sua fala...');
            }
          }
          if (this.micMode === 'hands_free' && this.isSpeakingAudio) {
            // Instant acoustic Barge-In: interrupt Kurisu's speech immediately
            this.stopSpeaking();
          }
        }
      } else {
        if (!this.hasVocalActivity && this.voiceStartTime > 0) {
          this.foldAbandonedOnsetToPreRoll();
        }
        this.voiceStartTime = 0;

        if (this.hasVocalActivity && this.lastVoiceTime > 0) {
          const silenceMs = now - this.lastVoiceTime;
          if (this.micMode === 'ptt') {
            if (silenceMs > 650 && !this.isHoldingPtt) {
              this.stopListening(false);
              return;
            }
          } else {
            const canSemanticCheck = this.smartTurnEnabled && this.silero !== null && this.speechPcmSamples >= 4800;
            if (!canSemanticCheck) {
              if (silenceMs >= 650) {
                this.commitHandsFreeUtterance();
              }
            } else if (silenceMs >= 1250) {
              this.commitHandsFreeUtterance();
            } else if (this.turnHoldUsed) {
              if (now >= this.turnHoldUntil) {
                this.commitHandsFreeUtterance();
              }
            } else if (silenceMs >= 650 && !this.turnCheckInFlight) {
              const pcmBuf = this.snapshotSileroPcmBuffer();
              if (!pcmBuf) {
                this.commitHandsFreeUtterance();
              } else {
                const reqSeq = ++this.turnCheckSeq;
                this.turnCheckAbortCtrl?.abort();
                const abortCtrl = new AbortController();
                this.turnCheckAbortCtrl = abortCtrl;
                this.turnCheckInFlight = true;
                BackendService.checkTurnEnd(pcmBuf, 260, abortCtrl.signal)
                  .then((res) => {
                    if (reqSeq !== this.turnCheckSeq) return;
                    this.turnCheckInFlight = false;
                    if (this.turnCheckAbortCtrl === abortCtrl) this.turnCheckAbortCtrl = null;
                    if (!this.hasVocalActivity || !this.isListening) return;
                    if (res && res.backend === 'smart_turn_onnx' && !res.complete) {
                      this.turnHoldUsed = true;
                      this.turnHoldUntil = Date.now() + 600;
                    } else {
                      this.commitHandsFreeUtterance();
                    }
                  })
                  .catch(() => {
                    if (reqSeq !== this.turnCheckSeq) return;
                    this.turnCheckInFlight = false;
                    if (this.turnCheckAbortCtrl === abortCtrl) this.turnCheckAbortCtrl = null;
                    if (this.hasVocalActivity && this.isListening) {
                      this.commitHandsFreeUtterance();
                    }
                  });
              }
            }
          }
        } else if (
          !this.silero &&
          !this.hasVocalActivity &&
          this.voiceStartTime === 0 &&
          this.usingGroqRecorder &&
          this.micMode === 'hands_free' &&
          this.mediaRecorder?.state === 'recording' &&
          rms < onsetThreshold * 0.8 &&
          now - this.recordCycleStart > 8000
        ) {
          // Trim dead pre-speech silence only on legacy MediaRecorder fallback (never when Silero pre-roll owns capture)
          this.shouldTranscribeOnStop = false;
          try {
            this.mediaRecorder.stop();
          } catch {}
        }
      }

      this.vadAnimFrame = requestAnimationFrame(checkVad);
    };

    this.vadAnimFrame = requestAnimationFrame(checkVad);
  }

  // Loads Silero in the background on the already-open mic; the RMS gate covers the load time and any failure
  private static startSilero(stream: MediaStream, epoch: number): void {
    if (this.silero || this.sileroLoading) return;
    this.sileroLoading = true;
    import('@ricky0123/vad-web')
      .then(({ MicVAD }) =>
        MicVAD.new({
          model: 'v5',
          baseAssetPath: '/vad/',
          onnxWASMBasePath: '/vad/',
          startOnLoad: false,
          audioContext: this.ensureAudioContext().ctx,
          getStream: async () => stream,
          pauseStream: async () => {}, // the stream is owned by stopListening
          onFrameProcessed: (p, frame) => {
            this.sileroProb = p.isSpeech;
            this.appendSileroFrame(frame);
          },
        })
      )
      .then((vad) => {
        if (epoch === this.listenEpoch && this.isListening && this.micStream === stream && !this.silero) {
          this.silero = vad;
          Promise.resolve(vad.start()).catch((err) => {
            console.warn('[SpeechService] Silero VAD start failed:', err);
          });
          // Silero pre-roll now owns Hands-Free capture; stop idle fallback MediaRecorder cleanly
          if (this.micMode === 'hands_free' && !this.hasVocalActivity && this.mediaRecorder?.state === 'recording') {
            this.shouldTranscribeOnStop = false;
            try {
              this.mediaRecorder.stop();
            } catch {}
          }
        } else {
          vad.destroy();
        }
      })
      .catch((err) => console.warn('[SpeechService] Silero VAD unavailable, using RMS gate:', err))
      .finally(() => {
        this.sileroLoading = false;
      });
  }

  static async startListening(): Promise<boolean> {
    if (this.isListening) return true;
    const epoch = ++this.listenEpoch;

    if (this.micMode === 'ptt' && this.isSpeakingAudio) {
      this.stopSpeaking();
    }

    const groqKey = this.getEffectiveGroqKey();
    const canUseGroq = Boolean(groqKey && typeof MediaRecorder !== 'undefined' && typeof navigator?.mediaDevices?.getUserMedia === 'function');

    const stream = await this.setupMicAnalyser();
    if (epoch !== this.listenEpoch) {
      if (this.micSource) {
        try { this.micSource.disconnect(); } catch {}
        this.micSource = null;
      }
      if (this.micStream) {
        this.micStream.getTracks().forEach((t) => t.stop());
        this.micStream = null;
      }
      return false;
    }
    if (stream) this.startSilero(stream, epoch);
    if (!stream && !this.recognition) {
      this.onErrorCb?.('Microfone indisponível neste navegador.');
      return false;
    }

    this.isListening = true;
    this.onStateChangeCb?.(true);

    if (canUseGroq && stream) {
      this.usingGroqRecorder = true;
      this.startRecorderCycle(stream);
      this.startVadLoop();
      return true;
    }

    this.usingGroqRecorder = false;
    if (!this.allowSttWebSpeechFallback) {
      this.stopListening(true);
      this.onErrorCb?.(
        '[MODO ESTRITO STT] Nenhuma chave Groq (gsk_...) ativa para o Whisper e o fallback para reconhecimento do navegador está desativado.'
      );
      return false;
    }

    if (stream) {
      this.startVadLoop();
    }

    if (this.recognition) {
      try {
        // Use single-utterance mode with auto-restart in onend so Chrome finalizes sentences immediately on pause
        this.recognition.continuous = false;
        this.recognition.start();
        return true;
      } catch (e) {
        console.error('Failed to start Web Speech recognition:', e);
      }
    }

    this.stopListening(true);
    return false;
  }

  static stopListening(discard = false): void {
    const wasListening = this.isListening;
    this.listenEpoch += 1;
    this.isListening = false;
    this.isHoldingPtt = false;

    const hadSilero = this.silero !== null;
    const pcmChunks = this.speechPcmChunks;
    const pcmSamples = this.speechPcmSamples;
    const shouldTranscribeSilero =
      !discard &&
      hadSilero &&
      this.usingGroqRecorder &&
      (this.micMode === 'ptt' || this.hasVocalActivity) &&
      pcmSamples >= 3600;

    if (discard) {
      this.groqAbortCtrl?.abort();
      this.groqAbortCtrl = null;
    }

    this.silero?.destroy();
    this.silero = null;
    this.sileroLoading = false;
    this.sileroProb = null;
    this.preRollChunks = [];
    this.preRollSamples = 0;

    if (this.vadAnimFrame) {
      cancelAnimationFrame(this.vadAnimFrame);
      this.vadAnimFrame = null;
    }

    if (shouldTranscribeSilero) {
      this.shouldTranscribeOnStop = false;
      this.hasVocalActivity = false;
      this.resetTurnBuffer();
      const wavBlob = encodePcm16Wav(pcmChunks, pcmSamples, 16000);
      void this.transcribeWithGroq(wavBlob);
    } else {
      const hasRecorderSpeech = !discard && (this.micMode === 'ptt' || this.hasVocalActivity);
      this.resetTurnBuffer();
      if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
        this.shouldTranscribeOnStop = hasRecorderSpeech;
        try {
          this.mediaRecorder.stop();
        } catch {}
      }
      this.hasVocalActivity = false;
    }
    this.mediaRecorder = null;

    if (this.recognition) {
      try {
        this.recognition.stop();
      } catch {}
    }

    if (this.micSource) {
      try {
        this.micSource.disconnect();
      } catch {}
      this.micSource = null;
    }

    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }

    if (wasListening) {
      this.onStateChangeCb?.(false);
    }
  }

  /**
   * Toggles listening on/off
   */
  static toggleListening(): boolean {
    if (this.isListening) {
      this.stopListening(false);
      return false;
    }
    this.startListening();
    return true;
  }

  static startPushToTalk(): void {
    if (this.isListening) return;
    this.isHoldingPtt = true;
    this.startListening();
  }

  static stopPushToTalk(): void {
    this.isHoldingPtt = false;
    if (!this.isListening || this.micMode !== 'ptt') return;
    this.stopListening(false);
  }

  /**
   * Returns list of available browser synthesis voices
   */
  static getAvailableVoices(): Promise<SpeechSynthesisVoice[]> {
    return new Promise((resolve) => {
      if (typeof window === 'undefined' || !window.speechSynthesis) {
        resolve([]);
        return;
      }

      let voices = window.speechSynthesis.getVoices();
      if (voices.length > 0) {
        resolve(voices);
        return;
      }

      window.speechSynthesis.onvoiceschanged = () => {
        voices = window.speechSynthesis.getVoices();
        resolve(voices);
      };
    });
  }

  /**
   * Ensures Web Audio API context and processing chain (makeUpGain -> compressor -> masterGain -> analyser -> destination)
   */
  private static ensureAudioContext(): {
    ctx: AudioContext;
    analyser: AnalyserNode;
    makeUpGain: GainNode;
    compressor: DynamicsCompressorNode;
    masterGain: GainNode;
  } {
    if (!this.audioCtx) {
      const AudioCtxClass = window.AudioContext || (window as any).webkitAudioContext;
      this.audioCtx = new AudioCtxClass();

      // Make-up gain (1.65x / +4.3 dB) to elevate quieter speech segments (RMS ~0.035) before compression
      this.makeUpGain = this.audioCtx.createGain();
      this.makeUpGain.gain.value = 1.65;

      // Dynamics compressor calibrated to the character's empirical dynamic range (RMS 0.033 to 0.215)
      this.compressor = this.audioCtx.createDynamicsCompressor();
      this.compressor.threshold.setValueAtTime(-20, this.audioCtx.currentTime);
      this.compressor.knee.setValueAtTime(14, this.audioCtx.currentTime);
      this.compressor.ratio.setValueAtTime(3.5, this.audioCtx.currentTime);
      this.compressor.attack.setValueAtTime(0.003, this.audioCtx.currentTime);
      this.compressor.release.setValueAtTime(0.25, this.audioCtx.currentTime);

      this.masterGain = this.audioCtx.createGain();
      this.masterGain.gain.value = 1.0;

      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.65;

      // Audio Graph routing
      this.makeUpGain.connect(this.compressor);
      this.compressor.connect(this.masterGain);
      this.masterGain.connect(this.analyser);
      this.analyser.connect(this.audioCtx.destination);
    }
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume().catch(() => {});
    }
    return {
      ctx: this.audioCtx,
      analyser: this.analyser!,
      makeUpGain: this.makeUpGain!,
      compressor: this.compressor!,
      masterGain: this.masterGain!,
    };
  }

  /**
   * Returns the global AnalyserNode for audio visualization (oscilloscope)
   */
  static getAnalyser(): AnalyserNode | null {
    return this.analyser;
  }

  /**
   * Registers a subscriber for real-time lip-sync events (mouth open / close + amplitude)
   */
  static addLipSyncListener(cb: LipSyncCallback): () => void {
    this.lipSyncListeners.add(cb);
    return () => {
      this.lipSyncListeners.delete(cb);
    };
  }

  private static notifyLipSync(isOpen: boolean, amplitude: number, mouthState?: MouthState): void {
    const resolvedMouth: MouthState = mouthState ?? (!isOpen ? 'closed' : amplitude > 0.45 ? 'open' : 'half');
    this.lipSyncListeners.forEach((cb) => {
      try {
        cb(isOpen, amplitude, resolvedMouth);
      } catch {}
    });
  }

  /**
   * Monitors real acoustic audio formants (F1/F2 vowel bands) via FFT and drives 3-stage lip-sync mouth frames
   */
  private static startLipSyncMonitoring(): void {
    if (this.lipSyncAnimFrame) return;

    const dataArray = new Uint8Array(this.analyser?.frequencyBinCount || 256);

    const checkFrame = () => {
      if (!this.isSpeakingAudio) {
        this.notifyLipSync(false, 0, 'closed');
        this.lipSyncAnimFrame = null;
        return;
      }

      if (this.analyser) {
        this.analyser.getByteFrequencyData(dataArray);
        const sr = this.audioCtx?.sampleRate || 24000;
        const { mouth, amplitude } = classifyFormantMouth(dataArray, sr);
        this.notifyLipSync(mouth !== 'closed', amplitude, mouth);
      }

      this.lipSyncAnimFrame = requestAnimationFrame(checkFrame);
    };

    this.lipSyncAnimFrame = requestAnimationFrame(checkFrame);
  }

  /**
   * Main speech function:
   * 1. Tries neural Edge-TTS (FranciscaNeural / ThalitaNeural) via Python backend
   * 2. Falls back seamlessly to browser SpeechSynthesisUtterance if backend offline
   */
  static async speak(text: string, options: SpeakOptions = {}): Promise<void> {
    const cleanText = normalizeForSpeech(text, options.lang);
    if (!cleanText) return;

    this.stopSpeaking();
    const seq = ++this.speakSeq;

    const allowFallback = options.allowTtsFallback !== false;
    const allowedFallbacks = options.allowedTtsFallbacks || ['qwen_local', 'kokoro', 'edge_rvc'];
    const canFallbackWebSpeech = allowFallback && allowedFallbacks.includes('web_speech');

    const health = await BackendService.checkHealth().catch(() => null);
    if (seq !== this.speakSeq) return;
    const useNeural = options.useNeural !== false && Boolean(health);

    if (useNeural || options.engine === 'qwen3' || options.engine === 'kokoro') {
      try {
        await this.speakNeural(cleanText, options);
        return;
      } catch (err: any) {
        if (seq !== this.speakSeq || err?.name === 'AbortError' || String(err?.message || '').includes('interrupted')) {
          return;
        }
        console.warn('[SpeechService] Neural TTS playback failed:', err);
        if (canFallbackWebSpeech) {
          this.speakWebSpeech(cleanText, options);
          return;
        }
        options.onEnd?.();
        options.onError?.(err?.message || '[MODO ESTRITO DE VOZ] Falha ao sintetizar áudio neural.');
        return;
      }
    }

    if (!allowFallback && options.useNeural !== false) {
      options.onEnd?.();
      options.onError?.('[MODO ESTRITO DE VOZ] Servidor de síntese offline e fallback para navegador bloqueado.');
      return;
    }

    this.speakWebSpeech(cleanText, options);
  }

  /**
   * Streams and plays Microsoft Edge-TTS neural speech through Web Audio API
   */
  private static async speakNeural(cleanText: string, options: SpeakOptions): Promise<void> {
    this.ensureAudioContext();

    if (this.activeAbortController) {
      this.activeAbortController.abort();
    }
    const abortCtrl = new AbortController();
    this.activeAbortController = abortCtrl;

    const res = await this.requestNeural(cleanText, options, abortCtrl.signal);
    if (!res) return;
    this.lastAudioMetrics = { underruns: 0 };
    return this.playNeuralResponse(res, options, abortCtrl.signal);
  }

  /** Fires the /tts request; resolves null when aborted. */
  private static async requestNeural(cleanText: string, options: SpeakOptions, signal: AbortSignal): Promise<Response | null> {
    const voice = options.neuralVoice || 'pt-BR-FranciscaNeural';
    const rate = formatEdgeRatePercent(options.rate);
    const pitch = formatEdgePitchHz(options.pitch);
    const tReq0 = performance.now();

    let res: Response;
    try {
      res = await fetch(`${BACKEND_URL}/api/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal,
        body: JSON.stringify({
          text: cleanText,
          lang: options.lang || 'pt-BR',
          engine: options.engine || 'qwen3',
          qwenMode: options.qwenMode || 'remote',
          qwenRemoteUrl: options.qwenMode === 'local' ? undefined : options.qwenRemoteUrl,
          emotion: options.emotion,
          instruct: options.instruct,
          stream: options.stream ?? false,
          voice,
          rate,
          pitch,
          useRvc: Boolean(options.useRvc),
          rvcModel: options.rvcModel || 'KurisuRVCv147',
          rvcPitch: options.rvcPitch ?? 0,
          rvcIndexRate: options.rvcIndexRate ?? 0.75,
          rvcProtect: options.rvcProtect ?? 0.33,
          allowTtsFallback: options.allowTtsFallback !== false,
          allowedTtsFallbacks: options.allowedTtsFallbacks || ['qwen_local', 'kokoro', 'edge_rvc'],
        }),
      });
    } catch (err: any) {
      if (err?.name === 'AbortError' || signal.aborted) {
        return null;
      }
      throw err;
    }

    if (!res.ok) {
      const errJson = await res.json().catch(() => null);
      const detail = errJson?.detail || `Erro HTTP ${res.status} no servidor de síntese vocal.`;
      throw new Error(detail);
    }
    const ttsEngine = res.headers.get('x-tts-engine') || options.engine || 'qwen3';
    const ttsMode = res.headers.get('x-tts-mode') || options.qwenMode || 'remote';
    const ttsFallback = res.headers.get('x-tts-fallback') === 'true';
    const handshakeHeader = res.headers.get('x-tts-handshake-ms');
    const ttsHandshakeMs = handshakeHeader != null ? parseFloat(handshakeHeader) : null;
    this.lastAudioMetrics = {
      ...this.lastAudioMetrics,
      ttsEngine,
      ttsMode,
      ttsFallback,
      ttsHandshakeMs: Number.isFinite(ttsHandshakeMs) ? ttsHandshakeMs : null,
      ttsTtfbMs: this.lastAudioMetrics.ttsTtfbMs ?? Math.round(performance.now() - tReq0),
    };
    options.onMetrics?.({ ...this.lastAudioMetrics });
    return res;
  }

  private static async playNeuralResponse(
    res: Response,
    options: SpeakOptions,
    signal: AbortSignal,
    timeline?: PcmTimeline
  ): Promise<void> {
    const { ctx } = this.ensureAudioContext();

    const contentType = res.headers.get('content-type') || '';
    const audioFormat = res.headers.get('x-audio-format') || '';
    const isPcmStream = contentType.includes('audio/L16') || audioFormat === 'pcm_s16le';

    if (isPcmStream && res.body) {
      return this.playPcmStream(res.body, options, signal, timeline);
    }

    if (timeline?.primed) {
      await this.waitUntilAudioTime(timeline.next, signal);
    }
    const blob = await res.blob();
    if (signal.aborted) return;
    const audioUrl = URL.createObjectURL(blob);
    this.currentAudioUrl = audioUrl;

    if (!this.neuralAudio) {
      this.neuralAudio = new Audio();
      this.neuralAudio.crossOrigin = 'anonymous';
    }

    const audio = this.neuralAudio;
    audio.src = audioUrl;
    audio.volume = 1.0;
    const { makeUpGain, masterGain } = this.ensureAudioContext();
    masterGain.gain.setValueAtTime(options.volume ?? 1.0, ctx.currentTime);

    if (!this.audioSourceConnected) {
      try {
        const sourceNode = ctx.createMediaElementSource(audio);
        sourceNode.connect(makeUpGain);
        this.audioSourceConnected = true;
      } catch (e) {
        console.warn('[SpeechService] Audio source connection note:', e);
      }
    }

    return new Promise((resolve, reject) => {
      const detachHandlers = () => {
        audio.onplay = null;
        audio.onended = null;
        audio.onerror = null;
      };

      audio.onplay = () => {
        this.isSpeakingAudio = true;
        this.startLipSyncMonitoring();
        options.onStart?.();
      };

      audio.onended = () => {
        detachHandlers();
        if (!timeline) {
          this.isSpeakingAudio = false;
          this.notifyLipSync(false, 0);
        }
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        options.onEnd?.();
        resolve();
      };

      audio.onerror = (e) => {
        detachHandlers();
        if (!timeline) {
          this.isSpeakingAudio = false;
          this.notifyLipSync(false, 0);
        }
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        options.onEnd?.();
        reject(e);
      };

      signal.addEventListener(
        'abort',
        () => {
          detachHandlers();
          URL.revokeObjectURL(audioUrl);
          if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
          resolve();
        },
        { once: true }
      );

      audio.play().catch((err) => {
        detachHandlers();
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        reject(err);
      });
    });
  }

  /**
   * Streams raw PCM 16-bit 24kHz audio via Web Audio API AudioBufferSourceNodes.
   * Features:
   * - Remainder byte buffer handling for odd-sized network chunks
   * - 120ms initial jitter buffer to prevent network underrun
   * - GainNode (1.5x) + DynamicsCompressorNode volume normalization
   * - Continuous C0 lip-sync monitoring and exact onStart/onEnd lifecycle
   */
  private static async playPcmStream(
    body: ReadableStream<Uint8Array>,
    options: SpeakOptions,
    signal: AbortSignal,
    timeline?: PcmTimeline
  ): Promise<void> {
    const { ctx, makeUpGain, masterGain } = this.ensureAudioContext();
    masterGain.gain.setValueAtTime(options.volume ?? 1.0, ctx.currentTime);

    const reader = body.getReader();
    signal.addEventListener('abort', () => { reader.cancel().catch(() => {}); }, { once: true });
    let remainder: Uint8Array | null = null;
    let nextStartTime = 0;
    const JITTER_BUFFER_SEC = 0.24; // 240ms initial jitter buffer to protect against remote tunnel packet latency spikes
    let hasStarted = false;

    try {
      while (true) {
        if (signal.aborted) {
          reader.cancel().catch(() => {});
          break;
        }

        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.length === 0) continue;

        // 1. Concatenate leftover byte from previous chunk if present
        let chunk: Uint8Array;
        if (remainder && remainder.length > 0) {
          chunk = new Uint8Array(remainder.length + value.length);
          chunk.set(remainder, 0);
          chunk.set(value, remainder.length);
          remainder = null;
        } else {
          chunk = value;
        }

        // 2. Handle odd byte boundary: preserve 1 remainder byte for next network read
        if (chunk.length % 2 !== 0) {
          remainder = chunk.slice(chunk.length - 1);
          chunk = chunk.subarray(0, chunk.length - 1);
        }

        if (chunk.length === 0) continue;

        // 3. Convert PCM16 LE to Float32 [-1.0, 1.0] using DataView to bypass alignment restrictions
        const numSamples = chunk.length / 2;
        const float32 = new Float32Array(numSamples);
        const dataView = new DataView(chunk.buffer, chunk.byteOffset, chunk.length);
        for (let i = 0; i < numSamples; i++) {
          const sample = dataView.getInt16(i * 2, true);
          float32[i] = sample < 0 ? sample / 32768 : sample / 32767;
        }

        // 4. Create AudioBuffer (24kHz Mono)
        const audioBuffer = ctx.createBuffer(1, numSamples, 24000);
        audioBuffer.copyToChannel(float32, 0);

        // 5. Schedule source node seamlessly
        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(makeUpGain);

        const now = ctx.currentTime;
        if (!hasStarted && timeline?.primed) {
          // Continuing a sentence queue: stay gapless unless the previous audio already ran dry
          nextStartTime = timeline.next >= now ? timeline.next : now + JITTER_BUFFER_SEC;
        } else if (!hasStarted) {
          nextStartTime = now + JITTER_BUFFER_SEC;
        } else if (nextStartTime < now) {
          // Underrun: rebuffer with a real cushion; a 15ms lead just underruns again on every late chunk (stutter)
          this.lastAudioMetrics.underruns += 1;
          options.onMetrics?.({ ...this.lastAudioMetrics });
          nextStartTime = now + JITTER_BUFFER_SEC;
        }

        source.start(nextStartTime);
        this.activeSources.add(source);

        source.onended = () => {
          this.activeSources.delete(source);
        };

        if (!hasStarted) {
          hasStarted = true;
          this.isSpeakingAudio = true;
          this.startLipSyncMonitoring();
          if (timeline) {
            // Reveal (subtitle/state) when this sentence is actually audible, not when it is scheduled
            const audibleInMs = Math.max(0, (nextStartTime - now) * 1000);
            const revealTimer = window.setTimeout(() => { if (!signal.aborted) options.onStart?.(); }, audibleInMs);
            signal.addEventListener('abort', () => window.clearTimeout(revealTimer), { once: true });
          } else {
            options.onStart?.();
          }
        }

        nextStartTime += audioBuffer.duration;
        if (timeline) {
          timeline.next = nextStartTime;
          timeline.primed = true;
        }
      }

      if (!hasStarted && !signal.aborted && timeline) {
        options.onStart?.();
      }

      // Wait until all scheduled audio buffers have finished playing (the sentence queue waits once, at its end)
      if (hasStarted && !timeline) {
        const remainingSec = Math.max(0, nextStartTime - ctx.currentTime);
        if (remainingSec > 0 && !signal.aborted) {
          await new Promise<void>((resolve) => {
            const timeoutId = window.setTimeout(resolve, remainingSec * 1000);
            signal.addEventListener(
              'abort',
              () => {
                clearTimeout(timeoutId);
                resolve();
              },
              { once: true }
            );
          });
        }
      }
    } finally {
      reader.releaseLock();
      if (hasStarted && !timeline && !signal.aborted) {
        this.isSpeakingAudio = false;
        this.notifyLipSync(false, 0);
        options.onEnd?.();
      }
    }
  }

  private static waitUntilAudioTime(target: number, signal: AbortSignal): Promise<void> {
    const { ctx } = this.ensureAudioContext();
    const ms = Math.max(0, (target - ctx.currentTime) * 1000);
    if (ms === 0 || signal.aborted) return Promise.resolve();
    return new Promise<void>((resolve) => {
      const id = window.setTimeout(resolve, ms);
      signal.addEventListener('abort', () => { clearTimeout(id); resolve(); }, { once: true });
    });
  }

  /**
   * Sentence-level TTS queue for LLM streaming (v0.2.2): each sentence's /tts request is fired as soon as it is
   * enqueued (prefetch) while earlier sentences are still sounding. stopSpeaking() (barge-in) aborts everything.
   */
  static createSentenceSpeaker(options: SpeakOptions): SentenceSpeaker {
    this.stopSpeaking();
    this.lastAudioMetrics = { underruns: 0 };
    const ctrl = new AbortController();
    this.activeAbortController = ctrl;
    const { signal } = ctrl;
    const timeline: PcmTimeline = { next: 0, primed: false };
    const canFallbackWebSpeech =
      options.allowTtsFallback !== false && (options.allowedTtsFallbacks || ['qwen_local', 'kokoro', 'edge_rvc']).includes('web_speech');
    let fetchQueue: Promise<void> = Promise.resolve();
    let chain: Promise<void> = Promise.resolve();
    let started = false;
    let finished = false;
    let errorShown = false;

    const finishOnce = () => {
      if (finished) return;
      finished = true;
      if (started) options.onEnd?.();
    };

    signal.addEventListener(
      'abort',
      () => {
        this.isSpeakingAudio = false;
        this.notifyLipSync(false, 0);
        finishOnce();
      },
      { once: true }
    );

    return {
      enqueue: (text, onAudible, emotion, overrideOpts) => {
        const sentenceOpts: SpeakOptions = {
          ...options,
          ...(overrideOpts || {}),
          ...(emotion ? { emotion } : {}),
        };
        const clean = normalizeForSpeech(text, sentenceOpts.lang);
        if (!clean) {
          chain = chain.then(async () => {
            if (timeline.primed) await this.waitUntilAudioTime(timeline.next, signal);
            if (!signal.aborted) {
              if (!started && onAudible) {
                started = true;
                options.onStart?.();
              }
              onAudible?.();
            }
          });
          return;
        }
        // Serialize GPU worker HTTP fetches so sentence N+1 prefetches right after sentence N finishes downloading (while N is still playing)
        let releaseFetch!: () => void;
        const fetchDone = new Promise<void>((r) => { releaseFetch = r; });
        const prevFetch = fetchQueue;
        fetchQueue = prevFetch.then(() => fetchDone);

        const pending = prevFetch
          .then(async () => {
            if (signal.aborted) { releaseFetch(); return null; }
            const res = await this.requestNeural(clean, sentenceOpts, signal);
            if (!res) { releaseFetch(); return null; }
            const ct = res.headers.get('content-type') || '';
            const fmt = res.headers.get('x-audio-format') || '';
            if (ct.includes('audio/L16') || fmt === 'pcm_s16le') {
              return { res, isStream: true };
            }
            const buf = await res.arrayBuffer();
            releaseFetch();
            return { res: new Response(buf, { status: res.status, headers: res.headers }), isStream: false };
          })
          .catch((e) => {
            releaseFetch();
            return e as Error;
          });

        chain = chain.then(async () => {
          if (signal.aborted) {
            releaseFetch();
            const item = await pending.catch(() => null);
            if (item && !(item instanceof Error) && item.isStream) {
              item.res.body?.cancel().catch(() => {});
            }
            return;
          }
          let revealed = false;
          const reveal = () => {
            if (revealed || signal.aborted) return;
            revealed = true;
            if (!started) {
              started = true;
              options.onStart?.();
            }
            onAudible?.();
          };
          try {
            const item = await pending;
            if (signal.aborted) {
              if (item && !(item instanceof Error) && item.isStream) {
                item.res.body?.cancel().catch(() => {});
              }
              releaseFetch();
              return;
            }
            if (item instanceof Error) throw item;
            if (!item) { reveal(); return; }
            try {
              await this.playNeuralResponse(item.res, { ...sentenceOpts, onStart: reveal, onEnd: undefined }, signal, timeline);
            } finally {
              if (item.isStream) releaseFetch();
            }
          } catch (err: any) {
            if (signal.aborted || err?.name === 'AbortError') return;
            if (canFallbackWebSpeech) {
              await this.waitUntilAudioTime(timeline.next, signal);
              if (signal.aborted) return;
              await new Promise<void>((resolve) => this.speakWebSpeech(clean, { ...sentenceOpts, onStart: reveal, onEnd: resolve }, signal));
              return;
            }
            if (!errorShown) {
              errorShown = true;
              options.onError?.(err?.message || '[MODO ESTRITO DE VOZ] Falha ao sintetizar áudio neural.');
            }
            reveal();
          }
        });
      },
      enqueueCachedResponse: (res, onAudible) => {
        if (!res || signal.aborted) return;
        chain = chain.then(async () => {
          if (signal.aborted) return;
          let revealed = false;
          const reveal = () => {
            if (revealed || signal.aborted) return;
            revealed = true;
            if (!started) {
              started = true;
              options.onStart?.();
            }
            onAudible?.();
          };
          try {
            await this.playNeuralResponse(res, { ...options, onStart: reveal, onEnd: undefined }, signal, timeline);
          } catch {
            // Cached micro-fillers never emit blocking voice errors
          }
        });
      },
      end: () => {
        chain = chain.then(async () => {
          await this.waitUntilAudioTime(timeline.next, signal);
          if (signal.aborted) {
            finishOnce();
            return;
          }
          this.isSpeakingAudio = false;
          this.notifyLipSync(false, 0);
          finishOnce();
        });
      },
      cancel: () => {
        if (this.activeAbortController === ctrl) this.stopSpeaking();
        else ctrl.abort();
      },
    };
  }

  /**
   * Fetches a disk-cached vocal micro-filler strictly matching the active voice profile (returns null on 204 cache miss).
   */
  static async fetchCachedFiller(
    options: SpeakOptions,
    variant = 0,
    signal?: AbortSignal
  ): Promise<Response | null> {
    const engine = options.engine || 'qwen3';
    const qwenMode = options.qwenMode || 'remote';
    const useRvc = Boolean(options.useRvc);
    const rvcModel = options.rvcModel || 'KurisuRVCv147';
    const voice = options.neuralVoice || 'pt-BR-FranciscaNeural';
    const lang = (options.lang || 'pt').toLowerCase();

    const params = new URLSearchParams({
      engine,
      qwen_mode: qwenMode,
      use_rvc: String(useRvc),
      rvc_model: rvcModel,
      rvc_pitch: String(options.rvcPitch ?? 0),
      voice,
      lang,
      variant: String(variant),
    });

    const timeoutCtrl = new AbortController();
    const timer = window.setTimeout(() => timeoutCtrl.abort(), 300);
    const onExternalAbort = () => timeoutCtrl.abort();
    signal?.addEventListener('abort', onExternalAbort, { once: true });

    try {
      const res = await fetch(`${BACKEND_URL}/api/voice/filler?${params.toString()}`, {
        signal: timeoutCtrl.signal,
      });
      if (res.status === 200) return res;
    } catch {
      // ignore timeout or offline backend
    } finally {
      window.clearTimeout(timer);
      signal?.removeEventListener('abort', onExternalAbort);
    }
    return null;
  }

  /**
   * Lazily generates and caches a micro-filler clip in the active timbre during idle time.
   */
  static async warmFillerCache(options: SpeakOptions, variant = 0): Promise<void> {
    try {
      await fetch(`${BACKEND_URL}/api/voice/filler/warm`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          engine: options.engine || 'qwen3',
          qwen_mode: options.qwenMode || 'remote',
          qwen_remote_url: options.qwenRemoteUrl,
          use_rvc: Boolean(options.useRvc),
          rvc_model: options.rvcModel || 'KurisuRVCv147',
          rvc_pitch: options.rvcPitch ?? 0,
          rvc_index_rate: options.rvcIndexRate ?? 0.75,
          rvc_protect: options.rvcProtect ?? 0.33,
          voice: options.neuralVoice || 'pt-BR-FranciscaNeural',
          rate: formatEdgeRatePercent(options.rate),
          pitch: formatEdgePitchHz(options.pitch),
          lang: (options.lang || 'pt').toLowerCase(),
          variant,
        }),
      });
    } catch {
      // silent background warm failure
    }
  }

  /**
   * Browser-native SpeechSynthesisUtterance with word-boundary syllable lip-sync
   */
  private static speakWebSpeech(cleanText: string, options: SpeakOptions, signal?: AbortSignal): void {
    if (typeof window === 'undefined' || !window.speechSynthesis || signal?.aborted) {
      options.onEnd?.();
      return;
    }

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = options.rate ?? 1.05;
    utterance.pitch = options.pitch ?? 1.15;
    utterance.volume = options.volume ?? 1.0;
    utterance.lang = options.lang ?? 'pt-BR';

    if (options.voiceURI) {
      const voices = window.speechSynthesis.getVoices();
      const selected = voices.find((v) => v.voiceURI === options.voiceURI);
      if (selected) {
        utterance.voice = selected;
      }
    }

    let settled = false;
    const settle = () => {
      if (settled) return;
      settled = true;
      signal?.removeEventListener('abort', onAbort);
      if (this.simulatedLipSyncTimeout) {
        clearTimeout(this.simulatedLipSyncTimeout);
        this.simulatedLipSyncTimeout = null;
      }
      this.isSpeakingAudio = false;
      this.notifyLipSync(false, 0);
      options.onEnd?.();
    };
    const onAbort = () => {
      try {
        window.speechSynthesis.cancel();
      } catch {}
      settle();
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    utterance.onstart = () => {
      if (settled) return;
      this.isSpeakingAudio = true;
      options.onStart?.();
    };

    // Word boundary event for vowel-aware syllable mouth movements
    utterance.onboundary = (event) => {
      if (settled) return;
      if (event.name === 'word') {
        const slice = cleanText.slice(event.charIndex || 0, (event.charIndex || 0) + 6);
        const hasOpenVowel = /[aáàâãéêóあかさたなはまやらわがざだばぱ]/i.test(slice);
        this.notifyLipSync(true, hasOpenVowel ? 0.78 : 0.42, hasOpenVowel ? 'open' : 'half');
        if (this.simulatedLipSyncTimeout) clearTimeout(this.simulatedLipSyncTimeout);
        this.simulatedLipSyncTimeout = window.setTimeout(() => {
          this.notifyLipSync(false, 0, 'closed');
        }, 125);
      }
    };

    utterance.onend = settle;

    utterance.onerror = (e) => {
      if (e.error !== 'interrupted' && e.error !== 'canceled') {
        console.warn('Speech synthesis error:', e.error);
      }
      settle();
    };

    window.speechSynthesis.speak(utterance);
  }

  /**
   * Stops any ongoing speech synthesis (neural or browser)
   */
  static stopSpeaking(): void {
    this.speakSeq += 1;
    BackendService.cancelChatStream(); // barge-in also stops LLM generation (v0.2.2)
    if (this.activeAbortController) {
      this.activeAbortController.abort();
      this.activeAbortController = null;
    }

    this.isSpeakingAudio = false;
    this.notifyLipSync(false, 0);

    for (const source of this.activeSources) {
      try {
        source.stop();
        source.disconnect();
      } catch {}
    }
    this.activeSources.clear();

    if (this.simulatedLipSyncTimeout) {
      clearTimeout(this.simulatedLipSyncTimeout);
      this.simulatedLipSyncTimeout = null;
    }

    if (this.currentAudioUrl) {
      URL.revokeObjectURL(this.currentAudioUrl);
      this.currentAudioUrl = null;
    }

    if (this.neuralAudio) {
      try {
        this.neuralAudio.onplay = null;
        this.neuralAudio.onended = null;
        this.neuralAudio.onerror = null;
        this.neuralAudio.pause();
        this.neuralAudio.removeAttribute('src');
        this.neuralAudio.load();
      } catch {}
    }

    if (typeof window !== 'undefined' && window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
  }
}
