import type { MicVAD } from '@ricky0123/vad-web';
import { BackendService } from '../backendService';
import { encodePcm16Wav, isLowConfidenceWhisperOutput, normalizeTranscriptLore } from '../speechDsp';
import {
  getEffectiveMinSpeechMs,
  isVoiced,
  normalizeMicRmsToVoiceAmp,
  shouldCommitUtterance,
} from '../vadGate';
import type { SpeechAudioEngine } from './audioEngine';
import { PcmCaptureBuffer, SMART_TURN_MIN_SAMPLES } from './pcmCaptureBuffer';
import { DEFAULT_WAKE_WORD_PHRASES, matchWakeWord, parseWakeWordPhrases } from './wakeWord';
import type { MicConfig, SpeechCallback, SpeechStateCallback } from './types';
import type { VoiceTurnDecision, VoiceWakeTriggeredEvent } from './voiceDuplexClient';

export interface VoiceDuplexMicBridge {
  isActive(): boolean;
  isTurnActive?(turnSeq: number): boolean;
  isLocalKwsActive?(): boolean;
  setWakeStandby?(active: boolean): boolean;
  sendWakeStandbyFrame?(frame: Float32Array | Int16Array): boolean;
  onVadSpeech(turnSeq: number, initialChunks?: readonly Int16Array[]): boolean;
  sendAudioFrame(frame: Float32Array | Int16Array): boolean;
  checkTurnEnd(turnSeq: number, silenceMs: number, voicedMs: number): Promise<VoiceTurnDecision | null>;
  commitUtterance(
    turnSeq: number,
    opts: { lang: string; sttEngine: string; wakeWordGated: boolean }
  ): Promise<{ handled: boolean; transcript?: string; latencyMs?: number }>;
  cancelTurn(turnSeq: number): void;
}

interface ChromiumAudioConstraints extends MediaTrackConstraints {
  googEchoCancellation?: boolean;
  googExperimentalEchoCancellation?: boolean;
  googAutoGainControl?: boolean;
  googAutoGainControl2?: boolean;
  googNoiseSuppression?: boolean;
  googHighpassFilter?: boolean;
}

/**
 * Manages microphone capture, Silero neural VAD, Smart Turn end-of-turn detection,
 * Groq Whisper Turbo STT, MediaRecorder fallback, and browser Web Speech recognition.
 */
export class MicCaptureController {
  private readonly engine: SpeechAudioEngine;
  private readonly onBargeIn: () => void;
  private readonly onSoftDuck?: () => void;
  private readonly onRestoreDuck?: () => void;
  private readonly pcmBuffer = new PcmCaptureBuffer();

  private recognition: any = null;
  private isListening = false;
  private isStarting = false;
  private micMode: 'ptt' | 'hands_free' = 'ptt';
  private micDeviceId = '';
  private groqApiKey = '';
  private sttKeyMode: 'unified' | 'separate' = 'unified';
  private separateGroqSttKey = '';
  private preferLocalStt = false;
  private localSttEngine: 'auto' | 'parakeet' | 'moonshine' | 'whisper' = 'auto';
  private localSttAvailable = false;
  private allowSttWebSpeechFallback = true;
  private vadSensitivity = 1.0;
  private speakerphoneMode = false;
  private minSpeechMs = 350;
  private wakeWordEnabled = false;
  private wakeWordPhrases: string[] = parseWakeWordPhrases(DEFAULT_WAKE_WORD_PHRASES);
  private wakeWordWindowSec = 15;
  private wakeWindowUntil = 0;
  private stripNextWakePrefix = false;
  private duplexBridge: VoiceDuplexMicBridge | null = null;
  private duplexTurnSeq = 0;
  private duplexTurnActiveSeq = 0;
  private voicedDurationMs = 0;
  private sttLang = 'pt-BR';

  // Microphone Web Audio & MediaRecorder VAD state
  private micStream: MediaStream | null = null;
  private micSource: MediaStreamAudioSourceNode | null = null;
  private micAnalyser: AnalyserNode | null = null;
  private mediaRecorder: MediaRecorder | null = null;
  private recordedChunks: Blob[] = [];
  private vadTimer: number | null = null;
  private deferredStopStream: MediaStream | null = null;
  private deferredStopTimer: number | null = null;
  private hasVocalActivity = false;
  private shouldTranscribeOnStop = false;
  private isHoldingPtt = false;
  private ttsEchoGuardUntil = 0;
  private wasEngineSpeaking = false;
  private pendingWebSpeechInterim = '';
  private lastVoiceTime = 0;
  private voiceStartTime = 0;
  private recordCycleStart = 0;
  private usingGroqRecorder = false;

  // Silero neural VAD (ONNX in public/vad); null prob until loaded or if it fails -> RMS gate
  private silero: MicVAD | null = null;
  private sileroLoading = false;
  private sileroProb: number | null = null;
  private smartTurnEnabled = true;
  private turnHoldUntil = 0;
  private turnHoldUsed = false;
  private turnCheckInFlight = false;
  private turnCheckSeq = 0;
  private turnCheckAbortCtrl: AbortController | null = null;
  private listenEpoch = 0;
  private groqAbortCtrl: AbortController | null = null;
  private lastSttMs: number | null = null;
  private latestUserVoiceAmp = 0;

  // Callbacks stored from initRecognition
  private onResultCb: SpeechCallback | null = null;
  private onStateChangeCb: SpeechStateCallback | null = null;
  private onErrorCb: ((message: string) => void) | null = null;
  private onInterimCb: ((text: string) => void) | null = null;
  private onUtteranceEndCb: (() => void) | null = null;
  private onTranscribingCb: ((transcribing: boolean) => void) | null = null;

  constructor(
    engine: SpeechAudioEngine,
    onBargeIn: () => void,
    onSoftDuck?: () => void,
    onRestoreDuck?: () => void
  ) {
    this.engine = engine;
    this.onBargeIn = onBargeIn;
    this.onSoftDuck = onSoftDuck;
    this.onRestoreDuck = onRestoreDuck;
  }

  consumeLastSttMs(): number | null {
    const val = this.lastSttMs;
    this.lastSttMs = null;
    return val;
  }

  getLatestUserVoiceAmp(): number {
    return this.isListening ? this.latestUserVoiceAmp : 0;
  }

  setDuplexBridge(bridge: VoiceDuplexMicBridge | null): void {
    this.duplexBridge = bridge;
  }

  private shouldUseLocalStt(): boolean {
    return this.localSttAvailable && (this.preferLocalStt || !this.getEffectiveGroqKey());
  }

  private isDuplexTurnReady(turnSeq: number): boolean {
    if (turnSeq <= 0 || this.duplexTurnActiveSeq !== turnSeq) return false;
    if (!this.shouldUseLocalStt() || !this.duplexBridge?.isActive()) return false;
    return this.duplexBridge.isTurnActive ? this.duplexBridge.isTurnActive(turnSeq) : true;
  }

  private isWakeWordGatedNow(): boolean {
    return this.wakeWordEnabled && this.micMode === 'hands_free' && Date.now() >= this.wakeWindowUntil;
  }

  private isLocalKwsStandbyNow(): boolean {
    return (
      this.silero !== null &&
      this.isWakeWordGatedNow() &&
      Boolean(this.duplexBridge?.isLocalKwsActive?.())
    );
  }

  /** Called when server-side sherpa-onnx KeywordSpotter triggers `wake.triggered` on /api/voice/ws. */
  handleLocalWakeTriggered(ev: VoiceWakeTriggeredEvent): void {
    if (!this.isListening || this.micMode !== 'hands_free' || !this.wakeWordEnabled) {
      return;
    }
    const winSec = Math.max(5, Math.min(60, Math.round(ev.windowSec || this.wakeWordWindowSec)));
    this.wakeWindowUntil = Date.now() + winSec * 1000;
    this.stripNextWakePrefix = true;
    this.duplexBridge?.setWakeStandby?.(false);

    const readyHint = this.sttLang.startsWith('ja')
      ? 'はい、聞いてるよ…'
      : this.sttLang.startsWith('zh')
        ? `正在聆听（${ev.rawPhrase || ev.keyword}）...`
        : this.sttLang.startsWith('en')
          ? `Listening (${ev.rawPhrase || ev.keyword})...`
          : `Ouvindo você (${ev.rawPhrase || ev.keyword})...`;
    this.onInterimCb?.(readyHint);

    // If user is already mid-utterance ("Amadeus, what time is it?"), immediately promote buffered
    // pre-roll + onset PCM to a live WS utterance turn with zero frame loss.
    if (this.voiceStartTime > 0 || this.hasVocalActivity) {
      this.hasVocalActivity = true;
      this.lastVoiceTime = Date.now();
      if (this.shouldUseLocalStt() && this.duplexBridge?.isActive()) {
        this.duplexTurnSeq += 1;
        const seedChunks = this.pcmBuffer.promoteAndSnapshotSpeechChunks();
        const seeded = this.duplexBridge.onVadSpeech(this.duplexTurnSeq, seedChunks);
        this.duplexTurnActiveSeq = seeded ? this.duplexTurnSeq : 0;
      }
    }
  }

  isRecognitionSupported(): boolean {
    if (typeof window === 'undefined') return false;
    const hasWebSpeech = Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
    const hasMediaRecorder =
      typeof navigator?.mediaDevices?.getUserMedia === 'function' && typeof MediaRecorder !== 'undefined';
    return hasWebSpeech || hasMediaRecorder;
  }

  /**
   * Updates microphone mode, Whisper key policy, WebSpeech fallback policy and VAD sensitivity.
   */
  setMicConfig(config: MicConfig): void {
    const prevMode = this.micMode;
    const prevDeviceId = this.micDeviceId;
    const prevSpeakerphone = this.speakerphoneMode;
    if (config.lang) {
      const l = config.lang.toLowerCase();
      this.sttLang = l.startsWith('ja')
        ? 'ja-JP'
        : l.startsWith('zh')
          ? 'zh-CN'
          : l.startsWith('en')
            ? 'en-US'
            : 'pt-BR';
      if (this.recognition) {
        this.recognition.lang = this.sttLang;
      }
    }
    if (config.mode) {
      this.micMode = config.mode;
    }
    if (config.micDeviceId !== undefined) {
      this.micDeviceId = config.micDeviceId.trim();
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
    if (config.preferLocalStt !== undefined) {
      this.preferLocalStt = Boolean(config.preferLocalStt);
    }
    if (config.localSttEngine !== undefined) {
      this.localSttEngine = config.localSttEngine;
    }
    if (typeof config.vadSensitivity === 'number' && !Number.isNaN(config.vadSensitivity)) {
      this.vadSensitivity = Math.max(0.5, Math.min(2.0, config.vadSensitivity));
    }
    if (config.smartTurnEnabled !== undefined) {
      this.smartTurnEnabled = Boolean(config.smartTurnEnabled);
    }
    if (config.speakerphoneMode !== undefined) {
      this.speakerphoneMode = Boolean(config.speakerphoneMode);
    }
    if (typeof config.minSpeechMs === 'number' && !Number.isNaN(config.minSpeechMs)) {
      this.minSpeechMs = Math.max(100, Math.min(1200, Math.round(config.minSpeechMs)));
    }
    if (config.wakeWordEnabled !== undefined) {
      const nextWake = Boolean(config.wakeWordEnabled);
      this.wakeWordEnabled = nextWake;
      if (!nextWake) {
        this.wakeWindowUntil = 0;
        this.duplexBridge?.setWakeStandby?.(false);
      } else if (this.isListening && this.silero !== null && this.isWakeWordGatedNow()) {
        this.duplexBridge?.setWakeStandby?.(true);
      }
    }
    if (config.wakeWordPhrases !== undefined) {
      this.wakeWordPhrases = parseWakeWordPhrases(config.wakeWordPhrases);
    }
    if (typeof config.wakeWordWindowSec === 'number' && !Number.isNaN(config.wakeWordWindowSec)) {
      this.wakeWordWindowSec = Math.max(5, Math.min(60, Math.round(config.wakeWordWindowSec)));
    }
    if (config.apiKey !== undefined) {
      const trimmed = config.apiKey.trim();
      this.groqApiKey = trimmed.startsWith('gsk_') ? trimmed : '';
    }
    const needsWhisperUpgrade =
      this.isListening &&
      !this.usingGroqRecorder &&
      (this.localSttAvailable || Boolean(this.getEffectiveGroqKey()));
    if (
      this.isListening &&
      (prevMode !== this.micMode ||
        prevDeviceId !== this.micDeviceId ||
        prevSpeakerphone !== this.speakerphoneMode ||
        needsWhisperUpgrade)
    ) {
      this.stopListening(true);
      void this.startListening();
    }
  }

  /** Applies Silero-VAD-gated Wake Word filter in hands-free mode before invoking LLM turns. */
  private deliverTranscript(cleaned: string): void {
    if (!cleaned) return;
    if (this.micMode !== 'hands_free' || !this.wakeWordEnabled) {
      this.onResultCb?.(cleaned);
      return;
    }

    const now = Date.now();
    if (now < this.wakeWindowUntil) {
      this.wakeWindowUntil = now + this.wakeWordWindowSec * 1000;
      if (this.stripNextWakePrefix) {
        this.stripNextWakePrefix = false;
        const hit = matchWakeWord(cleaned, this.wakeWordPhrases);
        if (hit.matched) {
          if (hit.remainder) {
            this.onResultCb?.(hit.remainder);
          }
          return;
        }
      }
      this.onResultCb?.(cleaned);
      return;
    }

    const hit = matchWakeWord(cleaned, this.wakeWordPhrases);
    if (!hit.matched) {
      const standbyHint = this.sttLang.startsWith('ja')
        ? `待機中 (「${this.wakeWordPhrases[0]}」と呼んでください)`
        : this.sttLang.startsWith('zh')
          ? `待机中（请说出“${this.wakeWordPhrases[0]}”）`
          : this.sttLang.startsWith('en')
            ? `Wake word standby (say "${this.wakeWordPhrases[0]}")`
            : `Standby: diga "${this.wakeWordPhrases[0]}"...`;
      this.onInterimCb?.(standbyHint);
      window.setTimeout(() => this.onInterimCb?.(''), 1400);
      return;
    }

    this.wakeWindowUntil = now + this.wakeWordWindowSec * 1000;
    if (hit.remainder) {
      this.onResultCb?.(hit.remainder);
    } else {
      const readyHint = this.sttLang.startsWith('ja')
        ? 'はい、聞いてるよ…'
        : this.sttLang.startsWith('zh')
          ? '在听，请说…'
          : this.sttLang.startsWith('en')
            ? 'Listening...'
            : 'Ouvindo você...';
      this.onInterimCb?.(readyHint);
      window.setTimeout(() => this.onInterimCb?.(''), 1800);
    }
  }

  getEffectiveGroqKey(): string {
    if (this.sttKeyMode === 'separate') {
      const sep =
        this.separateGroqSttKey ||
        (() => {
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

  setLocalSttAvailable(available: boolean): void {
    const next = Boolean(available);
    const prev = this.localSttAvailable;
    this.localSttAvailable = next;
    // Promote an active Web Speech fallback session as soon as local Whisper becomes ready
    if (next && !prev && this.isListening && !this.usingGroqRecorder) {
      this.stopListening(true);
      void this.startListening();
    }
  }

  isLocalSttAvailable(): boolean {
    return this.localSttAvailable;
  }

  getMicAnalyser(): AnalyserNode | null {
    return this.micAnalyser;
  }

  /** True only when the operator is actively speaking (or holding/toggling PTT), not when hands-free VAD is silently armed. */
  isUserSpeaking(): boolean {
    return this.hasVocalActivity || (this.micMode === 'ptt' && this.isListening);
  }

  /**
   * Initializes Speech Recognition (STT - Microphone).
   */
  initRecognition(
    onResult: SpeechCallback,
    onStateChange: SpeechStateCallback,
    onError?: (message: string) => void,
    onInterim?: (text: string) => void,
    onUtteranceEnd?: () => void,
    onTranscribing?: (transcribing: boolean) => void
  ): boolean {
    this.onUtteranceEndCb = onUtteranceEnd || null;
    this.onTranscribingCb = onTranscribing || null;
    this.onResultCb = onResult;
    this.onStateChangeCb = onStateChange;
    this.onErrorCb = onError || null;
    this.onInterimCb = onInterim || null;

    const SpeechRec = typeof window !== 'undefined' ? window.SpeechRecognition || window.webkitSpeechRecognition : null;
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

          const echoBlocked = this.engine.isSpeakingAudio || Date.now() < this.ttsEchoGuardUntil;

          if (interim.trim()) {
            if (echoBlocked) {
              if (this.micMode === 'hands_free' && this.engine.isSpeakingAudio && interim.trim().length > 4) {
                this.onBargeIn();
              } else {
                return;
              }
            }
            this.pendingWebSpeechInterim = interim.trim();
            this.onInterimCb?.(this.pendingWebSpeechInterim);
          }

          if (finalTranscript.trim()) {
            if (echoBlocked) {
              this.pendingWebSpeechInterim = '';
              this.onInterimCb?.('');
              return;
            }
            this.pendingWebSpeechInterim = '';
            this.onInterimCb?.('');
            const cleaned = normalizeTranscriptLore(finalTranscript);
            if (cleaned) {
              this.deliverTranscript(cleaned);
            }
          }
        };

        this.recognition.onerror = (event: any) => {
          if (event.error === 'no-speech' || event.error === 'aborted') return;
          console.warn('Speech recognition error:', event.error);
          this.stopListening(true);
          const messages: Record<string, string> = {
            'not-allowed': 'Microfone bloqueado. Permita o uso do microfone nas configurações do navegador.',
            'service-not-allowed':
              'Reconhecimento nativo indisponível neste navegador. Configure uma chave Groq (gsk_...) ou use Chrome/Edge.',
            'audio-capture': 'Nenhum microfone encontrado. Verifique se ele está conectado.',
            network: 'O reconhecimento de voz precisa de conexão com a internet.',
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

  private flushDeferredStreamStop(): void {
    if (this.deferredStopTimer !== null) {
      window.clearTimeout(this.deferredStopTimer);
      this.deferredStopTimer = null;
    }
    if (this.deferredStopStream) {
      this.deferredStopStream.getTracks().forEach((t) => t.stop());
      this.deferredStopStream = null;
    }
  }

  private async setupMicAnalyser(): Promise<MediaStream | null> {
    if (!navigator.mediaDevices?.getUserMedia) return null;
    this.flushDeferredStreamStop();
    const standardConstraints: MediaTrackConstraints = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: { ideal: 1 },
      sampleRate: { ideal: 16000 },
    };
    const baseAudioConstraints: ChromiumAudioConstraints = this.speakerphoneMode
      ? {
          ...standardConstraints,
          // Request WebRTC AEC3 + AGC2 pipeline in Chromium/Electron for open-speaker rooms
          googEchoCancellation: true,
          googExperimentalEchoCancellation: true,
          googAutoGainControl: true,
          googAutoGainControl2: true,
          googNoiseSuppression: true,
          googHighpassFilter: true,
        }
      : standardConstraints;
    try {
      if (!this.micStream || !this.micStream.active) {
        const constraints: MediaStreamConstraints = {
          audio: this.micDeviceId
            ? { ...baseAudioConstraints, deviceId: { ideal: this.micDeviceId } }
            : baseAudioConstraints,
        };
        try {
          this.micStream = await navigator.mediaDevices.getUserMedia(constraints);
        } catch (err: any) {
          if (
            this.micDeviceId &&
            (err?.name === 'OverconstrainedError' || err?.name === 'NotFoundError')
          ) {
            console.warn('[STT] Preferred mic device unavailable, falling back to system default:', err?.name);
            this.micStream = await navigator.mediaDevices.getUserMedia({ audio: baseAudioConstraints });
          } else {
            throw err;
          }
        }
      }
      const { ctx } = await this.engine.ensureAudioContextResumed();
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
      } else if (err?.name === 'NotFoundError') {
        this.onErrorCb?.('Nenhum microfone encontrado. Verifique se ele está conectado.');
      } else {
        console.warn('[STT] getUserMedia failed:', err);
        this.onErrorCb?.(`Erro ao abrir microfone: ${err?.message || err?.name || 'desconhecido'}`);
      }
      return null;
    }
  }

  private startRecorderCycle(stream: MediaStream): void {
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

        // Release mic tracks only after MediaRecorder has flushed its final encoded chunk
        this.flushDeferredStreamStop();

        if (shouldSend && chunks.length > 0 && durationMs >= 180) {
          const blob = new Blob(chunks, { type: recorder.mimeType || 'audio/webm' });
          void this.transcribeWithGroq(blob);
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

  private async transcribeLocal(audioBlob: Blob, whisperLang: string): Promise<void> {
    this.groqAbortCtrl?.abort();
    const ctrl = new AbortController();
    this.groqAbortCtrl = ctrl;

    this.onUtteranceEndCb?.();
    this.onTranscribingCb?.(true);
    const interimLabel =
      whisperLang === 'ja'
        ? '音声を文字起こし中 (Whisper Local)...'
        : whisperLang === 'zh'
          ? '正在转写语音 (本地 Whisper)...'
          : whisperLang === 'en'
            ? 'Transcribing speech (Local Whisper)...'
            : 'Transcrevendo fala (Whisper Local)...';
    this.onInterimCb?.(interimLabel);
    try {
      const tStt0 = performance.now();
      const data = await BackendService.transcribeLocalAudio(
        audioBlob,
        whisperLang,
        ctrl.signal,
        this.localSttEngine,
      );
      this.onInterimCb?.('');
      if (ctrl.signal.aborted) return;
      const rawText = (data?.text || '').trim();
      const cleaned = normalizeTranscriptLore(rawText);
      if (cleaned) {
        this.lastSttMs = Math.round(performance.now() - tStt0);
        this.deliverTranscript(cleaned);
      } else if (rawText) {
        console.warn(`[STT] Local Whisper output filtered by lore/hallucination guard: "${rawText.slice(0, 80)}"`);
      }
    } catch (err: any) {
      this.onInterimCb?.('');
      if (err?.name === 'AbortError' || ctrl.signal.aborted) return;
      console.warn('[SpeechService] Local Whisper STT failed:', err);
      this.onErrorCb?.(`Local Whisper STT: ${err?.message || 'error'}`);
    } finally {
      if (this.groqAbortCtrl === ctrl) {
        this.groqAbortCtrl = null;
        this.onTranscribingCb?.(false);
      }
    }
  }

  private async transcribeWithGroq(audioBlob: Blob): Promise<void> {
    const key = this.getEffectiveGroqKey();
    const whisperLang = this.sttLang.startsWith('ja')
      ? 'ja'
      : this.sttLang.startsWith('zh')
        ? 'zh'
        : this.sttLang.startsWith('en')
          ? 'en'
          : 'pt';
    const useLocal = this.localSttAvailable && (this.preferLocalStt || !key);

    if (useLocal) {
      await this.transcribeLocal(audioBlob, whisperLang);
      return;
    }

    if (!key) return;

    this.groqAbortCtrl?.abort();
    const ctrl = new AbortController();
    this.groqAbortCtrl = ctrl;

    this.onUtteranceEndCb?.(); // end of VAD: lets the sprite react before the transcript arrives
    this.onTranscribingCb?.(true);
    const groqLabel =
      whisperLang === 'ja'
        ? '音声を文字起こし中 (Whisper Turbo)...'
        : whisperLang === 'zh'
          ? '正在转写语音 (Whisper Turbo)...'
          : whisperLang === 'en'
            ? 'Transcribing speech (Whisper Turbo)...'
            : 'Transcrevendo fala (Whisper Turbo)...';
    this.onInterimCb?.(groqLabel);
    let failoverToLocal = false;
    try {
      const ext = audioBlob.type.includes('wav')
        ? 'wav'
        : audioBlob.type.includes('mp4')
          ? 'm4a'
          : 'webm';
      const domainPrompt =
        whisperLang === 'ja'
          ? 'Amadeus, 牧瀬紅莉栖, Steins;Gate, Silero VAD, sqlite-vec, OBS, Discord, VS Code, Ollama.'
          : whisperLang === 'zh'
            ? 'Amadeus, OpenAmadeus, 牧濑红莉栖, 命运石之门, Steins;Gate, Silero VAD, Kokoro, sqlite-vec, VS Code, Ollama.'
            : 'Amadeus, Makise Kurisu, Steins;Gate, Silero VAD, sqlite-vec, OBS, Discord, CapCut, VS Code, Ollama.';
      const formData = new FormData();
      formData.append('file', audioBlob, `speech.${ext}`);
      formData.append('model', 'whisper-large-v3-turbo');
      formData.append('language', whisperLang);
      formData.append('temperature', '0');
      formData.append('response_format', 'verbose_json');
      formData.append('prompt', domainPrompt);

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
          if (this.sttKeyMode === 'separate') {
            this.separateGroqSttKey = '';
            try {
              localStorage.removeItem('amadeus_groq_stt_key');
            } catch {}
          } else {
            this.groqApiKey = '';
          }
        }
        throw new Error(`Groq Whisper HTTP ${res.status}`);
      }

      const data = await res.json();
      if (ctrl.signal.aborted) return;
      if (isLowConfidenceWhisperOutput(data?.text || '', data?.segments)) {
        console.warn(
          `[STT] Groq Whisper discarded low-confidence/hallucination (lang=${whisperLang}, bytes=${audioBlob.size}): "${String(data?.text || '').slice(0, 80)}"`
        );
        return;
      }
      const cleaned = normalizeTranscriptLore(data?.text || '');
      if (cleaned) {
        this.lastSttMs = Math.round(performance.now() - tStt0);
        this.deliverTranscript(cleaned);
      }
    } catch (err: any) {
      this.onInterimCb?.('');
      if (err?.name === 'AbortError' || ctrl.signal.aborted) return;
      if (this.localSttAvailable) {
        console.warn('[SpeechService] Groq Whisper STT failed, failing over to Local Whisper:', err);
        failoverToLocal = true;
      } else {
        console.warn('[SpeechService] Groq Whisper STT failed:', err);
        this.onErrorCb?.(`Falha na transcrição de voz (${err?.message || 'erro de rede'}).`);
      }
    } finally {
      if (this.groqAbortCtrl === ctrl) {
        this.groqAbortCtrl = null;
        if (!failoverToLocal) {
          this.onTranscribingCb?.(false);
        }
      }
    }

    if (failoverToLocal) {
      await this.transcribeLocal(audioBlob, whisperLang);
    }
  }

  private resetTurnBuffer(): void {
    this.pcmBuffer.resetTurn();
    this.duplexTurnActiveSeq = 0;
    this.turnHoldUntil = 0;
    this.turnHoldUsed = false;
    this.turnCheckInFlight = false;
    this.turnCheckSeq += 1;
    this.turnCheckAbortCtrl?.abort();
    this.turnCheckAbortCtrl = null;
  }

  private appendSileroFrame(frame?: Float32Array): void {
    if (!this.isListening) return;
    // Never buffer speaker output into pre-roll while Amadeus is talking or in post-TTS echo tail
    if ((this.engine.isSpeakingAudio || Date.now() < this.ttsEchoGuardUntil) && !this.hasVocalActivity) {
      return;
    }
    const localKwsStandby = this.isLocalKwsStandbyNow();
    const isSpeech = !localKwsStandby && (this.hasVocalActivity || this.voiceStartTime > 0);
    const pcm = this.pcmBuffer.appendFrame(frame, isSpeech);
    if (!pcm) return;

    if (localKwsStandby) {
      // Stream single-mic PCM directly to server KWS without opening a speech turn or acquiring voice_busy
      this.duplexBridge?.sendWakeStandbyFrame?.(pcm);
      return;
    }
    // Stream live PCM only after onVadSpeech() has flushed pre-roll + onset frames for this turn
    if (this.hasVocalActivity && this.isDuplexTurnReady(this.duplexTurnSeq)) {
      if (!this.duplexBridge!.sendAudioFrame(pcm)) {
        this.duplexTurnActiveSeq = 0;
      }
    }
  }

  private commitHandsFreeUtterance(): void {
    const sileroActive = this.silero !== null;
    const activeDuplexSeq = this.duplexTurnActiveSeq;
    const canCommitWs = this.isDuplexTurnReady(activeDuplexSeq);
    const { chunks, sampleCount } = this.pcmBuffer.takeUtterance();
    const activeSpeechMs = Math.round(this.voicedDurationMs);
    const effectiveMinSpeechMs = getEffectiveMinSpeechMs(this.minSpeechMs, this.speakerphoneMode);

    this.hasVocalActivity = false;
    this.voicedDurationMs = 0;
    this.lastVoiceTime = 0;
    this.resetTurnBuffer();

    if (
      !this.usingGroqRecorder &&
      this.micMode === 'hands_free' &&
      sileroActive &&
      (this.localSttAvailable || Boolean(this.getEffectiveGroqKey()))
    ) {
      this.usingGroqRecorder = true;
    }

    if (this.usingGroqRecorder && this.micMode === 'hands_free' && sileroActive) {
      if (
        shouldCommitUtterance({
          voicedDurationMs: activeSpeechMs,
          minSpeechMs: effectiveMinSpeechMs,
          sampleCount,
        })
      ) {
        const whisperLang = this.sttLang.startsWith('ja')
          ? 'ja'
          : this.sttLang.startsWith('zh')
            ? 'zh'
            : this.sttLang.startsWith('en')
              ? 'en'
              : 'pt';
        if (canCommitWs && this.duplexBridge) {
          const seq = activeDuplexSeq;
          const wakeGated = this.isWakeWordGatedNow();
          this.onUtteranceEndCb?.();
          this.onTranscribingCb?.(true);
          void this.duplexBridge
            .commitUtterance(seq, {
              lang: whisperLang,
              sttEngine: this.localSttEngine,
              wakeWordGated: wakeGated,
            })
            .then((res) => {
              this.onTranscribingCb?.(false);
              this.onInterimCb?.('');
              if (res.handled) {
                if (typeof res.latencyMs === 'number') this.lastSttMs = Math.round(res.latencyMs);
                // When wake-word gated (sttOnly=true), deliver transcript through wake-word filter
                if (res.transcript) {
                  const cleaned = normalizeTranscriptLore(res.transcript);
                  if (cleaned) this.deliverTranscript(cleaned);
                }
                return;
              }
              const wavBlob = encodePcm16Wav(chunks, sampleCount, 16000);
              void this.transcribeWithGroq(wavBlob);
            })
            .catch(() => {
              this.onTranscribingCb?.(false);
              const wavBlob = encodePcm16Wav(chunks, sampleCount, 16000);
              void this.transcribeWithGroq(wavBlob);
            });
        } else {
          const wavBlob = encodePcm16Wav(chunks, sampleCount, 16000);
          void this.transcribeWithGroq(wavBlob);
        }
      } else {
        if (activeDuplexSeq > 0 && this.duplexBridge?.isActive()) {
          this.duplexBridge.cancelTurn(activeDuplexSeq);
        }
        this.onInterimCb?.('');
        console.info(
          `[STT] Skipped short utterance (voicedMs=${activeSpeechMs}, minSpeechMs=${effectiveMinSpeechMs}, samples=${sampleCount})`
        );
      }
      return;
    }

    if (
      this.usingGroqRecorder &&
      this.micMode === 'hands_free' &&
      this.mediaRecorder?.state === 'recording'
    ) {
      this.shouldTranscribeOnStop = activeSpeechMs >= effectiveMinSpeechMs;
      if (!this.shouldTranscribeOnStop) {
        this.onInterimCb?.('');
      }
      try {
        this.mediaRecorder.stop();
      } catch {}
    } else if (!this.usingGroqRecorder && this.micMode === 'hands_free' && this.pendingWebSpeechInterim) {
      try {
        this.recognition?.stop();
      } catch {}
    } else {
      this.onInterimCb?.('');
    }
  }

  private stopVadLoop(): void {
    this.latestUserVoiceAmp = 0;
    if (this.vadTimer !== null) {
      window.clearInterval(this.vadTimer);
      this.vadTimer = null;
    }
  }

  private startVadLoop(): void {
    this.stopVadLoop();
    const timeData = new Uint8Array(this.micAnalyser?.fftSize || 256);
    this.voiceStartTime = 0;
    this.lastVoiceTime = 0;
    this.voicedDurationMs = 0;
    this.wasEngineSpeaking = this.engine.isSpeakingAudio;
    let noiseFloor = 0.012;
    let lastTickTime = Date.now();

    const checkVad = () => {
      if (!this.isListening || !this.micAnalyser) {
        this.stopVadLoop();
        return;
      }

      const now = Date.now();
      const dt = Math.min(120, Math.max(0, now - lastTickTime));
      lastTickTime = now;
      const speakingNow = this.engine.isSpeakingAudio;
      if (speakingNow) {
        this.wasEngineSpeaking = true;
      } else if (this.wasEngineSpeaking) {
        // Guard 400ms (or 650ms in speakerphone rooms) after TTS ends so speaker reverb cannot trigger echo turns
        this.wasEngineSpeaking = false;
        this.ttsEchoGuardUntil = now + (this.speakerphoneMode ? 650 : 400);
        if (this.wakeWordEnabled && this.wakeWindowUntil > 0) {
          this.wakeWindowUntil = Math.max(this.wakeWindowUntil, now + this.wakeWordWindowSec * 1000);
        }
        if (!this.hasVocalActivity) {
          this.pcmBuffer.resetAll();
        }
      }
      const isSpeaking = speakingNow || now < this.ttsEchoGuardUntil;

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
      } else if (!this.hasVocalActivity && !isSpeaking && rms < noiseFloor * 1.7) {
        noiseFloor = Math.min(0.045, noiseFloor * 0.98 + rms * 0.02);
      }

      // Apply user VAD sensitivity (higher vadSensitivity = lower threshold = easier to trigger)
      const sensScale = 1 / Math.max(0.5, Math.min(2.0, this.vadSensitivity || 1.0));
      const onsetThreshold = Math.max(0.012, (noiseFloor * 2.1 + 0.009) * sensScale);
      const sustainThreshold = Math.max(0.009, (noiseFloor * 1.6 + 0.006) * sensScale);
      this.latestUserVoiceAmp = normalizeMicRmsToVoiceAmp(rms, noiseFloor, onsetThreshold, isSpeaking);
      const baseThreshold = this.hasVocalActivity ? sustainThreshold : onsetThreshold;
      // Higher threshold while Kurisu is speaking to prevent speaker echo false barge-ins
      const threshold = isSpeaking ? Math.max(onsetThreshold * 2.2, 0.065 * sensScale) : baseThreshold;

      if (
        isVoiced({
          prob: this.sileroProb,
          rms,
          rmsThreshold: threshold,
          sensitivity: this.vadSensitivity,
          speaking: isSpeaking,
          active: this.hasVocalActivity,
          speakerphone: this.speakerphoneMode,
        })
      ) {
        if (!this.voiceStartTime) this.voiceStartTime = now;
        this.lastVoiceTime = now;
        this.voicedDurationMs += dt;
        if (this.turnHoldUntil > 0 || this.turnCheckInFlight) {
          this.turnHoldUntil = 0;
          this.turnHoldUsed = false;
          this.turnCheckSeq += 1;
          this.turnCheckInFlight = false;
          this.turnCheckAbortCtrl?.abort();
          this.turnCheckAbortCtrl = null;
        }

        const minHoldMs = this.speakerphoneMode
          ? isSpeaking
            ? 320
            : 160
          : isSpeaking
            ? 180
            : 65;
        if (this.micMode === 'hands_free' && speakingNow && !this.hasVocalActivity && now - this.voiceStartTime < minHoldMs) {
          // Brief backchannel onset: soft-duck TTS (-12 dB / 250-350 ms) before escalating to full barge-in
          this.onSoftDuck?.();
        }
        if (now - this.voiceStartTime >= minHoldMs) {
          if (!this.hasVocalActivity) {
            if (this.isLocalKwsStandbyNow()) {
              // Wait for server-side KWS wake.triggered before promoting to an active STT turn (keeps voice_busy free)
              return;
            }
            this.hasVocalActivity = true;
            this.duplexTurnSeq += 1;
            if (this.shouldUseLocalStt() && this.duplexBridge?.isActive()) {
              const seedChunks = this.pcmBuffer.promoteAndSnapshotSpeechChunks();
              const seeded = this.duplexBridge.onVadSpeech(this.duplexTurnSeq, seedChunks);
              this.duplexTurnActiveSeq = seeded ? this.duplexTurnSeq : 0;
            } else {
              this.duplexTurnActiveSeq = 0;
            }
            if (this.usingGroqRecorder) {
              const capLabel = this.sttLang.startsWith('ja')
                ? '音声を収音中...'
                : this.sttLang.startsWith('zh')
                  ? '正在收音...'
                  : this.sttLang.startsWith('en')
                    ? 'Listening to your voice...'
                    : 'Captando sua fala...';
              this.onInterimCb?.(capLabel);
            }
          }
          if (this.micMode === 'hands_free' && speakingNow) {
            // Instant acoustic Barge-In: interrupt Kurisu's speech immediately
            this.onBargeIn();
          }
        }
      } else {
        if (!this.hasVocalActivity && this.voiceStartTime > 0) {
          this.pcmBuffer.foldAbandonedOnsetToPreRoll();
          this.voicedDurationMs = 0;
          if (this.micMode === 'hands_free' && speakingNow) {
            // Brief backchannel ended below minHoldMs -> restore full volume smoothly
            this.onRestoreDuck?.();
          }
        }
        this.voiceStartTime = 0;

        if (this.hasVocalActivity && this.lastVoiceTime > 0) {
          const silenceMs = now - this.lastVoiceTime;
          if (this.micMode === 'ptt') {
            // Generous silence redemption in toggle/Global PTT so natural pauses never cut off mid-sentence
            if (silenceMs > 2200 && !this.isHoldingPtt) {
              this.stopListening(false);
              return;
            }
          } else {
            const effectiveMinSpeechMs = getEffectiveMinSpeechMs(this.minSpeechMs, this.speakerphoneMode);
            if (silenceMs >= 750 && this.voicedDurationMs < effectiveMinSpeechMs) {
              this.commitHandsFreeUtterance();
              return;
            }
            const canSemanticCheck =
              this.smartTurnEnabled && this.silero !== null && this.pcmBuffer.speechSamples >= SMART_TURN_MIN_SAMPLES;
            if (!canSemanticCheck) {
              if (silenceMs >= 900) {
                this.commitHandsFreeUtterance();
              }
            } else if (silenceMs >= 1350) {
              this.commitHandsFreeUtterance();
            } else if (this.turnHoldUsed) {
              if (now >= this.turnHoldUntil) {
                this.commitHandsFreeUtterance();
              }
            } else if (silenceMs >= 750 && !this.turnCheckInFlight) {
              const useWsTurnCheck = this.isDuplexTurnReady(this.duplexTurnSeq);
              const pcmBuf = useWsTurnCheck ? null : this.pcmBuffer.snapshotForSmartTurn();
              if (!useWsTurnCheck && !pcmBuf) {
                this.commitHandsFreeUtterance();
              } else {
                const reqSeq = ++this.turnCheckSeq;
                this.turnCheckAbortCtrl?.abort();
                const abortCtrl = new AbortController();
                this.turnCheckAbortCtrl = abortCtrl;
                this.turnCheckInFlight = true;
                const checkPromise = useWsTurnCheck
                  ? this.duplexBridge!.checkTurnEnd(this.duplexTurnSeq, silenceMs, this.voicedDurationMs).then(
                      (dec) =>
                        dec
                          ? {
                              complete: dec.complete,
                              backend: dec.backend,
                              holdMs: dec.recommendedHoldMs || 600,
                            }
                          : null
                    )
                  : BackendService.checkTurnEnd(pcmBuf!, 260, abortCtrl.signal).then((res) =>
                      res
                        ? {
                            complete: res.complete,
                            backend: res.backend,
                            holdMs: res.recommended_hold_ms || 600,
                          }
                        : null
                    );
                checkPromise
                  .then((res) => {
                    if (reqSeq !== this.turnCheckSeq) return;
                    this.turnCheckInFlight = false;
                    if (this.turnCheckAbortCtrl === abortCtrl) this.turnCheckAbortCtrl = null;
                    if (!this.hasVocalActivity || !this.isListening) return;
                    if (res && res.backend === 'smart_turn_onnx' && !res.complete) {
                      this.turnHoldUsed = true;
                      this.turnHoldUntil = Date.now() + res.holdMs;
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
    };

    // setInterval keeps VAD running even when Electron mainWindow is hidden (Tray / Companion Mode), unlike rAF
    this.vadTimer = window.setInterval(checkVad, 30);
  }

  // Loads Silero in the background on the already-open mic; the RMS gate covers the load time and any failure
  private startSilero(stream: MediaStream, epoch: number): void {
    if (this.silero || this.sileroLoading) return;
    this.sileroLoading = true;
    import('@ricky0123/vad-web')
      .then(({ MicVAD }) =>
        MicVAD.new({
          model: 'v5',
          baseAssetPath: '/vad/',
          onnxWASMBasePath: '/vad/',
          startOnLoad: false,
          audioContext: this.engine.ensureAudioContext().ctx,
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
          if (this.isWakeWordGatedNow()) {
            this.duplexBridge?.setWakeStandby?.(true);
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

  async startListening(): Promise<boolean> {
    if (this.isListening || this.isStarting) return true;
    this.isStarting = true;
    const epoch = ++this.listenEpoch;

    if (this.micMode === 'ptt' && this.engine.isSpeakingAudio) {
      this.onBargeIn();
    }

    const groqKey = this.getEffectiveGroqKey();
    const hasRecorderApi =
      typeof MediaRecorder !== 'undefined' && typeof navigator?.mediaDevices?.getUserMedia === 'function';
    const canUseGroq = Boolean(groqKey && hasRecorderApi);
    let canUseLocalStt = Boolean(this.localSttAvailable && hasRecorderApi);

    let stream: MediaStream | null = null;
    try {
      const [micStream, probedModels] = await Promise.all([
        this.setupMicAnalyser(),
        !canUseGroq && !canUseLocalStt && hasRecorderApi
          ? BackendService.getVoiceModels().catch(() => null)
          : Promise.resolve(null),
      ]);
      stream = micStream;
      if (probedModels && typeof probedModels.local_stt_available === 'boolean') {
        this.localSttAvailable = probedModels.local_stt_available;
        canUseLocalStt = Boolean(this.localSttAvailable && hasRecorderApi);
      }
    } finally {
      this.isStarting = false;
    }
    if (epoch !== this.listenEpoch) {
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
      return false;
    }
    if (stream && this.micMode === 'hands_free') this.startSilero(stream, epoch);
    if (!stream && !this.recognition) {
      this.onErrorCb?.('Microfone indisponível neste navegador.');
      return false;
    }

    this.isListening = true;
    this.onStateChangeCb?.(true);

    if ((canUseGroq || canUseLocalStt) && stream) {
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

  stopListening(discard = false): void {
    const wasListening = this.isListening;
    this.listenEpoch += 1;
    this.isListening = false;
    this.isStarting = false;
    this.isHoldingPtt = false;

    const hadSilero = this.silero !== null;
    const activeDuplexSeq = this.duplexTurnActiveSeq;
    const { chunks: pcmChunks, sampleCount: pcmSamples } = this.pcmBuffer.takeUtterance();
    if (activeDuplexSeq > 0 && this.duplexBridge?.isActive()) {
      this.duplexBridge.cancelTurn(activeDuplexSeq);
    }
    this.duplexBridge?.setWakeStandby?.(false);
    // In PTT mode, MediaRecorder owns the full clip from t=0 so late-loaded Silero never drops first syllables
    const shouldTranscribeSilero =
      !discard &&
      hadSilero &&
      this.usingGroqRecorder &&
      this.micMode === 'hands_free' &&
      this.hasVocalActivity &&
      pcmSamples >= 3600;

    if (discard) {
      this.groqAbortCtrl?.abort();
      this.groqAbortCtrl = null;
      this.onTranscribingCb?.(false);
    }

    this.silero?.destroy();
    this.silero = null;
    this.sileroLoading = false;
    this.sileroProb = null;
    this.latestUserVoiceAmp = 0;
    this.voicedDurationMs = 0;
    this.pcmBuffer.resetAll();

    this.stopVadLoop();

    let deferStreamRelease = false;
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
        deferStreamRelease = hasRecorderSpeech && Boolean(this.micStream);
        if (deferStreamRelease && this.micStream) {
          this.deferredStopStream = this.micStream;
          this.micStream = null;
          this.deferredStopTimer = window.setTimeout(() => this.flushDeferredStreamStop(), 500);
        }
        try {
          this.mediaRecorder.stop();
        } catch {
          this.flushDeferredStreamStop();
        }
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

    if (!deferStreamRelease && this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }

    if (wasListening) {
      this.onStateChangeCb?.(false);
    }
  }

  toggleListening(): boolean {
    if (this.isListening || this.isStarting) {
      this.stopListening(false);
      return false;
    }
    void this.startListening();
    return true;
  }

  startPushToTalk(): void {
    if (this.isListening || this.isHoldingPtt) return;
    this.isHoldingPtt = true;
    void this.startListening();
  }

  stopPushToTalk(): void {
    this.isHoldingPtt = false;
    if (this.micMode !== 'ptt') return;
    if (!this.isListening) {
      // Cancel any in-flight getUserMedia / startListening before it resolves
      this.listenEpoch += 1;
      return;
    }
    this.stopListening(false);
  }
}
