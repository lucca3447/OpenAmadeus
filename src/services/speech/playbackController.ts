import { BackendService, BACKEND_URL } from '../backendService';
import type { AudioTurnMetrics } from '../../types/amadeus';
import { formatEdgePitchHz, formatEdgeRatePercent, normalizeForSpeech } from '../speechDsp';
import type { SpeechAudioEngine } from './audioEngine';
import { scheduleEmotionClockEvents } from './audioClockSync';
import type { PcmTimeline, SpeakOptions } from './types';
import { cancelWebSpeech, speakWebSpeech } from './webSpeechFallback';

/**
 * Manages neural TTS requests, PCM16 24kHz Web Audio streaming, HTMLAudio fallback,
 * disk-cached micro-fillers, and barge-in cancellation.
 */
export class SpeechPlaybackController {
  private readonly engine: SpeechAudioEngine;
  private neuralAudio: HTMLAudioElement | null = null;
  private audioSourceConnected = false;
  private currentAudioUrl: string | null = null;
  private activeAbortController: AbortController | null = null;
  private speakSeq = 0;
  private lastAudioMetrics: AudioTurnMetrics = { underruns: 0 };

  constructor(engine: SpeechAudioEngine) {
    this.engine = engine;
  }

  getLastAudioMetrics(): AudioTurnMetrics {
    return { ...this.lastAudioMetrics };
  }

  /**
   * Starts a fresh abortable playback session for a sentence speaker queue.
   */
  beginTimelineSession(): AbortController {
    this.stopSpeaking();
    this.lastAudioMetrics = { underruns: 0 };
    const ctrl = new AbortController();
    this.activeAbortController = ctrl;
    return ctrl;
  }

  cancelTimelineSession(ctrl: AbortController): void {
    if (this.activeAbortController === ctrl) {
      this.stopSpeaking();
    } else {
      ctrl.abort();
    }
  }

  /**
   * Main speech function:
   * 1. Tries neural Edge-TTS / Qwen3 / Kokoro via Python backend
   * 2. Falls back seamlessly to browser SpeechSynthesisUtterance if allowed
   */
  async speak(text: string, options: SpeakOptions = {}): Promise<void> {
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

    if (useNeural || options.engine === 'qwen3' || options.engine === 'kokoro' || options.engine === 'pocket') {
      try {
        await this.speakNeural(cleanText, options);
        return;
      } catch (err: any) {
        if (seq !== this.speakSeq || err?.name === 'AbortError' || String(err?.message || '').includes('interrupted')) {
          return;
        }
        console.warn('[SpeechService] Neural TTS playback failed:', err);
        if (canFallbackWebSpeech) {
          speakWebSpeech(this.engine, cleanText, options);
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

    speakWebSpeech(this.engine, cleanText, options);
  }

  private async speakNeural(cleanText: string, options: SpeakOptions): Promise<void> {
    this.engine.ensureAudioContext();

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
  async requestNeural(cleanText: string, options: SpeakOptions, signal: AbortSignal): Promise<Response | null> {
    const voice = options.neuralVoice || 'pt-BR-FranciscaNeural';
    const rate = formatEdgeRatePercent(options.rate);
    const pitch = formatEdgePitchHz(options.pitch);
    const tReq0 = performance.now();

    let res: Response;
    const vramVoiceCfg = BackendService.getActiveVramVoiceConfig();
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
          allowedTtsFallbacks: options.allowedTtsFallbacks || ['qwen_local', 'pocket', 'kokoro', 'edge_rvc'],
          ...(options.pocketRefVoice && options.pocketVoiceConsent
            ? { pocketRefVoice: options.pocketRefVoice, pocketVoiceConsent: true }
            : {}),
          ...(vramVoiceCfg.vramProfile ? { vramProfile: vramVoiceCfg.vramProfile } : {}),
          ...(typeof vramVoiceCfg.autoOffloadLocalTts === 'boolean'
            ? { autoOffloadLocalTts: vramVoiceCfg.autoOffloadLocalTts }
            : {}),
        }),
      });
    } catch (err: any) {
      if (err?.name === 'AbortError' || signal.aborted) {
        return null;
      }
      throw err;
    }

    if (res.status === 204) {
      return null;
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

  async playNeuralResponse(
    res: Response,
    options: SpeakOptions,
    signal: AbortSignal,
    timeline?: PcmTimeline
  ): Promise<void> {
    const { ctx } = this.engine.ensureAudioContext();

    const contentType = res.headers.get('content-type') || '';
    const audioFormat = res.headers.get('x-audio-format') || '';
    const isPcmStream = contentType.includes('audio/L16') || audioFormat === 'pcm_s16le';

    if (isPcmStream && res.body) {
      return this.playPcmStream(res.body, options, signal, timeline);
    }

    if (timeline?.primed) {
      await this.engine.waitUntilAudioTime(timeline.next, signal);
    }
    if (signal.aborted) return;
    const blob = await res.blob();
    if (signal.aborted) return;
    const decodePromise = blob
      .arrayBuffer()
      .then((buf) => ctx.decodeAudioData(buf.slice(0)))
      .catch(() => null);

    // Unified ~160 ms lookahead for WAV/MP3 when OpenANI-1 motion listener is attached.
    // Preserves Played-Audio Ledger, emotion clock, activeSources barge-in, and falls back
    // immediately to HTMLAudioElement if decode fails or exceeds a short 400 ms budget.
    if (this.engine.hasPcmScheduleListeners()) {
      const decoded = await Promise.race<AudioBuffer | null>([
        decodePromise,
        new Promise<null>((resolve) => {
          window.setTimeout(() => resolve(null), 400);
        }),
      ]);
      if (signal.aborted) return;
      if (decoded && decoded.duration > 0) {
        return this.playDecodedBufferWithLookahead(decoded, options, signal, timeline);
      }
    }

    const audioUrl = URL.createObjectURL(blob);
    this.currentAudioUrl = audioUrl;

    if (!this.neuralAudio) {
      this.neuralAudio = new Audio();
      this.neuralAudio.crossOrigin = 'anonymous';
    }

    const audio = this.neuralAudio;
    audio.src = audioUrl;
    audio.volume = 1.0;
    const { makeUpGain, masterGain } = this.engine.ensureAudioContext();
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
      let cancelEmotionClock: (() => void) | null = null;
      const onAbort = () => {
        detachHandlers();
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        resolve();
      };

      const detachHandlers = () => {
        cancelEmotionClock?.();
        cancelEmotionClock = null;
        audio.onplay = null;
        audio.onended = null;
        audio.onerror = null;
        signal.removeEventListener('abort', onAbort);
      };

      let recordedOriginSec = 0;
      let recordedEndSec = 0;

      audio.onplay = () => {
        this.engine.isSpeakingAudio = true;
        this.engine.resetLipSyncStream();
        const playOriginSec = ctx.currentTime - (audio.currentTime || 0);
        recordedOriginSec = playOriginSec;
        const estDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 2.0;
        recordedEndSec = playOriginSec + estDur;
        options.onAudioWindow?.(recordedOriginSec, recordedEndSec, false);
        void decodePromise.then((decoded) => {
          if (!decoded || signal.aborted || !this.engine.isSpeakingAudio) return;
          recordedEndSec = playOriginSec + decoded.duration;
          options.onAudioWindow?.(recordedOriginSec, recordedEndSec, false);
          const mono = decoded.getChannelData(0);
          this.engine.pushLipSyncPcm(mono, decoded.sampleRate, playOriginSec);
        });
        this.engine.startLipSyncMonitoring();
        options.onStart?.();
        cancelEmotionClock = scheduleEmotionClockEvents({
          events: options.emotionEvents,
          sentenceStartSec: playOriginSec,
          audioNowSec: ctx.currentTime,
          signal,
          onEvent: options.onEmotionEvent,
        });
      };

      audio.onended = () => {
        detachHandlers();
        if (recordedOriginSec > 0 || recordedEndSec > 0) {
          options.onAudioWindow?.(recordedOriginSec, Math.max(recordedEndSec, ctx.currentTime), true);
        }
        if (!timeline) {
          this.engine.isSpeakingAudio = false;
          this.engine.notifyLipSync(false, 0);
        }
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        options.onEnd?.();
        resolve();
      };

      audio.onerror = (e) => {
        detachHandlers();
        if (!timeline) {
          this.engine.isSpeakingAudio = false;
          this.engine.notifyLipSync(false, 0);
        }
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        options.onEnd?.();
        reject(e);
      };

      signal.addEventListener('abort', onAbort, { once: true });

      audio.play().catch((err) => {
        detachHandlers();
        URL.revokeObjectURL(audioUrl);
        if (this.currentAudioUrl === audioUrl) this.currentAudioUrl = null;
        reject(err);
      });
    });
  }

  /**
   * Plays a pre-decoded AudioBuffer via AudioBufferSourceNode with ~160 ms lookahead
   * so OpenANI-1 / lip-sync receive PCM ahead of audible playback while preserving
   * Played-Audio Ledger, emotion clock events, and stopActiveSources() barge-in.
   */
  private playDecodedBufferWithLookahead(
    decoded: AudioBuffer,
    options: SpeakOptions,
    signal: AbortSignal,
    timeline?: PcmTimeline
  ): Promise<void> {
    const { ctx, makeUpGain, masterGain } = this.engine.ensureAudioContext();
    const LOOKAHEAD_SEC = 0.16;
    const now = ctx.currentTime;
    masterGain.gain.setValueAtTime(options.volume ?? 1.0, now);

    const startAt =
      timeline?.primed && timeline.next >= now + 0.04
        ? timeline.next
        : now + LOOKAHEAD_SEC;
    const endAt = startAt + decoded.duration;

    const source = ctx.createBufferSource();
    source.buffer = decoded;
    source.connect(makeUpGain);

    this.engine.isSpeakingAudio = true;
    this.engine.resetLipSyncStream();
    this.engine.activeSources.add(source);

    const mono = decoded.getChannelData(0);
    this.engine.pushLipSyncPcm(mono, decoded.sampleRate, startAt);
    this.engine.startLipSyncMonitoring();

    options.onAudioWindow?.(startAt, endAt, false);
    if (timeline) {
      timeline.next = endAt;
      timeline.primed = true;
    }

    const cancelEmotionClock = scheduleEmotionClockEvents({
      events: options.emotionEvents,
      sentenceStartSec: startAt,
      audioNowSec: now,
      signal,
      onEvent: options.onEmotionEvent,
    });

    let revealTimer: number | null = null;
    const audibleDelayMs = Math.max(0, (startAt - now) * 1000);
    if (audibleDelayMs > 8) {
      revealTimer = window.setTimeout(() => {
        revealTimer = null;
        if (!signal.aborted) options.onStart?.();
      }, audibleDelayMs);
    } else {
      options.onStart?.();
    }

    return new Promise((resolve) => {
      let settled = false;
      const cleanup = () => {
        cancelEmotionClock();
        if (revealTimer !== null) {
          window.clearTimeout(revealTimer);
          revealTimer = null;
        }
        signal.removeEventListener('abort', onAbort);
        source.onended = null;
        this.engine.activeSources.delete(source);
      };

      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        try {
          source.stop();
          source.disconnect();
        } catch {}
        resolve();
      };

      source.onended = () => {
        if (settled) return;
        settled = true;
        cleanup();
        options.onAudioWindow?.(startAt, Math.max(endAt, ctx.currentTime), true);
        if (!timeline) {
          this.engine.isSpeakingAudio = false;
          this.engine.notifyLipSync(false, 0);
        }
        options.onEnd?.();
        resolve();
      };

      signal.addEventListener('abort', onAbort, { once: true });
      try {
        source.start(startAt);
      } catch {
        onAbort();
      }
    });
  }

  /**
   * Streams raw PCM 16-bit 24kHz audio via Web Audio API AudioBufferSourceNodes.
   */
  private async playPcmStream(
    body: ReadableStream<Uint8Array>,
    options: SpeakOptions,
    signal: AbortSignal,
    timeline?: PcmTimeline
  ): Promise<void> {
    const { ctx, makeUpGain, masterGain } = this.engine.ensureAudioContext();
    masterGain.gain.setValueAtTime(options.volume ?? 1.0, ctx.currentTime);

    const reader = body.getReader();
    const onReaderAbort = () => {
      reader.cancel().catch(() => {});
    };
    signal.addEventListener('abort', onReaderAbort, { once: true });
    let revealTimer: number | null = null;
    const onRevealAbort = () => {
      if (revealTimer !== null) {
        window.clearTimeout(revealTimer);
        revealTimer = null;
      }
    };
    let remainder: Uint8Array | null = null;
    let nextStartTime = 0;
    const JITTER_BUFFER_SEC = 0.24; // 240ms initial jitter buffer to protect against remote tunnel packet latency spikes
    let hasStarted = false;
    let noisyChunkStreak = 0;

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
        let sumSq = 0;
        let clipped = 0;
        for (let i = 0; i < numSamples; i++) {
          const sample = dataView.getInt16(i * 2, true);
          const f = sample < 0 ? sample / 32768 : sample / 32767;
          float32[i] = f;
          sumSq += f * f;
          if (Math.abs(f) >= 0.98) clipped += 1;
        }

        // Acoustic blast guard: cut corrupted neural noise/clipping streams before hurting ears
        const rms = Math.sqrt(sumSq / numSamples);
        const clippedRatio = clipped / numSamples;
        const isSevereBlast = clippedRatio >= 0.25 || rms >= 0.78;
        const isSustainedBlast = rms >= 0.58 && clippedRatio >= 0.06;
        noisyChunkStreak = isSustainedBlast ? noisyChunkStreak + 1 : 0;
        if (isSevereBlast || noisyChunkStreak >= 2) {
          console.warn(
            `[SpeechService] Aborted corrupted PCM stream (rms=${rms.toFixed(2)}, clipped=${(clippedRatio * 100).toFixed(1)}%)`
          );
          if (hasStarted) {
            const fadeLen = Math.min(240, numSamples);
            const fadeBuf = ctx.createBuffer(1, fadeLen, 24000);
            const fadeOut = new Float32Array(fadeLen);
            for (let i = 0; i < fadeLen; i++) {
              fadeOut[i] = Math.max(-0.5, Math.min(0.5, float32[i])) * (1 - i / fadeLen);
            }
            fadeBuf.copyToChannel(fadeOut, 0);
            const fadeSrc = ctx.createBufferSource();
            fadeSrc.buffer = fadeBuf;
            fadeSrc.connect(makeUpGain);
            const startAt = Math.max(ctx.currentTime, nextStartTime);
            fadeSrc.start(startAt);
            this.engine.activeSources.add(fadeSrc);
            fadeSrc.onended = () => this.engine.activeSources.delete(fadeSrc);
            nextStartTime = startAt + fadeBuf.duration;
            if (timeline) {
              timeline.next = nextStartTime;
              timeline.primed = true;
            }
          }
          reader.cancel().catch(() => {});
          break;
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
        this.engine.activeSources.add(source);
        this.engine.pushLipSyncPcm(float32, 24000, nextStartTime);

        source.onended = () => {
          this.engine.activeSources.delete(source);
        };

        if (!hasStarted) {
          hasStarted = true;
          this.engine.isSpeakingAudio = true;
          this.engine.startLipSyncMonitoring();
          const sentenceStartSec = nextStartTime;
          options.onAudioWindow?.(sentenceStartSec, sentenceStartSec + audioBuffer.duration, false);
          scheduleEmotionClockEvents({
            events: options.emotionEvents,
            sentenceStartSec,
            audioNowSec: now,
            signal,
            onEvent: options.onEmotionEvent,
          });
          if (timeline) {
            // Reveal (subtitle/state) when this sentence is actually audible, not when it is scheduled
            const audibleInMs = Math.max(0, (nextStartTime - now) * 1000);
            revealTimer = window.setTimeout(() => {
              revealTimer = null;
              signal.removeEventListener('abort', onRevealAbort);
              if (!signal.aborted) options.onStart?.();
            }, audibleInMs);
            signal.addEventListener('abort', onRevealAbort, { once: true });
          } else {
            options.onStart?.();
          }
        }

        nextStartTime += audioBuffer.duration;
        options.onAudioWindow?.(nextStartTime - audioBuffer.duration, nextStartTime, false);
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
      signal.removeEventListener('abort', onReaderAbort);
      reader.releaseLock();
      if (hasStarted && !timeline && !signal.aborted) {
        this.engine.isSpeakingAudio = false;
        this.engine.notifyLipSync(false, 0);
        options.onEnd?.();
      }
    }
  }

  /**
   * Fetches a disk-cached vocal micro-filler strictly matching the active voice profile (returns null on 204 cache miss).
   */
  async fetchCachedFiller(
    options: SpeakOptions,
    variant = 0,
    signal?: AbortSignal,
    reason: 'mcp_tool' | 'document_extract' | 'inspect_visual_high' = 'mcp_tool'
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
      reason,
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
  async warmFillerCache(options: SpeakOptions, variant = 0): Promise<void> {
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
   * Stops any ongoing speech synthesis (neural or browser) and cancels active LLM stream.
   */
  stopSpeaking(): void {
    this.speakSeq += 1;
    BackendService.cancelChatStream(); // barge-in also stops LLM generation (v0.2.2)
    if (this.activeAbortController) {
      this.activeAbortController.abort();
      this.activeAbortController = null;
    }

    this.engine.isSpeakingAudio = false;
    this.engine.restoreDuck();
    this.engine.notifyLipSync(false, 0);
    this.engine.stopActiveSources();
    this.engine.resetLipSyncStream();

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

    cancelWebSpeech(this.engine);
  }
}
