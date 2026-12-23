import { normalizeForSpeech } from '../speechDsp';
import type { SpeechAudioEngine } from './audioEngine';
import type { SpeechPlaybackController } from './playbackController';
import type { PlayedAudioLedger } from './playedAudioLedger';
import type { PcmTimeline, SentenceLedgerMeta, SentenceSpeaker, SpeakOptions } from './types';
import { speakWebSpeech } from './webSpeechFallback';

/**
 * Sentence-level TTS queue for LLM streaming (v0.2.2): each sentence's /tts request is fired as soon as it is
 * enqueued (prefetch) while earlier sentences are still sounding. stopSpeaking() (barge-in) aborts everything.
 */
export function createSentenceSpeaker(
  engine: SpeechAudioEngine,
  playback: SpeechPlaybackController,
  options: SpeakOptions,
  ledger?: PlayedAudioLedger
): SentenceSpeaker {
  const ctrl = playback.beginTimelineSession();
  const { signal } = ctrl;
  const timeline: PcmTimeline = { next: 0, primed: false };
  const canFallbackWebSpeech =
    options.allowTtsFallback !== false &&
    (options.allowedTtsFallbacks || ['qwen_local', 'kokoro', 'edge_rvc']).includes('web_speech');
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
      engine.isSpeakingAudio = false;
      engine.notifyLipSync(false, 0);
      finishOnce();
    },
    { once: true }
  );

  return {
    enqueue: (text, onAudible, emotion, overrideOpts, ledgerMeta?: SentenceLedgerMeta) => {
      const sentenceOpts: SpeakOptions = {
        ...options,
        ...(overrideOpts || {}),
        ...(emotion ? { emotion } : {}),
        ...(ledger && ledgerMeta
          ? {
              onAudioWindow: (startSec: number, endSec: number, completed?: boolean) => {
                ledger.recordSentenceWindow(
                  ledgerMeta.turnId,
                  ledgerMeta.index,
                  ledgerMeta.displayedText,
                  startSec,
                  endSec,
                  Boolean(completed)
                );
              },
            }
          : {}),
      };
      const clean = normalizeForSpeech(text, sentenceOpts.lang);
      if (!clean) {
        chain = chain.then(async () => {
          if (timeline.primed) await engine.waitUntilAudioTime(timeline.next, signal);
          if (!signal.aborted) {
            if (!started && onAudible) {
              started = true;
              options.onStart?.();
            }
            if (ledger && ledgerMeta) {
              const t = engine.getCurrentTime();
              ledger.recordSentenceWindow(ledgerMeta.turnId, ledgerMeta.index, ledgerMeta.displayedText, t, t, true);
            }
            onAudible?.();
          }
        });
        return;
      }
      // Serialize GPU worker HTTP fetches so sentence N+1 prefetches right after sentence N finishes downloading (while N is still playing)
      let releaseFetch!: () => void;
      const fetchDone = new Promise<void>((r) => {
        releaseFetch = r;
      });
      const prevFetch = fetchQueue;
      fetchQueue = prevFetch.then(() => fetchDone);

      const pending = prevFetch
        .then(async () => {
          if (signal.aborted) {
            releaseFetch();
            return null;
          }
          const res = await playback.requestNeural(clean, sentenceOpts, signal);
          if (!res) {
            releaseFetch();
            return null;
          }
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
          if (!item) {
            reveal();
            return;
          }
          try {
            await playback.playNeuralResponse(item.res, { ...sentenceOpts, onStart: reveal, onEnd: undefined }, signal, timeline);
          } finally {
            if (item.isStream) releaseFetch();
          }
        } catch (err: any) {
          if (signal.aborted || err?.name === 'AbortError') return;
          if (canFallbackWebSpeech) {
            await engine.waitUntilAudioTime(timeline.next, signal);
            if (signal.aborted) return;
            const wsStart = engine.getCurrentTime();
            const estDur = Math.max(0.6, clean.length / 14);
            sentenceOpts.onAudioWindow?.(wsStart, wsStart + estDur, false);
            await new Promise<void>((resolve) =>
              speakWebSpeech(
                engine,
                clean,
                {
                  ...sentenceOpts,
                  onStart: reveal,
                  onEnd: () => {
                    sentenceOpts.onAudioWindow?.(wsStart, Math.max(wsStart + 0.1, engine.getCurrentTime()), true);
                    resolve();
                  },
                },
                signal
              )
            );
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
          await playback.playNeuralResponse(res, { ...options, onStart: reveal, onEnd: undefined }, signal, timeline);
        } catch {
          // Cached micro-fillers never emit blocking voice errors
        }
      });
    },
    end: (onSettled?: () => void) => {
      chain = chain.then(async () => {
        await engine.waitUntilAudioTime(timeline.next, signal);
        if (!signal.aborted) {
          engine.isSpeakingAudio = false;
          engine.notifyLipSync(false, 0);
        }
        onSettled?.();
        finishOnce();
      });
    },
    cancel: () => {
      playback.cancelTimelineSession(ctrl);
    },
  };
}
