import type { SpeechAudioEngine } from './audioEngine';
import type { SpeakOptions } from './types';

/**
 * Returns list of available browser synthesis voices.
 */
export function getAvailableVoices(): Promise<SpeechSynthesisVoice[]> {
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
 * Browser-native SpeechSynthesisUtterance with word-boundary syllable lip-sync.
 */
export function speakWebSpeech(
  engine: SpeechAudioEngine,
  cleanText: string,
  options: SpeakOptions,
  signal?: AbortSignal
): void {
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
    engine.clearSimulatedLipSyncTimeout();
    engine.isSpeakingAudio = false;
    engine.notifyLipSync(false, 0);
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
    engine.isSpeakingAudio = true;
    options.onStart?.();
  };

  // Word boundary event for vowel-aware syllable mouth movements
  utterance.onboundary = (event) => {
    if (settled) return;
    if (event.name === 'word') {
      const slice = cleanText.slice(event.charIndex || 0, (event.charIndex || 0) + 6);
      const hasOpenVowel = /[aáàâãéêóあかさたなはまやらわがざだばぱ]/i.test(slice);
      engine.notifyLipSync(true, hasOpenVowel ? 0.78 : 0.42, hasOpenVowel ? 'open' : 'half');
      engine.scheduleSimulatedLipClose(125);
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

export function cancelWebSpeech(engine: SpeechAudioEngine): void {
  engine.clearSimulatedLipSyncTimeout();
  if (typeof window !== 'undefined' && window.speechSynthesis) {
    window.speechSynthesis.cancel();
  }
}
