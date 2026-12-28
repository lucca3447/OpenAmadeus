/**
 * Pure DSP, prosody, formant lip-sync, text normalization, and WAV encoding helpers
 * extracted from speechService.ts (zero DOM/Web Audio side effects).
 */
import { stripSpeechMarkdownAndBold } from './frontendParsers.ts';
import type { AffectState, MouthState } from '../types/amadeus';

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
 * Classifies vowel openness from Web Audio FFT bins using F1/F2 formant band ratios.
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

/** Normalizes text for natural-sounding speech synthesis across PT/EN/JA/ZH. */
export function normalizeForSpeech(rawText: string, lang: string = 'pt-BR'): string {
  let text = stripSpeechMarkdownAndBold(rawText);

  const normLang = (lang || 'pt-BR').toLowerCase();
  if (normLang.startsWith('ja')) {
    text = text.replace(/\bSteins;Gate\b/gi, 'シュタインズ・ゲート');
    text = text.replace(/@channel\b/gi, 'アットちゃんねる');
  } else if (normLang.startsWith('zh')) {
    text = text.replace(/\bSteins;Gate\b/gi, '命运石之门');
    text = text.replace(/@channel\b/gi, 'at channel');
  } else if (normLang.startsWith('en')) {
    text = text.replace(/@channel\b/gi, 'at channel');
    text = text.replace(/\bSteins;Gate\b/gi, 'Steins Gate');
    text = text.replace(/\bDr\b\.?\s*Pepper\b/gi, 'Doctor Pepper');
  } else {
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

  text = text.replace(/\.{4,}/g, '...');
  text = text.replace(/\s+/g, ' ').trim();
  // Never dispatch punctuation-only strings (e.g. "..." or ".") to neural TTS
  if (!/[\p{L}\p{N}]/u.test(text)) {
    return '';
  }
  return text;
}

const WHISPER_HALLUCINATION_RE =
  /^(?:obrigad[oa](?:\s+por\s+assistir)?|legendas?\s+pela\s+comunidade.*|inscreva-se(?:\s+no\s+canal)?|amara\.org.*|subtitles\s+by.*|thank\s+you\s+for\s+watching.*|you|m[uú]sica|music|aplausos|applause|risos|laughter|sil[eê]ncio|silence|[\[(]\s*(?:m[uú]sica|music|aplausos|risos|sil[eê]ncio|inaud[ií]vel|barulho|ru[ií]do)[^\]\)]*[\])]|♪+|ご視聴ありがとうございました[。.]*|チャンネル登録.*|字幕.*|おやすみなさい[。.]*|\.+|,|\?+|!+|\s*)$/i;

export interface WhisperVerboseSegment {
  text?: string;
  no_speech_prob?: number;
  avg_logprob?: number;
  compression_ratio?: number;
}

/**
 * Rejects low-confidence Whisper silence/noise hallucinations using verbose_json segment metrics.
 */
export function isLowConfidenceWhisperOutput(
  text: string,
  segments?: WhisperVerboseSegment[] | null
): boolean {
  const clean = (text || '').trim();
  if (!clean) return true;
  if (!Array.isArray(segments) || segments.length === 0) return false;

  const allNoSpeech = segments.every(
    (s) => typeof s.no_speech_prob === 'number' && s.no_speech_prob >= 0.72
  );
  if (allNoSpeech) return true;

  const wordCount = clean.split(/\s+/).filter(Boolean).length;
  const allVeryLowProb = segments.every(
    (s) => typeof s.avg_logprob === 'number' && s.avg_logprob <= -1.15
  );
  if (allVeryLowProb && wordCount <= 3) return true;

  const extremeRepetition = segments.every(
    (s) => typeof s.compression_ratio === 'number' && s.compression_ratio >= 2.6
  );
  return extremeRepetition;
}

/** Filters silence hallucinations and fixes phonetic PT-BR STT transcriptions for lore/tech terms. */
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
    .replace(/\b(oi|ol[aá]|e\s+a[ií]|ei|fala|bom\s+dia|boa\s+tarde|boa\s+noite),?\s+amados\b/gi, '$1, Amadeus')
    .replace(/\b(?:sileiro)\b/gi, 'Silero')
    .replace(/\b(?:nulpo|nurupo|nupo)\b/gi, 'Nullpo')
    .replace(/\b(?:v[ií]ctor\s+c[oô]ndria|viktor\s+condria)\b/gi, 'Viktor Chondria')
    .replace(/\b(?:croma\s*d\s*b|chroma\s*d\s*b)\b/gi, 'ChromaDB')
    .replace(/\b(?:iofine|lo\s+fi|lofi)\b/gi, 'lo-fi')
    .replace(/([a-zA-Z0-9_-]+)\s+ponto\s+m\s*d\b/gi, '$1.md')
    .replace(/\b(?:s[oó]\s+vou\s+(?:uma\s+|a\s+)?anota|s[oó]\s+vou\s+(?:uma\s+|a\s+)?nota|salva\s+anota)\b/gi, 'salva a nota')
    .replace(/\s+/g, ' ')
    .trim();
}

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
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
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
