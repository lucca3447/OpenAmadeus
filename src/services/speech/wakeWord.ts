/**
 * Pure trilingual (PT/EN/JA) Wake Word matcher evaluated strictly after Silero VAD confirms speech.
 */

export const DEFAULT_WAKE_WORD_PHRASES = 'amadeus, kurisu';

export interface WakeWordMatch {
  matched: boolean;
  matchedPhrase: string | null;
  remainder: string;
}

function normalizeForMatch(text: string): string {
  return (text || '')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .normalize('NFC')
    .toLowerCase();
}

export function parseWakeWordPhrases(raw?: string): string[] {
  const source = (raw || DEFAULT_WAKE_WORD_PHRASES).trim();
  const list = source
    .split(/[,;\n]+/)
    .map((p) => normalizeForMatch(p).trim())
    .filter((p) => p.length >= 2);
  return list.length > 0 ? Array.from(new Set(list)) : ['amadeus', 'kurisu'];
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function isLatinPhrase(p: string): boolean {
  return /^[a-z0-9\s'-]+$/.test(p);
}

/**
 * Checks whether a post-VAD transcript contains any configured wake word.
 * If matched near the start (optionally preceded by a short greeting like "ei"/"hey"/"oi"/"ok"),
 * strips the wake prefix and returns the actionable command remainder.
 */
export function matchWakeWord(transcript: string, phrases: string[]): WakeWordMatch {
  const original = (transcript || '').trim();
  if (!original || phrases.length === 0) {
    return { matched: false, matchedPhrase: null, remainder: '' };
  }

  const normalized = normalizeForMatch(original);
  // Longest phrases first so "makise kurisu" matches before "kurisu"
  const sorted = [...phrases].sort((a, b) => b.length - a.length);

  for (const phrase of sorted) {
    const escaped = escapeRegExp(phrase);
    const pattern = isLatinPhrase(phrase)
      ? new RegExp(`(?:^|[^a-z0-9])(${escaped})(?:$|[^a-z0-9])`, 'i')
      : new RegExp(`(${escaped})`, 'i');

    const hit = pattern.exec(normalized);
    if (!hit) continue;

    const matchStart = hit.index + hit[0].indexOf(hit[1]);
    const matchEnd = matchStart + hit[1].length;

    // Strip leading greeting + wake word + punctuation if the wake word appeared at the beginning
    const prefix = normalized.slice(0, matchStart).trim();
    const isLeadingWake =
      prefix.length === 0 ||
      /^(?:ei|oi|ola|fala|hey|hi|ok|okay|yo|ねえ|ねぇ|おい|あの|ねえねえ)[,!?\s、。]*$/i.test(prefix);

    let remainder = original;
    if (isLeadingWake) {
      // Slice original string by counting non-combining code units aligned with NFD-stripped end
      remainder = sliceAfterNormalizedIndex(original, matchEnd).replace(/^[\s,.:;!?、。！？\-—]+/, '').trim();
    }

    return {
      matched: true,
      matchedPhrase: phrase,
      remainder,
    };
  }

  return { matched: false, matchedPhrase: null, remainder: '' };
}

function sliceAfterNormalizedIndex(original: string, normalizedEnd: number): string {
  let normCount = 0;
  let origIdx = 0;
  while (origIdx < original.length && normCount < normalizedEnd) {
    const ch = original[origIdx];
    const norm = ch.normalize('NFD').replace(/[\u0300-\u036f]/g, '').normalize('NFC');
    normCount += norm.length;
    origIdx += 1;
  }
  return original.slice(origIdx);
}
