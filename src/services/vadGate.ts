// Silero speech-probability gate; prob === null means Silero is not ready, so fall back to the legacy RMS decision
export function isVoiced(o: {
  prob: number | null;
  rms: number;
  rmsThreshold: number;
  sensitivity: number;
  speaking: boolean;
  active: boolean;
  speakerphone?: boolean;
}): boolean {
  if (o.prob === null) {
    const mult = o.speakerphone && o.speaking ? 1.25 : 1.0;
    return o.rms > o.rmsThreshold * mult;
  }
  const base = o.speakerphone
    ? o.speaking
      ? 0.85
      : o.active
        ? 0.36
        : 0.52
    : o.speaking
      ? 0.75
      : o.active
        ? 0.30
        : 0.42; // hysteresis favoring responsive onset while keeping echo guard
  const thr = Math.min(0.92, base / Math.max(0.5, Math.min(2, o.sensitivity || 1)));
  // while Kurisu talks, also require loudness so speaker echo never barges in
  const rmsGate = o.speakerphone && o.speaking ? o.rmsThreshold * 1.2 : o.rmsThreshold;
  return o.prob > thr && (!o.speaking || o.rms > rmsGate);
}

/** Returns minimum voiced duration required before committing an utterance. */
export function getEffectiveMinSpeechMs(minSpeechMs: number, speakerphoneMode: boolean): number {
  const safe = Math.max(0, Number.isFinite(minSpeechMs) ? minSpeechMs : 350);
  return speakerphoneMode ? safe : Math.min(120, safe);
}

/** Rejects short transient bursts (clicks, coughs, speaker pops) before invoking STT. */
export function shouldCommitUtterance(o: {
  voicedDurationMs: number;
  minSpeechMs: number;
  sampleCount: number;
  minSamples?: number;
}): boolean {
  const minSamples = o.minSamples ?? 3600;
  return o.sampleCount >= minSamples && o.voicedDurationMs >= Math.max(0, o.minSpeechMs);
}

/** Normalizes live mic RMS above adaptive noise floor into [0, 1] (0 during agent TTS playback). */
export function normalizeMicRmsToVoiceAmp(
  rms: number,
  noiseFloor: number,
  onsetThreshold: number,
  isAgentSpeaking: boolean,
): number {
  if (isAgentSpeaking || !Number.isFinite(rms)) return 0;
  const floor = Number.isFinite(noiseFloor) ? noiseFloor : 0;
  const span = Math.max(0.025, (Number.isFinite(onsetThreshold) ? onsetThreshold : 0.015) * 2.4);
  const raw = (rms - floor) / span;
  return raw <= 0 ? 0 : raw >= 1 ? 1 : raw;
}
