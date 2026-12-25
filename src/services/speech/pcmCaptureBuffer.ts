/**
 * Pure PCM16 (16 kHz) pre-roll and active utterance ring buffer for Silero VAD + Smart Turn.
 * Zero DOM or Web Audio dependencies so it can be verified directly under Node.
 */
export const PRE_ROLL_MAX_SAMPLES = 9600; // 600ms @ 16 kHz
export const SPEECH_MAX_SAMPLES = 480000; // 30s safety cap @ 16 kHz
export const SMART_TURN_MIN_SAMPLES = 4800; // 300ms @ 16 kHz
export const SMART_TURN_MAX_SAMPLES = 128000; // 8s @ 16 kHz

export class PcmCaptureBuffer {
  private preRollChunks: Int16Array[] = [];
  private preRollSamples = 0;
  private speechChunks: Int16Array[] = [];
  private speechSampleCount = 0;

  get speechSamples(): number {
    return this.speechSampleCount;
  }

  get preRollSampleCount(): number {
    return this.preRollSamples;
  }

  appendFrame(frame: Float32Array | undefined, isSpeechActive: boolean): Int16Array | null {
    if (!frame || frame.length === 0) return null;
    const pcm = new Int16Array(frame.length);
    for (let i = 0; i < frame.length; i++) {
      const clamped = Math.max(-1, Math.min(1, frame[i]));
      pcm[i] = Math.round(clamped * 32767);
    }

    if (isSpeechActive) {
      if (this.speechSampleCount === 0 && this.preRollSamples > 0) {
        this.speechChunks = this.preRollChunks;
        this.speechSampleCount = this.preRollSamples;
        this.preRollChunks = [];
        this.preRollSamples = 0;
      }
      this.speechChunks.push(pcm);
      this.speechSampleCount += pcm.length;
      while (this.speechSampleCount > SPEECH_MAX_SAMPLES && this.speechChunks.length > 1) {
        const dropped = this.speechChunks.shift();
        if (dropped) this.speechSampleCount -= dropped.length;
      }
    } else {
      this.preRollChunks.push(pcm);
      this.preRollSamples += pcm.length;
      while (this.preRollSamples > PRE_ROLL_MAX_SAMPLES && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift();
        if (dropped) this.preRollSamples -= dropped.length;
      }
    }
    return pcm;
  }

  /** Promotes any buffered pre-roll into active speech and snapshots all chunks accumulated so far. */
  promoteAndSnapshotSpeechChunks(): Int16Array[] {
    if (this.speechSampleCount === 0 && this.preRollSamples > 0) {
      this.speechChunks = this.preRollChunks;
      this.speechSampleCount = this.preRollSamples;
      this.preRollChunks = [];
      this.preRollSamples = 0;
    }
    return this.speechChunks.slice();
  }

  foldAbandonedOnsetToPreRoll(): void {
    if (this.speechSampleCount > 0) {
      for (const chunk of this.speechChunks) {
        this.preRollChunks.push(chunk);
        this.preRollSamples += chunk.length;
      }
      while (this.preRollSamples > PRE_ROLL_MAX_SAMPLES && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift();
        if (dropped) this.preRollSamples -= dropped.length;
      }
    }
    this.speechChunks = [];
    this.speechSampleCount = 0;
  }

  snapshotForSmartTurn(
    minSamples = SMART_TURN_MIN_SAMPLES,
    maxSamples = SMART_TURN_MAX_SAMPLES
  ): ArrayBuffer | null {
    if (this.speechSampleCount < minSamples || this.speechChunks.length === 0) return null;
    const total = Math.min(this.speechSampleCount, maxSamples);
    const out = new Int16Array(total);
    let offset = 0;
    let toSkip = Math.max(0, this.speechSampleCount - total);
    for (const chunk of this.speechChunks) {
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

  takeUtterance(): { chunks: Int16Array[]; sampleCount: number } {
    const chunks = this.speechChunks;
    const sampleCount = this.speechSampleCount;
    this.speechChunks = [];
    this.speechSampleCount = 0;
    return { chunks, sampleCount };
  }

  resetTurn(): void {
    this.speechChunks = [];
    this.speechSampleCount = 0;
  }

  resetAll(): void {
    this.preRollChunks = [];
    this.preRollSamples = 0;
    this.speechChunks = [];
    this.speechSampleCount = 0;
  }
}
