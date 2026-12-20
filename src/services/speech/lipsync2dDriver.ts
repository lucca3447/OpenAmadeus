import type { MouthState } from '../../types/amadeus';

// Lumonopolis/lipsync-2d (Apache-2.0) exact streaming frontend constants
export const LIPSYNC_SAMPLE_RATE = 16000;
export const LIPSYNC_WIN_LENGTH = 400; // 25 ms @ 16 kHz
export const LIPSYNC_HOP_LENGTH = 160; // 10 ms @ 16 kHz
export const LIPSYNC_CAUSAL_LEFT_PAD = LIPSYNC_WIN_LENGTH - LIPSYNC_HOP_LENGTH; // 240 samples
export const LIPSYNC_N_FFT = 512;
export const LIPSYNC_N_FREQ_BINS = LIPSYNC_N_FFT / 2 + 1; // 257
export const LIPSYNC_N_MELS = 80;
export const LIPSYNC_F_MIN = 64;
export const LIPSYNC_F_MAX = 7800;
export const LIPSYNC_MEL_EPS = 1e-6;
export const LIPSYNC_MEL_MEAN = -6.0;
export const LIPSYNC_MEL_STD = 4.0;
export const LIPSYNC_OUTPUT_HZ = 50;
export const LIPSYNC_FRAME_DURATION_SEC = 1 / LIPSYNC_OUTPUT_HZ; // 20 ms
export const LIPSYNC_HIDDEN_STATE_SHAPE: readonly [number, number, number] = [1, 1, 1];
export const LIPSYNC_CONV_CACHE_SHAPE: readonly [number, number, number] = [1, 288, 248];
export const LIPSYNC_CONV_CACHE_SIZE = 1 * 288 * 248;

const SLANEY_F_SP = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ = 1000.0;
const SLANEY_MIN_LOG_MEL = SLANEY_MIN_LOG_HZ / SLANEY_F_SP;
const SLANEY_LOGSTEP = Math.log(6.4) / 27.0;

export function hzToMelSlaney(hz: number): number {
  if (hz < SLANEY_MIN_LOG_HZ) return hz / SLANEY_F_SP;
  return SLANEY_MIN_LOG_MEL + Math.log(hz / SLANEY_MIN_LOG_HZ) / SLANEY_LOGSTEP;
}

export function melToHzSlaney(mel: number): number {
  if (mel < SLANEY_MIN_LOG_MEL) return mel * SLANEY_F_SP;
  return SLANEY_MIN_LOG_HZ * Math.exp(SLANEY_LOGSTEP * (mel - SLANEY_MIN_LOG_MEL));
}

function sinc(x: number): number {
  if (Math.abs(x) < 1e-12) return 1.0;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

function lanczosKernel(x: number, lobes = 3): number {
  const ax = Math.abs(x);
  if (ax >= lobes) return 0.0;
  return sinc(x) * sinc(x / lobes);
}

/** Resamples mono Float32 PCM to 16 kHz via Lanczos-3 windowed-sinc with anti-aliasing scaling. */
export function resampleTo16kMono(
  input: Float32Array,
  sourceSampleRate: number,
  targetSampleRate = LIPSYNC_SAMPLE_RATE,
): Float32Array {
  if (input.length === 0 || sourceSampleRate <= 0 || !Number.isFinite(sourceSampleRate)) {
    return new Float32Array(0);
  }
  if (sourceSampleRate === targetSampleRate) {
    return new Float32Array(input);
  }
  const ratio = sourceSampleRate / targetSampleRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);
  const lobes = 3;
  const filterScale = ratio > 1 ? 1 / ratio : 1;
  const radius = Math.ceil(lobes / filterScale);

  for (let i = 0; i < outLength; i++) {
    const center = i * ratio;
    const start = Math.max(0, Math.floor(center) - radius);
    const end = Math.min(input.length - 1, Math.ceil(center) + radius);
    let acc = 0;
    let weightSum = 0;
    for (let j = start; j <= end; j++) {
      const w = lanczosKernel((center - j) * filterScale, lobes);
      if (w !== 0) {
        acc += input[j] * w;
        weightSum += w;
      }
    }
    out[i] = weightSum !== 0 ? acc / weightSum : 0;
  }
  return out;
}

/** Speech-gated RMS normalization (-18 dBFS target above -46 dBFS gate, +20 dB max gain cap). */
export function normalizeSpeechRms(pcm: Float32Array): Float32Array {
  if (pcm.length === 0) return pcm;
  let sumSq = 0;
  for (let i = 0; i < pcm.length; i++) sumSq += pcm[i] * pcm[i];
  const rms = Math.sqrt(sumSq / pcm.length);
  const rmsDb = 20 * Math.log10(Math.max(rms, 1e-8));
  if (rmsDb < -46) return pcm;
  const gainDb = Math.min(20, -18 - rmsDb);
  const gain = Math.pow(10, gainDb / 20);
  if (Math.abs(gain - 1) < 1e-3) return pcm;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    out[i] = Math.max(-1, Math.min(1, pcm[i] * gain));
  }
  return out;
}

/** Periodic Hann window matching torch.hann_window(400, periodic=True). */
export function createHannWindow(length = LIPSYNC_WIN_LENGTH): Float32Array {
  const win = new Float32Array(length);
  for (let n = 0; n < length; n++) {
    win[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / length));
  }
  return win;
}

/** Row-major [nMels, nFft/2 + 1] Slaney Mel filterbank matching librosa(..., norm="slaney", htk=False). */
export function createSlaneyMelFilterbank(
  sampleRate = LIPSYNC_SAMPLE_RATE,
  nFft = LIPSYNC_N_FFT,
  nMels = LIPSYNC_N_MELS,
  fMin = LIPSYNC_F_MIN,
  fMax = LIPSYNC_F_MAX,
): Float32Array {
  const nBins = Math.floor(nFft / 2) + 1;
  const weights = new Float32Array(nMels * nBins);
  const melMin = hzToMelSlaney(fMin);
  const melMax = hzToMelSlaney(fMax);
  const melPoints = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    melPoints[i] = melToHzSlaney(melMin + ((melMax - melMin) * i) / (nMels + 1));
  }
  const fftFreqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    fftFreqs[k] = (k * sampleRate) / nFft;
  }
  for (let m = 0; m < nMels; m++) {
    const fLower = melPoints[m];
    const fCenter = melPoints[m + 1];
    const fUpper = melPoints[m + 2];
    const denomLower = fCenter - fLower;
    const denomUpper = fUpper - fCenter;
    const enorm = 2.0 / (fUpper - fLower);
    const rowOffset = m * nBins;
    for (let k = 0; k < nBins; k++) {
      const f = fftFreqs[k];
      const lowerSlope = denomLower > 0 ? (f - fLower) / denomLower : 0;
      const upperSlope = denomUpper > 0 ? (fUpper - f) / denomUpper : 0;
      weights[rowOffset + k] = Math.max(0, Math.min(lowerSlope, upperSlope)) * enorm;
    }
  }
  return weights;
}

export class Radix2PowerFFT {
  private readonly size: number;
  private readonly nBins: number;
  private readonly bitRev: Uint16Array;
  private readonly cosTable: Float64Array;
  private readonly sinTable: Float64Array;
  private readonly re: Float64Array;
  private readonly im: Float64Array;

  constructor(size = LIPSYNC_N_FFT) {
    this.size = size;
    this.nBins = size / 2 + 1;
    this.bitRev = new Uint16Array(size);
    const log2 = Math.round(Math.log2(size));
    for (let i = 0; i < size; i++) {
      let rev = 0;
      for (let b = 0; b < log2; b++) rev = (rev << 1) | ((i >> b) & 1);
      this.bitRev[i] = rev;
    }
    const half = size / 2;
    this.cosTable = new Float64Array(half);
    this.sinTable = new Float64Array(half);
    for (let k = 0; k < half; k++) {
      const angle = (-2 * Math.PI * k) / size;
      this.cosTable[k] = Math.cos(angle);
      this.sinTable[k] = Math.sin(angle);
    }
    this.re = new Float64Array(size);
    this.im = new Float64Array(size);
  }

  computePowerSpectrum(frame: Float32Array, outPower: Float32Array): void {
    const n = this.size;
    const re = this.re;
    const im = this.im;
    for (let i = 0; i < n; i++) {
      const r = this.bitRev[i];
      re[i] = r < frame.length ? frame[r] : 0;
      im[i] = 0;
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const step = n / len;
      for (let start = 0; start < n; start += len) {
        for (let k = 0; k < half; k++) {
          const twIdx = k * step;
          const wr = this.cosTable[twIdx];
          const wi = this.sinTable[twIdx];
          const evenIdx = start + k;
          const oddIdx = evenIdx + half;
          const oddRe = re[oddIdx];
          const oddIm = im[oddIdx];
          const tr = wr * oddRe - wi * oddIm;
          const ti = wr * oddIm + wi * oddRe;
          re[oddIdx] = re[evenIdx] - tr;
          im[oddIdx] = im[evenIdx] - ti;
          re[evenIdx] = re[evenIdx] + tr;
          im[evenIdx] = im[evenIdx] + ti;
        }
      }
    }
    for (let k = 0; k < this.nBins; k++) {
      const rk = re[k];
      const ik = im[k];
      outPower[k] = rk * rk + ik * ik;
    }
  }
}

/**
 * Streaming causal 80-bin Slaney Log-Mel extractor (16 kHz, 25 ms Hann, 10 ms hop, 512 FFT).
 * Starts with 240 zero left-pad samples so the first 10 ms hop aligns causally with the model.
 */
export class CausalLogMelExtractor {
  private readonly window = createHannWindow(LIPSYNC_WIN_LENGTH);
  private readonly melBank = createSlaneyMelFilterbank();
  private readonly fft = new Radix2PowerFFT(LIPSYNC_N_FFT);
  private readonly paddedFrame = new Float32Array(LIPSYNC_N_FFT);
  private readonly powerBuf = new Float32Array(LIPSYNC_N_FREQ_BINS);
  private pcmTail = new Float32Array(LIPSYNC_CAUSAL_LEFT_PAD);

  reset(): void {
    this.pcmTail = new Float32Array(LIPSYNC_CAUSAL_LEFT_PAD);
  }

  pushSamples(pcm16k: Float32Array): { data: Float32Array; frames: number } {
    if (pcm16k.length === 0) return { data: new Float32Array(0), frames: 0 };

    const merged = new Float32Array(this.pcmTail.length + pcm16k.length);
    merged.set(this.pcmTail, 0);
    merged.set(pcm16k, this.pcmTail.length);

    if (merged.length < LIPSYNC_WIN_LENGTH) {
      this.pcmTail = merged;
      return { data: new Float32Array(0), frames: 0 };
    }

    const frames = Math.floor((merged.length - LIPSYNC_WIN_LENGTH) / LIPSYNC_HOP_LENGTH) + 1;
    const out = new Float32Array(frames * LIPSYNC_N_MELS);

    for (let f = 0; f < frames; f++) {
      const offset = f * LIPSYNC_HOP_LENGTH;
      this.paddedFrame.fill(0);
      for (let i = 0; i < LIPSYNC_WIN_LENGTH; i++) {
        this.paddedFrame[i] = merged[offset + i] * this.window[i];
      }
      this.fft.computePowerSpectrum(this.paddedFrame, this.powerBuf);
      const outOffset = f * LIPSYNC_N_MELS;
      for (let m = 0; m < LIPSYNC_N_MELS; m++) {
        const bankRow = m * LIPSYNC_N_FREQ_BINS;
        let energy = 0;
        for (let k = 0; k < LIPSYNC_N_FREQ_BINS; k++) {
          energy += this.melBank[bankRow + k] * this.powerBuf[k];
        }
        const logMel = Math.log(Math.max(0, energy) + LIPSYNC_MEL_EPS);
        out[outOffset + m] = (logMel - LIPSYNC_MEL_MEAN) / LIPSYNC_MEL_STD;
      }
    }

    const consumed = frames * LIPSYNC_HOP_LENGTH;
    this.pcmTail = merged.slice(consumed);
    return { data: out, frames };
  }
}

export interface LipSyncHysteresisState {
  mouth: MouthState;
  amplitude: number;
  holdFrames: number;
}

export interface LipSyncFrame {
  timeSec: number;
  mouth: MouthState;
  amplitude: number;
}

export function createInitialHysteresisState(): LipSyncHysteresisState {
  return { mouth: 'closed', amplitude: 0, holdFrames: 0 };
}

function softmax9(logits: ArrayLike<number>, offset: number): number[] {
  let maxVal = -Infinity;
  for (let i = 0; i < 9; i++) {
    const v = logits[offset + i];
    if (v > maxVal) maxVal = v;
  }
  const exps = new Array<number>(9);
  let sum = 0;
  for (let i = 0; i < 9; i++) {
    const e = Math.exp(logits[offset + i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < 9; i++) exps[i] *= inv;
  return exps;
}

/**
 * Maps one 50 Hz lipsync-2d frame (mouth_curves [jawOpen, lipRound, lipClose] + rhubarb9_logits)
 * to VN 3-stage MouthState + amplitude with Schmitt-trigger hysteresis to prevent syllable flicker.
 */
export function mapLipSyncFrameWithHysteresis(
  mouthCurves: ArrayLike<number>,
  curveOffset: number,
  rhubarbLogits: ArrayLike<number> | null,
  rhubarbOffset: number,
  prev: LipSyncHysteresisState,
): LipSyncHysteresisState {
  const jawOpen = Math.max(0, Math.min(1, Number(mouthCurves[curveOffset] ?? 0)));
  const lipClose = Math.max(0, Math.min(1, Number(mouthCurves[curveOffset + 2] ?? 1)));

  let closedProb = 0;
  let wideProb = 0;
  if (rhubarbLogits && rhubarbLogits.length >= rhubarbOffset + 9) {
    const probs = softmax9(rhubarbLogits, rhubarbOffset);
    // X=0 (silence), A=1 (closed bilabial p/b/m); C=3, D=4, E=5 (open/mid vowels)
    closedProb = probs[0] + probs[1];
    wideProb = probs[4] + probs[3] * 0.7 + probs[5] * 0.75;
  }

  const rawOpenness = Math.max(0, Math.min(1, jawOpen * 0.72 + (1 - lipClose) * 0.28 + wideProb * 0.14 - closedProb * 0.35));
  const forceClosed = closedProb >= 0.68 || (lipClose >= 0.76 && jawOpen <= 0.15);

  let nextMouth: MouthState = prev.mouth;
  let nextHold = prev.holdFrames + 1;

  if (forceClosed) {
    // Allow instant bilabial/silence snap-close so p/b/m plosives look crisp
    nextMouth = 'closed';
    nextHold = prev.mouth === 'closed' ? nextHold : 1;
  } else {
    let target: MouthState = prev.mouth;
    if (prev.mouth === 'closed') {
      if (rawOpenness >= 0.48) target = 'open';
      else if (rawOpenness >= 0.18) target = 'half';
    } else if (prev.mouth === 'half') {
      if (rawOpenness >= 0.46) target = 'open';
      else if (rawOpenness <= 0.11) target = 'closed';
    } else {
      if (rawOpenness <= 0.11) target = 'closed';
      else if (rawOpenness <= 0.34) target = 'half';
    }

    if (target !== prev.mouth && (prev.holdFrames >= 2 || prev.mouth === 'closed')) {
      nextMouth = target;
      nextHold = 1;
    }
  }

  const targetAmp = nextMouth === 'closed' ? 0 : Math.max(0.15, Math.min(1, rawOpenness));
  const smoothedAmp = nextMouth === 'closed' ? 0 : prev.amplitude * 0.35 + targetAmp * 0.65;
  return {
    mouth: nextMouth,
    amplitude: Number(smoothedAmp.toFixed(3)),
    holdFrames: nextHold,
  };
}

/** Time-indexed queue of 50 Hz lipsync-2d frames aligned to Web Audio ctx.currentTime. */
export class LipSync2dTimelineBuffer {
  private frames: LipSyncFrame[] = [];
  private readIdx = 0;

  clear(): void {
    this.frames = [];
    this.readIdx = 0;
  }

  append(batch: LipSyncFrame[]): void {
    if (batch.length === 0) return;
    for (let i = 0; i < batch.length; i++) {
      this.frames.push(batch[i]);
    }
    if (this.readIdx > 128 && this.readIdx > this.frames.length / 2) {
      this.frames = this.frames.slice(this.readIdx);
      this.readIdx = 0;
    }
  }

  get size(): number {
    return this.frames.length - this.readIdx;
  }

  /**
   * Returns the frame active at `audioTimeSec`, or null if no neural frame covers this instant
   * (signaling audioEngine to fall back to FFT F1/F2 formants).
   */
  sampleAt(audioTimeSec: number): LipSyncFrame | null {
    if (this.readIdx >= this.frames.length) return null;

    while (
      this.readIdx + 1 < this.frames.length &&
      this.frames[this.readIdx + 1].timeSec <= audioTimeSec
    ) {
      this.readIdx += 1;
    }

    const cur = this.frames[this.readIdx];
    // Allow small lookahead tolerance (60 ms) and staleness cutoff (180 ms)
    if (audioTimeSec < cur.timeSec - 0.06) return null;
    if (audioTimeSec > cur.timeSec + 0.18) return null;
    return cur;
  }
}

export type LipSyncDriverStatus = 'idle' | 'loading' | 'ready' | 'unavailable';

interface WorkerResponse {
  type: 'ready' | 'unavailable' | 'frames';
  seq?: number;
  frames?: LipSyncFrame[];
  reason?: string;
}

/**
 * Browser-side controller for the lipsync-2d Web Worker.
 * Lazily boots the worker only when the model is installed and falls back cleanly to FFT F1/F2 otherwise.
 */
export class LipSync2dDriver {
  private worker: Worker | null = null;
  private status: LipSyncDriverStatus = 'idle';
  private modelAvailable = false;
  private modelUrl = '';
  private seq = 0;
  private readonly timeline = new LipSync2dTimelineBuffer();

  getStatus(): LipSyncDriverStatus {
    return this.status;
  }

  isActive(): boolean {
    return this.modelAvailable && this.status === 'ready';
  }

  setModelAvailability(available: boolean, modelUrl?: string): void {
    const prevAvail = this.modelAvailable;
    this.modelAvailable = available;
    if (modelUrl) this.modelUrl = modelUrl;

    if (!available) {
      this.disposeWorker();
      this.status = 'unavailable';
      this.timeline.clear();
      return;
    }

    if (!prevAvail || this.status === 'unavailable' || this.status === 'idle') {
      this.status = 'idle';
      this.ensureWorker();
    }
  }

  private ensureWorker(): void {
    if (!this.modelAvailable || !this.modelUrl) return;
    if (this.worker || this.status === 'loading' || this.status === 'ready') return;
    if (typeof window === 'undefined' || typeof Worker === 'undefined') {
      this.status = 'unavailable';
      return;
    }

    try {
      this.status = 'loading';
      const worker = new Worker(new URL('./lipsync2dWorker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
        const msg = ev.data;
        if (!msg) return;
        if (msg.type === 'ready') {
          this.status = 'ready';
        } else if (msg.type === 'unavailable') {
          this.status = 'unavailable';
          this.disposeWorker();
        } else if (msg.type === 'frames' && msg.seq === this.seq && Array.isArray(msg.frames)) {
          this.timeline.append(msg.frames);
        }
      };
      worker.onerror = () => {
        this.status = 'unavailable';
        this.disposeWorker();
      };
      this.worker = worker;
      worker.postMessage({ type: 'init', modelUrl: this.modelUrl });
    } catch {
      this.status = 'unavailable';
      this.disposeWorker();
    }
  }

  reset(): void {
    this.seq += 1;
    this.timeline.clear();
    if (this.worker && this.status === 'ready') {
      this.worker.postMessage({ type: 'reset', seq: this.seq });
    }
  }

  pushPcm(pcm: Float32Array, sampleRate: number, startTimeSec: number): void {
    if (!this.modelAvailable || pcm.length === 0) return;
    if (!this.worker && this.status === 'idle') {
      this.ensureWorker();
    }
    if (!this.worker || this.status === 'unavailable') return;
    const copy = new Float32Array(pcm);
    this.worker.postMessage(
      {
        type: 'chunk',
        seq: this.seq,
        pcm: copy,
        sampleRate,
        startTimeSec,
      },
      [copy.buffer],
    );
  }

  sampleAt(audioTimeSec: number): LipSyncFrame | null {
    if (!this.modelAvailable || this.status !== 'ready') return null;
    return this.timeline.sampleAt(audioTimeSec);
  }

  private disposeWorker(): void {
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {}
      this.worker = null;
    }
  }
}
