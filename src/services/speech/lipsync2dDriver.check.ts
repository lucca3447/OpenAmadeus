import assert from 'node:assert/strict';
import {
  CausalLogMelExtractor,
  createHannWindow,
  createInitialHysteresisState,
  createSlaneyMelFilterbank,
  LIPSYNC_N_FREQ_BINS,
  LIPSYNC_N_MELS,
  LIPSYNC_WIN_LENGTH,
  LipSync2dDriver,
  LipSync2dTimelineBuffer,
  mapLipSyncFrameWithHysteresis,
  resampleTo16kMono,
} from './lipsync2dDriver.ts';

// 1. Lanczos-3 resampling 24 kHz -> 16 kHz preserves duration & finite bounds
const pcm24k = new Float32Array(2400); // 100 ms
for (let i = 0; i < pcm24k.length; i++) {
  pcm24k[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 24000);
}
const pcm16k = resampleTo16kMono(pcm24k, 24000);
assert.equal(pcm16k.length, 1600);
assert.ok(pcm16k.every((v) => Number.isFinite(v) && Math.abs(v) <= 1.05));

// 2. Periodic Hann window (400 samples) & Slaney Mel filterbank (80 x 257)
const win = createHannWindow();
assert.equal(win.length, LIPSYNC_WIN_LENGTH);
assert.equal(win[0], 0);
assert.ok(Math.abs(win[200] - 1.0) < 1e-6);

const melBank = createSlaneyMelFilterbank();
assert.equal(melBank.length, LIPSYNC_N_MELS * LIPSYNC_N_FREQ_BINS);
for (let m = 0; m < LIPSYNC_N_MELS; m++) {
  let rowSum = 0;
  for (let k = 0; k < LIPSYNC_N_FREQ_BINS; k++) rowSum += melBank[m * LIPSYNC_N_FREQ_BINS + k];
  assert.ok(rowSum > 0, `Mel filter ${m} should have positive area`);
}

// 3. Causal 80-bin Log-Mel extractor produces 10 ms hop frames with causal left-pad
const extractor = new CausalLogMelExtractor();
const melOut = extractor.pushSamples(pcm16k);
assert.equal(melOut.frames, 10); // 100 ms / 10 ms hop = 10 causal frames
assert.equal(melOut.data.length, 10 * LIPSYNC_N_MELS);
assert.ok(melOut.data.every((v) => Number.isFinite(v)));

// 4. Hysteresis prevents mouth flicker at thresholds and snaps shut on bilabial/silence
let st = createInitialHysteresisState();
// Mild speech opens to 'half'
st = mapLipSyncFrameWithHysteresis([0.32, 0.1, 0.2], 0, null, 0, st);
assert.equal(st.mouth, 'half');
assert.ok(st.amplitude > 0.15);

// Slight dip above close threshold (0.11) stays 'half' (hysteresis)
st = mapLipSyncFrameWithHysteresis([0.16, 0.1, 0.65], 0, null, 0, st);
assert.equal(st.mouth, 'half');

// Wide open vowel advances to 'open' after holdFrames >= 2
st = mapLipSyncFrameWithHysteresis([0.85, 0.1, 0.05], 0, [0, 0, 0, 0, 5, 0, 0, 0, 0], 0, st);
assert.equal(st.mouth, 'open');
assert.ok(st.amplitude > 0.5);

// Bilabial 'A' (index 1) snaps cleanly to 'closed' immediately
st = mapLipSyncFrameWithHysteresis([0.05, 0.0, 0.92], 0, [0, 6, 0, 0, 0, 0, 0, 0, 0], 0, st);
assert.equal(st.mouth, 'closed');
assert.equal(st.amplitude, 0);

// 5. Timeline lookup & automatic FFT fallback (returns null when unavailable or stale)
const timeline = new LipSync2dTimelineBuffer();
timeline.append([
  { timeSec: 1.0, mouth: 'half', amplitude: 0.4 },
  { timeSec: 1.02, mouth: 'open', amplitude: 0.8 },
]);
assert.equal(timeline.sampleAt(0.5), null);
assert.equal(timeline.sampleAt(1.01)?.mouth, 'half');
assert.equal(timeline.sampleAt(1.03)?.mouth, 'open');
assert.equal(timeline.sampleAt(1.5), null);

const driver = new LipSync2dDriver();
driver.setModelAvailability(false);
assert.equal(driver.isActive(), false);
assert.equal(driver.sampleAt(1.0), null);

console.log('lipsync2dDriver.check.ts OK');
