import assert from 'node:assert/strict';
import {
  PRE_ROLL_MAX_SAMPLES,
  SMART_TURN_MAX_SAMPLES,
  SMART_TURN_MIN_SAMPLES,
  PcmCaptureBuffer,
} from './pcmCaptureBuffer.ts';

function makeFrame(len: number, fillValue: number): Float32Array {
  const f = new Float32Array(len);
  f.fill(fillValue);
  return f;
}

// 1. Pre-roll caps cleanly and promotes into speech buffer on onset without losing samples
{
  const buf = new PcmCaptureBuffer();
  for (let i = 0; i < 6; i++) {
    buf.appendFrame(makeFrame(2000, 0.25), false);
  }
  assert.equal(buf.preRollSampleCount, 8000); // 5*2000=10000 > 9600 -> shifts down to 8000
  assert.equal(buf.speechSamples, 0);

  buf.appendFrame(makeFrame(1000, 0.5), true);
  assert.equal(buf.preRollSampleCount, 0);
  assert.equal(buf.speechSamples, 9000);
}

// 2. Abandoned onset folds speech back into pre-roll while honoring PRE_ROLL_MAX_SAMPLES
{
  const buf = new PcmCaptureBuffer();
  buf.appendFrame(makeFrame(5000, 0.1), false);
  buf.appendFrame(makeFrame(6000, 0.2), true);
  assert.equal(buf.speechSamples, 11000);

  buf.foldAbandonedOnsetToPreRoll();
  assert.equal(buf.speechSamples, 0);
  assert.ok(buf.preRollSampleCount <= PRE_ROLL_MAX_SAMPLES);
  assert.equal(buf.preRollSampleCount, 6000);
}

// 3. Smart Turn snapshot returns null below minSamples and slices the trailing window above maxSamples
{
  const buf = new PcmCaptureBuffer();
  buf.appendFrame(makeFrame(SMART_TURN_MIN_SAMPLES - 100, 0.1), true);
  assert.equal(buf.snapshotForSmartTurn(), null);

  buf.resetAll();
  // Push 100,000 samples of 0.25 followed by 50,000 samples of 0.75 (total 150,000 > 128,000)
  buf.appendFrame(makeFrame(100000, 0.25), true);
  buf.appendFrame(makeFrame(50000, 0.75), true);
  const snap = buf.snapshotForSmartTurn();
  assert.ok(snap !== null);
  const pcm = new Int16Array(snap);
  assert.equal(pcm.length, SMART_TURN_MAX_SAMPLES);
  // First sample in trailing 128k comes from the 0.25 region, last sample from the 0.75 region
  assert.equal(pcm[0], Math.round(0.25 * 32767));
  assert.equal(pcm[pcm.length - 1], Math.round(0.75 * 32767));
}

// 4. takeUtterance returns accumulated chunks and clears active turn
{
  const buf = new PcmCaptureBuffer();
  const pcm = buf.appendFrame(makeFrame(1200, -1.5), true); // clamped to -1.0
  assert.ok(pcm !== null);
  assert.equal(pcm[0], -32767);
  const { chunks, sampleCount } = buf.takeUtterance();
  assert.equal(sampleCount, 1200);
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0][0], -32767);
  assert.equal(buf.speechSamples, 0);
}

// 5. promoteAndSnapshotSpeechChunks promotes unpromoted pre-roll and preserves pre-roll + onset order
{
  const buf = new PcmCaptureBuffer();
  buf.appendFrame(makeFrame(512, 0.1), false);
  buf.appendFrame(makeFrame(512, 0.2), false);
  const seededBeforeOnset = buf.promoteAndSnapshotSpeechChunks();
  assert.equal(seededBeforeOnset.length, 2);
  assert.equal(buf.preRollSampleCount, 0);
  assert.equal(buf.speechSamples, 1024);

  // Subsequent speech frames append cleanly without duplicating pre-roll
  buf.appendFrame(makeFrame(512, 0.5), true);
  assert.equal(buf.speechSamples, 1536);

  // Also works when onset frames already promoted pre-roll before minHoldMs
  buf.resetAll();
  buf.appendFrame(makeFrame(512, 0.05), false);
  buf.appendFrame(makeFrame(512, 0.35), true);
  buf.appendFrame(makeFrame(512, 0.45), true);
  const seededAfterOnset = buf.promoteAndSnapshotSpeechChunks();
  assert.equal(seededAfterOnset.length, 3);
  assert.equal(seededAfterOnset[0][0], Math.round(0.05 * 32767));
  assert.equal(seededAfterOnset[2][0], Math.round(0.45 * 32767));
}

console.log('pcmCaptureBuffer.check: all checks passed');
