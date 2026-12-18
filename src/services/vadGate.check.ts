// Self-check: node --experimental-strip-types src/services/vadGate.check.ts
import assert from 'node:assert/strict';
import { getEffectiveMinSpeechMs, isVoiced, shouldCommitUtterance } from './vadGate.ts';

const base = { prob: null, rms: 0.02, rmsThreshold: 0.03, sensitivity: 1, speaking: false, active: false };

assert.equal(isVoiced({ ...base, rms: 0.05 }), true, 'no Silero -> loud RMS is voice');
assert.equal(isVoiced({ ...base, rms: 0.01 }), false, 'no Silero -> quiet RMS is silence');
assert.equal(isVoiced({ ...base, prob: 0.1, rms: 0.2 }), false, 'loud keyboard, low prob -> silence');
assert.equal(isVoiced({ ...base, prob: 0.8 }), true, 'speech prob -> voice even if quiet');
assert.equal(isVoiced({ ...base, prob: 0.4 }), false, 'onset needs > 0.42');
assert.equal(isVoiced({ ...base, prob: 0.4, active: true }), true, 'sustain hysteresis at 0.30');
assert.equal(isVoiced({ ...base, prob: 0.9, speaking: true, rms: 0.01 }), false, 'quiet speaker echo never barges in');
assert.equal(isVoiced({ ...base, prob: 0.9, speaking: true, rms: 0.05 }), true, 'loud user speech barges in');
assert.equal(isVoiced({ ...base, prob: 0.3, sensitivity: 2 }), true, 'high sensitivity lowers threshold');
assert.equal(isVoiced({ ...base, prob: 0.80, sensitivity: 0.5 }), false, 'low sensitivity raises onset to 0.84');
assert.equal(isVoiced({ ...base, prob: 0.85, speaking: true, rms: 0.05, sensitivity: 0.5 }), false, 'speaking threshold caps at 0.92');

// Speakerphone mode stricter thresholds & min speech duration filter
assert.equal(isVoiced({ ...base, prob: 0.48, speakerphone: true }), false, 'speakerphone onset requires > 0.52');
assert.equal(isVoiced({ ...base, prob: 0.60, speakerphone: true }), true, 'speakerphone accepts clear speech');
assert.equal(isVoiced({ ...base, prob: 0.82, speaking: true, rms: 0.05, speakerphone: true }), false, 'speakerphone echo guard > 0.85');
assert.equal(shouldCommitUtterance({ voicedDurationMs: 120, minSpeechMs: 350, sampleCount: 12000 }), false, 'drops short burst below minSpeechMs');
assert.equal(shouldCommitUtterance({ voicedDurationMs: 420, minSpeechMs: 350, sampleCount: 12000 }), true, 'commits sustained speech');
assert.equal(shouldCommitUtterance({ voicedDurationMs: 420, minSpeechMs: 350, sampleCount: 1000 }), false, 'drops insufficient PCM samples');
assert.equal(getEffectiveMinSpeechMs(350, false), 120, 'normal mode caps effective min speech at 120ms for brief replies');
assert.equal(getEffectiveMinSpeechMs(350, true), 350, 'speakerphone mode keeps full minSpeechMs');
assert.equal(getEffectiveMinSpeechMs(100, false), 100, 'respects lower user minSpeechMs');

console.log('vadGate: all checks passed');
