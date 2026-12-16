// Self-check: node --experimental-strip-types src/services/vision/frameDiff.check.ts
import assert from 'node:assert/strict';
import {
  computeFrameChange,
  computeFrameDelta,
  computeLumaGrid,
  hasProactiveScreenChange,
  hasSignificantChange,
  isScreenActivelyScrolling,
} from './frameDiff.ts';

function solidRgba(w: number, h: number, v: number): Uint8ClampedArray {
  const buf = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    buf[i * 4] = v;
    buf[i * 4 + 1] = v;
    buf[i * 4 + 2] = v;
    buf[i * 4 + 3] = 255;
  }
  return buf;
}

const black = computeLumaGrid(solidRgba(32, 18, 0), 32, 18);
const black2 = computeLumaGrid(solidRgba(32, 18, 0), 32, 18);
const slightlyLighter = computeLumaGrid(solidRgba(32, 18, 12), 32, 18);
const white = computeLumaGrid(solidRgba(32, 18, 255), 32, 18);

assert.equal(computeFrameDelta(black, black2), 0, 'identical frames -> delta 0');
assert.equal(computeFrameDelta(null, black), 1, 'no baseline -> delta 1');
assert.ok(Math.abs(computeFrameDelta(black, white) - 1) < 1e-5, 'black vs white -> delta 1');

const smallDelta = computeFrameDelta(black, slightlyLighter);
assert.equal(hasSignificantChange(smallDelta, 'screen'), true, 'screen detects subtle ~0.047 change');
assert.equal(hasSignificantChange(smallDelta, 'camera'), false, 'camera ignores subtle lighting noise');
assert.equal(hasSignificantChange(0.01, 'screen'), false, 'static screen stays silent');
assert.equal(hasSignificantChange(0.15, 'camera'), true, 'large camera movement triggers');

// Simulate dark-mode Reddit feed scroll: only center 18% of cells change modestly (~0.10 luma)
const darkFeedA = new Float32Array(32 * 18).fill(0.06);
const darkFeedB = new Float32Array(darkFeedA);
for (let i = 0; i < Math.floor(darkFeedB.length * 0.18); i++) {
  darkFeedB[i] = 0.18;
}
const feedChange = computeFrameChange(darkFeedA, darkFeedB);
assert.ok(feedChange.meanDelta < 0.03, 'dark-mode center scroll has low global mean delta');
assert.ok(feedChange.changedRatio >= 0.14, 'dark-mode center scroll changes >14% of cells');
assert.equal(hasProactiveScreenChange(darkFeedA, darkFeedB, 'companion', true), true, 'companion detects same-window Reddit scroll');
assert.equal(hasProactiveScreenChange(darkFeedA, darkFeedB, 'focus', true), false, 'focus stays quiet on same-window subtle scroll');
assert.equal(isScreenActivelyScrolling(darkFeedA, darkFeedB), false, 'moderate scroll below active-scroll threshold');
assert.equal(isScreenActivelyScrolling(black, white), true, 'full-frame jump counts as active scroll');

console.log('frameDiff: all checks passed');
