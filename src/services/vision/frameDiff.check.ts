// Self-check: node --experimental-strip-types src/services/vision/frameDiff.check.ts
import assert from 'node:assert/strict';
import {
  computeFrameDelta,
  computeLumaGrid,
  hasSignificantChange,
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

console.log('frameDiff: all checks passed');
