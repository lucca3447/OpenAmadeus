import assert from 'node:assert/strict';
import {
  ALPHA_MASK_SIZE,
  computeObjectContainRect,
  sampleAlphaMask,
} from './companionAlphaMask.ts';

// 1. Portrait image inside square container -> centered horizontally with pillarbox margins
const portrait = computeObjectContainRect(400, 400, 500, 1000);
assert.equal(portrait.height, 400);
assert.equal(portrait.width, 200);
assert.equal(portrait.x, 100);
assert.equal(portrait.y, 0);

// 2. Landscape image inside tall container -> centered vertically with letterbox margins
const landscape = computeObjectContainRect(300, 600, 600, 300);
assert.equal(landscape.width, 300);
assert.equal(landscape.height, 150);
assert.equal(landscape.x, 0);
assert.equal(landscape.y, 225);

// 3. Invalid zero dimensions return empty rect
assert.deepEqual(computeObjectContainRect(0, 400, 100, 100), { x: 0, y: 0, width: 0, height: 0 });

// 4. Alpha mask sampling: opaque center, transparent corners, out-of-bounds
const mask = new Uint8Array(ALPHA_MASK_SIZE * ALPHA_MASK_SIZE);
const center = Math.floor(ALPHA_MASK_SIZE / 2);
mask[center * ALPHA_MASK_SIZE + center] = 255;

assert.equal(sampleAlphaMask(mask, 0.5, 0.5), true);
assert.equal(sampleAlphaMask(mask, 0.02, 0.02), false);
assert.equal(sampleAlphaMask(mask, 0.98, 0.98), false);
assert.equal(sampleAlphaMask(mask, -0.1, 0.5), false);
assert.equal(sampleAlphaMask(mask, 1.1, 0.5), false);

// Threshold check
mask[10 * ALPHA_MASK_SIZE + 10] = 15;
assert.equal(sampleAlphaMask(mask, 10 / ALPHA_MASK_SIZE, 10 / ALPHA_MASK_SIZE, 24), false);
assert.equal(sampleAlphaMask(mask, 10 / ALPHA_MASK_SIZE, 10 / ALPHA_MASK_SIZE, 10), true);

console.log('companionAlphaMask.check.ts OK');
