import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import { createTrayIconPngBuffer } from './trayIcon.ts';

function decodePngRgba(buf: Buffer): { width: number; height: number; rgba: Buffer } {
  assert.equal(buf.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
  const width = buf.readUInt32BE(16);
  const height = buf.readUInt32BE(20);
  const idatChunks: Buffer[] = [];
  let offset = 8;
  while (offset < buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const data = buf.subarray(offset + 8, offset + 8 + len);
    if (type === 'IDAT') idatChunks.push(data);
    offset += 12 + len;
  }
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const stride = width * 4 + 1;
  assert.equal(raw.length, stride * height);
  const rgba = Buffer.alloc(width * height * 4);
  for (let y = 0; y < height; y++) {
    raw.copy(rgba, y * width * 4, y * stride + 1, (y + 1) * stride);
  }
  return { width, height, rgba };
}

for (const size of [16, 32, 64, 256]) {
  const png = createTrayIconPngBuffer(size);
  const { width, height, rgba } = decodePngRgba(png);
  assert.equal(width, size);
  assert.equal(height, size);
  // Outer corner (0,0) must be transparent outside the rounded tile
  assert.equal(rgba[3], 0, `size=${size} corner should be transparent`);
  // Center of stem (u=56, v=32 in 64x64) must match warm phosphor #F4F0E8
  const pad = size <= 32 ? 0.045 : 0.115;
  const sx = Math.floor(size * (pad + (1 - 2 * pad) * (56 / 64)));
  const sy = Math.floor(size * (pad + (1 - 2 * pad) * (32 / 64)));
  const sOff = (sy * size + sx) * 4;
  assert.ok(rgba[sOff] > 230 && rgba[sOff + 3] === 255, `size=${size} stem pixel (${sx},${sy}) should be opaque bright`);
}

// Dock amber bar pixel around u=44.5/64, v=23/64 at 64px
{
  const { rgba } = decodePngRgba(createTrayIconPngBuffer(64));
  const ax = Math.round(64 * (0.115 + 0.77 * (44.5 / 64)));
  const ay = Math.round(64 * (0.115 + 0.77 * (23 / 64)));
  const off = (ay * 64 + ax) * 4;
  assert.ok(rgba[off] === 255 && rgba[off + 1] > 150 && rgba[off + 2] < 20, 'dock accent should be amber');
}

console.log('[trayIcon.check] PASS');
