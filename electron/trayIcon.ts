import zlib from 'node:zlib';

type Pt = readonly [number, number];

// 05 Wide Counter master polygons in 64x64 unit space (exact match to OpenAmadeusBrand.tsx)
const LEG_POLY: readonly Pt[] = [
  [4, 56],
  [39, 26],
  [47, 26],
  [47, 28.5714],
  [15, 56],
];

const STEM_POLY: readonly Pt[] = [
  [52, 14.8571],
  [60, 8],
  [60, 56],
  [52, 56],
  [52, 46],
  [31.6667, 46],
  [38.6667, 40],
  [52, 40],
];

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBuf, data]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function pointInPolygon(x: number, y: number, poly: readonly Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    const intersects = (yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

function signedDistanceRoundedRect(x: number, y: number, cx: number, cy: number, half: number, r: number): number {
  const qx = Math.abs(x - cx) - (half - r);
  const qy = Math.abs(y - cy) - (half - r);
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}

function isCornerTick(px: number, py: number, size: number): boolean {
  if (size < 48) return false;
  const inset = size * 0.085;
  const len = size * 0.09;
  const t = Math.max(1.2, size * 0.014);
  const left = px >= inset && px <= inset + len;
  const right = px >= size - inset - len && px <= size - inset;
  const top = py >= inset && py <= inset + len;
  const bottom = py >= size - inset - len && py <= size - inset;
  const onH = (px >= inset && px <= inset + t) || (px >= size - inset - t && px <= size - inset);
  const onV = (py >= inset && py <= inset + t) || (py >= size - inset - t && py <= size - inset);
  return ((left || right) && onV) || ((top || bottom) && onH);
}

/**
 * Generates an RGBA PNG buffer for the OpenAmadeus 05 Wide Counter CRT icon
 * using pure Node zlib and 4x4 supersampled polygon coverage (zero extra deps).
 */
export function createTrayIconPngBuffer(size: number = 32): Buffer {
  const width = Math.max(16, Math.min(512, Math.floor(size)));
  const height = width;
  const stride = width * 4 + 1;
  const raw = Buffer.alloc(stride * height);

  const center = width / 2;
  const half = width * 0.48;
  const radius = width * 0.14;
  // Tighter padding below 32px keeps the 05 Wide Counter silhouette bold in 16-24px trays
  const padRatio = width <= 32 ? 0.045 : 0.115;
  const span = width * (1 - 2 * padRatio);
  const origin = width * padRatio;
  const rimThickness = Math.max(1.0, width * 0.008);
  const sub = 4;
  const invSamples = 1 / (sub * sub);

  for (let y = 0; y < height; y++) {
    const rowStart = y * stride;
    raw[rowStart] = 0;
    for (let x = 0; x < width; x++) {
      let covBg = 0;
      let covRim = 0;
      let covMark = 0;
      let covAmber = 0;

      for (let sy = 0; sy < sub; sy++) {
        const py = y + (sy + 0.5) / sub;
        for (let sx = 0; sx < sub; sx++) {
          const px = x + (sx + 0.5) / sub;
          const sd = signedDistanceRoundedRect(px, py, center, center, half, radius);
          if (sd <= 0) {
            covBg++;
            if (width >= 32 && sd >= -rimThickness) {
              covRim++;
            }
          }

          const u = ((px - origin) / span) * 64;
          const v = ((py - origin) / span) * 64;
          if (pointInPolygon(u, v, LEG_POLY) || pointInPolygon(u, v, STEM_POLY)) {
            covMark++;
          } else if (u >= 39 && u <= 50 && v >= 21 && v <= 25) {
            covAmber++;
          } else if (isCornerTick(px, py, width)) {
            covAmber++;
          }
        }
      }

      const bgAlpha = covBg * invSamples;
      if (bgAlpha <= 0) continue;

      const rimMix = covRim * invSamples * 0.28;
      let r = 9 * (1 - rimMix) + 255 * rimMix;
      let g = 10 * (1 - rimMix) + 176 * rimMix;
      let b = 12 * (1 - rimMix) + 0 * rimMix;

      const markMix = covMark * invSamples;
      const amberMix = covAmber * invSamples;
      if (amberMix > 0) {
        r = r * (1 - amberMix) + 255 * amberMix;
        g = g * (1 - amberMix) + 176 * amberMix;
        b = b * (1 - amberMix) + 0 * amberMix;
      }
      if (markMix > 0) {
        r = r * (1 - markMix) + 244 * markMix;
        g = g * (1 - markMix) + 240 * markMix;
        b = b * (1 - markMix) + 232 * markMix;
      }

      const off = rowStart + 1 + x * 4;
      raw[off] = Math.round(r);
      raw[off + 1] = Math.round(g);
      raw[off + 2] = Math.round(b);
      raw[off + 3] = Math.round(bgAlpha * 255);
    }
  }

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([sig, pngChunk('IHDR', ihdr), pngChunk('IDAT', idat), pngChunk('IEND', Buffer.alloc(0))]);
}
