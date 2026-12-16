/**
 * Generates build-resources/icon.ico (multi-res PNG-in-ICO: 16..256px) and
 * build-resources/icon.png (256px) using Node's built-in zlib (zero extra deps).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const OUT_DIR = path.join(REPO_ROOT, 'build-resources');

function buildCrcTable() {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
}

const CRC_TABLE = buildCrcTable();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const typeBuf = Buffer.from(type, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(data.length, 0);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([lenBuf, typeBuf, data, crcBuf]);
}

function renderAmadeusPng(size) {
  const width = size;
  const height = size;
  const stride = width * 4 + 1;
  const raw = Buffer.alloc(stride * height);

  const cx = (width - 1) / 2;
  const cy = (height - 1) / 2;
  const outerR = width * 0.475;
  const ringOuterR = width * 0.415;
  const ringInnerR = width * 0.315;
  const innerRingR = width * 0.225;
  const coreR = width * 0.135;
  const aa = Math.max(0.9, width * 0.012);

  for (let y = 0; y < height; y++) {
    const rowStart = y * stride;
    raw[rowStart] = 0;
    for (let x = 0; x < width; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const d = Math.hypot(dx, dy);
      const px = rowStart + 1 + x * 4;

      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;

      if (d <= outerR + aa) {
        // Obsidian disc base with subtle radial depth
        const radial = Math.min(1, d / outerR);
        r = Math.round(20 - radial * 8);
        g = Math.round(15 - radial * 6);
        b = Math.round(16 - radial * 6);
        a = d > outerR - aa ? Math.round(Math.max(0, Math.min(1, (outerR + aa - d) / (2 * aa))) * 255) : 255;

        // Outer metallic amber rim
        if (Math.abs(d - outerR) <= Math.max(1.0, width * 0.018)) {
          r = 180;
          g = 83;
          b = 9;
        }

        // Primary glowing amber orbital ring
        if (d >= ringInnerR && d <= ringOuterR) {
          const t = (d - ringInnerR) / Math.max(1, ringOuterR - ringInnerR);
          r = Math.round(245 + t * 10);
          g = Math.round(125 - Math.abs(t - 0.5) * 40);
          b = Math.round(24 - Math.abs(t - 0.5) * 12);
        } else if (Math.abs(d - ringOuterR) < aa * 1.1 || Math.abs(d - ringInnerR) < aa * 1.1) {
          r = 217;
          g = 119;
          b = 6;
        }

        // Fine secondary inner astrolabe ring (visible at >= 32px)
        if (width >= 32 && Math.abs(d - innerRingR) <= Math.max(0.8, width * 0.012)) {
          r = 146;
          g = 64;
          b = 14;
        }

        // Cardinal astrolabe ticks
        const tickHalf = Math.max(0.85, width * 0.022);
        const onAxis =
          (Math.abs(dx) <= tickHalf && Math.abs(dy) >= ringInnerR - width * 0.03 && Math.abs(dy) <= outerR - width * 0.025) ||
          (Math.abs(dy) <= tickHalf && Math.abs(dx) >= ringInnerR - width * 0.03 && Math.abs(dx) <= outerR - width * 0.025);
        if (onAxis) {
          r = 251;
          g = 191;
          b = 36;
        }

        // Incandescent central core
        if (d <= coreR) {
          const glow = 1 - d / Math.max(1, coreR);
          r = 255;
          g = Math.round(205 + glow * 42);
          b = Math.round(145 + glow * 70);
        } else if (d <= coreR + Math.max(1.4, width * 0.045)) {
          r = 249;
          g = 115;
          b = 22;
        }
      }

      raw[px] = r;
      raw[px + 1] = g;
      raw[px + 2] = b;
      raw[px + 3] = a;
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

function buildIcoFromPngs(entries) {
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0); // reserved
  header.writeUInt16LE(1, 2); // type 1 = ICO
  header.writeUInt16LE(entries.length, 4);

  const dirEntries = [];
  let offset = 6 + entries.length * 16;

  for (const { size, png } of entries) {
    const dir = Buffer.alloc(16);
    dir[0] = size >= 256 ? 0 : size;
    dir[1] = size >= 256 ? 0 : size;
    dir[2] = 0; // palette
    dir[3] = 0; // reserved
    dir.writeUInt16LE(1, 4); // planes
    dir.writeUInt16LE(32, 6); // bpp
    dir.writeUInt32LE(png.length, 8);
    dir.writeUInt32LE(offset, 12);
    dirEntries.push(dir);
    offset += png.length;
  }

  return Buffer.concat([header, ...dirEntries, ...entries.map((e) => e.png)]);
}

const sizes = [16, 24, 32, 48, 64, 128, 256];
const rendered = sizes.map((size) => ({ size, png: renderAmadeusPng(size) }));
const icoBuf = buildIcoFromPngs(rendered);
const png256 = rendered[rendered.length - 1].png;

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.writeFileSync(path.join(OUT_DIR, 'icon.ico'), icoBuf);
fs.writeFileSync(path.join(OUT_DIR, 'icon.png'), png256);

console.log(`[generate-app-icon] Wrote icon.ico (${icoBuf.length} bytes, ${sizes.join('/')}px) & icon.png -> build-resources/`);
