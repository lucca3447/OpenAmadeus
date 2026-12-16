import zlib from 'node:zlib';

function buildCrcTable(): Uint32Array {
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

/**
 * Generates a crisp RGBA PNG buffer for the OpenAmadeus orbital amber tray icon
 * using Node's built-in zlib (avoids Windows SVG rasterization issues & extra deps).
 */
export function createTrayIconPngBuffer(size: number = 32): Buffer {
  const width = Math.max(16, Math.min(64, Math.floor(size)));
  const height = width;
  const stride = width * 4 + 1;
  const raw = Buffer.alloc(stride * height);
  const cx = (width - 1) / 2;
  const cy = (height - 1) / 2;
  const outerR = width * 0.47;
  const ringOuterR = width * 0.41;
  const ringInnerR = width * 0.31;
  const coreR = width * 0.14;

  for (let y = 0; y < height; y++) {
    const rowStart = y * stride;
    raw[rowStart] = 0; // PNG filter type 0 (None)
    for (let x = 0; x < width; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const d = Math.hypot(dx, dy);
      const px = rowStart + 1 + x * 4;

      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;

      if (d <= outerR) {
        // Dark obsidian disc base
        r = 14;
        g = 12;
        b = 14;
        a = d > outerR - 1.1 ? Math.round(Math.max(0, Math.min(1, outerR - d + 0.5)) * 255) : 255;

        // Glowing amber orbital ring
        if (d >= ringInnerR && d <= ringOuterR) {
          r = 249;
          g = 115;
          b = 22;
          a = 255;
        } else if (Math.abs(d - ringOuterR) < 0.9 || Math.abs(d - ringInnerR) < 0.9) {
          r = 217;
          g = 119;
          b = 6;
          a = 255;
        }

        // Cardinal ticks (clockwork astrolabe motif)
        const onAxis =
          (Math.abs(dx) <= 0.9 && Math.abs(dy) >= ringInnerR - 1 && Math.abs(dy) <= outerR - 0.8) ||
          (Math.abs(dy) <= 0.9 && Math.abs(dx) >= ringInnerR - 1 && Math.abs(dx) <= outerR - 0.8);
        if (onAxis) {
          r = 251;
          g = 191;
          b = 36;
          a = 255;
        }

        // Inner incandescent core
        if (d <= coreR) {
          r = 254;
          g = 215;
          b = 170;
          a = 255;
        } else if (d <= coreR + 1.4) {
          r = 249;
          g = 115;
          b = 22;
          a = 255;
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
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const idat = zlib.deflateSync(raw, { level: 6 });

  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}
