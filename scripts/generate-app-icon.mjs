/**
 * Generates build-resources/icon.ico (multi-res PNG-in-ICO: 16..256px) and
 * build-resources/icon.png (256px) reusing electron/trayIcon's compiled rasterizer.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import trayIconPkg from '../dist-electron/trayIcon.js';

const { createTrayIconPngBuffer } = trayIconPkg;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const OUT_DIR = path.join(REPO_ROOT, 'build-resources');

function buildIcoFromPngs(entries) {
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(entries.length, 4);

  const dirEntries = [];
  let offset = 6 + entries.length * 16;

  for (const { size, png } of entries) {
    const dir = Buffer.alloc(16);
    dir[0] = size >= 256 ? 0 : size;
    dir[1] = size >= 256 ? 0 : size;
    dir[2] = 0;
    dir[3] = 0;
    dir.writeUInt16LE(1, 4);
    dir.writeUInt16LE(32, 6);
    dir.writeUInt32LE(png.length, 8);
    dir.writeUInt32LE(offset, 12);
    dirEntries.push(dir);
    offset += png.length;
  }

  return Buffer.concat([header, ...dirEntries, ...entries.map((e) => e.png)]);
}

const sizes = [16, 24, 32, 48, 64, 128, 256];
const rendered = sizes.map((size) => ({ size, png: createTrayIconPngBuffer(size) }));
const icoBuf = buildIcoFromPngs(rendered);
const png256 = rendered[rendered.length - 1].png;

fs.mkdirSync(OUT_DIR, { recursive: true });
fs.writeFileSync(path.join(OUT_DIR, 'icon.ico'), icoBuf);
fs.writeFileSync(path.join(OUT_DIR, 'icon.png'), png256);

console.log(`[generate-app-icon] Wrote icon.ico (${icoBuf.length} bytes, ${sizes.join('/')}px) & icon.png -> build-resources/`);
