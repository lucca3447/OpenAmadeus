// Downloads Astral's official Windows x64 uv.exe into build/bin/uv.exe (gitignored) for zero-config Electron bundles.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const UV_URL = 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip';
const destDir = path.resolve('build', 'bin');
const destExe = path.join(destDir, 'uv.exe');

if (fs.existsSync(destExe)) {
  console.log(`[fetch-uv] already present: ${destExe}`);
  process.exit(0);
}

if (process.platform !== 'win32') {
  console.error('[fetch-uv] Windows x64 uv.exe fetch is intended for win32 builds.');
  process.exit(1);
}

fs.mkdirSync(destDir, { recursive: true });
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'amadeus-uv-'));
const zipPath = path.join(tmpDir, 'uv.zip');

try {
  console.log(`[fetch-uv] downloading ${UV_URL}...`);
  const res = await fetch(UV_URL, { redirect: 'follow' });
  if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText}`);
  fs.writeFileSync(zipPath, Buffer.from(await res.arrayBuffer()));

  const ps = spawnSync(
    'powershell',
    ['-NoProfile', '-Command', `Expand-Archive -Path '${zipPath}' -DestinationPath '${tmpDir}' -Force`],
    { stdio: 'inherit' }
  );
  if (ps.status !== 0) throw new Error(`Expand-Archive failed (exit ${ps.status})`);

  const extracted = path.join(tmpDir, 'uv.exe');
  if (!fs.existsSync(extracted)) throw new Error('uv.exe not found inside downloaded archive');
  fs.copyFileSync(extracted, destExe);
  console.log(`[fetch-uv] ready: ${destExe}`);
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
