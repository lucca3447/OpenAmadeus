import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import { FileLogger, LogBatcher, type DesktopLogEntry } from './logger.ts';
import {
  buildSidecarEnv,
  mergeCorsOrigins,
  normalizeOrigin,
  resolveBundledUvPath,
  resolveDataDir,
  resolveLogPath,
  resolveSidecarCommand,
} from './sidecarConfig.ts';
import { createTrayIconPngBuffer } from './trayIcon.ts';

// 1. resolveDataDir priority: AMADEUS_DATA_DIR env > packaged userData > dev server/data
assert.equal(
  resolveDataDir({
    isPackaged: true,
    userDataDir: 'C:\\Users\\Test\\AppData\\Roaming\\OpenAmadeus',
    repoRoot: 'C:\\repo',
    env: { AMADEUS_DATA_DIR: 'D:\\PortableAmadeus' },
  }),
  path.resolve('D:\\PortableAmadeus'),
);

assert.equal(
  resolveDataDir({
    isPackaged: true,
    userDataDir: path.join('C:', 'Users', 'Test', 'AppData', 'Roaming', 'OpenAmadeus'),
    repoRoot: path.join('C:', 'repo'),
    env: {},
  }),
  path.join('C:', 'Users', 'Test', 'AppData', 'Roaming', 'OpenAmadeus', 'data'),
);

assert.equal(
  resolveDataDir({
    isPackaged: false,
    userDataDir: path.join('C:', 'Users', 'Test', 'AppData', 'Roaming', 'OpenAmadeus'),
    repoRoot: path.join('C:', 'repo'),
    env: {},
  }),
  path.join('C:', 'repo', 'server', 'data'),
);

// 2. resolveLogPath (explicit env + process.env default)
assert.equal(
  resolveLogPath(path.join('D:', 'Data'), {}),
  path.join('D:', 'Data', 'logs', 'app.log'),
);

const prevDataEnv = process.env.AMADEUS_DATA_DIR;
const prevLogEnv = process.env.AMADEUS_LOG_PATH;
try {
  process.env.AMADEUS_DATA_DIR = 'D:\\EnvOverrideData';
  process.env.AMADEUS_LOG_PATH = 'D:\\EnvOverrideData\\custom.log';
  assert.equal(
    resolveDataDir({ isPackaged: false, userDataDir: 'C:\\u', repoRoot: 'C:\\repo' }),
    path.resolve('D:\\EnvOverrideData'),
  );
  assert.equal(resolveLogPath('D:\\Ignored'), path.resolve('D:\\EnvOverrideData\\custom.log'));
} finally {
  if (prevDataEnv === undefined) delete process.env.AMADEUS_DATA_DIR;
  else process.env.AMADEUS_DATA_DIR = prevDataEnv;
  if (prevLogEnv === undefined) delete process.env.AMADEUS_LOG_PATH;
  else process.env.AMADEUS_LOG_PATH = prevLogEnv;
}

// 3. resolveSidecarCommand priority: AMADEUS_PYTHON > frozen packaged > .venv > rvc_env > fallback
const repoRoot = path.join('C:', 'repo');
const resourcesPath = path.join('C:', 'app', 'resources');

const explicit = resolveSidecarCommand({
  isPackaged: false,
  resourcesPath,
  repoRoot,
  platform: 'win32',
  env: { AMADEUS_PYTHON: 'C:\\custom\\python.exe' },
  existsSync: () => false,
});
assert.equal(explicit.command, 'C:\\custom\\python.exe');
assert.equal(explicit.kind, 'python');
assert.equal(explicit.args[0], path.join(repoRoot, 'server', 'run_sidecar.py'));

const bundledPy = resolveSidecarCommand({
  isPackaged: true,
  resourcesPath,
  repoRoot,
  platform: 'win32',
  env: {},
  existsSync: (p) => p.endsWith(path.join('sidecar', 'python', 'python.exe')),
});
assert.equal(bundledPy.kind, 'python');
assert.equal(bundledPy.command, path.join(resourcesPath, 'sidecar', 'python', 'python.exe'));
assert.deepEqual(bundledPy.args, [path.join(resourcesPath, 'server', 'run_sidecar.py')]);

const frozen = resolveSidecarCommand({
  isPackaged: true,
  resourcesPath,
  repoRoot,
  platform: 'win32',
  env: {},
  existsSync: (p) => p.endsWith('amadeus-server.exe'),
});
assert.equal(frozen.kind, 'frozen');
assert.equal(frozen.command, path.join(resourcesPath, 'sidecar', 'amadeus-server.exe'));
assert.deepEqual(frozen.args, []);

const legacyVenv = resolveSidecarCommand({
  isPackaged: false,
  resourcesPath,
  repoRoot,
  platform: 'win32',
  env: {},
  existsSync: (p) => p.includes('rvc_env'),
});
assert.equal(legacyVenv.kind, 'python');
assert.equal(legacyVenv.command, path.join(repoRoot, 'server', 'rvc_env', 'Scripts', 'python.exe'));

const canonicalVenv = resolveSidecarCommand({
  isPackaged: false,
  resourcesPath,
  repoRoot,
  platform: 'win32',
  env: {},
  existsSync: (p) => p.includes('.venv') || p.includes('rvc_env'),
});
assert.equal(canonicalVenv.command, path.join(repoRoot, 'server', '.venv', 'Scripts', 'python.exe'));

// 4. mergeCorsOrigins deduplication + no Tauri remnants
const merged = mergeCorsOrigins('http://localhost:5173/, http://127.0.0.1:5173', [
  'http://127.0.0.1:5174/',
  'http://localhost:5173',
]);
assert.equal(merged, 'http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174');

const sidecarEnv = buildSidecarEnv({
  baseEnv: { PATH: 'test', PYTHONPATH: 'C:\\bad', PYTHONHOME: 'C:\\badhome' },
  dataDir: 'D:\\AmadeusData',
  serverDir: 'C:\\repo\\server',
  backendPort: 8000,
  uiOrigin: 'http://127.0.0.1:5174',
});
assert.equal(sidecarEnv.AMADEUS_DESKTOP, '1');
assert.equal(sidecarEnv.AMADEUS_DATA_DIR, 'D:\\AmadeusData');
assert.equal(sidecarEnv.AMADEUS_PORT, '8000');
assert.equal(sidecarEnv.PYTHONUNBUFFERED, '1');
assert.equal(sidecarEnv.PYTHONNOUSERSITE, '1');
assert.equal(sidecarEnv.PYTHONDONTWRITEBYTECODE, '1');
assert.equal(sidecarEnv.PYTHONUTF8, '1');
assert.equal(sidecarEnv.PYTHONPATH, undefined);
assert.equal(sidecarEnv.PYTHONHOME, undefined);
assert.ok(sidecarEnv.CORS_ORIGINS?.includes('http://127.0.0.1:5174'));
assert.ok(!sidecarEnv.CORS_ORIGINS?.includes('tauri'));

// 4b. resolveBundledUvPath + AMADEUS_UV_BIN / AMADEUS_BASE_PYTHON env propagation
assert.equal(
  resolveBundledUvPath({
    isPackaged: true,
    resourcesPath,
    platform: 'win32',
    env: {},
    existsSync: (p) => p.endsWith(path.join('sidecar', 'bin', 'uv.exe')),
  }),
  path.join(resourcesPath, 'sidecar', 'bin', 'uv.exe'),
);
assert.equal(
  resolveBundledUvPath({
    isPackaged: false,
    resourcesPath,
    platform: 'win32',
    env: {},
    existsSync: () => true,
  }),
  null,
);
const gpuReadyEnv = buildSidecarEnv({
  baseEnv: { PATH: 'test' },
  dataDir: 'D:\\AmadeusData',
  serverDir: path.join(resourcesPath, 'server'),
  backendPort: 8000,
  uiOrigin: 'http://127.0.0.1:5174',
  uvBinPath: path.join(resourcesPath, 'sidecar', 'bin', 'uv.exe'),
  basePythonPath: path.join(resourcesPath, 'sidecar', 'python', 'python.exe'),
});
assert.equal(gpuReadyEnv.AMADEUS_UV_BIN, path.join(resourcesPath, 'sidecar', 'bin', 'uv.exe'));
assert.equal(gpuReadyEnv.AMADEUS_BASE_PYTHON, path.join(resourcesPath, 'sidecar', 'python', 'python.exe'));

// 5. FileLogger line-buffered streaming + rotation
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'amadeus-log-check-'));
try {
  const logFile = path.join(tmpDir, 'logs', 'app.log');
  const logger = new FileLogger({ logPath: logFile, maxBytes: 128, mirrorToConsole: false });
  logger.info('electron', 'boot line');
  const pipe = new PassThrough();
  const captured: string[] = [];
  logger.attachStream(pipe, 'sidecar:out', 'INFO', (line) => captured.push(line));
  pipe.write('chunk-a-');
  pipe.write('chunk-b\nsecond line\r\n');
  pipe.end();
  await new Promise((r) => setTimeout(r, 20));
  await logger.close();

  assert.deepEqual(captured, ['chunk-a-chunk-b', 'second line']);
  const content = fs.readFileSync(logFile, 'utf8');
  assert.ok(content.includes('[electron] [INFO] boot line'));
  assert.ok(content.includes('[sidecar:out] [INFO] chunk-a-chunk-b'));
  assert.ok(content.includes('[sidecar:out] [INFO] second line'));

  // Next open exceeds 128 bytes -> rotates to app.log.1
  const logger2 = new FileLogger({ logPath: logFile, maxBytes: 64, mirrorToConsole: false });
  logger2.info('electron', 'after rotation');
  await logger2.close();
  assert.ok(fs.existsSync(`${logFile}.1`), 'Expected rotated backup app.log.1');

  // 6. FileLogger bounded ring buffer (maxEntries) + subscriber
  const ringLog = path.join(tmpDir, 'logs', 'ring.log');
  const ringLogger = new FileLogger({ logPath: ringLog, maxEntries: 50, mirrorToConsole: false });
  const received: DesktopLogEntry[] = [];
  const unsub = ringLogger.subscribe((e) => received.push(e));
  for (let i = 1; i <= 75; i++) {
    ringLogger.info('test', `entry-${i}`);
  }
  unsub();
  ringLogger.info('test', 'entry-76');
  const entries = ringLogger.getEntries();
  assert.equal(entries.length, 50);
  assert.equal(entries[0].message, 'entry-27');
  assert.equal(entries[entries.length - 1].message, 'entry-76');
  assert.equal(received.length, 75);
  await ringLogger.close();
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

// 7. LogBatcher throttling, maxBatchSize immediate flush, and queue cap
const batches: DesktopLogEntry[][] = [];
const batcher = new LogBatcher({
  flushMs: 30,
  maxBatchSize: 3,
  maxQueueSize: 5,
  onFlush: (b) => batches.push(b),
});
const mkEntry = (id: number): DesktopLogEntry => ({
  id,
  ts: '2026-01-01T00:00:00.000Z',
  source: 'test',
  level: 'INFO',
  message: `m${id}`,
  line: `m${id}`,
});
batcher.push(mkEntry(1));
batcher.push(mkEntry(2));
assert.equal(batches.length, 0);
batcher.push(mkEntry(3));
assert.equal(batches.length, 1);
assert.equal(batches[0].length, 3);
batcher.push(mkEntry(4));
await new Promise((r) => setTimeout(r, 60));
assert.equal(batches.length, 2);
assert.deepEqual(batches[1].map((e) => e.id), [4]);
batcher.dispose();

// 8. normalizeOrigin handles trailing slashes & rejects malformed origins
assert.equal(normalizeOrigin('http://127.0.0.1:5173/'), 'http://127.0.0.1:5173');
assert.equal(normalizeOrigin('http://127.0.0.1:5173/some/path?mode=companion'), 'http://127.0.0.1:5173');
assert.equal(normalizeOrigin('not-a-url'), null);
assert.equal(normalizeOrigin(undefined), null);

// 9. Tray icon PNG buffer has valid PNG signature
const pngBuf = createTrayIconPngBuffer(32);
assert.ok(pngBuf.length > 100);
assert.deepEqual([...pngBuf.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);

console.log('sidecarConfig.check.ts: OK');
