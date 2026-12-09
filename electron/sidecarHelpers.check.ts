import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  allocateBackendPort,
  loadDesktopConfig,
  normalizeAccelerator,
  resolveDataDir,
  resolveSafeStaticPath,
  saveDesktopConfig,
} from './sidecarHelpers.ts';

// 1. resolveDataDir respects AMADEUS_DATA_DIR override
assert.equal(resolveDataDir({ AMADEUS_DATA_DIR: 'C:\\CustomAmadeus' }), 'C:\\CustomAmadeus');
assert.equal(
  resolveDataDir({ LOCALAPPDATA: 'C:\\Users\\Test\\AppData\\Local' }),
  path.join('C:\\Users\\Test\\AppData\\Local', 'OpenAmadeus')
);

// 2. load/save desktop_config.json roundtrip
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'amadeus-electron-test-'));
try {
  assert.equal(loadDesktopConfig(tmpDir).close_to_tray, false);
  saveDesktopConfig(tmpDir, {
    weights_dir: 'D:\\Weights',
    close_to_tray: true,
    global_ptt_shortcut: 'Ctrl+Shift+Space',
  });
  const loaded = loadDesktopConfig(tmpDir);
  assert.equal(loaded.weights_dir, 'D:\\Weights');
  assert.equal(loaded.close_to_tray, true);
  assert.equal(loaded.global_ptt_shortcut, 'Ctrl+Shift+Space');
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

// 3. allocateBackendPort returns a valid TCP port
const port = await allocateBackendPort(0);
assert.ok(port > 0 && port <= 65535);

// 4. normalizeAccelerator converts legacy Ctrl+ to CommandOrControl+
assert.equal(normalizeAccelerator('Ctrl+Shift+Space'), 'CommandOrControl+Shift+Space');
assert.equal(normalizeAccelerator('  '), '');

// 5. resolveSafeStaticPath blocks path traversal and resolves valid assets
const fakeDist = path.resolve(os.tmpdir(), 'amadeus-fake-dist');
assert.equal(resolveSafeStaticPath(fakeDist, '/'), path.join(fakeDist, 'index.html'));
assert.equal(resolveSafeStaticPath(fakeDist, '/vad/silero.onnx?v=1'), path.join(fakeDist, 'vad', 'silero.onnx'));
assert.equal(resolveSafeStaticPath(fakeDist, '/../../Windows/System32/cmd.exe'), null);

console.log('sidecarHelpers checks passed.');
