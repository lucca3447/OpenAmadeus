import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  allocateBackendPort,
  isTrustedElectronPermission,
  loadDesktopConfig,
  normalizeAccelerator,
  normalizeOrigin,
  resolveDataDir,
  resolveFloatingBounds,
  resolveSafeStaticPath,
  saveDesktopConfig,
  selectDesktopCaptureSource,
  validateCompanionCommand,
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

// 6. resolveFloatingBounds anchors to bottom-right by default and clamps disconnected displays
const primaryArea = { x: 0, y: 0, width: 1920, height: 1040 };
const defBounds = resolveFloatingBounds(null, null, 'md', [primaryArea]);
assert.equal(defBounds.width, 360);
assert.equal(defBounds.height, 500);
assert.equal(defBounds.x, 1920 - 360 - 20);
assert.equal(defBounds.y, 1040 - 500 - 16);

const validSaved = resolveFloatingBounds(120, 80, 'sm', [primaryArea]);
assert.deepEqual(validSaved, { x: 120, y: 80, width: 280, height: 400 });

const offscreenSaved = resolveFloatingBounds(3200, 100, 'lg', [primaryArea]);
assert.equal(offscreenSaved.x, 1920 - 440 - 20);
assert.equal(offscreenSaved.y, 1040 - 620 - 16);

// 7. Electron permission & origin helpers allow display-capture for trusted origin only
assert.equal(normalizeOrigin('http://127.0.0.1:5173/index.html?floating=1'), 'http://127.0.0.1:5173');
assert.equal(normalizeOrigin('not-a-url'), '');
assert.equal(normalizeOrigin(null), '');
assert.equal(isTrustedElectronPermission('display-capture'), true);
assert.equal(isTrustedElectronPermission('media'), true);
assert.equal(isTrustedElectronPermission('geolocation'), false);

// 8. selectDesktopCaptureSource respects preferred ID and falls back to screen before window
const mockSources = [
  { id: 'window:10:0', name: 'Browser' },
  { id: 'screen:1:0', name: 'Screen 1' },
  { id: 'screen:2:0', name: 'Screen 2' },
];
assert.equal(selectDesktopCaptureSource(mockSources, 'window:10:0')?.id, 'window:10:0');
assert.equal(selectDesktopCaptureSource(mockSources, 'missing:id')?.id, 'screen:1:0');
assert.equal(selectDesktopCaptureSource(mockSources, null)?.id, 'screen:1:0');
assert.equal(selectDesktopCaptureSource([], null), null);

// 9. validateCompanionCommand enforces allowlist, text length and id types
assert.deepEqual(validateCompanionCommand({ type: 'toggleMic' }), { type: 'toggleMic', args: {} });
assert.deepEqual(validateCompanionCommand({ type: 'sendMessage', args: { text: '  hi  ' } }), {
  type: 'sendMessage',
  args: { text: 'hi' },
});
assert.equal(validateCompanionCommand({ type: 'sendMessage', args: { text: 'a'.repeat(4001) } }), null);
assert.equal(validateCompanionCommand({ type: 'sendMessage', args: { text: '   ' } }), null);
assert.equal(validateCompanionCommand({ type: 'evalCode', args: {} }), null);
assert.equal(validateCompanionCommand({ type: 'approveTool', args: { id: 123 } }), null);
assert.deepEqual(validateCompanionCommand({ type: 'approveTool', args: { id: 'appr-1' } }), {
  type: 'approveTool',
  args: { id: 'appr-1' },
});
assert.equal(validateCompanionCommand({ type: 'visionConsent', args: { action: 'invalid' } }), null);

console.log('sidecarHelpers checks passed.');
