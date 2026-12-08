import assert from 'node:assert/strict';
import {
  isTauriDesktop,
  resolveDesktopBackendUrl,
  setFloatingMascotMode,
  setClickThrough,
  pickFolderDialog,
} from './desktopBridge.ts';

// 1. In Node / plain browser (no __TAURI_INTERNALS__), bridge must fall back cleanly
assert.equal(isTauriDesktop(), false);
assert.equal(await resolveDesktopBackendUrl('http://localhost:8000'), 'http://localhost:8000');
assert.equal(await setFloatingMascotMode(true), false);
assert.equal(await setClickThrough(true), false);
assert.equal(await pickFolderDialog(), null);

// 2. When __TAURI_INTERNALS__ is present, bridge resolves dynamic sidecar port & commands
const calls: Array<{ cmd: string; args?: Record<string, unknown> }> = [];
(globalThis as unknown as { window?: unknown }).window = {
  __TAURI_INTERNALS__: {
    invoke: async (cmd: string, args?: Record<string, unknown>) => {
      calls.push({ cmd, args });
      if (cmd === 'get_backend_port') return 18432;
      if (cmd === 'set_floating_mode') return true;
      return null;
    },
  },
};

try {
  assert.equal(isTauriDesktop(), true);
  assert.equal(await resolveDesktopBackendUrl('http://localhost:8000'), 'http://127.0.0.1:18432');
  assert.equal(await setFloatingMascotMode(true), true);
  assert.equal(calls.length, 2);
  assert.equal(calls[0].cmd, 'get_backend_port');
  assert.equal(calls[1].cmd, 'set_floating_mode');
} finally {
  delete (globalThis as unknown as { window?: unknown }).window;
}

console.log('desktopBridge checks passed.');
