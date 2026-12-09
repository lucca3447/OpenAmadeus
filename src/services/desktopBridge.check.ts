import assert from 'node:assert/strict';
import {
  getClickThroughState,
  getDesktopPlatform,
  getFloatingMascotMode,
  getFloatingMascotSize,
  hideDesktopWindow,
  isDesktopApp,
  listDesktopSources,
  onDesktopEvent,
  pickFolderDialog,
  resolveDesktopBackendUrl,
  selectDesktopSource,
  setClickThrough,
  setFloatingMascotMode,
  setFloatingMascotSize,
} from './desktopBridge.ts';

// 1. In Node / plain browser (no amadeusDesktop), bridge must fall back cleanly
assert.equal(isDesktopApp(), false);
assert.equal(getDesktopPlatform(), null);
assert.deepEqual(await listDesktopSources(), []);
assert.equal(await selectDesktopSource('screen:0:0'), false);
assert.equal(await resolveDesktopBackendUrl('http://localhost:8000'), 'http://localhost:8000');
assert.equal(await getFloatingMascotMode(), false);
assert.equal(await getFloatingMascotSize(), 'md');
assert.equal(await getClickThroughState(), false);
await hideDesktopWindow();
assert.equal(await setFloatingMascotMode(true), false);
assert.equal(await setClickThrough(true), false);
assert.equal(await pickFolderDialog(), null);
const noopUnsub = onDesktopEvent('amadeus://floating-mode', () => {});
noopUnsub();

// 2. When window.amadeusDesktop is present (Electron preload), bridge resolves port, commands & events
const calls: Array<{ cmd: string; args?: Record<string, unknown> }> = [];
const listeners = new Map<string, (payload: unknown) => void>();
(globalThis as unknown as { window?: unknown }).window = {
  amadeusDesktop: {
    platform: 'win32',
    invoke: async (cmd: string, args?: Record<string, unknown>) => {
      calls.push({ cmd, args });
      if (cmd === 'get_backend_port') return 18432;
      if (cmd === 'get_floating_mode') return true;
      if (cmd === 'set_floating_mode') return true;
      if (cmd === 'set_floating_size') return args?.size ?? 'md';
      if (cmd === 'list_desktop_sources') {
        return [{ id: 'screen:0:0', name: 'Entire Screen', kind: 'screen', thumbnailDataUrl: '' }];
      }
      if (cmd === 'select_desktop_source') return Boolean(args?.sourceId);
      return null;
    },
    onEvent: (eventName: string, handler: (payload: unknown) => void) => {
      listeners.set(eventName, handler);
      return () => listeners.delete(eventName);
    },
  },
};

try {
  assert.equal(isDesktopApp(), true);
  assert.equal(getDesktopPlatform(), 'win32');
  assert.equal(await resolveDesktopBackendUrl('http://localhost:8000'), 'http://127.0.0.1:18432');
  assert.equal(await getFloatingMascotMode(), true);
  assert.equal(await setFloatingMascotMode(true), true);
  assert.equal(await setFloatingMascotSize('lg'), 'lg');
  const sources = await listDesktopSources();
  assert.equal(sources.length, 1);
  assert.equal(sources[0].id, 'screen:0:0');
  assert.equal(await selectDesktopSource('screen:0:0'), true);
  assert.equal(calls.length, 6);
  assert.equal(calls[0].cmd, 'get_backend_port');
  assert.equal(calls[1].cmd, 'get_floating_mode');
  assert.equal(calls[2].cmd, 'set_floating_mode');

  let receivedFloating: boolean | null = null;
  const unsub = onDesktopEvent<boolean>('amadeus://floating-mode', (val) => {
    receivedFloating = val;
  });
  listeners.get('amadeus://floating-mode')?.(true);
  assert.equal(receivedFloating, true);
  unsub();
  assert.equal(listeners.has('amadeus://floating-mode'), false);
} finally {
  delete (globalThis as unknown as { window?: unknown }).window;
}

console.log('desktopBridge checks passed.');
