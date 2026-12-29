import assert from 'node:assert/strict';
import type { ChatMessage } from '../types/amadeus.ts';

// Minimal in-memory localStorage mock for Node self-checks
const store = new Map<string, string>();
(globalThis as unknown as { localStorage: Storage }).localStorage = {
  get length() {
    return store.size;
  },
  clear() {
    store.clear();
  },
  getItem(key: string) {
    return store.has(key) ? store.get(key)! : null;
  },
  key(index: number) {
    return Array.from(store.keys())[index] ?? null;
  },
  removeItem(key: string) {
    store.delete(key);
  },
  setItem(key: string, value: string) {
    store.set(key, String(value));
  },
};

const { SessionCache, formatSessionPreview } = await import('./sessionCache.ts');

const mkMsg = (id: string, content: string): ChatMessage => ({
  id,
  sender: 'user',
  content,
  timestamp: Date.now(),
});

// 1. Sessions are isolated per persona
SessionCache.setActivePersona('amadeus_kurisu');
SessionCache.saveActiveSession('sess_amadeus_1', [mkMsg('m1', 'Oi Amadeus')]);
assert.equal(SessionCache.getSessionLogs().length, 1);
assert.equal(SessionCache.getSessionLogs()[0].id, 'sess_amadeus_1');

SessionCache.setActivePersona('amadeus_real');
assert.equal(SessionCache.getSessionLogs().length, 0);
SessionCache.saveActiveSession('sess_real_1', [mkMsg('m2', 'Oi OpenAmadeus')]);
assert.equal(SessionCache.getSessionLogs().length, 1);
assert.equal(SessionCache.getSessionLogs()[0].id, 'sess_real_1');

// Switching back preserves amadeus_kurisu without leaking amadeus_real
SessionCache.setActivePersona('amadeus_kurisu');
assert.deepEqual(
  SessionCache.getSessionLogs().map((s) => s.id),
  ['sess_amadeus_1']
);

// 2. syncRemoteSessions([]) clears stale active session and logs for that persona only
const res = SessionCache.syncRemoteSessions([], 'amadeus_kurisu');
assert.equal(res.sessions.length, 0);
assert.equal(res.activeCleared, true);
assert.ok(res.freshSessionId && res.freshSessionId !== 'sess_amadeus_1');
assert.equal(SessionCache.getSessionLogs('amadeus_kurisu').length, 0);
assert.equal(SessionCache.getActiveSession('amadeus_kurisu').messages.length, 0);
// Other persona stays untouched
assert.deepEqual(
  SessionCache.getSessionLogs('amadeus_real').map((s) => s.id),
  ['sess_real_1']
);

// 3. Session preview collapses newlines and trims at word boundary instead of mid-word
assert.equal(formatSessionPreview('  Oi\n\nKurisu   tudo bem?  '), 'Oi Kurisu tudo bem?');
const longText =
  'Vamos revisar a arquitetura do palco 3D VRM e a alocacao dinamica de VRAM na placa de video local';
const preview = formatSessionPreview(longText, 72);
assert.ok(preview.endsWith('…'));
assert.ok(preview.length <= 73);
assert.equal(preview.includes('alocaca…'), false);

console.log('sessionCache.check.ts: OK');
