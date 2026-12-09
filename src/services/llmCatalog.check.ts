import assert from 'node:assert/strict';
import {
  OFFLINE_MODEL_ID,
  formatModelOptionLabel,
  getModelOptionsForProvider,
  getProviderFromKey,
  inferListeningReaction,
  testApiKeyConnection,
} from './llmCatalog.ts';

// 1. Key provider classification
assert.equal(getProviderFromKey(''), 'offline');
assert.equal(getProviderFromKey('   '), 'offline');
assert.equal(getProviderFromKey('gsk_abc123'), 'groq');
assert.equal(getProviderFromKey('sk-or-v1-xyz'), 'openrouter');
assert.equal(getProviderFromKey('AIzaSyTestKey'), 'gemini');

// 2. Model catalog & labels
assert.equal(formatModelOptionLabel(OFFLINE_MODEL_ID, 'offline'), 'Simulação Offline');
assert.equal(formatModelOptionLabel('openai/gpt-oss-120b', 'groq'), 'GPT-OSS 120B');
const offlineOpts = getModelOptionsForProvider('offline');
assert.equal(offlineOpts.length, 1);
assert.equal(offlineOpts[0].id, OFFLINE_MODEL_ID);

// 3. Pre-LLM micro-reaction (<16ms visual trigger)
assert.equal(inferListeningReaction('tem uma barata aqui!').emotion, 'holding_back_tears');
assert.equal(inferListeningReaction('Nullpo').emotion, 'surprised');
assert.equal(inferListeningReaction('Ei Christina!').emotion, 'annoyed');
assert.equal(inferListeningReaction('você é muito linda').emotion, 'blushing');
assert.equal(inferListeningReaction('Como funciona a física quântica?').pose, 'crossed_arms');
assert.equal(inferListeningReaction('tudo bem por aí').emotion, 'thinking');

// 4. testApiKeyConnection caps Gemini probes to at most 3 models on 429/404
const origFetch = globalThis.fetch;
let generateCalls = 0;
globalThis.fetch = (async (input: RequestInfo | URL) => {
  const url = String(input);
  if (url.includes('/models?')) {
    return new Response(
      JSON.stringify({
        models: Array.from({ length: 10 }, (_, i) => ({
          name: `models/gemini-2.5-flash-test-${i}`,
          supportedGenerationMethods: ['generateContent'],
        })),
      }),
      { status: 200, headers: { 'Content-Type': 'application/json' } }
    );
  }
  generateCalls += 1;
  return new Response(JSON.stringify({ error: { message: 'Quota exceeded' } }), {
    status: 429,
    headers: { 'Content-Type': 'application/json' },
  });
}) as typeof fetch;

try {
  const res = await testApiKeyConnection('AIzaSyFakeTestKey123');
  assert.equal(res.ok, false);
  assert.equal(generateCalls, 3);
  assert.match(res.message, /429/);
} finally {
  globalThis.fetch = origFetch;
}

console.log('llmCatalog.check: all checks passed');
