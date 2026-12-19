import assert from 'node:assert/strict';
import {
  OFFLINE_MODEL_ID,
  detectCloudKeyFormat,
  formatModelOptionLabel,
  getModelOptionsForProvider,
  getProviderFromKey,
  inferListeningReaction,
  maskApiKey,
  parseMultiApiKeys,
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

// 4. Multi-key parsing, masking & local LLM labels (v0.7.0 Wave 1)
assert.deepEqual(
  parseMultiApiKeys('gsk_111, AIzaSy222\nsk-or-333; gsk_111'),
  ['gsk_111', 'AIzaSy222', 'sk-or-333']
);
assert.equal(maskApiKey('gsk_1234567890abcd'), 'gsk_12••••abcd');
assert.equal(formatModelOptionLabel('ollama:qwen2.5:7b', 'local'), 'qwen2.5:7b (Local)');
assert.equal(formatModelOptionLabel('deepseek-chat', 'openai_compat'), 'deepseek-chat (OpenAI-Compat)');
assert.equal(detectCloudKeyFormat(''), 'empty');
assert.equal(detectCloudKeyFormat('gsk_123'), 'groq');
assert.equal(detectCloudKeyFormat('sk-or-v1-123'), 'openrouter');
assert.equal(detectCloudKeyFormat('AIzaSy123'), 'gemini');
assert.equal(detectCloudKeyFormat('AQ.Ab8RN6testKey'), 'gemini');
assert.equal(detectCloudKeyFormat('qualquer_coisa'), 'unknown');

console.log('llmCatalog.check: all checks passed');
