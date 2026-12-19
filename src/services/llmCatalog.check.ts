import assert from 'node:assert/strict';
import {
  BUILTIN_LLM_PRESETS,
  OFFLINE_MODEL_ID,
  OPENROUTER_DEFAULT_MODEL,
  createConnectionFromPreset,
  findEnabledGroqKey,
  formatModelOptionLabel,
  getModelOptionsForProvider,
  inferListeningReaction,
  isLocalBaseUrl,
  maskApiKey,
  migrateLegacyLlmSettings,
  parseMultiApiKeys,
  suggestPresetFromKeyPrefix,
} from './llmCatalog.ts';

// 1. Non-binding UI prefix hints (never blocks unknown keys; recognizes AQ.*)
assert.equal(suggestPresetFromKeyPrefix(''), null);
assert.equal(suggestPresetFromKeyPrefix('   '), null);
assert.equal(suggestPresetFromKeyPrefix('gsk_abc123'), 'groq');
assert.equal(suggestPresetFromKeyPrefix('sk-or-v1-xyz'), 'openrouter');
assert.equal(suggestPresetFromKeyPrefix('AIzaSyTestKey'), 'gemini');
assert.equal(suggestPresetFromKeyPrefix('AQ.Ab8RN6testKey'), 'gemini');
assert.equal(suggestPresetFromKeyPrefix('tok_custom_gateway_123'), null);

// 2. Declarative presets & connection factory
assert.ok(BUILTIN_LLM_PRESETS.some((p) => p.id === 'deepseek'));
assert.ok(BUILTIN_LLM_PRESETS.some((p) => p.id === 'mistral'));
const orConn = createConnectionFromPreset('openrouter', { apiKey: 'sk-or-test' });
assert.equal(orConn.codec, 'openai');
assert.equal(orConn.model, OPENROUTER_DEFAULT_MODEL);
assert.equal(orConn.enabled, true);

const ollamaConn = createConnectionFromPreset('ollama');
assert.equal(isLocalBaseUrl(ollamaConn.baseUrl), true);
assert.equal(isLocalBaseUrl('https://api.deepseek.com/v1'), false);

// 3. Legacy settings migration (auto, local, cloud + idempotency + deduplication)
const migratedAuto = migrateLegacyLlmSettings('AQ.Ab8RN6legacyGemini', {
  allowModelFallback: true,
  allowOfflineSimulatorFallback: true,
  backupApiKeys: ['gsk_backup_1', 'sk-or-backup_2', 'AQ.Ab8RN6legacyGemini'],
  llmMode: 'auto',
  localLlmBaseUrl: 'http://127.0.0.1:11434/v1',
  localLlmModel: 'qwen2.5:7b',
});
assert.equal(migratedAuto.registryVersion, 2);
assert.equal(migratedAuto.connections?.length, 4);
assert.equal(migratedAuto.connections?.[0].presetId, 'gemini');
assert.equal(migratedAuto.connections?.[0].codec, 'gemini');
assert.equal(migratedAuto.connections?.[1].presetId, 'groq');
assert.equal(migratedAuto.connections?.[2].presetId, 'openrouter');
assert.equal(migratedAuto.connections?.[2].model, OPENROUTER_DEFAULT_MODEL);
assert.equal(migratedAuto.connections?.[3].presetId, 'ollama');
assert.equal(migratedAuto.connections?.[3].model, 'qwen2.5:7b');
// Idempotent second pass returns same object
assert.strictEqual(migrateLegacyLlmSettings('gsk_ignored', migratedAuto), migratedAuto);

// Local mode places local first; cloud mode disables migrated local without deleting it
const migratedLocal = migrateLegacyLlmSettings('gsk_cloud_1', {
  allowModelFallback: true,
  allowOfflineSimulatorFallback: true,
  llmMode: 'local',
  localLlmBaseUrl: 'http://127.0.0.1:1234/v1',
  localLlmModel: 'llama-3.2',
});
assert.equal(migratedLocal.connections?.[0].presetId, 'lmstudio');
assert.equal(migratedLocal.connections?.[1].presetId, 'groq');

const migratedCloudOnly = migrateLegacyLlmSettings('gsk_cloud_1', {
  allowModelFallback: true,
  allowOfflineSimulatorFallback: true,
  llmMode: 'cloud',
  localLlmBaseUrl: 'http://127.0.0.1:11434/v1',
});
assert.equal(migratedCloudOnly.connections?.[0].enabled, true);
assert.equal(migratedCloudOnly.connections?.[1].enabled, false);

// 4. Enabled Groq key discovery for Whisper STT
assert.equal(findEnabledGroqKey(migratedAuto.connections), 'gsk_backup_1');
const disabledGroq = (migratedAuto.connections || []).map((c) =>
  c.presetId === 'groq' ? { ...c, enabled: false } : c
);
assert.equal(findEnabledGroqKey(disabledGroq), '');

// 5. Model catalog & labels
assert.equal(formatModelOptionLabel(OFFLINE_MODEL_ID, 'offline'), 'Simulação Offline');
assert.equal(formatModelOptionLabel(OPENROUTER_DEFAULT_MODEL, 'openrouter'), 'OpenRouter Auto (Free)');
assert.equal(formatModelOptionLabel('openai/gpt-oss-120b', 'groq'), 'GPT-OSS 120B');
const offlineOpts = getModelOptionsForProvider('offline');
assert.equal(offlineOpts.length, 1);
assert.equal(offlineOpts[0].id, OFFLINE_MODEL_ID);

// 6. Pre-LLM micro-reaction (<16ms visual trigger)
assert.equal(inferListeningReaction('tem uma barata aqui!').emotion, 'holding_back_tears');
assert.equal(inferListeningReaction('Nullpo').emotion, 'surprised');
assert.equal(inferListeningReaction('Ei Christina!').emotion, 'annoyed');
assert.equal(inferListeningReaction('você é muito linda').emotion, 'blushing');
assert.equal(inferListeningReaction('Como funciona a física quântica?').pose, 'crossed_arms');
assert.equal(inferListeningReaction('tudo bem por aí').emotion, 'thinking');

// 7. Multi-key parsing, masking & local LLM labels
assert.deepEqual(
  parseMultiApiKeys('gsk_111, AIzaSy222\nsk-or-333; gsk_111'),
  ['gsk_111', 'AIzaSy222', 'sk-or-333']
);
assert.equal(maskApiKey('gsk_1234567890abcd'), 'gsk_12••••abcd');
assert.equal(formatModelOptionLabel('ollama:qwen2.5:7b', 'local'), 'qwen2.5:7b (Local)');
assert.equal(formatModelOptionLabel('deepseek-chat', 'openai_compat'), 'deepseek-chat (OpenAI-Compat)');

console.log('llmCatalog.check: all checks passed');
