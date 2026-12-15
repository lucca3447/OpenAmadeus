import assert from 'node:assert/strict';
import { filterHubItems, formatHubEta, formatHubProgressLine, formatHubStageLabel } from './modelHub.ts';
import type { ModelHubItem } from './backendService.ts';
import { PT_UI_TEXT } from '../i18n/pt.ts';
import { EN_UI_TEXT } from '../i18n/en.ts';
import { JA_UI_TEXT } from '../i18n/ja.ts';

const sampleItems: ModelHubItem[] = [
  { id: 'kokoro_onnx', tier: 'tts', size_mb: 310, languages: ['pt', 'en', 'ja'], installed: true, recommended: true },
  { id: 'whisper_local', tier: 'stt', size_mb: 145, languages: ['pt', 'en', 'ja'], installed: false, recommended: true },
];

assert.equal(filterHubItems(sampleItems, 'all').length, 2);
assert.deepEqual(filterHubItems(sampleItems, 'tts').map((i) => i.id), ['kokoro_onnx']);
assert.deepEqual(filterHubItems(sampleItems, 'stt').map((i) => i.id), ['whisper_local']);

assert.equal(formatHubEta(null), '');
assert.equal(formatHubEta(0), '');
assert.equal(formatHubEta(42), '42s');
assert.equal(formatHubEta(125), '2m 5s');
assert.equal(formatHubEta(120), '2m');

const stages = EN_UI_TEXT.settingsModal.modelHub.stages;
assert.equal(formatHubStageLabel('downloading', stages), 'Downloading weights');
assert.equal(formatHubStageLabel('custom_stage', stages), 'custom_stage');

const line = formatHubProgressLine(
  { stage: 'downloading', percent: 50, downloaded_mb: 155, total_mb: 310, eta_s: 12 },
  stages,
);
assert.equal(line, 'Downloading weights (50%) • 155 MB / 310 MB • ~12s');

// Verify trilingual i18n parity for modelHub keys
const ptKeys = Object.keys(PT_UI_TEXT.settingsModal.modelHub).sort();
const enKeys = Object.keys(EN_UI_TEXT.settingsModal.modelHub).sort();
const jaKeys = Object.keys(JA_UI_TEXT.settingsModal.modelHub).sort();
assert.deepEqual(ptKeys, enKeys);
assert.deepEqual(ptKeys, jaKeys);

const ptStages = Object.keys(PT_UI_TEXT.settingsModal.modelHub.stages).sort();
assert.deepEqual(ptStages, Object.keys(EN_UI_TEXT.settingsModal.modelHub.stages).sort());
assert.deepEqual(ptStages, Object.keys(JA_UI_TEXT.settingsModal.modelHub.stages).sort());

const ptItems = Object.keys(PT_UI_TEXT.settingsModal.modelHub.items).sort();
assert.deepEqual(ptItems, Object.keys(EN_UI_TEXT.settingsModal.modelHub.items).sort());
assert.deepEqual(ptItems, Object.keys(JA_UI_TEXT.settingsModal.modelHub.items).sort());

console.log('modelHub.check.ts OK');
