import assert from 'node:assert/strict';
import {
  filterHubItems,
  formatHubDriftReasons,
  formatHubEta,
  formatHubProgressLine,
  formatHubStageLabel,
  formatHubVramTooLowDesc,
  getHubItemBlockReason,
  getHubItemMinDiskMb,
  isHubItemLowVramWarning,
} from './modelHub.ts';
import type { ModelHubItem } from './backendService.ts';
import { PT_UI_TEXT } from '../i18n/pt.ts';
import { EN_UI_TEXT } from '../i18n/en.ts';
import { JA_UI_TEXT } from '../i18n/ja.ts';
import { ZH_UI_TEXT } from '../i18n/zh.ts';

const sampleItems: ModelHubItem[] = [
  { id: 'kokoro_onnx', tier: 'tts', size_mb: 310, languages: ['pt', 'en', 'ja'], installed: true, recommended: true },
  {
    id: 'qwen3-tts-gpu',
    tier: 'tts',
    size_mb: 9500,
    languages: ['pt', 'en', 'ja'],
    installed: false,
    recommended: false,
    requires_gpu: true,
    min_free_mb: 10240,
    min_vram_mb: 4000,
    recommended_vram_mb: 6000,
  },
  { id: 'parakeet_tdt_v3_int8', tier: 'stt', size_mb: 642, languages: ['pt', 'en'], installed: false, recommended: false },
  { id: 'moonshine_base_en_int8', tier: 'stt', size_mb: 274, languages: ['en'], installed: false, recommended: false },
  { id: 'whisper_local', tier: 'stt', size_mb: 145, languages: ['pt', 'en', 'ja', 'zh'], installed: false, recommended: true },
  { id: 'lipsync_2d', tier: 'avatar', size_mb: 7, languages: ['pt', 'en', 'ja'], installed: false, recommended: true },
  { id: 'depth_anything_v2_small', tier: 'avatar', size_mb: 26, languages: ['pt', 'en', 'ja'], installed: false, recommended: false },
  { id: 'rapidocr_ppocrv5', tier: 'vision', size_mb: 75, languages: ['pt', 'en', 'ja', 'zh'], installed: false, recommended: false },
  { id: 'camera_local_telemetry', tier: 'vision', size_mb: 95, languages: ['pt', 'en', 'ja', 'zh'], installed: false, recommended: false },
  { id: 'multilingual_e5_small', tier: 'memory', size_mb: 135, languages: ['pt', 'en', 'ja', 'zh'], installed: false, recommended: false },
];

assert.equal(filterHubItems(sampleItems, 'all').length, 10);
assert.deepEqual(filterHubItems(sampleItems, 'tts').map((i) => i.id), ['kokoro_onnx', 'qwen3-tts-gpu']);
assert.deepEqual(filterHubItems(sampleItems, 'stt').map((i) => i.id), ['parakeet_tdt_v3_int8', 'moonshine_base_en_int8', 'whisper_local']);
assert.deepEqual(filterHubItems(sampleItems, 'avatar').map((i) => i.id), ['lipsync_2d', 'depth_anything_v2_small']);
assert.deepEqual(filterHubItems(sampleItems, 'vision').map((i) => i.id), ['rapidocr_ppocrv5', 'camera_local_telemetry']);
assert.deepEqual(filterHubItems(sampleItems, 'memory').map((i) => i.id), ['multilingual_e5_small']);

// GPU & disk gating checks for qwen3-tts-gpu
const qwenItem = sampleItems[1];
assert.equal(
  getHubItemBlockReason(qwenItem, { available: false, name: null, vram_total_mb: 0, vram_free_mb: 0, driver_version: null }, 50000),
  'no_nvidia_gpu',
);
assert.equal(
  getHubItemBlockReason(qwenItem, { available: true, name: 'GTX 1650', vram_total_mb: 3500, vram_free_mb: 3000, driver_version: '560.70' }, 50000),
  'vram_too_low',
);
assert.equal(
  getHubItemBlockReason(qwenItem, { available: true, name: 'RTX 4060', vram_total_mb: 8192, vram_free_mb: 7500, driver_version: '560.70' }, 5000),
  'low_disk',
);
assert.equal(
  getHubItemBlockReason(qwenItem, { available: true, name: 'RTX 4060', vram_total_mb: 8192, vram_free_mb: 7500, driver_version: '560.70' }, 20000),
  null,
);
assert.equal(
  isHubItemLowVramWarning(qwenItem, { available: true, name: 'RTX 3050', vram_total_mb: 4096, vram_free_mb: 3800, driver_version: '560.70' }),
  true,
);
assert.equal(
  isHubItemLowVramWarning(qwenItem, { available: true, name: 'RTX 4060', vram_total_mb: 8192, vram_free_mb: 7500, driver_version: '560.70' }),
  false,
);

// Drift repair with preserved local weights lowers disk gate from 10240 MB to 6144 MB
const driftedQwen: ModelHubItem = {
  ...qwenItem,
  needs_repair: true,
  drift_reasons: ['requirements_changed', 'python_version_changed'],
  drift_details: { weights_present: true },
};
assert.equal(getHubItemMinDiskMb(driftedQwen), 6144);
assert.equal(
  getHubItemBlockReason(driftedQwen, { available: true, name: 'RTX 4060', vram_total_mb: 8192, vram_free_mb: 7500, driver_version: '560.70' }, 7000),
  null,
);
assert.equal(
  getHubItemBlockReason(driftedQwen, { available: true, name: 'RTX 4060', vram_total_mb: 8192, vram_free_mb: 7500, driver_version: '560.70' }, 5000),
  'low_disk',
);
assert.equal(
  formatHubDriftReasons(driftedQwen.drift_reasons, EN_UI_TEXT.settingsModal.modelHub.driftReasons),
  'Requirements SHA-256 changed • Sidecar Python version upgraded',
);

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

const ptDriftKeys = Object.keys(PT_UI_TEXT.settingsModal.modelHub.driftReasons).sort();
assert.deepEqual(ptDriftKeys, Object.keys(EN_UI_TEXT.settingsModal.modelHub.driftReasons).sort());
assert.deepEqual(ptDriftKeys, Object.keys(JA_UI_TEXT.settingsModal.modelHub.driftReasons).sort());

const ptItems = Object.keys(PT_UI_TEXT.settingsModal.modelHub.items).sort();
assert.deepEqual(ptItems, Object.keys(EN_UI_TEXT.settingsModal.modelHub.items).sort());
assert.deepEqual(ptItems, Object.keys(JA_UI_TEXT.settingsModal.modelHub.items).sort());
assert.ok(ptItems.includes('qwen3-tts-gpu'));
assert.ok(ptItems.includes('lipsync_2d'));
assert.ok(ptItems.includes('depth_anything_v2_small'));
assert.ok(ptItems.includes('rapidocr_ppocrv5'));
assert.ok(ptItems.includes('camera_local_telemetry'));
assert.ok(ptItems.includes('multilingual_e5_small'));

const ptCortexKeys = Object.keys(PT_UI_TEXT.settingsModal.cortexSec).sort();
assert.deepEqual(ptCortexKeys, Object.keys(EN_UI_TEXT.settingsModal.cortexSec).sort());
assert.deepEqual(ptCortexKeys, Object.keys(JA_UI_TEXT.settingsModal.cortexSec).sort());
assert.ok(ptCortexKeys.includes('cognitiveSlotLabel'));

const ptVoiceKeys = Object.keys(PT_UI_TEXT.settingsModal.voiceSec).sort();
assert.deepEqual(ptVoiceKeys, Object.keys(EN_UI_TEXT.settingsModal.voiceSec).sort());
assert.deepEqual(ptVoiceKeys, Object.keys(JA_UI_TEXT.settingsModal.voiceSec).sort());

// Verify trilingual parity for Cortex VRAM tiers and Vision i18n keys
for (const nestedKey of ['vramProfiles', 'vramProfileDescs', 'vramTierLabels', 'vramReasons'] as const) {
  const ptK = Object.keys(PT_UI_TEXT.settingsModal.cortexSec[nestedKey]).sort();
  assert.deepEqual(ptK, Object.keys(EN_UI_TEXT.settingsModal.cortexSec[nestedKey]).sort());
  assert.deepEqual(ptK, Object.keys(JA_UI_TEXT.settingsModal.cortexSec[nestedKey]).sort());
}
for (const tierKey of ['tier_6gb', 'tier_8gb', 'tier_12gb', 'tier_16gb', 'tier_24gb', 'e0', 'e1_a', 'e1_b', 'e1_c', 'e1_d'] as const) {
  assert.ok(tierKey in PT_UI_TEXT.settingsModal.cortexSec.vramProfiles);
  assert.ok(tierKey in PT_UI_TEXT.settingsModal.cortexSec.vramProfileDescs);
}
for (const labelKey of ['cpu_only', '6gb', '8gb', '12gb', '16gb', '16gb_plus', '24gb_plus'] as const) {
  assert.ok(labelKey in PT_UI_TEXT.settingsModal.cortexSec.vramTierLabels);
}
for (const reasonKey of [
  'envelope_e0_cpu_only',
  'subprofile_e1_a_talker_priority',
  'subprofile_e1_b_voice_priority',
  'subprofile_e1_c_vlm_priority',
  'subprofile_e1_d_game_safe',
] as const) {
  assert.ok(reasonKey in PT_UI_TEXT.settingsModal.cortexSec.vramReasons);
}
assert.ok('mirrorLabel' in PT_UI_TEXT.settingsModal.modelHub);
assert.ok('mirrorEnvInvalidBadge' in PT_UI_TEXT.settingsModal.modelHub);
const ptMemoryModalKeys = Object.keys(PT_UI_TEXT.memoryModal).sort();
assert.deepEqual(ptMemoryModalKeys, Object.keys(EN_UI_TEXT.memoryModal).sort());
assert.deepEqual(ptMemoryModalKeys, Object.keys(JA_UI_TEXT.memoryModal).sort());
const ptExportFmtKeys = Object.keys(PT_UI_TEXT.memoryModal.exportFormats).sort();
assert.deepEqual(ptExportFmtKeys, Object.keys(EN_UI_TEXT.memoryModal.exportFormats).sort());
assert.deepEqual(ptExportFmtKeys, Object.keys(JA_UI_TEXT.memoryModal.exportFormats).sort());
const ptVisionKeys = Object.keys(PT_UI_TEXT.vision).sort();
assert.deepEqual(ptVisionKeys, Object.keys(EN_UI_TEXT.vision).sort());
assert.deepEqual(ptVisionKeys, Object.keys(JA_UI_TEXT.vision).sort());
const ptVisionSettingsKeys = Object.keys(PT_UI_TEXT.vision.settings).sort();
assert.deepEqual(ptVisionSettingsKeys, Object.keys(EN_UI_TEXT.vision.settings).sort());
assert.deepEqual(ptVisionSettingsKeys, Object.keys(JA_UI_TEXT.vision.settings).sort());

for (const [lang, dict] of [
  ['en', EN_UI_TEXT],
  ['pt', PT_UI_TEXT],
  ['ja', JA_UI_TEXT],
  ['zh', ZH_UI_TEXT],
] as const) {
  const packName = dict.settingsModal.modelHub.items.duplex_turn_small.title;
  const rendered = formatHubVramTooLowDesc(
    dict.settingsModal.modelHub.gpuVramTooLowDesc,
    6144,
    16000,
    packName,
  );
  assert.ok(rendered.includes(packName), `${lang}: expected dynamic pack name in ${rendered}`);
  assert.ok(rendered.includes('6.0 GB'), `${lang}: expected formatted GPU VRAM in ${rendered}`);
  assert.ok(rendered.includes('15.6 GB'), `${lang}: expected formatted min VRAM in ${rendered}`);
  assert.ok(!rendered.includes('Qwen3-TTS 1.7B'), `${lang}: hardcoded Qwen3-TTS 1.7B leaked in ${rendered}`);
  assert.ok(!/\{(vram|min|name)\}/.test(rendered), `${lang}: unreplaced placeholder in ${rendered}`);
}

console.log('modelHub.check.ts OK');
