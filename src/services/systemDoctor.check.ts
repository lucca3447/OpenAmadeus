import assert from 'node:assert/strict';
import {
  formatDoctorCheckDetail,
  formatDoctorCheckLabel,
  formatMb,
  formatVoiceTierLabel,
  type DoctorLocaleStrings,
} from './systemDoctor.ts';

const sampleStrings: DoctorLocaleStrings = {
  checkIds: {
    data_storage: 'Data',
    weights_storage: 'Weights',
    gpu: 'GPU',
    offline_voice: 'Offline Voice',
    gpu_runtime: 'GPU Runtime',
  },
  codes: {
    storage_writable: '{free_mb} free',
    storage_not_writable: 'Not writable',
    storage_low_space: 'Low space ({free_mb})',
    gpu_detected: '{name} ({vram_total_mb} VRAM)',
    gpu_missing: 'No NVIDIA GPU',
    offline_voice_ready: 'Local voice ready',
    offline_voice_missing: 'No local weights',
    gpu_runtime_missing: 'GPU runtime missing',
    gpu_runtime_ready: 'GPU runtime ready',
    gpu_runtime_drift: 'GPU runtime drift ({reasons})',
  },
  voiceTiers: {
    qwen3_local: 'Qwen3 Local',
    rvc_local: 'RVC Local',
    kokoro_onnx: 'Kokoro ONNX',
    edge_cloud: 'Edge Cloud',
  },
};

assert.equal(formatMb(512), '512 MB');
assert.equal(formatMb(8192), '8.0 GB');
assert.equal(formatMb(null), '—');
assert.equal(formatMb(-5), '—');

assert.equal(formatDoctorCheckLabel('data_storage', sampleStrings), 'Data');
assert.equal(formatDoctorCheckLabel('unknown_check', sampleStrings), 'unknown_check');

assert.equal(
  formatDoctorCheckDetail(
    { id: 'gpu', status: 'ok', code: 'gpu_detected', params: { name: 'RTX 4070', vram_total_mb: 12288 }, detail: 'fallback' },
    sampleStrings,
  ),
  'RTX 4070 (12.0 GB VRAM)',
);

assert.equal(
  formatDoctorCheckDetail(
    { id: 'weights_storage', status: 'warn', code: 'storage_low_space', params: { free_mb: 512 }, detail: 'fallback' },
    sampleStrings,
  ),
  'Low space (512 MB)',
);

assert.equal(
  formatDoctorCheckDetail(
    { id: 'custom', status: 'warn', detail: 'Backend raw detail' },
    sampleStrings,
  ),
  'Backend raw detail',
);

assert.equal(
  formatDoctorCheckDetail(
    { id: 'gpu_runtime', status: 'warn', code: 'gpu_runtime_drift', params: { reasons: 'requirements_changed' }, detail: 'fallback' },
    sampleStrings,
  ),
  'GPU runtime drift (requirements_changed)',
);

assert.equal(formatVoiceTierLabel('qwen3_local', sampleStrings), 'Qwen3 Local');

console.log('systemDoctor.check.ts OK');
