// Copies Silero VAD, onnxruntime WASM, and HeadAudio AudioWorklet/model assets into public/ (served locally, gitignored)
import { cpSync, mkdirSync } from 'node:fs';

const groups = [
  {
    dest: 'public/vad',
    files: [
      'node_modules/@ricky0123/vad-web/dist/silero_vad_v5.onnx',
      'node_modules/@ricky0123/vad-web/dist/vad.worklet.bundle.min.js',
      'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
      'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs',
    ],
  },
  {
    dest: 'public/lipsync',
    files: [
      'node_modules/@met4citizen/headaudio/dist/headworklet.min.mjs',
      'node_modules/@met4citizen/headaudio/dist/model-en-mixed.bin',
    ],
  },
];

for (const group of groups) {
  mkdirSync(group.dest, { recursive: true });
  for (const f of group.files) cpSync(f, `${group.dest}/${f.split('/').pop()}`);
  console.log(`[copy-vad-assets] ${group.files.length} files -> ${group.dest}/`);
}
