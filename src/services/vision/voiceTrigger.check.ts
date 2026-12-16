// Self-check: node --experimental-strip-types src/services/vision/voiceTrigger.check.ts
import assert from 'node:assert/strict';
import { detectVisualVoiceTrigger } from './voiceTrigger.ts';

assert.deepEqual(detectVisualVoiceTrigger('Kurisu, olha minha tela rapidinho'), {
  wantScreen: true,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('O que tá errado nesse código?'), {
  wantScreen: true,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('Olha pra mim, tô bonito hoje?'), {
  wantScreen: false,
  wantCamera: true,
});
assert.deepEqual(detectVisualVoiceTrigger('Look at my screen and check this error'), {
  wantScreen: true,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('Can you see me on camera?'), {
  wantScreen: false,
  wantCamera: true,
});
assert.deepEqual(detectVisualVoiceTrigger('紅莉栖、このコード見てくれる？'), {
  wantScreen: true,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('カメラ見て、これどう思う？'), {
  wantScreen: false,
  wantCamera: true,
});
assert.deepEqual(detectVisualVoiceTrigger('Me explica a teoria dos buracos negros de Kerr'), {
  wantScreen: false,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('Olha esse post no Reddit, o que achou disso?'), {
  wantScreen: true,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('Check these comments on this meme'), {
  wantScreen: true,
  wantCamera: false,
});
assert.deepEqual(detectVisualVoiceTrigger('この投稿見て、どう思う？'), {
  wantScreen: true,
  wantCamera: false,
});

console.log('voiceTrigger: all checks passed');
