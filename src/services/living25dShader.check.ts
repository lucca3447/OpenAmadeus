import assert from 'node:assert/strict';
import {
  createInitialLiving25dState,
  LIVING25D_FRAGMENT_SHADER,
  LIVING25D_VERTEX_SHADER,
  stepLiving25dState,
} from './living25dShader.ts';
import { PT_UI_TEXT } from '../i18n/pt.ts';
import { EN_UI_TEXT } from '../i18n/en.ts';
import { JA_UI_TEXT } from '../i18n/ja.ts';

// 1. GLSL ES 3.00 shader structure sanity checks
assert.ok(LIVING25D_VERTEX_SHADER.includes('#version 300 es'));
assert.ok(LIVING25D_FRAGMENT_SHADER.includes('#version 300 es'));
for (const uniform of [
  'u_currTex',
  'u_prevTex',
  'u_depthTex',
  'u_hasDepth',
  'u_crossfade',
  'u_containRect',
  'u_parallax',
  'u_breath',
  'u_voiceAmp',
  'u_hairSway',
  'u_glitch',
]) {
  assert.ok(LIVING25D_FRAGMENT_SHADER.includes(uniform), `Missing uniform ${uniform}`);
}
assert.ok(LIVING25D_FRAGMENT_SHADER.includes('proceduralPortraitDepth'));

// 2. Breathing accelerates smoothly during speech without phase jumps
const idle0 = createInitialLiving25dState();
const idleStep = stepLiving25dState(
  idle0,
  {
    targetParallaxX: 0,
    targetParallaxY: 0,
    targetVoiceAmp: 0,
    isSpeaking: false,
    isAgitated: false,
    isGlitching: false,
    crossfadeDurationSec: 0.22,
  },
  0.016,
);
const speakStep = stepLiving25dState(
  idle0,
  {
    targetParallaxX: 0,
    targetParallaxY: 0,
    targetVoiceAmp: 0.8,
    isSpeaking: true,
    isAgitated: false,
    isGlitching: false,
    crossfadeDurationSec: 0.22,
  },
  0.016,
);
assert.ok(speakStep.state.breathPhase > idleStep.state.breathPhase);
assert.ok(speakStep.uniforms.voiceAmp > 0);
assert.equal(idleStep.uniforms.voiceAmp, 0);

// 3. Clamping dt <= 0.05s protects animation continuity after document.hidden pause
const resumeStep = stepLiving25dState(
  idle0,
  {
    targetParallaxX: 0.8,
    targetParallaxY: -0.5,
    targetVoiceAmp: 0,
    isSpeaking: false,
    isAgitated: false,
    isGlitching: false,
    crossfadeDurationSec: 0.22,
  },
  12.0, // 12 seconds hidden
);
assert.ok(Math.abs(resumeStep.state.timeSec - 0.05) < 1e-6);
assert.ok(resumeStep.uniforms.parallaxX > 0 && resumeStep.uniforms.parallaxX < 0.8);

// 4. Crossfade progresses monotonically from 0 -> 1
let cfState = { ...createInitialLiving25dState(), crossfade: 0 };
for (let i = 0; i < 15; i++) {
  cfState = stepLiving25dState(
    cfState,
    {
      targetParallaxX: 0,
      targetParallaxY: 0,
      targetVoiceAmp: 0,
      isSpeaking: false,
      isAgitated: false,
      isGlitching: false,
      crossfadeDurationSec: 0.2,
    },
    0.016,
  ).state;
}
assert.equal(cfState.crossfade, 1);

// 5. Trilingual i18n parity for displaySec & spriteStudio
const ptDisplay = Object.keys(PT_UI_TEXT.settingsModal.displaySec).sort();
assert.deepEqual(ptDisplay, Object.keys(EN_UI_TEXT.settingsModal.displaySec).sort());
assert.deepEqual(ptDisplay, Object.keys(JA_UI_TEXT.settingsModal.displaySec).sort());

const ptStudio = Object.keys(PT_UI_TEXT.settingsModal.spriteStudio).sort();
assert.deepEqual(ptStudio, Object.keys(EN_UI_TEXT.settingsModal.spriteStudio).sort());
assert.deepEqual(ptStudio, Object.keys(JA_UI_TEXT.settingsModal.spriteStudio).sort());

const ptStages = Object.keys(PT_UI_TEXT.settingsModal.spriteStudio.stages).sort();
assert.deepEqual(ptStages, Object.keys(EN_UI_TEXT.settingsModal.spriteStudio.stages).sort());
assert.deepEqual(ptStages, Object.keys(JA_UI_TEXT.settingsModal.spriteStudio.stages).sort());
assert.ok(ptStages.includes('generating_depth'));

console.log('living25dShader.check.ts OK');
