/**
 * Pure WebGL2 GLSL ES 3.00 shaders and deterministic 60 FPS animation math
 * for Living 2.5D VN sprites (0 GB neural VRAM, real .depth.png + procedural base mode).
 */

export const LIVING25D_VERTEX_SHADER = `#version 300 es
precision highp float;

const vec2 POSITIONS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);

out vec2 v_uv;

void main() {
  vec2 pos = POSITIONS[gl_VertexID];
  gl_Position = vec4(pos, 0.0, 1.0);
  // Top-left (0,0) to bottom-right (1,1) matching DOM & computeObjectContainRect
  v_uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
}
`;

export const LIVING25D_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_currTex;
uniform sampler2D u_prevTex;
uniform sampler2D u_depthTex;
uniform float u_hasDepth;
uniform float u_crossfade;
uniform vec4 u_containRect; // (x, y, width, height) normalized in [0, 1]
uniform vec2 u_parallax;    // smoothed pointer offset in [-1, 1]
uniform float u_breath;     // continuous chest cycle in [-1, 1]
uniform float u_voiceAmp;   // smoothed speech amplitude in [0, 1]
uniform float u_hairSway;   // organic sway scalar in [-1, 1]
uniform float u_time;       // monotonic seconds
uniform float u_glitch;     // memoryPulse glitch intensity in [0, 1]
uniform float u_isFloating; // 1.0 for transparent desktop overlay, 0.0 for workbench

float sampleSmoothedDepth(vec2 uv) {
  vec2 texel = vec2(1.0) / vec2(max(textureSize(u_depthTex, 0), ivec2(1)));
  float c = texture(u_depthTex, uv).r;
  float n = texture(u_depthTex, clamp(uv + vec2(0.0, -texel.y * 2.0), 0.0, 1.0)).r;
  float s = texture(u_depthTex, clamp(uv + vec2(0.0,  texel.y * 2.0), 0.0, 1.0)).r;
  float e = texture(u_depthTex, clamp(uv + vec2( texel.x * 2.0, 0.0), 0.0, 1.0)).r;
  float w = texture(u_depthTex, clamp(uv + vec2(-texel.x * 2.0, 0.0), 0.0, 1.0)).r;
  return c * 0.4 + (n + s + e + w) * 0.15;
}

float proceduralPortraitDepth(vec2 uv) {
  // Smooth portrait relief dome (face/head closer, torso mid, outer edges receding)
  vec2 headDelta = (uv - vec2(0.5, 0.27)) / vec2(0.24, 0.22);
  float headDome = exp(-dot(headDelta, headDelta) * 1.15) * 0.85;
  vec2 torsoDelta = (uv - vec2(0.5, 0.62)) / vec2(0.36, 0.34);
  float torsoRidge = exp(-dot(torsoDelta, torsoDelta) * 1.05) * 0.62;
  float centerBias = (1.0 - smoothstep(0.0, 0.55, abs(uv.x - 0.5))) * 0.22;
  return clamp(max(headDome, torsoRidge) + centerBias * 0.25, 0.1, 0.95);
}

vec4 sampleBlendedSprite(vec2 uv) {
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
    return vec4(0.0);
  }
  vec4 curr = texture(u_currTex, uv);
  if (u_crossfade >= 0.999) {
    return curr;
  }
  vec4 prev = texture(u_prevTex, uv);
  return mix(prev, curr, clamp(u_crossfade, 0.0, 1.0));
}

void main() {
  if (u_containRect.z <= 0.0001 || u_containRect.w <= 0.0001) {
    outColor = vec4(0.0);
    return;
  }

  vec2 uv = (v_uv - u_containRect.xy) / u_containRect.zw;
  if (uv.x < -0.04 || uv.x > 1.04 || uv.y < -0.04 || uv.y > 1.04) {
    outColor = vec4(0.0);
    return;
  }

  // 1. Dynamic breathing (accelerated during speech) anchored at lower torso
  float upperMask = 1.0 - smoothstep(0.65, 0.98, uv.y);
  float chestMask = smoothstep(0.18, 0.52, uv.y) * upperMask;
  float breathRise = (u_breath * 0.0055 + u_voiceAmp * 0.0038) * upperMask;
  float chestExpand = (u_breath * 0.0045 + u_voiceAmp * 0.0025) * chestMask;
  uv.y += breathRise;
  uv.x = 0.5 + (uv.x - 0.5) * (1.0 - chestExpand);

  // 2. Organic hair sway on lateral/flowing hair zones while preserving central face (eyes & mouth)
  float radialX = abs(uv.x - 0.5);
  float faceProtectX = 1.0 - smoothstep(0.11, 0.21, radialX);
  float faceProtectY = smoothstep(0.10, 0.18, uv.y) * (1.0 - smoothstep(0.38, 0.48, uv.y));
  float faceMask = faceProtectX * faceProtectY;
  float hairZone = smoothstep(0.08, 0.28, radialX) * smoothstep(0.08, 0.25, uv.y) * (1.0 - smoothstep(0.74, 0.96, uv.y));
  float strandWave = sin(uv.y * 11.0 - u_time * 1.9) * 0.55 + sin(uv.y * 6.5 + u_time * 1.15) * 0.45;
  float swayOffset = (u_hairSway * 0.0048 + strandWave * 0.0018 * (0.45 + u_voiceAmp * 0.55)) * hairZone * (1.0 - faceMask);
  uv.x += swayOffset;

  // 3. 2.5D relief parallax (real .depth.png when available, procedural portrait dome otherwise)
  float depthStrength = u_hasDepth > 0.5 ? 0.017 : 0.0095;
  vec2 parallaxVec = u_parallax * depthStrength;
  vec2 sampleUv = uv;

  if (u_hasDepth > 0.5) {
    // 2-step relief refinement keeps silhouette edges crisp without tearing
    float d0 = sampleSmoothedDepth(clamp(sampleUv, 0.0, 1.0));
    vec2 uv1 = uv - parallaxVec * (d0 - 0.45);
    float d1 = sampleSmoothedDepth(clamp(uv1, 0.0, 1.0));
    float dFinal = mix(d0, d1, 0.55);
    // Do not displace background pixels (depth == 0)
    float fgDepthWeight = smoothstep(0.02, 0.09, dFinal);
    sampleUv = uv - parallaxVec * (dFinal - 0.45) * fgDepthWeight;
  } else {
    float pd = proceduralPortraitDepth(uv);
    sampleUv = uv - parallaxVec * (pd - 0.48);
  }

  // 4. Cognitive memoryPulse micro-glitch scanline offset
  if (u_glitch > 0.01) {
    float band = step(0.65, fract(sin(floor(sampleUv.y * 42.0) * 12.9898 + u_time * 37.0) * 43758.5453));
    sampleUv.x += (band * 2.0 - 1.0) * 0.012 * u_glitch;
  }

  vec4 texel = sampleBlendedSprite(sampleUv);
  if (texel.a <= 0.003) {
    outColor = vec4(0.0);
    return;
  }

  // 5. Subtle Amadeus warm-amber voice reactivity & rim highlight (keeps alpha untouched)
  vec3 rgb = texel.rgb;
  if (u_voiceAmp > 0.02 && u_isFloating < 0.5) {
    float rim = smoothstep(0.15, 0.48, radialX) * (1.0 - smoothstep(0.75, 1.0, uv.y));
    rgb += vec3(0.976, 0.451, 0.086) * (0.045 * u_voiceAmp * (0.4 + rim * 0.6));
  }
  if (u_glitch > 0.01) {
    vec4 rShift = sampleBlendedSprite(sampleUv + vec2(0.005 * u_glitch, 0.0));
    rgb.r = mix(rgb.r, rShift.r, 0.45 * u_glitch);
  }

  // Premultiplied alpha output for clean transparent compositing in Electron Floating Companion
  outColor = vec4(clamp(rgb, 0.0, 1.0) * texel.a, texel.a);
}
`;

export interface Living25dAnimState {
  timeSec: number;
  breathPhase: number;
  hairPhase: number;
  parallaxX: number;
  parallaxY: number;
  prevParallaxX: number;
  voiceAmp: number;
  hairInertia: number;
  crossfade: number;
  glitch: number;
}

export interface Living25dAnimInput {
  targetParallaxX: number;
  targetParallaxY: number;
  targetVoiceAmp: number;
  isSpeaking: boolean;
  isAgitated: boolean;
  isGlitching: boolean;
  crossfadeDurationSec: number;
}

export interface Living25dUniformValues {
  time: number;
  breath: number;
  voiceAmp: number;
  hairSway: number;
  parallaxX: number;
  parallaxY: number;
  crossfade: number;
  glitch: number;
}

export function createInitialLiving25dState(): Living25dAnimState {
  return {
    timeSec: 0,
    breathPhase: 0,
    hairPhase: 0,
    parallaxX: 0,
    parallaxY: 0,
    prevParallaxX: 0,
    voiceAmp: 0,
    hairInertia: 0,
    crossfade: 1,
    glitch: 0,
  };
}

/**
 * Advances Living 2.5D animation state by `rawDtSec` (clamped <= 0.05s for clean resume after document.hidden).
 * Uses integrated phase accumulation so speaking/agitated breathing acceleration never jumps phase.
 */
export function stepLiving25dState(
  prev: Living25dAnimState,
  input: Living25dAnimInput,
  rawDtSec: number,
): { state: Living25dAnimState; uniforms: Living25dUniformValues } {
  const dt = Math.max(0, Math.min(0.05, Number.isFinite(rawDtSec) ? rawDtSec : 0));

  const targetAmp = input.isSpeaking ? Math.max(0, Math.min(1, input.targetVoiceAmp)) : 0;
  const ampLerp = 1 - Math.exp(-dt * (targetAmp > prev.voiceAmp ? 18 : 10));
  const voiceAmp = prev.voiceAmp + (targetAmp - prev.voiceAmp) * ampLerp;

  // Breathing frequency accelerates smoothly when agitated or speaking
  const baseBreathHz = input.isAgitated ? 0.35 : 0.24;
  const breathHz = input.isSpeaking ? Math.max(baseBreathHz, 0.42 + voiceAmp * 0.12) : baseBreathHz;
  const breathPhase = (prev.breathPhase + dt * breathHz * Math.PI * 2) % (Math.PI * 2);

  // Smooth pointer parallax damping
  const pLerp = 1 - Math.exp(-dt * 9.5);
  const targetPx = Math.max(-1, Math.min(1, input.targetParallaxX));
  const targetPy = Math.max(-1, Math.min(1, input.targetParallaxY));
  const parallaxX = prev.parallaxX + (targetPx - prev.parallaxX) * pLerp;
  const parallaxY = prev.parallaxY + (targetPy - prev.parallaxY) * pLerp;

  // Organic hair sway combines slow breeze harmonics + damped horizontal inertia from parallax/speech
  const hairHz = input.isSpeaking ? 0.52 : 0.31;
  const hairPhase = (prev.hairPhase + dt * hairHz * Math.PI * 2) % (Math.PI * 2);
  const vx = dt > 1e-4 ? (parallaxX - prev.prevParallaxX) / dt : 0;
  const targetInertia = Math.max(-1, Math.min(1, -vx * 0.35));
  const hairInertia = prev.hairInertia + (targetInertia - prev.hairInertia) * (1 - Math.exp(-dt * 5.5));
  const breeze = Math.sin(hairPhase) * 0.65 + Math.sin(hairPhase * 1.63 + 1.1) * 0.35;
  const hairSway = Math.max(-1, Math.min(1, breeze * (0.55 + voiceAmp * 0.35) + hairInertia * 0.45));

  const crossfadeDur = Math.max(0.015, input.crossfadeDurationSec);
  const crossfade = prev.crossfade >= 1 ? 1 : Math.min(1, prev.crossfade + dt / crossfadeDur);

  const targetGlitch = input.isGlitching ? 1 : 0;
  const glitch = prev.glitch + (targetGlitch - prev.glitch) * (1 - Math.exp(-dt * 24));

  const timeSec = prev.timeSec + dt;
  const breath = Math.sin(breathPhase);

  const state: Living25dAnimState = {
    timeSec,
    breathPhase,
    hairPhase,
    parallaxX,
    parallaxY,
    prevParallaxX: parallaxX,
    voiceAmp,
    hairInertia,
    crossfade,
    glitch,
  };

  return {
    state,
    uniforms: {
      time: timeSec,
      breath,
      voiceAmp,
      hairSway,
      parallaxX,
      parallaxY,
      crossfade,
      glitch,
    },
  };
}
