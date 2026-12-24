import assert from 'node:assert/strict';
import {
  mapBehaviorFrameToCubismParams,
  resolveLive2DBlushExpression,
  resolveLive2DExpressionForEmotion,
  resolveLive2DMotionGroup,
  resolveLive2DMotionTarget,
} from './behaviorMapper.ts';
import {
  classifyLive2DPointToTouchZone,
  hitTestLive2DRegions,
  mapHitAreaNameToTouchZone,
  SILHOUETTE_REGION_NAME,
} from './hitZones.ts';
import {
  buildLive2DSandboxHtml,
  computeSha256Hex,
  formatLive2DVariantLabel,
  generateLive2DSessionToken,
  LIVE2D_SANDBOX_CSP,
  parseSandboxMessage,
} from './protocol.ts';
import {
  applyBehaviorParamsWithMotionBlend,
  CubismExpressionPlayer,
  CubismMotionPlayer,
  evaluateCubismMotionCurve,
} from './cubismMotion.ts';
import { CubismPhysicsEvaluator } from './cubismPhysics.ts';
import {
  computeLive2DCameraTransform,
  computeSafeTextureDimensions,
  computeVisibleModelBounds,
  resolveModelRenderOrders,
  sortDrawableIndicesByRenderOrder,
} from './webgl2Renderer.ts';
import { AvatarBehaviorEngine } from '../avatarBehaviorEngine.ts';
import { createExternalMouthSpeechFrame } from '../speechToFaceDriver.ts';
import { createZeroArkitBlendshapes, type BehaviorFrame } from '../types.ts';
import type { Live2DCoreModel, Live2DHitRegion } from './types.ts';

function makeFrame(overrides: Partial<BehaviorFrame> = {}): BehaviorFrame {
  return {
    timeSec: 1.0,
    state: 'idle',
    blendshapes: createZeroArkitBlendshapes(),
    visemes: { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 },
    mouthState: 'closed',
    voiceAmp: 0,
    gaze: {
      yawDeg: 0,
      pitchDeg: 0,
      normX: 0.4,
      normY: -0.25,
      isSaccading: false,
      isAverted: false,
      aversionReason: 'none',
    },
    eyes: { blinkLeft: 0.1, blinkRight: 0.2, isBlinking: false, lidSaccade: 0 },
    head: { yawDeg: 10, pitchDeg: -5, rollDeg: 4 },
    posture: {
      breath: 0.65,
      breathHz: 0.22,
      shoulderRollDeg: 2,
      spinePitchDeg: 1.5,
      spineYawDeg: 3,
      hairSway: 0.2,
      suggestedPose: 'default',
      idleAction: null,
    },
    touchReaction: null,
    ...overrides,
  };
}

// 1. BehaviorFrame -> Cubism parameter mapping
{
  const blendshapes = createZeroArkitBlendshapes();
  blendshapes.mouthSmileLeft = 0.8;
  blendshapes.mouthSmileRight = 0.8;
  blendshapes.jawOpen = 0.9; // Must NOT double-add on top of active visemes (mandibular exclusivity)

  const frame = makeFrame({
    blendshapes,
    visemes: { aa: 0.8, ih: 0, ou: 0, ee: 0.2, oh: 0 },
    voiceAmp: 0.7,
    eyes: { blinkLeft: 0.25, blinkRight: 0.0, isBlinking: false, lidSaccade: 0 },
  });

  const params = mapBehaviorFrameToCubismParams(frame, {
    tsundereActive: true,
    lipSyncParamIds: ['ParamMouthOpenY', 'ParamCustomLip'],
  });

  assert.ok(params.ParamAngleX > 10 && params.ParamAngleX <= 30);
  assert.ok(params.ParamAngleY < 0 && params.ParamAngleY >= -30);
  assert.ok(Math.abs(params.ParamEyeLOpen - 0.75) < 1e-6);
  assert.ok(Math.abs(params.ParamEyeROpen - 1.0) < 1e-6);
  assert.ok(params.ParamMouthOpenY > 0.7 && params.ParamMouthOpenY <= 1.0);
  assert.equal(params.ParamCustomLip, params.ParamMouthOpenY);
  assert.ok(params.ParamMouthForm > 0.4);
  assert.ok(params.ParamCheek >= 0.55);
  assert.equal(params.ParamEyeBallX, 0.4);
  assert.equal(params.ParamEyeBallY, -0.25);
  assert.equal(params.ParamBreath, 0.65);

  assert.equal(resolveLive2DExpressionForEmotion('blushing', ['Smile', 'Flustered', 'Angry']), 'Flustered');
  assert.equal(resolveLive2DExpressionForEmotion('neutral', ['Smile', 'Flustered']), null);
  assert.equal(resolveLive2DMotionGroup({ kind: 'touch', zone: 'head' }, ['Idle', 'TapHead', 'TapBody']), 'TapHead');
  assert.equal(resolveLive2DMotionGroup({ kind: 'idle' }, ['Idle', 'TapBody']), 'Idle');

  // Extra vowel & mouth parameters are emitted only when exposed in availableParamIds
  assert.equal(params.ParamA, undefined);
  assert.equal(params.ParamSilence, undefined);

  const vowelBlend = createZeroArkitBlendshapes();
  vowelBlend.mouthPucker = 0.6;
  vowelBlend.tongueOut = 0.4;
  const vowelFrame = makeFrame({
    blendshapes: vowelBlend,
    visemes: { aa: 0.7, ih: 0.1, ou: 0.2, ee: 0, oh: 0 },
    voiceAmp: 0.6,
  });
  const vowelParams = mapBehaviorFrameToCubismParams(vowelFrame, {
    availableParamIds: new Set([
      'ParamA',
      'ParamI',
      'ParamU',
      'ParamE',
      'ParamO',
      'ParamSilence',
      'ParamRound',
      'ParamTongue',
    ]),
  });
  assert.ok(Math.abs(vowelParams.ParamA - 0.7 * 0.63) < 1e-6);
  assert.ok(Math.abs(vowelParams.ParamI - 0.1 * 0.63) < 1e-6);
  assert.ok(Math.abs(vowelParams.ParamU - 0.2 * 0.63) < 1e-6);
  assert.equal(vowelParams.ParamE, 0);
  assert.equal(vowelParams.ParamO, 0);
  assert.ok(Math.abs(vowelParams.ParamSilence - 0.37) < 1e-6);
  assert.ok(Math.abs(vowelParams.ParamRound - 0.6) < 1e-6);
  assert.ok(Math.abs(vowelParams.ParamTongue - 0.4) < 1e-6);

  // Silent frame drives ParamSilence to 1.0
  const silentParams = mapBehaviorFrameToCubismParams(makeFrame(), {
    availableParamIds: ['ParamSilence', 'ParamA'],
  });
  assert.equal(silentParams.ParamSilence, 1.0);
  assert.equal(silentParams.ParamA, 0);
}

// 2. HitAreas -> 7 canonical TouchZones + synchronous click-through (zero gl.readPixels)
{
  assert.equal(mapHitAreaNameToTouchZone('Head'), 'head');
  assert.equal(mapHitAreaNameToTouchZone('HairFront'), 'hair');
  assert.equal(mapHitAreaNameToTouchZone('Face'), 'face');
  assert.equal(mapHitAreaNameToTouchZone('CheekL'), 'cheek');
  assert.equal(mapHitAreaNameToTouchZone('ShoulderR'), 'shoulder');
  assert.equal(mapHitAreaNameToTouchZone('Body'), 'body');
  assert.equal(mapHitAreaNameToTouchZone('HandLeft'), 'hand');

  const regions: Live2DHitRegion[] = [
    { name: 'Body', zone: 'body', x0: 0.25, y0: 0.35, x1: 0.75, y1: 0.95 },
    { name: 'Head', zone: 'head', x0: 0.35, y0: 0.1, x1: 0.65, y1: 0.35 },
    { name: 'Cheek', zone: 'cheek', x0: 0.42, y0: 0.22, x1: 0.58, y1: 0.3 },
    { name: SILHOUETTE_REGION_NAME, zone: null, x0: 0.2, y0: 0.05, x1: 0.8, y1: 0.98 },
  ];

  // Smallest matching HitArea wins (Cheek inside Head)
  assert.equal(classifyLive2DPointToTouchZone(0.5, 0.26, regions), 'cheek');
  assert.equal(classifyLive2DPointToTouchZone(0.4, 0.15, regions), 'head');
  assert.equal(classifyLive2DPointToTouchZone(0.5, 0.6, regions), 'body');
  // Transparent margin outside silhouette returns null (click-through)
  assert.equal(classifyLive2DPointToTouchZone(0.05, 0.5, regions), null);

  // Anatomical fallback when only silhouette is present
  const silOnly: Live2DHitRegion[] = [
    { name: SILHOUETTE_REGION_NAME, zone: null, x0: 0.2, y0: 0.0, x1: 0.8, y1: 1.0 },
  ];
  assert.equal(classifyLive2DPointToTouchZone(0.5, 0.08, silOnly), 'hair');
  assert.equal(classifyLive2DPointToTouchZone(0.5, 0.18, silOnly), 'head');
  assert.equal(classifyLive2DPointToTouchZone(0.5, 0.28, silOnly), 'face');
  assert.equal(classifyLive2DPointToTouchZone(0.62, 0.31, silOnly), 'cheek');
  assert.equal(classifyLive2DPointToTouchZone(0.68, 0.42, silOnly), 'shoulder');
  assert.equal(classifyLive2DPointToTouchZone(0.74, 0.6, silOnly), 'hand');
  assert.equal(classifyLive2DPointToTouchZone(0.5, 0.6, silOnly), 'body');

  const rect = { left: 100, top: 50, width: 400, height: 600 };
  assert.equal(hitTestLive2DRegions(300, 350, rect, regions), true);
  assert.equal(hitTestLive2DRegions(110, 350, rect, regions), false);
}

// 3. Sandbox isolation protocol & SHA-256 verification
{
  const token = generateLive2DSessionToken();
  assert.equal(token.length, 32);

  const html = buildLive2DSandboxHtml('console.log("</script>");', token);
  assert.ok(html.includes(LIVE2D_SANDBOX_CSP));
  assert.ok(html.includes('<meta name="color-scheme" content="dark" />'));
  assert.ok(html.includes('color-scheme: dark;'));
  assert.ok(html.includes('background: transparent !important;'));
  assert.ok(LIVE2D_SANDBOX_CSP.includes("connect-src 'none'"));
  assert.ok(LIVE2D_SANDBOX_CSP.includes("'wasm-unsafe-eval'"));
  assert.ok(!LIVE2D_SANDBOX_CSP.includes("'unsafe-eval'"));
  assert.ok(!html.includes('console.log("</script>");'));

  const fakeWin = { id: 'iframe-win' };
  // Must reject non-null origin, wrong source, and wrong token
  assert.equal(
    parseSandboxMessage({ source: fakeWin, origin: 'http://127.0.0.1:5173', data: { type: 'sandboxBooted', sessionToken: token } }, fakeWin, token),
    null,
  );
  assert.equal(
    parseSandboxMessage({ source: { id: 'other' }, origin: 'null', data: { type: 'sandboxBooted', sessionToken: token } }, fakeWin, token),
    null,
  );
  assert.equal(
    parseSandboxMessage({ source: fakeWin, origin: 'null', data: { type: 'sandboxBooted', sessionToken: 'wrong' } }, fakeWin, token),
    null,
  );
  const okMsg = parseSandboxMessage(
    { source: fakeWin, origin: 'null', data: { type: 'sandboxBooted', sessionToken: token } },
    fakeWin,
    token,
  );
  assert.equal(okMsg?.type, 'sandboxBooted');

  // Verify `ready` preserves parameterIds and motionEntries intact
  const readyMsg = parseSandboxMessage(
    {
      source: fakeWin,
      origin: 'null',
      data: {
        type: 'ready',
        sessionToken: token,
        meta: {
          coreVersion: '5.0.0',
          runtimeKind: 'cubism_core',
          mocVersion: 5,
          parameterCount: 2,
          parameterIds: ['ParamAngleX', 'ParamA'],
          drawableCount: 1,
          partCount: 1,
          expressions: ['Flustered', 'Blush Warm'],
          motionGroups: { Posture: 4, nod: 2 },
          motionEntries: { Posture: ['Settle', 'Aside', 'Consider', 'Lean'], nod: ['nod', 'nod2'] },
          hitAreas: [],
          hasPhysics: true,
        },
        hitRegions: [],
      },
    },
    fakeWin,
    token,
  );
  assert.equal(readyMsg?.type, 'ready');
  if (readyMsg?.type === 'ready') {
    assert.deepEqual(readyMsg.meta.parameterIds, ['ParamAngleX', 'ParamA']);
    assert.deepEqual(readyMsg.meta.motionEntries?.Posture, ['Settle', 'Aside', 'Consider', 'Lean']);
  }

  const errWithStack = parseSandboxMessage(
    {
      source: fakeWin,
      origin: 'null',
      data: { type: 'error', sessionToken: token, message: 'boom', stack: 'Error: boom\n at line 1' },
    },
    fakeWin,
    token,
  );
  assert.equal(errWithStack?.type, 'error');
  if (errWithStack?.type === 'error') {
    assert.equal(errWithStack.message, 'boom');
    assert.equal(errWithStack.stack, 'Error: boom\n at line 1');
  }

  const errNoStack = parseSandboxMessage(
    {
      source: fakeWin,
      origin: 'null',
      data: { type: 'error', sessionToken: token, message: 'plain error' },
    },
    fakeWin,
    token,
  );
  assert.equal(errNoStack?.type, 'error');
  if (errNoStack?.type === 'error') {
    assert.equal(errNoStack.stack, undefined);
  }

  const sha = await computeSha256Hex(new TextEncoder().encode('abc').buffer);
  assert.equal(sha, 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
}

// 4. Clean-room motion curve, expression & physics smoke tests
{
  // Linear: (0,0) -> (1, 10)
  assert.ok(Math.abs(evaluateCubismMotionCurve([0, 0, 0, 1, 10], 0.5) - 5) < 1e-6);
  // Stepped: (0, 2) -> (1, 8) stays 2 before t=1
  assert.equal(evaluateCubismMotionCurve([0, 2, 2, 1, 8], 0.5), 2);
  // InverseStepped: (0, 2) -> (1, 8) jumps to 8 at t=0.5
  assert.equal(evaluateCubismMotionCurve([0, 2, 3, 1, 8], 0.5), 8);
  // Bezier midpoint
  const bez = evaluateCubismMotionCurve([0, 0, 1, 0.3, 0, 0.7, 1, 1, 1], 0.5);
  assert.ok(Math.abs(bez - 0.5) < 1e-6);

  const mockModel = {
    parameters: {
      count: 2,
      ids: ['ParamAngleX', 'ParamHairFront'],
      minimumValues: new Float32Array([-30, -1]),
      maximumValues: new Float32Array([30, 1]),
      defaultValues: new Float32Array([0, 0]),
      values: new Float32Array([15, 0]),
    },
    parts: { count: 0, ids: [], opacities: new Float32Array(0) },
    drawables: {} as Live2DCoreModel['drawables'],
    canvasinfo: { CanvasWidth: 2000, CanvasHeight: 2000, PixelsPerUnit: 1000, CanvasOriginX: 1000, CanvasOriginY: 1000 },
    update() {},
    release() {},
  } as Live2DCoreModel;

  const paramMap = new Map([
    ['ParamAngleX', 0],
    ['ParamHairFront', 1],
  ]);

  const expr = new CubismExpressionPlayer([
    {
      name: 'TestExpr',
      jsonText: JSON.stringify({
        FadeInTime: 0.1,
        Parameters: [{ Id: 'ParamHairFront', Value: 0.5, Blend: 'Add' }],
      }),
    },
  ]);
  expr.setExpression('TestExpr');
  expr.apply(mockModel, paramMap, 0.05);
  assert.ok(mockModel.parameters.values[1] > 0.2);

  const phys = new CubismPhysicsEvaluator(
    JSON.stringify({
      Version: 3,
      Meta: { EffectiveForces: { Gravity: { X: 0, Y: -1 }, Wind: { X: 0, Y: 0 } } },
      PhysicsSettings: [
        {
          Id: 'PhysicsSetting1',
          Input: [{ Source: { Target: 'Parameter', Id: 'ParamAngleX' }, Weight: 100, Type: 'X', Reflect: false }],
          Output: [{ Destination: { Target: 'Parameter', Id: 'ParamHairFront' }, VertexIndex: 1, Scale: 1, Weight: 100, Type: 'Angle', Reflect: false }],
          Vertices: [
            { Position: { X: 0, Y: 0 }, Mobility: 1, Delay: 1, Acceleration: 1, Radius: 0 },
            { Position: { X: 0, Y: 10 }, Mobility: 0.9, Delay: 0.8, Acceleration: 1.2, Radius: 10 },
          ],
          Normalization: {
            Position: { Minimum: -10, Default: 0, Maximum: 10 },
            Angle: { Minimum: -10, Default: 0, Maximum: 10 },
          },
        },
      ],
    }),
    paramMap,
  );
  phys.evaluate(mockModel, 1 / 60);
  assert.ok(Number.isFinite(mockModel.parameters.values[1]));
}

// 5. Cubism Core 5-r.5 (Core 6.0.1 / ABI 6) vs Core 4/5 (ABI 5) renderOrders regression
{
  // ABI 6 (CubismSdkForWeb-5-r.5): drawables.renderOrders is undefined, top-level model.renderOrders has drawableCount + offscreenCount
  const abi6Orders = new Int32Array([2, 0, 1, 99]);
  const abi6Model = {
    drawables: {
      count: 3,
      drawOrders: new Int32Array([500, 500, 500]),
    },
    renderOrders: abi6Orders,
    getRenderOrders: () => abi6Orders,
  } as unknown as Live2DCoreModel;

  const resolved6 = resolveModelRenderOrders(abi6Model);
  assert.equal(resolved6, abi6Orders);
  assert.deepEqual(sortDrawableIndicesByRenderOrder([0, 1, 2], resolved6), [1, 2, 0]);

  // ABI 5 (Cubism Core 4.x / 5.0-5.2): drawables.renderOrders is populated
  const abi5Orders = new Int32Array([1, 2, 0]);
  const abi5Model = {
    drawables: {
      count: 3,
      renderOrders: abi5Orders,
      drawOrders: new Int32Array([500, 500, 500]),
    },
  } as unknown as Live2DCoreModel;
  assert.equal(resolveModelRenderOrders(abi5Model), abi5Orders);
  assert.deepEqual(sortDrawableIndicesByRenderOrder([0, 1, 2], resolveModelRenderOrders(abi5Model)), [2, 0, 1]);

  // Fallback to drawOrders when neither renderOrders exists, and safe no-op when null
  const fallbackModel = {
    drawables: {
      count: 3,
      drawOrders: new Int32Array([300, 100, 200]),
    },
  } as unknown as Live2DCoreModel;
  assert.deepEqual(sortDrawableIndicesByRenderOrder([0, 1, 2], resolveModelRenderOrders(fallbackModel)), [1, 2, 0]);
  assert.deepEqual(sortDrawableIndicesByRenderOrder([0, 1, 2], null), [0, 1, 2]);
}

// 6. Kurisu-08-Undertone layered expressions, blush overlays, and canonical motion mapping
{
  const kurisuExprs = [
    'Skeptical',
    'Pout',
    'Concern',
    'Smirk',
    'Flustered',
    'Pleased',
    'Surprise',
    'Laugh',
    'Listening',
    'Really?',
    'Enough.',
    'Quiet relief',
    'Blush Clear',
    'Blush Soft',
    'Blush Warm',
  ];

  // Must NEVER match `Blush Clear` for blushing; must pick `Flustered` on base layer + `Blush Warm` on blush layer
  assert.equal(resolveLive2DExpressionForEmotion('blushing', kurisuExprs), 'Flustered');
  assert.equal(resolveLive2DExpressionForEmotion('tsundere', kurisuExprs), 'Pout');
  assert.equal(resolveLive2DExpressionForEmotion('stern', kurisuExprs), 'Enough.');
  assert.equal(resolveLive2DExpressionForEmotion('disdain', kurisuExprs), 'Really?');
  assert.equal(resolveLive2DExpressionForEmotion('eyes_closed', kurisuExprs), 'Quiet relief');
  assert.equal(resolveLive2DExpressionForEmotion('neutral', kurisuExprs), null);
  assert.equal(resolveLive2DExpressionForEmotion('neutral', kurisuExprs, { isListening: true }), 'Listening');

  // Independent blush overlay resolver
  assert.equal(resolveLive2DBlushExpression({ tsundereActive: false, rapport: 0.4, emotion: 'neutral' }, kurisuExprs), 'Blush Clear');
  assert.equal(resolveLive2DBlushExpression({ tsundereActive: true, rapport: 0.4, emotion: 'neutral' }, kurisuExprs), 'Blush Soft');
  assert.equal(resolveLive2DBlushExpression({ tsundereActive: true, rapport: 0.7, emotion: 'puzzled' }, kurisuExprs), 'Blush Warm');
  assert.equal(resolveLive2DBlushExpression({ tsundereActive: false, rapport: 0.4, emotion: 'blushing' }, kurisuExprs), 'Blush Warm');
  // Generic models without tiered blush overlays return null
  assert.equal(resolveLive2DBlushExpression({ tsundereActive: true, rapport: 0.9, emotion: 'blushing' }, ['Smile', 'Blush']), null);

  // Layered CubismExpressionPlayer stacks base + blush independently
  const layerModel = {
    parameters: {
      count: 2,
      ids: ['ParamMouthForm', 'ParamBlush'],
      minimumValues: new Float32Array([-1, 0]),
      maximumValues: new Float32Array([1, 1]),
      defaultValues: new Float32Array([0, 0]),
      values: new Float32Array([0, 0]),
    },
    parts: { count: 0, ids: [], opacities: new Float32Array(0) },
    drawables: {} as Live2DCoreModel['drawables'],
    canvasinfo: { CanvasWidth: 2000, CanvasHeight: 2000, PixelsPerUnit: 1000, CanvasOriginX: 1000, CanvasOriginY: 1000 },
    update() {},
  } as Live2DCoreModel;
  const layerMap = new Map([
    ['ParamMouthForm', 0],
    ['ParamBlush', 1],
  ]);
  const layeredPlayer = new CubismExpressionPlayer([
    {
      name: 'Pout',
      jsonText: JSON.stringify({ FadeInTime: 0.05, Parameters: [{ Id: 'ParamMouthForm', Value: -1, Blend: 'Overwrite' }] }),
    },
    {
      name: 'Blush Warm',
      jsonText: JSON.stringify({ FadeInTime: 0.05, Parameters: [{ Id: 'ParamBlush', Value: 0.71, Blend: 'Overwrite' }] }),
    },
  ]);
  layeredPlayer.setExpression('Pout', 'base');
  layeredPlayer.setExpression('Blush Warm', 'blush');
  layeredPlayer.apply(layerModel, layerMap, 0.05);
  assert.ok(Math.abs(layerModel.parameters.values[0] - -1) < 1e-5);
  assert.ok(Math.abs(layerModel.parameters.values[1] - 0.71) < 1e-5);

  // Canonical motion mapping for Kurisu-08-Undertone (Posture[0..3] + gestures + reactions)
  const kurisuGroups = [
    'Breathe',
    'Posture',
    'hello',
    'nod',
    'tilt',
    'shake',
    'startle',
    'wink',
    'giggle',
    'shy',
    'sigh',
    'Brighten',
    'Flustered',
    'Pleased',
    'Listening',
    'Really',
    'Enough',
    'There',
  ];
  const kurisuEntries = {
    Posture: ['Settle', 'Aside', 'Consider', 'Lean'],
    nod: ['nod', 'nod2'],
  };
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'posture', posture: 'Settle' }, kurisuGroups, kurisuEntries), { group: 'Posture', index: 0 });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'posture', posture: 'Aside' }, kurisuGroups, kurisuEntries), { group: 'Posture', index: 1 });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'posture', posture: 'Consider' }, kurisuGroups, kurisuEntries), { group: 'Posture', index: 2 });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'posture', posture: 'Lean' }, kurisuGroups, kurisuEntries), { group: 'Posture', index: 3 });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'pose', pose: 'crossed_arms' }, kurisuGroups, kurisuEntries), { group: 'Posture', index: 2 });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'gesture', gesture: 'nod' }, kurisuGroups, kurisuEntries), { group: 'nod' });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'reaction', reaction: "I'm listening" }, kurisuGroups, kurisuEntries), { group: 'Listening' });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'reaction', reaction: 'Really?' }, kurisuGroups, kurisuEntries), { group: 'Really' });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'reaction', reaction: 'Enough.' }, kurisuGroups, kurisuEntries), { group: 'Enough' });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'reaction', reaction: 'There you are' }, kurisuGroups, kurisuEntries), { group: 'There' });
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'idle' }, kurisuGroups, kurisuEntries), { group: 'Breathe' });
  // Generic fallback on a classic model without Kurisu-08 names
  assert.deepEqual(resolveLive2DMotionTarget({ kind: 'touch', zone: 'head', tier: 'tsundere' }, ['Idle', 'TapHead', 'TapBody']), { group: 'TapHead' });
}

// 7. Motion-aware additive blending & deterministic index selection in CubismMotionPlayer
{
  const blendModel = {
    parameters: {
      count: 4,
      ids: ['ParamAngleY', 'ParamMouthOpenY', 'ParamA', 'ParamBreath'],
      minimumValues: new Float32Array([-30, 0, 0, 0]),
      maximumValues: new Float32Array([30, 1, 1, 1]),
      defaultValues: new Float32Array([0, 0, 0, 0]),
      values: new Float32Array([0, 0, 0, 0]),
    },
    parts: { count: 0, ids: [], opacities: new Float32Array(0) },
    drawables: {} as Live2DCoreModel['drawables'],
    canvasinfo: { CanvasWidth: 2000, CanvasHeight: 2000, PixelsPerUnit: 1000, CanvasOriginX: 1000, CanvasOriginY: 1000 },
    update() {},
  } as Live2DCoreModel;
  const blendMap = new Map([
    ['ParamAngleY', 0],
    ['ParamMouthOpenY', 1],
    ['ParamA', 2],
    ['ParamBreath', 3],
  ]);
  const makeMotion = (angleVal: number) =>
    JSON.stringify({
      Meta: { Duration: 2.0, FadeInTime: 0.05, FadeOutTime: 0.05, Loop: false },
      Curves: [
        { Target: 'Parameter', Id: 'ParamAngleY', Segments: [0, angleVal, 0, 2, angleVal] },
        { Target: 'Parameter', Id: 'ParamMouthOpenY', Segments: [0, 0.1, 0, 2, 0.1] },
        { Target: 'Parameter', Id: 'ParamA', Segments: [0, 0.05, 0, 2, 0.05] },
        { Target: 'Parameter', Id: 'ParamBreath', Segments: [0, 0.2, 0, 2, 0.2] },
      ],
    });

  const motionPlayer = new CubismMotionPlayer([
    { group: 'Posture', index: 0, name: 'Settle', jsonText: makeMotion(-2) },
    { group: 'Posture', index: 1, name: 'Aside', jsonText: makeMotion(4) },
    { group: 'Posture', index: 2, name: 'Consider', jsonText: makeMotion(-12) },
    { group: 'Posture', index: 3, name: 'Lean', jsonText: makeMotion(8) },
  ]);

  // Explicit index selects Posture[2] (Consider) deterministically
  assert.equal(motionPlayer.play('Posture', 2, false), true);
  assert.deepEqual(motionPlayer.activeMotionInfo, { group: 'Posture', index: 2, name: 'Consider' });
  assert.deepEqual(motionPlayer.entrySummary.Posture, ['Settle', 'Aside', 'Consider', 'Lean']);

  const weights = motionPlayer.apply(blendModel, blendMap, new Map(), 0.05);
  assert.equal(weights.get(0), 1);

  applyBehaviorParamsWithMotionBlend(
    blendModel,
    blendMap,
    { ParamAngleY: 4, ParamMouthOpenY: 0.85, ParamA: 0.55, ParamBreath: 0.72 },
    weights,
  );
  // Motion (-12) is preserved + 25% attenuated behavior delta (+4 * 0.25 = +1) => -11
  assert.ok(Math.abs(blendModel.parameters.values[0] - -11) < 1e-5);
  // Mouth, vowel, and breath channels remain 100% free
  assert.ok(Math.abs(blendModel.parameters.values[1] - 0.85) < 1e-5);
  assert.ok(Math.abs(blendModel.parameters.values[2] - 0.55) < 1e-5);
  assert.ok(Math.abs(blendModel.parameters.values[3] - 0.72) < 1e-5);
}

// 8. Safe 8K texture downscale calculation
{
  assert.deepEqual(computeSafeTextureDimensions(8192, 8192, 16384), { width: 8192, height: 8192, scaled: false });
  assert.deepEqual(computeSafeTextureDimensions(8192, 8192, 8192), { width: 8192, height: 8192, scaled: false });
  assert.deepEqual(computeSafeTextureDimensions(8192, 8192, 4096), { width: 4096, height: 4096, scaled: true });
  assert.deepEqual(computeSafeTextureDimensions(8192, 4096, 4096), { width: 4096, height: 2048, scaled: true });
}

// 9. Physics Meta.Fps (30 Hz) rate-invariance across 30/60/120 Hz & resting gravity stability
{
  const physJson = JSON.stringify({
    Version: 3,
    Meta: { Fps: 30, EffectiveForces: { Gravity: { X: 0, Y: -1 }, Wind: { X: 0, Y: 0 } } },
    PhysicsSettings: [
      {
        Id: 'PhysicsSetting1',
        Input: [{ Source: { Target: 'Parameter', Id: 'ParamAngleX' }, Weight: 100, Type: 'X', Reflect: false }],
        Output: [{ Destination: { Target: 'Parameter', Id: 'ParamHairFront' }, VertexIndex: 1, Scale: 1.29, Weight: 100, Type: 'Angle', Reflect: false }],
        Vertices: [
          { Position: { X: 0, Y: 0 }, Mobility: 1, Delay: 1, Acceleration: 1, Radius: 0 },
          { Position: { X: 0, Y: 6.5 }, Mobility: 0.9, Delay: 0.8, Acceleration: 1.2, Radius: 6.5 },
        ],
        Normalization: {
          Position: { Minimum: -10, Default: 0, Maximum: 10 },
          Angle: { Minimum: -10, Default: 0, Maximum: 10 },
        },
      },
    ],
  });

  const makePhysModel = (angleX: number) =>
    ({
      parameters: {
        count: 2,
        ids: ['ParamAngleX', 'ParamHairFront'],
        minimumValues: new Float32Array([-30, -1]),
        maximumValues: new Float32Array([30, 1]),
        defaultValues: new Float32Array([0, 0]),
        values: new Float32Array([angleX, 0]),
      },
      parts: { count: 0, ids: [], opacities: new Float32Array(0) },
      drawables: {} as Live2DCoreModel['drawables'],
      canvasinfo: { CanvasWidth: 2000, CanvasHeight: 2000, PixelsPerUnit: 1000, CanvasOriginX: 1000, CanvasOriginY: 1000 },
      update() {},
    }) as Live2DCoreModel;

  const pMap = new Map([
    ['ParamAngleX', 0],
    ['ParamHairFront', 1],
  ]);

  // Resting model at neutral AngleX=0 must have zero sideways gravity drift
  const restModel = makePhysModel(0);
  const restPhys = new CubismPhysicsEvaluator(physJson, pMap);
  assert.equal(restPhys.targetFps, 30);
  for (let i = 0; i < 30; i++) {
    restModel.parameters.values[1] = 0;
    restPhys.evaluate(restModel, 1 / 30);
  }
  assert.ok(Math.abs(restModel.parameters.values[1]) < 1e-5);

  // Rate-invariance: 10 steps at 30 Hz === 20 steps at 60 Hz === 40 steps at 120 Hz
  const runAtFps = (fps: number, steps: number): number => {
    const m = makePhysModel(18);
    const p = new CubismPhysicsEvaluator(physJson, pMap);
    for (let i = 0; i < steps; i++) {
      m.parameters.values[1] = 0;
      p.evaluate(m, 1 / fps);
    }
    return m.parameters.values[1];
  };
  const out30 = runAtFps(30, 10);
  const out60 = runAtFps(60, 20);
  const out120 = runAtFps(120, 40);
  assert.ok(Math.abs(out30) > 0.01);
  assert.ok(Math.abs(out30 - out60) < 1e-5, `30Hz (${out30}) vs 60Hz (${out60}) diverged`);
  assert.ok(Math.abs(out30 - out120) < 1e-5, `30Hz (${out30}) vs 120Hz (${out120}) diverged`);
}

// 9. Compact Live2D variant label formatting with safe empty-remainder fallback
{
  const undertone = ['Kurisu-08-Undertone-Open', 'Kurisu-08-Undertone-Classic', 'Kurisu-08-Undertone-Buttoned'];
  assert.equal(formatLive2DVariantLabel(undertone[0], undertone), 'Open');
  assert.equal(formatLive2DVariantLabel(undertone[1], undertone), 'Classic');
  assert.equal(formatLive2DVariantLabel(undertone[2], undertone), 'Buttoned');

  // Safe fallback when common prefix equals the entry name (empty remainder)
  const baseAndExt = ['Kurisu-08', 'Kurisu-08-Open'];
  assert.equal(formatLive2DVariantLabel('Kurisu-08', baseAndExt), 'Kurisu-08');
  assert.equal(formatLive2DVariantLabel('Kurisu-08-Open', baseAndExt), 'Open');

  // Identical names and non-word-bounded shared prefixes never chop words or return empty
  assert.equal(formatLive2DVariantLabel('Same', ['Same', 'Same']), 'Same');
  assert.equal(formatLive2DVariantLabel('Open', ['Open', 'Option']), 'Open');
  assert.equal(formatLive2DVariantLabel('   ', ['a', 'b']), 'Default');
}

// 10. Floating Companion external mouthState drives Live2D ParamMouthOpenY & vowel params
{
  const engine = new AvatarBehaviorEngine({ seed: 42 });
  const avail = new Set(['ParamMouthOpenY', 'ParamA', 'ParamO', 'ParamSilence']);
  const sample = (mouth: 'closed' | 'half' | 'open', amp: number, t: number) => {
    const speechFrame = createExternalMouthSpeechFrame(mouth, amp, t);
    const frame = engine.step(
      {
        affect: null,
        emotion: 'neutral',
        pose: 'default',
        isSpeaking: true,
        isListening: false,
        isProcessing: false,
        pointerX: 0,
        pointerY: 0,
        speechFrame,
      },
      1 / 60,
    );
    return mapBehaviorFrameToCubismParams(frame, { availableParamIds: avail });
  };

  const openParams = sample('open', 0.85, 0.1);
  const halfParams = sample('half', 0.44, 0.2);
  const closedParams = sample('closed', 0, 0.3);

  assert.ok(openParams.ParamMouthOpenY > 0.5, `open mouth should open widely, got ${openParams.ParamMouthOpenY}`);
  assert.ok(
    halfParams.ParamMouthOpenY > 0.1 && halfParams.ParamMouthOpenY < openParams.ParamMouthOpenY,
    `half mouth should sit between closed and open, got ${halfParams.ParamMouthOpenY}`,
  );
  assert.equal(closedParams.ParamMouthOpenY, 0, 'closed external mouth should reset ParamMouthOpenY to 0');
  assert.ok(openParams.ParamA > 0.2, `open mouth should drive ParamA, got ${openParams.ParamA}`);
}

// 14. CLOSEUP framing discards transparent .moc3 canvas padding, preserves hair headroom (6-10%), and centers horizontally
{
  const DYN_VISIBLE = 1 << 0;
  // Simulate a tall 4.0-unit canvas where the actual character only occupies Y in [-1.2, +0.4] and X is shifted to +0.25
  const mockModel = {
    canvasinfo: { CanvasWidth: 4000, CanvasHeight: 4000, PixelsPerUnit: 1000 },
    drawables: {
      count: 4,
      ids: ['ArtMesh_Body', 'ArtMesh_Face', 'ArtMesh_HairTop', 'HitAreaHead'],
      dynamicFlags: new Uint8Array([DYN_VISIBLE, DYN_VISIBLE, DYN_VISIBLE, 0]),
      opacities: new Float32Array([1, 1, 1, 0]),
      vertexCounts: new Int32Array([4, 4, 4, 4]),
      vertexPositions: [
        // Body: X in [-0.15, 0.65], Y in [-1.2, 0.05]
        new Float32Array([-0.15, -1.2, 0.65, -1.2, 0.65, 0.05, -0.15, 0.05]),
        // Face: X in [0.05, 0.45], Y in [0.02, 0.30]
        new Float32Array([0.05, 0.02, 0.45, 0.02, 0.45, 0.30, 0.05, 0.30]),
        // HairTop extends above Face HitArea up to Y = 0.40
        new Float32Array([0.0, 0.22, 0.50, 0.22, 0.50, 0.40, 0.0, 0.40]),
        // HitAreaHead covers only face (0.02..0.28)
        new Float32Array([0.08, 0.02, 0.42, 0.02, 0.42, 0.28, 0.08, 0.28]),
      ],
    },
  } as unknown as Live2DCoreModel;

  const bounds = computeVisibleModelBounds(mockModel, [{ name: 'Head', drawableIndex: 3 }]);
  assert.ok(bounds !== null, 'should compute visible bounds');
  assert.ok(Math.abs(bounds.visible.maxY - 0.40) < 1e-4, 'visible maxY should track hair peak');
  assert.ok(Math.abs(bounds.visible.minY - -1.2) < 1e-4, 'visible minY should track feet');
  assert.ok(bounds.head !== null && Math.abs(bounds.head.maxY - 0.40) < 1e-4, 'head maxY should include hair peak above HitAreaHead');

  const xf = computeLive2DCameraTransform(bounds, 'closeup', 800, 900, false);
  const topHairNdc = 0.40 * xf.scaleY + xf.offsetY;
  const headroomFrac = (1 - topHairNdc) * 0.5;
  assert.ok(
    headroomFrac >= 0.06 && headroomFrac <= 0.10,
    `CLOSEUP headroom above hair should be 6-10%, got ${(headroomFrac * 100).toFixed(1)}% (ndc=${topHairNdc.toFixed(3)})`,
  );
  const centerXNdc = 0.25 * xf.scaleX + xf.offsetX;
  assert.ok(Math.abs(centerXNdc) < 0.05, `CLOSEUP should center head horizontally near 0, got ${centerXNdc}`);
  // Chin/shoulders should remain visible inside viewport (NDC > -1)
  const faceBottomNdc = 0.02 * xf.scaleY + xf.offsetY;
  assert.ok(faceBottomNdc > -0.8 && faceBottomNdc < topHairNdc, `Face bottom should sit comfortably inside portrait frame, got ${faceBottomNdc}`);
}

console.log('live2dHelpers.check.ts: all checks passed');
