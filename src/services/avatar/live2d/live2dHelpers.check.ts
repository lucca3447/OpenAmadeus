import assert from 'node:assert/strict';
import {
  mapBehaviorFrameToCubismParams,
  resolveLive2DExpressionForEmotion,
  resolveLive2DMotionGroup,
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
  generateLive2DSessionToken,
  LIVE2D_SANDBOX_CSP,
  parseSandboxMessage,
} from './protocol.ts';
import { CubismExpressionPlayer, evaluateCubismMotionCurve } from './cubismMotion.ts';
import { CubismPhysicsEvaluator } from './cubismPhysics.ts';
import { resolveModelRenderOrders, sortDrawableIndicesByRenderOrder } from './webgl2Renderer.ts';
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

console.log('live2dHelpers.check.ts: all checks passed');
