import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  MToonMaterial,
  VRMExpression,
  VRMExpressionMorphTargetBind,
  type VRM,
} from '@pixiv/three-vrm';
import {
  computeHukeUniformState,
  isTeethMaterialName,
  resolveDefaultVrmHukeEnabled,
} from './vrmHukeConfig.ts';
import { applyHukeShaderToVrm } from './vrmHukeShader.ts';
import {
  ensureDecoupledExpressions,
  prepareLoadedVrm,
} from './vrmLifecycleManager.ts';
import {
  computeSpringSubsteps,
  SPRING_MAX_SUBSTEPS,
  SPRING_TARGET_STEP_SEC,
  SpringBoneStabilizer,
} from './springBoneStabilizer.ts';
import {
  computeVrmCameraFraming,
  VRM_CAMERA_FOV_DEG,
  type VrmBoneLandmarks,
} from './vrmRaycastZones.ts';
import { VrmTelemetryCollector } from './vrmTelemetry.ts';

// 1. ensureDecoupledExpressions strips eye-closing morph binds from happy/relaxed and sets overrideBlink='none'
{
  const faceMesh = new THREE.Mesh(new THREE.BufferGeometry());
  faceMesh.morphTargetDictionary = {
    Fcl_ALL_Joy: 0,
    Fcl_EYE_Close: 1,
    Fcl_MTH_Fun: 2,
    Fcl_EYE_Joy_Close: 3,
  };
  faceMesh.morphTargetInfluences = [0, 0, 0, 0];

  const happyExpr = new VRMExpression('happy');
  happyExpr.overrideBlink = 'block';
  happyExpr.addBind(new VRMExpressionMorphTargetBind({ primitives: [faceMesh], index: 0, weight: 1 }));
  happyExpr.addBind(new VRMExpressionMorphTargetBind({ primitives: [faceMesh], index: 1, weight: 1 }));

  const relaxedExpr = new VRMExpression('relaxed');
  relaxedExpr.overrideBlink = 'blend';
  relaxedExpr.addBind(new VRMExpressionMorphTargetBind({ primitives: [faceMesh], index: 2, weight: 0.8 }));
  relaxedExpr.addBind(new VRMExpressionMorphTargetBind({ primitives: [faceMesh], index: 3, weight: 1 }));

  const mockVrm = {
    expressionManager: {
      expressions: [happyExpr, relaxedExpr],
    },
  } as unknown as VRM;

  const res = ensureDecoupledExpressions(mockVrm);
  assert.equal(res.decoupledCount, 2);
  assert.equal(res.removedBinds, 2);
  assert.equal(happyExpr.binds.length, 1, 'happy must keep smile morph and drop eye-close morph');
  assert.equal(relaxedExpr.binds.length, 1, 'relaxed must keep mouth morph and drop eye-close morph');
  assert.equal(happyExpr.overrideBlink, 'none', 'overrideBlink must be none so FacialArbitrator avoids double attenuation');
  assert.equal(relaxedExpr.overrideBlink, 'none');
}

// 2. prepareLoadedVrm: Dual VRM 0.0 vs 1.0, baseYaw read post-rotateVRM0, v0CompatShade, frustumCulled=false
{
  const buildMockGltf = (metaVersion: '0' | '1') => {
    const vrmScene = new THREE.Group();
    const mat = new MToonMaterial();
    mat.v0CompatShade = false;
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1), mat);
    mesh.frustumCulled = true;
    vrmScene.add(mesh);
    const vrm = {
      scene: vrmScene,
      meta: { metaVersion },
      expressionManager: { expressions: [] },
      lookAt: null,
    } as unknown as VRM;
    return {
      gltf: { scene: vrmScene, userData: { vrm } } as any,
      mat,
      mesh,
    };
  };

  const scene0 = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(30, 1, 0.1, 10);
  const g0 = buildMockGltf('0');
  const h0 = await prepareLoadedVrm(g0.gltf, { scene: scene0, camera: cam });
  assert.equal(h0.metaVersion, '0');
  assert.ok(Math.abs(h0.baseYaw - Math.PI) < 1e-6, 'VRM 0.x baseYaw must reflect post-rotateVRM0 scene.rotation.y');
  assert.equal(g0.mat.v0CompatShade, true, 'VRM 0.x must enable v0CompatShade');
  assert.equal(g0.mesh.frustumCulled, false);

  const scene1 = new THREE.Scene();
  const g1 = buildMockGltf('1');
  const h1 = await prepareLoadedVrm(g1.gltf, { scene: scene1, camera: cam });
  assert.equal(h1.metaVersion, '1');
  assert.ok(Math.abs(h1.baseYaw) < 1e-6, 'VRM 1.0 baseYaw must be 0');
  assert.equal(g1.mat.v0CompatShade, false, 'VRM 1.0 must not force v0CompatShade');
  assert.equal(g1.mesh.frustumCulled, false);
}

// 3. SpringBoneStabilizer: 60 Hz fixed sub-stepping (<= 1/60s, max 3) & visibility resume reset
{
  for (const dt of [1 / 120, 1 / 60, 1 / 30, 1 / 24, 0.05, 0.25]) {
    const plan = computeSpringSubsteps(dt);
    assert.ok(plan.steps >= 1 && plan.steps <= SPRING_MAX_SUBSTEPS, `Unexpected steps=${plan.steps} for dt=${dt}`);
    assert.ok(plan.subDt <= SPRING_TARGET_STEP_SEC + 1e-6, `subDt=${plan.subDt} exceeded 1/60s for dt=${dt}`);
    assert.ok(Math.abs(plan.steps * plan.subDt - plan.dtEff) < 1e-9);
  }

  const callOrder: string[] = [];
  let springUpdateCount = 0;
  let springResetCount = 0;
  const mockVrm = {
    humanoid: { update: () => callOrder.push('humanoid') },
    lookAt: { update: () => callOrder.push('lookAt') },
    expressionManager: { update: () => callOrder.push('expression') },
    nodeConstraintManager: { update: () => callOrder.push('constraint') },
    springBoneManager: {
      joints: new Set(),
      update: () => {
        springUpdateCount += 1;
        callOrder.push('spring');
      },
      reset: () => {
        springResetCount += 1;
      },
    },
    materials: [{ update: () => callOrder.push('material') }],
  } as unknown as VRM;

  const stabilizer = new SpringBoneStabilizer();
  stabilizer.captureBaselines(mockVrm);
  const plan24 = stabilizer.stepVrmFrame(mockVrm, 1 / 24, 1.0, 0.2);
  assert.equal(plan24.steps, 3);
  assert.equal(springUpdateCount, 3);
  assert.deepEqual(callOrder, [
    'humanoid',
    'lookAt',
    'expression',
    'constraint',
    'spring',
    'spring',
    'spring',
    'material',
  ]);

  stabilizer.handleVisibilityResume(mockVrm);
  assert.equal(springResetCount, 1);
}

// 4. Camera FOV 30 deg fixed + shotExtent formula
{
  const landmarks: VrmBoneLandmarks = {
    head: { x: 0, y: 1.46, z: 0 },
    upperChest: { x: 0, y: 1.2, z: 0 },
    hips: { x: 0, y: 0.85, z: 0 },
  };
  const close = computeVrmCameraFraming('closeup', landmarks);
  const med = computeVrmCameraFraming('medium', landmarks);
  const full = computeVrmCameraFraming('full', landmarks);
  assert.equal(close.fov, VRM_CAMERA_FOV_DEG);
  assert.equal(med.fov, VRM_CAMERA_FOV_DEG);
  assert.equal(full.fov, VRM_CAMERA_FOV_DEG);
  assert.ok(close.distance < med.distance && med.distance < full.distance);
}

// 5. Huke #1839 guard + teeth outline disable + live toggle + persona defaults
{
  assert.equal(isTeethMaterialName('F00_000_00_FaceMouth_Teeth'), true);
  assert.equal(isTeethMaterialName('Teeth_01'), true);
  assert.equal(isTeethMaterialName('Mat_Ha_00'), true);
  assert.equal(isTeethMaterialName('歯'), true);
  assert.equal(isTeethMaterialName('Hair_Front_01'), false);
  assert.equal(isTeethMaterialName('LabCoat_Shader'), false);

  assert.equal(resolveDefaultVrmHukeEnabled('amadeus_kurisu', null), true);
  assert.equal(resolveDefaultVrmHukeEnabled('custom_persona', null), false);
  assert.equal(resolveDefaultVrmHukeEnabled('amadeus_kurisu', false), false);
  assert.equal(resolveDefaultVrmHukeEnabled('custom_persona', true), true);

  const vrmScene = new THREE.Group();
  const teethOutline = new MToonMaterial({ isOutline: true });
  teethOutline.name = 'F00_000_00_Teeth_00_Outline';
  teethOutline.outlineWidthMode = 'worldCoordinates';
  teethOutline.outlineWidthFactor = 0.005;

  const noOutlinePass = new MToonMaterial({ isOutline: true });
  noOutlinePass.name = 'EyeHighlight_Outline';
  noOutlinePass.outlineWidthMode = 'none';
  noOutlinePass.outlineWidthFactor = 0;

  const bodyOutline = new MToonMaterial({ isOutline: true });
  bodyOutline.name = 'LabCoat_Outline';
  bodyOutline.outlineWidthMode = 'worldCoordinates';
  bodyOutline.outlineWidthFactor = 0.004;

  vrmScene.add(new THREE.Mesh(new THREE.BufferGeometry(), [teethOutline, noOutlinePass, bodyOutline]));
  const mockVrm = { scene: vrmScene } as unknown as VRM;

  const hukeOn = computeHukeUniformState({ enabled: true, personaId: 'amadeus_kurisu', timeSec: 0 });
  const hukeOff = computeHukeUniformState({ enabled: false, personaId: 'amadeus_kurisu', timeSec: 0 });
  const ctrl = applyHukeShaderToVrm(mockVrm, hukeOn, 1.5);

  assert.equal(teethOutline.outlineWidthMode, 'none', 'Teeth outline must be forced off');
  assert.equal(teethOutline.outlineWidthFactor, 0);
  assert.equal(noOutlinePass.outlineWidthMode, 'none', 'Guard #1839: original none outline must stay none');
  assert.ok(bodyOutline.outlineWidthFactor < 0.004, 'Huke active must thin valid body outline');

  ctrl.update(hukeOff, 1.0, 1.5);
  assert.equal(bodyOutline.outlineWidthFactor, 0.004, 'Neutral toggle must restore original outline width');
  ctrl.dispose();
}

// 6. VrmTelemetryCollector metrics & reset
{
  const telem = new VrmTelemetryCollector(true);
  telem.setModelMeta('1', true, false);
  telem.recordFrame({
    rawFrameMs: 16.6,
    targetFps: 60,
    geometries: 12,
    textures: 8,
    pelvisDriftCm: 0.45,
    eyelidLoad: 0.82,
    mandibleLoad: 0.74,
    audioContextDeltaMs: 12.5,
    springSubsteps: 1,
    hukeEnabled: false,
  });
  telem.recordFrame({
    rawFrameMs: 32.0,
    targetFps: 60,
    geometries: 12,
    textures: 8,
    pelvisDriftCm: 1.12,
    eyelidLoad: 0.96,
    mandibleLoad: 0.88,
    audioContextDeltaMs: -18.2,
    springSubsteps: 2,
    hukeEnabled: true,
  });
  const snap = telem.getSnapshot();
  assert.equal(snap.totalFrames, 2);
  assert.equal(snap.jankFrames, 1);
  assert.equal(snap.memory.geometries, 12);
  assert.equal(snap.memory.textures, 8);
  assert.equal(snap.maxPelvisDriftCm, 1.12);
  assert.equal(snap.peakEyelidLoad, 0.96);
  assert.equal(snap.peakMandibleLoad, 0.88);
  assert.equal(snap.maxAbsAudioContextDeltaMs, 18.2);
  assert.equal(snap.metaVersion, '1');
  assert.equal(snap.hasArkit, true);

  telem.reset();
  assert.equal(telem.getSnapshot().totalFrames, 0);
  assert.equal(telem.getSnapshot().maxPelvisDriftCm, 0);
}

console.log('vrmLifecycle.check.ts OK');
