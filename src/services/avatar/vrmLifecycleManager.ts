import * as THREE from 'three';
import {
  VRMUtils,
  type MToonMaterial,
  type VRM,
  type VRMExpression,
  type VRMExpressionMorphTargetBind,
} from '@pixiv/three-vrm';
import { VRMLookAtQuaternionProxy } from '@pixiv/three-vrm-animation';
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { HukeShaderController } from './vrmHukeShader.ts';
import { measureVrmAutoRigMetrics, type VrmAutoRigMetrics } from './vrmAutoRigMetrics.ts';

export type VrmSpecVersion = '0' | '1';

export interface DecoupleExpressionsResult {
  decoupledCount: number;
  removedBinds: number;
}

export interface ManagedVrmHandle {
  vrm: VRM;
  metaVersion: VrmSpecVersion;
  baseYaw: number;
  lookAtProxy: VRMLookAtQuaternionProxy | null;
  meshes: THREE.Object3D[];
  expressionNames: string[];
  decoupleResult: DecoupleExpressionsResult;
  autoRigMetrics: VrmAutoRigMetrics | null;
}

export interface PrepareVrmOptions {
  scene: THREE.Scene;
  camera: THREE.Camera;
  renderer?: THREE.WebGLRenderer | null;
  lookAtTarget?: THREE.Object3D | null;
}

const EMOTION_EXPRESSION_NAMES = new Set([
  'happy',
  'relaxed',
  'angry',
  'sad',
  'surprised',
  'joy',
  'fun',
  'sorrow',
]);

const BLINK_MORPH_NAME_RE =
  /blink|eye[\w\s-]{0,16}close|close[\w\s-]{0,16}eye|wink|mabataki|eye[\w\s-]{0,16}shut|笑い目|まばたき|閉じ目|ｳｨﾝｸ|ウィンク/i;

function isMToonMaterial(mat: THREE.Material): mat is MToonMaterial {
  return Boolean((mat as unknown as { isMToonMaterial?: boolean }).isMToonMaterial);
}

function getMorphBindTargetNames(bind: VRMExpressionMorphTargetBind): string[] {
  const names: string[] = [];
  const primitives = (bind as unknown as { primitives?: THREE.Mesh[]; index?: number }).primitives;
  const index = (bind as unknown as { index?: number }).index;
  if (!Array.isArray(primitives) || typeof index !== 'number') return names;

  for (let i = 0; i < primitives.length; i++) {
    const dict = primitives[i]?.morphTargetDictionary;
    if (!dict) continue;
    for (const [morphName, morphIdx] of Object.entries(dict)) {
      if (morphIdx === index) {
        names.push(morphName);
      }
    }
  }
  return names;
}

/**
 * Decouples eye-closing / blink morph target binds from standard emotion expressions
 * BEFORE `VRMUtils.combineMorphs(vrm)` merges morph targets, and sets `overrideBlink = 'none'`
 * so `FacialArbitrator` handles software `overrideBlink='blend'` without double attenuation.
 */
export function ensureDecoupledExpressions(vrm: VRM): DecoupleExpressionsResult {
  const manager = vrm.expressionManager;
  if (!manager || !Array.isArray(manager.expressions)) {
    return { decoupledCount: 0, removedBinds: 0 };
  }

  let decoupledCount = 0;
  let removedBinds = 0;

  for (let i = 0; i < manager.expressions.length; i++) {
    const expr: VRMExpression = manager.expressions[i];
    const name = (expr.expressionName || '').toLowerCase();
    if (!EMOTION_EXPRESSION_NAMES.has(name)) continue;

    // Prevent native three-vrm overrideBlink from suffocating blinks on top of FacialArbitrator
    expr.overrideBlink = 'none';

    const binds = Array.from(expr.binds ?? []);
    if (binds.length <= 1) continue;

    const blinkBinds: VRMExpressionMorphTargetBind[] = [];
    for (let j = 0; j < binds.length; j++) {
      const bind = binds[j] as VRMExpressionMorphTargetBind;
      const morphNames = getMorphBindTargetNames(bind);
      if (morphNames.some((n) => BLINK_MORPH_NAME_RE.test(n))) {
        blinkBinds.push(bind);
      }
    }

    // Only strip blink binds if at least one non-blink bind remains on the emotion expression
    if (blinkBinds.length > 0 && blinkBinds.length < binds.length) {
      for (let j = 0; j < blinkBinds.length; j++) {
        expr.deleteBind(blinkBinds[j]);
        removedBinds += 1;
      }
      decoupledCount += 1;
    }
  }

  return { decoupledCount, removedBinds };
}

/**
 * Normalizes and prepares a loaded VRM 0.x or 1.0 asset for rendering:
 * 1. `ensureDecoupledExpressions` BEFORE `combineMorphs`
 * 2. `removeUnnecessaryVertices` + `combineMorphs` (deliberately skips `combineSkeletons` and
 *    deprecated `removeUnnecessaryJoints` to keep VRoid SpringBone colliders & coat skinning intact)
 * 3. `rotateVRM0`, captures `baseYaw = vrm.scene.rotation.y`, enforces `v0CompatShade` on VRM 0.x
 * 4. Attaches `VRMLookAtQuaternionProxy`, disables frustum culling, pre-compiles shaders (`compileAsync`)
 */
export async function prepareLoadedVrm(
  gltf: GLTF,
  options: PrepareVrmOptions,
): Promise<ManagedVrmHandle> {
  const vrm = gltf.userData.vrm as VRM | undefined;
  if (!vrm) {
    VRMUtils.deepDispose(gltf.scene);
    throw new Error('Loaded file does not contain a valid VRM payload.');
  }

  // 1. Decouple eye-closing morphs from emotion expressions BEFORE combineMorphs
  const decoupleResult = ensureDecoupledExpressions(vrm);

  // 2. Safe geometry/morph optimizations (never force combineSkeletons / deprecated removeUnnecessaryJoints)
  try {
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
  } catch {
    // Safe fallback for exotic or already-optimized GLBs
  }
  try {
    VRMUtils.combineMorphs(vrm);
  } catch {
    // Safe fallback if morph targets are already merged
  }

  // 3. Dual VRM 0.0 / 1.0 orientation & MToon compatibility
  VRMUtils.rotateVRM0(vrm);
  const baseYaw = vrm.scene.rotation.y;

  const metaVersion: VrmSpecVersion =
    (vrm.meta as { metaVersion?: string } | undefined)?.metaVersion === '1' ? '1' : '0';

  const meshes: THREE.Object3D[] = [];
  vrm.scene.traverse((obj) => {
    obj.frustumCulled = false;
    if ((obj as THREE.Mesh).isMesh) {
      meshes.push(obj);
      const mesh = obj as THREE.Mesh;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      if (metaVersion === '0') {
        for (let i = 0; i < mats.length; i++) {
          const mat = mats[i];
          if (mat && isMToonMaterial(mat)) {
            mat.v0CompatShade = true;
          }
        }
      }
    }
  });

  // 4. Attach VRMLookAtQuaternionProxy for .vrma lookAt track support
  let lookAtProxy: VRMLookAtQuaternionProxy | null = null;
  if (vrm.lookAt) {
    lookAtProxy = new VRMLookAtQuaternionProxy(vrm.lookAt);
    lookAtProxy.name = 'lookAtQuaternionProxy';
    vrm.scene.add(lookAtProxy);
    if (options.lookAtTarget) {
      vrm.lookAt.target = options.lookAtTarget;
    }
  }

  options.scene.add(vrm.scene);

  // Measure canonical skeleton + torso/coat capsule once on load (T-pose normalized bones).
  vrm.humanoid?.resetNormalizedPose?.();
  if (typeof vrm.update === 'function') {
    vrm.update(0);
  }
  const autoRigMetrics = measureVrmAutoRigMetrics(vrm);

  // 5. Pre-compile shaders off the hot path when WebGLRenderer supports compileAsync
  if (options.renderer && typeof options.renderer.compileAsync === 'function') {
    try {
      await options.renderer.compileAsync(options.scene, options.camera);
    } catch {
      // Non-fatal: fallback to lazy first-frame compilation
    }
  }

  const expressionNames = vrm.expressionManager
    ? vrm.expressionManager.expressions.map((e) => e.expressionName)
    : [];

  return {
    vrm,
    metaVersion,
    baseYaw,
    lookAtProxy,
    meshes,
    expressionNames,
    decoupleResult,
    autoRigMetrics,
  };
}

/** Deterministically disposes a managed VRM, its LookAt proxy, AnimationMixer, and Huke controller. */
export function disposeVrmHandle(
  scene: THREE.Scene | null,
  handle: ManagedVrmHandle | null,
  mixer: THREE.AnimationMixer | null,
  hukeController: HukeShaderController | null,
): void {
  hukeController?.dispose();
  if (mixer) {
    mixer.stopAllAction();
  }
  if (!handle) return;
  handle.autoRigMetrics = null;
  if (handle.lookAtProxy) {
    handle.vrm.scene.remove(handle.lookAtProxy);
  }
  if (scene) {
    scene.remove(handle.vrm.scene);
  }
  VRMUtils.deepDispose(handle.vrm.scene);
}
