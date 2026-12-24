/**
 * Isolated Live2D sandbox entrypoint — runs strictly inside `<iframe sandbox="allow-scripts">`
 * (opaque `null` origin, `connect-src 'none'`, zero access to `window.amadeusDesktop` / `localStorage` / parent DOM).
 */
import type { CameraFraming } from '../../../types/amadeus';
import {
  applyBehaviorParamsWithMotionBlend,
  CubismExpressionPlayer,
  CubismMotionPlayer,
  CubismPoseController,
} from './cubismMotion.ts';
import { CubismPhysicsEvaluator } from './cubismPhysics.ts';
import type {
  Live2DCoreAdapter,
  Live2DCoreModel,
  Live2DHitRegion,
  Live2DModelBundle,
  Live2DRuntimeKind,
  ParentToSandboxMessage,
  SandboxToParentMessage,
} from './types.ts';
import { CleanRoomLive2DWebGL2Renderer, type HitAreaBinding } from './webgl2Renderer.ts';

declare global {
  interface Window {
    __AMADEUS_L2D_TOKEN__?: string;
    Live2DCubismCore?: {
      Version?: {
        csmGetVersion?: () => number;
        csmGetLatestMocVersion?: () => number;
      };
      Moc: {
        hasMocConsistency?: (buffer: ArrayBuffer) => boolean | number;
        prototype?: {
          hasMocConsistency?: (buffer: ArrayBuffer) => boolean | number;
        };
        fromArrayBuffer: (buffer: ArrayBuffer) => {
          _ptr?: number;
          release?: () => void;
          _release?: () => void;
        } | null;
      };
      Model: {
        fromMoc: (moc: unknown) => Live2DCoreModel | null;
      };
    };
  }
}

const SESSION_TOKEN = typeof window !== 'undefined' ? window.__AMADEUS_L2D_TOKEN__ || '' : '';

function postToParent(msg: SandboxToParentMessage): void {
  window.parent.postMessage(msg, '*');
}

function sanitizeErrorStack(err: unknown): string | undefined {
  if (!(err instanceof Error) || typeof err.stack !== 'string' || !err.stack) return undefined;
  const cleaned = err.stack
    .replace(/blob:[^\s)]+/g, '<sandbox-blob>')
    .split('\n')
    .slice(0, 12)
    .join('\n');
  return cleaned.length > 1200 ? `${cleaned.slice(0, 1200)}...` : cleaned;
}

function postErrorToParent(err: unknown): void {
  const message = err instanceof Error ? err.message : String(err);
  const stack = sanitizeErrorStack(err);
  postToParent(
    stack
      ? { type: 'error', sessionToken: SESSION_TOKEN, message, stack }
      : { type: 'error', sessionToken: SESSION_TOKEN, message },
  );
}

function releaseCoreObject(obj: { release?: () => void; _release?: () => void } | null | undefined): void {
  if (!obj) return;
  if (typeof obj.release === 'function') {
    obj.release();
  } else if (typeof obj._release === 'function') {
    obj._release();
  }
}

function formatCubismVersion(ver: number): string {
  const major = (ver >> 24) & 0xff;
  const minor = (ver >> 16) & 0xff;
  const patch = ver & 0xffff;
  return `${major}.${minor}.${patch}`;
}

async function loadCoreScriptFromBuffer(coreJsBuffer: ArrayBuffer): Promise<void> {
  if (window.Live2DCubismCore) return;
  const blob = new Blob([coreJsBuffer], { type: 'application/javascript' });
  const blobUrl = URL.createObjectURL(blob);
  try {
    await new Promise<void>((resolve, reject) => {
      const script = document.createElement('script');
      script.src = blobUrl;
      script.async = false;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error('Failed executing local Live2D runtime script inside sandbox.'));
      document.head.appendChild(script);
    });
  } finally {
    URL.revokeObjectURL(blobUrl);
  }
}

function createCoreAdapter(kind: Live2DRuntimeKind): Live2DCoreAdapter {
  if (kind === 'purism_core') {
    // Future experimental MIT WASM drop-in slot (SakuraMotion/PurismCore exposes Cubism Core ABI)
    if (!window.Live2DCubismCore) {
      throw new Error('PurismCore WASM runtime is not loaded in this build.');
    }
  }
  const core = window.Live2DCubismCore;
  if (!core || !core.Moc || !core.Model) {
    throw new Error('Live2DCubismCore global was not initialized by the imported runtime script.');
  }
  const rawVersion = core.Version?.csmGetVersion?.() ?? 0;
  return {
    kind,
    version: rawVersion ? formatCubismVersion(rawVersion) : 'unknown',
    checkMocConsistency(buffer: ArrayBuffer): boolean {
      const checkFn =
        typeof core.Moc.hasMocConsistency === 'function'
          ? core.Moc.hasMocConsistency
          : typeof core.Moc.prototype?.hasMocConsistency === 'function'
            ? core.Moc.prototype.hasMocConsistency
            : null;
      if (checkFn) {
        return Boolean(checkFn(buffer));
      }
      const bytes = new Uint8Array(buffer, 0, Math.min(4, buffer.byteLength));
      return bytes.length === 4 && bytes[0] === 0x4d && bytes[1] === 0x4f && bytes[2] === 0x43 && bytes[3] === 0x33;
    },
    createModel(buffer: ArrayBuffer) {
      const mocVersion = buffer.byteLength >= 5 ? new Uint8Array(buffer)[4] : 0;
      const moc = core.Moc.fromArrayBuffer(buffer);
      if (!moc) {
        throw new Error(`Cubism Core rejected .moc3 binary (mocVersion=${mocVersion}). Ensure your SDK runtime supports this Cubism version.`);
      }
      const model = core.Model.fromMoc(moc);
      if (!model) {
        releaseCoreObject(moc);
        throw new Error('Cubism Core failed to instantiate Model from Moc.');
      }
      return {
        model,
        mocVersion,
        releaseMoc: () => releaseCoreObject(moc),
      };
    },
  };
}

interface SandboxState {
  model: Live2DCoreModel;
  releaseMoc: () => void;
  renderer: CleanRoomLive2DWebGL2Renderer;
  physics: CubismPhysicsEvaluator | null;
  expressions: CubismExpressionPlayer;
  motions: CubismMotionPlayer;
  pose: CubismPoseController | null;
  paramIndexMap: Map<string, number>;
  partIndexMap: Map<string, number>;
  lipSyncParamIds: Set<string>;
  hitAreaBindings: HitAreaBinding[];
  isFloating: boolean;
  framing: CameraFraming;
  lastHitSentMs: number;
  lastHitSig: string;
}

let activeState: SandboxState | null = null;

function disposeActive(): void {
  if (!activeState) return;
  try {
    activeState.renderer.dispose();
  } catch {}
  try {
    releaseCoreObject(activeState.model);
  } catch {}
  try {
    activeState.releaseMoc();
  } catch {}
  activeState = null;
}

function resizeCanvas(width: number, height: number, dpr: number): void {
  const canvas = document.getElementById('l2d') as HTMLCanvasElement | null;
  if (!canvas) return;
  const safeDpr = Math.min(2, Math.max(1, dpr || 1));
  const targetW = Math.max(1, Math.round(width * safeDpr));
  const targetH = Math.max(1, Math.round(height * safeDpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
}

function computeHitSignature(regions: readonly Live2DHitRegion[]): string {
  // Quantize to 0.5% grid so hitRegions only postMessage when silhouette/HitAreas actually move
  let sig = '';
  for (let i = 0; i < regions.length; i++) {
    const r = regions[i];
    sig += `${r.name}:${Math.round(r.x0 * 200)},${Math.round(r.y0 * 200)},${Math.round(r.x1 * 200)},${Math.round(r.y1 * 200)};`;
  }
  return sig;
}

async function handleInit(
  runtimeKind: Live2DRuntimeKind,
  coreJsBuffer: ArrayBuffer,
  bundle: Live2DModelBundle,
  framing: CameraFraming,
  isFloating: boolean,
  width: number,
  height: number,
  dpr: number,
): Promise<void> {
  disposeActive();
  resizeCanvas(width, height, dpr);

  await loadCoreScriptFromBuffer(coreJsBuffer);
  const adapter = createCoreAdapter(runtimeKind);

  if (!adapter.checkMocConsistency(bundle.mocBuffer)) {
    throw new Error('Malformed .moc3 binary rejected by Moc.hasMocConsistency().');
  }

  const { model, mocVersion, releaseMoc } = adapter.createModel(bundle.mocBuffer);

  // Decode textures inside sandbox with premultiplyAlpha: 'none' (shader handles premul + Y-flip)
  const bitmaps: ImageBitmap[] = [];
  try {
    for (let i = 0; i < bundle.textures.length; i++) {
      const t = bundle.textures[i];
      const blob = new Blob([t.buffer], { type: t.mimeType || 'image/png' });
      const bmp = await createImageBitmap(blob, {
        premultiplyAlpha: 'none',
        colorSpaceConversion: 'none',
      });
      bitmaps.push(bmp);
    }
  } catch (err) {
    for (let i = 0; i < bitmaps.length; i++) bitmaps[i].close();
    releaseCoreObject(model);
    releaseMoc();
    throw err;
  }

  const canvas = document.getElementById('l2d') as HTMLCanvasElement | null;
  if (!canvas) {
    for (let i = 0; i < bitmaps.length; i++) bitmaps[i].close();
    releaseCoreObject(model);
    releaseMoc();
    throw new Error('Live2D canvas missing inside sandbox.');
  }

  const renderer = new CleanRoomLive2DWebGL2Renderer(canvas, bitmaps, model);
  for (let i = 0; i < bitmaps.length; i++) bitmaps[i].close();

  const paramIndexMap = new Map<string, number>();
  for (let i = 0; i < model.parameters.count; i++) {
    paramIndexMap.set(model.parameters.ids[i], i);
  }
  const partIndexMap = new Map<string, number>();
  for (let i = 0; i < model.parts.count; i++) {
    partIndexMap.set(model.parts.ids[i], i);
  }
  const drawableIndexMap = new Map<string, number>();
  for (let i = 0; i < model.drawables.count; i++) {
    drawableIndexMap.set(model.drawables.ids[i], i);
  }

  // Parse HitAreas and custom LipSync parameter groups from .model3.json
  const hitAreaBindings: HitAreaBinding[] = [];
  const lipSyncParamIds = new Set<string>();
  try {
    const modelJson = JSON.parse(bundle.modelJsonText) as {
      HitAreas?: Array<{ Name?: string; Id?: string }>;
      Groups?: Array<{ Target?: string; Name?: string; Ids?: string[] }>;
    };
    if (Array.isArray(modelJson.HitAreas)) {
      for (let i = 0; i < modelJson.HitAreas.length; i++) {
        const ha = modelJson.HitAreas[i];
        const id = ha?.Id || '';
        const name = ha?.Name || id;
        const dIdx = drawableIndexMap.get(id);
        if (name && dIdx !== undefined) {
          hitAreaBindings.push({ name, drawableIndex: dIdx });
        }
      }
    }
    if (Array.isArray(modelJson.Groups)) {
      for (let i = 0; i < modelJson.Groups.length; i++) {
        const grp = modelJson.Groups[i];
        if (grp?.Name === 'LipSync' && Array.isArray(grp.Ids)) {
          for (let j = 0; j < grp.Ids.length; j++) {
            if (typeof grp.Ids[j] === 'string' && grp.Ids[j]) {
              lipSyncParamIds.add(grp.Ids[j]);
            }
          }
        }
      }
    }
  } catch {
    // Fallback silhouette hit-testing still works
  }

  const physics = bundle.physicsJsonText
    ? new CubismPhysicsEvaluator(bundle.physicsJsonText, paramIndexMap)
    : null;
  const expressions = new CubismExpressionPlayer(bundle.expressions || []);
  const motions = new CubismMotionPlayer(bundle.motions || []);
  const pose = bundle.poseJsonText ? new CubismPoseController(bundle.poseJsonText, partIndexMap) : null;

  model.update();
  renderer.updateBaselineBounds(model, hitAreaBindings);
  renderer.render(model, framing, isFloating);
  const hitRegions = renderer.computeHitRegions(model, hitAreaBindings);

  activeState = {
    model,
    releaseMoc,
    renderer,
    physics,
    expressions,
    motions,
    pose,
    paramIndexMap,
    partIndexMap,
    lipSyncParamIds,
    hitAreaBindings,
    isFloating,
    framing,
    lastHitSentMs: performance.now(),
    lastHitSig: computeHitSignature(hitRegions),
  };

  postToParent({
    type: 'ready',
    sessionToken: SESSION_TOKEN,
    meta: {
      coreVersion: adapter.version,
      runtimeKind: adapter.kind,
      mocVersion,
      parameterCount: model.parameters.count,
      parameterIds: Array.from(model.parameters.ids),
      drawableCount: model.drawables.count,
      partCount: model.parts.count,
      expressions: expressions.names,
      motionGroups: motions.groupSummary,
      motionEntries: motions.entrySummary,
      hitAreas: hitAreaBindings.map((h) => h.name),
      hasPhysics: Boolean(physics && physics.rigCount > 0),
    },
    hitRegions,
  });
}

function handleFrame(dt: number, params: Record<string, number>, framing: CameraFraming, paused?: boolean): void {
  const state = activeState;
  if (!state || paused) return;
  state.framing = framing;

  const { model, paramIndexMap, partIndexMap, motions, expressions, pose, physics, renderer, hitAreaBindings } = state;
  const p = model.parameters;

  // Reset parameters to default before composing layers deterministically
  for (let i = 0; i < p.count; i++) {
    p.values[i] = p.defaultValues[i];
  }

  // Exact pipeline order:
  // 1. motion3 -> 2. AvatarBehaviorEngine + SpeechToFace (motion-aware additive blend) -> 3. exp3 (base + blush) -> 4. pose3 -> 5. physics3 -> 6. model.update()
  const motionWeights = motions.apply(model, paramIndexMap, partIndexMap, dt);
  applyBehaviorParamsWithMotionBlend(
    model,
    paramIndexMap,
    params,
    motionWeights,
    state.lipSyncParamIds,
  );

  expressions.apply(model, paramIndexMap, dt);
  pose?.apply(model, dt);
  physics?.evaluate(model, dt);

  model.update();
  renderer.render(model, framing, state.isFloating);

  // Publish CPU-computed HitRegions (<= 15 Hz, only on >0.5% movement) for zero-readPixels click-through
  const now = performance.now();
  if (now - state.lastHitSentMs >= 66) {
    const regions = renderer.computeHitRegions(model, hitAreaBindings);
    const sig = computeHitSignature(regions);
    if (sig !== state.lastHitSig) {
      state.lastHitSig = sig;
      state.lastHitSentMs = now;
      postToParent({
        type: 'hitRegions',
        sessionToken: SESSION_TOKEN,
        hitRegions: regions,
      });
    }
  }
}

window.addEventListener('message', (event: MessageEvent<ParentToSandboxMessage>) => {
  if (event.source !== window.parent) return;
  const msg = event.data;
  if (!msg || typeof msg !== 'object' || msg.sessionToken !== SESSION_TOKEN) return;

  if (msg.type === 'init') {
    void handleInit(
      msg.runtimeKind,
      msg.coreJsBuffer,
      msg.modelBundle,
      msg.framing,
      msg.isFloating,
      msg.width,
      msg.height,
      msg.dpr,
    ).catch((err: unknown) => {
      postErrorToParent(err);
    });
    return;
  }

  try {
    if (msg.type === 'frame') {
      handleFrame(msg.dt, msg.params, msg.framing, msg.paused);
      return;
    }

    if (msg.type === 'resize') {
      resizeCanvas(msg.width, msg.height, msg.dpr);
      if (activeState) {
        activeState.renderer.render(activeState.model, activeState.framing, activeState.isFloating);
      }
      return;
    }

    if (msg.type === 'setExpression') {
      const layer = msg.layer === 'blush' ? 'blush' : 'base';
      activeState?.expressions.setExpression(msg.name, layer);
      return;
    }

    if (msg.type === 'triggerMotion') {
      activeState?.motions.play(msg.group, msg.index, msg.loop);
      return;
    }

    if (msg.type === 'dispose') {
      disposeActive();
    }
  } catch (err: unknown) {
    postErrorToParent(err);
  }
});

window.addEventListener('error', (event: ErrorEvent) => {
  postErrorToParent(event.error ?? event.message ?? 'Unknown Live2D sandbox error');
});

window.addEventListener('unhandledrejection', (event: PromiseRejectionEvent) => {
  postErrorToParent(event.reason ?? 'Unhandled rejection inside Live2D sandbox');
});

postToParent({ type: 'sandboxBooted', sessionToken: SESSION_TOKEN });
