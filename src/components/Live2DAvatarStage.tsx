import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Camera, Layers, Loader2, ShieldAlert, Sparkles } from 'lucide-react';
import sandboxScriptCode from 'virtual:live2d-sandbox-script';
import type { CameraFraming, CameraMode } from '../types/amadeus';
import type { AvatarStageProps } from '../types/avatar';
import { getUiText } from '../i18n';
import { AvatarBehaviorEngine } from '../services/avatar/avatarBehaviorEngine';
import { computeVrmTargetFps } from '../services/avatar/vrmRaycastZones';
import {
  mapBehaviorFrameToCubismParams,
  resolveLive2DExpressionForEmotion,
  resolveLive2DMotionGroup,
} from '../services/avatar/live2d/behaviorMapper';
import {
  classifyLive2DPointToTouchZone,
  hitTestLive2DRegions,
} from '../services/avatar/live2d/hitZones';
import {
  buildLive2DSandboxHtml,
  computeSha256Hex,
  generateLive2DSessionToken,
  parseSandboxMessage,
} from '../services/avatar/live2d/protocol';
import type {
  Live2DHitRegion,
  Live2DLoadedMeta,
  Live2DModelBundle,
  ParentToSandboxMessage,
} from '../services/avatar/live2d/types';
import {
  BackendService,
  type Live2DStatusSnapshot,
} from '../services/backendService';
import { SpeechService } from '../services/speechService';

const CAMERA_CYCLE: CameraMode[] = ['auto', 'closeup', 'medium', 'full'];

interface Model3JsonSchema {
  FileReferences?: {
    Moc?: string;
    Textures?: string[];
    Physics?: string;
    Pose?: string;
    Expressions?: Array<{ Name?: string; File?: string }>;
    Motions?: Record<string, Array<{ File?: string }>>;
  };
  Groups?: Array<{ Target?: string; Name?: string; Ids?: string[] }>;
}

function resolveRelativeAssetPath(modelFile: string, ref: string): string {
  const normalizedModel = modelFile.replace(/\\/g, '/');
  const slashIdx = normalizedModel.lastIndexOf('/');
  const baseDir = slashIdx >= 0 ? normalizedModel.slice(0, slashIdx) : '';
  const cleanRef = ref.replace(/\\/g, '/').replace(/^\/+/, '');
  return baseDir ? `${baseDir}/${cleanRef}` : cleanRef;
}

function guessImageMime(path: string): string {
  const lower = path.toLowerCase();
  if (lower.endsWith('.webp')) return 'image/webp';
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
  return 'image/png';
}

export const Live2DAvatarStage: React.FC<AvatarStageProps> = React.memo(({
  emotion,
  pose = 'default',
  camera: cameraProp,
  cameraMode: controlledCameraMode,
  onChangeCameraMode,
  onOpenSpritesSetup,
  live2dRevision = 1,
  isSpeaking,
  isListening = false,
  isProcessing = false,
  affectState = null,
  isThinking = false,
  isToolRunning = false,
  isVisionChecking = false,
  bargeInNonce = 0,
  mouthState: externalMouthState,
  memoryPulse = 0,
  scanlines = false,
  variant = 'workbench',
  onHitTestRegister,
  className = '',
  lang,
}) => {
  const isFloating = variant === 'floating';
  const ui = getUiText(lang);
  const tSprite = ui.sprite;

  const containerRef = useRef<HTMLDivElement | null>(null);
  const iframeRef = useRef<HTMLIFrameElement | null>(null);

  const [status, setStatus] = useState<Live2DStatusSnapshot | null>(null);
  const [sandboxBooted, setSandboxBooted] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadedMeta, setLoadedMeta] = useState<Live2DLoadedMeta | null>(null);

  const sessionToken = useMemo(() => generateLive2DSessionToken(), []);
  const sandboxHtml = useMemo(
    () => buildLive2DSandboxHtml(sandboxScriptCode, sessionToken),
    [sessionToken],
  );

  const [uncontrolledCameraMode, setUncontrolledCameraMode] = useState<CameraMode>(() => {
    try {
      const saved = localStorage.getItem('amadeus_default_camera');
      return saved === 'closeup' || saved === 'medium' || saved === 'full' ? saved : 'auto';
    } catch {
      return 'auto';
    }
  });
  const cameraMode = controlledCameraMode ?? uncontrolledCameraMode;
  const activeFraming: CameraFraming =
    cameraMode !== 'auto'
      ? cameraMode
      : cameraProp === 'closeup' || cameraProp === 'full'
        ? 'medium'
        : (cameraProp || 'medium');

  const latestPropsRef = useRef({
    emotion,
    pose,
    activeFraming,
    isSpeaking,
    isListening,
    isProcessing,
    affectState,
    isThinking,
    isToolRunning,
    isVisionChecking,
    bargeInNonce,
    externalMouthState,
    isFloating,
  });
  latestPropsRef.current = {
    emotion,
    pose,
    activeFraming,
    isSpeaking,
    isListening,
    isProcessing,
    affectState,
    isThinking,
    isToolRunning,
    isVisionChecking,
    bargeInNonce,
    externalMouthState,
    isFloating,
  };

  const behaviorEngineRef = useRef<AvatarBehaviorEngine | null>(null);
  if (!behaviorEngineRef.current) {
    behaviorEngineRef.current = new AvatarBehaviorEngine({ seed: 1048596 });
  }

  const pointerRef = useRef({ x: 0, y: 0, activeUntilMs: 0 });
  const hasTouchActiveRef = useRef(false);
  const hitRegionsRef = useRef<Live2DHitRegion[]>([]);
  const modelReadyRef = useRef(false);
  const loadedMetaRef = useRef<Live2DLoadedMeta | null>(null);
  const groupParamsRef = useRef<{ lipSync: string[]; eyeBlink: string[] }>({
    lipSync: ['ParamMouthOpenY'],
    eyeBlink: ['ParamEyeLOpen', 'ParamEyeROpen'],
  });
  const lastEmotionExprRef = useRef<string | null>(null);
  const lastPoseRef = useRef<string>('default');

  const postToSandbox = (msg: ParentToSandboxMessage, transfer?: Transferable[]) => {
    const win = iframeRef.current?.contentWindow;
    if (!win) return;
    if (transfer && transfer.length > 0) {
      win.postMessage(msg, '*', transfer);
    } else {
      win.postMessage(msg, '*');
    }
  };

  // Fetch Live2D runtime & active model status from loopback backend
  useEffect(() => {
    let cancelled = false;
    void BackendService.getLive2DStatus().then((snap) => {
      if (!cancelled) setStatus(snap);
    });
    return () => {
      cancelled = true;
    };
  }, [live2dRevision]);

  // Listen for authenticated postMessage envelopes from the isolated sandbox iframe
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      const parsed = parseSandboxMessage(event, iframeRef.current?.contentWindow, sessionToken);
      if (!parsed) return;
      if (parsed.type === 'sandboxBooted') {
        setSandboxBooted(true);
        return;
      }
      if (parsed.type === 'ready') {
        modelReadyRef.current = true;
        loadedMetaRef.current = parsed.meta;
        hitRegionsRef.current = parsed.hitRegions;
        setLoadedMeta(parsed.meta);
        setLoadingModel(false);
        setLoadError(null);
        // Trigger idle motion if available
        const idleGroup = resolveLive2DMotionGroup(
          { kind: 'idle' },
          Object.keys(parsed.meta.motionGroups),
        );
        if (idleGroup) {
          postToSandbox({ type: 'triggerMotion', sessionToken, group: idleGroup, loop: true });
        }
        return;
      }
      if (parsed.type === 'hitRegions') {
        hitRegionsRef.current = parsed.hitRegions;
        return;
      }
      if (parsed.type === 'error') {
        console.error(
          '[Live2D Sandbox]',
          parsed.message,
          parsed.stack ? `\n${parsed.stack}` : '',
        );
        modelReadyRef.current = false;
        setLoadingModel(false);
        setLoadError(parsed.message);
      }
    };
    window.addEventListener('message', onMessage);
    return () => {
      window.removeEventListener('message', onMessage);
    };
  }, [sessionToken]);

  // Register synchronous Floating Companion click-through hit-tester (zero gl.readPixels)
  useEffect(() => {
    if (!onHitTestRegister) return;
    onHitTestRegister((clientX: number, clientY: number) => {
      const el = containerRef.current;
      if (!el) return false;
      const regions = hitRegionsRef.current;
      if (regions.length === 0) return false;
      return hitTestLive2DRegions(clientX, clientY, el.getBoundingClientRect(), regions);
    });
    return () => {
      onHitTestRegister(null);
    };
  }, [onHitTestRegister]);

  // Load verified runtime + active model bundle in the parent and transfer zero-copy to sandboxed iframe
  const runtimeInstalled = Boolean(status?.runtime?.installed);
  const runtimeSha256 = status?.runtime?.sha256 || '';
  const runtimeKind = status?.runtime?.runtime_kind || 'cubism_core';
  const activeModel = status?.active_model || null;
  const activeModelId = activeModel?.id || null;
  const activeModelFile = activeModel?.active_model_file || null;
  const revision = status?.revision ?? 1;

  useEffect(() => {
    if (!sandboxBooted || !runtimeInstalled || !activeModelId || !activeModelFile) {
      modelReadyRef.current = false;
      hitRegionsRef.current = [];
      setLoadedMeta(null);
      return;
    }

    let cancelled = false;
    setLoadingModel(true);
    setLoadError(null);
    modelReadyRef.current = false;

    const loadAll = async () => {
      try {
        // 1. Fetch verified runtime JS & re-verify SHA-256 client-side (defense-in-depth)
        const { buffer: coreJsBuffer, sha256Header } = await BackendService.fetchLive2DRuntimeBuffer(revision);
        if (cancelled) return;
        const computedSha = await computeSha256Hex(coreJsBuffer);
        const expectedSha = (runtimeSha256 || sha256Header).toLowerCase();
        if (expectedSha && computedSha !== expectedSha) {
          throw new Error('Live2D runtime SHA-256 mismatch detected before sandbox transfer.');
        }

        // 2. Fetch .model3.json and resolve every referenced asset
        const modelJsonBuf = await BackendService.fetchLive2DAssetBuffer(activeModelId, activeModelFile, revision);
        if (cancelled) return;
        const modelJsonText = new TextDecoder('utf-8').decode(modelJsonBuf);
        const parsedModel = JSON.parse(modelJsonText) as Model3JsonSchema;
        const refs = parsedModel.FileReferences;
        if (!refs?.Moc || !Array.isArray(refs.Textures) || refs.Textures.length === 0) {
          throw new Error('Invalid .model3.json: missing Moc or Textures.');
        }

        // Extract LipSync / EyeBlink parameter groups declared in .model3.json
        const lipSyncIds: string[] = [];
        const eyeBlinkIds: string[] = [];
        if (Array.isArray(parsedModel.Groups)) {
          for (const grp of parsedModel.Groups) {
            if (!Array.isArray(grp.Ids)) continue;
            if (grp.Name === 'LipSync') lipSyncIds.push(...grp.Ids);
            if (grp.Name === 'EyeBlink') eyeBlinkIds.push(...grp.Ids);
          }
        }
        groupParamsRef.current = {
          lipSync: lipSyncIds.length > 0 ? lipSyncIds : ['ParamMouthOpenY'],
          eyeBlink: eyeBlinkIds.length > 0 ? eyeBlinkIds : ['ParamEyeLOpen', 'ParamEyeROpen'],
        };

        // 3. Fetch .moc3, textures, physics, pose, expressions, motions in parallel
        const mocPath = resolveRelativeAssetPath(activeModelFile, refs.Moc);
        const mocPromise = BackendService.fetchLive2DAssetBuffer(activeModelId, mocPath, revision);

        const texPromises = refs.Textures.map(async (tRef) => {
          const p = resolveRelativeAssetPath(activeModelFile, tRef);
          const buf = await BackendService.fetchLive2DAssetBuffer(activeModelId, p, revision);
          return { name: tRef, buffer: buf, mimeType: guessImageMime(p) };
        });

        const physicsPromise = refs.Physics
          ? BackendService.fetchLive2DAssetBuffer(
              activeModelId,
              resolveRelativeAssetPath(activeModelFile, refs.Physics),
              revision,
            ).then((b) => new TextDecoder('utf-8').decode(b))
          : Promise.resolve(null);

        const posePromise = refs.Pose
          ? BackendService.fetchLive2DAssetBuffer(
              activeModelId,
              resolveRelativeAssetPath(activeModelFile, refs.Pose),
              revision,
            ).then((b) => new TextDecoder('utf-8').decode(b))
          : Promise.resolve(null);

        const exprPromises = (refs.Expressions || [])
          .filter((e): e is { Name?: string; File: string } => typeof e?.File === 'string' && e.File.length > 0)
          .map(async (e) => {
            const p = resolveRelativeAssetPath(activeModelFile, e.File);
            const buf = await BackendService.fetchLive2DAssetBuffer(activeModelId, p, revision);
            const fallbackName = e.File.split('/').pop()?.replace(/\.exp3\.json$/i, '') || 'expr';
            return {
              name: (e.Name || fallbackName).trim(),
              jsonText: new TextDecoder('utf-8').decode(buf),
            };
          });

        const motionPromises: Array<Promise<{ group: string; index: number; jsonText: string }>> = [];
        if (refs.Motions && typeof refs.Motions === 'object') {
          for (const [group, list] of Object.entries(refs.Motions)) {
            if (!Array.isArray(list)) continue;
            list.forEach((item, idx) => {
              if (!item?.File) return;
              const p = resolveRelativeAssetPath(activeModelFile, item.File);
              motionPromises.push(
                BackendService.fetchLive2DAssetBuffer(activeModelId, p, revision).then((buf) => ({
                  group,
                  index: idx,
                  jsonText: new TextDecoder('utf-8').decode(buf),
                })),
              );
            });
          }
        }

        const [mocBuffer, textures, physicsJsonText, poseJsonText, expressions, motions] = await Promise.all([
          mocPromise,
          Promise.all(texPromises),
          physicsPromise,
          posePromise,
          Promise.all(exprPromises),
          Promise.all(motionPromises),
        ]);
        if (cancelled) return;

        const rect = containerRef.current?.getBoundingClientRect();
        const width = Math.max(1, Math.round(rect?.width || 480));
        const height = Math.max(1, Math.round(rect?.height || 640));
        const dpr = Math.min(window.devicePixelRatio || 1, 2);

        const modelBundle: Live2DModelBundle = {
          modelJsonText,
          mocBuffer,
          textures,
          physicsJsonText,
          poseJsonText,
          expressions,
          motions,
        };

        const transferables: Transferable[] = [
          coreJsBuffer,
          mocBuffer,
          ...textures.map((t) => t.buffer),
        ];

        postToSandbox(
          {
            type: 'init',
            sessionToken,
            runtimeKind,
            coreJsBuffer,
            modelBundle,
            framing: latestPropsRef.current.activeFraming,
            isFloating: latestPropsRef.current.isFloating,
            width,
            height,
            dpr,
          },
          transferables,
        );
      } catch (err: unknown) {
        if (!cancelled) {
          setLoadingModel(false);
          setLoadError(err instanceof Error ? err.message : 'Failed loading Live2D model.');
        }
      }
    };

    void loadAll();
    return () => {
      cancelled = true;
      postToSandbox({ type: 'dispose', sessionToken });
    };
  }, [sandboxBooted, runtimeInstalled, runtimeSha256, runtimeKind, activeModelId, activeModelFile, revision, sessionToken]);

  // Sync ResizeObserver -> sandbox canvas dimensions
  useEffect(() => {
    const el = containerRef.current;
    if (!el || !sandboxBooted) return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width, height } = entry.contentRect;
      if (width <= 0 || height <= 0) return;
      postToSandbox({
        type: 'resize',
        sessionToken,
        width: Math.round(width),
        height: Math.round(height),
        dpr: Math.min(window.devicePixelRatio || 1, 2),
      });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [sandboxBooted, sessionToken]);

  // Sync emotion -> .exp3.json & pose -> .motion3.json
  useEffect(() => {
    const meta = loadedMetaRef.current;
    if (!modelReadyRef.current || !meta) return;
    const nextExpr = resolveLive2DExpressionForEmotion(emotion, meta.expressions);
    if (nextExpr !== lastEmotionExprRef.current) {
      lastEmotionExprRef.current = nextExpr;
      postToSandbox({ type: 'setExpression', sessionToken, name: nextExpr });
    }
  }, [emotion, loadedMeta, sessionToken]);

  useEffect(() => {
    const meta = loadedMetaRef.current;
    if (!modelReadyRef.current || !meta || pose === lastPoseRef.current) return;
    lastPoseRef.current = pose;
    const group = resolveLive2DMotionGroup({ kind: 'pose', pose }, Object.keys(meta.motionGroups));
    if (group) {
      postToSandbox({ type: 'triggerMotion', sessionToken, group });
    }
  }, [pose, loadedMeta, sessionToken]);

  // 60 FPS (24 FPS idle / 0 FPS hidden) AvatarBehaviorEngine + SpeechToFaceRegistry loop
  useEffect(() => {
    let rafId = 0;
    let lastTimeMs = performance.now();
    let lastRenderMs = lastTimeMs;
    let idleSec = 0;

    const tick = (nowMs: number) => {
      rafId = window.requestAnimationFrame(tick);
      if (!modelReadyRef.current) return;

      const p = latestPropsRef.current;
      const engine = behaviorEngineRef.current;
      if (!engine) return;

      const isPointerActive = nowMs < pointerRef.current.activeUntilMs;
      const isBusy = p.isSpeaking || p.isListening || p.isProcessing || isPointerActive;
      const dtSinceLast = Math.min(0.1, Math.max(0.001, (nowMs - lastTimeMs) / 1000));
      lastTimeMs = nowMs;
      idleSec = isBusy ? 0 : idleSec + dtSinceLast;

      const targetFps = computeVrmTargetFps({
        isHidden: document.hidden,
        isSpeaking: p.isSpeaking,
        isListening: p.isListening,
        isProcessing: p.isProcessing,
        isPointerActive,
        hasTouchReaction: hasTouchActiveRef.current,
        idleSec,
        isFloating: p.isFloating,
      });

      if (targetFps <= 0) return;
      const minIntervalMs = 1000 / targetFps;
      if (nowMs - lastRenderMs < minIntervalMs - 1) return;
      const frameDt = Math.min(0.05, Math.max(0.004, (nowMs - lastRenderMs) / 1000));
      lastRenderMs = nowMs;

      const speechFrame = p.isSpeaking ? SpeechService.getLatestSpeechFrame() : null;
      const frame = engine.step(
        {
          affect: p.affectState ?? null,
          emotion: p.emotion,
          pose: p.pose,
          isSpeaking: p.isSpeaking,
          isListening: p.isListening,
          isProcessing: p.isProcessing,
          isThinking: p.isThinking,
          isToolRunning: p.isToolRunning,
          isVisionChecking: p.isVisionChecking,
          bargeInNonce: p.bargeInNonce,
          pointerX: pointerRef.current.x,
          pointerY: pointerRef.current.y,
          speechFrame,
          memoryPulse,
        },
        frameDt,
      );
      hasTouchActiveRef.current = frame.touchReaction !== null;

      const params = mapBehaviorFrameToCubismParams(frame, {
        tsundereActive: Boolean(p.affectState?.tsundereActive),
        lipSyncParamIds: groupParamsRef.current.lipSync,
        eyeBlinkParamIds: groupParamsRef.current.eyeBlink,
      });

      postToSandbox({
        type: 'frame',
        sessionToken,
        dt: frameDt,
        params,
        framing: p.activeFraming,
      });
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [memoryPulse, sessionToken]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
    pointerRef.current.x = Math.max(-1, Math.min(1, nx));
    pointerRef.current.y = Math.max(-1, Math.min(1, ny));
    pointerRef.current.activeUntilMs = performance.now() + 2500;
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = containerRef.current;
    const engine = behaviorEngineRef.current;
    if (!el || !engine || !modelReadyRef.current) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const normX = (e.clientX - rect.left) / rect.width;
    const normY = (e.clientY - rect.top) / rect.height;
    const zone = classifyLive2DPointToTouchZone(normX, normY, hitRegionsRef.current);
    if (!zone) return;

    engine.triggerTouch(zone, latestPropsRef.current.affectState ?? null);
    const meta = loadedMetaRef.current;
    if (meta) {
      const group = resolveLive2DMotionGroup({ kind: 'touch', zone }, Object.keys(meta.motionGroups));
      if (group) {
        postToSandbox({ type: 'triggerMotion', sessionToken, group });
      }
    }
  };

  const handleCycleCamera = () => {
    const nextIdx = (CAMERA_CYCLE.indexOf(cameraMode) + 1) % CAMERA_CYCLE.length;
    const nextMode = CAMERA_CYCLE[nextIdx];
    if (onChangeCameraMode) {
      onChangeCameraMode(nextMode);
    } else {
      setUncontrolledCameraMode(nextMode);
      try {
        localStorage.setItem('amadeus_default_camera', nextMode);
      } catch {}
    }
  };

  const needsSetup = !runtimeInstalled || !activeModel;

  return (
    <div
      ref={containerRef}
      onPointerMove={handlePointerMove}
      onClick={handleClick}
      className={`relative w-full h-full overflow-hidden select-none ${
        isFloating ? 'bg-transparent' : 'bg-transparent'
      } ${className}`}
    >
      {/* Isolated Live2D Sandbox: NO allow-same-origin, connect-src 'none', pointer-events: none for click-through */}
      <iframe
        ref={iframeRef}
        title="OpenAmadeus Live2D Isolated Stage"
        sandbox="allow-scripts"
        srcDoc={sandboxHtml}
        className="absolute inset-0 w-full h-full border-0 pointer-events-none"
        style={{ background: 'transparent', backgroundColor: 'transparent', colorScheme: 'dark' }}
      />

      {/* Optional CRT Scanlines Overlay (workbench only) */}
      {scanlines && !isFloating && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 opacity-20 mix-blend-overlay"
          style={{
            backgroundImage:
              'repeating-linear-gradient(to bottom, transparent 0px, transparent 2px, rgba(255,165,64,0.28) 3px)',
          }}
        />
      )}

      {/* Guided Empty / Setup State */}
      {needsSetup && !isFloating && (
        <div className="absolute inset-0 flex items-center justify-center p-6 pointer-events-auto">
          <div className="max-w-md w-full border border-orange-500/45 bg-black/80 backdrop-blur-md p-5 space-y-3 text-center">
            <Layers className="w-7 h-7 text-orange-400 mx-auto" />
            <h3 className="engraved-serif text-sm font-bold text-amber-100 tracking-wider">
              {tSprite.live2dSetupTitle}
            </h3>
            <p className="text-xs font-sans text-zinc-400 leading-relaxed">
              {!runtimeInstalled ? tSprite.live2dMissingRuntime : tSprite.live2dMissingModel}
            </p>
            {onOpenSpritesSetup && (
              <button
                type="button"
                onClick={onOpenSpritesSetup}
                className="copper-capsule px-4 py-2 text-xs font-mono text-amber-100 hover:text-white inline-flex items-center gap-1.5"
              >
                <Sparkles className="w-3.5 h-3.5 text-orange-400" />
                <span>{tSprite.live2dOpenSetupBtn}</span>
              </button>
            )}
          </div>
        </div>
      )}

      {/* Loading Indicator */}
      {loadingModel && !needsSetup && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <div className="px-3 py-1.5 rounded bg-black/75 border border-orange-500/40 text-amber-200 text-xs font-mono inline-flex items-center gap-2">
            <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
            <span>LIVE2D...</span>
          </div>
        </div>
      )}

      {/* Error State */}
      {loadError && !needsSetup && (
        <div className="absolute inset-x-4 bottom-4 flex justify-center pointer-events-auto">
          <div
            role="alert"
            className="max-w-md px-3 py-2 border border-red-500/60 bg-red-950/85 text-red-100 text-xs font-mono flex items-start gap-2"
          >
            <ShieldAlert className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
            <span className="break-words">{loadError}</span>
          </div>
        </div>
      )}

      {/* Workbench Camera & Quick Info Pill */}
      {!isFloating && loadedMeta && (
        <div className="absolute bottom-3 right-3 flex items-center gap-1.5 pointer-events-auto">
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              handleCycleCamera();
            }}
            title={`Camera: ${cameraMode.toUpperCase()}`}
            className="px-2 py-1 rounded bg-black/70 border border-amber-800/60 hover:border-orange-400 text-[10px] font-mono text-amber-200 inline-flex items-center gap-1"
          >
            <Camera className="w-3 h-3 text-orange-400" />
            <span>{cameraMode.toUpperCase()}</span>
          </button>
        </div>
      )}
    </div>
  );
});

Live2DAvatarStage.displayName = 'Live2DAvatarStage';
export default Live2DAvatarStage;
