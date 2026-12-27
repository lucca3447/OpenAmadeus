import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils, type VRM, type VRMHumanBoneName } from '@pixiv/three-vrm';
import {
  createVRMAnimationClip,
  VRMAnimationLoaderPlugin,
  type VRMAnimation,
} from '@pixiv/three-vrm-animation';
import { Box, Camera, Loader2, Repeat, RotateCcw, Upload } from 'lucide-react';
import { getUiText } from '../i18n';
import { AvatarBehaviorEngine } from '../services/avatar/avatarBehaviorEngine';
import { createExternalMouthSpeechFrame } from '../services/avatar/speechToFaceDriver';
import {
  detectVrmExpressionCapability,
  resolveVrmExpressionWeights,
  type VrmExpressionCapability,
} from '../services/avatar/vrmExpressionMapper';
import { computeHukeUniformState } from '../services/avatar/vrmHukeConfig';
import { applyHukeShaderToVrm, type HukeShaderController } from '../services/avatar/vrmHukeShader';
import {
  computeAdditiveHeadDelta,
  computeIdleHumanoidPose,
  guardVrmaUpperArmZ,
  inferVrmaLoopMode,
  toVrmBoneEuler,
  type ProceduralVrmBoneName,
  type VrmaLoopMode,
} from '../services/avatar/vrmPoseHelper';
import type { AvatarActivityState } from '../services/avatar/types';
import {
  classifyVrmTouchZone,
  computeVrmCameraFraming,
  computeVrmTargetFps,
  FLOATING_HOVER_RAYCAST_THROTTLE_MS,
  type VrmBoneLandmarks,
} from '../services/avatar/vrmRaycastZones';
import { BACKEND_URL, BackendService, type VrmAssetsStatusSnapshot } from '../services/backendService';
import { SpeechService } from '../services/speechService';
import type { CameraFraming, CameraMode, CharacterPose } from '../types/amadeus';
import type { AvatarStageProps } from '../types/avatar';
import { OpenAmadeusMark } from './OpenAmadeusBrand';

const CAMERA_CYCLE: CameraMode[] = ['auto', 'closeup', 'medium', 'full'];
const VRMA_CROSSFADE_SEC = 0.5;
const DEG2RAD = Math.PI / 180;

function extractBoneLandmarks(vrm: VRM): VrmBoneLandmarks {
  const readBone = (name: VRMHumanBoneName): THREE.Vector3 | null => {
    const node = vrm.humanoid?.getNormalizedBoneNode(name);
    if (!node) return null;
    const v = new THREE.Vector3();
    node.getWorldPosition(v);
    return v;
  };
  return {
    head: readBone('head'),
    neck: readBone('neck'),
    upperChest: readBone('upperChest'),
    chest: readBone('chest'),
    hips: readBone('hips'),
    leftShoulder: readBone('leftShoulder'),
    rightShoulder: readBone('rightShoulder'),
    leftHand: readBone('leftHand'),
    rightHand: readBone('rightHand'),
  };
}

/** Applies natural procedural idle pose (arms, wrists, fingers, subtle torso asymmetry) with smooth slerp. */
function applyProceduralPoseSlerp(
  vrm: VRM,
  metaVersion: string,
  pose: CharacterPose,
  activityState: AvatarActivityState,
  breathSignal: number,
  timeSec: number,
  voiceAmp: number,
  slerpAlpha: number,
  boneQuatCache: Map<ProceduralVrmBoneName, THREE.Quaternion>,
  tmpEuler: THREE.Euler,
  tmpQuat: THREE.Quaternion,
): void {
  const h = vrm.humanoid;
  if (!h) return;
  const resetZero = (bone: VRMHumanBoneName) => {
    const node = h.getNormalizedBoneNode(bone);
    if (node) node.quaternion.identity();
  };
  resetZero('hips');
  resetZero('upperChest');
  resetZero('neck');
  resetZero('head');

  const targets = computeIdleHumanoidPose(
    metaVersion,
    pose,
    breathSignal,
    activityState,
    timeSec,
    voiceAmp,
  );
  const boneNames = Object.keys(targets) as ProceduralVrmBoneName[];
  for (let i = 0; i < boneNames.length; i++) {
    const name = boneNames[i];
    const node = h.getNormalizedBoneNode(name);
    if (!node) continue;
    const t = targets[name];
    tmpEuler.set(t.x, t.y, t.z, 'XYZ');
    tmpQuat.setFromEuler(tmpEuler);
    let current = boneQuatCache.get(name);
    if (!current || slerpAlpha >= 0.999) {
      current = tmpQuat.clone();
      boneQuatCache.set(name, current);
    } else {
      current.slerp(tmpQuat, slerpAlpha);
    }
    node.quaternion.copy(current);
  }
}

/** Keeps .vrma root hips centered on X/Z and applies soft upper-arm abduction clearance to prevent coat clipping. */
function applyVrmaRuntimeGuards(
  vrm: VRM,
  metaVersion: string,
  tmpEuler: THREE.Euler,
): void {
  const h = vrm.humanoid;
  if (!h) return;

  const hipsNode = h.getNormalizedBoneNode('hips');
  const restPos = h.normalizedRestPose?.hips?.position;
  if (hipsNode && restPos) {
    hipsNode.position.x = restPos[0];
    hipsNode.position.z = restPos[2];
  }

  for (const side of ['left', 'right'] as const) {
    const bone: VRMHumanBoneName = side === 'left' ? 'leftUpperArm' : 'rightUpperArm';
    const node = h.getNormalizedBoneNode(bone);
    if (!node) continue;
    tmpEuler.setFromQuaternion(node.quaternion, 'XYZ');
    const guardedZ = guardVrmaUpperArmZ(tmpEuler.z, side, metaVersion);
    if (guardedZ !== tmpEuler.z) {
      tmpEuler.z = guardedZ;
      node.quaternion.setFromEuler(tmpEuler);
    }
  }
}

/** Keeps .vrma root hips centered on stage (preserves vertical bounce, prevents horizontal walk-off). */
function stabilizeVrmaClipRoot(clip: THREE.AnimationClip, vrm: VRM): void {
  const hipsNode = vrm.humanoid?.getNormalizedBoneNode('hips');
  if (!hipsNode) return;
  const posTrackName = `${hipsNode.name}.position`;
  const restPos = vrm.humanoid?.normalizedRestPose?.hips?.position;
  const restX = restPos ? restPos[0] : 0;
  const restZ = restPos ? restPos[2] : 0;

  for (let i = 0; i < clip.tracks.length; i++) {
    const track = clip.tracks[i];
    if (track.name === posTrackName && track.values.length >= 3) {
      for (let j = 0; j < track.values.length; j += 3) {
        track.values[j] = restX;
        track.values[j + 2] = restZ;
      }
    }
  }
}

export const VrmAvatarStage: React.FC<AvatarStageProps> = React.memo(({
  emotion,
  pose = 'default',
  camera: cameraProp,
  cameraMode: controlledCameraMode,
  onChangeCameraMode,
  onOpenSpritesSetup,
  vrmRevision = 1,
  personaId = 'amadeus_kurisu',
  personaName = 'OpenAmadeus Companion',
  isSpeaking,
  isListening = false,
  isProcessing = false,
  affectState = null,
  isThinking = false,
  isToolRunning = false,
  isVisionChecking = false,
  cameraGazeRef,
  backchannelRef,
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
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [vrmStatus, setVrmStatus] = useState<VrmAssetsStatusSnapshot | null>(null);
  const [loadingModel, setLoadingModel] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [modelMeta, setModelMeta] = useState<{ spec: string; arkit: boolean; name: string } | null>(null);
  const [vrmaLoopMode, setVrmaLoopMode] = useState<VrmaLoopMode>('once');
  const [vrmaReplayNonce, setVrmaReplayNonce] = useState(0);

  const [uncontrolledCameraMode, setUncontrolledCameraMode] = useState<CameraMode>(() => {
    try {
      const saved = localStorage.getItem('amadeus_default_camera');
      return saved === 'closeup' || saved === 'medium' || saved === 'full' ? saved : 'auto';
    } catch {
      return 'auto';
    }
  });
  const cameraMode = controlledCameraMode ?? uncontrolledCameraMode;
  // Default vrm_3d auto framing to medium (waist-up / American shot), keeping closeup & full selectable
  const activeFraming: CameraFraming =
    cameraMode !== 'auto'
      ? cameraMode
      : cameraProp === 'closeup' || cameraProp === 'full'
        ? 'medium'
        : (cameraProp || 'medium');

  // Imperative refs consumed inside the 60/24/0 FPS rAF loop (zero React re-render churn)
  const latestPropsRef = useRef({
    emotion,
    pose,
    activeFraming,
    personaId,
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
    personaId,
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
  const glitchUntilMsRef = useRef(0);
  const vrmRef = useRef<VRM | null>(null);
  const metaVersionRef = useRef<string>('1');
  const capabilityRef = useRef<VrmExpressionCapability | null>(null);
  const allExpressionNamesRef = useRef<string[]>([]);
  const hukeRef = useRef<HukeShaderController | null>(null);
  const mixerRef = useRef<THREE.AnimationMixer | null>(null);
  const activeActionRef = useRef<THREE.AnimationAction | null>(null);
  const vrmaLoopModeRef = useRef<VrmaLoopMode>('once');
  const proceduralQuatCacheRef = useRef<Map<ProceduralVrmBoneName, THREE.Quaternion>>(new Map());
  const landmarksRef = useRef<VrmBoneLandmarks>({});
  const raycastMeshesRef = useRef<THREE.Object3D[]>([]);
  const worldBoxRef = useRef<THREE.Box3>(new THREE.Box3());
  const cameraObjRef = useRef<THREE.PerspectiveCamera | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const lookAtTargetRef = useRef<THREE.Object3D | null>(null);

  // Trigger brief Amadeus holographic micro-glitch burst on memoryPulse or barge-in
  useEffect(() => {
    if (!memoryPulse) return;
    glitchUntilMsRef.current = performance.now() + 260;
  }, [memoryPulse]);

  useEffect(() => {
    if (!bargeInNonce) return;
    glitchUntilMsRef.current = performance.now() + 220;
  }, [bargeInNonce]);

  // Fetch active VRM / VRMA configuration from backend DATA_DIR store
  useEffect(() => {
    let cancelled = false;
    void BackendService.getVrmStatus().then((snap) => {
      if (!cancelled) setVrmStatus(snap);
    });
    return () => {
      cancelled = true;
    };
  }, [vrmRevision]);

  const activeModelUrl = vrmStatus?.active_model_url
    ? `${BACKEND_URL}${vrmStatus.active_model_url}`
    : null;
  const activeAnimUrl = vrmStatus?.active_animation_url
    ? `${BACKEND_URL}${vrmStatus.active_animation_url}`
    : null;
  const activeAnimDisplayName =
    vrmStatus?.animations.find((a) => a.id === vrmStatus.active_animation_id)?.display_name || '';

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

  const handleToggleVrmaLoop = () => {
    const next: VrmaLoopMode = vrmaLoopMode === 'loop' ? 'once' : 'loop';
    vrmaLoopModeRef.current = next;
    setVrmaLoopMode(next);
    const action = activeActionRef.current;
    if (action) {
      if (next === 'loop') {
        action.clampWhenFinished = false;
        action.setLoop(THREE.LoopRepeat, Infinity);
        action.paused = false;
        action.play();
      } else {
        action.setLoop(THREE.LoopOnce, 1);
        action.clampWhenFinished = true;
      }
    }
  };

  // Initialize Three.js renderer, scene, lights, camera, rAF loop, and Raycaster hit-testing
  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        powerPreference: 'default',
      });
    } catch {
      setContextLost(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    renderer.setClearColor(0x000000, 0);

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 25);
    camera.position.set(0, 1.38, 1.28);
    cameraObjRef.current = camera;

    const lookAtTarget = new THREE.Object3D();
    lookAtTarget.position.set(0, 1.45, 2.0);
    scene.add(lookAtTarget);
    lookAtTargetRef.current = lookAtTarget;

    // Steins;Gate Huke lighting: warm key, subtle cool fill, amber/cyan rim directional accents
    const keyLight = new THREE.DirectionalLight(0xfff1e0, 1.35);
    keyLight.position.set(1.2, 2.2, 2.0);
    scene.add(keyLight);

    const rimCyanLight = new THREE.DirectionalLight(0x7dd3fc, 0.55);
    rimCyanLight.position.set(-1.8, 1.5, -1.6);
    scene.add(rimCyanLight);

    const ambientLight = new THREE.AmbientLight(0xd4d4d8, 0.58);
    scene.add(ambientLight);

    const resize = () => {
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setContextLost(true);
    };
    const onContextRestored = () => {
      setContextLost(false);
    };
    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);

    // Floating Companion hover click-through via THREE.Raycaster (pre-tested with Box3 + 40ms throttle, zero gl.readPixels)
    const hoverRaycaster = new THREE.Raycaster();
    const hoverNdc = new THREE.Vector2();
    let lastHoverCheckMs = 0;
    let lastHoverHit = false;

    const hitTester = (clientX: number, clientY: number): boolean => {
      const vrm = vrmRef.current;
      const meshes = raycastMeshesRef.current;
      if (!vrm || meshes.length === 0) return false;

      const rect = canvas.getBoundingClientRect();
      if (
        rect.width <= 0 ||
        rect.height <= 0 ||
        clientX < rect.left ||
        clientX > rect.right ||
        clientY < rect.top ||
        clientY > rect.bottom
      ) {
        lastHoverHit = false;
        return false;
      }

      const now = performance.now();
      if (now - lastHoverCheckMs < FLOATING_HOVER_RAYCAST_THROTTLE_MS) {
        return lastHoverHit;
      }
      lastHoverCheckMs = now;

      hoverNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
      hoverNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
      hoverRaycaster.setFromCamera(hoverNdc, camera);

      // Cheap bounding-box pre-test before touching dense skinned meshes
      if (!hoverRaycaster.ray.intersectsBox(worldBoxRef.current)) {
        lastHoverHit = false;
        return false;
      }

      const hits = hoverRaycaster.intersectObjects(meshes, false);
      lastHoverHit = hits.length > 0;
      return lastHoverHit;
    };

    onHitTestRegister?.(hitTester);

    // Main render loop with FPS throttling (0 hidden / 24 idle / 60 active)
    let rafId: number | null = null;
    let disposed = false;
    let lastFrameMs = performance.now();
    let lastRenderMs = lastFrameMs;
    let lastActivityMs = lastFrameMs;
    let elapsedSec = 0;
    const camTarget = new THREE.Vector3(0, 1.36, 0);
    const desiredCamPos = new THREE.Vector3(0, 1.38, 1.28);
    const tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
    const tmpQuat = new THREE.Quaternion();

    const tick = (nowMs: number) => {
      if (disposed) return;
      rafId = null;

      if (document.hidden) {
        return;
      }

      const props = latestPropsRef.current;
      const isPointerActive = nowMs < pointerRef.current.activeUntilMs;
      const isGlitchingNow = nowMs < glitchUntilMsRef.current;
      if (props.isSpeaking || props.isListening || props.isProcessing || isPointerActive || isGlitchingNow) {
        lastActivityMs = nowMs;
      }

      const idleSec = (nowMs - lastActivityMs) / 1000;
      const targetFps = computeVrmTargetFps({
        isHidden: document.hidden,
        isSpeaking: props.isSpeaking,
        isListening: props.isListening,
        isProcessing: props.isProcessing,
        isPointerActive,
        hasTouchReaction: false,
        idleSec,
        isFloating: props.isFloating,
      });

      const minIntervalMs = targetFps > 0 ? 1000 / targetFps : 1000;
      if (nowMs - lastRenderMs < minIntervalMs * 0.92) {
        rafId = window.requestAnimationFrame(tick);
        return;
      }

      const dtSec = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
      lastFrameMs = nowMs;
      lastRenderMs = nowMs;
      elapsedSec += dtSec;

      const vrm = vrmRef.current;
      if (vrm) {
        const metaVer = metaVersionRef.current;

        // Sample speech-to-face frame from Wave 1 engine (FormantSpeechDriver / LipSync2d or IPC external mouth)
        let speechFrame = null;
        if (props.isSpeaking) {
          if (props.externalMouthState !== undefined) {
            const amp =
              props.externalMouthState === 'open'
                ? 0.85
                : props.externalMouthState === 'half'
                  ? 0.44
                  : 0.05;
            speechFrame = createExternalMouthSpeechFrame(props.externalMouthState, amp, elapsedSec);
          } else {
            speechFrame = SpeechService.getLatestSpeechFrame();
          }
        }

        const behaviorFrame = behaviorEngineRef.current!.step(
          {
            affect: props.affectState,
            emotion: props.emotion,
            pose: props.pose,
            isSpeaking: props.isSpeaking,
            isListening: props.isListening,
            isProcessing: props.isProcessing,
            isThinking: props.isThinking,
            isToolRunning: props.isToolRunning,
            isVisionChecking: props.isVisionChecking,
            bargeInNonce: props.bargeInNonce,
            pointerX: pointerRef.current.x,
            pointerY: pointerRef.current.y,
            gazeTarget: cameraGazeRef?.current ?? null,
            backchannel: backchannelRef?.current ?? null,
            speechFrame,
          },
          dtSec,
        );

        if (behaviorFrame.touchReaction) {
          lastActivityMs = nowMs;
        }

        const hasActiveVrma = Boolean(mixerRef.current && activeActionRef.current);

        // === STRICT rAF ORDER (1 -> 2 -> 3 -> 4) ===
        // 1. AnimationMixer (.vrma) + root/abduction guards OR smooth slerped natural procedural idle
        if (hasActiveVrma) {
          mixerRef.current!.update(dtSec);
          applyVrmaRuntimeGuards(vrm, metaVer, tmpEuler);
        } else {
          const poseSlerpAlpha = 1 - Math.exp(-dtSec * 5.5);
          applyProceduralPoseSlerp(
            vrm,
            metaVer,
            props.pose,
            behaviorFrame.state,
            behaviorFrame.posture.breath,
            elapsedSec,
            behaviorFrame.voiceAmp,
            poseSlerpAlpha,
            proceduralQuatCacheRef.current,
            tmpEuler,
            tmpQuat,
          );
        }

        // 2. Additive AvatarBehaviorEngine humanoid bone offsets via sign-corrected quaternions
        //    When a .vrma clip is driving the body, only layer gentle head gaze so arms/shoulders never self-clip.
        const h = vrm.humanoid;
        if (h) {
          const headNode = h.getNormalizedBoneNode('head');
          const neckNode = h.getNormalizedBoneNode('neck');
          const spineNode = h.getNormalizedBoneNode('chest') ?? h.getNormalizedBoneNode('spine');

          const headScale = hasActiveVrma ? 0.35 : 0.68;
          if (headNode) {
            const dHead = computeAdditiveHeadDelta(metaVer, behaviorFrame.head, headScale);
            tmpEuler.set(dHead.x, dHead.y, dHead.z, 'YXZ');
            tmpQuat.setFromEuler(tmpEuler);
            headNode.quaternion.multiply(tmpQuat);
          }

          if (!hasActiveVrma) {
            if (neckNode) {
              const dNeck = computeAdditiveHeadDelta(metaVer, behaviorFrame.head, 0.32);
              tmpEuler.set(dNeck.x, dNeck.y, dNeck.z, 'YXZ');
              tmpQuat.setFromEuler(tmpEuler);
              neckNode.quaternion.multiply(tmpQuat);
            }
            if (spineNode) {
              const dSpine = toVrmBoneEuler(
                behaviorFrame.posture.spinePitchDeg * DEG2RAD,
                behaviorFrame.posture.spineYawDeg * DEG2RAD,
                0,
                metaVer,
              );
              tmpEuler.set(dSpine.x, dSpine.y, dSpine.z, 'YXZ');
              tmpQuat.setFromEuler(tmpEuler);
              spineNode.quaternion.multiply(tmpQuat);
            }
          }
        }

        // 3. Expressions (ARKit-52 / 5 Visemes + calibrated VRoid presets + Blinks) & LookAt
        const cap = capabilityRef.current;
        if (vrm.expressionManager && cap) {
          const weights = resolveVrmExpressionWeights(behaviorFrame, cap);
          const allNames = allExpressionNamesRef.current;
          for (let i = 0; i < allNames.length; i++) {
            const name = allNames[i];
            vrm.expressionManager.setValue(name, weights[name] ?? 0);
          }
        }
        if (vrm.lookAt && lookAtTargetRef.current) {
          const headY = landmarksRef.current.head?.y ?? 1.46;
          lookAtTargetRef.current.position.set(
            behaviorFrame.gaze.normX * 0.85,
            headY + behaviorFrame.gaze.normY * 0.45,
            2.2,
          );
        }

        // 4. vrm.update(dt) LAST (updates SpringBones, LookAt, ExpressionManager, MToon)
        vrm.update(dtSec);

        // Smooth camera framing lerp
        const camPose = computeVrmCameraFraming(
          props.activeFraming,
          landmarksRef.current,
          props.isFloating,
        );
        desiredCamPos.set(
          pointerRef.current.x * 0.035,
          camPose.cameraY + pointerRef.current.y * 0.02,
          camPose.distance,
        );
        const lerpAlpha = 1 - Math.exp(-dtSec * 6.0);
        camera.position.lerp(desiredCamPos, lerpAlpha);
        camTarget.y += (camPose.targetY - camTarget.y) * lerpAlpha;
        if (Math.abs(camera.fov - camPose.fov) > 0.05) {
          camera.fov += (camPose.fov - camera.fov) * lerpAlpha;
          camera.updateProjectionMatrix();
        }
        camera.lookAt(camTarget);

        // Update Huke NPR uniforms
        if (hukeRef.current) {
          const hukeState = computeHukeUniformState({
            personaId: props.personaId,
            isThinking: props.isThinking,
            isGlitching: isGlitchingNow,
            voiceAmp: behaviorFrame.voiceAmp,
            timeSec: elapsedSec,
          });
          hukeRef.current.update(hukeState, elapsedSec, camera.position.distanceTo(camTarget));
        }

        renderer.render(scene, camera);
      } else {
        renderer.clear();
      }

      rafId = window.requestAnimationFrame(tick);
    };

    const scheduleLoop = () => {
      if (disposed || document.hidden || rafId !== null) return;
      lastFrameMs = performance.now();
      rafId = window.requestAnimationFrame(tick);
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        if (rafId !== null) {
          window.cancelAnimationFrame(rafId);
          rafId = null;
        }
      } else {
        lastActivityMs = performance.now();
        scheduleLoop();
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    scheduleLoop();

    return () => {
      disposed = true;
      onHitTestRegister?.(null);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);

      hukeRef.current?.dispose();
      hukeRef.current = null;
      mixerRef.current?.stopAllAction();
      mixerRef.current = null;
      activeActionRef.current = null;
      if (vrmRef.current) {
        scene.remove(vrmRef.current.scene);
        VRMUtils.deepDispose(vrmRef.current.scene);
        vrmRef.current = null;
      }
      raycastMeshesRef.current = [];
      allExpressionNamesRef.current = [];
      renderer.dispose();
    };
  }, [onHitTestRegister]);

  // Load/swap active .vrm model (VRM 0.x & VRM 1.0)
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    const cleanupCurrent = () => {
      hukeRef.current?.dispose();
      hukeRef.current = null;
      mixerRef.current?.stopAllAction();
      mixerRef.current = null;
      activeActionRef.current = null;
      if (vrmRef.current) {
        scene.remove(vrmRef.current.scene);
        VRMUtils.deepDispose(vrmRef.current.scene);
        vrmRef.current = null;
      }
      capabilityRef.current = null;
      allExpressionNamesRef.current = [];
      raycastMeshesRef.current = [];
      worldBoxRef.current.makeEmpty();
      setModelMeta(null);
    };

    if (!activeModelUrl) {
      cleanupCurrent();
      setLoadingModel(false);
      setLoadError(null);
      return;
    }

    let cancelled = false;
    setLoadingModel(true);
    setLoadError(null);

    const loader = new GLTFLoader();
    loader.crossOrigin = 'anonymous';
    loader.register((parser) => new VRMLoaderPlugin(parser));

    loader
      .loadAsync(activeModelUrl)
      .then((gltf) => {
        if (cancelled) {
          VRMUtils.deepDispose(gltf.scene);
          return;
        }
        const vrm = gltf.userData.vrm as VRM | undefined;
        if (!vrm) {
          VRMUtils.deepDispose(gltf.scene);
          throw new Error('Loaded file does not contain a valid VRM payload.');
        }

        cleanupCurrent();

        // 1. Safe VRMUtils optimizations BEFORE Huke shader patch
        //    (Skip combineSkeletons so VRoid SpringBone colliders and coat skinning stay intact)
        try {
          VRMUtils.combineMorphs(vrm);
        } catch {
          // Safe fallback if morph targets are already merged
        }
        VRMUtils.rotateVRM0(vrm);

        const metaVersion =
          (vrm.meta as { metaVersion?: string } | undefined)?.metaVersion === '1' ? '1' : '0';
        metaVersionRef.current = metaVersion;

        vrm.scene.traverse((obj) => {
          obj.frustumCulled = false;
        });

        scene.add(vrm.scene);
        proceduralQuatCacheRef.current.clear();
        vrm.humanoid?.resetNormalizedPose();
        applyProceduralPoseSlerp(
          vrm,
          metaVersion,
          latestPropsRef.current.pose,
          'idle',
          0,
          0,
          0,
          1.0,
          proceduralQuatCacheRef.current,
          new THREE.Euler(),
          new THREE.Quaternion(),
        );
        vrm.update(0);
        vrm.springBoneManager?.reset();
        vrm.scene.updateMatrixWorld(true);

        // 2. Attach LookAt target & compute humanoid landmarks + Box3
        if (vrm.lookAt && lookAtTargetRef.current) {
          vrm.lookAt.target = lookAtTargetRef.current;
        }
        const landmarks = extractBoneLandmarks(vrm);
        landmarksRef.current = landmarks;

        const meshes: THREE.Object3D[] = [];
        vrm.scene.traverse((obj) => {
          if ((obj as THREE.Mesh).isMesh) meshes.push(obj);
        });
        raycastMeshesRef.current = meshes;
        worldBoxRef.current.setFromObject(vrm.scene).expandByScalar(0.06);

        // 3. Detect VRM 0.x vs 1.0 & ARKit-52 vs 5-viseme capability
        const exprNames = vrm.expressionManager
          ? vrm.expressionManager.expressions.map((e) => e.expressionName)
          : [];
        allExpressionNamesRef.current = exprNames;
        const cap = detectVrmExpressionCapability(exprNames);
        capabilityRef.current = cap;

        // 4. Apply Huke NPR Shader AFTER VRMUtils
        const camPose = computeVrmCameraFraming(
          latestPropsRef.current.activeFraming,
          landmarks,
          latestPropsRef.current.isFloating,
        );
        const hukeState = computeHukeUniformState({
          personaId: latestPropsRef.current.personaId,
          timeSec: 0,
        });
        hukeRef.current = applyHukeShaderToVrm(vrm, hukeState, camPose.distance);

        // 5. Initialize AnimationMixer for .vrma clips
        mixerRef.current = new THREE.AnimationMixer(vrm.scene);
        vrmRef.current = vrm;

        const spec = metaVersion === '1' ? 'VRM 1.0' : 'VRM 0.x';
        const activeEntry = vrmStatus?.models.find((m) => m.id === vrmStatus.active_model_id);
        setModelMeta({
          spec,
          arkit: cap.hasArkit,
          name: activeEntry?.display_name || personaName,
        });
        setLoadingModel(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setLoadingModel(false);
        setLoadError(err instanceof Error ? err.message : 'Failed to load VRM avatar.');
      });

    return () => {
      cancelled = true;
    };
  }, [activeModelUrl]);

  // Load & crossfade (0.5 s) active .vrma animation clip
  useEffect(() => {
    const vrm = vrmRef.current;
    const mixer = mixerRef.current;
    if (!vrm || !mixer) return;

    if (!activeAnimUrl) {
      if (activeActionRef.current) {
        activeActionRef.current.fadeOut(VRMA_CROSSFADE_SEC);
        activeActionRef.current = null;
      }
      mixer.stopAllAction();
      proceduralQuatCacheRef.current.clear();
      vrm.humanoid?.resetNormalizedPose();
      vrm.springBoneManager?.reset();
      return;
    }

    let cancelled = false;
    const loader = new GLTFLoader();
    loader.crossOrigin = 'anonymous';
    loader.register((parser) => new VRMAnimationLoaderPlugin(parser));

    loader
      .loadAsync(activeAnimUrl)
      .then((gltf) => {
        if (cancelled || !vrmRef.current || !mixerRef.current) return;
        const vrmAnimations = gltf.userData.vrmAnimations as VRMAnimation[] | undefined;
        const firstAnim = vrmAnimations?.[0];
        if (!firstAnim) return;

        const clip = createVRMAnimationClip(firstAnim, vrmRef.current);
        stabilizeVrmaClipRoot(clip, vrmRef.current);

        const inferredMode = inferVrmaLoopMode(activeAnimDisplayName, clip.duration);
        vrmaLoopModeRef.current = inferredMode;
        setVrmaLoopMode(inferredMode);

        // Reset residual normalized pose before crossfade if coming from procedural idle
        if (!activeActionRef.current) {
          vrmRef.current.humanoid?.resetNormalizedPose();
        }

        const nextAction = mixerRef.current.clipAction(clip);
        nextAction.reset();
        if (inferredMode === 'loop') {
          nextAction.clampWhenFinished = false;
          nextAction.setLoop(THREE.LoopRepeat, Infinity);
        } else {
          nextAction.setLoop(THREE.LoopOnce, 1);
          nextAction.clampWhenFinished = true;
        }
        nextAction.fadeIn(VRMA_CROSSFADE_SEC);
        nextAction.play();

        if (activeActionRef.current && activeActionRef.current !== nextAction) {
          activeActionRef.current.fadeOut(VRMA_CROSSFADE_SEC);
        }
        activeActionRef.current = nextAction;
      })
      .catch((err) => {
        if (!cancelled) {
          console.warn('[VrmAvatarStage] Failed loading .vrma clip:', err);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeAnimUrl, activeAnimDisplayName, modelMeta, vrmaReplayNonce]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    pointerRef.current.x = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
    pointerRef.current.y = -(((e.clientY - rect.top) / rect.height - 0.5) * 2);
    pointerRef.current.activeUntilMs = performance.now() + 1800;
  };

  const handlePointerLeave = () => {
    pointerRef.current.x = 0;
    pointerRef.current.y = 0;
  };

  // Full THREE.Raycaster on click -> maps into the 7 canonical TouchZones
  const handleStageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const vrm = vrmRef.current;
    const camera = cameraObjRef.current;
    const canvas = canvasRef.current;
    const meshes = raycastMeshesRef.current;
    if (!vrm || !camera || !canvas || meshes.length === 0) return;

    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1,
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, camera);
    const hits = raycaster.intersectObjects(meshes, false);
    if (hits.length === 0) return;

    const freshLandmarks = extractBoneLandmarks(vrm);
    landmarksRef.current = freshLandmarks;
    const zone = classifyVrmTouchZone(hits[0].point, hits[0].object.name, freshLandmarks);
    behaviorEngineRef.current?.triggerTouch(zone, latestPropsRef.current.affectState);
  };

  if (isFloating) {
    return (
      <div
        ref={containerRef}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        onClick={handleStageClick}
        className={`relative w-full h-full flex items-center justify-center overflow-hidden select-none bg-transparent ${className}`}
      >
        <canvas ref={canvasRef} className="w-full h-full block bg-transparent" />
        {(!activeModelUrl || contextLost || loadError) && (
          <div
            data-companion-opaque="true"
            className="absolute w-24 h-24 sm:w-32 sm:h-32 rounded-full bg-[#09090b]/92 border-2 border-orange-400/90 shadow-[0_8px_28px_rgba(0,0,0,0.92)] flex flex-col items-center justify-center gap-1 text-center"
          >
            <OpenAmadeusMark showDockAccent className="w-12 h-12 sm:w-16 sm:h-16" title="OpenAmadeus" />
            <span className="text-[9px] text-amber-200 uppercase tracking-widest">VRM 3D</span>
          </div>
        )}
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      onPointerMove={handlePointerMove}
      onPointerLeave={handlePointerLeave}
      onClick={handleStageClick}
      className={`relative w-full h-full flex flex-col items-center justify-center overflow-hidden select-none ${className}`}
    >
      {/* Corner Optical Reticles (+) */}
      <div className="absolute top-2.5 left-2.5 w-3 h-3 border-t border-l border-orange-500/50 pointer-events-none z-20" />
      <div className="absolute top-2.5 right-2.5 w-3 h-3 border-t border-r border-orange-500/50 pointer-events-none z-20" />
      <div className="absolute bottom-2.5 left-2.5 w-3 h-3 border-b border-l border-orange-500/50 pointer-events-none z-20" />
      <div className="absolute bottom-2.5 right-2.5 w-3 h-3 border-b border-r border-orange-500/50 pointer-events-none z-20" />

      {/* Top Camera + VRM Spec + VRMA Loop/Replay Controls */}
      <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-30 w-[calc(100%-1.5rem)] flex flex-wrap items-center justify-center gap-1.5 sm:gap-2">
        <button
          type="button"
          onClick={(ev) => {
            ev.stopPropagation();
            handleCycleCamera();
          }}
          title={tSprite.toggleCameraTitle}
          className="copper-capsule flex items-center gap-1.5 px-2.5 sm:px-3 py-1 text-[9px] sm:text-[10px] font-mono text-amber-200 hover:text-white whitespace-nowrap"
        >
          <Camera className="w-3 h-3 text-orange-400 shrink-0" />
          <span className="engraved-serif font-bold tracking-wider">
            {cameraMode === 'auto'
              ? `AUTO · ${activeFraming.toUpperCase()}`
              : activeFraming.toUpperCase()}
          </span>
        </button>

        {modelMeta && (
          <span className="px-2 py-1 bg-black/75 border border-amber-900/60 text-[9px] font-mono text-amber-200/90 uppercase tracking-wider">
            {modelMeta.spec} · {modelMeta.arkit ? 'ARKit-52' : '5 Visemes'}
          </span>
        )}

        {activeAnimUrl && modelMeta && (
          <>
            <button
              type="button"
              onClick={(ev) => {
                ev.stopPropagation();
                handleToggleVrmaLoop();
              }}
              className="copper-capsule flex items-center gap-1 px-2 py-1 text-[9px] font-mono text-amber-200 hover:text-white"
              title="Alternar Loop / 1x (Manter Pose)"
            >
              <Repeat className="w-3 h-3 text-orange-400 shrink-0" />
              <span>{vrmaLoopMode === 'loop' ? 'LOOP' : '1X HOLD'}</span>
            </button>
            <button
              type="button"
              onClick={(ev) => {
                ev.stopPropagation();
                setVrmaReplayNonce((n) => n + 1);
              }}
              className="copper-capsule flex items-center gap-1 px-2 py-1 text-[9px] font-mono text-amber-200 hover:text-white"
              title="Reiniciar animação .vrma"
            >
              <RotateCcw className="w-3 h-3 text-orange-400 shrink-0" />
            </button>
          </>
        )}
      </div>

      {/* Concentric Clockwork Astrolabe Rings behind the 3D VRM */}
      <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
        <svg className="w-52 h-52 sm:w-72 sm:h-72 md:w-80 md:h-80 spin-cw-slow opacity-20" viewBox="0 0 260 260">
          <circle cx="130" cy="130" r="120" fill="none" stroke="#f97316" strokeWidth="1" strokeDasharray="8 4" />
          <circle cx="130" cy="130" r="102" fill="none" stroke="#fbbf24" strokeWidth="0.75" />
        </svg>
      </div>

      {/* 3D WebGL VRM Canvas */}
      <canvas ref={canvasRef} className="relative z-10 w-full h-full block bg-transparent" />

      {/* Loading / Empty / Error Overlay */}
      {loadingModel && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-black/45 pointer-events-none">
          <Loader2 className="w-7 h-7 animate-spin text-orange-400" />
          <span className="text-[11px] font-mono text-amber-200 tracking-wider">LOADING VRM...</span>
        </div>
      )}

      {!loadingModel && (!activeModelUrl || contextLost || loadError) && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center p-6 text-center gap-3">
          <div className="w-16 h-16 rounded-full bg-black/80 border border-orange-500/60 flex items-center justify-center shadow-[0_0_28px_rgba(249,115,22,0.28)]">
            <Box className="w-7 h-7 text-orange-400" />
          </div>
          <div className="space-y-1 max-w-xs">
            <div className="engraved-serif text-xs font-bold text-amber-100 tracking-wider uppercase">
              {loadError ? 'VRM LOAD ERROR' : contextLost ? 'WEBGL CONTEXT LOST' : '3D VRM STAGE (WIP)'}
            </div>
            <p className="text-[11px] font-sans text-zinc-400 leading-snug">
              {loadError || ui.settingsModal.displaySec.vrmEmptyHint}
            </p>
          </div>
          {onOpenSpritesSetup && (
            <button
              type="button"
              onClick={(ev) => {
                ev.stopPropagation();
                onOpenSpritesSetup();
              }}
              className="copper-capsule inline-flex items-center gap-1.5 px-3.5 py-1.5 text-[11px] font-mono text-amber-100 hover:text-white"
            >
              <Upload className="w-3.5 h-3.5 text-orange-400" />
              <span>{ui.settingsModal.displaySec.vrmImportBtn}</span>
            </button>
          )}
        </div>
      )}

      {isProcessing && (
        <div className="absolute inset-x-0 h-16 bg-gradient-to-b from-transparent via-orange-500/15 to-transparent animate-pulse pointer-events-none z-20" />
      )}
      {scanlines && <div className="absolute inset-0 crt-scanlines pointer-events-none z-20" />}
      <div className="absolute inset-0 pointer-events-none z-20 shadow-[inset_0_0_85px_rgba(0,0,0,0.88)]" />
    </div>
  );
});

export default VrmAvatarStage;
