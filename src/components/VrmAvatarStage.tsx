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
import { SecondOrderDynamics } from '../services/avatar/secondOrderDynamics';
import { createExternalMouthSpeechFrame } from '../services/avatar/speechToFaceDriver';
import { OpenAniMotionClient } from '../services/avatar/openAniClient';
import { OpenAniRetargeter } from '../services/avatar/openAniRetargeter';
import { SpringBoneStabilizer } from '../services/avatar/springBoneStabilizer';
import {
  buildAutoRigMetricsFromProfile,
  type VrmAutoRigMetrics,
} from '../services/avatar/vrmAutoRigMetrics';
import {
  BODY_STANCE_IDS,
  PROCEDURAL_VRM_BONE_NAMES,
  type BodyStanceId,
} from '../services/avatar/vrmBodyStances';
import type { ArmSide } from '../services/avatar/vrmArmIk';
import {
  VrmLivingBodyEngine,
  type BeatGestureArchetype,
  type LivingBodyStepInput,
  type NeuralBodyOverlayInput,
} from '../services/avatar/vrmLivingBodyEngine';
import {
  arbitrateVrmExpressionWeights,
  detectVrmExpressionCapability,
  type VrmExpressionCapability,
} from '../services/avatar/vrmExpressionMapper';
import {
  computeHukeUniformState,
  resolveDefaultVrmHukeEnabled,
} from '../services/avatar/vrmHukeConfig';
import { applyHukeShaderToVrm, type HukeShaderController } from '../services/avatar/vrmHukeShader';
import {
  disposeVrmHandle,
  prepareLoadedVrm,
  type ManagedVrmHandle,
} from '../services/avatar/vrmLifecycleManager';
import {
  computeAdditiveBreathingDeltas,
  guardVrmaUpperArmZ,
  inferVrmaLoopMode,
  isNonHumanoidVrmaTrackName,
  type VrmaLoopMode,
} from '../services/avatar/vrmPoseHelper';
import {
  computeVrmaBoneBlendWeight,
  VRMA_DEFAULT_CROSSFADE_SEC,
  VRMA_ONESHOT_EVENT,
  VrmaStateMachine,
  type VrmaClipDescriptor,
  type VrmaOneShotEventDetail,
} from '../services/avatar/vrmaStateMachine';
import { clamp01, clampRange, type AvatarActivityState } from '../services/avatar/types';
import {
  classifyVrmTouchZone,
  computeVrmCameraFraming,
  computeVrmTargetFps,
  FLOATING_HOVER_RAYCAST_THROTTLE_MS,
  VRM_CAMERA_FOV_DEG,
  type VrmBoneLandmarks,
} from '../services/avatar/vrmRaycastZones';
import { isVrmTelemetryEnabled, VrmTelemetryCollector } from '../services/avatar/vrmTelemetry';
import { BACKEND_URL, BackendService, type VrmAssetsStatusSnapshot } from '../services/backendService';
import { SpeechService } from '../services/speechService';
import type { CameraFraming, CameraMode } from '../types/amadeus';
import type { AvatarStageProps } from '../types/avatar';
import { OpenAmadeusMark } from './OpenAmadeusBrand';

const CAMERA_CYCLE: CameraMode[] = ['auto', 'closeup', 'medium', 'full'];
const VRMA_CROSSFADE_SEC = VRMA_DEFAULT_CROSSFADE_SEC;
const VRMA_AUTO_MODE_STORAGE_KEY = 'amadeus_vrma_auto_mode';
const VRMA_AUTO_MODE_EVENT = 'amadeus:vrma-mode-changed';
const DEFAULT_AUTO_RIG_METRICS = buildAutoRigMetricsFromProfile();

function applyAdditiveBoneEuler(
  humanoid: NonNullable<VRM['humanoid']>,
  boneName: VRMHumanBoneName,
  delta: { x: number; y: number; z: number },
  tmpEuler: THREE.Euler,
  tmpQuat: THREE.Quaternion,
): void {
  const node = humanoid.getNormalizedBoneNode(boneName);
  if (!node) return;
  tmpEuler.set(delta.x, delta.y, delta.z, 'YXZ');
  tmpQuat.setFromEuler(tmpEuler);
  node.quaternion.multiply(tmpQuat);
}

function readVrmaAutoMode(): boolean {
  try {
    return localStorage.getItem(VRMA_AUTO_MODE_STORAGE_KEY) === 'true';
  } catch {
    return false;
  }
}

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

/** Strips non-body tracks (expressions/lookAt) and keeps .vrma root hips centered on X/Z. */
function stabilizeVrmaClipRoot(clip: THREE.AnimationClip, vrm: VRM): void {
  clip.tracks = clip.tracks.filter((track) => !isNonHumanoidVrmaTrackName(track.name));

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
  vrmHukeStyle,
  experimentalNeuralMotion = false,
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
  const [modelMeta, setModelMeta] = useState<{
    spec: string;
    arkit: boolean;
    arkitCount?: number;
    name: string;
  } | null>(null);
  const [vrmaLoopMode, setVrmaLoopMode] = useState<VrmaLoopMode>('once');
  const [vrmaReplayNonce, setVrmaReplayNonce] = useState(0);
  const [devDebugStateText, setDevDebugStateText] = useState<string>('');
  const devDebugEnabled =
    import.meta.env.DEV &&
    typeof window !== 'undefined' &&
    window.location.search.includes('vrm_debug=1');

  const [uncontrolledCameraMode, setUncontrolledCameraMode] = useState<CameraMode>(() => {
    try {
      const saved = localStorage.getItem('amadeus_default_camera');
      return saved === 'closeup' || saved === 'medium' || saved === 'full' ? saved : 'medium';
    } catch {
      return 'medium';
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

  const effectiveHukeEnabled =
    typeof vrmHukeStyle === 'boolean' ? vrmHukeStyle : resolveDefaultVrmHukeEnabled(personaId);

  // Imperative refs consumed inside the 60/24/0 FPS rAF loop (zero React re-render churn)
  const latestPropsRef = useRef({
    emotion,
    pose,
    activeFraming,
    personaId,
    hukeEnabled: effectiveHukeEnabled,
    experimentalNeuralMotion,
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
    hukeEnabled: effectiveHukeEnabled,
    experimentalNeuralMotion,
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
  const vrmaStateMachineRef = useRef<VrmaStateMachine | null>(null);
  if (!vrmaStateMachineRef.current) {
    vrmaStateMachineRef.current = new VrmaStateMachine({
      crossfadeSec: VRMA_CROSSFADE_SEC,
      seed: 1048596,
    });
  }
  const springStabilizerRef = useRef<SpringBoneStabilizer | null>(null);
  if (!springStabilizerRef.current) {
    springStabilizerRef.current = new SpringBoneStabilizer();
  }
  const telemetryRef = useRef<VrmTelemetryCollector | null>(null);
  if (!telemetryRef.current) {
    telemetryRef.current = new VrmTelemetryCollector(isVrmTelemetryEnabled());
  }
  const livingBodyEngineRef = useRef<VrmLivingBodyEngine | null>(null);
  if (!livingBodyEngineRef.current) {
    livingBodyEngineRef.current = new VrmLivingBodyEngine(1048596);
  }
  const autoRigMetricsRef = useRef<VrmAutoRigMetrics | null>(null);
  const openAniRetargeterRef = useRef<OpenAniRetargeter | null>(null);
  if (!openAniRetargeterRef.current) {
    openAniRetargeterRef.current = new OpenAniRetargeter();
  }
  const openAniClientRef = useRef<OpenAniMotionClient | null>(null);

  const pointerRef = useRef({ x: 0, y: 0, activeUntilMs: 0 });
  const glitchUntilMsRef = useRef(0);
  const managedVrmRef = useRef<ManagedVrmHandle | null>(null);
  const vrmRef = useRef<VRM | null>(null);
  const baseYawRef = useRef<number>(0);
  const metaVersionRef = useRef<string>('1');
  const capabilityRef = useRef<VrmExpressionCapability | null>(null);
  const allExpressionNamesRef = useRef<string[]>([]);
  const hukeRef = useRef<HukeShaderController | null>(null);
  const mixerRef = useRef<THREE.AnimationMixer | null>(null);
  const activeActionRef = useRef<THREE.AnimationAction | null>(null);
  const activeClipIdRef = useRef<string | null>(null);
  const desiredClipIdRef = useRef<string | null>(null);
  const vrmaClipCacheRef = useRef<Map<string, THREE.AnimationClip>>(new Map());
  const vrmaLoadingIdsRef = useRef<Set<string>>(new Set());
  const vrmaBlendWeightRef = useRef<number>(0);
  const pinnedAnimIdRef = useRef<string | null>(null);
  const vrmaAutoModeRef = useRef<boolean>(readVrmaAutoMode());
  const vrmaLoopModeRef = useRef<VrmaLoopMode>('loop');
  const cameraSnapPendingRef = useRef<boolean>(true);
  const prevSpeakingRef = useRef<boolean>(false);
  const landmarksRef = useRef<VrmBoneLandmarks>({});
  const raycastMeshesRef = useRef<THREE.Object3D[]>([]);
  const worldBoxRef = useRef<THREE.Box3>(new THREE.Box3());
  const cameraObjRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const lookAtTargetRef = useRef<THREE.Object3D | null>(null);
  const debugCameraYawRadRef = useRef<number>(0);
  const debugActivityStateRef = useRef<AvatarActivityState | null>(null);

  // Trigger brief Amadeus holographic micro-glitch burst on memoryPulse or barge-in
  useEffect(() => {
    if (!memoryPulse) return;
    glitchUntilMsRef.current = performance.now() + 260;
  }, [memoryPulse]);

  useEffect(() => {
    if (!bargeInNonce) return;
    glitchUntilMsRef.current = performance.now() + 220;
    openAniClientRef.current?.cancel(bargeInNonce);
    openAniRetargeterRef.current?.reset(true);
  }, [bargeInNonce]);

  // Unified MotionBroker loopback WebSocket (wav2arkit_cpu faceOnly + opt-in OpenANI-1; disabled on FloatingCompanion mirror)
  useEffect(() => {
    if (externalMouthState !== undefined) {
      openAniClientRef.current?.dispose();
      openAniClientRef.current = null;
      openAniRetargeterRef.current?.reset(true);
      SpeechService.setCallableLipsyncSuspended(false);
      return;
    }
    const retargeter = openAniRetargeterRef.current!;
    const resumeCallableLipsync = () => {
      SpeechService.setCallableLipsyncSuspended(false);
    };
    const client = new OpenAniMotionClient(
      (packet) => {
        retargeter.pushPacket(packet);
        if (Array.isArray(packet.arkit_52) && packet.arkit_52.length > 0) {
          // Pause callable-lipsync only while MotionBroker is actively delivering ARKit-52 frames
          SpeechService.setCallableLipsyncSuspended(true);
        }
      },
      (status) => {
        const active =
          Boolean(status.installed) &&
          status.mode !== 'off' &&
          status.recommended_device !== 'disabled' &&
          status.active_provider !== 'none';
        if (!active) {
          resumeCallableLipsync();
        }
      },
      () => {
        // Immediate fallback to callable-lipsync if the MotionBroker stream disconnects or errors
        resumeCallableLipsync();
      },
    );
    openAniClientRef.current = client;
    client.setEnabled(true);

    const unsubPcm = SpeechService.addPcmScheduleListener((pcm, sr, startSec) => {
      client.pushScheduledPcm(pcm, sr, startSec);
    });
    const unsubReset = SpeechService.addStreamResetListener(() => {
      client.cancel(latestPropsRef.current.bargeInNonce);
      retargeter.reset(false);
    });

    return () => {
      unsubPcm();
      unsubReset();
      client.dispose();
      if (openAniClientRef.current === client) {
        openAniClientRef.current = null;
      }
      retargeter.reset(true);
      resumeCallableLipsync();
    };
  }, [experimentalNeuralMotion, externalMouthState]);

  // Flush trailing short PCM window (< 160 ms) when speech ends under experimental OpenANI-1
  useEffect(() => {
    if (prevSpeakingRef.current && !isSpeaking) {
      openAniClientRef.current?.flushTail();
    }
    prevSpeakingRef.current = isSpeaking;
  }, [isSpeaking]);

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

  // Sync imported .vrma library into VrmaStateMachine (respecting persisted slot_tag, manual pinned clip & Procedural Idle)
  const vrmStatusRef = useRef<VrmAssetsStatusSnapshot | null>(null);
  vrmStatusRef.current = vrmStatus;

  useEffect(() => {
    const descriptors: VrmaClipDescriptor[] = (vrmStatus?.animations || []).map((a) => ({
      id: a.id,
      displayName: a.display_name,
      url: `${BACKEND_URL}${a.url}`,
      tag: a.slot_tag ?? null,
    }));
    vrmaStateMachineRef.current?.setClips(descriptors);
    pinnedAnimIdRef.current = vrmStatus?.active_animation_id ?? null;
    vrmaAutoModeRef.current = readVrmaAutoMode();
  }, [vrmStatus]);

  useEffect(() => {
    const onModeChanged = () => {
      vrmaAutoModeRef.current = readVrmaAutoMode();
    };
    const onOneShot = (ev: Event) => {
      const detail = (ev as CustomEvent<VrmaOneShotEventDetail>).detail;
      const clipId = detail?.clipId;
      if (!clipId || !vrmRef.current) return;
      const cached = vrmaClipCacheRef.current.get(clipId);
      if (cached) {
        const dur = detail.durationSec ?? Math.max(0.6, cached.duration || 1.2);
        vrmaStateMachineRef.current?.triggerOneShot(clipId, dur);
        return;
      }
      const entry = vrmStatusRef.current?.animations.find((a) => a.id === clipId);
      if (!entry) return;
      requestVrmaClipTransitionRef.current(
        {
          id: entry.id,
          displayName: entry.display_name,
          url: `${BACKEND_URL}${entry.url}`,
          tag: entry.slot_tag ?? null,
        },
        VRMA_CROSSFADE_SEC,
        false,
        false,
        true,
        detail.durationSec,
      );
    };
    window.addEventListener(VRMA_AUTO_MODE_EVENT, onModeChanged);
    window.addEventListener(VRMA_ONESHOT_EVENT, onOneShot);
    return () => {
      window.removeEventListener(VRMA_AUTO_MODE_EVENT, onModeChanged);
      window.removeEventListener(VRMA_ONESHOT_EVENT, onOneShot);
    };
  }, []);

  // Dev-only visual calibration hook for inspecting all 8 stances, beats, and 3/4 camera views
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    const debugApi = {
      listStances: () => BODY_STANCE_IDS,
      setStance: (stanceId: BodyStanceId | null, opts?: { mirrored?: boolean; snap?: boolean }) => {
        livingBodyEngineRef.current?.setDebugStance(
          stanceId,
          opts,
          autoRigMetricsRef.current ?? DEFAULT_AUTO_RIG_METRICS,
          metaVersionRef.current,
        );
        debugActivityStateRef.current =
          stanceId === 'thinking_chin'
            ? 'thinking'
            : stanceId === 'energetic_open'
              ? 'speaking'
              : stanceId
                ? 'idle'
                : null;
      },
      triggerBeat: (archetype?: BeatGestureArchetype, side?: ArmSide) => {
        debugActivityStateRef.current = 'speaking';
        livingBodyEngineRef.current?.triggerDebugBeat(archetype, side);
      },
      setCameraMode: (mode: CameraMode) => {
        if (onChangeCameraMode) {
          onChangeCameraMode(mode);
        } else {
          setUncontrolledCameraMode(mode);
        }
        cameraSnapPendingRef.current = true;
      },
      setCameraYawDeg: (deg: number) => {
        debugCameraYawRadRef.current = clampRange(deg, -75, 75) * (Math.PI / 180);
        cameraSnapPendingRef.current = true;
      },
      clear: () => {
        debugActivityStateRef.current = null;
        debugCameraYawRadRef.current = 0;
        cameraSnapPendingRef.current = true;
        livingBodyEngineRef.current?.setDebugStance(null);
      },
      getState: () => {
        const frame = livingBodyEngineRef.current?.getLastFrame();
        return {
          metaVersion: metaVersionRef.current,
          hasVrm: Boolean(vrmRef.current),
          activeStanceId: frame?.activeStanceId ?? null,
          stanceMirrored: frame?.stanceMirrored ?? false,
          beatActive: frame?.beatActive ?? false,
          metrics: autoRigMetricsRef.current,
          leftWristPos: frame?.stance.leftWristPos ?? null,
          rightWristPos: frame?.stance.rightWristPos ?? null,
          leftElbowPos: frame?.stance.leftElbowPos ?? null,
          rightElbowPos: frame?.stance.rightElbowPos ?? null,
          leftWristEuler: frame?.stance.leftWristEuler ?? null,
          rightWristEuler: frame?.stance.rightWristEuler ?? null,
        };
      },
    };
    const win = window as unknown as Record<string, unknown>;
    win.__AMADEUS_VRM_DEBUG__ = debugApi;
    return () => {
      if (win.__AMADEUS_VRM_DEBUG__ === debugApi) {
        delete win.__AMADEUS_VRM_DEBUG__;
      }
    };
  }, [onChangeCameraMode]);

  const activeModelUrl = vrmStatus?.active_model_url
    ? `${BACKEND_URL}${vrmStatus.active_model_url}`
    : null;
  const activeAnimUrl = vrmStatus?.active_animation_url
    ? `${BACKEND_URL}${vrmStatus.active_animation_url}`
    : null;

  /** Activates a cached or freshly loaded THREE.AnimationClip with 0.45 s crossFadeFrom (never popping). */
  const activateVrmaClip = (
    clipDesc: VrmaClipDescriptor,
    clip: THREE.AnimationClip,
    crossfadeSec: number,
    isPinned: boolean,
    forceReplay = false,
    isOneShot = false,
  ) => {
    const vrm = vrmRef.current;
    const mixer = mixerRef.current;
    if (!vrm || !mixer) return;
    if (!forceReplay && desiredClipIdRef.current !== clipDesc.id) return;

    const prevAction = activeActionRef.current;
    if (!forceReplay && activeClipIdRef.current === clipDesc.id && prevAction) {
      return;
    }

    const mode: VrmaLoopMode = isOneShot
      ? 'once'
      : isPinned
        ? inferVrmaLoopMode(clipDesc.displayName, clip.duration)
        : 'loop';
    vrmaLoopModeRef.current = mode;
    setVrmaLoopMode(mode);

    const nextAction = mixer.clipAction(clip);
    nextAction.reset();
    nextAction.setEffectiveTimeScale(1);
    nextAction.setEffectiveWeight(1);
    if (mode === 'loop') {
      nextAction.clampWhenFinished = false;
      nextAction.setLoop(THREE.LoopRepeat, Infinity);
    } else {
      nextAction.setLoop(THREE.LoopOnce, 1);
      nextAction.clampWhenFinished = true;
    }
    nextAction.play();

    if (prevAction && prevAction !== nextAction) {
      nextAction.crossFadeFrom(prevAction, crossfadeSec, false);
    } else if (!prevAction) {
      nextAction.fadeIn(crossfadeSec);
    }
    activeActionRef.current = nextAction;
    activeClipIdRef.current = clipDesc.id;
  };

  const requestVrmaClipTransition = (
    clipDesc: VrmaClipDescriptor,
    crossfadeSec: number,
    isPinned: boolean,
    forceReplay = false,
    isOneShot = false,
    oneShotDurationSec?: number,
  ) => {
    const vrm = vrmRef.current;
    if (!vrm || !mixerRef.current) return;
    desiredClipIdRef.current = clipDesc.id;

    const cached = vrmaClipCacheRef.current.get(clipDesc.id);
    if (cached) {
      activateVrmaClip(clipDesc, cached, crossfadeSec, isPinned, forceReplay, isOneShot);
      return;
    }
    if (vrmaLoadingIdsRef.current.has(clipDesc.id)) return;

    vrmaLoadingIdsRef.current.add(clipDesc.id);
    const targetVrm = vrm;
    const loader = new GLTFLoader();
    loader.crossOrigin = 'anonymous';
    loader.register((parser) => new VRMAnimationLoaderPlugin(parser));

    loader
      .loadAsync(clipDesc.url)
      .then((gltf) => {
        vrmaLoadingIdsRef.current.delete(clipDesc.id);
        if (vrmRef.current !== targetVrm || !mixerRef.current) return;
        const vrmAnimations = gltf.userData.vrmAnimations as VRMAnimation[] | undefined;
        const firstAnim = vrmAnimations?.[0];
        if (!firstAnim) return;

        const clip = createVRMAnimationClip(firstAnim, targetVrm);
        stabilizeVrmaClipRoot(clip, targetVrm);
        vrmaClipCacheRef.current.set(clipDesc.id, clip);
        if (isOneShot) {
          vrmaStateMachineRef.current?.triggerOneShot(
            clipDesc.id,
            oneShotDurationSec ?? Math.max(0.6, clip.duration || 1.2),
          );
        }
        activateVrmaClip(clipDesc, clip, crossfadeSec, isPinned, forceReplay, isOneShot);
      })
      .catch((err) => {
        vrmaLoadingIdsRef.current.delete(clipDesc.id);
        console.warn('[VrmAvatarStage] Failed loading .vrma clip:', err);
      });
  };
  const requestVrmaClipTransitionRef = useRef(requestVrmaClipTransition);
  requestVrmaClipTransitionRef.current = requestVrmaClipTransition;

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
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.setClearColor(0x000000, 0);
    rendererRef.current = renderer;

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(VRM_CAMERA_FOV_DEG, 1, 0.1, 25);
    camera.position.set(0, 1.38, 1.52);
    cameraObjRef.current = camera;

    const lookAtTarget = new THREE.Object3D();
    lookAtTarget.position.set(0, 1.45, 2.0);
    scene.add(lookAtTarget);
    lookAtTargetRef.current = lookAtTarget;

    // Neutral MToon spec default: NoToneMapping + DirectionalLight(0xffffff, Math.PI)
    // + light neutral ambient (0.25) so non-MToon MeshStandardMaterial accessories stay legible.
    const keyLight = new THREE.DirectionalLight(0xffffff, Math.PI);
    keyLight.position.set(1.0, 2.0, 2.0);
    scene.add(keyLight);

    const rimCyanLight = new THREE.DirectionalLight(0x7dd3fc, 0);
    rimCyanLight.position.set(-1.8, 1.5, -1.6);
    scene.add(rimCyanLight);

    const ambientLight = new THREE.AmbientLight(0xffffff, 0.25);
    scene.add(ambientLight);

    let appliedHukeLighting: boolean | null = null;
    const syncLightingPreset = (hukeOn: boolean) => {
      if (appliedHukeLighting === hukeOn) return;
      appliedHukeLighting = hukeOn;
      if (hukeOn) {
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.02;
        keyLight.color.setHex(0xfff1e0);
        keyLight.intensity = 1.35;
        keyLight.position.set(1.2, 2.2, 2.0);
        rimCyanLight.intensity = 0.55;
        ambientLight.color.setHex(0xd4d4d8);
        ambientLight.intensity = 0.58;
      } else {
        renderer.toneMapping = THREE.NoToneMapping;
        renderer.toneMappingExposure = 1.0;
        keyLight.color.setHex(0xffffff);
        keyLight.intensity = Math.PI;
        keyLight.position.set(1.0, 2.0, 2.0);
        rimCyanLight.intensity = 0;
        ambientLight.color.setHex(0xffffff);
        ambientLight.intensity = 0.25;
      }
    };
    syncLightingPreset(latestPropsRef.current.hukeEnabled);

    const detachTelemetry = telemetryRef.current!.attachToWindow();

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
    const bodyYawDyn = new SecondOrderDynamics(2.6, 0.92, 0);
    const camTarget = new THREE.Vector3(0, 1.36, 0);
    const desiredCamPos = new THREE.Vector3(0, 1.38, 1.52);
    const tmpEuler = new THREE.Euler(0, 0, 0, 'YXZ');
    const tmpQuat = new THREE.Quaternion();
    const neuralOverlayScratch: NeuralBodyOverlayInput = {
      faceOnly: false,
      blendWeight: 0,
      boneQuaternions: undefined,
    };
    const livingInputScratch: LivingBodyStepInput = {
      metrics: DEFAULT_AUTO_RIG_METRICS,
      metaVersion: '1',
      activityState: 'idle',
      pose: 'default',
      affect: null,
      breathSignal: 0,
      voiceAmp: 0,
      speechFrame: null,
      headTargetDeg: undefined,
      spinePitchDeg: 0,
      spineYawDeg: 0,
      backchannel: null,
      userVoiceAmp: 0,
      bargeInNonce: 0,
      neuralOverlay: null,
    };

    const tick = (nowMs: number) => {
      if (disposed) return;
      rafId = null;

      if (document.hidden) {
        return;
      }

      const props = latestPropsRef.current;
      const isPointerActive = nowMs < pointerRef.current.activeUntilMs;
      const isGlitchingNow = nowMs < glitchUntilMsRef.current;
      const hasDebugOverride =
        import.meta.env.DEV && Boolean(livingBodyEngineRef.current?.hasDebugOverride());
      if (
        props.isSpeaking ||
        props.isListening ||
        props.isProcessing ||
        isPointerActive ||
        isGlitchingNow ||
        hasDebugOverride
      ) {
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

      const rawFrameMs = nowMs - lastRenderMs;
      const dtSec = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
      lastFrameMs = nowMs;
      lastRenderMs = nowMs;
      elapsedSec += dtSec;

      syncLightingPreset(props.hukeEnabled);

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

        // Step VrmaStateMachine (0 GB VRAM: idle pool + conversation states + transparent procedural fallback)
        const smStep = vrmaStateMachineRef.current!.step(
          {
            activityState: behaviorFrame.state,
            pose: props.pose,
            emotion: props.emotion,
            affect: props.affectState,
            pinnedClipId: pinnedAnimIdRef.current,
            autoEnabled: vrmaAutoModeRef.current,
          },
          dtSec,
        );

        if (smStep.clip) {
          if (desiredClipIdRef.current !== smStep.clip.id || !activeActionRef.current) {
            requestVrmaClipTransitionRef.current(
              smStep.clip,
              smStep.crossfadeSec,
              smStep.mode === 'pinned_vrma',
              smStep.oneShotActive,
              smStep.oneShotActive,
            );
          }
        } else if (desiredClipIdRef.current !== null || activeActionRef.current) {
          desiredClipIdRef.current = null;
          if (activeActionRef.current && vrmaBlendWeightRef.current > 0.05) {
            activeActionRef.current.fadeOut(smStep.crossfadeSec);
          }
        }

        const hasLoadedAction = Boolean(mixerRef.current && activeActionRef.current);
        const wantsVrma = Boolean(smStep.clip && hasLoadedAction);
        const rampRate = dtSec / Math.max(0.15, smStep.crossfadeSec);
        if (wantsVrma) {
          vrmaBlendWeightRef.current = Math.min(1, vrmaBlendWeightRef.current + rampRate);
        } else {
          vrmaBlendWeightRef.current = Math.max(0, vrmaBlendWeightRef.current - rampRate);
          if (vrmaBlendWeightRef.current <= 0.001 && activeActionRef.current) {
            mixerRef.current?.stopAllAction();
            activeActionRef.current = null;
            activeClipIdRef.current = null;
          }
        }

        const vrmaBlend = vrmaBlendWeightRef.current;
        const hasActiveVrma = hasLoadedAction && vrmaBlend > 0.001;
        const audioNowSec = SpeechService.getAudioCurrentTime();
        const hasMotionFrames =
          openAniRetargeterRef.current!.getBufferedFrameCount() > 0 ||
          Boolean(openAniClientRef.current?.isReady());
        const openAniSample =
          hasMotionFrames
            ? openAniRetargeterRef.current!.sample(audioNowSec * 1000, dtSec, metaVer === '0' ? '0' : '1')
            : null;

        // === STRICT rAF ORDER (1 -> 2 -> 3 -> 4) ===
        // 1. Living 3D Body Engine (IK + SecondOrderDynamics + beat gestures + anti-clipping)
        //    + optional masked .vrma regional blend (lowerBody preserves IK arms/torso).
        const neuralBodyActive = Boolean(
          openAniSample &&
          !openAniSample.faceOnly &&
          props.experimentalNeuralMotion &&
          openAniSample.blendWeight > 0.005,
        );
        const rigMetrics = autoRigMetricsRef.current ?? DEFAULT_AUTO_RIG_METRICS;
        const userVoiceAmp =
          props.isListening && props.externalMouthState === undefined
            ? SpeechService.getLatestUserVoiceAmp()
            : 0;
        if (neuralBodyActive && openAniSample) {
          neuralOverlayScratch.blendWeight = openAniSample.blendWeight;
          neuralOverlayScratch.boneQuaternions = openAniSample.boneQuaternions;
          livingInputScratch.neuralOverlay = neuralOverlayScratch;
        } else {
          livingInputScratch.neuralOverlay = null;
        }
        livingInputScratch.metrics = rigMetrics;
        livingInputScratch.metaVersion = metaVer;
        livingInputScratch.activityState =
          import.meta.env.DEV && debugActivityStateRef.current
            ? debugActivityStateRef.current
            : behaviorFrame.state;
        livingInputScratch.pose = props.pose;
        livingInputScratch.affect = props.affectState;
        livingInputScratch.breathSignal = behaviorFrame.posture.breath;
        livingInputScratch.voiceAmp = behaviorFrame.voiceAmp;
        livingInputScratch.speechFrame = speechFrame;
        livingInputScratch.headTargetDeg = behaviorFrame.head;
        livingInputScratch.spinePitchDeg = behaviorFrame.posture.spinePitchDeg;
        livingInputScratch.spineYawDeg = behaviorFrame.posture.spineYawDeg;
        livingInputScratch.backchannel = backchannelRef?.current ?? null;
        livingInputScratch.userVoiceAmp = userVoiceAmp;
        livingInputScratch.bargeInNonce = props.bargeInNonce;
        const livingFrame = livingBodyEngineRef.current!.step(livingInputScratch, dtSec);

        if (hasActiveVrma) {
          mixerRef.current!.update(dtSec);
          applyVrmaRuntimeGuards(vrm, metaVer, tmpEuler);
        }

        const h = vrm.humanoid;
        const torsoVrmaWeight = hasActiveVrma
          ? clamp01(vrmaBlend * smStep.regionWeights.torso)
          : 0;
        if (h) {
          // Deterministic per-bone regional blend: w = clamp01(vrmaBlend * regionWeight).
          // When w === 0 (e.g. arms/torso during a lowerBody .vrma), 100% livingQ applies.
          for (let i = 0; i < PROCEDURAL_VRM_BONE_NAMES.length; i++) {
            const boneName = PROCEDURAL_VRM_BONE_NAMES[i];
            const node = h.getNormalizedBoneNode(boneName);
            if (!node) continue;
            const w = hasActiveVrma
              ? clamp01(vrmaBlend * computeVrmaBoneBlendWeight(boneName, smStep.regionWeights))
              : 0;
            if (w >= 0.999) continue;
            const lq = livingFrame.stance.boneQuaternions[boneName];
            tmpQuat.set(lq[0], lq[1], lq[2], lq[3]);
            if (w <= 0.001) {
              node.quaternion.copy(tmpQuat);
            } else {
              node.quaternion.slerp(tmpQuat, 1 - w);
            }
          }

          if (neuralBodyActive && openAniSample) {
            const lowerVrmaW = hasActiveVrma
              ? clamp01(vrmaBlend * smStep.regionWeights.lowerBody)
              : 0;
            const hipW = openAniSample.blendWeight * (1 - lowerVrmaW);
            const hipsNode = h.getNormalizedBoneNode('hips');
            const restHips = h.normalizedRestPose?.hips?.position;
            if (hipsNode && restHips && hipW > 0.005) {
              hipsNode.position.set(
                restHips[0] + openAniSample.hipsOffset[0] * hipW,
                restHips[1] + openAniSample.hipsOffset[1] * hipW,
                restHips[2] + openAniSample.hipsOffset[2] * hipW,
              );
            }
          }
        }

        // 2. Additive head/neck (SecondOrderDynamics + backchannel nods) & Layer 1 ALMA breathing on .vrma torso
        if (h) {
          const headNode = h.getNormalizedBoneNode('head');
          const neckNode = h.getNormalizedBoneNode('neck');
          const upperChestNode = h.getNormalizedBoneNode('upperChest');

          if (torsoVrmaWeight <= 0.001) {
            upperChestNode?.quaternion.identity();
            neckNode?.quaternion.identity();
            headNode?.quaternion.identity();
          } else if (torsoVrmaWeight < 0.999) {
            tmpQuat.identity();
            upperChestNode?.quaternion.slerp(tmpQuat, 1 - torsoVrmaWeight);
            neckNode?.quaternion.slerp(tmpQuat, 1 - torsoVrmaWeight);
            headNode?.quaternion.slerp(tmpQuat, 1 - torsoVrmaWeight);
          }

          const headScale = 0.68 - 0.33 * torsoVrmaWeight;
          if (headNode) {
            tmpEuler.set(
              livingFrame.headDelta.x * headScale,
              livingFrame.headDelta.y * headScale,
              livingFrame.headDelta.z * headScale,
              'YXZ',
            );
            tmpQuat.setFromEuler(tmpEuler);
            headNode.quaternion.multiply(tmpQuat);
          }

          if (torsoVrmaWeight >= 0.5) {
            const breathDeltas = computeAdditiveBreathingDeltas(metaVer, behaviorFrame.posture.breath, true);
            applyAdditiveBoneEuler(h, 'spine', breathDeltas.spine, tmpEuler, tmpQuat);
            applyAdditiveBoneEuler(h, 'chest', breathDeltas.chest, tmpEuler, tmpQuat);
            applyAdditiveBoneEuler(h, 'leftShoulder', breathDeltas.leftShoulder, tmpEuler, tmpQuat);
            applyAdditiveBoneEuler(h, 'rightShoulder', breathDeltas.rightShoulder, tmpEuler, tmpQuat);
          } else if (neckNode) {
            const neckScale = 1 - torsoVrmaWeight;
            tmpEuler.set(
              livingFrame.neckDelta.x * neckScale,
              livingFrame.neckDelta.y * neckScale,
              livingFrame.neckDelta.z * neckScale,
              'YXZ',
            );
            tmpQuat.setFromEuler(tmpEuler);
            neckNode.quaternion.multiply(tmpQuat);
          }
        }

        // 3. Layer 5: T4 Facial Arbitration (ARKit-52 / 5 Visemes + VRoid presets + Blinks + Soft Ducking) & LookAt
        // Route OpenANI-1 named ARKit-52 speech/face channels through FacialArbitrator (keeping eyes/blinks on EyesAliveController)
        if (openAniSample && openAniSample.active && openAniSample.blendWeight > 0.01) {
          const fw = openAniSample.blendWeight;
          const arkit = openAniSample.arkit52;
          for (const k in arkit) {
            if (k.startsWith('eyeBlink') || k.startsWith('eyeLook')) continue;
            const key = k as keyof typeof behaviorFrame.blendshapes;
            const val = arkit[key];
            if (typeof val === 'number' && key in behaviorFrame.blendshapes) {
              behaviorFrame.blendshapes[key] =
                behaviorFrame.blendshapes[key] * (1 - fw) + val * fw;
            }
          }
        }
        const cap = capabilityRef.current;
        let eyelidLoad = 0;
        let mandibleLoad = 0;
        if (vrm.expressionManager && cap) {
          const { weights, metrics } = arbitrateVrmExpressionWeights(behaviorFrame, cap);
          const allNames = allExpressionNamesRef.current;
          for (let i = 0; i < allNames.length; i++) {
            const name = allNames[i];
            vrm.expressionManager.setValue(name, weights[name] ?? 0);
          }
          eyelidLoad = metrics.maxEyelidLoad;
          mandibleLoad = metrics.mandibleLoad;
        }
        if (vrm.lookAt && lookAtTargetRef.current) {
          const headY = landmarksRef.current.head?.y ?? 1.46;
          const gazeX = clampRange(
            behaviorFrame.gaze.normX + livingFrame.thinkingGazeOffset.normX,
            -1,
            1,
          );
          const gazeY = clampRange(
            behaviorFrame.gaze.normY + livingFrame.thinkingGazeOffset.normY,
            -1,
            1,
          );
          lookAtTargetRef.current.position.set(
            gazeX * 0.85,
            headY + gazeY * 0.45,
            2.2,
          );
        }

        // Azimuth lock at 0: apply subtle pointer parallax to bodyYaw via Layer 2 SecondOrderDynamics
        const lerpAlpha = 1 - Math.exp(-dtSec * 6.0);
        const targetBodyYaw = clampRange(pointerRef.current.x * 0.12, -0.14, 0.14);
        const smoothedBodyYaw = bodyYawDyn.step(dtSec, targetBodyYaw);
        vrm.scene.rotation.y = baseYawRef.current + smoothedBodyYaw;

        // 4. Fixed 60 Hz sub-stepped VRM frame update LAST (exact VRMCore + VRM order)
        const springPlan = springStabilizerRef.current!.stepVrmFrame(
          vrm,
          dtSec,
          elapsedSec,
          behaviorFrame.posture.hairSway,
        );

        // Smooth camera framing lerp (or immediate snap on model load; fixed FOV 30 deg, azimuth locked at X = 0)
        const camPose = computeVrmCameraFraming(
          props.activeFraming,
          landmarksRef.current,
          props.isFloating,
        );
        const dbgYaw = import.meta.env.DEV ? debugCameraYawRadRef.current : 0;
        if (dbgYaw !== 0) {
          desiredCamPos.set(
            Math.sin(dbgYaw) * camPose.distance,
            camPose.cameraY + pointerRef.current.y * 0.015,
            Math.cos(dbgYaw) * camPose.distance,
          );
        } else {
          desiredCamPos.set(
            0,
            camPose.cameraY + pointerRef.current.y * 0.015,
            camPose.distance,
          );
        }
        if (cameraSnapPendingRef.current) {
          camera.position.copy(desiredCamPos);
          camTarget.set(0, camPose.targetY, 0);
          cameraSnapPendingRef.current = false;
        } else {
          camera.position.lerp(desiredCamPos, lerpAlpha);
          camTarget.y += (camPose.targetY - camTarget.y) * lerpAlpha;
        }
        if (Math.abs(camera.fov - VRM_CAMERA_FOV_DEG) > 0.01) {
          camera.fov = VRM_CAMERA_FOV_DEG;
          camera.updateProjectionMatrix();
        }
        camera.lookAt(camTarget);

        // Update Huke NPR uniforms (instant live toggle via uHukeEnabled)
        if (hukeRef.current) {
          const hukeState = computeHukeUniformState({
            enabled: props.hukeEnabled,
            personaId: props.personaId,
            isThinking: props.isThinking,
            isGlitching: isGlitchingNow,
            voiceAmp: behaviorFrame.voiceAmp,
            timeSec: elapsedSec,
          });
          hukeRef.current.update(hukeState, elapsedSec, camera.position.distanceTo(camTarget));
        }

        renderer.render(scene, camera);

        // Lightweight dev/test telemetry snapshot for T3/T4 hardware gate automation
        if (telemetryRef.current!.isEnabled()) {
          let pelvisDriftCm = openAniSample ? openAniSample.pelvisDriftCm : 0;
          const hipsNode = vrm.humanoid?.getNormalizedBoneNode('hips');
          const restHips = vrm.humanoid?.normalizedRestPose?.hips?.position;
          if (hipsNode && restHips) {
            const dx = hipsNode.position.x - restHips[0];
            const dz = hipsNode.position.z - restHips[2];
            pelvisDriftCm = Math.max(pelvisDriftCm, Math.hypot(dx, dz) * 100);
          }

          let audioContextDeltaMs: number | null = null;
          if (
            speechFrame &&
            speechFrame.source !== 'external' &&
            speechFrame.source !== 'silent' &&
            Number.isFinite(speechFrame.timeSec) &&
            speechFrame.timeSec > 0
          ) {
            const audioNowSec = SpeechService.getAudioCurrentTime();
            if (audioNowSec > 0) {
              audioContextDeltaMs = (audioNowSec - speechFrame.timeSec) * 1000;
            }
          }

          const activeMotionEngine = hasActiveVrma
            ? 'vrma_state_machine'
            : openAniSample && openAniSample.blendWeight > 0.05
              ? 'openani_experimental'
              : 'procedural_6l';

          telemetryRef.current!.recordFrame({
            rawFrameMs,
            targetFps,
            geometries: renderer.info.memory.geometries,
            textures: renderer.info.memory.textures,
            pelvisDriftCm,
            eyelidLoad,
            mandibleLoad,
            audioContextDeltaMs,
            springSubsteps: springPlan.steps,
            hukeEnabled: props.hukeEnabled,
            motionEngine: activeMotionEngine,
            activeVrmaState: hasActiveVrma ? smStep.resolvedState : null,
            activeVrmaClipId: hasActiveVrma ? activeClipIdRef.current : null,
          });
        }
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
        springStabilizerRef.current?.handleVisibilityResume(vrmRef.current);
        scheduleLoop();
      }
    };

    document.addEventListener('visibilitychange', onVisibilityChange);
    scheduleLoop();

    return () => {
      disposed = true;
      detachTelemetry();
      onHitTestRegister?.(null);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);

      disposeVrmHandle(scene, managedVrmRef.current, mixerRef.current, hukeRef.current);
      managedVrmRef.current = null;
      autoRigMetricsRef.current = null;
      vrmaStateMachineRef.current?.clearOneShot();
      livingBodyEngineRef.current?.reset(1048596);
      vrmRef.current = null;
      hukeRef.current = null;
      mixerRef.current = null;
      activeActionRef.current = null;
      activeClipIdRef.current = null;
      desiredClipIdRef.current = null;
      vrmaBlendWeightRef.current = 0;
      vrmaClipCacheRef.current.clear();
      vrmaLoadingIdsRef.current.clear();
      springStabilizerRef.current?.clear();
      raycastMeshesRef.current = [];
      allExpressionNamesRef.current = [];
      rendererRef.current = null;
      renderer.dispose();
    };
  }, [onHitTestRegister]);

  // Load/swap active .vrm model (VRM 0.x & VRM 1.0)
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene) return;

    const cleanupCurrent = () => {
      disposeVrmHandle(scene, managedVrmRef.current, mixerRef.current, hukeRef.current);
      managedVrmRef.current = null;
      autoRigMetricsRef.current = null;
      vrmaStateMachineRef.current?.clearOneShot();
      livingBodyEngineRef.current?.reset(1048596);
      vrmRef.current = null;
      baseYawRef.current = 0;
      hukeRef.current = null;
      mixerRef.current = null;
      activeActionRef.current = null;
      activeClipIdRef.current = null;
      desiredClipIdRef.current = null;
      vrmaBlendWeightRef.current = 0;
      vrmaClipCacheRef.current.clear();
      vrmaLoadingIdsRef.current.clear();
      springStabilizerRef.current?.clear();
      capabilityRef.current = null;
      allExpressionNamesRef.current = [];
      raycastMeshesRef.current = [];
      worldBoxRef.current.makeEmpty();
      telemetryRef.current?.setModelMeta(null, false, latestPropsRef.current.hukeEnabled);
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
      .then(async (gltf) => {
        if (cancelled) {
          VRMUtils.deepDispose(gltf.scene);
          return;
        }

        cleanupCurrent();

        const handle = await prepareLoadedVrm(gltf, {
          scene,
          camera: cameraObjRef.current!,
          renderer: rendererRef.current,
          lookAtTarget: lookAtTargetRef.current,
        });

        if (cancelled) {
          disposeVrmHandle(scene, handle, null, null);
          return;
        }

        const { vrm, metaVersion, baseYaw, meshes, expressionNames, autoRigMetrics } = handle;
        managedVrmRef.current = handle;
        metaVersionRef.current = metaVersion;
        baseYawRef.current = baseYaw;
        autoRigMetricsRef.current = autoRigMetrics;

        // Warm-start SecondOrderVec3 integrators directly on the new avatar's initial stance (zero SpringBone whiplash).
        vrm.humanoid?.resetNormalizedPose();
        const initFrame = livingBodyEngineRef.current!.snapToMetrics(
          autoRigMetrics ?? buildAutoRigMetricsFromProfile(),
          {
            metaVersion,
            pose: latestPropsRef.current.pose,
            activityState: 'idle',
            affect: latestPropsRef.current.affectState,
          },
        );
        if (vrm.humanoid) {
          for (let i = 0; i < PROCEDURAL_VRM_BONE_NAMES.length; i++) {
            const name = PROCEDURAL_VRM_BONE_NAMES[i];
            const node = vrm.humanoid.getNormalizedBoneNode(name);
            if (!node) continue;
            const q = initFrame.stance.boneQuaternions[name];
            node.quaternion.set(q[0], q[1], q[2], q[3]);
          }
        }
        vrm.update(0);
        vrm.springBoneManager?.reset();
        springStabilizerRef.current?.captureBaselines(vrm);
        vrm.scene.updateMatrixWorld(true);

        const landmarks = extractBoneLandmarks(vrm);
        landmarksRef.current = landmarks;
        raycastMeshesRef.current = meshes;
        worldBoxRef.current.setFromObject(vrm.scene).expandByScalar(0.06);

        allExpressionNamesRef.current = expressionNames;
        const cap = detectVrmExpressionCapability(expressionNames);
        capabilityRef.current = cap;

        // Apply Huke NPR Shader controller AFTER VRMUtils (supports instant neutral/Huke toggle)
        const camPose = computeVrmCameraFraming(
          latestPropsRef.current.activeFraming,
          landmarks,
          latestPropsRef.current.isFloating,
        );
        // Immediate camera snap to resolved framing (MEDIUM by default) right after VRM load
        if (cameraObjRef.current) {
          cameraObjRef.current.position.set(0, camPose.cameraY, camPose.distance);
          cameraObjRef.current.fov = VRM_CAMERA_FOV_DEG;
          cameraObjRef.current.updateProjectionMatrix();
          cameraObjRef.current.lookAt(0, camPose.targetY, 0);
        }
        cameraSnapPendingRef.current = true;
        const hukeState = computeHukeUniformState({
          enabled: latestPropsRef.current.hukeEnabled,
          personaId: latestPropsRef.current.personaId,
          timeSec: 0,
        });
        hukeRef.current = applyHukeShaderToVrm(vrm, hukeState, camPose.distance);

        vrmaClipCacheRef.current.clear();
        vrmaLoadingIdsRef.current.clear();
        activeClipIdRef.current = null;
        desiredClipIdRef.current = null;
        vrmaBlendWeightRef.current = 0;
        vrmaStateMachineRef.current?.reset(1048596);
        mixerRef.current = new THREE.AnimationMixer(vrm.scene);
        vrmRef.current = vrm;
        telemetryRef.current?.setModelMeta(
          metaVersion,
          cap.hasArkit,
          latestPropsRef.current.hukeEnabled,
        );

        const spec = metaVersion === '1' ? 'VRM 1.0' : 'VRM 0.x';
        const activeEntry = vrmStatus?.models.find((m) => m.id === vrmStatus.active_model_id);
        setModelMeta({
          spec,
          arkit: cap.hasArkit,
          arkitCount: activeEntry?.inspection?.arkit52.matched_count,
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

  // Replay manually pinned .vrma clip when the user clicks the replay button
  useEffect(() => {
    if (!vrmaReplayNonce || !pinnedAnimIdRef.current || !vrmStatus) return;
    const pinned = vrmStatus.animations.find((a) => a.id === pinnedAnimIdRef.current);
    if (!pinned) return;
    requestVrmaClipTransitionRef.current(
      {
        id: pinned.id,
        displayName: pinned.display_name,
        url: `${BACKEND_URL}${pinned.url}`,
      },
      VRMA_CROSSFADE_SEC,
      true,
      true,
    );
  }, [vrmaReplayNonce, vrmStatus]);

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
            {modelMeta.spec} ·{' '}
            {modelMeta.arkit
              ? typeof modelMeta.arkitCount === 'number'
                ? `ARKit-52 (${modelMeta.arkitCount}/52)`
                : 'ARKit-52'
              : '5 Visemes'}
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
      {devDebugEnabled && (
        <div
          onClick={(ev) => ev.stopPropagation()}
          className="absolute bottom-1.5 inset-x-1.5 z-40 p-1 bg-black/85 border border-orange-500/60 text-[8px] font-mono text-amber-100 space-y-1 max-h-36 overflow-auto"
        >
          <div className="flex flex-wrap gap-1">
            {BODY_STANCE_IDS.map((id) => (
              <button
                key={id}
                type="button"
                data-vrm-stance={id}
                onClick={() => {
                  const dbg = (window as unknown as Record<string, any>).__AMADEUS_VRM_DEBUG__;
                  dbg?.setStance(id);
                  setDevDebugStateText(JSON.stringify(dbg?.getState?.() ?? {}));
                }}
                className="px-1 py-0.5 bg-zinc-900 border border-amber-700/60 hover:bg-orange-600/40"
              >
                {id.replace(/_/g, ' ')}
              </button>
            ))}
            <button
              type="button"
              data-vrm-action="beat_open"
              onClick={() => {
                const dbg = (window as unknown as Record<string, any>).__AMADEUS_VRM_DEBUG__;
                dbg?.setStance('energetic_open');
                dbg?.triggerBeat('open_present', 'right');
                setDevDebugStateText(JSON.stringify(dbg?.getState?.() ?? {}));
              }}
              className="px-1 py-0.5 bg-orange-950 border border-orange-400"
            >
              beat:open
            </button>
            <button
              type="button"
              data-vrm-action="beat_pinch"
              onClick={() => {
                const dbg = (window as unknown as Record<string, any>).__AMADEUS_VRM_DEBUG__;
                dbg?.setStance('energetic_open');
                dbg?.triggerBeat('pinch_point', 'right');
                setDevDebugStateText(JSON.stringify(dbg?.getState?.() ?? {}));
              }}
              className="px-1 py-0.5 bg-orange-950 border border-orange-400"
            >
              beat:pinch
            </button>
            {[0, 32, -30].map((yaw) => (
              <button
                key={yaw}
                type="button"
                data-vrm-yaw={String(yaw)}
                onClick={() => {
                  const dbg = (window as unknown as Record<string, any>).__AMADEUS_VRM_DEBUG__;
                  dbg?.setCameraYawDeg(yaw);
                  setDevDebugStateText(JSON.stringify(dbg?.getState?.() ?? {}));
                }}
                className="px-1 py-0.5 bg-zinc-800 border border-cyan-500/60"
              >
                yaw:{yaw}
              </button>
            ))}
            {(['full', 'medium'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                data-vrm-cam={mode}
                onClick={() => {
                  const dbg = (window as unknown as Record<string, any>).__AMADEUS_VRM_DEBUG__;
                  dbg?.setCameraMode(mode);
                  setDevDebugStateText(JSON.stringify(dbg?.getState?.() ?? {}));
                }}
                className="px-1 py-0.5 bg-zinc-800 border border-emerald-500/60"
              >
                cam:{mode}
              </button>
            ))}
            <button
              type="button"
              data-vrm-action="refresh"
              onClick={() => {
                const dbg = (window as unknown as Record<string, any>).__AMADEUS_VRM_DEBUG__;
                setDevDebugStateText(JSON.stringify(dbg?.getState?.() ?? {}));
              }}
              className="px-1 py-0.5 bg-zinc-800 border border-zinc-500"
            >
              state
            </button>
          </div>
          {devDebugStateText && (
            <pre data-vrm-debug-state className="text-[7px] text-emerald-300 whitespace-pre-wrap break-all leading-tight">
              {devDebugStateText}
            </pre>
          )}
        </div>
      )}
    </div>
  );
});

export default VrmAvatarStage;
