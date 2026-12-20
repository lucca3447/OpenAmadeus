import React, { useState, useEffect, useRef } from 'react';
import { getUiText } from '../i18n';
import { CameraFraming, CameraMode, CharacterPose, Emotion, MouthState } from '../types/amadeus';
import {
  inferCameraFraming,
  normalizeEmotion,
  preloadPrimarySprites,
  preloadEmotionSprites,
  resolveKurisuSprite,
  resolveSpriteDepthUrl,
} from '../services/spriteCatalog';
import { SpeechService } from '../services/speechService';
import { Camera, ImagePlus, User } from 'lucide-react';
import type { AvatarStageProps } from '../types/avatar';
import { Living25DSpriteCanvas } from './Living25DSpriteCanvas';
import { OpenAmadeusMark } from './OpenAmadeusBrand';

const CAMERA_CYCLE: CameraMode[] = ['auto', 'closeup', 'medium', 'full'];
const CAMERA_LABELS: Record<CameraFraming, string> = {
  closeup: 'CLOSE-UP (JL)',
  medium: 'MEDIUM (JM)',
  full: 'FULL (JS)',
};

const POSE_CYCLE: Array<'auto' | CharacterPose> = ['auto', 'default', 'crossed_arms', 'backview'];
const POSE_LABELS: Record<'auto' | CharacterPose, string> = {
  auto: 'POSE: AUTO',
  default: 'POSE: FRONT',
  crossed_arms: 'POSE: CROSSED ARMS',
  backview: 'POSE: BACKVIEW',
};

export interface AmadeusSpriteViewProps extends AvatarStageProps {
  living25d?: boolean;
}

export const AmadeusSpriteView: React.FC<AmadeusSpriteViewProps> = React.memo(({
  emotion,
  pose = 'default',
  camera,
  cameraMode: controlledCameraMode,
  onChangeCameraMode,
  onOpenSpritesSetup,
  spriteRevision = 1,
  personaName = 'OpenAmadeus Companion',
  isSpeaking,
  isListening = false,
  isProcessing = false,
  mouthState: externalMouthState,
  memoryPulse = 0,
  scanlines = false,
  variant = 'workbench',
  onSpriteImageChange,
  living25d = false,
  className = '',
  lang,
}) => {
  const isFloating = variant === 'floating';
  const t = getUiText(lang).sprite;
  const [internalMouthState, setInternalMouthState] = useState<MouthState>('closed');
  const mouthState = externalMouthState ?? internalMouthState;
  const [isBlinking, setIsBlinking] = useState(false);
  const [idleGazeOverride, setIdleGazeOverride] = useState<Emotion | null>(null);

  const [uncontrolledCameraMode, setUncontrolledCameraMode] = useState<CameraMode>(() => {
    try {
      const saved = localStorage.getItem('amadeus_default_camera');
      return saved === 'closeup' || saved === 'medium' || saved === 'full' ? saved : 'auto';
    } catch {
      return 'auto';
    }
  });
  const cameraMode = controlledCameraMode ?? uncontrolledCameraMode;

  const [poseOverride, setPoseOverride] = useState<'auto' | CharacterPose>(() => {
    try {
      const saved = localStorage.getItem('amadeus_pose_override');
      return saved === 'default' || saved === 'crossed_arms' || saved === 'backview' ? saved : 'auto';
    } catch {
      return 'auto';
    }
  });

  // High-frequency parallax & voice amplitude driven directly via DOM refs (zero 60 FPS React re-renders)
  const mouseRafRef = useRef<number | null>(null);
  const parallaxRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const voiceAmpRef = useRef<number>(0);
  const ringStageRef = useRef<HTMLDivElement | null>(null);
  const spriteStageRef = useRef<HTMLDivElement | null>(null);
  const spriteImgRef = useRef<HTMLImageElement | null>(null);

  const applyStageVisuals = useRef(() => {}).current;
  const syncStageDom = (speaking: boolean, listening: boolean) => {
    const { x, y } = parallaxRef.current;
    const amp = speaking ? voiceAmpRef.current : 0;
    const voiceBounceY = speaking ? -Math.round(amp * 2.5) : listening ? -1 : 0;
    if (ringStageRef.current) {
      ringStageRef.current.style.transform = `translate3d(${(-x * 6).toFixed(1)}px, ${(-y * 6).toFixed(1)}px, 0)`;
    }
    if (spriteStageRef.current) {
      spriteStageRef.current.style.transform = `translate3d(${(x * 3.5).toFixed(1)}px, ${(y * 2 + voiceBounceY).toFixed(1)}px, 0)`;
    }
    if (spriteImgRef.current) {
      const glowAlpha = (0.24 + amp * 0.38).toFixed(2);
      spriteImgRef.current.style.filter = `drop-shadow(0 0 ${Math.round(28 + amp * 18)}px rgba(249, 115, 22, ${glowAlpha}))`;
    }
  };
  void applyStageVisuals;

  // Transition & cognitive glitch states
  const [prevFrameUrl, setPrevFrameUrl] = useState<string | null>(null);
  const [isPoseShifting, setIsPoseShifting] = useState(false);
  const [isGlitching, setIsGlitching] = useState(false);
  const [webglFallback, setWebglFallback] = useState(false);

  useEffect(() => {
    if (!living25d) setWebglFallback(false);
  }, [living25d]);

  // Keep voiceAmpRef reactive in Floating Companion IPC mode where mouthState is driven externally
  useEffect(() => {
    if (externalMouthState === undefined) return;
    if (!isSpeaking) {
      voiceAmpRef.current = 0;
    } else {
      voiceAmpRef.current = externalMouthState === 'open' ? 0.85 : externalMouthState === 'half' ? 0.42 : 0.08;
    }
  }, [externalMouthState, isSpeaking]);

  const lipFlapIntervalRef = useRef<number | null>(null);
  const poseShiftTimerRef = useRef<number | null>(null);

  const effectiveEmotion = idleGazeOverride || emotion;
  const canonicalEmotion = normalizeEmotion(effectiveEmotion);
  const basePose: CharacterPose =
    pose === 'backview'
      ? 'backview'
      : pose === 'crossed_arms'
        ? 'crossed_arms'
        : 'default';

  const effectivePose: CharacterPose = poseOverride !== 'auto' ? poseOverride : basePose;

  const activeCamera: CameraFraming =
    cameraMode !== 'auto'
      ? cameraMode
      : camera || inferCameraFraming(effectiveEmotion, effectivePose);

  useEffect(() => {
    preloadPrimarySprites(activeCamera);
  }, [activeCamera, spriteRevision]);

  useEffect(() => {
    preloadEmotionSprites(effectiveEmotion, effectivePose, activeCamera);
  }, [effectiveEmotion, effectivePose, activeCamera, spriteRevision]);

  const handleCycleCamera = () => {
    const nextIdx = (CAMERA_CYCLE.indexOf(cameraMode) + 1) % CAMERA_CYCLE.length;
    const nextMode = CAMERA_CYCLE[nextIdx];
    if (onChangeCameraMode) {
      onChangeCameraMode(nextMode);
    } else {
      setUncontrolledCameraMode(nextMode);
      localStorage.setItem('amadeus_default_camera', nextMode);
    }
  };

  const handleCyclePose = () => {
    const nextIdx = (POSE_CYCLE.indexOf(poseOverride) + 1) % POSE_CYCLE.length;
    const nextPose = POSE_CYCLE[nextIdx];
    setPoseOverride(nextPose);
    localStorage.setItem('amadeus_pose_override', nextPose);
  };

  const emotionRef = useRef(canonicalEmotion);
  emotionRef.current = canonicalEmotion;

  // Autonomous Blinking Cycle (with 22% natural double-blink)
  useEffect(() => {
    let activeTimer: number | null = null;
    let cancelled = false;

    const scheduleTimer = (fn: () => void, ms: number) => {
      if (activeTimer !== null) window.clearTimeout(activeTimer);
      activeTimer = window.setTimeout(() => {
        activeTimer = null;
        if (!cancelled) fn();
      }, ms);
    };

    const scheduleNextBlink = () => {
      const delay = Math.floor(Math.random() * 2400) + 3200;
      scheduleTimer(() => {
        if (emotionRef.current === 'eyes_closed' || emotionRef.current === 'wink') {
          scheduleNextBlink();
          return;
        }
        setIsBlinking(true);
        scheduleTimer(() => {
          setIsBlinking(false);
          if (Math.random() < 0.22) {
            scheduleTimer(() => {
              setIsBlinking(true);
              scheduleTimer(() => {
                setIsBlinking(false);
                scheduleNextBlink();
              }, 115);
            }, 95);
          } else {
            scheduleNextBlink();
          }
        }, 125);
      }, delay);
    };

    scheduleNextBlink();
    return () => {
      cancelled = true;
      if (activeTimer !== null) window.clearTimeout(activeTimer);
    };
  }, []);

  // Autonomous Idle Saccades
  useEffect(() => {
    setIdleGazeOverride(null);

    if (isSpeaking || isProcessing || isListening) return;

    let gazeRevertTimer: number;
    const saccadeInterval = window.setInterval(() => {
      if (normalizeEmotion(emotion) === 'neutral' && effectivePose === 'default') {
        setIdleGazeOverride('look_side');
        gazeRevertTimer = window.setTimeout(() => setIdleGazeOverride(null), 1500);
      }
    }, 12500);

    return () => {
      clearInterval(saccadeInterval);
      clearTimeout(gazeRevertTimer);
    };
  }, [emotion, effectivePose, isSpeaking, isProcessing, isListening]);

  // Acoustic & Syllable 3-Stage Lip-Sync + Voice Amplitude Reactivity (skipped when externally driven)
  useEffect(() => {
    if (externalMouthState !== undefined) return;
    if (!isSpeaking) {
      if (lipFlapIntervalRef.current) {
        clearInterval(lipFlapIntervalRef.current);
        lipFlapIntervalRef.current = null;
      }
      setInternalMouthState('closed');
      voiceAmpRef.current = 0;
      syncStageDom(false, isListening);
      return;
    }

    let lastAcousticTimestamp = 0;

    const unsubscribe = SpeechService.addLipSyncListener((isOpen, amplitude, formantMouth) => {
      if (!isSpeaking) {
        setInternalMouthState('closed');
        voiceAmpRef.current = 0;
        syncStageDom(false, isListening);
        return;
      }
      if (isOpen || amplitude > 0.05) {
        lastAcousticTimestamp = Date.now();
      }
      voiceAmpRef.current = isOpen ? Math.min(1, amplitude) : 0;
      syncStageDom(true, isListening);

      if (formantMouth) {
        setInternalMouthState(formantMouth);
      } else if (!isOpen) {
        setInternalMouthState('closed');
      } else if (amplitude > 0.45) {
        setInternalMouthState('open');
      } else {
        setInternalMouthState('half');
      }
    });

    let flapStep = 0;
    lipFlapIntervalRef.current = window.setInterval(() => {
      if (!isSpeaking) return;
      if (!SpeechService.isAcousticPlaybackActive() && Date.now() - lastAcousticTimestamp > 300) {
        flapStep = (flapStep + 1) % 4;
        const states: MouthState[] = ['closed', 'half', 'open', 'half'];
        const amps = [0.05, 0.3, 0.65, 0.25];
        setInternalMouthState(states[flapStep]);
        voiceAmpRef.current = amps[flapStep];
        syncStageDom(true, isListening);
      }
    }, 120);

    return () => {
      unsubscribe();
      if (lipFlapIntervalRef.current) {
        clearInterval(lipFlapIntervalRef.current);
        lipFlapIntervalRef.current = null;
      }
      setInternalMouthState('closed');
      voiceAmpRef.current = 0;
      syncStageDom(false, isListening);
    };
  }, [isSpeaking, externalMouthState]);

  const activeBlinking = isBlinking && !isSpeaking;
  const currentFrameUrl = resolveKurisuSprite(
    effectiveEmotion,
    mouthState,
    activeBlinking,
    effectivePose,
    activeCamera
  );

  const lastPoseRef = useRef<CharacterPose>(effectivePose);
  const lastCameraRef = useRef<CameraFraming>(activeCamera);
  const lastDisplayedUrlRef = useRef<string>(currentFrameUrl);

  useEffect(() => {
    const poseChanged = lastPoseRef.current !== effectivePose;
    const cameraChanged = lastCameraRef.current !== activeCamera;

    if (poseChanged || cameraChanged) {
      setPrevFrameUrl(lastDisplayedUrlRef.current);
      setIsPoseShifting(true);

      lastPoseRef.current = effectivePose;
      lastCameraRef.current = activeCamera;
      lastDisplayedUrlRef.current = currentFrameUrl;

      if (poseShiftTimerRef.current !== null) {
        window.clearTimeout(poseShiftTimerRef.current);
      }
      poseShiftTimerRef.current = window.setTimeout(() => {
        poseShiftTimerRef.current = null;
        setPrevFrameUrl(null);
        setIsPoseShifting(false);
      }, 240);
    } else {
      lastDisplayedUrlRef.current = currentFrameUrl;
    }
  }, [effectivePose, activeCamera, currentFrameUrl]);

  useEffect(() => {
    return () => {
      if (poseShiftTimerRef.current !== null) {
        window.clearTimeout(poseShiftTimerRef.current);
        poseShiftTimerRef.current = null;
      }
      if (mouseRafRef.current !== null) {
        cancelAnimationFrame(mouseRafRef.current);
        mouseRafRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!memoryPulse) return;
    setIsGlitching(true);
    const t = window.setTimeout(() => setIsGlitching(false), 140);
    return () => clearTimeout(t);
  }, [memoryPulse]);

  const [imageError, setImageError] = useState(false);
  useEffect(() => {
    setImageError(false);
  }, [currentFrameUrl]);

  const useLiving25d = Boolean(living25d && !webglFallback && currentFrameUrl && !imageError);
  const currentDepthUrl = useLiving25d ? resolveSpriteDepthUrl(currentFrameUrl) : null;

  const onSpriteImageChangeRef = useRef(onSpriteImageChange);
  onSpriteImageChangeRef.current = onSpriteImageChange;

  useEffect(() => {
    return () => {
      onSpriteImageChangeRef.current?.(null, '');
    };
  }, []);

  const isAgitated =
    canonicalEmotion === 'blushing' ||
    canonicalEmotion === 'annoyed' ||
    canonicalEmotion === 'stern' ||
    canonicalEmotion === 'worried' ||
    canonicalEmotion === 'surprised' ||
    canonicalEmotion === 'holding_back_tears';

  const breatheClass = isAgitated ? 'animate-amadeus-breathe-fast' : 'animate-amadeus-breathe';

  if (isFloating) {
    return (
      <div className={`w-full h-full flex items-center justify-center overflow-hidden select-none bg-transparent ${className}`}>
        {useLiving25d ? (
          <Living25DSpriteCanvas
            frameUrl={currentFrameUrl}
            depthUrl={currentDepthUrl}
            alt={personaName}
            parallaxRef={parallaxRef}
            voiceAmpRef={voiceAmpRef}
            isSpeaking={isSpeaking}
            isAgitated={isAgitated}
            isFastSwap={!isPoseShifting}
            isGlitching={isGlitching}
            isFloating
            onSpriteImageChange={onSpriteImageChange}
            onFallback2d={() => setWebglFallback(true)}
            onImageError={() => setImageError(true)}
          />
        ) : currentFrameUrl && !imageError ? (
          <img
            ref={spriteImgRef}
            src={currentFrameUrl}
            alt={personaName}
            crossOrigin="anonymous"
            draggable={false}
            onError={() => {
              setImageError(true);
              onSpriteImageChangeRef.current?.(null, '', null);
            }}
            onLoad={(e) => {
              setImageError(false);
              onSpriteImageChangeRef.current?.(e.currentTarget, currentFrameUrl, e.currentTarget);
            }}
            className={`max-h-full max-w-full object-contain ${breatheClass}`}
            style={{
              filter:
                'drop-shadow(0 6px 16px rgba(0, 0, 0, 0.92)) drop-shadow(0 0 12px rgba(249, 115, 22, 0.25))',
            }}
          />
        ) : (
          <div
            data-companion-opaque="true"
            className="w-24 h-24 sm:w-32 sm:h-32 rounded-full bg-[#09090b]/92 border-2 border-orange-400/90 shadow-[0_8px_28px_rgba(0,0,0,0.92)] flex flex-col items-center justify-center gap-1 text-center"
          >
            <OpenAmadeusMark showDockAccent className="w-12 h-12 sm:w-16 sm:h-16" title="OpenAmadeus" />
            <span className="text-[9px] text-amber-200 uppercase tracking-widest">
              {canonicalEmotion}
            </span>
          </div>
        )}
      </div>
    );
  }

  return (
    <div
      className={`relative w-full h-full flex flex-col items-center justify-center overflow-hidden select-none ${className}`}
      onMouseMove={(e) => {
        if (mouseRafRef.current) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
        const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
        mouseRafRef.current = requestAnimationFrame(() => {
          parallaxRef.current = { x: nx, y: ny };
          syncStageDom(isSpeaking, isListening);
          mouseRafRef.current = null;
        });
      }}
      onMouseLeave={() => {
        if (mouseRafRef.current) {
          cancelAnimationFrame(mouseRafRef.current);
          mouseRafRef.current = null;
        }
        parallaxRef.current = { x: 0, y: 0 };
        syncStageDom(isSpeaking, isListening);
      }}
    >
      {/* Corner Optical Reticles (+) */}
      <div className="absolute top-2.5 left-2.5 w-3 h-3 border-t border-l border-orange-500/50 pointer-events-none z-20" />
      <div className="absolute top-2.5 right-2.5 w-3 h-3 border-t border-r border-orange-500/50 pointer-events-none z-20" />
      <div className="absolute bottom-2.5 left-2.5 w-3 h-3 border-b border-l border-orange-500/50 pointer-events-none z-20" />
      <div className="absolute bottom-2.5 right-2.5 w-3 h-3 border-b border-r border-orange-500/50 pointer-events-none z-20" />

      {/* Top Centered Position & Camera Control Bar */}
      <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-30 w-[calc(100%-1.5rem)] flex flex-wrap items-center justify-center gap-1.5 sm:gap-2">
        <button
          type="button"
          onClick={handleCyclePose}
          title={t.togglePoseTitle}
          className="copper-capsule flex items-center gap-1.5 px-2.5 sm:px-3 py-1 text-[9px] sm:text-[10px] font-mono text-amber-200 hover:text-white whitespace-nowrap max-w-full"
        >
          <User className="w-3 h-3 text-orange-400 shrink-0" />
          <span className="engraved-serif font-bold tracking-wider truncate">
            {(t.poses as Record<string, string>)[poseOverride] || POSE_LABELS[poseOverride]}
          </span>
        </button>

        <button
          type="button"
          onClick={handleCycleCamera}
          title={t.toggleCameraTitle}
          className="copper-capsule flex items-center gap-1.5 px-2.5 sm:px-3 py-1 text-[9px] sm:text-[10px] font-mono text-amber-200 hover:text-white whitespace-nowrap max-w-full"
        >
          <Camera className="w-3 h-3 text-orange-400 shrink-0" />
          <span className="engraved-serif font-bold tracking-wider truncate">
            {cameraMode === 'auto'
              ? `AUTO · ${(t.cameras as Record<string, string>)[activeCamera] || CAMERA_LABELS[activeCamera]}`
              : (t.cameras as Record<string, string>)[activeCamera] || CAMERA_LABELS[activeCamera]}
          </span>
        </button>
      </div>

      {/* Concentric Clockwork Astrolabe Rings behind Kurisu (centered) */}
      <div
        ref={ringStageRef}
        className="absolute inset-0 flex items-center justify-center pointer-events-none transition-transform duration-300 ease-out"
      >
        <svg className="w-52 h-52 sm:w-72 sm:h-72 md:w-80 md:h-80 spin-cw-slow opacity-25" viewBox="0 0 260 260">
          <circle cx="130" cy="130" r="120" fill="none" stroke="#f97316" strokeWidth="1" strokeDasharray="8 4" />
          <circle cx="130" cy="130" r="102" fill="none" stroke="#fbbf24" strokeWidth="0.75" />
          <path d="M130 4 L130 18 M130 242 L130 256 M4 130 L18 130 M242 130 L256 130" stroke="#f97316" strokeWidth="1.5" />
        </svg>
        <svg className="absolute w-40 h-40 sm:w-56 sm:h-56 md:w-64 md:h-64 spin-ccw-med opacity-20" viewBox="0 0 200 200">
          <circle cx="100" cy="100" r="90" fill="none" stroke="#f97316" strokeWidth="1.2" strokeDasharray="18 10" />
        </svg>
      </div>

      {/* Centered Character Sprite Stage */}
      <div
        ref={spriteStageRef}
        className="relative z-10 w-full h-full flex items-center justify-center pointer-events-none pt-14 sm:pt-11 pb-2 px-2 transition-transform duration-150 ease-out"
      >
        {useLiving25d ? (
          <Living25DSpriteCanvas
            frameUrl={currentFrameUrl}
            depthUrl={currentDepthUrl}
            alt="OpenAmadeus Companion Sprite"
            parallaxRef={parallaxRef}
            voiceAmpRef={voiceAmpRef}
            isSpeaking={isSpeaking}
            isAgitated={isAgitated}
            isFastSwap={!isPoseShifting}
            isGlitching={isGlitching}
            onFallback2d={() => setWebglFallback(true)}
            onImageError={() => setImageError(true)}
          />
        ) : currentFrameUrl && !imageError ? (
          <div
            className={`relative w-full h-full flex items-center justify-center ${breatheClass} ${
              isPoseShifting ? 'animate-amadeus-pose-shift' : ''
            } ${isGlitching ? 'animate-amadeus-glitch' : ''}`}
          >
            {prevFrameUrl && prevFrameUrl !== currentFrameUrl && (
              <img
                src={prevFrameUrl}
                alt=""
                aria-hidden="true"
                className="absolute inset-0 m-auto max-h-full max-w-full w-auto h-auto object-contain object-center animate-fadeOutQuick pointer-events-none"
                draggable={false}
              />
            )}

            <img
              ref={spriteImgRef}
              src={currentFrameUrl}
              alt="OpenAmadeus Companion Sprite"
              className="mx-auto my-auto max-h-full max-w-full w-auto h-auto object-contain object-center transition-opacity duration-150"
              style={{
                filter: 'drop-shadow(0 0 28px rgba(249, 115, 22, 0.24))',
              }}
              draggable={false}
              onError={() => setImageError(true)}
              onLoad={() => setImageError(false)}
            />
          </div>
        ) : (
          /* Amadeus Holographic Core (Audio & Emotion Reactive) */
          <div className="relative w-full h-full flex flex-col items-center justify-center p-4 sm:p-6 text-center select-none animate-fadeIn">
            <div className="relative flex items-center justify-center mb-4 sm:mb-5">
              <div
                className={`absolute w-36 h-36 sm:w-44 sm:h-44 rounded-full border border-orange-500/35 transition-all duration-300 ${
                  isSpeaking
                    ? 'scale-125 opacity-85 animate-ping'
                    : isProcessing
                      ? 'scale-110 opacity-60 animate-pulse'
                      : 'scale-100 opacity-25'
                }`}
              />
              <div
                className={`absolute w-28 h-28 sm:w-36 sm:h-36 rounded-full border border-amber-400/30 transition-transform duration-200 ${
                  mouthState === 'open' ? 'scale-110' : mouthState === 'half' ? 'scale-105' : 'scale-100'
                }`}
              />
              <div className="relative w-24 h-24 sm:w-32 sm:h-32 rounded-full bg-gradient-to-b from-[#1f160e] via-[#120d09] to-[#080605] border-2 border-orange-400/90 shadow-[0_0_42px_rgba(249,115,22,0.4)] flex flex-col items-center justify-center overflow-hidden">
                <svg
                  viewBox="0 0 100 100"
                  className={`w-20 h-20 text-orange-400 transition-transform duration-150 ${
                    mouthState === 'open' ? 'scale-110' : mouthState === 'half' ? 'scale-105' : 'scale-100'
                  }`}
                  fill="currentColor"
                >
                  <path
                    d="M50 18 A18 18 0 0 0 32 36 C32 44 36 49 40 52 C30 56 20 66 18 80 C28 83 40 84 50 84 C60 84 72 83 82 80 C80 66 70 56 60 52 C64 49 68 44 68 36 A18 18 0 0 0 50 18 Z"
                    opacity="0.88"
                  />
                  <path d="M30 36 Q25 48 28 63 Q33 53 35 46 Z" opacity="0.58" />
                  <path d="M70 36 Q75 48 72 63 Q67 53 65 46 Z" opacity="0.58" />
                </svg>
                {/* Reactive voice waveform bars */}
                <div className="absolute bottom-2.5 flex items-end gap-1 h-3">
                  {[0, 1, 2, 3, 4].map((bar) => {
                    const activeH = !isSpeaking
                      ? 'h-1 opacity-40'
                      : mouthState === 'open'
                        ? bar === 2
                          ? 'h-3 opacity-100'
                          : 'h-2.5 opacity-90'
                        : mouthState === 'half'
                          ? bar % 2 === 0
                            ? 'h-2 opacity-85'
                            : 'h-1.5 opacity-75'
                          : 'h-1 opacity-55';
                    return (
                      <span
                        key={bar}
                        className={`w-1 rounded-full bg-amber-300 transition-all duration-100 ${activeH}`}
                      />
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="space-y-2 max-w-xs pointer-events-auto">
              <div className="flex items-center justify-center gap-2">
                <span className="engraved-serif text-[10px] px-2.5 py-0.5 bg-black/80 border border-amber-900/60 text-orange-400 tracking-widest font-bold">
                  {t.hologramBadge} · {canonicalEmotion.toUpperCase()}
                </span>
              </div>
              {onOpenSpritesSetup && (
                <button
                  type="button"
                  onClick={onOpenSpritesSetup}
                  className="copper-capsule inline-flex items-center gap-1.5 px-3 py-1.5 text-[11px] font-mono text-amber-200 hover:text-white transition-colors"
                >
                  <ImagePlus className="w-3.5 h-3.5 text-orange-400" />
                  <span>{t.configureSpritesBtn}</span>
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Neural Processing Scan Beam when LLM is thinking */}
      {isProcessing && (
        <div className="absolute inset-x-0 h-16 bg-gradient-to-b from-transparent via-orange-500/15 to-transparent animate-pulse pointer-events-none z-20" />
      )}

      {/* Local Scanline Overlay if enabled */}
      {scanlines && <div className="absolute inset-0 crt-scanlines pointer-events-none z-20" />}

      {/* Subtle Depth Vignette */}
      <div className="absolute inset-0 pointer-events-none z-20 shadow-[inset_0_0_85px_rgba(0,0,0,0.88)]" />
    </div>
  );
});
