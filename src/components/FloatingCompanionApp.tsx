import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Eye,
  EyeOff,
  Gamepad2,
  GripHorizontal,
  Loader2,
  Maximize2,
  MessageSquare,
  Mic,
  MicOff,
  Music,
  Phone,
  Send,
  Sparkles,
  Square,
  Timer,
} from 'lucide-react';
import { EMOTION_LABELS, getUiText } from '../i18n';
import { AvatarStage } from './AvatarStage';
import {
  computeObjectContainRect,
  extractAlphaMaskFromImage,
  sampleAlphaMask,
} from '../services/companionAlphaMask';
import {
  configureSpriteRuntime,
  normalizeEmotion,
  type CustomSpriteManifest,
} from '../services/spriteCatalog';
import type {
  CameraFraming,
  CameraMode,
  CharacterPose,
  Emotion,
} from '../types/amadeus';
import type { DesktopCompanionState } from '../types/desktop';

const INITIAL_STATE: DesktopCompanionState = {
  callState: 'connected',
  personaName: 'Makise Kurisu',
  emotion: 'neutral',
  pose: 'default',
  cameraMode: 'auto',
  mouthState: 'closed',
  isSpeaking: false,
  isListening: false,
  isTranscribing: false,
  isProcessing: false,
  subtitle: '',
  interimTranscript: '',
  micError: null,
  uiLang: 'pt',
  showEmotionHud: true,
};

export const FloatingCompanionApp: React.FC = () => {
  const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
  const [state, setState] = useState<DesktopCompanionState>(INITIAL_STATE);
  const [hasSyncedState, setHasSyncedState] = useState(!bridge);
  const [showQuickInput, setShowQuickInput] = useState(false);
  const [draft, setDraft] = useState('');
  const quickInputRef = useRef<HTMLInputElement | null>(null);

  // 128x128 alpha hit-test mask (2D/2.5D) & Raycaster hit-tester (VRM 3D) — zero gl.readPixels
  const spriteImgRef = useRef<HTMLImageElement | null>(null);
  const spriteHitElRef = useRef<HTMLElement | null>(null);
  const customHitTesterRef = useRef<((clientX: number, clientY: number) => boolean) | null>(null);
  const alphaMaskRef = useRef<Uint8Array | null>(null);
  const alphaMaskCacheRef = useRef<Map<string, Uint8Array>>(new Map());
  const isDraggingRef = useRef(false);
  const lastIgnoreMouseRef = useRef<boolean | null>(null);
  const hitTestRafRef = useRef<number | null>(null);

  const applyIgnoreMouse = useCallback(
    (ignore: boolean) => {
      if (!bridge?.setCompanionIgnoreMouseEvents) return;
      if (lastIgnoreMouseRef.current === ignore) return;
      lastIgnoreMouseRef.current = ignore;
      bridge.setCompanionIgnoreMouseEvents(ignore);
    },
    [bridge],
  );

  const handleHitTestRegister = useCallback(
    (tester: ((clientX: number, clientY: number) => boolean) | null) => {
      customHitTesterRef.current = tester;
    },
    [],
  );

  const handleSpriteImageChange = useCallback(
    (img: HTMLImageElement | null, url: string, hitTarget?: HTMLElement | null) => {
      spriteImgRef.current = img;
      spriteHitElRef.current = hitTarget ?? img;
      if (!img || !url) {
        alphaMaskRef.current = null;
        return;
      }
      alphaMaskRef.current = extractAlphaMaskFromImage(img, url, alphaMaskCacheRef.current);
    },
    [],
  );

  useEffect(() => {
    document.documentElement.classList.add('companion-transparent');
    return () => {
      document.documentElement.classList.remove('companion-transparent');
    };
  }, []);

  // Grant focus ONLY while Quick Input is active so overlay never steals focus from games/editors
  useEffect(() => {
    bridge?.setCompanionFocusable?.(showQuickInput);
    if (showQuickInput) {
      applyIgnoreMouse(false);
      window.setTimeout(() => quickInputRef.current?.focus(), 20);
    }
    return () => {
      if (showQuickInput) {
        bridge?.setCompanionFocusable?.(false);
      }
    };
  }, [bridge, showQuickInput, applyIgnoreMouse]);

  // Click-through alpha hit-testing over transparent margins (throttled to 1 rAF)
  useEffect(() => {
    if (!bridge?.setCompanionIgnoreMouseEvents) return;

    const evaluateHit = (clientX: number, clientY: number) => {
      if (isDraggingRef.current || showQuickInput) {
        applyIgnoreMouse(false);
        return;
      }

      const el = document.elementFromPoint(clientX, clientY);
      if (el?.closest('[data-companion-opaque="true"]')) {
        applyIgnoreMouse(false);
        return;
      }

      if (customHitTesterRef.current) {
        applyIgnoreMouse(!customHitTesterRef.current(clientX, clientY));
        return;
      }

      const img = spriteImgRef.current;
      const hitEl = spriteHitElRef.current ?? img;
      if (img && hitEl && hitEl.isConnected) {
        const rect = hitEl.getBoundingClientRect();
        if (
          clientX >= rect.left &&
          clientX <= rect.right &&
          clientY >= rect.top &&
          clientY <= rect.bottom
        ) {
          const mask = alphaMaskRef.current;
          if (!mask) {
            // Tainted/unready fallback: treat rendered sprite box as opaque
            applyIgnoreMouse(false);
            return;
          }
          const contain = computeObjectContainRect(
            rect.width,
            rect.height,
            img.naturalWidth,
            img.naturalHeight,
          );
          if (contain.width > 0 && contain.height > 0) {
            const normX = (clientX - rect.left - contain.x) / contain.width;
            const normY = (clientY - rect.top - contain.y) / contain.height;
            applyIgnoreMouse(!sampleAlphaMask(mask, normX, normY));
            return;
          }
        }
      }

      applyIgnoreMouse(true);
    };

    const onMouseMove = (e: MouseEvent) => {
      const { clientX, clientY } = e;
      if (hitTestRafRef.current !== null) return;
      hitTestRafRef.current = window.requestAnimationFrame(() => {
        hitTestRafRef.current = null;
        evaluateHit(clientX, clientY);
      });
    };

    window.addEventListener('mousemove', onMouseMove, { passive: true });
    return () => {
      window.removeEventListener('mousemove', onMouseMove);
      if (hitTestRafRef.current !== null) {
        window.cancelAnimationFrame(hitTestRafRef.current);
        hitTestRafRef.current = null;
      }
      applyIgnoreMouse(false);
    };
  }, [bridge, showQuickInput, applyIgnoreMouse]);

  const handleDragPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0 || !bridge?.startCompanionDrag) return;
      const target = e.target as HTMLElement | null;
      if (target?.closest('button, input, textarea, select, a, form')) return;
      isDraggingRef.current = true;
      applyIgnoreMouse(false);
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // Ignore pointer capture errors
      }
      bridge.startCompanionDrag();
    },
    [bridge, applyIgnoreMouse],
  );

  const handleDragPointerMove = useCallback(() => {
    if (!isDraggingRef.current) return;
    bridge?.moveCompanionDrag?.();
  }, [bridge]);

  const handleDragPointerEnd = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!isDraggingRef.current) return;
      isDraggingRef.current = false;
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore release errors
      }
      bridge?.endCompanionDrag?.();
    },
    [bridge],
  );

  useEffect(() => {
    if (!bridge) return;
    let active = true;
    const applyState = (next: DesktopCompanionState | null) => {
      if (!active || !next) return;
      if (next.spriteConfig) {
        configureSpriteRuntime({
          backendBaseUrl: next.spriteConfig.backendBaseUrl,
          activePackId: next.spriteConfig.activePackId,
          revision: next.spriteConfig.revision,
          depthCount: next.spriteConfig.depthCount ?? 0,
          customManifest: (next.spriteConfig.customManifest as CustomSpriteManifest | null) ?? null,
        });
      }
      setState(next);
      setHasSyncedState(true);
    };
    const unsubscribe = bridge.onCompanionState(applyState);
    void bridge.getCompanionState?.().then(applyState);
    // Always request a live snapshot once subscribed so cold-start Companion never misses initial avatarRenderer
    bridge.sendCompanionAction({ type: 'request-state' });
    return () => {
      active = false;
      unsubscribe();
    };
  }, [bridge]);

  const emotion = (state.emotion || 'neutral') as Emotion;
  const canonicalEmotion = normalizeEmotion(emotion);
  const pose: CharacterPose =
    state.pose === 'backview'
      ? 'backview'
      : state.pose === 'crossed_arms'
        ? 'crossed_arms'
        : 'default';
  const cameraMode: CameraMode =
    state.cameraMode === 'closeup' || state.cameraMode === 'medium' || state.cameraMode === 'full'
      ? state.cameraMode
      : 'auto';
  const camera = state.camera as CameraFraming | undefined;
  const spriteRevision = state.spriteConfig?.revision ?? 1;

  const ui = getUiText(state.uiLang);
  const tc = ui.companionMode;
  const emotionLabel = EMOTION_LABELS[state.uiLang]?.[emotion] || canonicalEmotion.toUpperCase();

  const sendAction = (action: Parameters<NonNullable<typeof bridge>['sendCompanionAction']>[0]) => {
    bridge?.sendCompanionAction(action);
  };

  const handleSubmitDraft = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = draft.trim();
    if (!clean || state.isProcessing) return;
    sendAction({ type: 'send-message', text: clean });
    setDraft('');
  };

  return (
    <div className="w-screen h-[100dvh] flex flex-col justify-between gap-1.5 p-2.5 sm:p-3 overflow-hidden select-none font-mono bg-transparent">
      {/* Top Floating Control Pill (IPC Draggable handle + High-Contrast Actions) */}
      <div
        data-companion-opaque="true"
        onPointerDown={handleDragPointerDown}
        onPointerMove={handleDragPointerMove}
        onPointerUp={handleDragPointerEnd}
        onPointerCancel={handleDragPointerEnd}
        className="cursor-grab active:cursor-grabbing flex items-center justify-between gap-1.5 sm:gap-2 px-2.5 sm:px-3 py-1.5 rounded-full bg-[#09090b]/92 backdrop-blur-md border border-amber-500/50 shadow-[0_6px_22px_rgba(0,0,0,0.9)] min-w-0"
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <GripHorizontal className="w-3.5 h-3.5 text-amber-400/80 shrink-0" />
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              state.micError
                ? 'bg-rose-400 shadow-[0_0_8px_#fb7185]'
                : state.isListening
                  ? 'bg-sky-400 shadow-[0_0_8px_#38bdf8] animate-pulse'
                  : state.isTranscribing
                    ? 'bg-amber-400 shadow-[0_0_8px_#fbbf24] animate-pulse'
                    : state.isSpeaking
                      ? 'bg-orange-400 shadow-[0_0_8px_#fb923c] animate-pulse'
                      : 'bg-emerald-400'
            }`}
          />
          <span className="engraved-serif text-[11px] font-bold text-amber-100 tracking-wider truncate">
            {state.personaName.toUpperCase()}
          </span>
        </div>

        <div className="companion-no-drag flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={() => sendAction({ type: 'toggle-mic' })}
            title={state.micError || tc.micBtnTitle}
            aria-label={tc.micBtnTitle}
            className={`w-7 h-7 rounded-full flex items-center justify-center border transition-colors ${
              state.micError
                ? 'bg-rose-500/20 border-rose-400 text-rose-200'
                : state.isListening
                  ? 'bg-sky-500/25 border-sky-400 text-sky-200 animate-pulse'
                  : state.isTranscribing
                    ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                    : 'bg-zinc-900/90 border-amber-700/60 text-amber-200 hover:border-orange-400 hover:text-white'
            }`}
          >
            {state.isTranscribing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : state.isListening ? (
              <Mic className="w-3.5 h-3.5" />
            ) : (
              <MicOff className="w-3.5 h-3.5" />
            )}
          </button>

          {state.isSpeaking && (
            <button
              type="button"
              onClick={() => sendAction({ type: 'stop-speaking' })}
              title={tc.stopVoiceTitle}
              aria-label={tc.stopVoiceTitle}
              className="w-7 h-7 rounded-full flex items-center justify-center border border-amber-400 bg-amber-950/70 text-amber-200 hover:text-white"
            >
              <Square className="w-3 h-3 fill-amber-300" />
            </button>
          )}

          {state.screenActive && (
            <>
              <button
                type="button"
                onClick={() => sendAction({ type: 'cycle-proactive' })}
                title={tc.cycleCoPilotTitle}
                aria-label={tc.cycleCoPilotTitle}
                className={`w-7 h-7 rounded-full flex items-center justify-center border transition-colors ${
                  state.proactiveMode && state.proactiveMode !== 'off'
                    ? state.proactiveChecking
                      ? 'bg-orange-500/25 border-orange-400 text-orange-200 animate-pulse'
                      : 'bg-emerald-500/20 border-emerald-400 text-emerald-200'
                    : 'bg-zinc-900/90 border-zinc-700 text-zinc-400 hover:border-amber-500 hover:text-amber-200'
                }`}
              >
                {state.proactiveMode && state.proactiveMode !== 'off' ? (
                  <Eye className="w-3.5 h-3.5" />
                ) : (
                  <EyeOff className="w-3.5 h-3.5" />
                )}
              </button>
              {!state.visionPaused && (
                <button
                  type="button"
                  onClick={() => sendAction({ type: 'react-screen' })}
                  disabled={state.proactiveChecking || state.isProcessing}
                  title={tc.reactScreenTitle}
                  aria-label={tc.reactScreenTitle}
                  className="w-7 h-7 rounded-full flex items-center justify-center border border-orange-500/60 bg-orange-950/60 text-amber-200 hover:border-orange-400 hover:text-white disabled:opacity-40"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                </button>
              )}
            </>
          )}

          <button
            type="button"
            onClick={() => setShowQuickInput((prev) => !prev)}
            title={tc.quickInputTitle}
            aria-label={tc.quickInputTitle}
            className={`w-7 h-7 rounded-full flex items-center justify-center border transition-colors ${
              showQuickInput
                ? 'bg-orange-500/25 border-orange-400 text-amber-100'
                : 'bg-zinc-900/90 border-zinc-700 text-zinc-300 hover:border-orange-400 hover:text-white'
            }`}
          >
            <MessageSquare className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={() => sendAction({ type: 'exit' })}
            title={tc.exitBtnTitle}
            aria-label={tc.exitBtnTitle}
            className="w-7 h-7 rounded-full flex items-center justify-center border border-zinc-700 bg-zinc-900/90 text-zinc-200 hover:border-orange-400 hover:text-white"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Transparent Sprite Stage (via pluggable AvatarStageProps + IPC drag + 128x128 alpha hit-test) */}
      <div
        onPointerDown={handleDragPointerDown}
        onPointerMove={handleDragPointerMove}
        onPointerUp={handleDragPointerEnd}
        onPointerCancel={handleDragPointerEnd}
        className="cursor-grab active:cursor-grabbing flex-1 min-h-0 flex items-center justify-center overflow-hidden py-1"
      >
        {hasSyncedState ? (
          <AvatarStage
            renderer={
              state.avatarRenderer === 'vrm_3d'
                ? 'vrm_3d'
                : state.avatarRenderer === 'live2d'
                  ? 'live2d'
                  : state.avatarRenderer === 'sprite_2d'
                    ? 'sprite_2d'
                    : 'sprite_25d'
            }
            variant="floating"
            personaId={state.personaId}
            personaName={state.personaName}
            emotion={emotion}
            pose={pose}
            camera={camera}
            cameraMode={cameraMode}
            spriteRevision={spriteRevision}
            vrmRevision={state.vrmRevision ?? 1}
            live2dRevision={state.live2dRevision ?? 1}
            affectState={state.affectState ?? null}
            mouthState={state.mouthState}
            isSpeaking={state.isSpeaking}
            isListening={state.isListening}
            isProcessing={state.isProcessing}
            onSpriteImageChange={handleSpriteImageChange}
            onHitTestRegister={handleHitTestRegister}
            lang={state.uiLang}
          />
        ) : (
          <div className="w-full h-full" />
        )}
      </div>

      {/* Bottom High-Contrast Subtitle & Quick Input Card */}
      <div
        data-companion-opaque="true"
        className="w-full shrink-0 rounded-lg bg-[#09090b]/94 backdrop-blur-md border border-orange-500/60 shadow-[0_10px_28px_rgba(0,0,0,0.95)] px-3.5 py-3 space-y-2"
      >
        {state.callState !== 'connected' ? (
          <button
            type="button"
            onClick={() => sendAction({ type: 'accept-call' })}
            className="copper-capsule w-full py-2 text-xs font-bold text-amber-100 hover:text-white flex items-center justify-center gap-2"
          >
            <Phone className="w-3.5 h-3.5 text-orange-400" />
            <span>{tc.connectBtn}</span>
          </button>
        ) : (
          <>
            <div className="flex items-center justify-between gap-2 text-[11px]">
              <span
                className={`font-bold tracking-wider uppercase truncate inline-flex items-center gap-1 ${
                  state.micError
                    ? 'text-rose-400'
                    : state.isListening
                      ? 'text-sky-300'
                      : state.isTranscribing
                        ? 'text-amber-300'
                        : 'text-orange-400'
                }`}
              >
                {state.micError ? (
                  <>
                    <AlertTriangle className="w-3 h-3 shrink-0" />
                    <span>{tc.micErrorBadge}</span>
                  </>
                ) : state.isListening ? (
                  <>
                    <Mic className="w-3 h-3 shrink-0 animate-pulse" />
                    <span>{tc.listeningBadge}</span>
                  </>
                ) : state.isTranscribing ? (
                  <>
                    <Loader2 className="w-3 h-3 shrink-0 animate-spin" />
                    <span>{tc.transcribingBadge}</span>
                  </>
                ) : state.isProcessing ? (
                  tc.processingBadge
                ) : state.showEmotionHud ? (
                  emotionLabel
                ) : (
                  state.personaName
                )}
              </span>
              <span className="text-zinc-400 shrink-0">Ctrl+Shift+M</span>
            </div>

            {state.micError && (
              <div className="text-[11px] leading-snug text-rose-200 bg-rose-950/50 border border-rose-500/40 rounded px-2 py-1 font-sans break-words">
                {state.micError}
              </div>
            )}

            {(state.isGamePaused || state.nowPlaying || state.pomodoro) && (
              <div className="flex flex-wrap items-center gap-1.5 text-[10px] text-amber-200/90">
                {state.pomodoro && (
                  <span
                    className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border font-bold uppercase ${
                      state.pomodoro.phase === 'focus'
                        ? 'bg-orange-950/70 border-orange-400/50 text-amber-200'
                        : 'bg-emerald-950/70 border-emerald-400/50 text-emerald-200'
                    }`}
                  >
                    <Timer className="w-3 h-3 shrink-0" />
                    <span>
                      {state.pomodoro.phase === 'focus' ? 'FOCUS' : 'BREAK'} {state.pomodoro.clock}
                      {state.pomodoro.isPaused ? ' ⏸' : ''}
                    </span>
                  </span>
                )}
                {state.isGamePaused ? (
                  <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-950/60 border border-emerald-500/40 text-emerald-300 font-bold uppercase">
                    <Gamepad2 className="w-3 h-3 shrink-0" />
                    <span>GAME · VRAM FREE</span>
                  </span>
                ) : (
                  state.nowPlaying && (
                    <span className="inline-flex items-center gap-1 text-amber-200/85 truncate max-w-full" title={state.nowPlaying}>
                      <Music className="w-3 h-3 text-orange-400 shrink-0" />
                      <span className="truncate">{state.nowPlaying}</span>
                    </span>
                  )
                )}
              </div>
            )}

            <div className="text-[clamp(14px,3.3vw,16px)] leading-[1.45] tracking-[0.01em] text-zinc-50 font-sans max-h-[26vh] overflow-y-auto break-words pr-1">
              {state.interimTranscript
                ? state.interimTranscript
                : state.subtitle || tc.idleHint}
            </div>

            {showQuickInput && (
              <form onSubmit={handleSubmitDraft} className="flex items-center gap-1.5 pt-1.5 border-t border-amber-900/40">
                <input
                  ref={quickInputRef}
                  type="text"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={() => {
                    if (!draft.trim()) setShowQuickInput(false);
                  }}
                  disabled={state.isProcessing}
                  placeholder={tc.inputPlaceholder}
                  className="flex-1 min-w-0 h-9 px-3 rounded bg-black/90 border border-amber-900/60 focus:border-orange-400 text-[13px] text-zinc-100 placeholder-zinc-500 font-sans outline-none"
                />
                <button
                  type="submit"
                  disabled={state.isProcessing || !draft.trim()}
                  aria-label={tc.sendBtnTitle}
                  className="h-8 px-2.5 rounded border border-orange-500/60 bg-orange-950/50 text-amber-200 hover:text-white disabled:opacity-40 flex items-center justify-center"
                >
                  <Send className="w-3.5 h-3.5" />
                </button>
              </form>
            )}
          </>
        )}
      </div>
    </div>
  );
};
