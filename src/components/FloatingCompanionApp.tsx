import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Eye,
  EyeOff,
  GripHorizontal,
  Loader2,
  Maximize2,
  MessageSquare,
  Mic,
  MicOff,
  Phone,
  Send,
  Sparkles,
  Square,
} from 'lucide-react';
import { EMOTION_LABELS, getUiText } from '../i18n';
import { OpenAmadeusMark } from './OpenAmadeusBrand';
import {
  configureSpriteRuntime,
  inferCameraFraming,
  normalizeEmotion,
  resolveKurisuSprite,
  type CustomSpriteManifest,
} from '../services/spriteCatalog';
import type {
  CameraFraming,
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
  const [isBlinking, setIsBlinking] = useState(false);
  const [imageError, setImageError] = useState(false);
  const [showQuickInput, setShowQuickInput] = useState(false);
  const [draft, setDraft] = useState('');
  const emotionRef = useRef(state.emotion);
  emotionRef.current = state.emotion;

  useEffect(() => {
    document.documentElement.classList.add('companion-transparent');
    return () => {
      document.documentElement.classList.remove('companion-transparent');
    };
  }, []);

  useEffect(() => {
    if (!bridge) return;
    return bridge.onCompanionState((next) => {
      if (next.spriteConfig) {
        configureSpriteRuntime({
          backendBaseUrl: next.spriteConfig.backendBaseUrl,
          activePackId: next.spriteConfig.activePackId,
          revision: next.spriteConfig.revision,
          customManifest: (next.spriteConfig.customManifest as CustomSpriteManifest | null) ?? null,
        });
      }
      setState(next);
    });
  }, [bridge]);

  // Autonomous local blinking so Companion stays alive with zero idle IPC traffic
  useEffect(() => {
    let timer: number | null = null;
    let cancelled = false;

    const schedule = (fn: () => void, ms: number) => {
      if (timer !== null) window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        timer = null;
        if (!cancelled) fn();
      }, ms);
    };

    const nextBlink = () => {
      const delay = Math.floor(Math.random() * 2400) + 3200;
      schedule(() => {
        const canonical = normalizeEmotion(emotionRef.current as Emotion);
        if (canonical === 'eyes_closed' || canonical === 'wink') {
          nextBlink();
          return;
        }
        setIsBlinking(true);
        schedule(() => {
          setIsBlinking(false);
          nextBlink();
        }, 125);
      }, delay);
    };

    nextBlink();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, []);

  const emotion = (state.emotion || 'neutral') as Emotion;
  const canonicalEmotion = normalizeEmotion(emotion);
  const pose: CharacterPose =
    state.pose === 'backview'
      ? 'backview'
      : state.pose === 'crossed_arms'
        ? 'crossed_arms'
        : 'default';
  const activeCamera: CameraFraming =
    state.cameraMode === 'closeup' || state.cameraMode === 'medium' || state.cameraMode === 'full'
      ? state.cameraMode
      : (state.camera as CameraFraming | undefined) || inferCameraFraming(emotion, pose);

  const spriteUrl = resolveKurisuSprite(
    emotion,
    state.mouthState,
    isBlinking && !state.isSpeaking,
    pose,
    activeCamera,
  );

  useEffect(() => {
    setImageError(false);
  }, [spriteUrl]);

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
    <div className="w-screen h-[100dvh] flex flex-col justify-between p-2 sm:p-2.5 overflow-hidden select-none font-mono bg-transparent">
      {/* Top Floating Control Pill (Draggable handle + High-Contrast Actions) */}
      <div className="companion-drag flex items-center justify-between gap-1.5 sm:gap-2 px-2.5 sm:px-3 py-1.5 rounded-full bg-[#09090b]/92 backdrop-blur-md border border-amber-500/50 shadow-[0_6px_22px_rgba(0,0,0,0.9)] min-w-0">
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

      {/* Transparent Sprite Stage (Draggable body with dark halo for light/dark desktop contrast) */}
      <div className="companion-drag flex-1 min-h-0 flex items-center justify-center overflow-hidden py-1">
        {spriteUrl && !imageError ? (
          <img
            src={spriteUrl}
            alt={state.personaName}
            draggable={false}
            onError={() => setImageError(true)}
            className="max-h-full max-w-full object-contain animate-amadeus-breathe"
            style={{
              filter:
                'drop-shadow(0 6px 16px rgba(0, 0, 0, 0.92)) drop-shadow(0 0 12px rgba(249, 115, 22, 0.25))',
            }}
          />
        ) : (
          <div className="w-24 h-24 sm:w-32 sm:h-32 rounded-full bg-[#09090b]/92 border-2 border-orange-400/90 shadow-[0_8px_28px_rgba(0,0,0,0.92)] flex flex-col items-center justify-center gap-1 text-center">
            <OpenAmadeusMark showDockAccent className="w-12 h-12 sm:w-16 sm:h-16" title="OpenAmadeus" />
            <span className="text-[9px] text-amber-200 uppercase tracking-widest">
              {canonicalEmotion}
            </span>
          </div>
        )}
      </div>

      {/* Bottom High-Contrast Subtitle & Quick Input Card */}
      <div className="companion-no-drag rounded-lg bg-[#09090b]/92 backdrop-blur-md border border-orange-500/55 shadow-[0_10px_28px_rgba(0,0,0,0.94)] px-3 py-2.5 space-y-2">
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
            <div className="flex items-center justify-between gap-2 text-[10px]">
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

            <div className="text-xs leading-snug text-zinc-100 font-sans max-h-20 overflow-y-auto break-words">
              {state.interimTranscript
                ? state.interimTranscript
                : state.subtitle || tc.idleHint}
            </div>

            {showQuickInput && (
              <form onSubmit={handleSubmitDraft} className="flex items-center gap-1.5 pt-1 border-t border-amber-900/40">
                <input
                  type="text"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  disabled={state.isProcessing}
                  placeholder={tc.inputPlaceholder}
                  className="flex-1 min-w-0 h-8 px-2.5 rounded bg-black/90 border border-amber-900/60 focus:border-orange-400 text-xs text-zinc-100 placeholder-zinc-500 font-sans outline-none"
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
