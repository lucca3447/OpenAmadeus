import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Eye,
  Ghost,
  LockOpen,
  Maximize2,
  MessageSquare,
  Mic,
  Minus,
  Monitor,
  Pin,
  PinOff,
  Send,
  VolumeX,
} from 'lucide-react';
import {
  ApprovalDecisionResponse,
  CameraFraming,
  CameraMode,
  CharacterPose,
  Emotion,
  PendingToolApproval,
} from '../types/amadeus';
import {
  CompanionSize,
  DesktopRect,
  getClickThroughState,
  getCompanionSize,
  hideDesktopWindow,
  onDesktopEvent,
  setClickThrough,
  setCompanionMode,
  setCompanionSize,
  updateInteractiveRects,
} from '../services/desktopBridge';
import { AmadeusSpriteView } from './AmadeusSpriteView';
import { ToolApprovalCard } from './ToolApprovalCard';
import { getUiText } from '../i18n';

const SIZE_OPTIONS: { id: CompanionSize; label: string }[] = [
  { id: 'sm', label: 'S' },
  { id: 'md', label: 'M' },
  { id: 'lg', label: 'L' },
];

interface FloatingCompanionViewProps {
  lang?: string;
  personaName: string;
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  cameraMode?: CameraMode;
  spriteRevision?: number;
  isSpeaking: boolean;
  isListening: boolean;
  isProcessing: boolean;
  memoryPulse?: number;
  currentSubtitle: string;
  interimTranscript?: string;
  screenActive: boolean;
  backendOnline: boolean;
  errorNotice?: string | null;
  pendingApprovals: PendingToolApproval[];
  onToggleMic: () => void;
  onStopSpeaking: () => void;
  onSendMessage: (text: string) => void;
  onToggleScreen: () => void;
  onApproveTool: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onRejectTool: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onDismissApproval: (approvalId: string) => void;
  onOpenWorkbench?: () => void;
}

export const FloatingCompanionView: React.FC<FloatingCompanionViewProps> = ({
  lang,
  personaName,
  emotion,
  pose = 'default',
  camera,
  cameraMode,
  spriteRevision = 1,
  isSpeaking,
  isListening,
  isProcessing,
  memoryPulse = 0,
  currentSubtitle,
  interimTranscript = '',
  screenActive,
  backendOnline,
  errorNotice = null,
  pendingApprovals,
  onToggleMic,
  onStopSpeaking,
  onSendMessage,
  onToggleScreen,
  onApproveTool,
  onRejectTool,
  onDismissApproval,
  onOpenWorkbench,
}) => {
  const t = getUiText(lang).companionWindow;
  const [size, setSize] = useState<CompanionSize>('md');
  const [clickThrough, setClickThroughState] = useState(false);
  const [pinSubtitle, setPinSubtitle] = useState(false);
  const [subtitleVisible, setSubtitleVisible] = useState(false);
  const [bubbleHovered, setBubbleHovered] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [draft, setDraft] = useState('');

  const unlockPillRef = useRef<HTMLButtonElement | null>(null);
  const approvalBoxRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const hideTimerRef = useRef<number | null>(null);

  const activeApprovals = pendingApprovals.filter((a) => a.status === 'pending');

  useEffect(() => {
    let active = true;
    void getCompanionSize().then((s) => {
      if (active) setSize(s);
    });
    void getClickThroughState().then((ct) => {
      if (active) setClickThroughState(ct);
    });
    const unsubSize = onDesktopEvent<CompanionSize>('amadeus://floating-size', (next) => {
      if (active && (next === 'sm' || next === 'md' || next === 'lg')) setSize(next);
    });
    const unsubCt = onDesktopEvent<boolean>('amadeus://click-through', (next) => {
      if (active) setClickThroughState(Boolean(next));
    });
    return () => {
      active = false;
      unsubSize();
      unsubCt();
    };
  }, []);

  const hasError = !backendOnline || Boolean(errorNotice);
  const displayBubbleText = isListening
    ? interimTranscript || t.listening
    : isProcessing
      ? t.processing
      : errorNotice
        ? errorNotice
        : !backendOnline
          ? t.offline
          : currentSubtitle;

  useEffect(() => {
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current);
      hideTimerRef.current = null;
    }

    if (isSpeaking || isListening || isProcessing || hasError) {
      setSubtitleVisible(true);
      return;
    }

    if ((pinSubtitle || bubbleHovered) && Boolean(displayBubbleText)) {
      setSubtitleVisible(true);
      return;
    }

    if (displayBubbleText) {
      setSubtitleVisible(true);
      const durationMs = Math.max(6000, Math.min(30000, displayBubbleText.length * 70));
      hideTimerRef.current = window.setTimeout(() => {
        setSubtitleVisible(false);
      }, durationMs);
    } else {
      setSubtitleVisible(false);
    }

    return () => {
      if (hideTimerRef.current !== null) {
        window.clearTimeout(hideTimerRef.current);
        hideTimerRef.current = null;
      }
    };
  }, [isSpeaking, isListening, isProcessing, hasError, displayBubbleText, pinSubtitle, bubbleHovered]);

  useEffect(() => {
    if (chatOpen) {
      inputRef.current?.focus();
    }
  }, [chatOpen]);

  const syncInteractiveRects = useCallback(() => {
    if (!clickThrough) {
      void updateInteractiveRects([]);
      return;
    }
    const rects: DesktopRect[] = [];
    for (const el of [unlockPillRef.current, approvalBoxRef.current]) {
      if (!el) continue;
      const r = el.getBoundingClientRect();
      if (r.width > 0 && r.height > 0) {
        rects.push({ x: r.x, y: r.y, width: r.width, height: r.height });
      }
    }
    void updateInteractiveRects(rects);
  }, [clickThrough]);

  useEffect(() => {
    syncInteractiveRects();
    if (!clickThrough || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => syncInteractiveRects());
    if (unlockPillRef.current) ro.observe(unlockPillRef.current);
    if (approvalBoxRef.current) ro.observe(approvalBoxRef.current);
    window.addEventListener('resize', syncInteractiveRects);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', syncInteractiveRects);
    };
  }, [clickThrough, activeApprovals.length, syncInteractiveRects]);

  const handleSelectSize = (next: CompanionSize) => {
    setSize(next);
    void setCompanionSize(next);
  };

  const handleToggleClickThrough = () => {
    const next = !clickThrough;
    setClickThroughState(next);
    if (next) setChatOpen(false);
    void setClickThrough(next);
  };

  const handleSubmitDraft = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = draft.trim();
    if (!cleaned || isProcessing) return;
    setDraft('');
    setChatOpen(false);
    onSendMessage(cleaned);
  };

  const showBubble = subtitleVisible && Boolean(displayBubbleText);
  const dockForcedVisible = chatOpen || isListening || hasError;

  const statusDotClass = hasError
    ? 'bg-rose-500 shadow-[0_0_6px_#f43f5e]'
    : isListening
      ? 'bg-sky-400 animate-pulse'
      : isProcessing
        ? 'bg-amber-300 animate-pulse'
        : isSpeaking
          ? 'bg-orange-400 shadow-[0_0_6px_#fb923c]'
          : 'bg-zinc-500';

  return (
    <div className="group relative w-full h-dvh bg-transparent overflow-hidden select-none flex flex-col justify-end">
      {/* Transparent Cutout Stage (draggable when click-through is OFF) */}
      <div className={`absolute inset-0 ${clickThrough ? 'pointer-events-none' : 'amadeus-drag-region'}`}>
        <AmadeusSpriteView
          lang={lang}
          emotion={emotion}
          pose={pose}
          camera={camera}
          cameraMode={cameraMode}
          spriteRevision={spriteRevision}
          isSpeaking={isSpeaking}
          isListening={isListening}
          isProcessing={isProcessing}
          memoryPulse={memoryPulse}
          floating
          className="h-full w-full"
        />
      </div>

      {/* Foreground HUD Stack */}
      <div className="relative z-20 flex flex-col items-center gap-1.5 px-2.5 pb-2 pointer-events-none">
        {activeApprovals.length > 0 && (
          <div ref={approvalBoxRef} className="w-full space-y-1.5 pointer-events-auto amadeus-no-drag">
            {activeApprovals.map((appr) => (
              <ToolApprovalCard
                key={appr.id}
                approval={appr}
                onApprove={onApproveTool}
                onReject={onRejectTool}
                onDismiss={onDismissApproval}
                lang={lang}
                compact
              />
            ))}
          </div>
        )}

        {showBubble && (
          <div
            onMouseEnter={() => setBubbleHovered(true)}
            onMouseLeave={() => setBubbleHovered(false)}
            className={`w-full rounded-sm bg-[#0b0a0d]/95 backdrop-blur-md border ${
              hasError ? 'border-rose-500/80 border-l-rose-500' : 'border-orange-400/80 border-l-orange-400'
            } border-l-[3px] ring-1 ring-black/90 px-3 py-2 shadow-[0_8px_24px_rgba(0,0,0,0.85)] transition-opacity duration-200 ${
              clickThrough ? 'pointer-events-none' : 'pointer-events-auto amadeus-no-drag'
            }`}
          >
            <div className="flex items-center justify-between gap-2 mb-0.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${statusDotClass}`} />
                <span className="engraved-serif text-[10px] font-bold text-amber-100 tracking-wider truncate">
                  {personaName}
                </span>
              </div>
              {!clickThrough && (
                <div className="flex items-center gap-1 shrink-0">
                  {isSpeaking && (
                    <button
                      type="button"
                      onClick={onStopSpeaking}
                      title={t.stopVoice}
                      aria-label={t.stopVoice}
                      className="p-0.5 text-zinc-200 hover:text-rose-400 transition-colors"
                    >
                      <VolumeX className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setPinSubtitle((prev) => !prev)}
                    title={pinSubtitle ? t.unpin : t.pin}
                    aria-label={pinSubtitle ? t.unpin : t.pin}
                    aria-pressed={pinSubtitle}
                    className={`p-0.5 transition-colors ${
                      pinSubtitle ? 'text-orange-400' : 'text-zinc-300 hover:text-white'
                    }`}
                  >
                    {pinSubtitle ? <Pin className="w-3.5 h-3.5" /> : <PinOff className="w-3.5 h-3.5" />}
                  </button>
                </div>
              )}
            </div>
            <p className="text-xs leading-snug text-white font-sans max-h-36 overflow-y-auto break-words pr-1">
              {displayBubbleText}
            </p>
          </div>
        )}

        {chatOpen && !clickThrough && (
          <form
            onSubmit={handleSubmitDraft}
            className="w-full flex items-center gap-1.5 rounded-sm bg-[#0b0a0d]/95 backdrop-blur-md border border-orange-400/85 ring-1 ring-black/90 px-2.5 py-1.5 shadow-[0_8px_24px_rgba(0,0,0,0.85)] pointer-events-auto amadeus-no-drag"
          >
            <input
              ref={inputRef}
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') setChatOpen(false);
              }}
              placeholder={t.placeholder.replace('{name}', personaName)}
              disabled={isProcessing}
              className="flex-1 bg-transparent text-xs text-white placeholder-zinc-400 focus:outline-none font-sans"
            />
            <button
              type="submit"
              disabled={!draft.trim() || isProcessing}
              title={t.send}
              aria-label={t.send}
              className="p-1 text-orange-400 hover:text-amber-200 disabled:opacity-40 transition-colors"
            >
              <Send className="w-3.5 h-3.5" />
            </button>
          </form>
        )}

        {clickThrough ? (
          <div className="w-full flex justify-end">
            <button
              ref={unlockPillRef}
              type="button"
              onClick={handleToggleClickThrough}
              title={t.unlockTitle}
              aria-label={t.unlockTitle}
              className="pointer-events-auto amadeus-no-drag inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#0b0a0d]/95 border border-orange-400 ring-1 ring-black/90 text-[11px] font-mono font-bold text-amber-100 hover:bg-orange-500 hover:text-black shadow-[0_6px_20px_rgba(0,0,0,0.85)] transition-colors"
            >
              <LockOpen className="w-3.5 h-3.5 text-orange-400" />
              <span>{t.unlock}</span>
            </button>
          </div>
        ) : (
          <div
            className={`pointer-events-auto amadeus-no-drag flex items-center gap-1 px-2 py-1 rounded-full bg-[#0b0a0d]/95 backdrop-blur-md border border-orange-400/80 ring-1 ring-black/90 shadow-[0_8px_24px_rgba(0,0,0,0.85)] transition-opacity duration-150 ${
              dockForcedVisible
                ? 'opacity-100'
                : 'opacity-0 group-hover:opacity-100 group-focus-within:opacity-100'
            }`}
          >
            <span className={`w-1.5 h-1.5 rounded-full ml-1 shrink-0 ${statusDotClass}`} aria-hidden="true" />

            <button
              type="button"
              onClick={onToggleMic}
              title={t.mic}
              aria-label={t.mic}
              aria-pressed={isListening}
              className={`p-1.5 rounded-full transition-colors ${
                isListening
                  ? 'bg-sky-500/30 text-sky-300 animate-pulse'
                  : 'text-zinc-100 hover:text-orange-300 hover:bg-white/10'
              }`}
            >
              <Mic className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => setChatOpen((prev) => !prev)}
              title={t.quickMessage}
              aria-label={t.quickMessage}
              aria-pressed={chatOpen}
              className={`p-1.5 rounded-full transition-colors ${
                chatOpen
                  ? 'bg-orange-500/30 text-amber-200'
                  : 'text-zinc-100 hover:text-orange-300 hover:bg-white/10'
              }`}
            >
              <MessageSquare className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={onToggleScreen}
              title={screenActive ? t.screenOff : t.screenOn}
              aria-label={screenActive ? t.screenOff : t.screenOn}
              aria-pressed={screenActive}
              className={`p-1.5 rounded-full transition-colors ${
                screenActive
                  ? 'bg-emerald-500/25 text-emerald-300'
                  : 'text-zinc-100 hover:text-orange-300 hover:bg-white/10'
              }`}
            >
              {screenActive ? <Eye className="w-3.5 h-3.5" /> : <Monitor className="w-3.5 h-3.5" />}
            </button>

            <div className="flex items-center rounded-full border border-orange-400/50 bg-black/60 p-0.5" role="group" aria-label={t.size}>
              {SIZE_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleSelectSize(opt.id)}
                  aria-pressed={size === opt.id}
                  className={`px-1.5 py-0.5 rounded-full font-mono text-[9px] font-bold transition-colors ${
                    size === opt.id
                      ? 'bg-orange-500 text-black'
                      : 'text-zinc-300 hover:text-white'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleToggleClickThrough}
              title={t.clickThrough}
              aria-label={t.clickThrough}
              className="p-1.5 rounded-full text-zinc-100 hover:text-orange-300 hover:bg-white/10 transition-colors"
            >
              <Ghost className="w-3.5 h-3.5" />
            </button>

            <span className="w-px h-3.5 bg-zinc-600 mx-0.5" />

            <button
              type="button"
              onClick={() => (onOpenWorkbench ? onOpenWorkbench() : void setCompanionMode(false))}
              title={t.workbench}
              aria-label={t.workbench}
              className="p-1.5 rounded-full text-zinc-100 hover:text-amber-200 hover:bg-white/10 transition-colors"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => void hideDesktopWindow()}
              title={t.hide}
              aria-label={t.hide}
              className="p-1.5 rounded-full text-zinc-200 hover:text-white hover:bg-white/10 transition-colors"
            >
              <Minus className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
