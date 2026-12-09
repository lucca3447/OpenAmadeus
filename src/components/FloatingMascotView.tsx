import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Eye,
  Ghost,
  LockOpen,
  Maximize2,
  MessageSquare,
  Mic,
  MicOff,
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
  DesktopRect,
  FloatingMascotSize,
  getClickThroughState,
  getFloatingMascotSize,
  hideDesktopWindow,
  onDesktopEvent,
  setClickThrough,
  setFloatingMascotMode,
  setFloatingMascotSize,
  updateInteractiveRects,
} from '../services/desktopBridge';
import { AmadeusSpriteView } from './AmadeusSpriteView';
import { ToolApprovalCard } from './ToolApprovalCard';

const SIZE_CYCLE: FloatingMascotSize[] = ['sm', 'md', 'lg'];
const SIZE_LABELS: Record<FloatingMascotSize, string> = {
  sm: 'P',
  md: 'M',
  lg: 'G',
};

interface FloatingMascotViewProps {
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
  pendingApprovals: PendingToolApproval[];
  onToggleMic: () => void;
  onStopSpeaking: () => void;
  onSendMessage: (text: string) => void;
  onToggleScreen: () => void;
  onApproveTool: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onRejectTool: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onDismissApproval: (approvalId: string) => void;
}

export const FloatingMascotView: React.FC<FloatingMascotViewProps> = ({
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
  pendingApprovals,
  onToggleMic,
  onStopSpeaking,
  onSendMessage,
  onToggleScreen,
  onApproveTool,
  onRejectTool,
  onDismissApproval,
}) => {
  const [size, setSize] = useState<FloatingMascotSize>('md');
  const [clickThrough, setClickThroughState] = useState(false);
  const [pinSubtitle, setPinSubtitle] = useState(false);
  const [subtitleVisible, setSubtitleVisible] = useState(false);
  const [chatOpen, setChatOpen] = useState(false);
  const [draft, setDraft] = useState('');

  const unlockPillRef = useRef<HTMLButtonElement | null>(null);
  const approvalBoxRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const hideTimerRef = useRef<number | null>(null);

  const activeApprovals = pendingApprovals.filter((a) => a.status === 'pending');

  useEffect(() => {
    let active = true;
    void getFloatingMascotSize().then((s) => {
      if (active) setSize(s);
    });
    void getClickThroughState().then((ct) => {
      if (active) setClickThroughState(ct);
    });
    const unsubSize = onDesktopEvent<FloatingMascotSize>('amadeus://floating-size', (next) => {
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

  // Auto-show speech bubble when speaking/listening/processing, auto-hide after 8s of silence unless pinned
  const displayBubbleText = isListening
    ? interimTranscript || 'Ouvindo...'
    : isProcessing
      ? 'Processando...'
      : currentSubtitle;

  useEffect(() => {
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current);
      hideTimerRef.current = null;
    }

    if (isSpeaking || isListening || isProcessing) {
      setSubtitleVisible(true);
      return;
    }

    if (pinSubtitle && Boolean(displayBubbleText)) {
      setSubtitleVisible(true);
      return;
    }

    if (displayBubbleText) {
      setSubtitleVisible(true);
      hideTimerRef.current = window.setTimeout(() => {
        setSubtitleVisible(false);
      }, 8000);
    } else {
      setSubtitleVisible(false);
    }

    return () => {
      if (hideTimerRef.current !== null) {
        window.clearTimeout(hideTimerRef.current);
        hideTimerRef.current = null;
      }
    };
  }, [isSpeaking, isListening, isProcessing, displayBubbleText, pinSubtitle]);

  useEffect(() => {
    if (chatOpen) {
      inputRef.current?.focus();
    }
  }, [chatOpen]);

  // Report interactive DOM rects to Electron's click-through watchdog so unlock pill & HITL cards stay clickable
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

  const handleCycleSize = () => {
    const next = SIZE_CYCLE[(SIZE_CYCLE.indexOf(size) + 1) % SIZE_CYCLE.length];
    setSize(next);
    void setFloatingMascotSize(next);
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

  return (
    <div className="group relative w-full h-screen bg-[#09090b] border border-orange-500/45 overflow-hidden select-none flex flex-col justify-end">
      {/* Transparent Cutout Kurisu Stage (draggable when click-through is OFF) */}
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

      {/* Foreground HUD Stack (HITL Approvals + Auto-Hiding Speech Bubble + Hover Mini-Dock) */}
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
            className={`w-full rounded-sm bg-[#0b0a0d]/96 backdrop-blur-md border border-orange-400/80 border-l-[3px] border-l-orange-400 ring-1 ring-black/90 px-3 py-2 shadow-[0_8px_24px_rgba(0,0,0,0.85)] transition-opacity duration-200 ${
              clickThrough ? 'pointer-events-none' : 'pointer-events-auto amadeus-no-drag'
            }`}
          >
            <div className="flex items-center justify-between gap-2 mb-0.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                    isListening
                      ? 'bg-rose-400 animate-pulse'
                      : isProcessing
                        ? 'bg-amber-300 animate-pulse'
                        : isSpeaking
                          ? 'bg-orange-400 shadow-[0_0_6px_#fb923c]'
                          : 'bg-zinc-400'
                  }`}
                />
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
                      title="Parar fala"
                      className="p-0.5 text-zinc-200 hover:text-rose-400 transition-colors"
                    >
                      <VolumeX className="w-3.5 h-3.5" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setPinSubtitle((prev) => !prev)}
                    title={pinSubtitle ? 'Desafixar legenda' : 'Fixar legenda'}
                    className={`p-0.5 transition-colors ${
                      pinSubtitle ? 'text-orange-400' : 'text-zinc-300 hover:text-white'
                    }`}
                  >
                    {pinSubtitle ? <Pin className="w-3.5 h-3.5" /> : <PinOff className="w-3.5 h-3.5" />}
                  </button>
                </div>
              )}
            </div>
            <p className="text-xs leading-snug text-white font-sans line-clamp-4 break-words">
              {displayBubbleText}
            </p>
          </div>
        )}

        {chatOpen && !clickThrough && (
          <form
            onSubmit={handleSubmitDraft}
            className="w-full flex items-center gap-1.5 rounded-sm bg-[#0b0a0d]/96 backdrop-blur-md border border-orange-400/85 ring-1 ring-black/90 px-2.5 py-1.5 shadow-[0_8px_24px_rgba(0,0,0,0.85)] pointer-events-auto amadeus-no-drag"
          >
            <input
              ref={inputRef}
              type="text"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') setChatOpen(false);
              }}
              placeholder="Falar com Amadeus..."
              disabled={isProcessing}
              className="flex-1 bg-transparent text-xs text-white placeholder-zinc-400 focus:outline-none font-sans"
            />
            <button
              type="submit"
              disabled={!draft.trim() || isProcessing}
              title="Enviar"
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
              title="Destravar Click-Through"
              className="pointer-events-auto amadeus-no-drag inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#0b0a0d]/96 border border-orange-400 ring-1 ring-black/90 text-[11px] font-mono font-bold text-amber-100 hover:bg-orange-500 hover:text-black shadow-[0_6px_20px_rgba(0,0,0,0.85)] transition-colors"
            >
              <LockOpen className="w-3.5 h-3.5 text-orange-400" />
              <span>Destravar</span>
            </button>
          </div>
        ) : (
          <div
            className="pointer-events-auto amadeus-no-drag flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#0b0a0d]/96 backdrop-blur-md border border-orange-400/80 ring-1 ring-black/90 shadow-[0_8px_24px_rgba(0,0,0,0.85)] opacity-90 hover:opacity-100 focus-within:opacity-100 transition-opacity duration-150"
          >
            <button
              type="button"
              onClick={onToggleMic}
              title="Microfone / Push-to-Talk (Ctrl+Shift+Space)"
              className={`p-1.5 rounded-full transition-colors ${
                isListening
                  ? 'bg-rose-500/30 text-rose-300 animate-pulse'
                  : 'text-zinc-100 hover:text-orange-300 hover:bg-white/10'
              }`}
            >
              {isListening ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
            </button>

            <button
              type="button"
              onClick={() => setChatOpen((prev) => !prev)}
              title="Mensagem rápida"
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
              title={screenActive ? 'Parar visão de tela' : 'Compartilhar tela'}
              className={`p-1.5 rounded-full transition-colors ${
                screenActive
                  ? 'bg-emerald-500/25 text-emerald-300'
                  : 'text-zinc-100 hover:text-orange-300 hover:bg-white/10'
              }`}
            >
              {screenActive ? <Eye className="w-3.5 h-3.5" /> : <Monitor className="w-3.5 h-3.5" />}
            </button>

            <button
              type="button"
              onClick={handleCycleSize}
              title="Alternar tamanho (P / M / G)"
              className="px-2 py-0.5 rounded-full bg-orange-500/25 border border-orange-400/70 font-mono text-[10px] font-bold text-amber-100 hover:bg-orange-500 hover:text-black transition-colors"
            >
              {SIZE_LABELS[size]}
            </button>

            <button
              type="button"
              onClick={handleToggleClickThrough}
              title="Ativar Click-Through (cliques atravessam a mascote)"
              className="p-1.5 rounded-full text-zinc-100 hover:text-orange-300 hover:bg-white/10 transition-colors"
            >
              <Ghost className="w-3.5 h-3.5" />
            </button>

            <span className="w-px h-3.5 bg-zinc-600 mx-0.5" />

            <button
              type="button"
              onClick={() => void setFloatingMascotMode(false)}
              title="Voltar para o Workbench (Ctrl+Shift+M)"
              className="p-1.5 rounded-full text-zinc-100 hover:text-amber-200 hover:bg-white/10 transition-colors"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>

            <button
              type="button"
              onClick={() => void hideDesktopWindow()}
              title="Ocultar para a bandeja"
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
