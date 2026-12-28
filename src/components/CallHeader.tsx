import React, { useState, useEffect, useRef } from 'react';
import {
  MessageSquare,
  Video,
  Tv,
  Menu,
  Cpu,
  Database,
  RefreshCw,
  Scale,
  Volume2,
  Mic,
  Sliders,
  Activity,
  Eye,
  PictureInPicture2,
  ArrowUpCircle,
  MoreHorizontal,
  Gamepad2,
  Music,
  Timer,
  Play,
  Pause,
  SkipForward,
  RotateCcw,
  X,
} from 'lucide-react';
import type { DesktopUpdateInfo } from '../types/desktop';
import type { PomodoroPresetId, PomodoroState } from '../services/pomodoro';
import { AIStatus } from '../services/llmCatalog';
import { BackendConnectionState, BackendHealth } from '../services/backendService';
import { AppLanguage, ClientTurnTelemetry, LLMFallbackSettings, SettingsSectionId, VoiceSettings } from '../types/amadeus';
import { getUiText, normalizeAppLang } from '../i18n';
import { OpenAmadeusLockup } from './OpenAmadeusBrand';

interface CallHeaderProps {
  viewMode?: 'terminal' | 'call';
  onSwitchViewMode?: (mode: 'terminal' | 'call') => void;
  scanlines?: boolean;
  onToggleScanlines?: () => void;
  onToggleSidebar?: () => void;
  isCalling: boolean;
  aiStatus: AIStatus;
  personaName: string;
  onNewCall?: () => void;
  backendHealth?: BackendHealth | null;
  backendState?: BackendConnectionState;
  onRetryBackend?: () => void;
  onOpenLegal?: () => void;
  voiceSettings?: VoiceSettings;
  llmSettings?: LLMFallbackSettings;
  onOpenSettingsWithSection?: (section: SettingsSectionId) => void;
  ttfaMs?: number | null;
  lastTurnTelemetry?: ClientTurnTelemetry | null;
  lang?: string;
  uiLang?: AppLanguage;
  convLang?: AppLanguage;
  onChangeUiLang?: (lang: AppLanguage) => void;
  onChangeConvLang?: (lang: AppLanguage) => void;
  onToggleCanonicalJp?: () => void;
  visionLive?: boolean;
  visionModeLabel?: string;
  onToggleCompanionMode?: () => void;
  isGamePaused?: boolean;
  nowPlaying?: string | null;
  pomodoro?: {
    state: PomodoroState;
    formattedClock: string;
    isActive: boolean;
    togglePause: () => void;
    skip: () => void;
    reset: () => void;
    selectPreset: (presetId: PomodoroPresetId) => void;
  };
  updateInfo?: DesktopUpdateInfo | null;
  onOpenUpdateRelease?: () => void;
  onDismissUpdate?: () => void;
}

const APP_LANG_CODES: AppLanguage[] = ['pt', 'en', 'ja', 'zh'];

const LangSelectControl: React.FC<{
  badge: string;
  value: AppLanguage;
  title: string;
  onChange: (lang: AppLanguage) => void;
  toneClass: string;
  badgeClass: string;
  compact?: boolean;
}> = ({ badge, value, title, onChange, toneClass, badgeClass, compact = false }) => (
  <label
    className={`flex items-center ${compact ? 'justify-between' : ''} gap-1 bg-zinc-900/90 border border-zinc-800 hover:border-amber-500/50 rounded px-1.5 py-1 transition-colors`}
  >
    <span className={`text-[9px] font-mono font-bold uppercase select-none ${badgeClass}`}>
      {compact ? badge : `${badge}:`}
    </span>
    <select
      value={value}
      onChange={(e) => onChange(e.target.value as AppLanguage)}
      title={title}
      aria-label={title}
      className={`bg-transparent text-[11px] font-bold focus:outline-none cursor-pointer ${toneClass}`}
    >
      {APP_LANG_CODES.map((code) => (
        <option key={code} value={code} className="bg-zinc-900 text-zinc-100">
          {code.toUpperCase()}
        </option>
      ))}
    </select>
  </label>
);

export const CallHeader: React.FC<CallHeaderProps> = ({
  viewMode = 'terminal',
  onSwitchViewMode,
  scanlines = false,
  onToggleScanlines,
  onToggleSidebar,
  isCalling,
  aiStatus,
  personaName,
  onNewCall,
  backendHealth,
  backendState,
  onRetryBackend,
  onOpenLegal,
  voiceSettings,
  llmSettings,
  onOpenSettingsWithSection,
  ttfaMs,
  lastTurnTelemetry,
  lang,
  uiLang,
  convLang,
  onChangeUiLang,
  onChangeConvLang,
  onToggleCanonicalJp,
  visionLive = false,
  visionModeLabel,
  onToggleCompanionMode,
  isGamePaused = false,
  nowPlaying = null,
  pomodoro,
  updateInfo,
  onOpenUpdateRelease,
  onDismissUpdate,
}) => {
  const effectiveUiLang = uiLang ? normalizeAppLang(uiLang) : normalizeAppLang(lang);
  const effectiveConvLang = convLang ? normalizeAppLang(convLang) : normalizeAppLang(voiceSettings?.lang || lang);
  const t = getUiText(effectiveUiLang).header;
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [moreMenuOpen, setMoreMenuOpen] = useState(false);
  const [pomoOpen, setPomoOpen] = useState(false);
  const moreMenuRef = useRef<HTMLDivElement | null>(null);
  const pomoRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!moreMenuOpen && !pomoOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (moreMenuOpen && moreMenuRef.current && !moreMenuRef.current.contains(e.target as Node)) {
        setMoreMenuOpen(false);
      }
      if (pomoOpen && pomoRef.current && !pomoRef.current.contains(e.target as Node)) {
        setPomoOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setMoreMenuOpen(false);
        setPomoOpen(false);
      }
    };
    window.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [moreMenuOpen, pomoOpen]);

  useEffect(() => {
    if (!isCalling) {
      setElapsedSeconds(0);
      return;
    }

    const interval = setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);

    return () => clearInterval(interval);
  }, [isCalling]);

  const formatTimer = (totalSeconds: number) => {
    const mins = Math.floor(totalSeconds / 60);
    const secs = totalSeconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  const activeEngineLabel =
    voiceSettings?.engine === 'kokoro'
      ? 'Kokoro 82M'
      : voiceSettings?.engine === 'edge_rvc'
        ? 'Edge + RVC'
        : 'Qwen3 1.7B';

  const isTtsStrict = voiceSettings?.allowTtsFallback === false;
  const isLlmStrict = llmSettings?.allowModelFallback === false;
  const isSttDedicated = voiceSettings?.sttKeyMode === 'separate';
  const enabledConnCount = (llmSettings?.connections || []).filter((c) => c.enabled).length;
  const primaryConnLabel = (llmSettings?.connections || []).find((c) => c.enabled)?.label || null;

  const aiLabel =
    aiStatus.kind === 'online'
      ? aiStatus.model.split('/').pop()?.slice(0, 18) || 'ONLINE'
      : aiStatus.kind === 'pending'
        ? t.pendingBadge
        : aiStatus.kind === 'error'
          ? 'LLM ERR'
          : 'OFFLINE';

  const llmPillTooltip = [
    t.openCortexTitle,
    primaryConnLabel ? `Primary: ${primaryConnLabel}` : null,
    enabledConnCount > 0 ? `Connections: ${enabledConnCount}` : null,
    isLlmStrict ? 'Policy: FIXO (locked)' : 'Policy: CASCATA (failover)',
    aiStatus.kind === 'error' && aiStatus.message ? `Last error: ${aiStatus.message}` : null,
  ]
    .filter(Boolean)
    .join(' • ');

  return (
    <header className="relative z-30 h-14 shrink-0 border-b border-orange-500/30 bg-[#0d0c0e]/95 backdrop-blur-md px-2.5 sm:px-4 flex items-center justify-between gap-2 font-mono select-none min-w-0">
      {/* Left: Sidebar Toggle & OpenAmadeus Clockwork Brand */}
      <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
        {onToggleSidebar && viewMode === 'terminal' && (
          <button
            type="button"
            onClick={onToggleSidebar}
            title={t.sidebarToggleTitle}
            aria-label={t.sidebarToggleTitle}
            className="p-1.5 rounded border border-zinc-800 bg-zinc-900/90 text-orange-400 hover:text-white hover:border-orange-500 transition-colors shrink-0"
          >
            <Menu className="w-4 h-4" />
          </button>
        )}

        <div className="flex flex-col justify-center shrink-0">
          <OpenAmadeusLockup tight className="h-[22px] sm:h-[28px] w-auto shrink-0" title="OpenAmadeus" />
          <span className="hidden min-[1900px]:block text-[8px] text-zinc-400 font-mono leading-none mt-0.5 uppercase tracking-widest truncate max-w-[200px]">
            {isCalling ? `NEURAL WORKBENCH • ${personaName.toUpperCase()} (${formatTimer(elapsedSeconds)})` : 'NEURAL COMPANION ARCHITECTURE'}
          </span>
        </div>
      </div>

      {/* Center: View Mode Switcher */}
      <div className="flex items-center shrink-0">
        {onSwitchViewMode && (
          <div className="flex items-center p-0.5 rounded border border-amber-900/50 bg-[#080706]">
            <button
              type="button"
              onClick={() => onSwitchViewMode('terminal')}
              title={t.viewTerminalTitle}
              aria-label={t.viewTerminalTitle}
              className={`px-2 sm:px-2.5 py-1 rounded-sm text-[11px] font-bold flex items-center gap-1.5 transition-all ${
                viewMode === 'terminal'
                  ? 'bg-orange-500 text-black shadow-[0_0_12px_rgba(249,115,22,0.5)]'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <MessageSquare className="w-3.5 h-3.5" />
              <span className="hidden md:inline">{t.viewTerminal}</span>
            </button>
            <button
              type="button"
              onClick={() => onSwitchViewMode('call')}
              title={t.viewCallTitle}
              aria-label={t.viewCallTitle}
              className={`px-2 sm:px-2.5 py-1 rounded-sm text-[11px] font-bold flex items-center gap-1.5 transition-all ${
                viewMode === 'call'
                  ? 'bg-orange-500 text-black shadow-[0_0_12px_rgba(249,115,22,0.5)]'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <Video className="w-3.5 h-3.5" />
              <span className="hidden md:inline">{t.viewCall}</span>
            </button>
          </div>
        )}
      </div>

      {/* Right: Interactive Subsystem Status Pills & Workbench Controls */}
      <div className="flex items-center gap-1 min-[1900px]:gap-1.5 text-xs shrink-0">
        {isGamePaused && (
          <span
            title="Fullscreen game detected — proactive checks paused & local VRAM freed"
            className="hidden xl:inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-950/70 border border-emerald-500/40 text-emerald-300 text-[10px] font-mono font-bold uppercase tracking-wider"
          >
            <Gamepad2 className="w-3 h-3 shrink-0" />
            <span>VRAM FREE</span>
          </span>
        )}
        {!isGamePaused && nowPlaying && (
          <span
            title={nowPlaying}
            className="hidden min-[1900px]:inline-flex items-center gap-1 px-2 py-1 rounded bg-zinc-900/90 border border-amber-500/35 text-amber-200 text-[10px] font-mono max-w-[130px]"
          >
            <Music className="w-3 h-3 text-orange-400 shrink-0" />
            <span className="truncate">{nowPlaying}</span>
          </span>
        )}
        {pomodoro && (
          <div ref={pomoRef} className="relative">
            <button
              type="button"
              onClick={() => setPomoOpen((prev) => !prev)}
              title="Pomodoro Timer"
              className={`flex items-center gap-1 px-2 py-1 rounded border text-[10px] font-mono font-bold transition-colors ${
                pomodoro.isActive
                  ? pomodoro.state.phase === 'focus'
                    ? 'bg-orange-950/60 border-orange-400/60 text-amber-100'
                    : 'bg-emerald-950/60 border-emerald-400/60 text-emerald-200'
                  : 'bg-zinc-900/90 border-zinc-800 text-zinc-300 hover:border-orange-500/50 hover:text-amber-200'
              }`}
            >
              <Timer className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span>{pomodoro.isActive ? pomodoro.formattedClock : 'POMO'}</span>
            </button>
            {pomoOpen && (
              <div className="absolute right-0 mt-1.5 w-52 rounded-lg bg-[#0d0c0e]/98 border border-amber-500/45 shadow-2xl p-2.5 z-50 space-y-2 text-[11px] font-mono">
                <div className="flex items-center justify-between">
                  <span className="text-amber-200 font-bold uppercase tracking-wider">
                    {pomodoro.state.phase === 'focus'
                      ? 'FOCUS'
                      : pomodoro.state.phase === 'idle'
                        ? 'POMODORO'
                        : 'BREAK'}
                  </span>
                  <span className="text-zinc-400">#{pomodoro.state.completedFocusCycles}</span>
                </div>
                <div className="text-center text-lg font-bold text-amber-100 tracking-widest py-1 bg-black/70 rounded border border-amber-900/40">
                  {pomodoro.formattedClock}
                </div>
                <div className="flex items-center justify-center gap-1.5">
                  <button
                    type="button"
                    onClick={pomodoro.togglePause}
                    className="flex-1 py-1 px-2 rounded border border-orange-500/60 bg-orange-950/50 text-amber-100 hover:text-white inline-flex items-center justify-center gap-1"
                  >
                    {pomodoro.isActive && !pomodoro.state.isPaused ? (
                      <>
                        <Pause className="w-3 h-3" />
                        <span>PAUSE</span>
                      </>
                    ) : (
                      <>
                        <Play className="w-3 h-3" />
                        <span>START</span>
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={pomodoro.skip}
                    title="Next phase"
                    className="p-1.5 rounded border border-zinc-700 bg-zinc-900 text-zinc-300 hover:text-white"
                  >
                    <SkipForward className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={pomodoro.reset}
                    title="Reset"
                    className="p-1.5 rounded border border-zinc-700 bg-zinc-900 text-zinc-300 hover:text-white"
                  >
                    <RotateCcw className="w-3 h-3" />
                  </button>
                </div>
                <div className="flex items-center justify-between gap-1 pt-1 border-t border-zinc-800">
                  {(['25/5', '50/10'] as PomodoroPresetId[]).map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => pomodoro.selectPreset(preset)}
                      className={`flex-1 py-0.5 rounded border text-[10px] ${
                        pomodoro.state.presetId === preset
                          ? 'border-orange-400 bg-orange-950/40 text-amber-100'
                          : 'border-zinc-800 bg-black/60 text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {preset}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
        {/* LLM Subsystem Pill */}
        <button
          type="button"
          onClick={() => onOpenSettingsWithSection?.('cortex')}
          title={llmPillTooltip}
          className={`hidden lg:flex items-center gap-1.5 px-2 py-1 rounded border transition-colors max-w-[155px] 2xl:max-w-[170px] ${
            aiStatus.kind === 'error'
              ? 'bg-rose-950/50 border-rose-500/50 hover:border-rose-400'
              : 'bg-zinc-900/90 border-zinc-800 hover:border-orange-500/50'
          }`}
        >
          <Cpu className={`w-3.5 h-3.5 shrink-0 ${aiStatus.kind === 'error' ? 'text-rose-400' : 'text-orange-400'}`} />
          <span className={`text-[11px] font-medium truncate ${aiStatus.kind === 'error' ? 'text-rose-200' : 'text-zinc-200'}`}>
            {aiLabel}
          </span>
          <span
            className={`text-[9px] px-1.5 py-0.2 rounded border uppercase shrink-0 ${
              isLlmStrict
                ? 'bg-orange-500/20 text-orange-300 border-orange-500/40'
                : 'bg-zinc-800 text-zinc-400 border-zinc-700'
            }`}
          >
            {isLlmStrict ? t.llmPolicyStrict : t.llmPolicyCascade}
          </span>
        </button>

        {/* TTS Subsystem Pill */}
        <div className="hidden 2xl:flex items-center gap-1 px-2 py-1 rounded bg-zinc-900/90 border border-zinc-800 hover:border-orange-500/50 transition-colors">
          <button
            type="button"
            onClick={() => onOpenSettingsWithSection?.('voice')}
            title={t.openAudioTitle}
            className="flex items-center gap-1.5"
          >
            <Volume2 className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            <span className="text-[11px] text-zinc-200 font-medium whitespace-nowrap">{activeEngineLabel}</span>
            <span
              className={`hidden min-[1900px]:inline text-[9px] px-1.5 py-0.2 rounded border uppercase ${
                isTtsStrict
                  ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                  : 'bg-zinc-800 text-zinc-400 border-zinc-700'
              }`}
            >
              {isTtsStrict ? 'Estrito' : 'Cascata'}
            </span>
          </button>
          {ttfaMs != null && (() => {
            const b = lastTurnTelemetry?.backend;
            const a = lastTurnTelemetry?.audio;
            const tone =
              ttfaMs < 1200
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                : ttfaMs <= 2500
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                  : 'border-rose-500/40 bg-rose-500/15 text-rose-300';
            const parts = [
              `${t.ttfaTitle}: ${ttfaMs}ms`,
              lastTurnTelemetry?.sttMs != null ? `STT ${lastTurnTelemetry.sttMs}ms` : null,
              b?.rag_ms != null ? `RAG ${b.rag_ms}ms` : null,
              b?.model_discovery_ms != null && b.model_discovery_ms > 0 ? `Discovery ${b.model_discovery_ms}ms` : null,
              b?.llm_first_sentence_ms != null ? `LLM 1ª ${b.llm_first_sentence_ms}ms` : null,
              a?.ttsTtfbMs != null ? `TTS ${a.ttsTtfbMs}ms` : null,
              a?.underruns ? `Underruns ${a.underruns}` : null,
            ].filter(Boolean);
            return (
              <button
                type="button"
                onClick={() => onOpenSettingsWithSection?.('system')}
                title={parts.join(' • ')}
                aria-label={`${t.ttfaTitle}: ${ttfaMs}ms`}
                className={`text-[9px] px-1.5 py-0.2 rounded border inline-flex items-center gap-1 hover:brightness-125 ${tone}`}
              >
                <Activity className="w-2.5 h-2.5" />
                {ttfaMs}ms
              </button>
            );
          })()}
        </div>

        {/* Vision Subsystem Pill */}
        <button
          type="button"
          onClick={() => onOpenSettingsWithSection?.('vision')}
          title={getUiText(effectiveUiLang).vision.headerPillTitle}
          className={`hidden xl:flex items-center gap-1.5 px-2 py-1 rounded border transition-colors ${
            visionLive
              ? 'bg-sky-950/60 border-sky-400/60 text-sky-200 shadow-[0_0_10px_rgba(56,189,248,0.25)]'
              : 'bg-zinc-900/90 border-zinc-800 hover:border-orange-500/50 text-zinc-200'
          }`}
        >
          <Eye className={`w-3.5 h-3.5 ${visionLive ? 'text-sky-400 animate-pulse' : 'text-amber-400'}`} />
          <span className="text-[11px] font-medium">Vision</span>
          <span
            className={`text-[9px] px-1.5 py-0.2 rounded border uppercase ${
              visionLive
                ? 'bg-sky-500/20 text-sky-300 border-sky-500/40'
                : 'bg-zinc-800 text-zinc-400 border-zinc-700'
            }`}
          >
            {visionLive ? 'LIVE' : visionModeLabel || 'AUTO'}
          </span>
        </button>

        {/* Whisper STT Subsystem Pill */}
        <button
          type="button"
          onClick={() => onOpenSettingsWithSection?.('whisper')}
          title="Configurar Whisper STT, Chave Dedicada e VAD"
          className="hidden min-[1900px]:flex items-center gap-1.5 px-2 py-1 rounded bg-zinc-900/90 border border-zinc-800 hover:border-orange-500/50 transition-colors"
        >
          <Mic className="w-3.5 h-3.5 text-emerald-400" />
          <span className="text-[11px] text-zinc-200 font-medium">Whisper</span>
          <span
            className={`text-[9px] px-1.5 py-0.2 rounded border uppercase ${
              isSttDedicated
                ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                : 'bg-zinc-800 text-zinc-400 border-zinc-700'
            }`}
          >
            {isSttDedicated ? t.sttDedicated : t.sttUnified}
          </span>
        </button>

        {/* sqlite-vec + SQLite WAL indicator / Backend Starting or Offline pill */}
        {(() => {
          const effectiveBackendState: BackendConnectionState =
            backendState ?? (backendHealth ? 'online' : 'offline');
          if (effectiveBackendState === 'online' && backendHealth) {
            return (
              <span
                title={`${t.ragStorageTitle}: sqlite-vec (${backendHealth.vectorCount ?? backendHealth.chromaCount} vetores) / SQLite (${backendHealth.totalSessions})`}
                className="hidden 2xl:flex items-center gap-1 px-2 py-1 rounded border border-sky-500/30 bg-zinc-900/90 text-[10px] text-sky-400"
              >
                <Database className="w-3 h-3" />
                <span>RAG</span>
              </span>
            );
          }
          if (effectiveBackendState === 'starting') {
            return (
              <span
                role="status"
                aria-live="polite"
                title={t.backendStartingTitle}
                aria-label={t.backendStartingTitle}
                className="flex items-center gap-1.5 px-2 py-1 rounded border border-amber-500/45 bg-amber-950/45 text-[10px] font-bold text-amber-300"
              >
                <span className="w-2 h-2 rounded-full bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.75)] motion-safe:animate-pulse shrink-0" />
                <span className="hidden sm:inline">{t.backendStartingBadge}</span>
              </span>
            );
          }
          return (
            <button
              type="button"
              onClick={onRetryBackend}
              title={t.backendOfflineRetryTitle}
              aria-label={t.backendOfflineRetryTitle}
              className="flex items-center gap-1.5 px-2 py-1 rounded border border-rose-500/50 bg-rose-950/60 hover:bg-rose-900/70 text-[10px] font-bold text-rose-300 transition-colors"
            >
              <RefreshCw className="w-3 h-3 shrink-0" />
              <span className="hidden sm:inline">{t.backendOfflineBadge}</span>
            </button>
          );
        })()}

        {/* Dual Language selectors: UI & Conversation (inline >= lg, inside overflow menu < lg) */}
        {onChangeUiLang && (
          <div className="hidden lg:block">
            <LangSelectControl
              badge={t.badgeUi || 'UI'}
              value={effectiveUiLang}
              title={t.uiLangSelectorTitle}
              onChange={onChangeUiLang}
              toneClass="text-amber-200"
              badgeClass="text-zinc-400"
            />
          </div>
        )}

        {onChangeConvLang && (
          <div className="hidden lg:block">
            <LangSelectControl
              badge={t.badgeTalk || 'FALA'}
              value={effectiveConvLang}
              title={t.convLangSelectorTitle}
              onChange={onChangeConvLang}
              toneClass="text-orange-300"
              badgeClass="text-orange-400"
            />
          </div>
        )}

        {onToggleCanonicalJp && effectiveConvLang !== 'ja' && (
          <button
            type="button"
            onClick={onToggleCanonicalJp}
            title={t.jpVoiceToggleTitle}
            aria-pressed={Boolean(voiceSettings?.canonicalJpVoice)}
            className={`hidden xl:inline-flex px-2 py-1 rounded text-[11px] font-bold border transition-all ${
              voiceSettings?.canonicalJpVoice
                ? 'bg-[#201509] border-orange-500 text-orange-400'
                : 'bg-zinc-900/90 border-zinc-800 text-zinc-400 hover:text-orange-400'
            }`}
          >
            <span>JP</span>
          </button>
        )}

        {/* CRT Scanlines Toggle */}
        {onToggleScanlines && (
          <button
            onClick={onToggleScanlines}
            title={t.scanlinesTitle}
            aria-label={t.scanlinesTitle}
            className={`hidden xl:flex items-center gap-1 px-2 py-1 rounded transition-all text-[11px] font-bold ${
              scanlines
                ? 'bg-[#201509] border border-orange-500 text-orange-400 shadow-[0_0_10px_rgba(249,115,22,0.3)]'
                : 'bg-zinc-900/90 border border-zinc-800 text-zinc-400 hover:text-orange-400 hover:border-orange-500/50'
            }`}
          >
            <Tv className="w-3.5 h-3.5" />
          </button>
        )}

        {/* Floating Companion Mode (Electron Desktop only) */}
        {onToggleCompanionMode && (
          <button
            type="button"
            onClick={onToggleCompanionMode}
            title={t.companionToggleTitle}
            aria-label={t.companionToggleTitle}
            className="hidden xl:flex items-center gap-1 px-2 py-1 rounded bg-zinc-900/90 border border-zinc-800 text-zinc-300 hover:text-orange-400 hover:border-orange-500/50 transition-colors text-[11px] font-bold"
          >
            <PictureInPicture2 className="w-3.5 h-3.5 text-orange-400" />
          </button>
        )}

        {/* Discreet GitHub Releases Update Pill (Electron Desktop only) */}
        {updateInfo?.available && updateInfo.latestVersion && onOpenUpdateRelease && (
          <div className="flex items-center rounded bg-amber-950/80 border border-amber-500/60 text-amber-200 text-[11px] font-bold shadow-[0_0_8px_rgba(245,158,11,0.2)]">
            <button
              type="button"
              onClick={onOpenUpdateRelease}
              title={t.updateAvailableTitle.replace('{version}', updateInfo.latestVersion)}
              className="flex items-center gap-1 px-1.5 sm:px-2 py-1 hover:text-white transition-colors"
            >
              <ArrowUpCircle className="w-3.5 h-3.5 text-amber-400" />
              <span className="hidden sm:inline">v{updateInfo.latestVersion}</span>
            </button>
            {onDismissUpdate && (
              <button
                type="button"
                onClick={onDismissUpdate}
                title={t.updateDismissTitle}
                aria-label={t.updateDismissTitle}
                className="pr-1.5 pl-0.5 py-1 text-amber-400/70 hover:text-white transition-colors"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        )}

        {/* Legal Notice */}
        {onOpenLegal && (
          <button
            onClick={onOpenLegal}
            title={t.legalTitle}
            aria-label={t.legalTitle}
            className="hidden xl:flex items-center gap-1 px-2 py-1 rounded bg-zinc-900/90 border border-zinc-800 text-zinc-400 hover:text-orange-400 hover:border-orange-500/50 transition-colors text-[11px] font-bold"
          >
            <Scale className="w-3.5 h-3.5 text-orange-400" />
          </button>
        )}

        {/* New Session / Reset Call */}
        {onNewCall && viewMode === 'call' && (
          <button
            onClick={onNewCall}
            title={t.newSessionTitle}
            aria-label={t.newSessionTitle}
            className="hidden xl:flex items-center gap-1 px-2 py-1 rounded border border-zinc-800 bg-zinc-900/90 text-zinc-400 hover:text-orange-400 hover:border-orange-500/50 transition-colors text-[10px] font-bold"
          >
            <RefreshCw className="w-3 h-3 text-orange-400" />
          </button>
        )}

        {/* Responsive Overflow Controls Menu (< 1900px) */}
        <div ref={moreMenuRef} className="relative min-[1900px]:hidden">
          <button
            type="button"
            onClick={() => setMoreMenuOpen((prev) => !prev)}
            title={t.moreControlsTitle}
            aria-label={t.moreControlsTitle}
            aria-expanded={moreMenuOpen}
            aria-haspopup="true"
            className={`p-1.5 rounded border transition-colors ${
              moreMenuOpen
                ? 'bg-[#201509] border-orange-500 text-orange-300'
                : 'bg-zinc-900/90 border-zinc-800 text-zinc-300 hover:text-orange-400 hover:border-orange-500/50'
            }`}
          >
            <MoreHorizontal className="w-4 h-4" />
          </button>

          {moreMenuOpen && (
            <div
              aria-label={t.moreControlsTitle}
              className="absolute right-0 top-full mt-2 w-72 max-w-[calc(100vw-1rem)] p-3 rounded border border-orange-500/50 bg-[#0d0c0e]/98 backdrop-blur-md shadow-[0_12px_36px_rgba(0,0,0,0.95)] space-y-2.5 z-50"
            >
              {/* Compact Subsystem Links */}
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    setMoreMenuOpen(false);
                    onOpenSettingsWithSection?.('cortex');
                  }}
                  className="flex items-center gap-1.5 px-2 py-1.5 rounded bg-zinc-900/90 border border-zinc-800 hover:border-orange-500/50 text-left min-w-0"
                >
                  <Cpu className={`w-3.5 h-3.5 shrink-0 ${aiStatus.kind === 'error' ? 'text-rose-400' : 'text-orange-400'}`} />
                  <span className="text-[10px] text-zinc-200 truncate">{aiLabel}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMoreMenuOpen(false);
                    onOpenSettingsWithSection?.('voice');
                  }}
                  className="flex items-center gap-1.5 px-2 py-1.5 rounded bg-zinc-900/90 border border-zinc-800 hover:border-orange-500/50 text-left min-w-0"
                >
                  <Volume2 className="w-3.5 h-3.5 shrink-0 text-amber-400" />
                  <span className="text-[10px] text-zinc-200 truncate">
                    {activeEngineLabel}{ttfaMs != null ? ` · ${ttfaMs}ms` : ''}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMoreMenuOpen(false);
                    onOpenSettingsWithSection?.('vision');
                  }}
                  className="flex items-center gap-1.5 px-2 py-1.5 rounded bg-zinc-900/90 border border-zinc-800 hover:border-orange-500/50 text-left min-w-0"
                >
                  <Eye className={`w-3.5 h-3.5 shrink-0 ${visionLive ? 'text-sky-400' : 'text-amber-400'}`} />
                  <span className="text-[10px] text-zinc-200 truncate">
                    Vision · {visionLive ? 'LIVE' : visionModeLabel || 'AUTO'}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMoreMenuOpen(false);
                    onOpenSettingsWithSection?.('whisper');
                  }}
                  className="flex items-center gap-1.5 px-2 py-1.5 rounded bg-zinc-900/90 border border-zinc-800 hover:border-orange-500/50 text-left min-w-0"
                >
                  <Mic className="w-3.5 h-3.5 shrink-0 text-emerald-400" />
                  <span className="text-[10px] text-zinc-200 truncate">
                    {isSttDedicated ? t.sttDedicated : t.sttUnified}
                  </span>
                </button>
              </div>

              {/* Status Indicators (shown in menu when hidden inline) */}
              {(() => {
                const isBackendOnline =
                  (backendState ?? (backendHealth ? 'online' : 'offline')) === 'online' && Boolean(backendHealth);
                const showNowPlayingInMenu = !isGamePaused && Boolean(nowPlaying);
                if (!isGamePaused && !showNowPlayingInMenu && !isBackendOnline) return null;
                const rowVisibility = showNowPlayingInMenu
                  ? ''
                  : isGamePaused && !isBackendOnline
                    ? 'xl:hidden'
                    : '2xl:hidden';
                return (
                  <div className={`${rowVisibility} flex flex-wrap items-center gap-1.5 pt-2 border-t border-amber-900/35`}>
                    {isGamePaused && (
                      <span className="xl:hidden inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-950/70 border border-emerald-500/40 text-emerald-300 text-[10px] font-mono font-bold uppercase tracking-wider">
                        <Gamepad2 className="w-3 h-3 shrink-0" />
                        <span>VRAM FREE</span>
                      </span>
                    )}
                    {isBackendOnline && backendHealth && (
                      <span
                        title={`${t.ragStorageTitle}: sqlite-vec (${backendHealth.vectorCount ?? backendHealth.chromaCount} vetores) / SQLite (${backendHealth.totalSessions})`}
                        className="2xl:hidden inline-flex items-center gap-1 px-2 py-1 rounded border border-sky-500/30 bg-zinc-900/90 text-[10px] text-sky-400"
                      >
                        <Database className="w-3 h-3 shrink-0" />
                        <span>RAG ({backendHealth.vectorCount ?? backendHealth.chromaCount})</span>
                      </span>
                    )}
                    {showNowPlayingInMenu && nowPlaying && (
                      <span
                        title={nowPlaying}
                        className="min-[1900px]:hidden inline-flex items-center gap-1.5 px-2 py-1 rounded bg-zinc-900/90 border border-amber-500/35 text-amber-200 text-[10px] font-mono max-w-full min-w-0"
                      >
                        <Music className="w-3 h-3 text-orange-400 shrink-0" />
                        <span className="truncate">{nowPlaying}</span>
                      </span>
                    )}
                  </div>
                );
              })()}

              {/* Languages (shown inside menu < lg) */}
              {(onChangeUiLang || onChangeConvLang) && (
                <div className="lg:hidden grid grid-cols-2 gap-1.5 pt-2 border-t border-amber-900/35">
                  {onChangeUiLang && (
                    <LangSelectControl
                      badge={t.badgeUi || 'UI'}
                      value={effectiveUiLang}
                      title={t.uiLangSelectorTitle}
                      onChange={onChangeUiLang}
                      toneClass="text-amber-200"
                      badgeClass="text-zinc-400"
                      compact
                    />
                  )}
                  {onChangeConvLang && (
                    <LangSelectControl
                      badge={t.badgeTalk || 'FALA'}
                      value={effectiveConvLang}
                      title={t.convLangSelectorTitle}
                      onChange={onChangeConvLang}
                      toneClass="text-orange-300"
                      badgeClass="text-orange-400"
                      compact
                    />
                  )}
                </div>
              )}

              {/* Quick Toggles & Actions */}
              <div className="flex flex-wrap gap-1.5 pt-2 border-t border-amber-900/35">
                {onToggleCanonicalJp && effectiveConvLang !== 'ja' && (
                  <button
                    type="button"
                    onClick={onToggleCanonicalJp}
                    aria-pressed={Boolean(voiceSettings?.canonicalJpVoice)}
                    className={`px-2 py-1 rounded text-[10px] font-bold border transition-all ${
                      voiceSettings?.canonicalJpVoice
                        ? 'bg-[#201509] border-orange-500 text-orange-400'
                        : 'bg-zinc-900/90 border-zinc-800 text-zinc-400 hover:text-orange-400'
                    }`}
                  >
                    {t.jpVoiceBadge}
                  </button>
                )}
                {onToggleScanlines && (
                  <button
                    type="button"
                    onClick={onToggleScanlines}
                    className={`flex items-center gap-1 px-2 py-1 rounded text-[10px] font-bold border transition-all ${
                      scanlines
                        ? 'bg-[#201509] border-orange-500 text-orange-400'
                        : 'bg-zinc-900/90 border-zinc-800 text-zinc-400 hover:text-orange-400'
                    }`}
                  >
                    <Tv className="w-3 h-3" />
                    <span>CRT</span>
                  </button>
                )}
                {onToggleCompanionMode && (
                  <button
                    type="button"
                    onClick={() => {
                      setMoreMenuOpen(false);
                      onToggleCompanionMode();
                    }}
                    className="flex items-center gap-1 px-2 py-1 rounded border border-zinc-800 bg-zinc-900/90 text-zinc-300 hover:text-orange-400 text-[10px] font-bold"
                  >
                    <PictureInPicture2 className="w-3 h-3 text-orange-400" />
                    <span>{t.companionToggleBadge}</span>
                  </button>
                )}
                {onOpenLegal && (
                  <button
                    type="button"
                    onClick={() => {
                      setMoreMenuOpen(false);
                      onOpenLegal();
                    }}
                    className="flex items-center gap-1 px-2 py-1 rounded border border-zinc-800 bg-zinc-900/90 text-zinc-300 hover:text-orange-400 text-[10px] font-bold"
                  >
                    <Scale className="w-3 h-3 text-orange-400" />
                    <span>LEGAL</span>
                  </button>
                )}
                {onNewCall && viewMode === 'call' && (
                  <button
                    type="button"
                    onClick={() => {
                      setMoreMenuOpen(false);
                      onNewCall();
                    }}
                    className="flex items-center gap-1 px-2 py-1 rounded border border-zinc-800 bg-zinc-900/90 text-zinc-300 hover:text-orange-400 text-[10px] font-bold"
                  >
                    <RefreshCw className="w-3 h-3 text-orange-400" />
                    <span>REINICIAR</span>
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Direct Setup Menu Capsule Button */}
        {onOpenSettingsWithSection && (
          <button
            type="button"
            onClick={() => onOpenSettingsWithSection('cortex')}
            title={t.openSetupTitle}
            className="copper-capsule px-2 sm:px-3 py-1 flex items-center gap-1 sm:gap-1.5 text-[10px] sm:text-[11px] font-bold text-amber-200 shrink-0"
          >
            <Sliders className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <span>SETUP</span>
          </button>
        )}
      </div>
    </header>
  );
};
