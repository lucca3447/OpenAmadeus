import React, { useEffect, useRef, useState } from 'react';
import {
  Monitor,
  Camera,
  Pause,
  Play,
  X,
  ChevronDown,
  ChevronUp,
  ShieldCheck,
  Sparkles,
  Eye,
  EyeOff,
  AlertTriangle,
} from 'lucide-react';
import type { VisionEngineMode, VisionCloudProvider, VisionProactiveMode } from '../../services/vision/types';
import type { ProactiveCoPilotStatus } from '../../hooks/useVisionCoPilot';
import { getUiText } from '../../i18n';

interface VisionPipOverlayProps {
  screenStream: MediaStream | null;
  cameraStream: MediaStream | null;
  isPaused: boolean;
  onTogglePause: () => void;
  onStopScreen: () => void;
  onStopCamera: () => void;
  engineMode: VisionEngineMode;
  effectiveCloudProvider: VisionCloudProvider | null;
  lastFrameSentAt: number | null;
  proactiveMode?: VisionProactiveMode;
  proactiveStatus?: ProactiveCoPilotStatus;
  proactivePausedReason?: string | null;
  onCycleProactiveMode?: () => void;
  onReactNow?: () => void;
  lookNowArmed?: boolean;
  onLookNow?: () => void;
  lang?: string;
}

const MiniVideoFeed: React.FC<{ stream: MediaStream; label: string; isCamera?: boolean }> = ({
  stream,
  label,
  isCamera = false,
}) => {
  const ref = useRef<HTMLVideoElement | null>(null);
  useEffect(() => {
    if (ref.current) {
      ref.current.srcObject = stream;
      void ref.current.play().catch(() => {});
    }
  }, [stream]);

  return (
    <div className="relative rounded overflow-hidden border border-amber-900/50 bg-black aspect-video w-full">
      <video
        ref={ref}
        muted
        playsInline
        autoPlay
        className={`w-full h-full object-cover ${isCamera ? 'scale-x-[-1]' : ''}`}
      />
      <span className="absolute bottom-1 left-1 px-1.5 py-0.5 rounded bg-black/75 text-[9px] font-mono text-amber-200 uppercase">
        {label}
      </span>
    </div>
  );
};

export const VisionPipOverlay: React.FC<VisionPipOverlayProps> = ({
  screenStream,
  cameraStream,
  isPaused,
  onTogglePause,
  onStopScreen,
  onStopCamera,
  engineMode,
  effectiveCloudProvider,
  lastFrameSentAt,
  proactiveMode = 'off',
  proactiveStatus,
  proactivePausedReason,
  onCycleProactiveMode,
  onReactNow,
  lookNowArmed = false,
  onLookNow,
  lang,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [flash, setFlash] = useState(false);

  useEffect(() => {
    if (!lastFrameSentAt) return;
    setFlash(true);
    const id = window.setTimeout(() => setFlash(false), 650);
    return () => window.clearTimeout(id);
  }, [lastFrameSentAt]);

  if (!screenStream && !cameraStream) return null;

  const t = getUiText(lang).vision;
  const isLocal = engineMode === 'local';
  const routeBadge = isLocal
    ? t.routeLocalBadge
    : effectiveCloudProvider
      ? `CLOUD: ${effectiveCloudProvider.toUpperCase()}`
      : 'OFFLINE';

  return (
    <div
      className={`fixed bottom-28 sm:bottom-24 right-2.5 sm:right-4 z-40 w-44 sm:w-56 max-w-[calc(100vw-1.25rem)] rounded-lg border bg-[#0d0c0e]/95 backdrop-blur-md shadow-[0_8px_28px_rgba(0,0,0,0.85)] font-mono transition-all select-none ${
        flash ? 'border-orange-400 shadow-[0_0_18px_rgba(249,115,22,0.55)]' : 'border-amber-900/60'
      }`}
    >
      <div className="flex items-center justify-between px-2.5 py-1.5 border-b border-amber-900/40 bg-black/60">
        <div className="flex items-center gap-1.5 min-w-0">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              isPaused ? 'bg-zinc-500' : 'bg-rose-500 animate-pulse shadow-[0_0_8px_#f43f5e]'
            }`}
          />
          <span className="text-[10px] font-bold text-amber-100 truncate">
            {isPaused ? t.pausedBadge : t.liveBadge}
          </span>
          <span
            className={`text-[9px] px-1 py-0.5 rounded border truncate ${
              isLocal
                ? 'border-emerald-500/50 bg-emerald-950/50 text-emerald-300'
                : 'border-amber-500/40 bg-amber-950/40 text-amber-300'
            }`}
          >
            {routeBadge}
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onTogglePause}
            title={isPaused ? t.resumeTitle : t.pauseTitle}
            aria-label={isPaused ? t.resumeTitle : t.pauseTitle}
            className="p-1 rounded text-zinc-300 hover:text-orange-400 hover:bg-zinc-800/80"
          >
            {isPaused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
          </button>
          <button
            type="button"
            onClick={() => setCollapsed((prev) => !prev)}
            title={collapsed ? t.expandPipTitle : t.collapsePipTitle}
            aria-label={collapsed ? t.expandPipTitle : t.collapsePipTitle}
            className="p-1 rounded text-zinc-400 hover:text-amber-200 hover:bg-zinc-800/80"
          >
            {collapsed ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="p-2 space-y-2">
          {screenStream && (
            <div className="relative group">
              <MiniVideoFeed stream={screenStream} label={t.screenShort} />
              <button
                type="button"
                onClick={onStopScreen}
                title={t.stopScreenTitle}
                aria-label={t.stopScreenTitle}
                className="absolute top-1 right-1 p-1 rounded-full bg-black/80 border border-rose-500/50 text-rose-300 hover:text-white"
              >
                <X className="w-2.5 h-2.5" />
              </button>
            </div>
          )}
          {cameraStream && (
            <div className="relative group">
              <MiniVideoFeed stream={cameraStream} label={t.cameraShort} isCamera />
              <button
                type="button"
                onClick={onStopCamera}
                title={t.stopCameraTitle}
                aria-label={t.stopCameraTitle}
                className="absolute top-1 right-1 p-1 rounded-full bg-black/80 border border-rose-500/50 text-rose-300 hover:text-white"
              >
                <X className="w-2.5 h-2.5" />
              </button>
            </div>
          )}
          {proactivePausedReason && (
            <div
              className={`flex items-center gap-1 px-1.5 py-1 rounded border text-[9px] font-sans ${
                proactiveStatus?.state === 'error'
                  ? 'bg-rose-950/60 border-rose-500/40 text-rose-200'
                  : 'bg-emerald-950/60 border-emerald-500/40 text-emerald-300'
              }`}
            >
              {proactiveStatus?.state === 'error' ? (
                <AlertTriangle className="w-3 h-3 shrink-0" />
              ) : (
                <ShieldCheck className="w-3 h-3 shrink-0" />
              )}
              <span className="truncate" title={proactivePausedReason}>
                {proactivePausedReason}
              </span>
            </div>
          )}
          <div className="flex items-center justify-between gap-1 pt-0.5">
            {onCycleProactiveMode && (
              <button
                type="button"
                onClick={onCycleProactiveMode}
                title={t.coPilotToggleTitle}
                className={`flex items-center gap-1 px-1.5 py-1 rounded border text-[9px] font-mono transition-colors min-w-0 ${
                  proactiveMode === 'off'
                    ? 'border-zinc-700 bg-black/50 text-zinc-400 hover:border-amber-600/70 hover:text-amber-200'
                    : proactiveStatus?.state === 'checking'
                      ? 'border-orange-400 bg-orange-950/50 text-orange-200 animate-pulse'
                      : 'border-emerald-500/50 bg-emerald-950/40 text-emerald-200 hover:border-emerald-400'
                }`}
              >
                {proactiveMode === 'off' ? (
                  <EyeOff className="w-2.5 h-2.5 shrink-0" />
                ) : (
                  <Eye className="w-2.5 h-2.5 shrink-0" />
                )}
                <span className="truncate">
                  {proactiveMode === 'off'
                    ? t.coPilotOffBadge
                    : proactiveStatus?.state === 'checking'
                      ? t.coPilotCheckingBadge
                      : `${t.coPilotWatchingBadge} (${proactiveMode === 'voice' ? 'VOZ' : 'TXT'})`}
                </span>
              </button>
            )}
            {onLookNow && !isPaused && (
              <button
                type="button"
                onClick={onLookNow}
                title={t.lookNowTitle}
                aria-pressed={lookNowArmed}
                className={`flex items-center gap-1 px-1.5 py-1 rounded border text-[9px] font-mono shrink-0 transition-colors ${
                  lookNowArmed
                    ? 'border-sky-400 bg-sky-950/60 text-sky-200 shadow-[0_0_8px_rgba(56,189,248,0.35)]'
                    : 'border-zinc-700 bg-black/50 text-zinc-300 hover:border-sky-500/70 hover:text-sky-200'
                }`}
              >
                <Eye className="w-2.5 h-2.5 shrink-0" />
                <span>{t.lookNowBtn}</span>
              </button>
            )}
            {onReactNow && !isPaused && (
              <button
                type="button"
                onClick={onReactNow}
                disabled={proactiveStatus?.state === 'checking'}
                title={t.coPilotReactNowTitle}
                className="flex items-center gap-1 px-1.5 py-1 rounded border border-orange-500/50 bg-orange-950/35 hover:bg-orange-900/50 text-amber-200 text-[9px] font-mono shrink-0 disabled:opacity-50"
              >
                <Sparkles className="w-2.5 h-2.5 text-orange-400" />
                <span>{t.coPilotReactNowBtn}</span>
              </button>
            )}
          </div>
          <div className="flex items-center justify-between text-[9px] text-zinc-400 pt-0.5">
            <span className="flex items-center gap-1">
              {screenStream && <Monitor className="w-2.5 h-2.5 text-sky-400" />}
              {cameraStream && <Camera className="w-2.5 h-2.5 text-orange-400" />}
              <span>{isPaused ? t.zeroTokensPaused : t.altSHint}</span>
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
