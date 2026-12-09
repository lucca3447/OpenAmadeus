import React from 'react';
import { Eye, EyeOff, PictureInPicture2 } from 'lucide-react';
import { AffectState, CameraFraming, Emotion, CharacterPose } from '../types/amadeus';
import { isDesktopApp, setFloatingMascotMode } from '../services/desktopBridge';
import { AmadeusSpriteView } from './AmadeusSpriteView';
import { AudioOscilloscope } from './AudioOscilloscope';
import { EMOTION_LABELS, getUiText, normalizeAppLang } from '../i18n';

interface CompanionPanelProps {
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
  cameraMode?: 'auto' | CameraFraming;
  onChangeCameraMode?: (mode: 'auto' | CameraFraming) => void;
  isSpeaking: boolean;
  isListening: boolean;
  isProcessing?: boolean;
  memoryPulse?: number;
  scanlines?: boolean;
  personaName: string;
  affectState?: AffectState | null;
  showEmotionHud?: boolean;
  onToggleEmotionHud?: () => void;
  onOpenSpritesSetup?: () => void;
  spriteRevision?: number;
  lang?: string;
}

export const CompanionPanel: React.FC<CompanionPanelProps> = ({
  emotion,
  pose = 'default',
  camera,
  cameraMode,
  onChangeCameraMode,
  isSpeaking,
  isListening,
  isProcessing = false,
  memoryPulse = 0,
  scanlines = false,
  personaName,
  affectState,
  showEmotionHud = true,
  onToggleEmotionHud,
  onOpenSpritesSetup,
  spriteRevision = 1,
  lang,
}) => {
  const t = getUiText(lang).companion;
  const fmtAxis = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
  return (
    <div className="hidden lg:flex w-80 xl:w-96 border-l border-orange-500/30 chalkboard-grid bg-[#0a090b]/95 flex-col items-center justify-between p-4 relative shrink-0 select-none font-mono">
      {/* Subtle Top Radial Spotlight */}
      <div className="absolute inset-x-0 top-0 h-40 bg-[radial-gradient(ellipse_at_50%_0%,rgba(249,115,22,0.12),transparent_70%)] pointer-events-none" />

      {/* Top Header Plate + Horizontal Power Bus */}
      <div className="relative z-10 w-full space-y-1.5">
        <div className="w-full flex items-center justify-between">
          <div className="copper-capsule px-3.5 py-1 flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-orange-400 shadow-[0_0_8px_#fb923c] animate-pulse" />
            <span className="engraved-serif text-amber-100 font-bold text-xs tracking-widest">
              {personaName.toUpperCase()}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            {isDesktopApp() && (
              <button
                type="button"
                onClick={() => void setFloatingMascotMode(true)}
                title="Destacar como Mascote Flutuante (Ctrl+Shift+M)"
                className="inline-flex items-center gap-1 px-2 py-0.5 bg-orange-500/15 border border-orange-400/60 text-amber-100 hover:bg-orange-500 hover:text-black text-[10px] font-bold tracking-wider transition-colors"
              >
                <PictureInPicture2 className="w-3 h-3" />
                <span>MASCOTE</span>
              </button>
            )}
            <span className="text-[10px] px-2.5 py-0.5 bg-black/80 border border-amber-900/60 text-orange-400 font-bold tracking-wider">
              {t.liveLinkBadge}
            </span>
          </div>
        </div>
        <div className="bus-line-horizontal w-full" />
      </div>

      {/* Center Precision Optical Stage Frame (Centered Sprite + Top Position Controls) */}
      <div className="relative flex-1 w-full flex items-center justify-center overflow-hidden my-3 border border-amber-900/55 bg-gradient-to-b from-[#120e0b]/90 via-[#080706]/95 to-[#050403] shadow-[inset_0_0_45px_rgba(0,0,0,0.95)]">
        <AmadeusSpriteView
          emotion={emotion}
          pose={pose}
          onOpenSpritesSetup={onOpenSpritesSetup}
          spriteRevision={spriteRevision}
          camera={camera}
          cameraMode={cameraMode}
          onChangeCameraMode={onChangeCameraMode}
          isSpeaking={isSpeaking}
          isListening={isListening}
          isProcessing={isProcessing}
          memoryPulse={memoryPulse}
          scanlines={scanlines}
          lang={lang}
          className="w-full h-full"
        />
      </div>

      {/* Bottom Acoustic Oscilloscope & Engraved Telemetry Readout */}
      <div className="relative z-10 w-full space-y-2.5">
        <AudioOscilloscope
          isActive={isSpeaking}
          isListening={isListening}
          lang={lang}
          className="h-14 w-full"
        />

        {showEmotionHud ? (
          <div className="widescreen-steel-deck px-3 py-2 space-y-1">
            <div className="flex items-center text-[11px]">
              <span className="engraved-serif text-[10px] text-zinc-300 font-bold tracking-wider">
                {t.stateLabel}
              </span>
              <div className="dotted-leader" />
              <span className="text-orange-400 font-bold uppercase tracking-wider text-[11px]">
                {EMOTION_LABELS[normalizeAppLang(lang)][emotion] || emotion}
              </span>
              {onToggleEmotionHud && (
                <button
                  type="button"
                  onClick={onToggleEmotionHud}
                  title={t.hideEmotionTitle}
                  aria-label={t.hideEmotionTitle}
                  className="ml-2 min-w-[24px] min-h-[24px] flex items-center justify-center text-zinc-400 hover:text-amber-200 transition-colors shrink-0"
                >
                  <EyeOff className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
            <div className="flex items-baseline text-[10px]">
              <span className="engraved-serif text-[9px] text-zinc-400 font-bold tracking-wider">
                {t.poseLabel}
              </span>
              <div className="dotted-leader" />
              <span className="text-amber-200/80 uppercase tracking-wider">
                {t.poses[pose] || pose}
              </span>
            </div>

            {affectState && (
              <div className="pt-1.5 mt-1 border-t border-amber-900/35 space-y-1.5">
                <div className="flex items-baseline text-[10px]">
                  <span className="engraved-serif text-[9px] text-zinc-400 font-bold tracking-wider">
                    {t.rapportLabel}
                  </span>
                  <div className="dotted-leader" />
                  <span className="text-emerald-300 font-bold uppercase tracking-wider">
                    {affectState.stageLabel} ({Math.round(affectState.rapport * 100)}%)
                  </span>
                </div>
                <progress
                  className="amadeus-progress"
                  data-tone="emerald"
                  value={Math.max(0, Math.min(1, affectState.rapport))}
                  max={1}
                  aria-label={`${t.rapportLabel}: ${affectState.stageLabel} ${Math.round(affectState.rapport * 100)}%`}
                />
                <div className="flex items-center justify-between gap-2 text-[9px] text-zinc-400">
                  <span>
                    {t.padLabel}:{' '}
                    <strong className="text-amber-200">P {fmtAxis(affectState.pleasure)}</strong>{' '}
                    <strong className="text-orange-300">A {fmtAxis(affectState.arousal)}</strong>{' '}
                    <strong className="text-sky-300">D {fmtAxis(affectState.dominance)}</strong>
                  </span>
                  {affectState.tsundereActive && (
                    <span className="px-1.5 py-0.2 border border-amber-500/60 bg-amber-950/60 text-amber-300 font-bold tracking-wider">
                      {t.tsundereBadge}
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>
        ) : (
          onToggleEmotionHud && (
            <button
              type="button"
              onClick={onToggleEmotionHud}
              title={t.showEmotionTitle}
              aria-label={t.showEmotionTitle}
              className="w-full min-h-[28px] px-3 py-1.5 bg-black/70 border border-amber-900/40 hover:border-orange-500/60 text-[10px] text-zinc-400 hover:text-amber-200 flex items-center justify-center gap-1.5 transition-colors"
            >
              <Eye className="w-3.5 h-3.5 text-orange-400" />
              <span className="engraved-serif font-bold tracking-wider">{t.showEmotionLabel}</span>
            </button>
          )
        )}
      </div>
    </div>
  );
};
