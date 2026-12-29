import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Cpu, ExternalLink } from 'lucide-react';
import { getUiText } from '../../i18n';
import {
  BackendService,
  type Live2DStatusSnapshot,
  type ModelHubCatalogSnapshot,
  type SpritesStatusSnapshot,
  type VrmAssetsStatusSnapshot,
  type VrmMotionStatusSnapshot,
} from '../../services/backendService';
import type { SpeechToFaceDriverPreference } from '../../services/avatar/types';
import type { LLMFallbackSettings, OpenAniMode } from '../../types/amadeus';
import type { AvatarRendererKind } from '../../types/avatar';
import { modelHubMonitor } from '../../services/modelHubMonitor';
import type { ModelHubFilter } from '../../services/modelHub';
import { EngravedToggleRow } from './EngravedToggleRow';
import { ModelHubShortcut } from './ModelHubPanel';
import { SpritesSection } from './SpritesSection';
import { VrmAssetsPanel } from './VrmAssetsPanel';
import { Live2DAssetsPanel } from './Live2DAssetsPanel';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

const LIVE2D_SDK_URL = 'https://www.live2d.com/en/sdk/download/web/';
const KURISU_MODEL_URL = 'https://github.com/Linaqruf/kurisu-04';
const VROID_HUB_URL = 'https://hub.vroid.com/';
const HINZKA_ARKIT52_URL = 'https://github.com/hinzka/52blendshapes-for-VRoid-face';
const AVATAR_STUDIO_GUIDE_URL =
  'https://github.com/lucca3447/OpenAmadeus/blob/main/docs/AVATAR_STUDIO_GUIDE.md';

interface DisplayTabProps {
  t: SettingsUi;
  scanlines: boolean;
  onToggleScanlines: (enabled: boolean) => void;
  vrmHukeStyle?: boolean;
  onToggleVrmHukeStyle?: (enabled: boolean) => void;
  showEmotionHud: boolean;
  onToggleEmotionHud?: (enabled: boolean) => void;
  showThinkingBubble?: boolean;
  onToggleThinkingBubble?: (enabled: boolean) => void;
  defaultCamera: 'auto' | 'closeup' | 'medium' | 'full';
  onSaveDefaultCamera?: (camera: 'auto' | 'closeup' | 'medium' | 'full') => void;
  avatarRenderer?: AvatarRendererKind;
  onSelectAvatarRenderer?: (renderer: AvatarRendererKind) => void;
  speechDriverPreference?: SpeechToFaceDriverPreference;
  onSelectSpeechDriver?: (driver: SpeechToFaceDriverPreference) => void;
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
  onVrmUpdated?: (status: VrmAssetsStatusSnapshot) => void;
  onLive2DUpdated?: (status: Live2DStatusSnapshot) => void;
  onOpenModelHub?: (filter: ModelHubFilter) => void;
  llmSettings?: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
}

export const DisplayTab: React.FC<DisplayTabProps> = ({
  t,
  scanlines,
  onToggleScanlines,
  vrmHukeStyle = false,
  onToggleVrmHukeStyle,
  showEmotionHud,
  onToggleEmotionHud,
  showThinkingBubble = true,
  onToggleThinkingBubble,
  defaultCamera,
  onSaveDefaultCamera,
  avatarRenderer = 'sprite_25d',
  onSelectAvatarRenderer,
  speechDriverPreference = 'auto',
  onSelectSpeechDriver,
  onSpritesUpdated,
  onVrmUpdated,
  onLive2DUpdated,
  onOpenModelHub,
  llmSettings,
  onSaveLlmSettings,
}) => {
  const ds = t.displaySec;
  const [spritesRefreshSignal, setSpritesRefreshSignal] = useState(0);
  const [callableInstalled, setCallableInstalled] = useState(false);
  const [lipsync2dInstalled, setLipsync2dInstalled] = useState(false);
  const [spritesStatus, setSpritesStatus] = useState<SpritesStatusSnapshot | null>(null);
  const [vrmStatus, setVrmStatus] = useState<VrmAssetsStatusSnapshot | null>(null);
  const [vrmMotionStatus, setVrmMotionStatus] = useState<VrmMotionStatusSnapshot | null>(null);
  const [live2dStatus, setLive2dStatus] = useState<Live2DStatusSnapshot | null>(null);
  const avatarModelSigRef = useRef<string | null>(null);
  const openAniMode: OpenAniMode = llmSettings?.openAniMode || 'off';

  const handleSpritesUpdated = useCallback(
    (status: SpritesStatusSnapshot) => {
      setSpritesStatus(status);
      onSpritesUpdated?.(status);
    },
    [onSpritesUpdated],
  );

  const handleVrmUpdated = useCallback(
    (status: VrmAssetsStatusSnapshot) => {
      setVrmStatus(status);
      onVrmUpdated?.(status);
    },
    [onVrmUpdated],
  );

  const handleLive2DUpdated = useCallback(
    (status: Live2DStatusSnapshot) => {
      setLive2dStatus(status);
      onLive2DUpdated?.(status);
    },
    [onLive2DUpdated],
  );

  const handleAvatarCatalogUpdated = useCallback((catalog: ModelHubCatalogSnapshot) => {
    const depthInstalled =
      catalog.items.find((i) => i.id === 'depth_anything_v2_small')?.installed ?? false;
    const lipsyncInstalled =
      catalog.items.find((i) => i.id === 'lipsync_2d')?.installed ?? false;
    const callableReady =
      catalog.items.find((i) => i.id === 'callable_lipsync_tiny')?.installed ?? false;
    setCallableInstalled(callableReady);
    setLipsync2dInstalled(lipsyncInstalled);
    const nextSig = `${depthInstalled ? 1 : 0}:${lipsyncInstalled ? 1 : 0}`;
    if (avatarModelSigRef.current === null) {
      avatarModelSigRef.current = nextSig;
      return;
    }
    if (avatarModelSigRef.current !== nextSig) {
      avatarModelSigRef.current = nextSig;
      setSpritesRefreshSignal((n) => n + 1);
    }
  }, []);

  useEffect(() => {
    const initial = modelHubMonitor.getState().catalog;
    if (initial) handleAvatarCatalogUpdated(initial);
    const unsub = modelHubMonitor.onCatalogUpdated(handleAvatarCatalogUpdated);
    return unsub;
  }, [handleAvatarCatalogUpdated]);

  useEffect(() => {
    if (avatarRenderer !== 'vrm_3d') return;
    let cancelled = false;
    void BackendService.getVrmMotionStatus().then((snap) => {
      if (!cancelled) setVrmMotionStatus(snap);
    });
    return () => {
      cancelled = true;
    };
  }, [avatarRenderer, openAniMode]);

  const handleSelectOpenAniMode = (mode: OpenAniMode) => {
    if (llmSettings && onSaveLlmSettings) {
      onSaveLlmSettings({ ...llmSettings, openAniMode: mode });
    }
    void BackendService.updateVramProfile({
      profile: llmSettings?.vramProfile || 'auto',
      autoOffloadLocalTts: llmSettings?.autoOffloadLocalTts !== false,
      autoOffloadLocalVision: llmSettings?.autoOffloadLocalVision !== false,
      openAniMode: mode,
    }).then(() => BackendService.getVrmMotionStatus().then((snap) => setVrmMotionStatus(snap)));
  };

  const isSpriteStage = avatarRenderer === 'sprite_25d' || avatarRenderer === 'sprite_2d';
  const isFaceDriverStage = avatarRenderer === 'vrm_3d' || avatarRenderer === 'live2d';

  // Derived strictly from the active renderer's own snapshot to avoid cross-stage status flashes
  const activeAssetsSummary = useMemo(() => {
    if (isSpriteStage) {
      if (!spritesStatus) return ds.statusLoading;
      const pack = spritesStatus.active_pack_id;
      if (avatarRenderer === 'sprite_25d' && pack !== 'hologram' && (spritesStatus.depth_count ?? 0) > 0) {
        return `${pack} (${spritesStatus.count}/${spritesStatus.expected} · ${spritesStatus.depth_count} depth)`;
      }
      return pack === 'hologram'
        ? pack
        : `${pack} (${spritesStatus.count}/${spritesStatus.expected})`;
    }
    if (avatarRenderer === 'live2d') {
      if (!live2dStatus) return ds.statusLoading;
      if (!live2dStatus.runtime.installed) return ds.statusRuntimeMissing;
      const rtTag = live2dStatus.runtime.verification_status === 'verified' ? 'SHA-256' : 'Trusted';
      const modelLabel = live2dStatus.active_model?.display_name || ds.statusModelMissing;
      return `${rtTag} · ${modelLabel}`;
    }
    if (!vrmStatus) return ds.statusLoading;
    const activeModel = vrmStatus.models.find((m) => m.id === vrmStatus.active_model_id);
    if (!activeModel) return ds.statusModelMissing;
    const activeAnim = vrmStatus.animations.find((a) => a.id === vrmStatus.active_animation_id);
    const arkitPart = activeModel.inspection
      ? ` · ARKit ${activeModel.inspection.arkit52.matched_count}/${activeModel.inspection.arkit52.total}`
      : '';
    return `${activeModel.display_name}${arkitPart} · ${activeAnim ? activeAnim.display_name : ds.statusProceduralIdle}`;
  }, [avatarRenderer, ds, isSpriteStage, live2dStatus, spritesStatus, vrmStatus]);

  const activeDriverSummary = useMemo(() => {
    if (isSpriteStage) {
      return lipsync2dInstalled ? ds.statusDriverLipsync2d : ds.statusDriverFormant;
    }
    if (speechDriverPreference === 'auto') {
      return callableInstalled ? ds.statusDriverAutoCallable : ds.statusDriverAutoFallback;
    }
    return ds.speechDriverOptions[speechDriverPreference];
  }, [callableInstalled, ds, isSpriteStage, lipsync2dInstalled, speechDriverPreference]);

  return (
    <div className="space-y-6">
      {/* Unified Avatar Studio Stage Selector & Live Status Strip */}
      {onSelectAvatarRenderer && (
        <div className="space-y-3">
          <div className="space-y-1">
            <span className="engraved-label block">{ds.avatarStudioLabel}</span>
            <p className="text-[11px] font-sans text-zinc-400 leading-snug">
              {ds.rendererDescs[avatarRenderer]}
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {(
              [
                { id: 'sprite_25d', label: ds.rendererOptions.sprite_25d },
                { id: 'sprite_2d', label: ds.rendererOptions.sprite_2d },
                { id: 'live2d', label: ds.rendererOptions.live2d },
                { id: 'vrm_3d', label: ds.rendererOptions.vrm_3d },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onSelectAvatarRenderer(opt.id)}
                className={`py-2 px-3 border text-center font-bold transition-all ${
                  avatarRenderer === opt.id
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                    : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {/* Compact Active Stage Summary Strip */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 px-3 py-2 border border-amber-900/45 bg-zinc-950/80 font-mono text-[10px]">
            <div className="min-w-0">
              <span className="text-zinc-500 block">{ds.statusRendererLabel}</span>
              <span className="text-amber-200 font-bold truncate block">
                {ds.rendererOptions[avatarRenderer]}
              </span>
            </div>
            <div className="min-w-0">
              <span className="text-zinc-500 block">{ds.statusAssetsLabel}</span>
              <span className="text-zinc-200 truncate block" title={activeAssetsSummary}>
                {activeAssetsSummary}
              </span>
            </div>
            <div className="min-w-0">
              <span className="text-zinc-500 block">{ds.statusDriverLabel}</span>
              <span className="text-emerald-300/95 truncate block" title={activeDriverSummary}>
                {activeDriverSummary}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Contextual Stage Asset Manager */}
      {isSpriteStage && (
        <SpritesSection
          t={t}
          onSpritesUpdated={handleSpritesUpdated}
          refreshSignal={spritesRefreshSignal}
        />
      )}

      {avatarRenderer === 'live2d' && (
        <Live2DAssetsPanel t={t} onLive2DUpdated={handleLive2DUpdated} />
      )}

      {avatarRenderer === 'vrm_3d' && (
        <VrmAssetsPanel t={t} onVrmUpdated={handleVrmUpdated} />
      )}

      {/* Isolated Experimental OpenANI-1 section (off-by-default in v0.9.5) */}
      {avatarRenderer === 'vrm_3d' && (
        <details
          open={openAniMode !== 'off'}
          className="border border-amber-900/45 bg-black/50 group"
        >
          <summary className="px-3.5 py-2.5 cursor-pointer select-none flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-zinc-300 hover:text-amber-100">
            <span className="inline-flex items-center gap-1.5 font-bold">
              <Cpu className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span>{ds.vrmOpenAniTitle}</span>
            </span>
            <span
              className={`px-1.5 py-0.5 border text-[9px] uppercase ${
                openAniMode === 'off'
                  ? 'border-zinc-700 bg-zinc-900/70 text-zinc-400'
                  : 'border-orange-500/55 bg-orange-950/35 text-orange-200'
              }`}
            >
              {t.cortexSec.vramOpenAniModes[openAniMode]}
            </span>
          </summary>
          <div className="px-3.5 pb-3.5 pt-2.5 border-t border-amber-900/30 space-y-2.5 text-[11px] font-sans text-zinc-400">
            <p className="leading-snug">{ds.vrmOpenAniDesc}</p>

            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px]">
              <span className="text-zinc-400">{t.cortexSec.vramOpenAniLabel}</span>
              <div className="inline-flex items-center gap-1">
                {(['off', 'auto', 'cpu'] as const).map((mode) => {
                  const selected = openAniMode === mode;
                  return (
                    <button
                      key={mode}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => handleSelectOpenAniMode(mode)}
                      className={`px-2 py-1 border transition-colors ${
                        selected
                          ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                          : 'border-amber-900/40 bg-black/60 text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {t.cortexSec.vramOpenAniModes[mode]}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1.5 border-t border-amber-900/25 font-mono text-[10px]">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-zinc-500">{ds.vrmOpenAniStatusLabel}:</span>
                <span
                  className={`px-1.5 py-0.5 border ${
                    openAniMode === 'off' || !vrmMotionStatus || vrmMotionStatus.recommended_device === 'disabled'
                      ? 'border-zinc-700 bg-zinc-900/70 text-zinc-400'
                      : (vrmMotionStatus.locked_device || vrmMotionStatus.recommended_device) === 'gpu'
                        ? 'border-orange-500/50 bg-orange-950/35 text-orange-200'
                        : 'border-sky-500/45 bg-sky-950/30 text-sky-300'
                  }`}
                >
                  {openAniMode === 'off' || !vrmMotionStatus || vrmMotionStatus.recommended_device === 'disabled'
                    ? t.cortexSec.vramOpenAniOffBadge
                    : (vrmMotionStatus.locked_device || vrmMotionStatus.recommended_device) === 'gpu'
                      ? t.cortexSec.vramOpenAniGpuBadge
                      : t.cortexSec.vramOpenAniCpuBadge}
                </span>
                {vrmMotionStatus && !vrmMotionStatus.installed && (
                  <span className="text-amber-300/90 font-sans text-[10px]">
                    {ds.vrmOpenAniNotInstalled}
                  </span>
                )}
              </div>
              {onOpenModelHub && (
                <button
                  type="button"
                  onClick={() => onOpenModelHub('avatar')}
                  className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-100 hover:text-white"
                >
                  {ds.vrmOpenAniOpenHubBtn}
                </button>
              )}
            </div>
          </div>
        </details>
      )}

      {avatarRenderer === 'vrm_3d' && onToggleVrmHukeStyle && (
        <EngravedToggleRow
          className="space-y-1.5 pt-3 border-t border-amber-900/30"
          label={ds.vrmHukeLabel}
          description={ds.vrmHukeDesc}
          active={vrmHukeStyle}
          onChange={(next) => onToggleVrmHukeStyle(next)}
        />
      )}

      {/* Speech-to-Face CPU Driver Selector (VRM & Live2D) */}
      {isFaceDriverStage && onSelectSpeechDriver && (
        <div className="space-y-2 pt-3 border-t border-amber-900/30">
          <span className="engraved-label block">{ds.speechDriverLabel}</span>
          <p className="text-[11px] font-sans text-zinc-400 leading-snug">
            {ds.speechDriverDesc}
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
            {(
              [
                { id: 'auto', label: ds.speechDriverOptions.auto },
                { id: 'callable_lipsync', label: ds.speechDriverOptions.callable_lipsync },
                { id: 'headaudio', label: ds.speechDriverOptions.headaudio },
                { id: 'wlipsync', label: ds.speechDriverOptions.wlipsync },
                { id: 'formant', label: ds.speechDriverOptions.formant },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onSelectSpeechDriver(opt.id)}
                className={`py-2 px-2 border text-center text-[11px] font-bold transition-all ${
                  speechDriverPreference === opt.id
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                    : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          {speechDriverPreference === 'callable_lipsync' && !callableInstalled && (
            <p className="text-[11px] font-sans text-amber-300/90 leading-snug">
              {ds.speechDriverNeedsDownload}
            </p>
          )}
        </div>
      )}

      {/* Discreet Recommended Setup (External Links Only · Zero Third-Party Bundled Assets) */}
      <details className="border border-amber-900/45 bg-black/50 group">
        <summary className="px-3.5 py-2.5 cursor-pointer select-none flex items-center justify-between gap-2 text-[11px] font-mono text-amber-200/90 hover:text-white">
          <span className="inline-flex items-center gap-1.5 font-bold">
            <BookOpen className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <span>{ds.recommendedSetupTitle}</span>
          </span>
          <span className="text-[10px] text-zinc-500 group-open:rotate-180 transition-transform">▾</span>
        </summary>
        <div className="px-3.5 pb-3.5 pt-2 border-t border-amber-900/30 space-y-3 text-[11px] font-sans text-zinc-400 leading-relaxed">
          <div className="space-y-1">
            <div className="font-mono text-[10px] font-bold text-orange-300 uppercase tracking-wider">
              {ds.recommendedSetupLive2dTitle}
            </div>
            <p>{ds.recommendedSetupLive2dStep1}</p>
            <p>{ds.recommendedSetupLive2dStep2}</p>
            <p className="text-[10px] font-mono text-zinc-500">{ds.recommendedSetupLive2dCredit}</p>
            <div className="flex flex-wrap gap-3 pt-0.5 text-[10px] font-mono">
              <a
                href={LIVE2D_SDK_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-1"
              >
                <span>{ds.recommendedSetupSdkLink}</span>
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
              <a
                href={KURISU_MODEL_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-1"
              >
                <span>{ds.recommendedSetupModelLink}</span>
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
            </div>
          </div>

          <div className="space-y-1 pt-2 border-t border-amber-900/25">
            <div className="font-mono text-[10px] font-bold text-orange-300 uppercase tracking-wider">
              {ds.recommendedSetupVrmTitle}
            </div>
            <p>{ds.recommendedSetupVrmDesc}</p>
            <div className="flex flex-wrap gap-3 pt-0.5 text-[10px] font-mono">
              <a
                href={VROID_HUB_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-1"
              >
                <span>{ds.recommendedSetupVroidLink}</span>
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
              <a
                href={HINZKA_ARKIT52_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-1"
              >
                <span>{ds.recommendedSetupHinzkaLink}</span>
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
              <a
                href={AVATAR_STUDIO_GUIDE_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-1"
              >
                <span>{ds.recommendedSetupGuideLink}</span>
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
            </div>
          </div>
        </div>
      </details>

      {/* Shortcut to unified Model Hub tab (Avatar tier) */}
      <ModelHubShortcut
        t={t}
        filter="avatar"
        onOpenModelHub={onOpenModelHub}
      />

      {/* General Display & Framing Preferences */}
      <div className="space-y-4 pt-3 border-t border-amber-900/30">
        <EngravedToggleRow
          className=""
          label={ds.scanlinesLabel}
          active={scanlines}
          onChange={(next) => {
            if (next !== scanlines) onToggleScanlines(next);
          }}
        />

        {onToggleEmotionHud && (
          <EngravedToggleRow
            className="space-y-1.5 pt-3 border-t border-amber-900/30"
            label={ds.emotionHudLabel}
            description={ds.emotionHudDesc}
            active={showEmotionHud}
            onChange={(next) => onToggleEmotionHud(next)}
          />
        )}

        {onToggleThinkingBubble && (
          <EngravedToggleRow
            className="space-y-1.5 pt-3 border-t border-amber-900/30"
            label={ds.thinkingBubbleLabel}
            description={ds.thinkingBubbleDesc}
            active={showThinkingBubble}
            onChange={(next) => onToggleThinkingBubble(next)}
          />
        )}

        {/* Default Camera Framing */}
        {onSaveDefaultCamera && (
          <div className="space-y-2 pt-3 border-t border-amber-900/30">
            <span className="engraved-label block">{ds.defaultFramingLabel}</span>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
              {(
                [
                  { id: 'auto', label: ds.framingOptions.auto },
                  { id: 'closeup', label: ds.framingOptions.closeup },
                  { id: 'medium', label: ds.framingOptions.medium },
                  { id: 'full', label: ds.framingOptions.full },
                ] as const
              ).map((cam) => (
                <button
                  key={cam.id}
                  type="button"
                  onClick={() => onSaveDefaultCamera(cam.id)}
                  className={`py-2 px-3 border text-center font-bold transition-all ${
                    defaultCamera === cam.id
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {cam.label}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
