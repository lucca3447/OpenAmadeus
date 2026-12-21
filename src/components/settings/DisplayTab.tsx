import React, { useCallback, useRef, useState } from 'react';
import { getUiText } from '../../i18n';
import type {
  ModelHubCatalogSnapshot,
  SpritesStatusSnapshot,
  VrmAssetsStatusSnapshot,
} from '../../services/backendService';
import type { AvatarRendererKind } from '../../types/avatar';
import { EngravedToggleRow } from './EngravedToggleRow';
import { ModelHubPanel } from './ModelHubPanel';
import { SpritesSection } from './SpritesSection';
import { VrmAssetsPanel } from './VrmAssetsPanel';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface DisplayTabProps {
  t: SettingsUi;
  scanlines: boolean;
  onToggleScanlines: (enabled: boolean) => void;
  showEmotionHud: boolean;
  onToggleEmotionHud?: (enabled: boolean) => void;
  showThinkingBubble?: boolean;
  onToggleThinkingBubble?: (enabled: boolean) => void;
  defaultCamera: 'auto' | 'closeup' | 'medium' | 'full';
  onSaveDefaultCamera?: (camera: 'auto' | 'closeup' | 'medium' | 'full') => void;
  avatarRenderer?: AvatarRendererKind;
  onSelectAvatarRenderer?: (renderer: AvatarRendererKind) => void;
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
  onVrmUpdated?: (status: VrmAssetsStatusSnapshot) => void;
  onOpenStorage?: () => void;
}

export const DisplayTab: React.FC<DisplayTabProps> = ({
  t,
  scanlines,
  onToggleScanlines,
  showEmotionHud,
  onToggleEmotionHud,
  showThinkingBubble = true,
  onToggleThinkingBubble,
  defaultCamera,
  onSaveDefaultCamera,
  avatarRenderer = 'sprite_25d',
  onSelectAvatarRenderer,
  onSpritesUpdated,
  onVrmUpdated,
  onOpenStorage,
}) => {
  const [spritesRefreshSignal, setSpritesRefreshSignal] = useState(0);
  const avatarModelSigRef = useRef<string | null>(null);

  const handleAvatarCatalogUpdated = useCallback((catalog: ModelHubCatalogSnapshot) => {
    const depthInstalled =
      catalog.items.find((i) => i.id === 'depth_anything_v2_small')?.installed ?? false;
    const lipsyncInstalled =
      catalog.items.find((i) => i.id === 'lipsync_2d')?.installed ?? false;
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

  return (
    <div className="space-y-6">
      {/* Living 2.5D vs Classic 2D Renderer */}
      {onSelectAvatarRenderer && (
        <div className="space-y-2">
          <span className="engraved-label block">{t.displaySec.living25dLabel}</span>
          <p className="text-[11px] font-sans text-zinc-400 leading-snug">
            {t.displaySec.living25dDesc}
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {(
              [
                { id: 'sprite_25d', label: t.displaySec.rendererOptions.sprite_25d },
                { id: 'sprite_2d', label: t.displaySec.rendererOptions.sprite_2d },
                { id: 'vrm_3d', label: t.displaySec.rendererOptions.vrm_3d },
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
        </div>
      )}

      {/* Local 3D VRM / VRMA Asset Loader (Wave 2; full Avatar Studio in Wave 5) */}
      {avatarRenderer === 'vrm_3d' && (
        <VrmAssetsPanel t={t} onVrmUpdated={onVrmUpdated} />
      )}

      {/* VN Sprite Studio & Custom Avatar Packs */}
      <SpritesSection
        t={t}
        onSpritesUpdated={onSpritesUpdated}
        refreshSignal={spritesRefreshSignal}
      />

      {/* Avatar Tier Model Hub (lipsync-2d & Depth-Anything-V2 Small, 0 GB VRAM) */}
      <ModelHubPanel
        t={t}
        filter="avatar"
        onOpenStorage={onOpenStorage}
        onCatalogUpdated={handleAvatarCatalogUpdated}
      />

      <EngravedToggleRow
        className=""
        label={t.displaySec.scanlinesLabel}
        active={scanlines}
        onChange={(next) => {
          if (next !== scanlines) onToggleScanlines(next);
        }}
      />

      {onToggleEmotionHud && (
        <EngravedToggleRow
          className="space-y-1.5 pt-3 border-t border-amber-900/30"
          label={t.displaySec.emotionHudLabel}
          description={t.displaySec.emotionHudDesc}
          active={showEmotionHud}
          onChange={(next) => onToggleEmotionHud(next)}
        />
      )}

      {onToggleThinkingBubble && (
        <EngravedToggleRow
          className="space-y-1.5 pt-3 border-t border-amber-900/30"
          label={t.displaySec.thinkingBubbleLabel}
          description={t.displaySec.thinkingBubbleDesc}
          active={showThinkingBubble}
          onChange={(next) => onToggleThinkingBubble(next)}
        />
      )}

      {/* Default Camera Framing */}
      {onSaveDefaultCamera && (
        <div className="space-y-2 pt-3 border-t border-amber-900/30">
          <span className="engraved-label block">{t.displaySec.defaultFramingLabel}</span>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {(
              [
                { id: 'auto', label: t.displaySec.framingOptions.auto },
                { id: 'closeup', label: t.displaySec.framingOptions.closeup },
                { id: 'medium', label: t.displaySec.framingOptions.medium },
                { id: 'full', label: t.displaySec.framingOptions.full },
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
  );
};
