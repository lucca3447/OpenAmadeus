import React from 'react';
import { getUiText } from '../../i18n';
import type { SpritesStatusSnapshot } from '../../services/backendService';
import { EngravedToggleRow } from './EngravedToggleRow';
import { SpritesSection } from './SpritesSection';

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
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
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
  onSpritesUpdated,
}) => (
  <div className="space-y-6">
    {/* VN Sprite Studio & Custom Avatar Packs */}
    <SpritesSection t={t} onSpritesUpdated={onSpritesUpdated} />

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
