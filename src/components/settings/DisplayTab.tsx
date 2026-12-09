import React, { useEffect, useState } from 'react';
import { getUiText } from '../../i18n';
import type { SpritesStatusSnapshot } from '../../services/backendService';
import {
  getFloatingMascotMode,
  isDesktopApp,
  onDesktopEvent,
  setCloseToTrayPreference,
  setFloatingMascotMode,
} from '../../services/desktopBridge';
import { EngravedToggleRow } from './EngravedToggleRow';
import { SpritesSection } from './SpritesSection';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface DisplayTabProps {
  t: SettingsUi;
  scanlines: boolean;
  onToggleScanlines: (enabled: boolean) => void;
  showEmotionHud: boolean;
  onToggleEmotionHud?: (enabled: boolean) => void;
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
  defaultCamera,
  onSaveDefaultCamera,
  onSpritesUpdated,
}) => {
  const isDesktop = isDesktopApp();
  const [closeToTray, setCloseToTray] = useState<boolean>(() => {
    try {
      return localStorage.getItem('amadeus_close_to_tray') === 'true';
    } catch {
      return false;
    }
  });
  const [floatingMode, setFloatingMode] = useState(false);

  useEffect(() => {
    if (!isDesktop) return;
    let active = true;
    void getFloatingMascotMode().then((val) => {
      if (active) setFloatingMode(val);
    });
    const unsub = onDesktopEvent<boolean>('amadeus://floating-mode', (next) => {
      if (active) setFloatingMode(Boolean(next));
    });
    return () => {
      active = false;
      unsub();
    };
  }, [isDesktop]);

  return (
  <div className="space-y-6">
    {/* VN Sprite Studio & Custom Avatar Packs */}
    <SpritesSection onSpritesUpdated={onSpritesUpdated} />

    {isDesktop && (
      <div className="p-4 border border-amber-900/50 bg-black/55 space-y-3">
        <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider block">
          DESKTOP SHELL (ELECTRON)
        </span>
        <EngravedToggleRow
          className="space-y-1"
          label="Minimizar para bandeja ao fechar (X)"
          description="Por padrão, clicar no X encerra o app e libera toda a RAM/VRAM imediatamente."
          active={closeToTray}
          onChange={(next) => {
            setCloseToTray(next);
            try {
              localStorage.setItem('amadeus_close_to_tray', String(next));
            } catch {}
            void setCloseToTrayPreference(next);
          }}
        />
        <EngravedToggleRow
          className="space-y-1 pt-2 border-t border-amber-900/30"
          label="Modo Mascote Flutuante (Always-on-Top)"
          description="Janela transparente sem bordas sobre jogos/IDEs (também acessível pela bandeja)."
          active={floatingMode}
          onChange={(next) => {
            setFloatingMode(next);
            void setFloatingMascotMode(next);
          }}
        />
      </div>
    )}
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
